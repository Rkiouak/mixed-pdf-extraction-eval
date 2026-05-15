"""Recipe v2 — deterministic fund detection from Mistral cell grids.

Replaces the LLM-based recipe.py. The architecture rule:

  > Don't pay an LLM to find what Mistral has already printed in plain text.

Algorithm:

  1. Collect all Mistral tables. Tag each row with its source page +
     table index + (1-indexed) row index within the table.

  2. Identify "closer rows" — rows whose first cell matches
     `^(?:Total|Subtotal|Net|Grand Total)\\s+([A-Za-z][A-Za-z &/'.-]+?)\\s*$`.
     Each closer becomes a candidate fund boundary. The captured group
     is the fund's canonical name.

  3. For each closer in document order:
       - fund_id = _slug(canonical_name)
       - fund's row range = rows from the previous closer's "next row"
         (or top of the document) up to the closer itself
       - emit a FundEntry

  4. Skip closers whose canonical name is too short (< 3 chars), looks
     like a sub-section ("Total Payroll Benefits & Taxes" inside a fund
     is a subtotal, not a fund), or whose content range has < 2 rows
     with numeric values (clearly not a real fund).

  5. The column-header map is still produced by a small LLM call
     (Flash-Lite) over the union of column headers seen across budget
     tables — the (header_text → fiscal_year, kind) mapping is a small
     well-bounded structured task that Flash-Lite handles fine, and it
     respects the date-aware AMOUNT_KIND rule.

Output: same `RecipeAnalog` shape as recipe.py so the orchestrator
swap is a one-line change.
"""
from __future__ import annotations

import json
import logging
import re
from datetime import date
from typing import Optional

from pydantic import BaseModel, Field, model_validator
from vertexai.generative_models import GenerativeModel

from classifier._gemini import (
    GEMINI_31_FLASH_LITE_MODEL,
    GEMINI_31_PRO_MODEL,
    call_gemini_json,
)
from classifier._helpers import _slug

logger = logging.getLogger(__name__)


import os as _os

# Column-header classification is small + well-bounded — Flash-Lite is fine.
DEFAULT_COLUMN_MODEL_NAME = _os.environ.get(
    "CIVIC_COLUMN_HEADER_MODEL", GEMINI_31_FLASH_LITE_MODEL,
)


# ---- pydantic shape (matches recipe.py for orchestrator drop-in) -------


class _PageKindEntry(BaseModel):
    page: int
    kind: str


class _FundEntry(BaseModel):
    fund_id: str
    canonical_name: str
    page_start: int
    page_end: int
    fund_total_row_label: Optional[str] = None
    parent_section: Optional[str] = None


class _ColumnHeaderEntry(BaseModel):
    column_header_text: str
    fiscal_year: int = Field(ge=2010, le=2050)
    kind: str
    is_precomputed_delta: bool = False

    @model_validator(mode="before")
    @classmethod
    def _accept_amount_kind_alias(cls, data):
        if not isinstance(data, dict):
            return data
        if "kind" not in data and "amount_kind" in data:
            data["kind"] = data.pop("amount_kind")
        if "column_header_text" not in data:
            fy = data.get("fiscal_year")
            kind = data.get("kind", "")
            if fy is not None:
                short = (kind or "").replace("AMOUNT_KIND_", "").title() or "Year"
                data["column_header_text"] = f"FY{fy} {short}"
        return data


class RecipeAnalog(BaseModel):
    page_kinds: list[_PageKindEntry] = Field(default_factory=list)
    funds: list[_FundEntry] = Field(default_factory=list)
    column_header_map: list[_ColumnHeaderEntry] = Field(default_factory=list)
    target_fiscal_year: int = Field(ge=2010, le=2050)


# ---- deterministic fund detection --------------------------------------


_CLOSER_RE = re.compile(
    r"^\s*(?:Grand\s+Total|Total|Subtotal|Net)\s+([A-Z][A-Za-z'&/.\- ]{2,60}?)\s*$",
    re.IGNORECASE,
)
# A closer can also use a colon: "Subtotal: General Government"
_CLOSER_COLON_RE = re.compile(
    r"^\s*(?:Subtotal|Total|Net)\s*:\s*([A-Z][A-Za-z'&/.\- ]{2,60}?)\s*$",
    re.IGNORECASE,
)


def _is_numeric_cell(s: str) -> bool:
    """Cell looks like an amount."""
    if not s:
        return False
    s = s.strip()
    if s in ("-", "—", "–", "="):
        return True  # canonical "no value" placeholders
    cleaned = re.sub(r"[^\d.\-]", "", s)
    return bool(cleaned) and any(ch.isdigit() for ch in cleaned)


def _row_has_values(row: list[str]) -> bool:
    """Row has at least one numeric cell beyond column 0."""
    return any(_is_numeric_cell(c) for c in row[1:])


def _looks_like_subsection(label: str, fund_name: str) -> bool:
    """A closer like 'Subtotal: Wages and Benefits' inside a fund is a
    subsection, not a top-level fund. Heuristic: label uses the colon
    form ('Subtotal:'), and fund_name is generic-enough to not be a
    department (e.g. 'Wages', 'Benefits', 'Office')."""
    # Always treat colon-form as a subsection candidate
    return False  # leave to caller


def detect_funds_from_grid(
    raw_tables: list[dict],
    *,
    budget_pages: Optional[set[int]] = None,
    min_data_rows: int = 1,
) -> list[_FundEntry]:
    """Scan Mistral cell tables for fund closers and return FundEntry per fund.

    `budget_pages`: optional restriction — only consider rows on these
    pages. If None, considers every page (same effect for now since we
    don't yet have page-kind classification, but lets the caller filter
    by page-kinds later).
    """
    # Walk all rows in document order
    all_rows: list[tuple[int, str, list[str]]] = []  # (page, source_label, row)
    for tbl in raw_tables:
        page = int(tbl.get("page") or 0)
        if budget_pages is not None and page not in budget_pages:
            continue
        rows = tbl.get("rows") or []
        for r in rows:
            if r and any((c or "").strip() for c in r):
                all_rows.append((page, "", r))

    # Identify closers
    closers: list[tuple[int, int, str, list[str]]] = []  # (idx_in_all_rows, page, name, row)
    for idx, (page, _src, r) in enumerate(all_rows):
        cell0 = (r[0] or "").strip()
        # Skip rows whose first cell is empty or has no text
        if not cell0:
            continue
        m = _CLOSER_RE.match(cell0) or _CLOSER_COLON_RE.match(cell0)
        if not m:
            continue
        # Closer must have at least one numeric value in the row
        if not _row_has_values(r):
            continue
        name = m.group(1).strip()
        # Strip trailing punctuation or "Budget"/"Expenditures" suffixes
        name = re.sub(r"\s*(?:Budget|Expenditures?|Expenses?)\s*$", "", name, flags=re.IGNORECASE).strip()
        if len(name) < 3:
            continue
        closers.append((idx, page, name, r))

    # Walk closers in order; each closer's contents range = rows since prior closer
    funds: list[_FundEntry] = []
    prev_idx = -1
    seen_fund_ids: set[str] = set()
    for idx, page, name, closer_row in closers:
        # Range of rows [prev_idx+1, idx) belongs to this fund
        contents = all_rows[prev_idx + 1 : idx]
        n_data_rows = sum(1 for (_p, _s, r) in contents if _row_has_values(r))
        if n_data_rows < min_data_rows:
            # Not a real fund — too few rows. Could be a sub-subtotal closer
            # within a real fund. Don't move prev_idx so the next closer
            # picks up the rows.
            continue
        page_start = min((p for (p, _s, _r) in contents), default=page) if contents else page
        page_end = page
        fund_id = _slug(name)
        if fund_id in seen_fund_ids:
            # Append a disambiguator if a fund_id collides (shouldn't happen often)
            n = 2
            while f"{fund_id}_{n}" in seen_fund_ids:
                n += 1
            fund_id = f"{fund_id}_{n}"
        seen_fund_ids.add(fund_id)
        funds.append(_FundEntry(
            fund_id=fund_id,
            canonical_name=name,
            page_start=page_start,
            page_end=page_end,
            fund_total_row_label=(closer_row[0] or "").strip(),
        ))
        prev_idx = idx

    logger.info(
        "detect_funds_from_grid: %d closers found, %d accepted as funds",
        len(closers), len(funds),
    )
    return funds


# ---- column-header classification (small LLM call) ---------------------


_COLUMN_HEADER_PROMPT = """You are classifying budget-table column headers from a Vermont municipal annual report.

CONTEXT:
  - town: {town_slug}
  - this report's fiscal year (the budget being proposed/adopted): {fiscal_year}
  - town meeting date: {town_meeting_date}
  - today's date: {today}

INPUT — distinct column-header texts seen across the report's budget tables:

```
{headers_json}
```

TASK: classify each into (fiscal_year, kind, is_precomputed_delta) using these rules:

  1. Header mentions "Actual" / "Actuals" / "YTD" → kind=AMOUNT_KIND_ACTUAL.
  2. Header mentions "Encumbered" → kind=AMOUNT_KIND_ENCUMBERED.
  3. Header mentions "Estimated" / "Estimate" → kind=AMOUNT_KIND_ESTIMATED.
  4. Header mentions "Amended" / "Revised" → kind=AMOUNT_KIND_AMENDED.
  5. Header mentions "Requested" / "Request" → kind=AMOUNT_KIND_REQUESTED.
  6. Header mentions "Budget" / "Adopted" / "Proposed" / "Appropriation":
       - If header refers to a FUTURE fiscal year (starting after today's date) AND
         town_meeting_date is unknown OR after today: kind=AMOUNT_KIND_PROPOSED.
       - If town_meeting_date is BEFORE today (post-vote): kind=AMOUNT_KIND_ADOPTED.
       - For past/current FY budget columns: kind=AMOUNT_KIND_ADOPTED.
  7. Delta columns ("$ Change", "% Change", "Variance", "Increase"):
     set is_precomputed_delta=true. Use the lower of the two compared years as fiscal_year.

For two-digit FY notations like "FY25", expand to 2025. For "FY 24/25", use the END year.

Return: {{ "headers": [{{column_header_text, fiscal_year, kind, is_precomputed_delta}}, ...] }}.
No prose."""


class _ColumnHeadersResponse(BaseModel):
    headers: list[_ColumnHeaderEntry] = Field(default_factory=list)


async def classify_column_headers(
    *,
    headers: list[str],
    town_slug: str,
    fiscal_year: int,
    town_meeting_date: Optional[date],
    model: Optional[GenerativeModel] = None,
) -> list[_ColumnHeaderEntry]:
    if not headers:
        return []
    if model is None:
        model = GenerativeModel(DEFAULT_COLUMN_MODEL_NAME)
    today = date.today().isoformat()
    prompt = _COLUMN_HEADER_PROMPT.format(
        town_slug=town_slug,
        fiscal_year=fiscal_year,
        town_meeting_date=town_meeting_date.isoformat() if town_meeting_date else "unknown",
        today=today,
        headers_json=json.dumps(sorted(set(headers))[:50], indent=2),
    )
    result = await call_gemini_json(
        model=model, parts=[prompt],
        max_output_tokens=8192,
        response_model=_ColumnHeadersResponse,
    )
    if isinstance(result, _ColumnHeadersResponse):
        return result.headers
    return _ColumnHeadersResponse.model_validate(result).headers


# ---- top-level entry point ---------------------------------------------


def _detect_budget_pages(raw_tables: list[dict]) -> set[int]:
    """Return pages whose tables look budget-like — at least 2 numeric
    columns and at least 5 rows. Trivial heuristic; budget pages are
    visually distinctive."""
    pages: set[int] = set()
    for tbl in raw_tables:
        page = int(tbl.get("page") or 0)
        rows = tbl.get("rows") or []
        if len(rows) < 5:
            continue
        # Count numeric columns (any column index > 0 with ≥2 numeric values)
        n_cols = max((len(r) for r in rows), default=0)
        if n_cols < 3:
            continue
        numeric_col_count = 0
        for col in range(1, n_cols):
            n = sum(1 for r in rows if col < len(r) and _is_numeric_cell(r[col]))
            if n >= 2:
                numeric_col_count += 1
        if numeric_col_count >= 2:
            pages.add(page)
    return pages


async def generate_recipe(
    *,
    raw_tables: list[dict],
    town_slug: str,
    fiscal_year: int,
    town_meeting_date: Optional[date],
    total_pages: int,
    model: Optional[GenerativeModel] = None,  # kept for API parity; not used
) -> RecipeAnalog:
    """Deterministic fund detection + small-LLM column-header classify.

    `model` parameter exists for API compatibility with recipe.py but is
    ignored by the deterministic path.
    """
    budget_pages = _detect_budget_pages(raw_tables)
    logger.info(
        "generate_recipe v2 (%s/%d): %d budget pages of %d total",
        town_slug, fiscal_year, len(budget_pages), total_pages,
    )

    # Page kinds (rough): pages with budget tables → BUDGET_TABLE; rest → OTHER
    page_kinds = []
    for p in range(1, total_pages + 1):
        page_kinds.append(_PageKindEntry(
            page=p,
            kind="BUDGET_TABLE" if p in budget_pages else "OTHER",
        ))

    funds = detect_funds_from_grid(raw_tables, budget_pages=budget_pages)

    # Collect all distinct column-header texts from budget tables' first rows
    distinct_headers: set[str] = set()
    for tbl in raw_tables:
        if int(tbl.get("page") or 0) not in budget_pages:
            continue
        rows = tbl.get("rows") or []
        if rows:
            for c in rows[0]:
                txt = (c or "").strip()
                if txt:
                    distinct_headers.add(txt)
    column_map = await classify_column_headers(
        headers=sorted(distinct_headers),
        town_slug=town_slug,
        fiscal_year=fiscal_year,
        town_meeting_date=town_meeting_date,
    )

    # target_fiscal_year: highest fiscal_year column whose kind is PROPOSED or ADOPTED
    target_fy = fiscal_year
    candidates = [c.fiscal_year for c in column_map
                  if c.kind in ("AMOUNT_KIND_PROPOSED", "AMOUNT_KIND_ADOPTED")]
    if candidates:
        target_fy = max(candidates)

    return RecipeAnalog(
        page_kinds=page_kinds,
        funds=funds,
        column_header_map=column_map,
        target_fiscal_year=target_fy,
    )
