"""Recipe generator — Stage [2] of the hybrid pipeline.

Replaces the original Pro-based Phase 1 (DocMap) + Phase 2 (recipe
propose) with a single Flash-Lite call that consumes Mistral OCR 3's
per-page table summaries and emits:

  - page_kinds: per-page kind classification
  - funds: list of {fund_id, canonical_name, page_start, page_end,
    fund_total_row_label, parent_section?}
  - column_header_map: list of {column_header_text, fiscal_year, kind,
    is_precomputed_delta}
  - target_fiscal_year: the FY whose budget is "the proposed budget"
    (the column kind=PROPOSED at the highest year, or =ADOPTED if
    post-vote)

Feeds the per-fund classifier in classifier/flash_lite.py.

The classifier is run-scoped — we don't persist it to Firestore. The
production wiring later may auto-approve and persist; for the pilot we
just keep it in memory + dump to a per-run JSON artifact for traceability.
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

import os as _os

# Recipe generator defaults to Pro for determinism — Flash-Lite recipe
# output empirically varies fund-count between runs (9 → 15 → 28 across
# three calls on Warren). Override via CIVIC_RECIPE_MODEL env var.
DEFAULT_RECIPE_MODEL_NAME = _os.environ.get(
    "CIVIC_RECIPE_MODEL", GEMINI_31_PRO_MODEL,
)

logger = logging.getLogger(__name__)


# ---- Pydantic response models -------------------------------------------


_AMOUNT_KIND_VALUES = [
    "AMOUNT_KIND_ACTUAL", "AMOUNT_KIND_ADOPTED", "AMOUNT_KIND_PROPOSED",
    "AMOUNT_KIND_REQUESTED", "AMOUNT_KIND_AMENDED", "AMOUNT_KIND_ESTIMATED",
    "AMOUNT_KIND_ENCUMBERED",
]
_PAGE_KIND_VALUES = ["BUDGET_TABLE", "WARRANT", "NARRATIVE", "TAX_RATE", "OTHER"]


class _PageKindEntry(BaseModel):
    page: int
    kind: str  # one of _PAGE_KIND_VALUES


class _FundEntry(BaseModel):
    fund_id: str = Field(..., description="lower_snake slug, e.g. 'highway' or 'fire_department'")
    canonical_name: str
    page_start: int
    page_end: int
    fund_total_row_label: Optional[str] = None
    parent_section: Optional[str] = None

    @model_validator(mode="before")
    @classmethod
    def _coerce_bare_string(cls, data):
        """Tolerate bare-string entries by treating them as canonical_name + auto-slugged id."""
        if isinstance(data, str):
            return {
                "fund_id": _slug(data),
                "canonical_name": data,
                "page_start": 1,
                "page_end": 1,
            }
        return data


class _ColumnHeaderEntry(BaseModel):
    column_header_text: str
    fiscal_year: int = Field(ge=2010, le=2050)
    kind: str  # one of _AMOUNT_KIND_VALUES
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


# ---- prompt -------------------------------------------------------------


_RECIPE_PROMPT = """You are reading per-page table summaries extracted by Mistral OCR 3 from a Vermont municipal annual report. Your job is to produce the report's "recipe" — which pages contain what, where each fund's budget table lives, and what each numeric column header means.

CONTEXT:
  - town_slug: {town_slug}
  - this report's fiscal year (the budget year being proposed/adopted): {fiscal_year}
  - this report's town meeting date (if known): {town_meeting_date}
  - today's date: {today}
  - total pages in document: {total_pages}

INPUT:

For each page, you receive a tiny summary: page_no, table_count, sample_first_rows (up to 8 first-cell texts from the page's tables), unique_column_headers (the distinct column header texts seen on that page).

```
{page_summaries}
```

GOAL:

Return a JSON object with these fields:

1. `page_kinds`: list of {{page, kind}} per page where kind is one of:
   - BUDGET_TABLE — the page contains a multi-year budget table with line items and amount columns. The bulk of the work is here.
   - WARRANT — a town-meeting warrant article (numbered articles, voted on)
   - NARRATIVE — selectboard letter, department report, photos, statements
   - TAX_RATE — explicit tax-rate breakdown / grand list / CLA
   - OTHER — cover, table-of-contents, index, blank

2. `funds`: list of {{fund_id, canonical_name, page_start, page_end, fund_total_row_label, parent_section?}} for every distinct top-level fund found across BUDGET_TABLE pages. A "fund" is a budget section closed by a row labeled "Total <name>" / "Subtotal: <name>" / "Net <name>".
   - `fund_id`: lower_snake_case slug derived from canonical_name (e.g. "highway", "fire_department", "town_clerk", "selectboard").
   - `canonical_name`: as printed in the report's heading (e.g. "Highway", "Fire Department").
   - `page_start` / `page_end`: 1-indexed pages where this fund's table appears (a fund usually fits on 1-3 contiguous pages).
   - `fund_total_row_label`: the literal label of the closer row, e.g. "Total Highway" or "Total Fire Department".
   - `parent_section`: optional grouping name if the fund is a sub-section of a larger heading (e.g. parent_section="GENERAL GOVERNMENT" for sub-funds Town Clerk, Treasurer, Selectboard).

3. `column_header_map`: every numeric column header seen across the budget tables, classified as (fiscal_year, kind):
   - AMOUNT_KIND_ACTUAL — header mentions "Actual", "YTD", "Year-to-Date"
   - AMOUNT_KIND_ENCUMBERED — header mentions "Encumbered", "Encumbrance"
   - AMOUNT_KIND_ESTIMATED — header mentions "Estimated", "Estimate"
   - AMOUNT_KIND_AMENDED — header mentions "Amended", "Revised"
   - AMOUNT_KIND_REQUESTED — header mentions "Requested", "Request"
   - AMOUNT_KIND_ADOPTED / PROPOSED for "Budget" / "Proposed" / "Adopted" headers — date-aware:
       * If the column refers to a future fiscal year (starts after today's date) AND
         the report's town_meeting_date is unknown OR after today: kind = AMOUNT_KIND_PROPOSED.
       * If town_meeting_date is before today (post-vote): kind = AMOUNT_KIND_ADOPTED.
       * For past-or-current FY budget columns: kind = AMOUNT_KIND_ADOPTED.
   - For delta columns (`$ Change`, `% Change`, `Variance`): set is_precomputed_delta=true and use the lower of the two compared years for fiscal_year.

4. `target_fiscal_year`: the FY whose column the public site treats as "this year's budget". Pick the highest fiscal_year column whose kind is PROPOSED or ADOPTED (per the date-aware rule). Should usually equal the input `fiscal_year={fiscal_year}`.

Be thorough. Funds in Vermont reports are typically 5-30 per town. If a page shows ALL-CAPS section headers like SELECTBOARD, TREASURER, FIRE DEPARTMENT, CAPITAL BUDGET — each is likely a fund. Group sub-departments under their parent_section but emit each as its own fund.

Return ONLY the JSON object."""


# ---- public API ---------------------------------------------------------


def _summarize_pages(raw_tables: list[dict]) -> list[dict]:
    """Build a compact per-page summary from Mistral's raw tables."""
    by_page: dict[int, dict] = {}
    for tbl in raw_tables:
        page = tbl.get("page") or 0
        rec = by_page.setdefault(page, {
            "page": page, "table_count": 0, "first_rows": [],
            "column_headers": set(),
        })
        rec["table_count"] += 1
        rows = tbl.get("rows") or []
        if rows:
            # First row of a table is usually the column header — capture
            # any non-empty cells beyond column 0
            for c in rows[0]:
                if c and c.strip():
                    rec["column_headers"].add(c.strip())
            # Capture first-cell text from data rows (for fund-heading detection)
            for r in rows[:8]:
                if r and r[0] and r[0].strip():
                    rec["first_rows"].append(r[0].strip()[:80])
    out = []
    for page in sorted(by_page.keys()):
        rec = by_page[page]
        out.append({
            "page": page,
            "table_count": rec["table_count"],
            "sample_first_rows": list(dict.fromkeys(rec["first_rows"]))[:8],
            "unique_column_headers": sorted(rec["column_headers"])[:12],
        })
    return out


async def generate_recipe(
    *,
    raw_tables: list[dict],
    town_slug: str,
    fiscal_year: int,
    town_meeting_date: Optional[date],
    total_pages: int,
    model: Optional[GenerativeModel] = None,
) -> RecipeAnalog:
    if model is None:
        model = GenerativeModel(DEFAULT_RECIPE_MODEL_NAME)
    summaries = _summarize_pages(raw_tables)
    today = date.today().isoformat()
    prompt = _RECIPE_PROMPT.format(
        town_slug=town_slug,
        fiscal_year=fiscal_year,
        town_meeting_date=town_meeting_date.isoformat() if town_meeting_date else "unknown",
        today=today,
        total_pages=total_pages,
        page_summaries=json.dumps(summaries, indent=2)[:50000],
    )
    logger.info(
        "generate_recipe(%s/%d): %d pages, %d tables → %s",
        town_slug, fiscal_year, total_pages,
        sum(s["table_count"] for s in summaries),
        getattr(model, "_model_name", DEFAULT_RECIPE_MODEL_NAME),
    )
    result = await call_gemini_json(
        model=model, parts=[prompt],
        max_output_tokens=32768, response_model=RecipeAnalog,
        max_thinking=True,
    )
    if isinstance(result, RecipeAnalog):
        return result
    return RecipeAnalog.model_validate(result)
