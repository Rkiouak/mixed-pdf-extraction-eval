"""Per-fund Flash-Lite classifier — Stage [3] of the hybrid pipeline.

Given a fund's slice of Mistral's cell grid + the column-header map
from the recipe-generator, return typed line-item rows ready to compose
into LineItem records.

One Flash-Lite call per fund. Optional `reconcile_constraint` kwarg
appends a constraint paragraph to the prompt when retrying after a
reconciliation failure (per the same pattern as the production
`extract_fund` retry path).
"""
from __future__ import annotations

import json
import logging
from typing import Optional

from pydantic import BaseModel, Field, model_validator
from vertexai.generative_models import GenerativeModel

from classifier._gemini import (
    GEMINI_31_FLASH_LITE_MODEL,
    GEMINI_31_PRO_MODEL,
    call_gemini_json,
)
from classifier._helpers import LineItemFlow

import os as _os

# Per-fund classifier defaults to Pro for stricter structured-output
# adherence — Flash-Lite preview empirically returns flat-array / null
# amounts even with response_schema bound. Override via env var
# CIVIC_CLASSIFIER_MODEL=gemini-3.1-flash-lite-preview to test cost.
DEFAULT_CLASSIFIER_MODEL_NAME = _os.environ.get(
    "CIVIC_CLASSIFIER_MODEL", GEMINI_31_PRO_MODEL,
)

logger = logging.getLogger(__name__)


# ---- Pydantic response models -------------------------------------------


_FLOW_VALUES = ["REVENUE", "EXPENDITURE", "TRANSFER", "UNSPECIFIED"]


class _ClassifiedAmount(BaseModel):
    column_header_text: str
    value: float

    @model_validator(mode="before")
    @classmethod
    def _coerce_value(cls, data):
        """Mistral cell text can be '$ 7,500' / '(7,500)' / '-' / ''.
        Normalize to float; treat '-' and '' as None which Pydantic
        will reject — caller drops zero-value cells."""
        if not isinstance(data, dict):
            return data
        v = data.get("value")
        if isinstance(v, str):
            s = v.strip()
            if s in ("", "-", "—", "–", "="):
                data["value"] = 0.0
            else:
                neg = s.startswith("(") and s.endswith(")")
                import re as _re
                cleaned = _re.sub(r"[^\d.\-]", "", s)
                try:
                    f = float(cleaned)
                    data["value"] = -f if neg else f
                except ValueError:
                    data["value"] = 0.0
        return data


class _ClassifiedRow(BaseModel):
    label: str
    path: list[str] = Field(default_factory=list)
    account_code: Optional[str] = None
    flow: str = "EXPENDITURE"  # one of _FLOW_VALUES
    amounts: list[_ClassifiedAmount] = Field(default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def _accept_flat_amount_array(cls, data):
        """Tolerate Flash-Lite/Pro emitting amounts in unexpected shapes:
          (a) flat alternating array [header, value, header, value, ...]
          (b) list of [header, value] 2-tuples
          (c) list of stringified JSON objects '{"column_header_text": ...}'
        """
        if not isinstance(data, dict):
            return data
        amounts = data.get("amounts")
        if not isinstance(amounts, list) or not amounts:
            return data
        # Already objects? leave alone
        if all(isinstance(a, dict) for a in amounts):
            return data
        # Stringified JSON objects (Pro 3.1 sometimes does this with response_schema)
        if all(isinstance(a, str) and a.lstrip().startswith("{") for a in amounts):
            import json as _json
            parsed = []
            for a in amounts:
                try:
                    parsed.append(_json.loads(a))
                except Exception:
                    pass
            if parsed:
                data["amounts"] = parsed
                return data
        # Pairs as [header, value] tuples / 2-lists
        if all(isinstance(a, (list, tuple)) and len(a) == 2 for a in amounts):
            data["amounts"] = [
                {"column_header_text": str(h), "value": v}
                for h, v in amounts
            ]
            return data
        # Flat alternating header/value
        if len(amounts) % 2 == 0 and all(
            isinstance(amounts[i], str) for i in range(0, len(amounts), 2)
        ):
            data["amounts"] = [
                {"column_header_text": str(amounts[i]), "value": amounts[i + 1]}
                for i in range(0, len(amounts), 2)
            ]
            return data
        return data


class _ClassifierOutput(BaseModel):
    rows: list[_ClassifiedRow] = Field(default_factory=list)


# ---- prompt -------------------------------------------------------------


_FUND_CLASSIFY_PROMPT = """You are extracting line items from one fund's budget table in a Vermont municipal annual report. The report's tables have already been read by an OCR system; you receive the cell grid below. Your job: identify each LINE ITEM row (skip headers, totals, and section labels) and emit a typed record per row.

CONTEXT:
  - town_slug: {town_slug}
  - fund_id: {fund_id}
  - fund_canonical_name: "{canonical_name}"
  - fund pages in the report: {page_start}-{page_end}
  - fund_total_row_label (closer row to ignore): "{fund_total_label}"
  - target fiscal year: {target_fy}
  - town meeting date: {town_meeting_date} (today: {today})

COLUMN HEADER MAP (use these exact column_header_text values when emitting amounts):

```
{column_headers_json}
```

CELL GRID (rows of cell strings):

```
{cell_grid_json}
```

CELL TEXT QUIRKS (Mistral OCR markdown tables):
  - Currency: cells often contain `$` and commas, e.g. "$ 7,500" or "$23,150" or "7,500".
  - Negatives: may use accounting parens, e.g. "(150)" = -150.
  - Empty/zero: em-dash "—" or "-" or "=" or blank → treat as 0.
  - Whitespace/punctuation: normalize to single space; strip trailing periods.

WHAT IS A LINE ITEM:
  - A row whose first cell is a specific budget item (e.g. "Highway Crew Salaries", "Health Insurance", "Salt", "Telephone").
  - The row has 1+ numeric columns matching the column header map.
  - It is NOT a section/sub-section heading (heading rows have no values, or only one big aggregate number).
  - It is NOT the fund-total closer row (label starts with "Total"/"Subtotal"/"Net <fund>").
  - It is NOT a sub-section subtotal closer (label "Subtotal: <subsection>").

PATH:
  - When there's a sub-section heading above a group of rows (e.g. "Wages and Benefits", "Highway Equipment", "Debt Service"), emit those rows with `path=["<sub-section>"]`.
  - For rows directly under the fund heading, leave `path=[]`.
  - Do NOT include the fund_canonical_name in path — only sub-sections within the fund.
  - If the source label has an account-code prefix like "01-6-80 Debt Service", strip the prefix and emit the cleaned label; do not double-emit a "code-prefixed" + "stripped" pair.

FLOW (per row — exactly one):
  - REVENUE: money coming IN. Examples: state aid, grants, fee income, fund-balance carryforward, donations, transfer-in receipts. Often appears under a sub-section labeled "Revenues" / "Income" / "Receipts".
  - EXPENDITURE: money going OUT. Examples: salaries, benefits, supplies, contracted services, debt service, capital purchases, appropriations to outside agencies (ambulance, library, etc.).
  - TRANSFER: explicit movement of money between this town's own funds. Labels include "Transfer to <Fund>", "From <Fund>", "Interfund Transfer". TRANSFER rows must NOT be summed with EXPENDITURE — they net to zero across the town.
  - Default to EXPENDITURE when uncertain inside an expense section.

AMOUNTS:
  - Emit one entry per numeric column where this row has a non-blank value.
  - Use the column_header_text exactly as it appears in the COLUMN HEADER MAP above.
  - Set `value` as a number (parsed from the cell). Negatives use a leading `-`.
  - Drop columns where the cell is empty / em-dash / "=" — do NOT emit zero-value entries for blank cells.

ACCOUNT_CODE:
  - If the source row has a leading account-code (e.g. "5200_115 Health Insurance"), set `account_code="5200_115"` and put the cleaned text in `label`.
  - If no account code, leave `account_code` null.

OUTPUT:
A JSON object. CRITICAL: each entry in `amounts` MUST be an object with EXACT keys `column_header_text` (string) and `value` (number) — NOT a flat alternating array of [header, value, header, value, ...] and NOT a 2-element pair. Each amount is its own JSON object. Example:

```
{{
  "rows": [
    {{
      "label": "Highway Crew Salaries",
      "path": [],
      "account_code": null,
      "flow": "EXPENDITURE",
      "amounts": [
        {{"column_header_text": "FY24 Actual", "value": 417156}},
        {{"column_header_text": "FY26 Proposed", "value": 525307}}
      ]
    }}
  ]
}}
```

No prose. Do not collapse `amounts` into a flat array."""


# ---- public API ---------------------------------------------------------


async def classify_fund(
    *,
    town_slug: str,
    fund_id: str,
    canonical_name: str,
    page_start: int,
    page_end: int,
    fund_total_label: str,
    cell_grid: list[list[str]],
    column_headers: list,  # list of _ColumnHeaderEntry-shaped dicts or models
    target_fy: int,
    town_meeting_date,
    reconcile_constraint: Optional[str] = None,
    model: Optional[GenerativeModel] = None,
) -> list[dict]:
    """Returns a list of classified-row dicts (raw — not LineItem yet).

    `column_headers` items must have `column_header_text`, `fiscal_year`,
    `kind`, `is_precomputed_delta` keys (or attributes).
    """
    if model is None:
        model = GenerativeModel(DEFAULT_CLASSIFIER_MODEL_NAME)

    # Normalize column_headers to JSON-serializable dicts
    ch_serial = []
    for ch in column_headers:
        if hasattr(ch, "model_dump"):
            ch_serial.append(ch.model_dump())
        elif isinstance(ch, dict):
            ch_serial.append(ch)
        else:
            # dataclass-like or plain object
            ch_serial.append({
                k: getattr(ch, k)
                for k in ("column_header_text", "fiscal_year", "kind", "is_precomputed_delta")
                if hasattr(ch, k)
            })

    today = __import__("datetime").date.today().isoformat()
    prompt = _FUND_CLASSIFY_PROMPT.format(
        town_slug=town_slug,
        fund_id=fund_id,
        canonical_name=canonical_name,
        page_start=page_start,
        page_end=page_end,
        fund_total_label=fund_total_label or f"Total {canonical_name}",
        target_fy=target_fy,
        town_meeting_date=town_meeting_date.isoformat() if town_meeting_date else "unknown",
        today=today,
        column_headers_json=json.dumps(ch_serial, indent=2)[:8000],
        cell_grid_json=json.dumps(cell_grid)[:60000],
    )
    if reconcile_constraint:
        prompt = (
            prompt
            + "\n\nRECONCILIATION CONSTRAINT (override-priority — read this last):\n"
            + reconcile_constraint
        )

    logger.info(
        "classify_fund(%s/%s, pages=%d-%d, %d cell-rows)",
        town_slug, fund_id, page_start, page_end,
        sum(1 for _ in cell_grid),
    )
    result = await call_gemini_json(
        model=model, parts=[prompt],
        max_output_tokens=32768, response_model=_ClassifierOutput,
    )
    rows_obj = result.rows if isinstance(result, _ClassifierOutput) else _ClassifierOutput.model_validate(result).rows

    # Coerce flow strings to LineItemFlow.values
    out = []
    for r in rows_obj:
        d = r.model_dump()
        flow_str = (d.get("flow") or "EXPENDITURE").upper()
        try:
            d["flow"] = LineItemFlow(f"LINE_ITEM_FLOW_{flow_str}").value
        except ValueError:
            d["flow"] = LineItemFlow.EXPENDITURE.value
        out.append(d)
    return out
