"""Shared compact-extraction shape for end-to-end and hybrid runners.

Token-budget reality: a frontier vLM can't emit a full PublishedBudget
(248 line items × hundreds of tokens each ≈ 50-80k output tokens) in
one call. Instead we ask for a compact shape and post-expand it into
PublishedBudget via classifier.compose.

Two schemas exposed here:
  - CompactDoc: full extraction (recipe + line_items)
  - RecipeOnly: recipe stage only (no line_items field exposed)

Both are parameterized — no town-specific content baked in. The prompt
template takes (town_name, town_slug, target_fy, town_meeting_date,
today, total_pages) as inputs.
"""
from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field, model_validator


_AMOUNT_KIND_VALUES = [
    "AMOUNT_KIND_ACTUAL", "AMOUNT_KIND_ADOPTED", "AMOUNT_KIND_PROPOSED",
    "AMOUNT_KIND_REQUESTED", "AMOUNT_KIND_AMENDED", "AMOUNT_KIND_ESTIMATED",
    "AMOUNT_KIND_ENCUMBERED",
]
_FLOW_VALUES = ["REVENUE", "EXPENDITURE", "TRANSFER", "UNSPECIFIED"]
_PAGE_KIND_VALUES = ["BUDGET_TABLE", "WARRANT", "NARRATIVE",
                     "TAX_RATE", "TAX_BILL", "LIBRARY_BUDGET", "OTHER"]


class CompactPageKind(BaseModel):
    page: int = Field(..., description="1-indexed page number in the source document")
    kind: str = Field(
        ...,
        description="One of: BUDGET_TABLE | TAX_BILL | TAX_RATE | LIBRARY_BUDGET | WARRANT | NARRATIVE | OTHER",
    )


class CompactColumnHeader(BaseModel):
    column_header_text: str = Field(
        ...,
        description="Exact column-header text as printed (e.g. '2026 Budget', 'FY24 Actual')",
    )
    fiscal_year: int = Field(
        ge=2010, le=2050,
        description="Fiscal year this column refers to. For two-digit notations like 'FY25' expand to 2025; for 'FY24/25' use the END year.",
    )
    kind: str = Field(
        ...,
        description="One of AMOUNT_KIND_ACTUAL | AMOUNT_KIND_ADOPTED | AMOUNT_KIND_PROPOSED | AMOUNT_KIND_REQUESTED | AMOUNT_KIND_AMENDED | AMOUNT_KIND_ESTIMATED | AMOUNT_KIND_ENCUMBERED",
    )
    is_precomputed_delta: bool = Field(
        False,
        description="True for delta columns ('$ Change', '% Change', 'Variance'). For deltas, fiscal_year is the lower of the two compared years.",
    )


class CompactFund(BaseModel):
    fund_id: str = Field(
        ...,
        description="lower_snake_case slug derived from canonical_name, e.g. 'town_clerk', 'highway', 'fire_department'",
    )
    canonical_name: str = Field(
        ...,
        description="As printed in the report's heading (e.g. 'Highway', 'Fire Department')",
    )
    page_start: int = Field(..., description="1-indexed first page of the fund's budget table")
    page_end: int = Field(..., description="1-indexed last page of the fund's budget table")
    fund_total_row_label: str = Field(
        ...,
        description="Literal label of the closer row, e.g. 'Total Highway' or 'Net Town Clerk'",
    )
    fund_total_kind: str = Field(
        "GROSS",
        description="GROSS for 'Total <X>'; NET for 'Net <X>' — NET rows are derived (Gross minus revenues), don't double-count them downstream",
    )
    parent_section: Optional[str] = Field(
        None,
        description="Optional ALL-CAPS umbrella heading grouping multiple funds (e.g. 'GENERAL GOVERNMENT', 'PUBLIC SAFETY'). null if none.",
    )
    same_table_as_predecessor: bool = Field(
        False,
        description="True iff this fund shares a SINGLE PHYSICAL OCR table block with the immediately previous fund in the list (because both are on the same page in the same continuous table). Downstream uses this to slice the cell grid by row range, not by page boundary.",
    )


class CompactAmount(BaseModel):
    column_header_text: str = Field(
        ...,
        description="MUST exactly match a column_header_text from the column_header_map",
    )
    value: float = Field(
        ...,
        description="Numeric value. Negatives use leading '-' (e.g. -150). Drop entries for blank/em-dash/'-' cells.",
    )

    @model_validator(mode="before")
    @classmethod
    def _coerce_value(cls, data):
        if not isinstance(data, dict):
            return data
        v = data.get("value")
        if isinstance(v, str):
            s = v.strip()
            if s in ("", "-", "—", "–", "="):
                data["value"] = 0.0
            else:
                import re
                neg = s.startswith("(") and s.endswith(")")
                cleaned = re.sub(r"[^\d.\-]", "", s)
                try:
                    f = float(cleaned)
                    data["value"] = -f if neg else f
                except ValueError:
                    data["value"] = 0.0
        return data


class CompactLineItem(BaseModel):
    fund_id: str = Field(
        ...,
        description="MUST match one fund_id from the funds list above",
    )
    path: list[str] = Field(
        default_factory=list,
        description="Sub-section heading path within the fund (e.g. ['Wages and Benefits'] for Highway crew salaries). Empty list for rows directly under the fund heading. Do NOT include the fund canonical_name in path.",
    )
    label: str = Field(
        ...,
        description="The line item's printed label, cleaned: no account-code prefix, no trailing periods",
    )
    account_code: Optional[str] = Field(
        None,
        description="Account-code prefix if the source row had one (e.g. '5200_115' for '5200_115 Health Insurance'). null otherwise.",
    )
    flow: str = Field(
        "EXPENDITURE",
        description="REVENUE | EXPENDITURE | TRANSFER | UNSPECIFIED. Default EXPENDITURE inside expense funds. TRANSFER for inter-fund movements like 'Transfer to Reserve Fund'. REVENUE for inflows.",
    )
    amounts: list[CompactAmount] = Field(
        default_factory=list,
        description="One entry per numeric column where this row has a non-blank value. Drop zero/em-dash/'-'/blank cells.",
    )
    page: Optional[int] = Field(
        None,
        description="1-indexed page where the row appears in the source PDF",
    )

    @model_validator(mode="before")
    @classmethod
    def _accept_alt_amount_shapes(cls, data):
        """Tolerate model emitting amounts as flat arrays or stringified objects."""
        if not isinstance(data, dict):
            return data
        amounts = data.get("amounts")
        if not isinstance(amounts, list) or not amounts:
            return data
        if all(isinstance(a, dict) for a in amounts):
            return data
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
        if all(isinstance(a, (list, tuple)) and len(a) == 2 for a in amounts):
            data["amounts"] = [
                {"column_header_text": str(h), "value": v} for h, v in amounts
            ]
            return data
        if (len(amounts) % 2 == 0
                and all(isinstance(amounts[i], str) for i in range(0, len(amounts), 2))):
            data["amounts"] = [
                {"column_header_text": str(amounts[i]), "value": amounts[i + 1]}
                for i in range(0, len(amounts), 2)
            ]
            return data
        return data


class CompactDoc(BaseModel):
    page_kinds: list[CompactPageKind] = Field(
        default_factory=list,
        description="Per-page classification of EVERY page in the document",
    )
    funds: list[CompactFund] = Field(
        default_factory=list,
        description="Every distinct fund in the budget — Vermont towns typically have 5-30 funds",
    )
    column_header_map: list[CompactColumnHeader] = Field(
        default_factory=list,
        description="Each distinct numeric column header seen across the budget tables",
    )
    line_items: list[CompactLineItem] = Field(
        default_factory=list,
        description="EVERY individual line item in EVERY fund's budget table — typically 100-300 for a Vermont town report",
    )
    target_fiscal_year: int = Field(
        ge=2010, le=2050,
        description="The FY whose column the public site treats as 'this year's budget' (highest fiscal_year column with kind PROPOSED or ADOPTED)",
    )


class RecipeOnly(BaseModel):
    """Recipe-only schema for the recipe stage of hybrid runners.
    Schema deliberately omits line_items so the model doesn't try to fill them.
    """
    page_kinds: list[CompactPageKind] = Field(
        default_factory=list,
        description="Per-page classification of EVERY page in the document",
    )
    funds: list[CompactFund] = Field(
        default_factory=list,
        description="Every distinct fund in the budget — Vermont towns typically have 5-30 funds",
    )
    column_header_map: list[CompactColumnHeader] = Field(
        default_factory=list,
        description="Each distinct numeric column header seen across the budget tables",
    )
    target_fiscal_year: int = Field(
        ge=2010, le=2050,
        description="The FY whose column the public site treats as 'this year's budget'",
    )


# ---- prompt templates -------------------------------------------------


_RULES_BLOCK = """RULES (apply in order):

A. PAGE CLASSIFICATION (page_kinds).
   Tag every 1-indexed page as exactly one of:
     BUDGET_TABLE — multi-year budget tables with line items
     TAX_BILL — tax statements / delinquent-tax tables
     TAX_RATE — explicit tax-rate breakdown / grand list / CLA
     LIBRARY_BUDGET — library or special-fund budget table that's NOT the main town budget
     WARRANT — town-meeting warrant articles (numbered articles, voted on)
     NARRATIVE — selectboard letter, department reports, photos, statements
     OTHER — cover, ToC, blank, index

B. FUND IDENTIFICATION (funds).
   A "fund" is a department-or-program-level budget block whose closer is a row
   labeled "Total <Name>" / "Net <Name>" / "Subtotal: <Name>" with VALUES IN
   MULTIPLE FY COLUMNS. The fund must be referenced as a top-level rollup line
   in the town's overall budget summary.

   CRITICAL HIERARCHY: if a single physical page contains MULTIPLE departments
   laid out in one continuous table separated by ALL-CAPS sub-headings (e.g.
   "SELECTBOARD:", "TOWN ADMINISTRATOR:", "TOWN CLERK:" all on one page), each
   department is its OWN fund — do NOT collapse them. Set
   same_table_as_predecessor=true on funds 2..N within that page so the
   downstream pipeline knows to slice the cell grid by row range.

   For each fund:
     - fund_id: lower_snake_case slug from canonical_name
     - canonical_name: as printed in the report
     - page_start / page_end: 1-indexed
     - fund_total_row_label: literal closer row text
     - fund_total_kind: GROSS for "Total <X>"; NET for "Net <X>"
     - parent_section: optional ALL-CAPS umbrella heading; null if none
     - same_table_as_predecessor: per the rule above

C. COLUMN HEADER MAP (column_header_map).
   For every distinct numeric column header in budget tables, classify by
   (fiscal_year, kind). Date-aware AMOUNT_KIND rules:
     - "Actual" / "YTD" → AMOUNT_KIND_ACTUAL
     - "Encumbered" → AMOUNT_KIND_ENCUMBERED
     - "Estimated" → AMOUNT_KIND_ESTIMATED
     - "Amended" / "Revised" → AMOUNT_KIND_AMENDED
     - "Requested" → AMOUNT_KIND_REQUESTED
     - "Budget" / "Adopted" / "Proposed" / "Appropriation":
        * future FY column AND town_meeting_date is unknown OR > today: AMOUNT_KIND_PROPOSED
        * town_meeting_date < today (post-vote): AMOUNT_KIND_ADOPTED
        * past/current FY budget: AMOUNT_KIND_ADOPTED
     - "$ Change" / "% Change" / "Variance": is_precomputed_delta=true;
        fiscal_year = lower of compared years.

D. TARGET FISCAL YEAR (target_fiscal_year).
   Pick the highest fiscal_year column whose kind is PROPOSED or ADOPTED."""


_LINE_ITEMS_BLOCK = """E. LINE ITEMS (line_items).
   EVERY individual line item in EVERY fund's budget table.

   Skip ONLY:
     - column-header rows
     - fund-total rows ("Total X" / "Net X" / "Subtotal: X")
     - pure sub-section header rows (no numeric values)

   Every other budget-table row with at least one numeric value MUST appear here.
   Vermont towns typically have 100-300 line items. If you emit fewer than ~80
   line items for a 60+ page town report, you have skipped real data.

   For each row:
     - fund_id: MUST match a fund_id from the funds list above
     - path: sub-section path if present (e.g. ["Wages and Benefits"]). Empty list if directly under fund heading.
     - label: cleaned line text, no account-code prefix, no trailing periods
     - account_code: account-code prefix if present (e.g. "5200_115"). null otherwise.
     - flow: REVENUE | EXPENDITURE | TRANSFER | UNSPECIFIED
     - amounts: ONE entry per numeric column with a non-blank value. column_header_text MUST exactly match column_header_map. Drop zero/em-dash/blank cells.
     - page: 1-indexed page where the row appears
   amounts is a list of OBJECTS each with column_header_text and value — NOT
   a flat array, NOT a stringified JSON, NOT a dict-of-dicts. Each amount is
   its own JSON object."""


_CONTEXT_BLOCK = """CONTEXT:
- town: {town_name}, VT (slug: {town_slug})
- target fiscal year: {target_fy}
- town meeting date: {town_meeting_date} (today: {today})
- total pages: {total_pages}
"""


# Full E2E prompt: recipe + line_items
SHARED_PROMPT_TEMPLATE = (
    "You are reading a Vermont municipal annual report PDF and producing a "
    "structured extraction of every budget line item, suitable for a public "
    "budget-transparency website.\n\n"
    + _CONTEXT_BLOCK
    + "\n" + _RULES_BLOCK + "\n\n"
    + _LINE_ITEMS_BLOCK
    + "\n\nReturn ONLY the structured object."
)

# Recipe-only prompt: omits line_items entirely
RECIPE_PROMPT_TEMPLATE = (
    "You are reading a Vermont municipal annual report PDF and producing a "
    "structured \"recipe\" — page kinds, fund list, column header map, and "
    "target fiscal year — so a downstream pipeline can extract line items "
    "per fund.\n\n"
    + _CONTEXT_BLOCK
    + "\n" + _RULES_BLOCK
    + "\n\nReturn ONLY the structured object."
)


# ---- composer to PublishedBudget --------------------------------------


def compose_published_from_compact(
    *,
    compact: CompactDoc,
    town_slug: str,
    town_name: str,
    run_id: str,
    model_name: str = "unknown",
    pass_label: str = "e2e",
) -> dict:
    """Convert CompactDoc → PublishedBudget JSON dict matching the
    production schema. Reuses classifier.compose helpers.
    """
    from classifier import compose as _compose
    from classifier._helpers import LineItemFlow

    classified_rows_by_fund: dict[str, list[dict]] = {}
    for li in compact.line_items:
        flow_str = (li.flow or "EXPENDITURE").upper()
        try:
            flow = LineItemFlow(f"LINE_ITEM_FLOW_{flow_str}").value
        except ValueError:
            flow = LineItemFlow.EXPENDITURE.value
        classified_rows_by_fund.setdefault(li.fund_id, []).append({
            "label": li.label,
            "path": list(li.path or []),
            "account_code": li.account_code,
            "flow": flow,
            "amounts": [a.model_dump() for a in li.amounts],
        })

    line_items = _compose.compose_line_items(
        classified_rows_by_fund=classified_rows_by_fund,
        column_map=compact.column_header_map,
        target_fy=compact.target_fiscal_year,
        town_slug=town_slug,
        run_id=run_id,
    )
    for li in line_items:
        li["extraction"]["model"] = model_name
        li["extraction"]["passLabel"] = pass_label
        for compact_li in compact.line_items:
            if (compact_li.fund_id == li["fundId"]
                    and compact_li.label == li["label"]
                    and compact_li.page):
                li["source"] = {
                    "page": compact_li.page,
                    "rawText": None,
                    "cellRef": None, "region": None, "sourceDocIndex": 0,
                }
                break

    funds = _compose.compose_funds(
        recipe_funds=compact.funds,
        line_items=line_items,
        town_slug=town_slug,
        target_fy=compact.target_fiscal_year,
        run_id=run_id,
    )
    for f in funds:
        f["extraction"]["model"] = model_name
        f["extraction"]["passLabel"] = pass_label

    return _compose.compose_published_budget(
        town_slug=town_slug, town_name=town_name,
        fiscal_year=compact.target_fiscal_year,
        funds=funds, line_items=line_items, run_id=run_id,
    )
