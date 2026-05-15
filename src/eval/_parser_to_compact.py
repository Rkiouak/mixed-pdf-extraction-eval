"""Convert structured parser output (Markdown/HTML/cell grids) → CompactDoc.

Used by MID-* / COMM-* / DEC-* runners that produce structured-but-not-
PublishedBudget output. A thin Flash-Lite call reads the structured
parser output and emits a CompactDoc directly.

Distinct from the HYB-* pattern which uses a Pro vision recipe call
over the source PDF (not the parser output).
"""
from __future__ import annotations

import json
import logging
from datetime import date as _date

from vertexai.generative_models import GenerativeModel

from classifier._gemini import call_gemini_json, GEMINI_31_FLASH_LITE_MODEL, GEMINI_31_PRO_MODEL

from ._compact import CompactDoc

logger = logging.getLogger(__name__)


_PROMPT = """You are reading a Vermont municipal budget document that has already been parsed by an OCR system. Your job is to convert the parser output into a structured CompactDoc with every line item, fund, page kind, and column header classified.

CONTEXT:
- town: {town_name}, VT (slug: {town_slug})
- target fiscal year: {target_fy}
- town meeting date: {town_meeting_date} (today: {today})
- total pages: {total_pages}
- parser source: {parser_name}

PARSER OUTPUT (structured Markdown / HTML / text):

```
{parser_text}
```

OUTPUT — produce a JSON object with the same field semantics as a vision-LM extraction:

1. `page_kinds` — every page tagged BUDGET_TABLE | TAX_BILL | TAX_RATE | LIBRARY_BUDGET | WARRANT | NARRATIVE | OTHER
2. `funds` — every distinct fund. Use the same definition: department/program-level block whose closer is "Total <X>" / "Net <X>" with multi-FY columns. Mark `same_table_as_predecessor=true` for funds that share a single physical OCR table block with the previous fund.
3. `column_header_map` — each distinct numeric column header → (fiscal_year, kind). Date-aware:
   * future FY column AND town_meeting_date > today: AMOUNT_KIND_PROPOSED
   * town_meeting_date < today (post-vote): AMOUNT_KIND_ADOPTED
   * past/current: AMOUNT_KIND_ADOPTED
4. `line_items` — every line item: fund_id, path (sub_section if present), label, account_code, flow, amounts list, page, raw_text. Skip totals and section headers; emit only real line items.
5. `target_fiscal_year` — highest fiscal_year column with kind PROPOSED or ADOPTED.

CRITICAL: do NOT collapse multi-fund pages into a single fund. Each "Total <Department>" closer indicates a separate fund.

Return ONLY the JSON object."""


async def parser_text_to_compact(
    *,
    parser_text: str,
    parser_name: str,
    town_slug: str,
    town_name: str,
    target_fy: int,
    town_meeting_date,
    total_pages: int,
    model_name: str = GEMINI_31_PRO_MODEL,
) -> CompactDoc:
    """Convert structured parser output into a CompactDoc via one LLM call.

    Defaults to Pro because Flash-Lite was empirically non-deterministic
    on the recipe stage. Caller can override with model_name.
    """
    today = _date.today().isoformat()
    # Truncate aggressively if the parser output is huge — Pro/Flash-Lite
    # both have 1M context but we don't want to spend tokens on cruft.
    truncated = parser_text[:600_000]
    if len(parser_text) > 600_000:
        logger.warning(
            "parser output truncated from %d to 600k chars",
            len(parser_text),
        )
    prompt = _PROMPT.format(
        town_name=town_name, town_slug=town_slug,
        target_fy=target_fy,
        town_meeting_date=town_meeting_date.isoformat() if town_meeting_date else "unknown",
        today=today,
        total_pages=total_pages,
        parser_name=parser_name,
        parser_text=truncated,
    )

    model = GenerativeModel(model_name)
    logger.info("[parser->compact] %s/%d via %s (%d chars)",
                town_slug, target_fy, model_name, len(truncated))
    result = await call_gemini_json(
        model=model, parts=[prompt],
        max_output_tokens=65536,
        response_model=CompactDoc,
        max_thinking=True,
    )
    if isinstance(result, CompactDoc):
        return result
    return CompactDoc.model_validate(result)
