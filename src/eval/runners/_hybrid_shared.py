"""Shared logic for HYB-* runners.

Hybrid pattern (per the plan):
  1. Parser: produces structured cell grids per page (Mistral / Reducto /
     LlamaParse / MinerU 2.5 self-host / DocAI).
  2. Recipe: Pro-vision call over the source PDF produces the recipe
     (page_kinds, fund list with same_table_as_predecessor flags,
     column_header_map, target_fy).
  3. Per-fund classifier: Flash-Lite extracts line items from each
     fund's slice of the parser output. Includes the
     reconciliation-constraint retry loop (up to 3 attempts).
  4. Compose: combine recipe + classified rows → CompactDoc → PublishedBudget.

Skeleton derivation: deterministic regex over the parser cells, looking
for "Total/Subtotal/Net <X>" rows that match a recipe fund_id.
"""
from __future__ import annotations

import logging
from datetime import date as _date
from pathlib import Path
from typing import Optional, Callable, Awaitable

from vertexai.generative_models import GenerativeModel, Part

from classifier import compose, reconcile_loop, skeleton
from classifier._gemini import call_gemini_json, GEMINI_31_PRO_MODEL
from classifier._helpers import LineItemFlow

from .._compact import (
    CompactColumnHeader, CompactFund, CompactLineItem, CompactPageKind,
    CompactDoc, RecipeOnly, RECIPE_PROMPT_TEMPLATE,
    compose_published_from_compact,
)
from ..types import TownFixture

logger = logging.getLogger(__name__)


# ---- recipe stage (Pro vision over source PDF) ----------------------


async def call_pro_recipe(*, fixture: TownFixture) -> CompactDoc:
    """Generate the recipe via Gemini 3.1 Pro on the source PDF.

    Uses the canonical RecipeOnly schema + RECIPE_PROMPT_TEMPLATE from
    eval/_compact.py — same field descriptions and rules as the E2E
    prompt, just without the line_items section.
    """
    pdf_part = Part.from_data(fixture.pdf_path.read_bytes(), mime_type="application/pdf")
    today = _date.today().isoformat()
    prompt = RECIPE_PROMPT_TEMPLATE.format(
        town_name=fixture.town_name, town_slug=fixture.slug,
        target_fy=fixture.fy,
        town_meeting_date=fixture.town_meeting_date.isoformat() if fixture.town_meeting_date else "unknown",
        today=today,
        total_pages=fixture.total_pages,
    )
    model = GenerativeModel(GEMINI_31_PRO_MODEL)
    import os as _os
    _os.environ.setdefault("CIVIC_THINKING_BUDGET", "24576")
    result = await call_gemini_json(
        model=model, parts=[pdf_part, prompt],
        max_output_tokens=65536,
        response_model=RecipeOnly,
        max_thinking=True,
    )
    recipe = result if isinstance(result, RecipeOnly) else RecipeOnly.model_validate(result)
    return CompactDoc(
        page_kinds=recipe.page_kinds, funds=recipe.funds,
        column_header_map=recipe.column_header_map,
        line_items=[], target_fiscal_year=recipe.target_fiscal_year,
    )


# ---- per-fund cell-grid filtering ------------------------------------


def filter_cell_grid_for_fund(
    raw_tables: list[dict],
    *,
    page_start: int, page_end: int,
) -> list[list[str]]:
    """Combine tables on pages page_start..page_end into a single cell grid."""
    grid: list[list[str]] = []
    header_seen = False
    for tbl in raw_tables:
        if (tbl.get("page") or 0) < page_start or (tbl.get("page") or 0) > page_end:
            continue
        rows = tbl.get("rows") or []
        if not rows:
            continue
        if not header_seen:
            grid.extend(rows)
            header_seen = True
        else:
            grid.extend(rows[1:])
    return grid


# ---- top-level hybrid orchestrator ----------------------------------


async def run_hybrid(
    *,
    fixture: TownFixture,
    run_id: str,
    work_dir: Path,
    parser_name: str,
    raw_tables: list[dict],
    parser_cost_usd: float,
    pass_label: str,
    max_concurrency: int = 2,  # 2 in-flight Pro/Flash calls per arch — friendly to Vertex RPM
) -> tuple[dict, dict]:
    """Run the hybrid: Pro recipe + per-fund Flash-Lite classifier.

    Per-fund calls run in parallel (max_concurrency at a time) to fit
    within Cloud Run / Pub/Sub ack-deadline windows. Each fund's
    classify+reconcile is independent.
    """
    import asyncio as _asyncio

    # 1. Recipe
    logger.info("[hybrid:%s] generating Pro recipe over source PDF", parser_name)
    recipe_doc = await call_pro_recipe(fixture=fixture)
    (work_dir / "recipe.json").write_text(recipe_doc.model_dump_json(indent=2))
    logger.info("[hybrid:%s] recipe: %d funds, %d page_kinds, %d cols",
                parser_name, len(recipe_doc.funds),
                len(recipe_doc.page_kinds), len(recipe_doc.column_header_map))

    # 2. Skeleton from parser cells
    sk = skeleton.derive_skeleton_from_mistral(
        raw_tables=raw_tables,
        recipe_funds=recipe_doc.funds,
        town_slug=fixture.slug, fiscal_year=fixture.fy,
    )

    # 3. Per-fund classify + reconcile — fan out
    sem = _asyncio.Semaphore(max_concurrency)

    async def _process_fund(f) -> dict:
        fid = f.fund_id
        cell_grid = filter_cell_grid_for_fund(
            raw_tables, page_start=f.page_start, page_end=f.page_end,
        )
        if not cell_grid:
            return {"fund_id": fid, "skipped": True, "reason": "empty cell grid",
                     "_lines": []}
        async with sem:
            try:
                lines, recon = await reconcile_loop.run_with_reconciliation(
                    town_slug=fixture.slug,
                    fund_id=fid,
                    canonical_name=f.canonical_name,
                    page_start=f.page_start, page_end=f.page_end,
                    fund_total_label=f.fund_total_row_label or f"Total {f.canonical_name}",
                    cell_grid=cell_grid,
                    column_map=recipe_doc.column_header_map,
                    target_fy=recipe_doc.target_fiscal_year,
                    town_meeting_date=fixture.town_meeting_date,
                    skeleton=sk,
                    run_id=run_id,
                )
            except Exception as e:
                logger.exception("[hybrid:%s] fund=%s failed: %s", parser_name, fid, e)
                return {"fund_id": fid, "skipped": True,
                         "reason": f"exception: {type(e).__name__}: {e}",
                         "_lines": []}
        return {"fund_id": fid, "canonical_name": f.canonical_name,
                "n_lines": len(lines), "passed": recon.passed,
                "delta_pct": recon.deltaPct, "attempts": recon.attempts,
                "note": recon.note, "_lines": lines, "_fund_obj": f}

    fund_outcomes = await _asyncio.gather(*[_process_fund(f) for f in recipe_doc.funds])

    # Re-collate fund_outcomes into all_rows_by_fund + fund_results.
    all_rows_by_fund: dict[str, list[dict]] = {}
    fund_results: list[dict] = []
    for outcome in fund_outcomes:
        fid = outcome["fund_id"]
        lines = outcome.pop("_lines", [])
        outcome.pop("_fund_obj", None)
        if outcome.get("skipped"):
            fund_results.append(outcome)
            continue
        # `lines` are LineItem dicts already from reconcile_loop; re-key into
        # compact rows so compose_published_from_compact produces the
        # canonical PublishedBudget shape.
        for li in lines:
            row = {
                "label": li["label"],
                "path": list(li.get("path") or []),
                "account_code": li.get("accountCode"),
                "flow": (li.get("flow") or LineItemFlow.EXPENDITURE.value).replace(
                    "LINE_ITEM_FLOW_", ""
                ),
                "amounts": [],
            }
            for a in li.get("amounts") or []:
                target_text = next(
                    (ch.column_header_text for ch in recipe_doc.column_header_map
                     if ch.fiscal_year == a["fiscalYear"] and ch.kind == a["kind"]),
                    f"FY{a['fiscalYear']} {a['kind']}",
                )
                row["amounts"].append({"column_header_text": target_text,
                                       "value": a["value"]})
            all_rows_by_fund.setdefault(fid, []).append(row)
        fund_results.append(outcome)

    # 4. Compose CompactDoc
    compact_lines: list[CompactLineItem] = []
    for fid, rows in all_rows_by_fund.items():
        for r in rows:
            compact_lines.append(CompactLineItem.model_validate({
                "fund_id": fid,
                "path": r["path"],
                "label": r["label"],
                "account_code": r["account_code"],
                "flow": r["flow"],
                "amounts": r["amounts"],
            }))

    compact = CompactDoc(
        page_kinds=recipe_doc.page_kinds,
        funds=recipe_doc.funds,
        column_header_map=recipe_doc.column_header_map,
        line_items=compact_lines,
        target_fiscal_year=recipe_doc.target_fiscal_year,
    )
    (work_dir / "compact.json").write_text(compact.model_dump_json(indent=2))

    published = compose_published_from_compact(
        compact=compact, town_slug=fixture.slug, town_name=fixture.town_name,
        run_id=run_id, model_name=f"{parser_name}+pro-recipe+flash-lite-classifier",
        pass_label=pass_label,
    )
    (work_dir / "fund_results.json").write_text(__import__("json").dumps(
        fund_results, indent=2, default=str
    ))
    extras = {
        "cost_usd": round(parser_cost_usd + 0.4 + 0.6, 2),  # parser + Pro recipe + Flash-Lite
        "n_funds_compact": len(compact.funds),
        "n_line_items_compact": len(compact.line_items),
        "fund_pass_count": sum(1 for r in fund_results if r.get("passed")),
        "fund_fail_count": sum(1 for r in fund_results if r.get("passed") is False),
        "fund_skip_count": sum(1 for r in fund_results if r.get("skipped")),
    }
    return published, extras
