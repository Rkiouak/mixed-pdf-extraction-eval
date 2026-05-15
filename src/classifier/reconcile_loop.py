"""Per-fund reconcile loop: classify → compose → reconcile → retry.

Up to MAX_ATTEMPTS attempts. After exhaustion, marks all of the fund's
LineItems with a review.flagReasons entry indicating the arithmetic
mismatch couldn't be resolved.
"""
from __future__ import annotations

import logging
from datetime import date
from typing import Optional

from classifier import compose, flash_lite
from classifier._helpers import (
    Skeleton, ReconciliationResult,
    apply_date_aware_amount_kind, classify_flows_rule_only,
    reconcile_fund, reconciliation_constraint_text,
)

logger = logging.getLogger(__name__)

MAX_ATTEMPTS = 3


async def run_with_reconciliation(
    *,
    town_slug: str,
    fund_id: str,
    canonical_name: str,
    page_start: int,
    page_end: int,
    fund_total_label: str,
    cell_grid: list[list[str]],
    column_map: list,
    target_fy: int,
    town_meeting_date: Optional[date],
    skeleton: Skeleton,
    run_id: str,
) -> tuple[list[dict], ReconciliationResult]:
    """Run the classifier+compose+reconcile cycle for one fund.
    Returns (line_items, final_reconciliation_result)."""
    last_result: Optional[ReconciliationResult] = None
    last_lines: list[dict] = []
    constraint: Optional[str] = None

    for attempt in range(1, MAX_ATTEMPTS + 1):
        classified = await flash_lite.classify_fund(
            town_slug=town_slug,
            fund_id=fund_id,
            canonical_name=canonical_name,
            page_start=page_start,
            page_end=page_end,
            fund_total_label=fund_total_label,
            cell_grid=cell_grid,
            column_headers=column_map,
            target_fy=target_fy,
            town_meeting_date=town_meeting_date,
            reconcile_constraint=constraint,
        )

        # Compose into LineItem dicts (this fund only)
        per_fund_lines = compose.compose_line_items(
            classified_rows_by_fund={fund_id: classified},
            column_map=column_map,
            target_fy=target_fy,
            town_slug=town_slug,
            run_id=run_id,
        )

        # Apply rule-based flow classifier to backfill anything UNSPECIFIED
        classify_flows_rule_only(per_fund_lines)
        # Date-aware AMOUNT_KIND override
        apply_date_aware_amount_kind(
            line_items=per_fund_lines,
            target_fiscal_year=target_fy,
            town_meeting_date=town_meeting_date,
        )

        result = reconcile_fund(
            fund_id=fund_id, fiscal_year=target_fy,
            line_items=per_fund_lines, skeleton=skeleton,
        )
        result.attempts = attempt
        last_result = result
        last_lines = per_fund_lines

        if result.passed:
            logger.info(
                "[%s] fund=%s attempt=%d passed: %s",
                town_slug, fund_id, attempt, result.note,
            )
            return per_fund_lines, result

        if attempt >= MAX_ATTEMPTS or result.printedTotal is None:
            break

        constraint = reconciliation_constraint_text(
            fund_id=fund_id, fiscal_year=target_fy,
            extracted_sum=result.extractedSum,
            printed_total=result.printedTotal,
        )
        logger.info(
            "[%s] fund=%s attempt=%d FAILED (delta=%.2f%%); retrying with constraint",
            town_slug, fund_id, attempt, (result.deltaPct or 0) * 100,
        )

    # Out of attempts; flag every line for human review
    for li in last_lines:
        li["review"] = {
            "status": "REVIEW_STATUS_FLAGGED",
            "flagReasons": ["FLAG_REASON_ARITHMETIC_MISMATCH"],
            "notes": (
                f"Reconciliation failed after {MAX_ATTEMPTS} attempts: "
                f"{last_result.note if last_result else 'no result'}"
            ),
        }
    return last_lines, last_result
