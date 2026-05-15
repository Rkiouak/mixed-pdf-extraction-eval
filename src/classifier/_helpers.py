"""Helpers lifted verbatim from the production backend so the pilot is
standalone (no backend import required at runtime).

Sources:
  - services/civic_extract.py        — _slug, _compute_fund_totals,
                                        _normalize_path, _ACCOUNT_CODE_PREFIX
  - services/civic_skeleton.py       — apply_date_aware_amount_kind,
                                        sum_expenditure_at_fy,
                                        skeleton_total_for_fund,
                                        pick_target_fy_amount,
                                        reconcile_fund,
                                        reconciliation_constraint_text,
                                        ReconciliationResult,
                                        Skeleton, SkeletonRow,
                                        SkeletonAmount, SkeletonRowKind,
                                        _TRANSFER_KEYWORDS,
                                        _REVENUE_PATH_HEADS,
                                        _REVENUE_LABELS,
                                        _classify_by_rule

Everything is pure Python over LineItem-shaped *dicts* (not Pydantic
models) — the pilot deliberately works with dicts to avoid pulling in
the backend's full schema package. Field names match the schema 1:1.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from datetime import date
from enum import Enum
from typing import Any, Iterable, Optional

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Enums (mirror schemas/civic.py)
# ---------------------------------------------------------------------------


class AmountKind(str, Enum):
    UNSPECIFIED = "AMOUNT_KIND_UNSPECIFIED"
    ACTUAL = "AMOUNT_KIND_ACTUAL"
    ADOPTED = "AMOUNT_KIND_ADOPTED"
    AMENDED = "AMOUNT_KIND_AMENDED"
    PROPOSED = "AMOUNT_KIND_PROPOSED"
    REQUESTED = "AMOUNT_KIND_REQUESTED"
    ESTIMATED = "AMOUNT_KIND_ESTIMATED"
    ENCUMBERED = "AMOUNT_KIND_ENCUMBERED"


class LineItemFlow(str, Enum):
    UNSPECIFIED = "LINE_ITEM_FLOW_UNSPECIFIED"
    REVENUE = "LINE_ITEM_FLOW_REVENUE"
    EXPENDITURE = "LINE_ITEM_FLOW_EXPENDITURE"
    TRANSFER = "LINE_ITEM_FLOW_TRANSFER"


class LineItemCategory(str, Enum):
    UNSPECIFIED = "LINE_ITEM_CATEGORY_UNSPECIFIED"
    WAGES = "LINE_ITEM_CATEGORY_WAGES"
    BENEFITS = "LINE_ITEM_CATEGORY_BENEFITS"
    ROAD_MAINTENANCE = "LINE_ITEM_CATEGORY_ROAD_MAINTENANCE"
    UTILITIES = "LINE_ITEM_CATEGORY_UTILITIES"
    INSURANCE = "LINE_ITEM_CATEGORY_INSURANCE"
    DEBT_SERVICE = "LINE_ITEM_CATEGORY_DEBT_SERVICE"
    CONTRACTED = "LINE_ITEM_CATEGORY_CONTRACTED"
    SUPPLIES = "LINE_ITEM_CATEGORY_SUPPLIES"
    CAPITAL = "LINE_ITEM_CATEGORY_CAPITAL"
    APPROPRIATION = "LINE_ITEM_CATEGORY_APPROPRIATION"
    TAXES_FEES = "LINE_ITEM_CATEGORY_TAXES_FEES"
    OTHER = "LINE_ITEM_CATEGORY_OTHER"


class SkeletonRowKind(str, Enum):
    UNSPECIFIED = "SKELETON_ROW_KIND_UNSPECIFIED"
    GRAND_TOTAL = "SKELETON_ROW_KIND_GRAND_TOTAL"
    FUND_TOTAL = "SKELETON_ROW_KIND_FUND_TOTAL"
    SUBTOTAL = "SKELETON_ROW_KIND_SUBTOTAL"
    REVENUE_TOTAL = "SKELETON_ROW_KIND_REVENUE_TOTAL"


# ---------------------------------------------------------------------------
# Skeleton dataclasses (mirror schemas/civic.py Pydantic versions)
# ---------------------------------------------------------------------------


@dataclass
class SkeletonAmount:
    columnHeaderText: str
    value: float


@dataclass
class SkeletonRow:
    label: str
    page: int
    fundIdHint: Optional[str] = None
    rowKind: SkeletonRowKind = SkeletonRowKind.UNSPECIFIED
    amounts: list[SkeletonAmount] = field(default_factory=list)
    rawText: Optional[str] = None


@dataclass
class Skeleton:
    townSlug: str
    fiscalYear: int
    rows: list[SkeletonRow] = field(default_factory=list)


@dataclass
class ReconciliationResult:
    fundId: str
    targetFiscalYear: int
    extractedSum: float
    passed: bool
    printedTotal: Optional[float] = None
    deltaPct: Optional[float] = None
    attempts: int = 1
    note: Optional[str] = None


# ---------------------------------------------------------------------------
# _slug + path normalization (from services/civic_extract.py)
# ---------------------------------------------------------------------------


def _slug(text: str) -> str:
    """Crude URL-safe slug. Used to construct LineItem.id deterministically."""
    s = (text or "").strip().lower()
    s = re.sub(r"[^a-z0-9]+", "_", s)
    s = s.strip("_")
    return s or "unknown"


_ACCOUNT_CODE_PREFIX = re.compile(r"^\d+(?:[-.]\d+)*\s+")


def _normalize_path_segment(p: str) -> str:
    """Strip a leading chart-of-accounts prefix ('01-6-80 ') from a path segment."""
    if not p:
        return ""
    return _ACCOUNT_CODE_PREFIX.sub("", p.strip()).lower()


def _normalize_path(path: list[str]) -> tuple[str, ...]:
    return tuple(_normalize_path_segment(p) for p in (path or []))


# ---------------------------------------------------------------------------
# _compute_fund_totals (from services/civic_extract.py)
# ---------------------------------------------------------------------------


def _compute_fund_totals(fund_lines: list[dict]) -> dict:
    """Roll up a fund's line items into a FundTotals dict shaped to match
    the schema's `Fund.totals` field. fund_lines is a list of LineItem
    dicts (not Pydantic models) — each has `amounts: list[{fiscalYear,
    kind, value}]`."""
    bucket: dict[tuple[int, str], float] = {}
    line_count = 0
    for li in fund_lines:
        line_count += 1
        for a in (li.get("amounts") or []):
            v = a.get("value")
            if v is None:
                continue
            key = (int(a.get("fiscalYear")), str(a.get("kind") or AmountKind.UNSPECIFIED.value))
            bucket[key] = bucket.get(key, 0.0) + float(v)
    by_year = [
        {"fiscalYear": fy, "kind": kind, "value": val}
        for (fy, kind), val in sorted(bucket.items(), key=lambda kv: (kv[0][0], kv[0][1]))
    ]
    return {"byYear": by_year, "lineCount": line_count}


# ---------------------------------------------------------------------------
# Skeleton lookups + arithmetic (from services/civic_skeleton.py)
# ---------------------------------------------------------------------------


def skeleton_total_for_fund(skeleton: Skeleton, fund_id: str) -> Optional[SkeletonRow]:
    if not skeleton or not skeleton.rows:
        return None
    candidates = [
        r for r in skeleton.rows
        if r.rowKind == SkeletonRowKind.FUND_TOTAL
        and (r.fundIdHint or "").lower() == fund_id.lower()
    ]
    return candidates[0] if candidates else None


_PROPOSED_KEYWORDS = re.compile(r"propose|adopted|budget|appropri", re.IGNORECASE)


def pick_target_fy_amount(row: SkeletonRow, target_fy: int) -> Optional[float]:
    if not row.amounts:
        return None
    fy_str_short = str(target_fy % 100)
    fy_str_long = str(target_fy)
    candidates = []
    for a in row.amounts:
        h = a.columnHeaderText or ""
        if (fy_str_short in h or fy_str_long in h) and _PROPOSED_KEYWORDS.search(h):
            candidates.append(a)
    if candidates:
        return float(candidates[0].value)
    return float(max(a.value for a in row.amounts))


def sum_expenditure_at_fy(line_items: list[dict], fund_id: str, fy: int) -> float:
    total = 0.0
    for li in line_items:
        if li.get("fundId") != fund_id:
            continue
        flow = li.get("flow") or LineItemFlow.UNSPECIFIED.value
        if flow in (LineItemFlow.REVENUE.value, LineItemFlow.TRANSFER.value):
            continue
        for a in (li.get("amounts") or []):
            if int(a.get("fiscalYear", -1)) == fy and a.get("value") is not None:
                total += float(a["value"])
                break
    return total


_RECONCILE_TOLERANCE_PCT = 0.02  # ±2%


def reconcile_fund(
    *,
    fund_id: str,
    fiscal_year: int,
    line_items: list[dict],
    skeleton: Skeleton,
) -> ReconciliationResult:
    extracted_sum = sum_expenditure_at_fy(line_items, fund_id, fiscal_year)
    sk_row = skeleton_total_for_fund(skeleton, fund_id)
    printed = pick_target_fy_amount(sk_row, fiscal_year) if sk_row else None
    if printed is None:
        return ReconciliationResult(
            fundId=fund_id, targetFiscalYear=fiscal_year,
            extractedSum=extracted_sum, passed=True,
            note="no FUND_TOTAL row in skeleton; reconciliation skipped",
        )
    delta = abs(extracted_sum - printed) / max(printed, 1.0)
    return ReconciliationResult(
        fundId=fund_id,
        targetFiscalYear=fiscal_year,
        printedTotal=printed,
        extractedSum=extracted_sum,
        deltaPct=delta,
        passed=delta <= _RECONCILE_TOLERANCE_PCT,
        note=f"|delta| = {delta*100:.2f}%, tol = {_RECONCILE_TOLERANCE_PCT*100:.2f}%",
    )


def reconciliation_constraint_text(
    *,
    fund_id: str,
    fiscal_year: int,
    extracted_sum: float,
    printed_total: float,
) -> str:
    delta = extracted_sum - printed_total
    direction = "OVER" if delta > 0 else "UNDER"
    return (
        f"The town's own report prints a FUND_TOTAL row for {fund_id} = "
        f"${printed_total:,.0f} for fiscal year {fiscal_year}. Your prior "
        f"extraction of this fund's line items summed to "
        f"${extracted_sum:,.0f} — that is ${abs(delta):,.0f} {direction} "
        f"the printed total ({(delta/printed_total)*100:+.2f}%).\n\n"
        f"Re-examine the budget table for this fund and find the "
        f"discrepancy. Common causes:\n"
        f"  - You included a row that doesn't belong to this fund.\n"
        f"  - You included a SUBTOTAL line as if it were a line item.\n"
        f"  - You missed a row, or read its amount from the wrong column.\n"
        f"  - You captured a REVENUE row as an expenditure.\n"
        f"  - You captured the same row twice with different path prefixes "
        f"(account-code variants).\n\n"
        f"Return the corrected line list. Your sum must equal "
        f"${printed_total:,.0f} within ±2%."
    )


# ---------------------------------------------------------------------------
# Date-aware AMOUNT_KIND override (from services/civic_skeleton.py)
# ---------------------------------------------------------------------------


def apply_date_aware_amount_kind(
    *,
    line_items: list[dict],
    target_fiscal_year: int,
    town_meeting_date: Optional[date],
    today: Optional[date] = None,
) -> int:
    today = today or date.today()
    if town_meeting_date and town_meeting_date < today:
        target_kind = AmountKind.ADOPTED.value
    else:
        target_kind = AmountKind.PROPOSED.value

    flipped = 0
    for li in line_items:
        for a in (li.get("amounts") or []):
            if int(a.get("fiscalYear", -1)) != target_fiscal_year:
                continue
            cur = a.get("kind")
            if cur in (AmountKind.ADOPTED.value, AmountKind.PROPOSED.value) and cur != target_kind:
                a["kind"] = target_kind
                flipped += 1
    if flipped:
        logger.info(
            "Date-aware AMOUNT_KIND: flipped %d amounts at FY%d to %s",
            flipped, target_fiscal_year, target_kind,
        )
    return flipped


# ---------------------------------------------------------------------------
# Rule-based flow classifier (from services/civic_skeleton.py)
# ---------------------------------------------------------------------------


_TRANSFER_KEYWORDS = re.compile(
    r"\btransfer\b|to capital(?: fund| reserve)?|from general fund|from highway fund|"
    r"to general fund|to highway fund|to reserve|interfund",
    re.IGNORECASE,
)
_REVENUE_PATH_HEADS = re.compile(r"^(revenue|revenues|income|receipt|fees? collected)$", re.IGNORECASE)
_REVENUE_LABELS = re.compile(
    r"\b(state aid|grant|reimbursement|carryforward|surplus|interest|"
    r"dividends|permit fees?|license fees?|service charges?|donations?|"
    r"property tax)\b",
    re.IGNORECASE,
)
_EXPENSE_LABELS = re.compile(
    r"\b(salar(y|ies)|wages|benefits|payroll|debt service|"
    r"principal|interest payment|fuel|supplies|insurance)\b",
    re.IGNORECASE,
)


def classify_by_rule(li: dict) -> Optional[str]:
    """Return a LineItemFlow.value string when the rule is confident,
    None when the row needs LLM classification."""
    label = li.get("label") or ""
    if _TRANSFER_KEYWORDS.search(label):
        return LineItemFlow.TRANSFER.value
    path = li.get("path") or []
    head = (path[0] if path else "") or ""
    if _REVENUE_PATH_HEADS.match(head.strip()):
        return LineItemFlow.REVENUE.value
    if _REVENUE_LABELS.search(label):
        return LineItemFlow.REVENUE.value
    if _EXPENSE_LABELS.search(label):
        return LineItemFlow.EXPENDITURE.value
    return None


def classify_flows_rule_only(line_items: list[dict]) -> int:
    """Mutate line_items in place: set li['flow'] from rule classifier
    when confident; leave UNSPECIFIED otherwise. Returns count
    rule-classified."""
    n = 0
    for li in line_items:
        if li.get("flow") and li["flow"] != LineItemFlow.UNSPECIFIED.value:
            continue
        f = classify_by_rule(li)
        if f is not None:
            li["flow"] = f
            n += 1
    return n
