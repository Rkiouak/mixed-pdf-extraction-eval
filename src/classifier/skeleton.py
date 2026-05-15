"""Deterministic skeleton derivation from Mistral OCR output.

The original `services/civic_skeleton.extract_skeleton` makes a Pro
call over the whole PDF to find every printed Total/Subtotal/Net row.
We don't need to spend Pro tokens — Mistral already extracted every
table cell. This module scans the cell grids for first-cells starting
with Total/Subtotal/Net/Grand Total and builds a Skeleton dataclass
that PR 3 reconcile_fund consumes.

Outputs the same `Skeleton` dataclass shape as the production code,
mapping first-cell labels to fund_id_hint via the recipe-analog's
fund definitions.
"""
from __future__ import annotations

import logging
import re
from typing import Optional

from classifier._helpers import (
    Skeleton, SkeletonRow, SkeletonAmount, SkeletonRowKind,
)

logger = logging.getLogger(__name__)


_TOTAL_LABEL_RE = re.compile(
    r"^\s*(?:Grand\s+Total|Total|Subtotal|Sub-?Total|Net)\b",
    re.IGNORECASE,
)
_REVENUE_TOTAL_RE = re.compile(r"\brevenue|income\b", re.IGNORECASE)


def _parse_amount(s: str) -> Optional[float]:
    s = (s or "").strip()
    if not s or s in ("-", "—", "–", "="):
        return None
    neg = s.startswith("(") and s.endswith(")")
    cleaned = re.sub(r"[^\d.\-]", "", s)
    try:
        v = float(cleaned)
        return -v if neg else v
    except ValueError:
        return None


def _row_kind(label: str) -> SkeletonRowKind:
    low = label.lower()
    if "grand total" in low:
        return SkeletonRowKind.GRAND_TOTAL
    if _REVENUE_TOTAL_RE.search(low):
        return SkeletonRowKind.REVENUE_TOTAL
    # Distinguishing FUND_TOTAL vs SUBTOTAL needs context; default
    # FUND_TOTAL when the label is "Total <Word(s)>" with no leading
    # "Subtotal:" prefix. Caller may upgrade if it matches fund_id.
    if low.startswith("total "):
        return SkeletonRowKind.FUND_TOTAL
    return SkeletonRowKind.SUBTOTAL


def _normalize_label(s: str) -> str:
    s = (s or "").lower()
    s = re.sub(r"[^a-z0-9]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def derive_skeleton_from_mistral(
    *,
    raw_tables: list[dict],
    recipe_funds: list,  # list of dict-or-pydantic with fund_id, canonical_name, fund_total_row_label
    town_slug: str,
    fiscal_year: int,
) -> Skeleton:
    """Walk Mistral's per-page tables; emit a SkeletonRow for every
    first-cell label that starts with Total/Subtotal/Net/Grand Total.

    For FUND_TOTAL rows, attempt to match against `recipe_funds` to
    populate `fundIdHint` so PR 3 reconcile_fund can find each fund's
    printed total.
    """
    # Build lookup: normalized label OR canonical-name → fund_id
    fund_label_lookup: dict[str, str] = {}
    fund_canonical_lookup: dict[str, str] = {}
    for f in recipe_funds:
        d = f.model_dump() if hasattr(f, "model_dump") else f
        fid = d.get("fund_id") or ""
        cname = d.get("canonical_name") or ""
        ftotal = d.get("fund_total_row_label") or f"Total {cname}"
        if ftotal:
            fund_label_lookup[_normalize_label(ftotal)] = fid
        if cname:
            fund_canonical_lookup[_normalize_label(cname)] = fid
            # also try "Total <canonical>"
            fund_label_lookup.setdefault(_normalize_label(f"Total {cname}"), fid)

    rows: list[SkeletonRow] = []
    for tbl in raw_tables:
        page = int(tbl.get("page") or 0)
        # First row of the table is column headers; rest are data
        cells = tbl.get("rows") or []
        header = cells[0] if cells else []
        for r in cells[1:]:
            if not r or not r[0]:
                continue
            label = (r[0] or "").strip()
            if not _TOTAL_LABEL_RE.match(label):
                continue
            # Build amounts: pair each header column to its cell text
            row_amounts: list[SkeletonAmount] = []
            for col_idx, header_cell in enumerate(header):
                if col_idx == 0:
                    continue  # label column
                if col_idx >= len(r):
                    continue
                val = _parse_amount(r[col_idx])
                if val is None:
                    continue
                hdr_text = (header_cell or "").strip()
                if not hdr_text:
                    hdr_text = f"col_{col_idx}"
                row_amounts.append(SkeletonAmount(columnHeaderText=hdr_text, value=val))
            if not row_amounts:
                continue
            kind = _row_kind(label)
            # Match fund_id_hint
            norm_label = _normalize_label(label)
            fund_id = fund_label_lookup.get(norm_label)
            if fund_id is None:
                # try stripping leading "total " and looking up canonical name
                stripped = re.sub(r"^total\s+", "", norm_label).strip()
                fund_id = fund_canonical_lookup.get(stripped)
            if fund_id and kind == SkeletonRowKind.SUBTOTAL:
                kind = SkeletonRowKind.FUND_TOTAL
            rows.append(SkeletonRow(
                label=label,
                page=page,
                fundIdHint=fund_id,
                rowKind=kind,
                amounts=row_amounts,
                rawText=label,
            ))

    sk = Skeleton(townSlug=town_slug, fiscalYear=fiscal_year, rows=rows)
    by_kind = {}
    for r in rows:
        by_kind[r.rowKind.value] = by_kind.get(r.rowKind.value, 0) + 1
    logger.info(
        "Skeleton derived from Mistral for %s/%d: %d total rows (%s)",
        town_slug, fiscal_year, len(rows), by_kind,
    )
    return sk
