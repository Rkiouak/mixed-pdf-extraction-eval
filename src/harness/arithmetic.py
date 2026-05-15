"""Subtotal-vs-children arithmetic check on an extracted HTML table.

Lifted from proctor_deep.py and generalized so any extractor's output
can be checked. Returns per-table a list of subtotal rows where the
preceding line items either balance (✓) or don't (✗).

This is the core 'logic gate' from the pilot architecture — a
deterministic correctness signal that doesn't require ground-truth
JSON to evaluate."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

from harness.common import parse_amount


@dataclass
class SubtotalCheck:
    table_index: int
    subtotal_label: str
    subtotal_value: float
    n_children: int
    child_sum: float
    delta: float
    rel_pct: float
    balances: bool


def _pick_main_numeric_col(rows: list[list[str]]) -> int:
    """The column with the most parseable numeric values is the one we
    treat as 'the subtotal column' for the arithmetic check."""
    if not rows:
        return 0
    n_cols = max(len(r) for r in rows)
    counts = [0] * n_cols
    for r in rows:
        for ci, c in enumerate(r):
            if parse_amount(c) is not None:
                counts[ci] += 1
    return max(range(n_cols), key=lambda i: counts[i]) if n_cols else 0


def check_table(rows: list[list[str]], table_index: int = 0) -> list[SubtotalCheck]:
    """Find every Total/Subtotal/Net row and check whether the
    preceding child rows sum to it."""
    if not rows:
        return []
    main_col = _pick_main_numeric_col(rows)
    out: list[SubtotalCheck] = []
    n = len(rows)
    for ri in range(2, n):
        row = rows[ri]
        if not row:
            continue
        label = (row[0] or "").lower()
        if not re.search(r"\b(total|subtotal|net)\b", label):
            continue
        # Children = rows since previous total row (or top of table).
        start_ri = 0
        for prev_ri in range(ri - 1, -1, -1):
            prev_label = (rows[prev_ri][0] or "").lower()
            if re.search(r"\b(total|subtotal|net)\b", prev_label):
                start_ri = prev_ri + 1
                break
        children = rows[start_ri:ri]
        if main_col >= len(row):
            continue
        printed = parse_amount(row[main_col])
        if printed is None:
            continue
        child_sum = 0.0
        n_children = 0
        for c in children:
            if main_col < len(c):
                v = parse_amount(c[main_col])
                if v is not None:
                    child_sum += v
                    n_children += 1
        if n_children < 2:
            continue
        delta = abs(printed - child_sum)
        rel = delta / max(abs(printed), 1)
        balances = delta < 5 or rel < 0.005
        out.append(SubtotalCheck(
            table_index=table_index,
            subtotal_label=row[0],
            subtotal_value=printed,
            n_children=n_children,
            child_sum=round(child_sum, 2),
            delta=round(delta, 2),
            rel_pct=round(rel * 100, 3),
            balances=balances,
        ))
    return out


def summarize_checks(checks: list[SubtotalCheck]) -> dict:
    if not checks:
        return {"total": 0, "passed": 0, "failed": 0, "pass_rate": None}
    passed = sum(1 for c in checks if c.balances)
    return {
        "total": len(checks),
        "passed": passed,
        "failed": len(checks) - passed,
        "pass_rate": round(passed / len(checks) * 100, 1),
    }
