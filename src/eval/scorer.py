"""Scoring harness: candidate JSON → metrics dict.

Implements the 4-tier ground truth strategy from the plan:

  Tier 1 — vs hand-curated CSV (recall, precision, amount_accuracy,
            hierarchy_accuracy, hallucination_rate)
  Tier 2 — arithmetic constraints (reconciliation_pass_rate)
  Tier 3 — binary unit tests YAML
  Tier 4 — visual spot-check (out of scope here)

When a tier's input is missing, the corresponding metrics are left
as None (not zero), so the report can show "N/A" honestly.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import yaml

from .types import Scores


_NUM_RE = re.compile(r"[-+]?\d{1,3}(?:,\d{3})*(?:\.\d+)?|[-+]?\d+(?:\.\d+)?")


def _norm_label(s: str) -> str:
    """Normalize label for fuzzy matching."""
    if not s:
        return ""
    s = s.strip().lower()
    s = re.sub(r"\s+", " ", s)
    s = re.sub(r"[^a-z0-9 ]+", "", s)
    return s


def _norm_fund_id(s: str) -> str:
    return re.sub(r"[^a-z0-9_]+", "", (s or "").lower().replace(" ", "_").replace("/", "_"))


def _amount_for(li: dict, target_fy: int, kind_priority: list[str]) -> Optional[float]:
    """Pick the most-relevant amount from a LineItem at target_fy."""
    amounts = li.get("amounts") or []
    by_kind = {a.get("kind"): a for a in amounts if a.get("fiscalYear") == target_fy}
    for k in kind_priority:
        if k in by_kind and by_kind[k].get("value") is not None:
            return float(by_kind[k]["value"])
    return None


def score_arithmetic(
    candidate_path: Path,
    printed_totals_csv: Optional[Path],
    target_fy: int,
    tolerance: float = 0.02,
) -> dict:
    """Tier 2: Σ(EXPENDITURE-flow line items) at target_fy vs printed totals.

    Accepts the wide format (same shape as line-items.csv):
      fund_id, page, fy24_actual, fy25_budget, fy25_actual, fy26_proposed
    Picks the column corresponding to the target_fy AMOUNT_KIND_ADOPTED
    (or AMOUNT_KIND_PROPOSED if pre-vote) value as the printed_total
    for reconciliation. Falls back to the legacy long format
    (fund_id, fy, kind, printed_total) when those columns are present.
    """
    if not printed_totals_csv or not printed_totals_csv.exists():
        return {"reconciliation_pass_rate": None, "funds_reconciled": 0,
                "funds_total": 0, "note": "no printed_totals_csv"}

    import csv as _csv
    import re as _re

    def _coerce(raw: str) -> Optional[float]:
        s = (raw or "").strip()
        if not s:
            return None
        neg = s.startswith("(") and s.endswith(")")
        cleaned = _re.sub(r"[^\d.\-]", "", s)
        if not cleaned:
            return None
        try:
            v = float(cleaned)
            return -v if neg else v
        except ValueError:
            return None

    # Pick the wide-format column whose (fy, kind) is the target's
    # primary "ADOPTED-or-PROPOSED" entry. Hard-coded for Warren
    # FY2026 right now (post-vote → fy26_proposed = ADOPTED). Generalize
    # by introducing a town-aware mapping when more towns are scored.
    _COL_FOR_FY_TARGET = {
        2024: ["fy24_budget"],
        2025: ["fy25_budget"],
        2026: ["fy26_proposed", "fy26_budget"],
        2027: ["fy27_proposed", "fy27_budget"],
    }

    printed: dict[str, float] = {}
    with printed_totals_csv.open() as fh:
        reader = _csv.DictReader(fh)
        fns = reader.fieldnames or []
        if "printed_total" in fns:
            # Legacy long format
            for row in reader:
                try:
                    if int(row.get("fy") or row.get("fiscal_year") or target_fy) != target_fy:
                        continue
                    fid = _norm_fund_id(row["fund_id"])
                    printed[fid] = float(row["printed_total"])
                except (ValueError, KeyError):
                    continue
        else:
            # Wide format
            cols = _COL_FOR_FY_TARGET.get(target_fy, [])
            cols = [c for c in cols if c in fns]
            for row in reader:
                fid = _norm_fund_id(row.get("fund_id") or "")
                if not fid:
                    continue
                for col in cols:
                    val = _coerce(row.get(col) or "")
                    if val is not None:
                        printed[fid] = val
                        break

    if not printed:
        return {"reconciliation_pass_rate": None, "funds_reconciled": 0,
                "funds_total": 0, "note": "printed_totals_csv had no rows for target_fy"}

    cand = json.loads(candidate_path.read_text())
    line_items = cand.get("lineItems") or []

    # Sum EXPENDITURE-flow amounts at target_fy by fund.
    sums_by_fund: dict[str, float] = {}
    KIND_PRIORITY = ["AMOUNT_KIND_PROPOSED", "AMOUNT_KIND_ADOPTED",
                     "AMOUNT_KIND_REQUESTED", "AMOUNT_KIND_AMENDED"]
    for li in line_items:
        flow = (li.get("flow") or "").upper()
        if "EXPENDITURE" not in flow:
            # If flow not set, default to including (matches prod heuristic).
            if flow not in ("", "LINE_ITEM_FLOW_UNSPECIFIED"):
                continue
        fund_id = _norm_fund_id(li.get("fundId") or "")
        amt = _amount_for(li, target_fy, KIND_PRIORITY)
        if amt is None:
            continue
        sums_by_fund[fund_id] = sums_by_fund.get(fund_id, 0.0) + amt

    funds_total = len(printed)
    funds_reconciled = 0
    deltas: list[dict] = []
    for fid, expected in printed.items():
        actual = sums_by_fund.get(fid, 0.0)
        if expected == 0:
            ok = abs(actual) < 1.0
            delta_pct = None if actual == 0 else float("inf")
        else:
            delta_pct = (actual - expected) / expected
            ok = abs(delta_pct) <= tolerance
        if ok:
            funds_reconciled += 1
        deltas.append({"fund_id": fid, "printed": expected, "extracted": actual,
                        "delta_pct": delta_pct, "passed": ok})

    return {
        "reconciliation_pass_rate": funds_reconciled / funds_total if funds_total else None,
        "funds_reconciled": funds_reconciled,
        "funds_total": funds_total,
        "deltas": deltas,
    }


def score_unit_tests(
    candidate_path: Path,
    unit_tests_yaml: Optional[Path],
    target_fy: int,
) -> dict:
    """Tier 3: binary unit tests against the candidate."""
    if not unit_tests_yaml or not unit_tests_yaml.exists():
        return {"unit_test_pass": 0, "unit_test_fail": 0, "unit_test_total": 0,
                "note": "no unit_tests_yaml"}

    cand = json.loads(candidate_path.read_text())
    tests = yaml.safe_load(unit_tests_yaml.read_text()) or []
    if not isinstance(tests, list):
        tests = tests.get("tests", [])

    passed = []
    failed = []
    for t in tests:
        kind = t.get("kind", "presence")
        name = t.get("name", "<unnamed>")
        try:
            ok = _eval_unit_test(t, cand, target_fy)
        except Exception as e:
            ok = False
            t = {**t, "_error": str(e)}
        (passed if ok else failed).append({"name": name, "kind": kind, "test": t})

    return {
        "unit_test_pass": len(passed),
        "unit_test_fail": len(failed),
        "unit_test_total": len(tests),
        "failures": failed[:20],
    }


def _eval_unit_test(t: dict, cand: dict, target_fy: int) -> bool:
    """Supported unit-test kinds:

    presence_string:        haystack source rawText / labels contain a string
    line_item_value:        a line item with given fund_id+label has value V at FY/kind
    fund_total:             a fund's totals.byYear[FY] equals V (±tolerance)
    fund_exists:            fund_id present (with optional canonical_name match)
    page_carved:            multiple funds present on a single page (not collapsed)
    """
    kind = t.get("kind")
    if kind == "presence_string":
        needle = t["needle"].lower()
        # Search across raw lineItem text
        hay_parts: list[str] = []
        for li in cand.get("lineItems") or []:
            hay_parts.append((li.get("label") or "").lower())
            hay_parts.append(((li.get("source") or {}).get("rawText") or "").lower())
        return any(needle in h for h in hay_parts)

    if kind == "line_item_value":
        fund_id = _norm_fund_id(t["fund_id"])
        label_norm = _norm_label(t["label"])
        fy = int(t.get("fy", target_fy))
        kind_str = t.get("amount_kind", "AMOUNT_KIND_PROPOSED")
        expected = float(t["value"])
        tol = float(t.get("tolerance", 1.0))  # ±$1 default
        for li in cand.get("lineItems") or []:
            if _norm_fund_id(li.get("fundId") or "") != fund_id:
                continue
            if _norm_label(li.get("label") or "") != label_norm:
                continue
            for a in li.get("amounts") or []:
                if a.get("fiscalYear") == fy and a.get("kind") == kind_str:
                    if abs(float(a.get("value") or 0) - expected) <= tol:
                        return True
        return False

    if kind == "fund_total":
        fund_id = _norm_fund_id(t["fund_id"])
        fy = int(t.get("fy", target_fy))
        expected = float(t["value"])
        tol = float(t.get("tolerance", 1.0))
        for f in cand.get("funds") or []:
            if _norm_fund_id(f.get("id") or "") != fund_id:
                continue
            totals = ((f.get("totals") or {}).get("byYear") or [])
            for ty in totals:
                if ty.get("fiscalYear") == fy:
                    if abs(float(ty.get("value") or 0) - expected) <= tol:
                        return True
        return False

    if kind == "fund_exists":
        fund_id = _norm_fund_id(t["fund_id"])
        for f in cand.get("funds") or []:
            if _norm_fund_id(f.get("id") or "") == fund_id:
                return True
        return False

    if kind == "page_carved":
        page = int(t["page"])
        expected_fund_ids = {_norm_fund_id(x) for x in t["fund_ids"]}
        seen: set[str] = set()
        for li in cand.get("lineItems") or []:
            src = li.get("source") or {}
            if src.get("page") == page:
                seen.add(_norm_fund_id(li.get("fundId") or ""))
        return expected_fund_ids.issubset(seen)

    raise ValueError(f"unknown unit-test kind: {kind!r}")


def score_against_ground_truth(
    candidate_path: Path,
    ground_truth_csv: Optional[Path],
    target_fy: int,
) -> dict:
    """Tier 1: recall, precision, amount_accuracy vs hand-curated CSV.

    Accepts the wide format produced by `internal-dev-reports/warren-2026-ground-truth/line-items.csv`:
      fund_id, sub_section, label, page, fy24_actual, fy25_budget, fy25_actual, fy26_proposed
    Each populated FY column expands to one (fund_id, label, fy, kind, value)
    ground-truth row at scoring time. Empty/blank cells are skipped.

    A line item matches a ground-truth row iff:
      norm(fund_id) == norm(row.fund_id) AND
      norm(label) == norm(row.label) AND
      amount at (fy, kind) within ±$1 of row.value
    """
    if not ground_truth_csv or not ground_truth_csv.exists():
        return {"recall": None, "precision": None, "amount_accuracy": None,
                "hallucination_rate": None, "note": "no ground_truth_csv"}

    # Wide-format → long-form expansion. Map each populated FY column to (fy, kind).
    # The mapping is date-aware: post-vote FY26 reads as ADOPTED, pre-vote as PROPOSED.
    # Warren's town meeting was 2026-03-03; today (2026-05-03) is post-vote so FY26
    # column = ADOPTED. Hard-coded for now; generalize when adding more towns.
    _COL_TO_FY_KIND = {
        "fy24_actual":   (2024, "AMOUNT_KIND_ACTUAL"),
        "fy24_budget":   (2024, "AMOUNT_KIND_ADOPTED"),
        "fy25_actual":   (2025, "AMOUNT_KIND_ACTUAL"),
        "fy25_budget":   (2025, "AMOUNT_KIND_ADOPTED"),
        "fy25_proposed": (2025, "AMOUNT_KIND_PROPOSED"),
        "fy26_actual":   (2026, "AMOUNT_KIND_ACTUAL"),
        "fy26_budget":   (2026, "AMOUNT_KIND_ADOPTED"),
        "fy26_proposed": (2026, "AMOUNT_KIND_ADOPTED"),  # post-vote per date-aware rule
        "fy27_proposed": (2027, "AMOUNT_KIND_PROPOSED"),
        "fy27_budget":   (2027, "AMOUNT_KIND_ADOPTED"),
    }

    import csv as _csv
    import re as _re

    def _coerce_value(raw: str) -> Optional[float]:
        s = (raw or "").strip()
        if not s:
            return None
        neg = s.startswith("(") and s.endswith(")")
        cleaned = _re.sub(r"[^\d.\-]", "", s)
        if not cleaned:
            return None
        try:
            v = float(cleaned)
            return -v if neg else v
        except ValueError:
            return None

    gt: list[dict] = []
    with ground_truth_csv.open() as fh:
        reader = _csv.DictReader(fh)
        # Detect format: long (has 'fy' and 'value' columns) vs wide (has fy*_* columns)
        fns = reader.fieldnames or []
        if "fy" in fns and "value" in fns:
            # Long format (legacy)
            for row in reader:
                try:
                    gt.append({
                        "fund_id": _norm_fund_id(row["fund_id"]),
                        "label": _norm_label(row["label"]),
                        "fy": int(row["fy"]),
                        "kind": row.get("kind", "AMOUNT_KIND_PROPOSED"),
                        "value": float(row["value"]),
                        "page": int(row["page"]) if row.get("page") else None,
                    })
                except (ValueError, KeyError):
                    continue
        else:
            # Wide format — expand each FY column
            for row in reader:
                fund_id = _norm_fund_id(row.get("fund_id") or "")
                label = _norm_label(row.get("label") or "")
                if not fund_id or not label:
                    continue
                page = None
                try:
                    page = int(row["page"]) if row.get("page") else None
                except ValueError:
                    pass
                for col_name, (fy, kind) in _COL_TO_FY_KIND.items():
                    if col_name not in fns:
                        continue
                    val = _coerce_value(row.get(col_name) or "")
                    if val is None:
                        continue
                    gt.append({
                        "fund_id": fund_id,
                        "label": label,
                        "fy": fy,
                        "kind": kind,
                        "value": val,
                        "page": page,
                    })
    if not gt:
        return {"recall": None, "precision": None, "amount_accuracy": None,
                "hallucination_rate": None, "note": "ground_truth_csv had no rows"}

    cand = json.loads(candidate_path.read_text())
    line_items = cand.get("lineItems") or []

    # Index candidate AMOUNTS (atomic facts) by (fund_id, label, fy, kind).
    # Each line item contributes len(amounts) atomic facts. precision/hallucination
    # are scored on facts, not on line items, so a row with 4 FY columns counts
    # as 4 facts.
    cand_facts: dict[tuple, list[float]] = {}
    total_cand_facts = 0
    for li in line_items:
        fid = _norm_fund_id(li.get("fundId") or "")
        lbl = _norm_label(li.get("label") or "")
        for a in li.get("amounts") or []:
            fy = a.get("fiscalYear")
            kind = a.get("kind")
            val = a.get("value")
            if fy is None or kind is None or val is None:
                continue
            key = (fid, lbl, int(fy), str(kind))
            cand_facts.setdefault(key, []).append(float(val))
            total_cand_facts += 1

    matched = 0          # gt rows with any cand fact at (fund,label,fy,kind)
    amount_correct = 0   # gt rows where the matching cand value is within ±$1
    matched_keys: set[tuple] = set()  # cand fact keys consumed (for precision)
    for row in gt:
        key = (row["fund_id"], row["label"], row["fy"], row["kind"])
        candidates = cand_facts.get(key) or []
        if not candidates:
            continue
        # Greedy: pick the candidate value closest to gt.value
        chosen_idx = min(range(len(candidates)),
                          key=lambda i: abs(candidates[i] - row["value"]))
        chosen_val = candidates[chosen_idx]
        matched += 1
        matched_keys.add(key)
        if abs(chosen_val - row["value"]) <= 1.0:
            amount_correct += 1

    recall = matched / len(gt) if gt else None
    precision = matched / total_cand_facts if total_cand_facts else None
    amount_accuracy = amount_correct / len(gt) if gt else None
    hallucination = ((total_cand_facts - matched) / total_cand_facts
                     if total_cand_facts else None)

    return {
        "recall": recall,
        "precision": precision,
        "amount_accuracy": amount_accuracy,
        "hallucination_rate": hallucination,
        "matched": matched,
        "ground_truth_count": len(gt),
        "candidate_facts": total_cand_facts,
        "candidate_lines": len(line_items),
    }


def score_run(
    *,
    candidate_path: Path,
    arch_id: str,
    slug: str,
    fy: int,
    ground_truth_csv: Optional[Path] = None,
    printed_totals_csv: Optional[Path] = None,
    unit_tests_yaml: Optional[Path] = None,
    wall_seconds: float = 0.0,
    cost_usd: float = 0.0,
) -> Scores:
    cand = json.loads(candidate_path.read_text())
    s = Scores(
        arch_id=arch_id, slug=slug, fy=fy,
        n_line_items=len(cand.get("lineItems") or []),
        n_funds=len(cand.get("funds") or []),
        wall_seconds=wall_seconds,
        cost_usd=cost_usd,
    )

    gt = score_against_ground_truth(candidate_path, ground_truth_csv, fy)
    s.recall = gt.get("recall")
    s.precision = gt.get("precision")
    s.amount_accuracy = gt.get("amount_accuracy")
    s.hallucination_rate = gt.get("hallucination_rate")
    if "note" in gt:
        s.notes.append(f"GT: {gt['note']}")

    arith = score_arithmetic(candidate_path, printed_totals_csv, fy)
    s.reconciliation_pass_rate = arith.get("reconciliation_pass_rate")
    s.funds_reconciled = arith.get("funds_reconciled", 0)
    s.funds_total = arith.get("funds_total", 0)
    if "note" in arith:
        s.notes.append(f"Arith: {arith['note']}")

    units = score_unit_tests(candidate_path, unit_tests_yaml, fy)
    s.unit_test_pass = units.get("unit_test_pass", 0)
    s.unit_test_fail = units.get("unit_test_fail", 0)
    s.unit_test_total = units.get("unit_test_total", 0)
    if "note" in units:
        s.notes.append(f"Units: {units['note']}")

    return s
