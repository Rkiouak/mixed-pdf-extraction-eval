"""Generate a Markdown comparison report from completed eval runs.

Walks /tmp/pdf-eval/eval/{arch_id}/{slug}-{fy}/ for each architecture
and emits a single `comparison.md` with:

  - Per-arch metrics matrix (recall, precision, recon_pass_rate, units, cost, wall)
  - Per-fund deltas where reconciliation failed
  - Hallucination examples
  - Cost projection at production scale

Usage:
  python -m eval.build_report --towns warren > comparison.md
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .registry import REGISTRY
from .types import ALL_FIXTURES, work_dir_for


def _load_scores(arch_id: str, slug: str, fy: int) -> dict | None:
    p = work_dir_for(arch_id, ALL_FIXTURES[slug]) / "scores.json"
    if not p.exists():
        return None
    return json.loads(p.read_text())


def _load_summary(arch_id: str, slug: str, fy: int) -> dict | None:
    p = work_dir_for(arch_id, ALL_FIXTURES[slug]) / "summary.json"
    if not p.exists():
        return None
    return json.loads(p.read_text())


def _fmt_pct(v) -> str:
    if v is None:
        return "—"
    return f"{v * 100:.1f}%"


def _fmt_count(passed, total) -> str:
    if total == 0:
        return "—"
    return f"{passed}/{total} ({passed/total*100:.0f}%)"


def render(towns: list[str]) -> str:
    out: list[str] = []
    out.append("# Architecture comparison\n")

    for slug in towns:
        if slug not in ALL_FIXTURES:
            continue
        fixture = ALL_FIXTURES[slug]
        out.append(f"\n## {fixture.town_name} (FY{fixture.fy})\n")
        out.append("| Arch | Cat | Recall | Precision | Amount Acc | Recon | Units | Funds | Lines | Cost | Wall |")
        out.append("|---|---|---|---|---|---|---|---|---|---|---|")

        rows: list[tuple[str, str, str, str, str, str, str, str, str, str, str, str]] = []
        for spec in REGISTRY:
            scores = _load_scores(spec.arch_id, slug, fixture.fy)
            summary = _load_summary(spec.arch_id, slug, fixture.fy)
            if scores is None and summary is None:
                continue
            if summary is None:
                summary = {}
            if scores is None:
                scores = {}
            rows.append((
                spec.arch_id,
                spec.category,
                _fmt_pct(scores.get("recall")),
                _fmt_pct(scores.get("precision")),
                _fmt_pct(scores.get("amount_accuracy")),
                _fmt_pct(scores.get("reconciliation_pass_rate")),
                _fmt_count(scores.get("unit_test_pass", 0), scores.get("unit_test_total", 0)),
                str(scores.get("n_funds") or summary.get("n_funds") or "—"),
                str(scores.get("n_line_items") or summary.get("n_line_items") or "—"),
                f"${scores.get('cost_usd') or summary.get('cost_usd') or 0:.2f}",
                f"{scores.get('wall_seconds') or summary.get('wall_seconds') or 0:.0f}s",
            ))
        for r in rows:
            out.append("| " + " | ".join(r) + " |")

    return "\n".join(out) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--towns", default="warren")
    ap.add_argument("--out", default="-",
                    help="output path (- for stdout)")
    args = ap.parse_args()
    towns = ([t.strip() for t in args.towns.split(",")]
             if args.towns != "all" else list(ALL_FIXTURES.keys()))
    md = render(towns)
    if args.out == "-":
        print(md)
    else:
        Path(args.out).write_text(md)


if __name__ == "__main__":
    main()
