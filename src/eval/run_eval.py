"""Top-level eval CLI.

Examples:
  # Run a single arch on Warren, score it
  python -m eval.run_eval --towns warren --architectures orig

  # Run a comma-separated list
  python -m eval.run_eval --towns warren --architectures e2e-pro,e2e-opus,mid-mistral

  # Run everything that has all required secrets provisioned
  python -m eval.run_eval --towns warren --architectures all-available

  # Run everything (skip arches without keys, recording note)
  python -m eval.run_eval --towns warren --architectures all
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# Vertex AI must be initialized before any runner imports the model wrappers.
# GOOGLE_CLOUD_PROJECT is required for any architecture that uses Gemini via
# Vertex AI (the hybrid pipelines, e2e-pro, mid-docai-*). Set it in your shell
# or .env file; see README.md.
if not os.environ.get("GOOGLE_CLOUD_PROJECT"):
    raise RuntimeError(
        "GOOGLE_CLOUD_PROJECT is not set. The eval rig needs a GCP project "
        "for Vertex AI access. Add `GOOGLE_CLOUD_PROJECT=your-project-id` to "
        "your `.env` file or export it in your shell. See README.md for setup."
    )
import vertexai  # noqa: E402
vertexai.init(project=os.environ["GOOGLE_CLOUD_PROJECT"], location="global")

from eval.registry import REGISTRY, REGISTRY_BY_ID, get  # noqa: E402
from eval.runner import run_one, check_secrets_available  # noqa: E402
from eval.scorer import score_run  # noqa: E402
from eval.types import (  # noqa: E402
    ALL_FIXTURES, RunResult, work_dir_for, write_scores,
)

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(levelname)s %(name)s %(message)s")
log = logging.getLogger("run_eval")


REPO_ROOT = Path(__file__).resolve().parents[2]
FIXTURES_DIR = REPO_ROOT / "fixtures"


def _ground_truth_paths(slug: str, fy: int) -> tuple[Path | None, Path | None, Path | None]:
    """(ground_truth_csv, printed_totals_csv, unit_tests_yaml) — None if missing.

    Looks under `fixtures/{slug}-{fy}-ground-truth/` for `line-items.csv`,
    `printed-totals.csv`, and (optional) `unit-tests.yaml`.
    """
    gt_dir = FIXTURES_DIR / f"{slug}-{fy}-ground-truth"
    gt = gt_dir / "line-items.csv"
    pt = gt_dir / "printed-totals.csv"
    ut = gt_dir / "unit-tests.yaml"
    return (gt if gt.exists() else None,
            pt if pt.exists() else None,
            ut if ut.exists() else None)


def _resolve_architectures(arg: str) -> list[str]:
    if arg == "all":
        return [a.arch_id for a in REGISTRY]
    if arg == "all-available":
        return [a.arch_id for a in REGISTRY if check_secrets_available(a)[0]]
    return [a.strip() for a in arg.split(",") if a.strip()]


async def amain():
    ap = argparse.ArgumentParser()
    ap.add_argument("--towns", default="warren",
                    help="comma-separated list (warren,middlesex,proctor) or 'all'")
    ap.add_argument("--architectures", default="orig",
                    help="comma-separated arch_id list, 'all', or 'all-available'")
    ap.add_argument("--no-score", action="store_true",
                    help="just run, skip scoring")
    args = ap.parse_args()

    towns = (list(ALL_FIXTURES.keys()) if args.towns == "all"
             else [t.strip() for t in args.towns.split(",") if t.strip()])
    archs = _resolve_architectures(args.architectures)

    log.info("Eval plan: %d towns × %d archs = %d runs", len(towns), len(archs),
             len(towns) * len(archs))

    results: list[dict] = []
    for slug in towns:
        if slug not in ALL_FIXTURES:
            log.error("Unknown town: %s; skipping", slug)
            continue
        fixture = ALL_FIXTURES[slug]
        gt_csv, pt_csv, ut_yaml = _ground_truth_paths(slug, fixture.fy)
        if not gt_csv:
            log.info("[%s] no ground truth CSV at %s", slug, FIXTURES_DIR)
        if not pt_csv:
            log.info("[%s] no printed-totals CSV at %s", slug, FIXTURES_DIR)
        if not ut_yaml:
            log.info("[%s] no unit-tests YAML at %s", slug, FIXTURES_DIR)

        for arch_id in archs:
            if arch_id not in REGISTRY_BY_ID:
                log.error("Unknown arch: %s; skipping", arch_id)
                continue
            spec = get(arch_id)
            ok, missing = check_secrets_available(spec)
            if not ok:
                log.warning("[%s] requires secrets %s; SKIPPING", arch_id, missing)
                results.append({
                    "arch_id": arch_id, "slug": slug, "fy": fixture.fy,
                    "skipped": True, "reason": f"missing secrets: {missing}",
                })
                continue

            try:
                rr = await run_one(arch_id, fixture)
            except Exception as e:
                log.exception("[%s] run failed: %s", arch_id, e)
                results.append({"arch_id": arch_id, "slug": slug, "fy": fixture.fy,
                                "error": str(e)})
                continue

            results.append(rr.to_dict())

            if args.no_score or rr.errors:
                continue
            try:
                scores = score_run(
                    candidate_path=rr.candidate_path,
                    arch_id=arch_id, slug=slug, fy=fixture.fy,
                    ground_truth_csv=gt_csv,
                    printed_totals_csv=pt_csv,
                    unit_tests_yaml=ut_yaml,
                    wall_seconds=rr.wall_seconds,
                    cost_usd=rr.cost_usd,
                )
                write_scores(scores, work_dir_for(arch_id, fixture))
                log.info(
                    "[%s/%s] scored: recall=%s, recon_rate=%s, units=%d/%d",
                    arch_id, slug,
                    f"{scores.recall:.3f}" if scores.recall is not None else "N/A",
                    f"{scores.reconciliation_pass_rate:.3f}" if scores.reconciliation_pass_rate is not None else "N/A",
                    scores.unit_test_pass, scores.unit_test_total,
                )
            except Exception as e:
                log.exception("[%s] scoring failed: %s", arch_id, e)

    out_path = Path("/tmp/pdf-eval/eval/run-summary.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2, default=str))
    log.info("=== Run summary written to %s ===", out_path)


def main():
    asyncio.run(amain())


if __name__ == "__main__":
    main()
