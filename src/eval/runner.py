"""Common eval harness.

Each architecture exposes:

    async def extract(*, fixture: TownFixture, run_id: str, work_dir: Path)
        -> tuple[dict, dict]
        # returns (published_budget_dict, summary_extras_dict)

The harness:
  - generates a run_id
  - sets up work_dir
  - calls the architecture's extract()
  - validates the returned dict against PublishedBudget
  - times the call, records cost_usd from summary_extras
  - persists candidate.json + summary.json
"""
from __future__ import annotations

import asyncio
import importlib
import json
import logging
import os
import time
import traceback
import uuid
from pathlib import Path

from .registry import ArchSpec, get
from .types import RunResult, TownFixture, work_dir_for, write_summary

logger = logging.getLogger(__name__)


def _load_runner(arch_id: str):
    spec = get(arch_id)
    module = importlib.import_module(spec.runner_module)
    return spec, module


async def run_one(arch_id: str, fixture: TownFixture) -> RunResult:
    spec, module = _load_runner(arch_id)
    work_dir = work_dir_for(arch_id, fixture)
    run_id = uuid.uuid4().hex[:12]

    logger.info("=== %s on %s/%d (run_id=%s) ===", arch_id, fixture.slug, fixture.fy, run_id)
    t0 = time.time()
    errors: list[str] = []
    extras: dict = {}
    n_line_items = 0
    n_funds = 0
    cost_usd = 0.0
    candidate_path = work_dir / "candidate.json"

    try:
        published, extras = await module.extract(
            fixture=fixture, run_id=run_id, work_dir=work_dir,
        )
        # Persist the candidate even if validation later fails.
        candidate_path.write_text(json.dumps(published, indent=2, default=str))
        cost_usd = float(extras.get("cost_usd", 0.0) or 0.0)
        n_line_items = len(published.get("lineItems", []) or [])
        n_funds = len(published.get("funds", []) or [])
    except Exception as e:
        errors.append(f"{type(e).__name__}: {e}")
        errors.append(traceback.format_exc(limit=8))
        logger.exception("[%s] extract failed: %s", arch_id, e)

    wall = time.time() - t0
    result = RunResult(
        arch_id=arch_id,
        slug=fixture.slug,
        fy=fixture.fy,
        run_id=run_id,
        candidate_path=candidate_path,
        wall_seconds=round(wall, 1),
        cost_usd=round(cost_usd, 4),
        n_line_items=n_line_items,
        n_funds=n_funds,
        errors=errors,
        extra=extras,
    )
    write_summary(result, work_dir)
    logger.info(
        "[%s/%s] done in %.1fs cost=$%.2f line_items=%d funds=%d errors=%d",
        arch_id, fixture.slug, wall, cost_usd, n_line_items, n_funds, len(errors),
    )
    return result


def check_secrets_available(spec: ArchSpec) -> tuple[bool, list[str]]:
    """Return (ok, missing_secret_names).

    With SECRETS_BACKEND=env (default), checks that the corresponding env var
    is set for each required secret (translated by the same convention
    `harness.common.get_secret` uses: `mistral-api-key` -> `MISTRAL_API_KEY`).
    With SECRETS_BACKEND=gcp, shells out to `gcloud secrets describe` against
    `$GOOGLE_CLOUD_PROJECT`.
    """
    if not spec.requires_secrets:
        return True, []

    backend = os.environ.get("SECRETS_BACKEND", "env").lower()
    missing: list[str] = []

    if backend == "gcp":
        import subprocess
        gcp_project = os.environ.get("GOOGLE_CLOUD_PROJECT")
        if not gcp_project:
            return False, list(spec.requires_secrets)
        for name in spec.requires_secrets:
            try:
                subprocess.run(
                    ["gcloud", f"--project={gcp_project}", "secrets", "describe", name],
                    check=True, capture_output=True, text=True,
                )
            except subprocess.CalledProcessError:
                missing.append(name)
        return (len(missing) == 0), missing

    # env backend (default)
    from harness.common import _load_dotenv_once, _name_to_env_var
    _load_dotenv_once()
    for name in spec.requires_secrets:
        if not os.environ.get(_name_to_env_var(name)):
            missing.append(name)
    return (len(missing) == 0), missing
