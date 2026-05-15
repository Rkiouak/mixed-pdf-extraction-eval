"""COMM-LLAMAPARSE runner: LlamaParse premium → Markdown → Pro structuring.

Per the 2026 SOTA report (Applied AI 2026 study): LlamaParse at $0.003/page
is the best price/quality. Premium tier uses Gemini 3 internally.

API: https://docs.cloud.llamaindex.ai/llamaparse/getting_started/api
"""
from __future__ import annotations

import asyncio
import json
import logging
import subprocess
import time
from pathlib import Path

import requests

from .._compact import compose_published_from_compact
from .._parser_to_compact import parser_text_to_compact
from ..types import TownFixture

logger = logging.getLogger(__name__)

LLAMACLOUD_BASE = "https://api.cloud.llamaindex.ai/api/v1/parsing"
CACHE_ROOT = Path("/tmp/pdf-eval/llamaparse-cache")
PREMIUM_PRESET = "premium"


def _get_key() -> str:
    from .._secrets import get_secret
    return get_secret("llamaparse-api-key")


def _parse_llamaparse(pdf_path: Path, api_key: str) -> str:
    headers = {"Authorization": f"Bearer {api_key}"}
    with pdf_path.open("rb") as fh:
        upload = requests.post(
            f"{LLAMACLOUD_BASE}/upload",
            headers=headers,
            files={"file": (pdf_path.name, fh, "application/pdf")},
            data={"preset": PREMIUM_PRESET, "result_type": "markdown"},
            timeout=120,
        )
    upload.raise_for_status()
    job_id = upload.json()["id"]

    # Poll for completion
    deadline = time.time() + 1800
    while time.time() < deadline:
        status = requests.get(
            f"{LLAMACLOUD_BASE}/job/{job_id}",
            headers=headers, timeout=30,
        )
        status.raise_for_status()
        s = status.json().get("status")
        if s == "SUCCESS":
            break
        if s in ("ERROR", "CANCELED"):
            raise RuntimeError(f"LlamaParse job {job_id} failed: {status.json()}")
        time.sleep(5)

    md = requests.get(
        f"{LLAMACLOUD_BASE}/job/{job_id}/result/markdown",
        headers=headers, timeout=60,
    )
    md.raise_for_status()
    return md.json()["markdown"] if isinstance(md.json(), dict) else md.text


async def extract(*, fixture: TownFixture, run_id: str, work_dir: Path) -> tuple[dict, dict]:
    cache_path = CACHE_ROOT / f"{fixture.slug}-{fixture.fy}-llamaparse.md"
    if cache_path.exists():
        logger.info("[comm-llamaparse] cache hit %s", cache_path)
        md = cache_path.read_text()
    else:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        api_key = _get_key()
        logger.info("[comm-llamaparse] parsing via LlamaParse premium")
        t0 = time.time()
        md = await asyncio.to_thread(_parse_llamaparse, fixture.pdf_path, api_key)
        wall = time.time() - t0
        cache_path.write_text(md)
        logger.info("[comm-llamaparse] LlamaParse returned %d chars in %.1fs", len(md), wall)

    (work_dir / "parser-output.md").write_text(md)

    compact = await parser_text_to_compact(
        parser_text=md,
        parser_name="LlamaParse premium",
        town_slug=fixture.slug, town_name=fixture.town_name,
        target_fy=fixture.fy,
        town_meeting_date=fixture.town_meeting_date,
        total_pages=fixture.total_pages,
    )
    (work_dir / "compact.json").write_text(compact.model_dump_json(indent=2))
    logger.info("[comm-llamaparse] compact: %d funds, %d line items",
                len(compact.funds), len(compact.line_items))

    published = compose_published_from_compact(
        compact=compact, town_slug=fixture.slug, town_name=fixture.town_name,
        run_id=run_id, model_name="llamaparse-premium+gemini-3.1-pro",
        pass_label="comm-llamaparse",
    )
    # ~$0.003/page premium pricing per Applied AI 2026
    extras = {
        "cost_usd": round(fixture.total_pages * 0.003 + 0.4, 2),
        "n_funds_compact": len(compact.funds),
        "n_line_items_compact": len(compact.line_items),
    }
    return published, extras
