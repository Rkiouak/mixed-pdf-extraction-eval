"""DEC-CHANDRA runner: Chandra OCR 2 (Datalab managed API by default).

Per the 2026 SOTA report: Chandra OCR 2 scores 85.9 on olmOCR-Bench v2
(top of leaderboard). 4B params; Apache weights with commercial license.

Two deployment options:
  1. Datalab managed API (preferred for first-pass eval): set
     `datalab-api-key` in Secret Manager, no GPU stand-up needed.
  2. Self-host on L4: same vLLM pattern as PaddleOCR-VL / MinerU 2.5.

This runner uses option 1 by default; falls back to option 2 if
DATALAB_API_KEY isn't set but VLM_HTTP_BASE_URL is.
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
from . import _vllm_shared as vllm

logger = logging.getLogger(__name__)

DATALAB_BASE_URL = "https://www.datalab.to/api/v1"
CACHE_ROOT = Path("/tmp/pdf-eval/chandra-cache")
MODEL_ID = "datalab-to/Chandra-OCR-2"  # for self-host fallback


def _get_datalab_key() -> str | None:
    try:
        from .._secrets import get_secret
        return get_secret("datalab-api-key")
    except Exception:
        return None


def _datalab_chandra(pdf_path: Path, api_key: str) -> str:
    """POST to Datalab managed API; poll for result."""
    headers = {"X-Api-Key": api_key}
    with pdf_path.open("rb") as fh:
        upload = requests.post(
            f"{DATALAB_BASE_URL}/marker",
            headers=headers,
            files={"file": (pdf_path.name, fh, "application/pdf")},
            data={"output_format": "markdown", "model": "chandra-2"},
            timeout=120,
        )
    upload.raise_for_status()
    request_id = upload.json()["request_id"]

    deadline = time.time() + 1800
    while time.time() < deadline:
        check = requests.get(
            f"{DATALAB_BASE_URL}/marker/{request_id}", headers=headers, timeout=30,
        )
        check.raise_for_status()
        s = check.json().get("status")
        if s == "complete":
            return check.json()["markdown"]
        if s == "failed":
            raise RuntimeError(f"Datalab job failed: {check.json()}")
        time.sleep(5)
    raise TimeoutError("Datalab job didn't complete in 30 min")


async def extract(*, fixture: TownFixture, run_id: str, work_dir: Path) -> tuple[dict, dict]:
    cache_path = CACHE_ROOT / f"{fixture.slug}-{fixture.fy}-chandra.md"
    if cache_path.exists():
        logger.info("[dec-chandra] cache hit %s", cache_path)
        md = cache_path.read_text()
    else:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        api_key = _get_datalab_key()
        if api_key:
            logger.info("[dec-chandra] calling Datalab managed Chandra OCR 2")
            t0 = time.time()
            md = await asyncio.to_thread(_datalab_chandra, fixture.pdf_path, api_key)
            wall = time.time() - t0
        else:
            base_url = vllm.get_base_url()
            if not base_url:
                raise RuntimeError(
                    "Neither datalab-api-key nor VLM_HTTP_BASE_URL set."
                )
            logger.info("[dec-chandra] self-host fallback via %s", base_url)
            pngs = vllm.render_pdf_pages(fixture.pdf_path, dpi=144)
            t0 = time.time()
            per_page = await vllm.call_vllm_per_page(
                base_url=base_url, model_id=MODEL_ID,
                page_images=pngs, prompt=vllm.PARSE_PROMPT,
                max_concurrency=4,
            )
            wall = time.time() - t0
            md = "\n".join(f"\n## Page {i+1}\n\n{p}\n" for i, p in enumerate(per_page))
        cache_path.write_text(md)
        logger.info("[dec-chandra] %.1fs, %d chars", wall, len(md))

    (work_dir / "parser-output.md").write_text(md)
    compact = await parser_text_to_compact(
        parser_text=md, parser_name="Chandra OCR 2 (Datalab)",
        town_slug=fixture.slug, town_name=fixture.town_name,
        target_fy=fixture.fy, town_meeting_date=fixture.town_meeting_date,
        total_pages=fixture.total_pages,
    )
    (work_dir / "compact.json").write_text(compact.model_dump_json(indent=2))
    published = compose_published_from_compact(
        compact=compact, town_slug=fixture.slug, town_name=fixture.town_name,
        run_id=run_id, model_name="chandra-ocr-2+gemini-3.1-pro",
        pass_label="dec-chandra",
    )
    extras = {
        "cost_usd": round(fixture.total_pages * 0.05 + 0.4, 2),  # Datalab estimate
        "n_funds_compact": len(compact.funds),
        "n_line_items_compact": len(compact.line_items),
    }
    return published, extras
