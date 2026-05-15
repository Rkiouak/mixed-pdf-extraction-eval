"""COMM-REDUCTO runner: Reducto agentic OCR API → Markdown → Pro structuring.

Per the 2026 SOTA report (RD-TableBench): Reducto leads at 90.2% on real
complex tables (vs Azure 82.7%, AWS 80.9%, Google DocAI 64.6%). Multi-pass
error correction, pixel-level citations.

API: POST /parse with file, returns chunked Markdown with table HTML.
Reference: https://docs.reducto.ai/api-reference/parsing/parse
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import subprocess
import time
from pathlib import Path

import requests

# Reducto Standard plan: $0.015/credit after the 15K-credit/month free
# tier (https://reducto.ai/pricing). Override via env if on Growth/
# Enterprise. Each /parse response carries `usage.credits` — the
# authoritative billed amount; the per-page average for budget docs is
# ~1.4 credits/page (Warren: 108 credits / 78 pages = 1.385).
REDUCTO_CREDIT_USD = float(os.environ.get("REDUCTO_CREDIT_USD", "0.015"))
REDUCTO_FALLBACK_CREDITS_PER_PAGE = 1.4

from .._compact import compose_published_from_compact
from .._parser_to_compact import parser_text_to_compact
from ..types import TownFixture

logger = logging.getLogger(__name__)

REDUCTO_API_BASE = "https://platform.reducto.ai"
CACHE_ROOT = Path("/tmp/pdf-eval/reducto-cache")


def _get_key() -> str:
    from .._secrets import get_secret
    return get_secret("reducto-api-key")


def _parse_reducto(pdf_path: Path, api_key: str) -> dict:
    """Three-step: upload → submit async parse job → poll until done.

    The sync /parse mode the original runner used now returns
    `INVALID_CONFIG: Legacy config requires async_config.enabled=true`.
    Reducto's modern API is async-only for parse: POST /parse with
    `async_config.enabled=true` returns a `{job_id}`, then GET
    /job/{job_id} polls. Status values: Pending → Completed | Failed.

    Also: /upload returns `file_id` ALREADY prefixed with `reducto://`
    (the original runner double-prefixed it). Use it verbatim.
    """
    headers = {"Authorization": f"Bearer {api_key}"}
    with pdf_path.open("rb") as fh:
        upload_resp = requests.post(
            f"{REDUCTO_API_BASE}/upload",
            headers=headers,
            files={"file": (pdf_path.name, fh, "application/pdf")},
            timeout=120,
        )
    upload_resp.raise_for_status()
    file_id = (
        upload_resp.json().get("file_id")
        or upload_resp.json().get("uploadId")
    )
    if not file_id:
        raise RuntimeError(f"Reducto upload returned no file_id: {upload_resp.json()}")
    # `file_id` is returned already as a `reducto://...pdf` URL — use verbatim.
    document_url = file_id if file_id.startswith("reducto://") else f"reducto://{file_id}"

    submit_resp = requests.post(
        f"{REDUCTO_API_BASE}/parse",
        headers={**headers, "Content-Type": "application/json"},
        json={
            "document_url": document_url,
            "async_config": {"enabled": True},
            "options": {
                "ocr_mode": "agentic",  # SOTA-recommended mode
                "extraction_mode": "default",
                "chunking": {"chunk_mode": "section"},
                "table_summary": {"enabled": True},
            },
        },
        timeout=120,
    )
    submit_resp.raise_for_status()
    job_id = submit_resp.json().get("job_id")
    if not job_id:
        raise RuntimeError(f"Reducto /parse returned no job_id: {submit_resp.json()}")

    deadline = time.time() + 1500  # 25 min ceiling
    last_progress: float | None = None
    while time.time() < deadline:
        status_resp = requests.get(
            f"{REDUCTO_API_BASE}/job/{job_id}",
            headers=headers,
            timeout=30,
        )
        status_resp.raise_for_status()
        body = status_resp.json()
        status = body.get("status")
        progress = body.get("progress")
        if progress != last_progress and progress is not None:
            logger.info("[reducto job=%s] %s progress=%.2f", job_id, status, progress)
            last_progress = progress
        if status == "Completed":
            # Job-status envelope is {status, result, progress, reason}.
            # The parse response itself lives at body["result"]; downstream
            # `_reducto_to_raw_tables` then unwraps that once more
            # (parse_response["result"]["chunks"]) to reach the chunk list.
            inner = body.get("result")
            if not isinstance(inner, dict):
                raise RuntimeError(
                    f"Reducto job {job_id} completed with no result payload: {body}"
                )
            return inner
        if status == "Failed":
            raise RuntimeError(
                f"Reducto job {job_id} failed: {body.get('reason')}"
            )
        time.sleep(15)
    raise TimeoutError(f"Reducto job {job_id} did not complete in 25 minutes")


def _reducto_to_markdown(parse_result: dict) -> str:
    """Render Reducto's chunked output back to a single Markdown string."""
    chunks = (parse_result.get("result") or {}).get("chunks") or parse_result.get("chunks") or []
    parts = []
    for ch in chunks:
        # Each chunk has either content (markdown) or blocks
        content = ch.get("content") or ""
        if content:
            parts.append(content)
        for blk in (ch.get("blocks") or []):
            t = blk.get("content") or blk.get("text") or ""
            if t:
                parts.append(t)
    return "\n\n".join(parts)


async def extract(*, fixture: TownFixture, run_id: str, work_dir: Path) -> tuple[dict, dict]:
    cache_path = CACHE_ROOT / f"{fixture.slug}-{fixture.fy}-reducto.json"
    if cache_path.exists():
        logger.info("[comm-reducto] cache hit %s", cache_path)
        parse_result = json.loads(cache_path.read_text())
    else:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        api_key = _get_key()
        logger.info("[comm-reducto] parsing %s via Reducto agentic OCR", fixture.pdf_path)
        t0 = time.time()
        parse_result = await asyncio.to_thread(_parse_reducto, fixture.pdf_path, api_key)
        wall = time.time() - t0
        cache_path.write_text(json.dumps(parse_result))
        logger.info("[comm-reducto] Reducto returned in %.1fs", wall)

    md = _reducto_to_markdown(parse_result)
    (work_dir / "parser-output.md").write_text(md)
    logger.info("[comm-reducto] markdown: %d chars", len(md))

    compact = await parser_text_to_compact(
        parser_text=md,
        parser_name="Reducto agentic OCR",
        town_slug=fixture.slug, town_name=fixture.town_name,
        target_fy=fixture.fy,
        town_meeting_date=fixture.town_meeting_date,
        total_pages=fixture.total_pages,
    )
    (work_dir / "compact.json").write_text(compact.model_dump_json(indent=2))
    logger.info("[comm-reducto] compact: %d funds, %d line items",
                len(compact.funds), len(compact.line_items))

    published = compose_published_from_compact(
        compact=compact, town_slug=fixture.slug, town_name=fixture.town_name,
        run_id=run_id, model_name="reducto-agentic+gemini-3.1-pro",
        pass_label="comm-reducto",
    )

    # Use the authoritative usage data the parse response carries; fall
    # back to a per-page average only when an old cached blob has no
    # usage block.
    usage = (parse_result.get("usage") or {})
    credits_used = float(usage.get("credits") or 0.0)
    if credits_used:
        parser_cost = round(credits_used * REDUCTO_CREDIT_USD, 4)
    else:
        parser_cost = round(
            fixture.total_pages * REDUCTO_FALLBACK_CREDITS_PER_PAGE * REDUCTO_CREDIT_USD, 4
        )
    extras = {
        "cost_usd": parser_cost,
        "reducto_credits_used": credits_used,
        "reducto_credit_breakdown": usage.get("credit_breakdown"),
        "n_funds_compact": len(compact.funds),
        "n_line_items_compact": len(compact.line_items),
    }
    return published, extras
