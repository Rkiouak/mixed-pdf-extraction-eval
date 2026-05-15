"""E2E-QWEN3 runner: Qwen3-VL-235B-A22B via DashScope (international endpoint).

Stubbed pending DashScope key provisioning. DashScope international
exposes an OpenAI-compatible interface at
https://dashscope-intl.aliyuncs.com/compatible-mode/v1.

Per the 2026 SOTA report, Qwen3-VL has Interleaved-MRoPE + DeepStack
multi-level ViT fusion + 256K context — well-suited to multi-page
documents but rendered images are needed (no native PDF).
"""
from __future__ import annotations

import asyncio
import base64
import logging
import subprocess
import time
from datetime import date as _date
from pathlib import Path

from .._compact import (
    CompactDoc, SHARED_PROMPT_TEMPLATE, compose_published_from_compact,
)
from ..types import TownFixture

logger = logging.getLogger(__name__)

MODEL_ID = "qwen3-vl-235b-a22b-instruct"
DASHSCOPE_BASE_URL = "https://dashscope-intl.aliyuncs.com/compatible-mode/v1"


def _get_key() -> str:
    from .._secrets import get_secret
    return get_secret("dashscope-api-key")


def _render_pdf_pages(pdf_path: Path, dpi: int = 96) -> list[bytes]:
    """DashScope Qwen3-VL caps total input at ~129k tokens (~5MP per page
    × 78 pages = far over). 96 DPI keeps each page ~1.6k tokens, fitting
    a 78-page document."""
    import pymupdf
    out: list[bytes] = []
    doc = pymupdf.open(str(pdf_path))
    try:
        for page in doc:
            pix = page.get_pixmap(dpi=dpi, alpha=False)
            out.append(pix.tobytes("png"))
    finally:
        doc.close()
    return out


async def extract(*, fixture: TownFixture, run_id: str, work_dir: Path) -> tuple[dict, dict]:
    try:
        from openai import OpenAI
    except ImportError as e:
        raise RuntimeError("openai SDK required for DashScope compat mode") from e

    api_key = _get_key()
    client = OpenAI(api_key=api_key, base_url=DASHSCOPE_BASE_URL)

    today = _date.today().isoformat()
    prompt = SHARED_PROMPT_TEMPLATE.format(
        town_slug=fixture.slug, town_name=fixture.town_name,
        target_fy=fixture.fy,
        town_meeting_date=fixture.town_meeting_date.isoformat() if fixture.town_meeting_date else "unknown",
        today=today,
        total_pages=fixture.total_pages,
    )

    logger.info("[e2e-qwen3] rendering %d pages", fixture.total_pages)
    pngs = _render_pdf_pages(fixture.pdf_path)

    content = [{"type": "text", "text": prompt}]
    for png in pngs:
        b64 = base64.standard_b64encode(png).decode("ascii")
        content.append({
            "type": "image_url",
            "image_url": {"url": f"data:image/png;base64,{b64}"},
        })

    logger.info("[e2e-qwen3] calling %s via DashScope with %d images", MODEL_ID, len(pngs))
    t0 = time.time()
    resp = await asyncio.to_thread(
        client.chat.completions.create,
        model=MODEL_ID,
        messages=[{"role": "user", "content": content}],
        response_format={"type": "json_object"},
        max_tokens=32768,
    )
    wall = time.time() - t0

    raw_json = resp.choices[0].message.content
    compact = CompactDoc.model_validate_json(raw_json)
    logger.info("[e2e-qwen3] done in %.1fs: %d funds, %d line items",
                wall, len(compact.funds), len(compact.line_items))

    (work_dir / "compact.json").write_text(compact.model_dump_json(indent=2))

    published = compose_published_from_compact(
        compact=compact, town_slug=fixture.slug, town_name=fixture.town_name,
        run_id=run_id, model_name=MODEL_ID, pass_label="e2e-qwen3",
    )

    # Qwen-VL-Max DashScope international: ~$3/M in, $9/M out
    in_tok = resp.usage.prompt_tokens if resp.usage else 0
    out_tok = resp.usage.completion_tokens if resp.usage else 0
    cost = (in_tok / 1_000_000) * 3.0 + (out_tok / 1_000_000) * 9.0
    extras = {
        "cost_usd": round(cost, 4),
        "wall_seconds": round(wall, 1),
        "input_tokens": in_tok, "output_tokens": out_tok,
        "n_pages_rendered": len(pngs),
        "n_funds_compact": len(compact.funds),
        "n_line_items_compact": len(compact.line_items),
    }
    return published, extras
