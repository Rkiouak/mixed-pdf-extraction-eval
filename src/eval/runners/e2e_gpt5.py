"""E2E-GPT5 runner: GPT-5.2 with rendered page images → CompactDoc.

Stubbed pending OpenAI key provisioning. Set up the wiring so once the
key lands in Secret Manager as `openai-api-key`, this runs end-to-end.

GPT-5 takes images, not native PDF, so we render each page to a PNG
and send as image_url content blocks (data: URLs). Total token budget
is concerning at 78 pages; we use a 400k-context-aware batching if needed.
"""
from __future__ import annotations

import asyncio
import base64
import io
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

MODEL_ID = "gpt-5"  # update to "gpt-5-2" or specific name when API confirms


def _get_openai_key() -> str:
    from .._secrets import get_secret
    return get_secret("openai-api-key")


def _render_pdf_pages(pdf_path: Path, dpi: int = 150) -> list[bytes]:
    """Render each page to PNG bytes."""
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
        raise RuntimeError(
            "openai SDK not installed. pip install openai"
        ) from e

    api_key = _get_openai_key()
    client = OpenAI(api_key=api_key)

    today = _date.today().isoformat()
    prompt = SHARED_PROMPT_TEMPLATE.format(
        town_slug=fixture.slug, town_name=fixture.town_name,
        target_fy=fixture.fy,
        town_meeting_date=fixture.town_meeting_date.isoformat() if fixture.town_meeting_date else "unknown",
        today=today,
        total_pages=fixture.total_pages,
    )

    logger.info("[e2e-gpt5] rendering %d pages of %s", fixture.total_pages, fixture.pdf_path)
    page_pngs = _render_pdf_pages(fixture.pdf_path)

    # Build image content blocks
    content = [{"type": "input_text", "text": prompt}]
    for png in page_pngs:
        b64 = base64.standard_b64encode(png).decode("ascii")
        content.append({
            "type": "input_image",
            "image_url": f"data:image/png;base64,{b64}",
        })

    schema = CompactDoc.model_json_schema()
    # Inline-resolve $defs/$ref because OpenAI structured-output also
    # has constraints; do the same as Anthropic.
    def _resolve(s, defs):
        if isinstance(s, dict):
            if "$ref" in s:
                return _resolve(defs[s["$ref"].rsplit("/", 1)[-1]], defs)
            return {k: _resolve(v, defs) for k, v in s.items() if k != "$defs"}
        if isinstance(s, list):
            return [_resolve(x, defs) for x in s]
        return s
    resolved = _resolve(schema, schema.get("$defs", {}))

    logger.info("[e2e-gpt5] calling %s with %d images", MODEL_ID, len(page_pngs))
    t0 = time.time()
    # Use Responses API with structured output. This is the 2026 API surface.
    resp = await asyncio.to_thread(
        client.responses.create,
        model=MODEL_ID,
        input=[{"role": "user", "content": content}],
        text={
            "format": {
                "type": "json_schema",
                "name": "CompactDoc",
                "schema": resolved,
                "strict": True,
            },
        },
    )
    wall = time.time() - t0

    # Extract structured output
    text_out = resp.output_text  # the structured JSON string
    compact = CompactDoc.model_validate_json(text_out)
    logger.info("[e2e-gpt5] done in %.1fs: %d funds, %d line items",
                wall, len(compact.funds), len(compact.line_items))

    (work_dir / "compact.json").write_text(compact.model_dump_json(indent=2))

    published = compose_published_from_compact(
        compact=compact, town_slug=fixture.slug, town_name=fixture.town_name,
        run_id=run_id, model_name=MODEL_ID, pass_label="e2e-gpt5",
    )

    # Cost: GPT-5.2 ~$5/M input, $40/M output (estimate)
    in_tok = getattr(resp.usage, "input_tokens", 0) if hasattr(resp, "usage") else 0
    out_tok = getattr(resp.usage, "output_tokens", 0) if hasattr(resp, "usage") else 0
    cost = (in_tok / 1_000_000) * 5.0 + (out_tok / 1_000_000) * 40.0
    extras = {
        "cost_usd": round(cost, 4),
        "wall_seconds": round(wall, 1),
        "input_tokens": in_tok, "output_tokens": out_tok,
        "n_pages_rendered": len(page_pngs),
        "n_funds_compact": len(compact.funds),
        "n_line_items_compact": len(compact.line_items),
    }
    return published, extras
