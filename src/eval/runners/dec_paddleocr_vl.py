"""DEC-PADDLEOCR-VL runner: PaddleOCR-VL-1.5 (0.9B) self-hosted on L4.

Per the 2026 SOTA report (key finding 1): PaddleOCR-VL-1.5 scores 94.5
on OmniDocBench v1.5 — beating Gemini 3 Pro (90.33) and GPT-5.2 (85.4).
Apache 2.0; deployable on a single consumer GPU.

Requires VLM_HTTP_BASE_URL env var pointing to a vLLM-served endpoint.
Set it in the user's shell before invoking eval.
"""
from __future__ import annotations

import logging
import time
from pathlib import Path

from .._compact import compose_published_from_compact
from .._parser_to_compact import parser_text_to_compact
from ..types import TownFixture
from . import _vllm_shared as vllm

logger = logging.getLogger(__name__)

MODEL_ID = "PaddlePaddle/PaddleOCR-VL"  # HuggingFace org/repo
CACHE_ROOT = Path("/tmp/pdf-eval/paddleocr-cache")


async def extract(*, fixture: TownFixture, run_id: str, work_dir: Path) -> tuple[dict, dict]:
    base_url = vllm.get_base_url()
    if not base_url:
        raise RuntimeError(
            "VLM_HTTP_BASE_URL not set. Stand up a vLLM endpoint serving "
            f"{MODEL_ID} on the L4 image and export the URL."
        )

    cache_path = CACHE_ROOT / f"{fixture.slug}-{fixture.fy}-paddleocr-vl.md"
    if cache_path.exists():
        logger.info("[dec-paddleocr-vl] cache hit %s", cache_path)
        md = cache_path.read_text()
    else:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        logger.info("[dec-paddleocr-vl] rendering %d pages and calling vLLM",
                    fixture.total_pages)
        pngs = vllm.render_pdf_pages(fixture.pdf_path, dpi=192)  # PaddleOCR-VL prefers higher DPI
        t0 = time.time()
        per_page = await vllm.call_vllm_per_page(
            base_url=base_url, model_id=MODEL_ID,
            page_images=pngs, prompt=vllm.PARSE_PROMPT,
            max_concurrency=4, max_tokens_per_page=4096,
        )
        wall = time.time() - t0
        md_parts = [f"\n## Page {i+1}\n\n{p}\n" for i, p in enumerate(per_page)]
        md = "\n".join(md_parts)
        cache_path.write_text(md)
        logger.info("[dec-paddleocr-vl] %.1fs total, %d chars",
                    wall, len(md))

    (work_dir / "parser-output.md").write_text(md)
    compact = await parser_text_to_compact(
        parser_text=md,
        parser_name=f"{MODEL_ID} (decoupled VLM, self-hosted L4)",
        town_slug=fixture.slug, town_name=fixture.town_name,
        target_fy=fixture.fy,
        town_meeting_date=fixture.town_meeting_date,
        total_pages=fixture.total_pages,
    )
    (work_dir / "compact.json").write_text(compact.model_dump_json(indent=2))

    published = compose_published_from_compact(
        compact=compact, town_slug=fixture.slug, town_name=fixture.town_name,
        run_id=run_id, model_name=f"{MODEL_ID}+gemini-3.1-pro",
        pass_label="dec-paddleocr-vl",
    )
    extras = {
        "cost_usd": round(fixture.total_pages * 0.001 + 0.4, 2),  # GPU + Pro structuring
        "n_funds_compact": len(compact.funds),
        "n_line_items_compact": len(compact.line_items),
    }
    return published, extras
