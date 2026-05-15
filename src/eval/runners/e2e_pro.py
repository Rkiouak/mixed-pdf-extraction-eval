"""E2E-PRO runner: Gemini 3.1 Pro single-call → CompactDoc → PublishedBudget."""
from __future__ import annotations

import json
import logging
import time
from datetime import date as _date
from pathlib import Path

from vertexai.generative_models import GenerativeModel, Part

from classifier._gemini import call_gemini_json, GEMINI_31_PRO_MODEL

from .._compact import (
    CompactDoc, SHARED_PROMPT_TEMPLATE, compose_published_from_compact,
)
from ..types import TownFixture

logger = logging.getLogger(__name__)


async def extract(*, fixture: TownFixture, run_id: str, work_dir: Path) -> tuple[dict, dict]:
    pdf_bytes = fixture.pdf_path.read_bytes()
    pdf_part = Part.from_data(pdf_bytes, mime_type="application/pdf")
    today = _date.today().isoformat()
    prompt = SHARED_PROMPT_TEMPLATE.format(
        town_slug=fixture.slug, town_name=fixture.town_name,
        target_fy=fixture.fy,
        town_meeting_date=fixture.town_meeting_date.isoformat() if fixture.town_meeting_date else "unknown",
        today=today,
        total_pages=fixture.total_pages,
    )

    model = GenerativeModel(GEMINI_31_PRO_MODEL)
    logger.info("[e2e-pro] %s/%d (%.1fMB PDF)", fixture.slug, fixture.fy,
                len(pdf_bytes) / 1e6)
    t0 = time.time()
    # Pro's combined cap (output + thinking) is ~65k. For a 250-line-item
    # document we need most of that for output. Empirically thinking=0
    # produces an empty doc (model doesn't process the PDF), thinking=24k
    # leaves too little for output (truncates at line 4262 / ~250 lines).
    # Set a small thinking budget (~4k) to keep reasoning enabled while
    # leaving ~60k for the structured output.
    import os as _os
    _os.environ["CIVIC_THINKING_BUDGET"] = "4096"
    compact = await call_gemini_json(
        model=model, parts=[pdf_part, prompt],
        max_output_tokens=65536,
        response_model=CompactDoc,
        max_thinking=True,
    )
    wall = time.time() - t0
    logger.info("[e2e-pro] done in %.1fs: %d funds, %d line items",
                wall, len(compact.funds), len(compact.line_items))

    # Save the compact JSON for posterity
    (work_dir / "compact.json").write_text(compact.model_dump_json(indent=2))

    published = compose_published_from_compact(
        compact=compact, town_slug=fixture.slug, town_name=fixture.town_name,
        run_id=run_id, model_name="gemini-3.1-pro-preview", pass_label="e2e-pro",
    )

    # Cost estimate: Pro pricing on PDF input is bundled with vision tokens.
    # Rough back-of-envelope: ~$1.00 per 78-page document with thinking.
    n_pages = fixture.total_pages
    cost_est = round(0.013 * n_pages, 2)
    extras = {
        "cost_usd": cost_est,
        "wall_seconds": round(wall, 1),
        "n_funds_compact": len(compact.funds),
        "n_line_items_compact": len(compact.line_items),
    }
    return published, extras
