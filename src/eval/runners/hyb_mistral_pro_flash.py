"""HYB-MISTRAL-PRO-FLASH: Mistral OCR cells + Pro vision recipe + Flash-Lite per-fund.

This is the Stage 2 v3 reference architecture, kept as a known-failing
baseline to compare against.
"""
from __future__ import annotations

import json
import logging
import tempfile
from pathlib import Path

from extractors import mistral_ocr
from harness.common import slice_pdf

from . import _hybrid_shared as hyb
from ..types import TownFixture

logger = logging.getLogger(__name__)
CACHE_ROOT = Path("/tmp/pdf-eval/mistral-cache")


async def extract(*, fixture: TownFixture, run_id: str, work_dir: Path) -> tuple[dict, dict]:
    cache_path = CACHE_ROOT / f"{fixture.slug}-{fixture.fy}-mistral.json"
    if cache_path.exists():
        cached = json.loads(cache_path.read_text())
        raw_tables = cached["raw_tables"]
        parser_cost = cached.get("cost_usd", 0.0)
        logger.info("[hyb-mistral] cache hit %s", cache_path)
    else:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
            sliced = Path(tmp.name)
        try:
            slice_pdf(fixture.pdf_path, list(range(1, fixture.total_pages + 1)), sliced)
            result = mistral_ocr.extract_tables(sliced, list(range(1, fixture.total_pages + 1)))
        finally:
            sliced.unlink(missing_ok=True)
        if result.error:
            raise RuntimeError(f"Mistral failed: {result.error}")
        raw_tables = result.raw_tables
        parser_cost = float(result.cost_usd or 0.0)
        cache_path.write_text(json.dumps({
            "raw_tables": raw_tables, "cost_usd": parser_cost,
        }))
    return await hyb.run_hybrid(
        fixture=fixture, run_id=run_id, work_dir=work_dir,
        parser_name="mistral-ocr-3", raw_tables=raw_tables,
        parser_cost_usd=parser_cost, pass_label="hyb-mistral-pro-flash",
    )
