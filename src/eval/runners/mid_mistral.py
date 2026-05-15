"""MID-MISTRAL runner: Mistral OCR 3 → markdown → Pro structuring → PublishedBudget.

The 2026 SOTA report places Mistral OCR 3 at olmOCR-Bench 72.0 — middle
tier. This runner tests it as a structured-Markdown source feeding a
Pro structuring pass.
"""
from __future__ import annotations

import json
import logging
import tempfile
import time
from pathlib import Path

from extractors import mistral_ocr
from harness.common import slice_pdf

from .._compact import compose_published_from_compact
from .._parser_to_compact import parser_text_to_compact
from ..types import TownFixture

logger = logging.getLogger(__name__)

CACHE_ROOT = Path("/tmp/pdf-eval/mistral-cache")


def _mistral_text_from_result(result) -> str:
    """Render Mistral's per-page raw_tables back to Markdown for the LLM."""
    out_lines = []
    by_page: dict[int, list[dict]] = {}
    for tbl in result.raw_tables:
        by_page.setdefault(int(tbl.get("page") or 0), []).append(tbl)
    for page in sorted(by_page.keys()):
        out_lines.append(f"\n## Page {page}\n")
        for tbl in by_page[page]:
            for row in (tbl.get("rows") or []):
                cells = " | ".join((c or "").strip() for c in row)
                out_lines.append(f"| {cells} |")
            out_lines.append("")
    return "\n".join(out_lines)


async def extract(*, fixture: TownFixture, run_id: str, work_dir: Path) -> tuple[dict, dict]:
    cache_path = CACHE_ROOT / f"{fixture.slug}-{fixture.fy}-mistral.json"
    if cache_path.exists():
        logger.info("[mid-mistral] cache hit %s", cache_path)
        cached = json.loads(cache_path.read_text())
        # Reconstitute as a thin object with .raw_tables / .cost_usd
        class _R:
            raw_tables = cached["raw_tables"]
            cost_usd = cached.get("cost_usd", 0.0)
            error = None
        result = _R()
    else:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        logger.info("[mid-mistral] running Mistral OCR over %s", fixture.pdf_path)
        pages = list(range(1, fixture.total_pages + 1))
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
            sliced = Path(tmp.name)
        try:
            slice_pdf(fixture.pdf_path, pages, sliced)
            t0 = time.time()
            result = mistral_ocr.extract_tables(sliced, pages)
            mistral_wall = time.time() - t0
        finally:
            sliced.unlink(missing_ok=True)
        if result.error:
            raise RuntimeError(f"Mistral failed: {result.error}")
        cache_path.write_text(json.dumps({
            "raw_tables": result.raw_tables,
            "cost_usd": result.cost_usd,
        }, indent=2))
        logger.info("[mid-mistral] cached %d tables in %.1fs", len(result.raw_tables), mistral_wall)

    parser_text = _mistral_text_from_result(result)
    (work_dir / "parser-output.md").write_text(parser_text)

    compact = await parser_text_to_compact(
        parser_text=parser_text,
        parser_name="Mistral OCR 3 (mistral-ocr-2512)",
        town_slug=fixture.slug, town_name=fixture.town_name,
        target_fy=fixture.fy,
        town_meeting_date=fixture.town_meeting_date,
        total_pages=fixture.total_pages,
    )
    (work_dir / "compact.json").write_text(compact.model_dump_json(indent=2))
    logger.info("[mid-mistral] compact: %d funds, %d line items",
                len(compact.funds), len(compact.line_items))

    published = compose_published_from_compact(
        compact=compact, town_slug=fixture.slug, town_name=fixture.town_name,
        run_id=run_id, model_name="mistral-ocr-2512+gemini-3.1-pro",
        pass_label="mid-mistral",
    )

    extras = {
        "cost_usd": float(getattr(result, "cost_usd", 0.0) or 0.0) + 0.4,  # OCR + Pro structuring
        "n_tables": len(result.raw_tables),
        "n_funds_compact": len(compact.funds),
        "n_line_items_compact": len(compact.line_items),
    }
    return published, extras
