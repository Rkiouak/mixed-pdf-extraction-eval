"""MID-DOCAI-LAYOUT runner: GCP Document AI Layout Parser → markdown → Pro → PublishedBudget."""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path

from extractors import docai_layout

from .._compact import compose_published_from_compact
from .._parser_to_compact import parser_text_to_compact
from ..types import TownFixture

logger = logging.getLogger(__name__)

CACHE_ROOT = Path("/tmp/pdf-eval/docai-cache")


def _walk_to_markdown(blocks: list[dict], depth: int = 0) -> list[str]:
    out: list[str] = []
    for b in blocks:
        tb = b.get("textBlock") or {}
        tab = b.get("tableBlock") or {}
        if tb:
            ttype = (tb.get("type") or "").lower()
            text = (tb.get("text") or "").strip()
            if ttype.startswith("heading-"):
                lvl = ttype.split("-")[1] if "-" in ttype else "1"
                try:
                    lvl_int = int(lvl)
                except ValueError:
                    lvl_int = 1
                out.append("\n" + ("#" * lvl_int) + " " + text + "\n")
            elif text:
                out.append(text)
            if tb.get("blocks"):
                out.extend(_walk_to_markdown(tb["blocks"], depth + 1))
        if tab:
            for row_kind in ("headerRows", "bodyRows"):
                for row in (tab.get(row_kind) or []):
                    cells = []
                    for cell in (row.get("cells") or []):
                        cell_text_parts = []
                        for cb in (cell.get("blocks") or []):
                            ctb = cb.get("textBlock") or {}
                            if ctb.get("text"):
                                cell_text_parts.append(ctb["text"].strip())
                        cells.append(" ".join(cell_text_parts))
                    out.append("| " + " | ".join(cells) + " |")
            out.append("")
    return out


async def extract(*, fixture: TownFixture, run_id: str, work_dir: Path) -> tuple[dict, dict]:
    cache_path = CACHE_ROOT / f"{fixture.slug}-{fixture.fy}-docai-layout.json"
    if cache_path.exists():
        logger.info("[mid-docai-layout] cache hit %s", cache_path)
        shards = json.loads(cache_path.read_text())["shards"]
        ocr_cost = round(fixture.total_pages * 0.030, 2)
    else:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        out = work_dir / "docai-raw.json"
        logger.info("[mid-docai-layout] running batch DocAI Layout Parser")
        summary = docai_layout.extract(fixture.pdf_path, out, run_id=run_id)
        shards = json.loads(out.read_text())["shards"]
        cache_path.write_text(json.dumps({"shards": shards}))
        ocr_cost = summary["cost_usd_est"]

    blocks: list[dict] = []
    for d in shards:
        dl = d.get("documentLayout") or {}
        blocks.extend(dl.get("blocks") or [])

    md = "\n".join(_walk_to_markdown(blocks))
    (work_dir / "parser-output.md").write_text(md)

    compact = await parser_text_to_compact(
        parser_text=md,
        parser_name="GCP Document AI Layout Parser (LAYOUT_PARSER_PROCESSOR)",
        town_slug=fixture.slug, town_name=fixture.town_name,
        target_fy=fixture.fy,
        town_meeting_date=fixture.town_meeting_date,
        total_pages=fixture.total_pages,
    )
    (work_dir / "compact.json").write_text(compact.model_dump_json(indent=2))
    logger.info("[mid-docai-layout] compact: %d funds, %d line items",
                len(compact.funds), len(compact.line_items))

    published = compose_published_from_compact(
        compact=compact, town_slug=fixture.slug, town_name=fixture.town_name,
        run_id=run_id, model_name="docai-layout-parser+gemini-3.1-pro",
        pass_label="mid-docai-layout",
    )
    extras = {
        "cost_usd": ocr_cost + 0.4,
        "n_blocks": len(blocks),
        "n_funds_compact": len(compact.funds),
        "n_line_items_compact": len(compact.line_items),
    }
    return published, extras
