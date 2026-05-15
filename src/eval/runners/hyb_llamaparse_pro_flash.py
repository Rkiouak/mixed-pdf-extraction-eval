"""HYB-LLAMAPARSE-PRO-FLASH: LlamaParse premium cells + Pro recipe + Flash-Lite."""
from __future__ import annotations

import logging
import re
from pathlib import Path

from . import _hybrid_shared as hyb
from .comm_llamaparse import _parse_llamaparse, _get_key
from ..types import TownFixture

logger = logging.getLogger(__name__)
CACHE_ROOT = Path("/tmp/pdf-eval/llamaparse-cache")


def _markdown_to_raw_tables(md: str) -> list[dict]:
    """LlamaParse markdown output: split by `## Page N` headers, then
    parse `| col | col |` table rows per page section.
    """
    page_re = re.compile(r"^#+\s*Page\s+(\d+)", re.IGNORECASE)
    sections: list[tuple[int, list[str]]] = []
    current_page = 0
    current_lines: list[str] = []
    for line in md.splitlines():
        m = page_re.match(line.strip())
        if m:
            if current_lines:
                sections.append((current_page, current_lines))
            current_page = int(m.group(1))
            current_lines = []
        else:
            current_lines.append(line)
    if current_lines:
        sections.append((current_page, current_lines))

    raw_tables: list[dict] = []
    for page, lines in sections:
        rows: list[list[str]] = []
        for line in lines:
            line = line.strip()
            if line.startswith("|") and line.endswith("|"):
                if re.match(r"^\|[\s\-:|]+\|$", line):
                    continue  # separator
                cells = [c.strip() for c in line.strip("|").split("|")]
                rows.append(cells)
        if rows:
            raw_tables.append({"page": page, "rows": rows})
    return raw_tables


async def extract(*, fixture: TownFixture, run_id: str, work_dir: Path) -> tuple[dict, dict]:
    import asyncio
    cache_path = CACHE_ROOT / f"{fixture.slug}-{fixture.fy}-llamaparse.md"
    if cache_path.exists():
        md = cache_path.read_text()
        logger.info("[hyb-llamaparse] cache hit %s", cache_path)
    else:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        api_key = _get_key()
        logger.info("[hyb-llamaparse] parsing via LlamaParse premium")
        md = await asyncio.to_thread(_parse_llamaparse, fixture.pdf_path, api_key)
        cache_path.write_text(md)

    raw_tables = _markdown_to_raw_tables(md)
    logger.info("[hyb-llamaparse] derived %d raw_tables", len(raw_tables))
    parser_cost = round(fixture.total_pages * 0.003, 3)
    return await hyb.run_hybrid(
        fixture=fixture, run_id=run_id, work_dir=work_dir,
        parser_name="llamaparse-premium", raw_tables=raw_tables,
        parser_cost_usd=parser_cost, pass_label="hyb-llamaparse-pro-flash",
    )
