"""HYB-MINERU-PRO-FLASH: MinerU 2.5 cells (self-hosted) + Pro recipe + Flash-Lite."""
from __future__ import annotations

import logging
import re
import time
from pathlib import Path

from . import _hybrid_shared as hyb
from . import _vllm_shared as vllm
from .dec_mineru25 import MODEL_ID
from ..types import TownFixture

logger = logging.getLogger(__name__)
CACHE_ROOT = Path("/tmp/pdf-eval/mineru25-cache")


def _markdown_to_raw_tables(md: str) -> list[dict]:
    page_re = re.compile(r"^#+\s*Page\s+(\d+)", re.IGNORECASE)
    sections = []
    current_page = 0
    current = []
    for line in md.splitlines():
        m = page_re.match(line.strip())
        if m:
            if current:
                sections.append((current_page, current))
            current_page = int(m.group(1))
            current = []
        else:
            current.append(line)
    if current:
        sections.append((current_page, current))

    raw_tables: list[dict] = []
    for page, lines in sections:
        rows = []
        for line in lines:
            line = line.strip()
            if line.startswith("|") and line.endswith("|"):
                if re.match(r"^\|[\s\-:|]+\|$", line):
                    continue
                cells = [c.strip() for c in line.strip("|").split("|")]
                rows.append(cells)
        if rows:
            raw_tables.append({"page": page, "rows": rows})
    return raw_tables


async def extract(*, fixture: TownFixture, run_id: str, work_dir: Path) -> tuple[dict, dict]:
    base_url = vllm.get_base_url()
    if not base_url:
        raise RuntimeError(
            "VLM_HTTP_BASE_URL not set. Stand up MinerU 2.5 on L4 first."
        )

    cache_path = CACHE_ROOT / f"{fixture.slug}-{fixture.fy}-mineru25.md"
    if cache_path.exists():
        md = cache_path.read_text()
    else:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        pngs = vllm.render_pdf_pages(fixture.pdf_path, dpi=144)
        per_page = await vllm.call_vllm_per_page(
            base_url=base_url, model_id=MODEL_ID,
            page_images=pngs, prompt=vllm.PARSE_PROMPT,
        )
        md = "\n".join(f"\n## Page {i+1}\n\n{p}\n" for i, p in enumerate(per_page))
        cache_path.write_text(md)

    raw_tables = _markdown_to_raw_tables(md)
    logger.info("[hyb-mineru] derived %d raw_tables", len(raw_tables))
    parser_cost = round(fixture.total_pages * 0.001, 3)
    return await hyb.run_hybrid(
        fixture=fixture, run_id=run_id, work_dir=work_dir,
        parser_name="mineru25", raw_tables=raw_tables,
        parser_cost_usd=parser_cost, pass_label="hyb-mineru-pro-flash",
    )
