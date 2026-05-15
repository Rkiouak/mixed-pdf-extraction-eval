"""HYB-REDUCTO-PRO-FLASH: Reducto cells + Pro recipe + Flash-Lite per-fund.

The SOTA-recommended hybrid for financial filings. Reducto's 90.2%
RD-TableBench beats Mistral on real complex tables, so this should
fix the cell-quality issues that may have hurt HYB-MISTRAL-PRO-FLASH.
"""
from __future__ import annotations

import asyncio
import json
import logging
import re
import subprocess
import time
from html.parser import HTMLParser
from pathlib import Path

import requests

from . import _hybrid_shared as hyb
from .comm_reducto import (
    REDUCTO_API_BASE, _get_key, _parse_reducto,
    REDUCTO_CREDIT_USD, REDUCTO_FALLBACK_CREDITS_PER_PAGE,
)
from ..types import TownFixture

logger = logging.getLogger(__name__)
CACHE_ROOT = Path("/tmp/pdf-eval/reducto-cache")


class _HTMLTableRowParser(HTMLParser):
    """Pull <tr>/<td>/<th> rows out of a Reducto Table block's HTML.

    Reducto's agentic OCR emits each table as a single
    `<table><tr><th>...</th>...</tr><tr><td>...</td>...</tr>...</table>`
    string in `block.content`. Cells often have inline newlines
    ("2024\nActual"); we collapse internal whitespace and strip.
    """

    def __init__(self) -> None:
        super().__init__()
        self.rows: list[list[str]] = []
        self._row: list[str] | None = None
        self._cell_chunks: list[str] | None = None

    def handle_starttag(self, tag: str, attrs):  # type: ignore[override]
        if tag == "tr":
            self._row = []
        elif tag in ("td", "th"):
            self._cell_chunks = []

    def handle_endtag(self, tag: str) -> None:  # type: ignore[override]
        if tag == "tr":
            if self._row is not None:
                self.rows.append(self._row)
            self._row = None
        elif tag in ("td", "th"):
            if self._row is not None and self._cell_chunks is not None:
                cell_text = " ".join(self._cell_chunks).strip()
                cell_text = re.sub(r"\s+", " ", cell_text)
                self._row.append(cell_text)
            self._cell_chunks = None

    def handle_data(self, data: str) -> None:  # type: ignore[override]
        if self._cell_chunks is not None:
            self._cell_chunks.append(data)


def _reducto_to_raw_tables(parse_result: dict) -> list[dict]:
    """Convert Reducto's chunked output into the raw_tables shape that
    classifier.skeleton + reconcile_loop expect.

    Reducto agentic OCR emits each detected table as a Table-typed
    block with HTML content. We also look for markdown-pipe tables
    inline in chunk content as a defensive fallback.
    """
    raw_tables: list[dict] = []
    chunks = (parse_result.get("result") or {}).get("chunks") or parse_result.get("chunks") or []
    for ch in chunks:
        for blk in (ch.get("blocks") or []):
            page = (blk.get("bbox") or {}).get("page") or blk.get("page_no") or 0
            content = blk.get("content") or blk.get("text") or ""
            if not content:
                continue
            block_type = blk.get("type") or ""
            rows: list[list[str]] = []
            if "<table" in content.lower() or block_type == "Table":
                parser = _HTMLTableRowParser()
                try:
                    parser.feed(content)
                except Exception as e:  # malformed HTML
                    logger.warning("[hyb-reducto] HTML parse failed on page %s: %s", page, e)
                else:
                    rows = [r for r in parser.rows if any(c for c in r)]
            else:
                # Defensive: legacy markdown-pipe tables.
                for line in content.splitlines():
                    line = line.strip()
                    if line.startswith("|") and line.endswith("|"):
                        if re.match(r"^\|[\s\-:|]+\|$", line):
                            continue
                        cells = [c.strip() for c in line.strip("|").split("|")]
                        rows.append(cells)
            if rows:
                raw_tables.append({"page": int(page or 0), "rows": rows})
    return raw_tables


async def extract(*, fixture: TownFixture, run_id: str, work_dir: Path) -> tuple[dict, dict]:
    cache_path = CACHE_ROOT / f"{fixture.slug}-{fixture.fy}-reducto.json"
    if cache_path.exists():
        parse_result = json.loads(cache_path.read_text())
        logger.info("[hyb-reducto] cache hit %s", cache_path)
    else:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        api_key = _get_key()
        logger.info("[hyb-reducto] running Reducto agentic OCR")
        parse_result = await asyncio.to_thread(_parse_reducto, fixture.pdf_path, api_key)
        cache_path.write_text(json.dumps(parse_result))

    raw_tables = _reducto_to_raw_tables(parse_result)
    logger.info("[hyb-reducto] derived %d raw_tables from Reducto chunks", len(raw_tables))

    # Authoritative billed cost from the parse response; fall back to a
    # per-page average only when an older cached blob lacks `usage`.
    usage = (parse_result.get("usage") or {})
    credits_used = float(usage.get("credits") or 0.0)
    if credits_used:
        parser_cost = round(credits_used * REDUCTO_CREDIT_USD, 4)
    else:
        parser_cost = round(
            fixture.total_pages * REDUCTO_FALLBACK_CREDITS_PER_PAGE * REDUCTO_CREDIT_USD, 4
        )
    logger.info("[hyb-reducto] cost: %.4f USD (credits=%s, breakdown=%s)",
                parser_cost, credits_used, usage.get("credit_breakdown"))
    return await hyb.run_hybrid(
        fixture=fixture, run_id=run_id, work_dir=work_dir,
        parser_name="reducto-agentic", raw_tables=raw_tables,
        parser_cost_usd=parser_cost, pass_label="hyb-reducto-pro-flash",
    )
