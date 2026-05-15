"""Mistral OCR 3 API wrapper.

Endpoint: https://api.mistral.ai/v1/ocr
Pricing as of Dec 2024: $0.002/page (50% batch discount → $0.001/page).
Output: JSON with per-page markdown + structured table HTML preserving
rowspan/colspan for merged cells.
"""
from __future__ import annotations

import base64
import json
import re
import time
from pathlib import Path

import requests

from harness.common import ExtractorResult, TableHTMLParser, get_secret

NAME = "mistral-ocr"
PRICE_PER_PAGE = 0.002


def extract_tables(pdf_path: Path, pages_1based: list[int]) -> ExtractorResult:
    """Send the full sliced PDF to Mistral OCR 3 and parse the response."""
    api_key = get_secret("mistral-api-key")
    pdf_b64 = base64.b64encode(pdf_path.read_bytes()).decode("ascii")

    payload = {
        "model": "mistral-ocr-latest",
        "document": {
            "type": "document_url",
            "document_url": f"data:application/pdf;base64,{pdf_b64}",
        },
        "include_image_base64": False,
    }

    cells: list[str] = []
    labels: list[str] = []
    raw_tables: list[dict] = []
    t0 = time.time()
    pages_processed = 0

    try:
        response = requests.post(
            "https://api.mistral.ai/v1/ocr",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json=payload,
            timeout=600,
        )
        response.raise_for_status()
        body = response.json()
    except Exception as e:
        return ExtractorResult(
            name=NAME, error=f"{type(e).__name__}: {e}",
            wall_seconds=time.time() - t0, pages_processed=pages_processed,
        )

    pages = body.get("pages") or []
    pages_processed = len(pages)

    # Mistral OCR 3 returns tables as GitHub-flavored markdown table
    # syntax inside each page's `markdown` field — not HTML. A table is
    # a contiguous block of lines starting and ending with `|`, with a
    # separator row of `| --- | --- | ... |` after the header.
    md_separator = re.compile(r"^\s*\|\s*:?-+:?\s*(\|\s*:?-+:?\s*)+\|\s*$")

    def _parse_md_tables(md: str) -> list[list[list[str]]]:
        """Return list of tables; each table is a list of rows; each row
        is a list of cell strings."""
        out: list[list[list[str]]] = []
        cur: list[list[str]] = []
        for raw in md.split("\n"):
            line = raw.rstrip()
            if line.lstrip().startswith("|"):
                # Separator row — skip but still in a table
                if md_separator.match(line):
                    continue
                # Split on | and drop leading/trailing empty cells
                parts = [c.strip() for c in line.strip().strip("|").split("|")]
                cur.append(parts)
            else:
                if cur:
                    out.append(cur)
                    cur = []
        if cur:
            out.append(cur)
        return out

    for page_idx, page in enumerate(pages, start=1):
        md = page.get("markdown") or ""
        for tbl in _parse_md_tables(md):
            raw_tables.append({"page": page_idx, "rows": tbl})
            for row in tbl:
                for cell in row:
                    txt = re.sub(r"\s+", " ", (cell or "").strip())
                    if txt:
                        cells.append(txt)
                if row and row[0] and row[0].strip():
                    labels.append(re.sub(r"\s+", " ", row[0].strip()))

    usage = body.get("usage_info") or body.get("usage") or {}
    pages_billed = usage.get("pages_processed") or pages_processed

    return ExtractorResult(
        name=NAME,
        cells=cells,
        first_col_labels=labels,
        raw_tables=raw_tables,
        wall_seconds=time.time() - t0,
        pages_processed=pages_processed,
        tokens_used=None,
        cost_usd=round(pages_billed * PRICE_PER_PAGE, 4),
    )
