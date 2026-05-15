"""PP-StructureV3 wrapper — the existing pilot baseline."""
from __future__ import annotations

import re
import time
from pathlib import Path

from harness.common import ExtractorResult, TableHTMLParser

NAME = "pp-structure"


_pipeline = None


def _get_pipeline():
    global _pipeline
    if _pipeline is None:
        from paddleocr import PPStructureV3
        _pipeline = PPStructureV3(
            use_chart_recognition=False,
            use_seal_recognition=False,
            use_formula_recognition=False,
        )
    return _pipeline


def extract_tables(pdf_path: Path, pages_1based: list[int]) -> ExtractorResult:
    pipeline = _get_pipeline()
    cells: list[str] = []
    labels: list[str] = []
    raw_tables: list[dict] = []
    t0 = time.time()
    pages_processed = 0

    try:
        for page_idx, result in enumerate(pipeline.predict(str(pdf_path)), start=1):
            pages_processed += 1
            blob = result.json
            res = (blob or {}).get("res") if isinstance(blob, dict) else None
            if not isinstance(res, dict):
                continue
            for tr in res.get("table_res_list") or []:
                html = (tr or {}).get("pred_html")
                if not html:
                    continue
                parser = TableHTMLParser()
                parser.feed(html)
                raw_tables.append({"page": page_idx, "rows": parser.rows})
                for row in parser.rows:
                    for cell in row:
                        txt = re.sub(r"\s+", " ", (cell or "").strip())
                        if txt:
                            cells.append(txt)
                    if row and row[0] and row[0].strip():
                        labels.append(re.sub(r"\s+", " ", row[0].strip()))
    except Exception as e:
        return ExtractorResult(
            name=NAME, error=f"{type(e).__name__}: {e}",
            wall_seconds=time.time() - t0, pages_processed=pages_processed,
        )

    return ExtractorResult(
        name=NAME,
        cells=cells,
        first_col_labels=labels,
        raw_tables=raw_tables,
        wall_seconds=time.time() - t0,
        pages_processed=pages_processed,
        cost_usd=0.0,
    )
