"""MinerU 2.5-Pro / 3.x wrapper.

Open-source, dual VLM+OCR engine; auto-detects scanned vs vector.
Source: https://github.com/opendatalab/MinerU

The library exposes `mineru.cli.common.do_parse(output_dir, pdf_file_names,
pdf_bytes_list, p_lang_list)` which writes a per-document directory
under output_dir containing:

  {pdf_basename}_content_list.json    # the structured per-element list
  {pdf_basename}_middle_json.json      # raw layout detection results
  {pdf_basename}.md                    # markdown rendering
  {pdf_basename}_layout.pdf            # debug overlay (skip)

For our purposes we want the per-table HTML, which lives in the
content_list.json entries with `type=='table'` and `table_body` (HTML).
"""
from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
import time
from pathlib import Path

from harness.common import ExtractorResult, TableHTMLParser

NAME = "mineru"


def extract_tables(pdf_path: Path, pages_1based: list[int]) -> ExtractorResult:
    cells: list[str] = []
    labels: list[str] = []
    raw_tables: list[dict] = []
    t0 = time.time()
    pages_processed = 0

    try:
        from mineru.cli.common import do_parse
    except Exception as e:
        return ExtractorResult(
            name=NAME, error=f"import: {type(e).__name__}: {e}",
            wall_seconds=time.time() - t0,
        )

    backend = os.environ.get("MINERU_BACKEND", "pipeline")
    with tempfile.TemporaryDirectory(prefix="mineru-") as out_dir:
        try:
            do_parse(
                output_dir=out_dir,
                pdf_file_names=[pdf_path.stem],
                pdf_bytes_list=[pdf_path.read_bytes()],
                p_lang_list=["en"],
                backend=backend,         # 'pipeline' (CPU+paddle) or 'vlm' (GPU+qwen-vl)
                parse_method="auto",     # auto-detects scanned vs vector
                formula_enable=False,
                table_enable=True,
                f_draw_layout_bbox=False,
                f_draw_span_bbox=False,
                f_dump_md=False,
                f_dump_middle_json=False,
                f_dump_model_output=False,
                f_dump_orig_pdf=False,
                f_dump_content_list=True,
            )
        except Exception as e:
            return ExtractorResult(
                name=NAME, error=f"do_parse({backend}): {type(e).__name__}: {e}",
                wall_seconds=time.time() - t0,
            )

        # Find {basename}_content_list.json under out_dir/auto/ or out_dir/
        candidates = list(Path(out_dir).rglob("*_content_list.json"))
        if not candidates:
            return ExtractorResult(
                name=NAME,
                error=f"no content_list.json produced in {out_dir} (contents: "
                      f"{list(Path(out_dir).rglob('*'))[:20]})",
                wall_seconds=time.time() - t0,
            )

        for cl_path in candidates:
            try:
                content = json.loads(cl_path.read_text())
            except Exception as e:
                continue
            if not isinstance(content, list):
                continue
            page_set: set[int] = set()
            for entry in content:
                if not isinstance(entry, dict):
                    continue
                etype = entry.get("type") or ""
                page_idx = entry.get("page_idx", 0) + 1
                page_set.add(page_idx)
                if etype != "table":
                    continue
                html = (entry.get("table_body") or entry.get("html") or "").strip()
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
            pages_processed = max(pages_processed, len(page_set))

    return ExtractorResult(
        name=NAME,
        cells=cells,
        first_col_labels=labels,
        raw_tables=raw_tables,
        wall_seconds=time.time() - t0,
        pages_processed=pages_processed,
        cost_usd=0.0,
    )
