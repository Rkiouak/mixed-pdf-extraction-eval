"""IBM Docling wrapper.

Source: https://github.com/docling-project/docling
v2.72.0 (Feb 2026), Apache 2.0. TableFormer + DocLayNet underneath.
"""
from __future__ import annotations

import re
import time
from pathlib import Path

from harness.common import ExtractorResult, TableHTMLParser

NAME = "docling"


_converter = None


def _get_converter():
    global _converter
    if _converter is None:
        from docling.document_converter import DocumentConverter
        _converter = DocumentConverter()
    return _converter


def extract_tables(pdf_path: Path, pages_1based: list[int]) -> ExtractorResult:
    cells: list[str] = []
    labels: list[str] = []
    raw_tables: list[dict] = []
    t0 = time.time()
    pages_processed = 0

    try:
        converter = _get_converter()
        result = converter.convert(str(pdf_path))
    except Exception as e:
        return ExtractorResult(
            name=NAME, error=f"{type(e).__name__}: {e}",
            wall_seconds=time.time() - t0, pages_processed=pages_processed,
        )

    doc = result.document if hasattr(result, "document") else result
    # Walk every TableItem in the doc; emit HTML and parse to rows.
    tables_attr = getattr(doc, "tables", None) or []
    for ti, table in enumerate(tables_attr):
        # Page index — TableItem.prov[0].page_no per Docling schema
        page_idx = 0
        prov = getattr(table, "prov", None) or []
        if prov and hasattr(prov[0], "page_no"):
            page_idx = prov[0].page_no

        # Docling 2.x: export_to_html requires the parent doc; older
        # versions take none. Try both.
        html = None
        if hasattr(table, "export_to_html"):
            try:
                html = table.export_to_html(doc=doc)
            except TypeError:
                try:
                    html = table.export_to_html()
                except Exception:
                    html = None
            except Exception:
                html = None
        if not html and hasattr(table, "export_to_dataframe"):
            # Fallback: convert dataframe → row list
            try:
                df = table.export_to_dataframe(doc=doc)
            except TypeError:
                df = table.export_to_dataframe() if hasattr(table, "export_to_dataframe") else None
            if df is not None:
                rows = [[str(c) for c in row] for row in df.values.tolist()]
                # Add header as first row
                if list(df.columns):
                    rows.insert(0, [str(c) for c in df.columns])
                raw_tables.append({"page": page_idx, "rows": rows})
                for row in rows:
                    for cell in row:
                        txt = re.sub(r"\s+", " ", (cell or "").strip())
                        if txt and txt.lower() != "nan":
                            cells.append(txt)
                    if row and row[0] and str(row[0]).strip():
                        labels.append(re.sub(r"\s+", " ", str(row[0]).strip()))
                continue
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

    # num_pages is a method on DoclingDocument; pages is also a dict
    np_attr = getattr(doc, "num_pages", None)
    if callable(np_attr):
        try:
            pages_processed = int(np_attr())
        except Exception:
            pages_processed = 0
    elif isinstance(np_attr, int):
        pages_processed = np_attr
    else:
        pages_dict = getattr(doc, "pages", None) or {}
        pages_processed = len(pages_dict) if hasattr(pages_dict, "__len__") else 0

    return ExtractorResult(
        name=NAME,
        cells=cells,
        first_col_labels=labels,
        raw_tables=raw_tables,
        wall_seconds=time.time() - t0,
        pages_processed=pages_processed,
        cost_usd=0.0,
    )
