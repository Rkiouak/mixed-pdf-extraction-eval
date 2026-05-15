"""Per-page routing: distinguish digital vs scanned pages.

Per the 2026 SOTA survey (key finding #6, "Mixed PDFs need per-page
routing"): Adobe PDF Extract, Marker, MinerU, docling, and Unstructured
all internally classify each page as "digital text" vs "scanned/raster"
and apply different paths. This module implements the same routing
contract for the architectures we wire ourselves.

Heuristic:
  - If a page has a non-trivial text layer (more than N glyphs, no
    extreme image-area ratio): mark "digital".
  - Otherwise: mark "scanned".

Output for each page: {page_no, kind, text, image_area_ratio, n_glyphs}.
The architecture then decides whether to send the text directly or
rasterize the page for OCR/VLM ingestion.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Literal


@dataclass
class PageInfo:
    page_no: int           # 1-indexed
    kind: Literal["digital", "scanned"]
    text: str              # native text-layer extraction (empty if scanned)
    n_glyphs: int          # raw character count from text layer
    image_area_ratio: float  # rough fraction of page covered by raster images


_GLYPH_THRESHOLD = 80      # tunable: pages with <80 chars likely scanned
_IMAGE_DOMINATED_RATIO = 0.85  # pages with >85% image area treated as scanned


def route_pdf(pdf_path: Path) -> list[PageInfo]:
    """Classify each page of pdf_path."""
    import pymupdf

    out: list[PageInfo] = []
    doc = pymupdf.open(str(pdf_path))
    try:
        for i, page in enumerate(doc, start=1):
            text = page.get_text("text") or ""
            n_glyphs = len(text.strip())

            # Image-area ratio
            page_area = (page.rect.width or 1) * (page.rect.height or 1)
            img_area = 0.0
            try:
                for img_info in page.get_image_info(xrefs=True):
                    bbox = img_info.get("bbox")
                    if bbox:
                        x0, y0, x1, y1 = bbox
                        img_area += max(0, (x1 - x0)) * max(0, (y1 - y0))
            except Exception:
                pass
            ratio = img_area / page_area if page_area else 0.0

            if n_glyphs < _GLYPH_THRESHOLD or ratio > _IMAGE_DOMINATED_RATIO:
                kind = "scanned"
            else:
                kind = "digital"

            out.append(PageInfo(
                page_no=i, kind=kind, text=text,
                n_glyphs=n_glyphs, image_area_ratio=round(ratio, 3),
            ))
    finally:
        doc.close()
    return out


def summarize(infos: list[PageInfo]) -> dict:
    """Quick stats useful in summary.json: digital_pages, scanned_pages, etc."""
    digital = [p for p in infos if p.kind == "digital"]
    scanned = [p for p in infos if p.kind == "scanned"]
    return {
        "n_pages": len(infos),
        "n_digital": len(digital),
        "n_scanned": len(scanned),
        "digital_pages": [p.page_no for p in digital],
        "scanned_pages": [p.page_no for p in scanned],
    }


if __name__ == "__main__":
    import json, sys
    pdf = Path(sys.argv[1])
    infos = route_pdf(pdf)
    s = summarize(infos)
    print(json.dumps(s, indent=2))
