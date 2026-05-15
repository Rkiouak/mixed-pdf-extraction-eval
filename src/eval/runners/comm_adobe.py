"""COMM-ADOBE runner: Adobe PDF Extract API → JSON → Markdown → Pro structuring.

Per the 2026 SOTA report: Adobe PDF Extract honors the native PDF text
layer (100% accuracy on digital PDFs); falls back to OCR for scans.
Reading order via PDF tags. Strong on publishing/legal docs.

API: https://developer.adobe.com/document-services/apis/pdf-extract/
Auth: OAuth2 client credentials grant; service principal JSON.

Stub pending `adobe-pdf-extract-credentials` secret provisioning.
"""
from __future__ import annotations

import asyncio
import json
import logging
import subprocess
import time
import zipfile
from pathlib import Path

from .._compact import compose_published_from_compact
from .._parser_to_compact import parser_text_to_compact
from ..types import TownFixture

logger = logging.getLogger(__name__)

CACHE_ROOT = Path("/tmp/pdf-eval/adobe-cache")


def _get_creds() -> dict:
    from .._secrets import get_secret
    return json.loads(get_secret("adobe-pdf-extract-credentials"))


def _adobe_extract(pdf_path: Path, creds: dict) -> dict:
    """Call Adobe PDF Extract via the pdfservices-sdk Python lib."""
    try:
        from adobe.pdfservices.operation.auth.service_principal_credentials import (
            ServicePrincipalCredentials,
        )
        from adobe.pdfservices.operation.io.cloud_asset import CloudAsset
        from adobe.pdfservices.operation.io.stream_asset import StreamAsset
        from adobe.pdfservices.operation.pdf_services import PDFServices
        from adobe.pdfservices.operation.pdf_services_media_type import (
            PDFServicesMediaType,
        )
        from adobe.pdfservices.operation.pdfjobs.jobs.extract_pdf_job import (
            ExtractPDFJob,
        )
        from adobe.pdfservices.operation.pdfjobs.params.extract_pdf.extract_element_type import (
            ExtractElementType,
        )
        from adobe.pdfservices.operation.pdfjobs.params.extract_pdf.extract_pdf_params import (
            ExtractPDFParams,
        )
        from adobe.pdfservices.operation.pdfjobs.result.extract_pdf_result import (
            ExtractPDFResult,
        )
    except ImportError as e:
        raise RuntimeError(
            "pdfservices-sdk not installed. pip install pdfservices-sdk"
        ) from e

    credentials = ServicePrincipalCredentials(
        client_id=creds["client_id"],
        client_secret=creds["client_secret"],
    )
    pdf_services = PDFServices(credentials=credentials)

    with pdf_path.open("rb") as fh:
        input_asset = pdf_services.upload(
            input_stream=fh.read(),
            mime_type=PDFServicesMediaType.PDF,
        )

    extract_pdf_params = ExtractPDFParams(
        elements_to_extract=[ExtractElementType.TEXT, ExtractElementType.TABLES],
    )
    job = ExtractPDFJob(input_asset=input_asset, extract_pdf_params=extract_pdf_params)
    location = pdf_services.submit(job)
    result: ExtractPDFResult = pdf_services.get_job_result(location, ExtractPDFResult)
    result_asset = result.get_result().get_resource()
    stream_asset: StreamAsset = pdf_services.get_content(result_asset)

    # Result is a ZIP containing structuredData.json
    import io
    with zipfile.ZipFile(io.BytesIO(stream_asset.get_input_stream())) as zf:
        with zf.open("structuredData.json") as f:
            return json.load(f)


def _adobe_to_markdown(adobe_json: dict) -> str:
    """Render Adobe's structured elements list as Markdown for downstream LLM."""
    elements = adobe_json.get("elements") or []
    out: list[str] = []
    for el in elements:
        path = el.get("Path", "")
        text = el.get("Text", "")
        if "/H1" in path:
            out.append(f"\n# {text}\n")
        elif "/H2" in path:
            out.append(f"\n## {text}\n")
        elif "/H3" in path:
            out.append(f"\n### {text}\n")
        elif "/Table" in path:
            # Adobe represents table cells with /TR /TD path. For
            # simplicity dump all text in document order.
            if text:
                out.append(text)
        elif text:
            out.append(text)
    return "\n".join(out)


async def extract(*, fixture: TownFixture, run_id: str, work_dir: Path) -> tuple[dict, dict]:
    cache_path = CACHE_ROOT / f"{fixture.slug}-{fixture.fy}-adobe.json"
    if cache_path.exists():
        logger.info("[comm-adobe] cache hit %s", cache_path)
        adobe_json = json.loads(cache_path.read_text())
    else:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        creds = _get_creds()
        logger.info("[comm-adobe] running Adobe PDF Extract")
        t0 = time.time()
        adobe_json = await asyncio.to_thread(_adobe_extract, fixture.pdf_path, creds)
        wall = time.time() - t0
        cache_path.write_text(json.dumps(adobe_json))
        logger.info("[comm-adobe] Adobe returned in %.1fs", wall)

    md = _adobe_to_markdown(adobe_json)
    (work_dir / "parser-output.md").write_text(md)
    logger.info("[comm-adobe] markdown: %d chars", len(md))

    compact = await parser_text_to_compact(
        parser_text=md,
        parser_name="Adobe PDF Extract API (native text layer + OCR fallback)",
        town_slug=fixture.slug, town_name=fixture.town_name,
        target_fy=fixture.fy,
        town_meeting_date=fixture.town_meeting_date,
        total_pages=fixture.total_pages,
    )
    (work_dir / "compact.json").write_text(compact.model_dump_json(indent=2))

    published = compose_published_from_compact(
        compact=compact, town_slug=fixture.slug, town_name=fixture.town_name,
        run_id=run_id, model_name="adobe-pdf-extract+gemini-3.1-pro",
        pass_label="comm-adobe",
    )
    # Adobe Extract: $0.05/page baseline + tables, plus our Pro structuring
    extras = {
        "cost_usd": round(fixture.total_pages * 0.05 + 0.4, 2),
        "n_funds_compact": len(compact.funds),
        "n_line_items_compact": len(compact.line_items),
    }
    return published, extras
