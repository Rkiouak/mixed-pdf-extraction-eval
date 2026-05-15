"""MID-DOCAI-GEMINI runner: GCP Document AI Gemini Layout Parser.

Uses processor type LAYOUT_PARSER_PROCESSOR with the new
`pretrained-layout-parser-v1.5-pro-2025-08-25` underlying model
(Gemini 3-backed). Different from the older Layout Parser default.

Per the 2026 SOTA report: Google Document AI's Gemini Layout Parser
integrates Gemini 3 internally for better hierarchy detection.
"""
from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path

from google.api_core.client_options import ClientOptions
from google.cloud import documentai_v1, storage
from google.cloud.documentai_v1.types import (
    BatchDocumentsInputConfig, BatchProcessRequest, Document,
    DocumentOutputConfig, GcsDocument, GcsDocuments, ProcessOptions,
)

from .._compact import compose_published_from_compact
from .._parser_to_compact import parser_text_to_compact
from ..types import TownFixture
from .mid_docai_layout import _walk_to_markdown

logger = logging.getLogger(__name__)

PROJECT_ID = os.environ["GOOGLE_CLOUD_PROJECT"]
LOCATION = "us"
# DocAI requires a GCS staging bucket for batch processing. Set
# DOCAI_STAGE_BUCKET to a bucket in your GCP project; the eval will write
# intermediate batch outputs here and clean them up after each run.
STAGE_BUCKET = os.environ.get("DOCAI_STAGE_BUCKET", f"{PROJECT_ID}-docai-stage")

# The Gemini-backed processor version. As of late 2025 / 2026 this is
# pretrained-layout-parser-v1.5-pro-2025-08-25 — verify availability via
# `gcloud documentai locations list` if create_processor fails.
PROCESSOR_VERSION = "pretrained-layout-parser-v1.5-pro-2025-08-25"

CACHE_ROOT = Path("/tmp/pdf-eval/docai-gemini-cache")


def _client():
    opts = ClientOptions(api_endpoint=f"{LOCATION}-documentai.googleapis.com")
    return documentai_v1.DocumentProcessorServiceClient(client_options=opts)


def _get_or_create_gemini_layout_parser() -> str:
    """Return processor resource name; create if missing."""
    client = _client()
    parent = client.common_location_path(PROJECT_ID, LOCATION)
    DISPLAY = "civic-gemini-layout-parser"
    for proc in client.list_processors(parent=parent):
        if proc.type_ == "LAYOUT_PARSER_PROCESSOR" and proc.display_name == DISPLAY:
            return proc.name
    proc = client.create_processor(
        parent=parent,
        processor=documentai_v1.Processor(
            type_="LAYOUT_PARSER_PROCESSOR", display_name=DISPLAY,
        ),
    )
    return proc.name


def _upload(local: Path, gcs_uri: str):
    bucket, _, blob = gcs_uri[5:].partition("/")
    storage.Client(project=PROJECT_ID).bucket(bucket).blob(blob).upload_from_filename(local)


def _list_blobs(prefix_uri: str) -> list[str]:
    bucket, _, prefix = prefix_uri[5:].partition("/")
    return [f"gs://{bucket}/{b.name}" for b in
            storage.Client(project=PROJECT_ID).bucket(bucket).list_blobs(prefix=prefix)]


def _download_text(uri: str) -> str:
    bucket, _, blob = uri[5:].partition("/")
    return storage.Client(project=PROJECT_ID).bucket(bucket).blob(blob).download_as_text()


async def extract(*, fixture: TownFixture, run_id: str, work_dir: Path) -> tuple[dict, dict]:
    cache_path = CACHE_ROOT / f"{fixture.slug}-{fixture.fy}-docai-gemini.json"
    if cache_path.exists():
        logger.info("[mid-docai-gemini] cache hit %s", cache_path)
        shards = json.loads(cache_path.read_text())["shards"]
        ocr_cost = round(fixture.total_pages * 0.030, 2)
    else:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        proc_name = _get_or_create_gemini_layout_parser()
        # Use the explicit Gemini-backed processor version
        proc_version_name = f"{proc_name}/processorVersions/{PROCESSOR_VERSION}"

        input_uri = f"gs://{STAGE_BUCKET}/docai-input/{fixture.slug}-{fixture.fy}-{run_id}/{fixture.pdf_path.name}"
        output_prefix = f"gs://{STAGE_BUCKET}/docai-gemini-output/{fixture.slug}-{fixture.fy}-{run_id}/"
        logger.info("[mid-docai-gemini] uploading PDF to %s", input_uri)
        _upload(fixture.pdf_path, input_uri)

        req = BatchProcessRequest(
            name=proc_version_name,  # use the version-pinned name
            input_documents=BatchDocumentsInputConfig(
                gcs_documents=GcsDocuments(
                    documents=[GcsDocument(gcs_uri=input_uri, mime_type="application/pdf")]
                ),
            ),
            document_output_config=DocumentOutputConfig(
                gcs_output_config=DocumentOutputConfig.GcsOutputConfig(gcs_uri=output_prefix),
            ),
            process_options=ProcessOptions(
                layout_config=ProcessOptions.LayoutConfig(
                    chunking_config=ProcessOptions.LayoutConfig.ChunkingConfig(
                        chunk_size=500, include_ancestor_headings=True,
                    ),
                ),
            ),
        )
        logger.info("[mid-docai-gemini] starting batch_process_documents (Gemini Layout Parser)")
        op = _client().batch_process_documents(request=req)
        op.result(timeout=900)
        logger.info("[mid-docai-gemini] batch done; output: %s", output_prefix)

        shard_uris = sorted(_list_blobs(output_prefix))
        shards = [json.loads(_download_text(s)) for s in shard_uris]
        cache_path.write_text(json.dumps({"shards": shards}))
        ocr_cost = round(fixture.total_pages * 0.030, 2)

    blocks: list[dict] = []
    for d in shards:
        dl = d.get("documentLayout") or {}
        blocks.extend(dl.get("blocks") or [])

    md = "\n".join(_walk_to_markdown(blocks))
    (work_dir / "parser-output.md").write_text(md)

    compact = await parser_text_to_compact(
        parser_text=md,
        parser_name="GCP DocAI Gemini Layout Parser (pretrained-layout-parser-v1.5-pro-2025-08-25)",
        town_slug=fixture.slug, town_name=fixture.town_name,
        target_fy=fixture.fy,
        town_meeting_date=fixture.town_meeting_date,
        total_pages=fixture.total_pages,
    )
    (work_dir / "compact.json").write_text(compact.model_dump_json(indent=2))
    logger.info("[mid-docai-gemini] compact: %d funds, %d line items",
                len(compact.funds), len(compact.line_items))

    published = compose_published_from_compact(
        compact=compact, town_slug=fixture.slug, town_name=fixture.town_name,
        run_id=run_id, model_name="docai-gemini-layout-parser+gemini-3.1-pro",
        pass_label="mid-docai-gemini",
    )
    extras = {
        "cost_usd": ocr_cost + 0.4,
        "n_blocks": len(blocks),
        "n_funds_compact": len(compact.funds),
        "n_line_items_compact": len(compact.line_items),
    }
    return published, extras
