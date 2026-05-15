"""GCP Document AI Layout Parser wrapper (batch / async).

Layout Parser returns a hierarchical document structure:
  document.documentLayout.blocks: [
    { textBlock: { type: "heading-1"|"heading-2"|...|"paragraph",
                   text: "...", blocks: [child blocks] } },
    { tableBlock: { headerRows, bodyRows: [{ cells: [{ blocks }]}] } },
    { listBlock: { type, listEntries } },
  ]

Heading levels + table-cell bounding boxes are the signals we need to
distinguish fund totals from sub-section subtotals.

Sync API has a 30-page limit; we use the async batch API which supports
up to 500 pages. Inputs/outputs are staged through GCS.

Pricing as of 2026: ~$30/1000 pages.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

from google.api_core.client_options import ClientOptions
from google.cloud import documentai_v1, storage
from google.cloud.documentai_v1.types import (
    BatchDocumentsInputConfig, BatchProcessRequest, Document,
    DocumentOutputConfig, GcsDocument, GcsDocuments,
)


PROJECT_ID = os.environ.get("GOOGLE_CLOUD_PROJECT")
LOCATION = "us"  # Document AI is region-bound; us is fine for our use
STAGE_BUCKET = os.environ.get(
    "DOCAI_STAGE_BUCKET",
    f"{PROJECT_ID}-docai-stage" if PROJECT_ID else None,
)


def _client() -> documentai_v1.DocumentProcessorServiceClient:
    opts = ClientOptions(api_endpoint=f"{LOCATION}-documentai.googleapis.com")
    return documentai_v1.DocumentProcessorServiceClient(client_options=opts)


def get_or_create_layout_parser(display_name: str = "civic-layout-parser") -> str:
    """Return the resource name of a Layout Parser processor, creating one if absent."""
    client = _client()
    parent = client.common_location_path(PROJECT_ID, LOCATION)
    for proc in client.list_processors(parent=parent):
        if proc.type_ == "LAYOUT_PARSER_PROCESSOR" and proc.display_name == display_name:
            return proc.name
    proc = client.create_processor(
        parent=parent,
        processor=documentai_v1.Processor(
            type_="LAYOUT_PARSER_PROCESSOR",
            display_name=display_name,
        ),
    )
    return proc.name


def _upload_to_gcs(local: Path, gcs_uri: str) -> None:
    assert gcs_uri.startswith("gs://")
    bucket_name, _, blob_name = gcs_uri[5:].partition("/")
    storage.Client(project=PROJECT_ID).bucket(bucket_name).blob(blob_name).upload_from_filename(local)


def _list_blobs(gcs_prefix: str) -> list[str]:
    assert gcs_prefix.startswith("gs://")
    bucket_name, _, prefix = gcs_prefix[5:].partition("/")
    bucket = storage.Client(project=PROJECT_ID).bucket(bucket_name)
    return [f"gs://{bucket_name}/{b.name}" for b in bucket.list_blobs(prefix=prefix)]


def _download_blob_text(gcs_uri: str) -> str:
    assert gcs_uri.startswith("gs://")
    bucket_name, _, blob_name = gcs_uri[5:].partition("/")
    return storage.Client(project=PROJECT_ID).bucket(bucket_name).blob(blob_name).download_as_text()


def extract(pdf_path: Path, out_json: Path, *, run_id: str | None = None) -> dict:
    """Send the WHOLE PDF to Layout Parser via batch API.

    Stages the input at gs://{STAGE_BUCKET}/docai-input/{run_id}/<pdf>
    and sinks output to gs://{STAGE_BUCKET}/docai-output/{run_id}/.
    Stitches together the output JSON shards into a single Document
    proto and writes it to `out_json`.

    Returns a small summary dict.
    """
    if run_id is None:
        run_id = f"{pdf_path.stem}-{int(time.time())}"
    processor_name = get_or_create_layout_parser()

    input_uri = f"gs://{STAGE_BUCKET}/docai-input/{run_id}/{pdf_path.name}"
    output_prefix = f"gs://{STAGE_BUCKET}/docai-output/{run_id}/"
    print(f"[docai] uploading {pdf_path} -> {input_uri}")
    _upload_to_gcs(pdf_path, input_uri)

    client = _client()
    req = BatchProcessRequest(
        name=processor_name,
        input_documents=BatchDocumentsInputConfig(
            gcs_documents=GcsDocuments(
                documents=[GcsDocument(gcs_uri=input_uri, mime_type="application/pdf")],
            ),
        ),
        document_output_config=DocumentOutputConfig(
            gcs_output_config=DocumentOutputConfig.GcsOutputConfig(gcs_uri=output_prefix),
        ),
        process_options=documentai_v1.ProcessOptions(
            layout_config=documentai_v1.ProcessOptions.LayoutConfig(
                chunking_config=documentai_v1.ProcessOptions.LayoutConfig.ChunkingConfig(
                    chunk_size=500, include_ancestor_headings=True,
                ),
            ),
        ),
    )
    t0 = time.time()
    print(f"[docai] starting batch_process_documents -> output {output_prefix}")
    operation = client.batch_process_documents(request=req)
    print(f"[docai] operation: {operation.operation.name}; polling…")
    operation.result(timeout=900)  # blocks until LRO completes; up to 15 min
    wall = time.time() - t0
    print(f"[docai] batch done in {wall:.1f}s")

    # Output is one or more JSON shards under {output_prefix}{...}.json
    shards = sorted(_list_blobs(output_prefix))
    if not shards:
        raise RuntimeError(f"No output shards under {output_prefix}")
    print(f"[docai] {len(shards)} output shard(s):")
    for s in shards:
        print(f"  - {s}")

    # Stitch shards together. Each shard is a serialized Document proto in JSON.
    # For our use we keep all the raw output and also derive a layout-only summary.
    docs = []
    for shard in shards:
        text = _download_blob_text(shard)
        docs.append(json.loads(text))

    # Compute summary from the first doc's documentLayout (Layout Parser
    # populates this field on every shard with the same hierarchy for
    # the doc; multiple shards typically just split pages on huge docs).
    n_pages = sum(len(d.get("pages", [])) for d in docs)
    blocks_top = []
    for d in docs:
        dl = d.get("documentLayout") or {}
        blocks_top.extend(dl.get("blocks") or [])

    n_blocks = 0
    n_tables = 0
    headings_by_level: dict[int, int] = {}

    def walk(blocks):
        nonlocal n_blocks, n_tables
        for b in blocks:
            n_blocks += 1
            tb = b.get("textBlock") or {}
            if tb:
                ttype = (tb.get("type") or "").lower()
                if ttype.startswith("heading-"):
                    try:
                        lvl = int(ttype.split("-")[1])
                        headings_by_level[lvl] = headings_by_level.get(lvl, 0) + 1
                    except (ValueError, IndexError):
                        pass
                if tb.get("blocks"):
                    walk(tb["blocks"])
            tab = b.get("tableBlock") or {}
            if tab and (tab.get("bodyRows") or tab.get("headerRows")):
                n_tables += 1

    walk(blocks_top)

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps({"shards": docs}, indent=2))

    summary = {
        "processor": processor_name,
        "pdf": str(pdf_path),
        "input_gcs": input_uri,
        "output_gcs": output_prefix,
        "out_json": str(out_json),
        "n_shards": len(shards),
        "n_pages": n_pages,
        "n_top_level_blocks": len(blocks_top),
        "n_blocks_total": n_blocks,
        "n_tables": n_tables,
        "headings_by_level": headings_by_level,
        "wall_seconds": round(wall, 1),
        "cost_usd_est": round(n_pages * 0.030, 4),  # $30/1000 pages
    }
    return summary


if __name__ == "__main__":
    import sys
    pdf = Path(sys.argv[1])
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(f"/tmp/pdf-eval/docai-{pdf.stem}.json")
    print(json.dumps(extract(pdf, out), indent=2))
