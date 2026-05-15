"""Shared client for self-hosted decoupled VLMs served by vLLM/SGLang.

Each decoupled-VLM runner (PaddleOCR-VL-1.5, MinerU 2.5, Chandra OCR 2)
follows the same pattern:

  1. Render each PDF page to PNG at a moderate DPI (the model's native
     resolution if known).
  2. POST page images to the vLLM /v1/chat/completions endpoint.
  3. Concatenate the per-page Markdown/HTML responses.
  4. Pass the concatenated text to parser_text_to_compact.

The vLLM HTTP base URL is read from `VLM_HTTP_BASE_URL` env var, e.g.
`http://gpu-vm-us-east4-c.internal:8000/v1`. The model name comes from
each runner's MODEL_ID constant.

Stand-up workflow (example using GCP; any L4-equipped VM works):
  gcloud compute instances create vlm-l4 \\
      --project=$GOOGLE_CLOUD_PROJECT \\
      --zone=us-east4-c \\
      --machine-type=g2-standard-8 \\
      --accelerator=type=nvidia-l4,count=1 \\
      --image-family=ubuntu-2204-lts \\
      --image-project=ubuntu-os-cloud \\
      --provisioning-model=SPOT \\
      --instance-termination-action=DELETE
  # Then SSH and run:
  #   pip install vllm
  #   python -m vllm.entrypoints.openai.api_server \\
  #       --model {MODEL_ID} --port 8000

For the eval, runners check VLM_HTTP_BASE_URL and skip with a clear
message if it's not set.
"""
from __future__ import annotations

import asyncio
import base64
import logging
import os
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


def get_base_url() -> Optional[str]:
    return os.environ.get("VLM_HTTP_BASE_URL")


def render_pdf_pages(pdf_path: Path, dpi: int = 144) -> list[bytes]:
    import pymupdf
    out: list[bytes] = []
    doc = pymupdf.open(str(pdf_path))
    try:
        for page in doc:
            pix = page.get_pixmap(dpi=dpi, alpha=False)
            out.append(pix.tobytes("png"))
    finally:
        doc.close()
    return out


async def call_vllm_per_page(
    *,
    base_url: str,
    model_id: str,
    page_images: list[bytes],
    prompt: str,
    max_concurrency: int = 4,
    max_tokens_per_page: int = 4096,
) -> list[str]:
    """Send each page image to the vLLM endpoint and return its Markdown."""
    try:
        from openai import AsyncOpenAI
    except ImportError as e:
        raise RuntimeError("openai SDK required for vLLM client") from e

    client = AsyncOpenAI(api_key="EMPTY", base_url=base_url)
    sem = asyncio.Semaphore(max_concurrency)

    async def one_page(idx: int, png: bytes) -> tuple[int, str]:
        b64 = base64.standard_b64encode(png).decode("ascii")
        async with sem:
            resp = await client.chat.completions.create(
                model=model_id,
                messages=[{
                    "role": "user",
                    "content": [
                        {"type": "image_url",
                         "image_url": {"url": f"data:image/png;base64,{b64}"}},
                        {"type": "text", "text": prompt},
                    ],
                }],
                max_tokens=max_tokens_per_page,
                temperature=0.1,
            )
            return idx, resp.choices[0].message.content or ""

    tasks = [one_page(i, png) for i, png in enumerate(page_images)]
    results = await asyncio.gather(*tasks)
    return [r[1] for r in sorted(results, key=lambda x: x[0])]


PARSE_PROMPT = (
    "You are a document parsing model. Output the contents of this page "
    "as well-structured Markdown. Preserve table structure using Markdown "
    "tables (| col | col |), preserve heading hierarchy with #, ##, ###, "
    "and section labels. Do not summarize — emit the literal text. Do "
    "not include explanatory prose. Begin output with a level-1 heading "
    "if the page has one, otherwise start directly with the first text."
)
