"""E2E-OPUS runner: Claude Opus 4.7 (1M ctx) → CompactDoc → PublishedBudget."""
from __future__ import annotations

import asyncio
import base64
import logging
import subprocess
import time
from datetime import date as _date
from pathlib import Path

import anthropic

from .._compact import (
    CompactDoc, SHARED_PROMPT_TEMPLATE, compose_published_from_compact,
)
from .._secrets import get_secret
from ..types import TownFixture

logger = logging.getLogger(__name__)

MODEL_ID = "claude-opus-4-7"
ANTHROPIC_BETA = "context-1m-2025-08-07"


def _get_anthropic_key() -> str:
    return get_secret("anthropic-api-key")


def _resolve_refs(schema, defs):
    if isinstance(schema, dict):
        if "$ref" in schema:
            ref = schema["$ref"]
            name = ref.rsplit("/", 1)[-1]
            return _resolve_refs(defs[name], defs)
        return {k: _resolve_refs(v, defs) for k, v in schema.items() if k != "$defs"}
    if isinstance(schema, list):
        return [_resolve_refs(x, defs) for x in schema]
    return schema


async def extract(*, fixture: TownFixture, run_id: str, work_dir: Path) -> tuple[dict, dict]:
    pdf_bytes = fixture.pdf_path.read_bytes()
    pdf_b64 = base64.standard_b64encode(pdf_bytes).decode("ascii")
    today = _date.today().isoformat()
    prompt = SHARED_PROMPT_TEMPLATE.format(
        town_slug=fixture.slug, town_name=fixture.town_name,
        target_fy=fixture.fy,
        town_meeting_date=fixture.town_meeting_date.isoformat() if fixture.town_meeting_date else "unknown",
        today=today,
        total_pages=fixture.total_pages,
    )

    api_key = _get_anthropic_key()
    client = anthropic.Anthropic(api_key=api_key)

    schema = CompactDoc.model_json_schema()
    tool_input_schema = _resolve_refs(schema, schema.get("$defs", {}))

    logger.info("[e2e-opus] %s/%d (%.1fMB PDF)", fixture.slug, fixture.fy,
                len(pdf_bytes) / 1e6)
    t0 = time.time()
    # Run sync call inside an async wrapper since the Anthropic SDK is sync.
    def _do_call():
        with client.messages.stream(
            model=MODEL_ID,
            max_tokens=32000,
            tools=[{
                "name": "produce_compact_doc",
                "description": "Return the structured compact extraction.",
                "input_schema": tool_input_schema,
            }],
            tool_choice={"type": "tool", "name": "produce_compact_doc"},
            extra_headers={"anthropic-beta": ANTHROPIC_BETA},
            messages=[{
                "role": "user",
                "content": [
                    {"type": "document",
                     "source": {"type": "base64",
                                "media_type": "application/pdf",
                                "data": pdf_b64}},
                    {"type": "text", "text": prompt},
                ],
            }],
        ) as stream:
            return stream.get_final_message()

    resp = await asyncio.to_thread(_do_call)
    wall = time.time() - t0

    tool_input = None
    for block in resp.content:
        if block.type == "tool_use" and block.name == "produce_compact_doc":
            tool_input = block.input
            break
    if tool_input is None:
        raise RuntimeError(
            f"No tool_use block; stop_reason={resp.stop_reason}, "
            f"blocks={[b.type for b in resp.content]}"
        )
    compact = CompactDoc.model_validate(tool_input)
    logger.info("[e2e-opus] done in %.1fs: %d funds, %d line items, in=%d out=%d",
                wall, len(compact.funds), len(compact.line_items),
                resp.usage.input_tokens, resp.usage.output_tokens)

    (work_dir / "compact.json").write_text(compact.model_dump_json(indent=2))

    published = compose_published_from_compact(
        compact=compact, town_slug=fixture.slug, town_name=fixture.town_name,
        run_id=run_id, model_name=MODEL_ID, pass_label="e2e-opus",
    )

    # Cost: Opus 4.7 1M context — ~$15/M input, ~$75/M output.
    cost = (resp.usage.input_tokens / 1_000_000) * 15.0 + \
           (resp.usage.output_tokens / 1_000_000) * 75.0
    extras = {
        "cost_usd": round(cost, 4),
        "wall_seconds": round(wall, 1),
        "input_tokens": resp.usage.input_tokens,
        "output_tokens": resp.usage.output_tokens,
        "n_funds_compact": len(compact.funds),
        "n_line_items_compact": len(compact.line_items),
    }
    return published, extras
