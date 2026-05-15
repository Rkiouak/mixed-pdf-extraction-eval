"""Vertex AI Gemini structured-output wrapper.

Lifted from `services/civic_extract.py:_call_gemini_json` so the pilot
stays standalone (no backend import). Same contract: when
`response_model` is bound, returns the validated Pydantic instance;
without it, returns the parsed JSON dict.

The pilot uses Gemini 3.1 Flash-Lite for the recipe + classifier passes
and 3.1 Pro for the optional Warren-only audit pass. Both are at
location='global' (see feedback_civic_vertex_region.md memory).
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
from typing import Optional, Type

from pydantic import BaseModel, ValidationError as PydanticValidationError
from vertexai.generative_models import GenerationConfig, GenerativeModel

logger = logging.getLogger(__name__)

GEMINI_31_PRO_MODEL = "gemini-3.1-pro-preview"
GEMINI_31_FLASH_LITE_MODEL = "gemini-3.1-flash-lite-preview"

MAX_RETRIES = 5
RETRY_DELAY_SECONDS = 8  # 8/16/32/64/128s — backs off enough for Vertex RPM windows to recover


def _strip_null_from_schema(schema):
    """Walk a Pydantic-generated JSON schema and remove `anyOf: [X,
    {type: null}]` patterns. Vertex's response_schema parser doesn't
    accept the null type — fields are made optional by their absence
    from the `required` list instead.
    """
    if isinstance(schema, dict):
        out = {}
        for k, v in schema.items():
            if k == "anyOf" and isinstance(v, list):
                non_null = [b for b in v if not (isinstance(b, dict) and b.get("type") == "null")]
                if len(non_null) == 1:
                    nested = _strip_null_from_schema(non_null[0])
                    out.update(nested if isinstance(nested, dict) else {"anyOf": [nested]})
                    continue
                out[k] = [_strip_null_from_schema(b) for b in non_null]
            else:
                out[k] = _strip_null_from_schema(v)
        return out
    if isinstance(schema, list):
        return [_strip_null_from_schema(x) for x in schema]
    return schema


async def call_gemini_json(
    *,
    model: GenerativeModel,
    parts: list,
    max_output_tokens: int = 32768,
    response_model: Optional[Type[BaseModel]] = None,
    max_thinking: bool = False,
):
    cfg_kwargs = dict(
        response_mime_type="application/json",
        temperature=0.1,
        max_output_tokens=max_output_tokens,
    )
    if response_model is not None:
        cfg_kwargs["response_schema"] = _strip_null_from_schema(
            response_model.model_json_schema()
        )
    cfg = GenerationConfig(**cfg_kwargs)

    if max_thinking:
        from google.cloud.aiplatform_v1beta1.types import (
            GenerationConfig as _ProtoGenerationConfig,
        )
        thinking_budget_default = max(1024, max_output_tokens // 4)
        try:
            thinking_budget = int(os.environ.get("CIVIC_THINKING_BUDGET", str(thinking_budget_default)))
        except ValueError:
            thinking_budget = thinking_budget_default
        cfg._raw_generation_config.thinking_config = (
            _ProtoGenerationConfig.ThinkingConfig(thinking_budget=thinking_budget)
        )

    last_exc = None
    for attempt in range(MAX_RETRIES):
        try:
            resp = await model.generate_content_async(parts, generation_config=cfg)
            try:
                text = resp.text
            except (ValueError, IndexError) as text_err:
                finish_reasons = []
                try:
                    for cand in resp.candidates:
                        finish_reasons.append(getattr(cand, "finish_reason", "?"))
                except Exception:
                    pass
                logger.warning(
                    "Gemini response had no .text (attempt %d): finish_reasons=%s; orig=%s",
                    attempt + 1, finish_reasons, text_err,
                )
                raise text_err
            # Trace what came back. INFO so it's visible in eval logs.
            try:
                fr = [str(getattr(c, "finish_reason", "?")) for c in resp.candidates]
            except Exception:
                fr = []
            try:
                usage = resp.usage_metadata
                usage_str = (
                    f"prompt={getattr(usage,'prompt_token_count',-1)} "
                    f"thoughts={getattr(usage,'thoughts_token_count',-1)} "
                    f"candidates={getattr(usage,'candidates_token_count',-1)}"
                )
            except Exception:
                usage_str = "usage=?"
            logger.info(
                "Gemini attempt %d ok: text_len=%d finish=%s %s preview=%r",
                attempt + 1, len(text), fr, usage_str, text[:200],
            )
            if response_model is not None:
                return response_model.model_validate_json(text)
            return json.loads(text)
        except (json.JSONDecodeError, PydanticValidationError) as e:
            logger.warning("Gemini JSON parse failure attempt %d: %s", attempt + 1, e)
            last_exc = e
        except Exception as e:
            logger.exception("Gemini call attempt %d failed: %s", attempt + 1, e)
            last_exc = e
        if attempt < MAX_RETRIES - 1:
            await asyncio.sleep(RETRY_DELAY_SECONDS * (2 ** attempt))
    raise RuntimeError(f"Gemini call failed after {MAX_RETRIES} attempts: {last_exc}")
