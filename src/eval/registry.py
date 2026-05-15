"""Static registry of all evaluable architectures.

Adding a new architecture = add a row here + add a runner module that
exposes async def extract(fixture, run_id, work_dir) -> RunResult.
"""
from __future__ import annotations

from .types import ArchSpec


REGISTRY: list[ArchSpec] = [
    # ── Category A — End-to-end frontier vision-LMs ─────────────────────
    ArchSpec(
        arch_id="e2e-pro",
        label="Gemini 3.1 Pro (E2E)",
        category="A",
        runner_module="eval.runners.e2e_pro",
        requires_secrets=[],  # Vertex via ADC
        cost_estimate_usd_per_warren=1.00,
        notes="Native PDF input; thinking enabled; response_schema=PublishedBudget",
    ),
    ArchSpec(
        arch_id="e2e-opus",
        label="Claude Opus 4.7 1M (E2E)",
        category="A",
        runner_module="eval.runners.e2e_opus",
        requires_secrets=["anthropic-api-key"],
        cost_estimate_usd_per_warren=5.00,
        notes="Native PDF input; tool_use forced; 1M-context beta header",
    ),
    ArchSpec(
        arch_id="e2e-gpt5",
        label="GPT-5.2 (E2E)",
        category="A",
        runner_module="eval.runners.e2e_gpt5",
        requires_secrets=["openai-api-key"],
        cost_estimate_usd_per_warren=3.00,
        notes="Page-image input; structured output via function calling",
    ),
    ArchSpec(
        arch_id="e2e-qwen3",
        label="Qwen3-VL-235B-A22B (E2E)",
        category="A",
        runner_module="eval.runners.e2e_qwen3",
        requires_secrets=["dashscope-api-key"],
        cost_estimate_usd_per_warren=1.00,
        notes="DashScope hosted; rendered images; alternative=L4 self-host",
    ),

    # ── Category B — Decoupled small specialized vLMs (self-hosted) ─────
    ArchSpec(
        arch_id="dec-paddleocr-vl",
        label="PaddleOCR-VL-1.5 (decoupled)",
        category="B",
        runner_module="eval.runners.dec_paddleocr_vl",
        requires_secrets=[],
        cost_estimate_usd_per_warren=2.00,
        notes="L4 self-host; OmniDocBench 94.5; Apache 2.0; needs GPU stand-up",
    ),
    ArchSpec(
        arch_id="dec-mineru25",
        label="MinerU 2.5 (decoupled)",
        category="B",
        runner_module="eval.runners.dec_mineru25",
        requires_secrets=[],
        cost_estimate_usd_per_warren=2.00,
        notes="L4 self-host; OmniDocBench 90+, olmOCR 75.2; Apache 2.0",
    ),
    ArchSpec(
        arch_id="dec-chandra",
        label="Chandra OCR 2 (decoupled)",
        category="B",
        runner_module="eval.runners.dec_chandra",
        requires_secrets=["datalab-api-key"],  # or self-host
        cost_estimate_usd_per_warren=3.00,
        notes="Datalab managed API or L4 self-host; olmOCR-Bench 85.9",
    ),

    # ── Category C — Commercial high-tier ──────────────────────────────
    ArchSpec(
        arch_id="comm-reducto",
        label="Reducto agentic OCR",
        category="C",
        runner_module="eval.runners.comm_reducto",
        requires_secrets=["reducto-api-key"],
        cost_estimate_usd_per_warren=5.00,
        notes="RD-TableBench top score 90.2%; multi-pass error correction",
    ),
    ArchSpec(
        arch_id="comm-llamaparse",
        label="LlamaParse premium",
        category="C",
        runner_module="eval.runners.comm_llamaparse",
        requires_secrets=["llamaparse-api-key"],
        cost_estimate_usd_per_warren=0.25,
        notes="Applied AI 2026 best price/quality at $0.003/page; agentic",
    ),
    ArchSpec(
        arch_id="comm-adobe",
        label="Adobe PDF Extract API",
        category="C",
        runner_module="eval.runners.comm_adobe",
        requires_secrets=["adobe-pdf-extract-credentials"],
        cost_estimate_usd_per_warren=3.00,
        notes="Honors native PDF text layer (100% on digital); OCR for scans",
    ),

    # ── Category D — Mid-tier OCR (existing baselines) ──────────────────
    ArchSpec(
        arch_id="mid-mistral",
        label="Mistral OCR 3",
        category="D",
        runner_module="eval.runners.mid_mistral",
        requires_secrets=["mistral-api-key"],
        cost_estimate_usd_per_warren=0.16,
        notes="Already integrated; olmOCR-Bench 72.0 (mid-tier per 2026 SOTA)",
    ),
    ArchSpec(
        arch_id="mid-docai-layout",
        label="GCP DocAI Layout Parser",
        category="D",
        runner_module="eval.runners.mid_docai_layout",
        requires_secrets=[],  # ADC
        cost_estimate_usd_per_warren=2.34,
        notes="Already integrated; RD-TableBench 64.6% (weak on tables)",
    ),
    ArchSpec(
        arch_id="mid-docai-gemini",
        label="GCP DocAI Gemini Layout Parser",
        category="D",
        runner_module="eval.runners.mid_docai_gemini",
        requires_secrets=[],
        cost_estimate_usd_per_warren=2.34,
        notes="Different processor than LAYOUT_PARSER_PROCESSOR; uses Gemini 3 internally",
    ),

    # ── Category E — Hybrid (parser + Pro recipe + Flash-Lite classifier)
    ArchSpec(
        arch_id="hyb-mistral-pro-flash",
        label="Mistral + Pro recipe + Flash-Lite classifier",
        category="E",
        runner_module="eval.runners.hyb_mistral_pro_flash",
        requires_secrets=["mistral-api-key"],
        cost_estimate_usd_per_warren=0.60,
        notes="Stage 2 v3 reference (known-failing on within-page hierarchy)",
    ),
    ArchSpec(
        arch_id="hyb-reducto-pro-flash",
        label="Reducto + Pro recipe + Flash-Lite classifier",
        category="E",
        runner_module="eval.runners.hyb_reducto_pro_flash",
        requires_secrets=["reducto-api-key"],
        cost_estimate_usd_per_warren=5.00,
        notes="SOTA-recommended for financial filings",
    ),
    ArchSpec(
        arch_id="hyb-llamaparse-pro-flash",
        label="LlamaParse + Pro recipe + Flash-Lite classifier",
        category="E",
        runner_module="eval.runners.hyb_llamaparse_pro_flash",
        requires_secrets=["llamaparse-api-key"],
        cost_estimate_usd_per_warren=0.50,
        notes="Best price/quality per Applied AI 2026",
    ),
    ArchSpec(
        arch_id="hyb-mineru-pro-flash",
        label="MinerU 2.5 + Pro recipe + Flash-Lite classifier",
        category="E",
        runner_module="eval.runners.hyb_mineru_pro_flash",
        requires_secrets=[],  # uses self-hosted L4
        cost_estimate_usd_per_warren=0.50,
        notes="Self-hosted decoupled VLM as the parser; Apache stack",
    ),

    # Category F (production baseline) was the original all-Pro pipeline
    # the eval was scored against. Its runner pulled published JSON from a
    # private GCS bucket, so it's omitted from this public repo; the 66.9%
    # recall / 50% reconciliation numbers referenced in the blog post are
    # historical and not reproducible from this codebase alone.
]


REGISTRY_BY_ID: dict[str, ArchSpec] = {a.arch_id: a for a in REGISTRY}


def get(arch_id: str) -> ArchSpec:
    if arch_id not in REGISTRY_BY_ID:
        raise KeyError(f"Unknown architecture: {arch_id!r}. "
                        f"Known: {sorted(REGISTRY_BY_ID.keys())}")
    return REGISTRY_BY_ID[arch_id]
