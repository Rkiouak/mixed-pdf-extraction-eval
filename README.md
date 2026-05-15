# Mixed-PDF Extraction Eval

Reproducible eval rig for the architectures compared in the blog post **[Where State of the Art Fails: Automating data extraction and analysis of PDFs in 2026](#)**. Seven extraction architectures are scored against a hand-curated 830-fact ground truth on a 78-page Vermont municipal-budget PDF.

The eval covers: a single-call frontier VLM (`e2e-pro`), an open-source decoupled-VLM hybrid (`hyb-mistral-pro-flash`, `hyb-reducto-pro-flash`), a couple of mid-tier "OCR markdown → one Pro structuring call" pipelines (`mid-docai-layout`, `mid-docai-gemini`), and the LlamaParse variant that doesn't compose (`hyb-llamaparse-pro-flash`).

## Reproduce the leaderboard

```bash
git clone <this-repo> mixed-pdf-extraction-eval
cd mixed-pdf-extraction-eval
python -m venv .venv && source .venv/bin/activate
pip install -e .
cp .env.example .env       # fill in API keys for the architectures you want to run
python -m eval.run_eval --towns warren --architectures hyb-mistral-pro-flash
```

Expected: a `tmp/pdf-eval/eval/hyb-mistral-pro-flash/warren-2026/` directory with `candidate.json`, `summary.json`, and `scores.json`. Recall against the bundled ground truth should land in the **95–97%** band; reconciliation pass rate around **78%**; wall ~8 minutes; cost ~$1.

The minimal API-key set for the headline result above: `GOOGLE_CLOUD_PROJECT` + `MISTRAL_API_KEY`.

## What gets tested

The eval fixture is **Warren, Vermont — FY2026 town report**, a 78-page vector PDF with a 28-fund operating budget, bundled at `fixtures/warren-2026.pdf`. The ground truth (`fixtures/warren-2026-ground-truth/`) is a hand-curated CSV of all 248 line items expanded to 830 atomic `(fund, label, fy, kind, value)` facts plus 32 printed fund totals for arithmetic reconciliation.

Each run produces a `PublishedBudget`-shaped JSON dict that's scored on:

- **Recall** — atomic facts matched ÷ 830.
- **Amount accuracy** — matched facts where the candidate value is within ±$1 of ground truth ÷ 830.
- **Reconciliation pass rate** — % of funds where the sum of expenditure-flow line items at the target fiscal year equals the printed fund total within ±2%.
- **Cost** — actual API spend, computed from each provider's billed usage rather than estimated.
- **Wall** — end-to-end seconds.

The original eval also scored Middlesex FY2027 and Proctor FY2024 PDFs for relative ranking (fund/line counts, cost, wall) — those PDFs aren't bundled here because only Warren has full ground truth.

## Setup

Pick the architectures you want to run, then provision keys for those services. The minimal set for the hybrid winner is GCP + Mistral; everything else is optional.

| Service | Used by | Sign up |
|---|---|---|
| **Google Cloud Vertex AI** (Gemini 3.1 Pro / Flash-Lite) | Every architecture except `comm-*`/`dec-*` | <https://console.cloud.google.com/vertex-ai> |
| **Google Cloud Document AI** (Layout Parser) | `mid-docai-layout`, `mid-docai-gemini` | <https://console.cloud.google.com/ai/document-ai> |
| **Mistral OCR 3** | `hyb-mistral-pro-flash`, `mid-mistral` | <https://console.mistral.ai/api-keys> · $0.002/page |
| **Reducto** (agentic OCR) | `hyb-reducto-pro-flash`, `comm-reducto` | <https://app.reducto.ai/api-keys> · free under 15K credits/month |
| **LlamaParse** | `hyb-llamaparse-pro-flash`, `comm-llamaparse` | <https://cloud.llamaindex.ai/api-key> · $0.003/page |
| **Adobe PDF Extract** | `comm-adobe` | <https://developer.adobe.com/document-services/apis/pdf-extract/> |
| **Datalab Chandra OCR 2** | `dec-chandra` (managed mode) | <https://www.datalab.to/> |
| **Anthropic** (Claude Opus 4.7) | `e2e-opus` | <https://console.anthropic.com/settings/keys> |
| **OpenAI** | `e2e-gpt5` | <https://platform.openai.com/api-keys> |
| **Alibaba DashScope International** (Qwen3-VL) | `e2e-qwen3` | <https://dashscope.console.aliyun.com/> |

Copy `.env.example` to `.env` and paste each key. The full list of env var names and what each runner needs is in that file.

### Secret backend

By default secrets are read from your shell environment, with `.env` as a fallback. If you already keep keys in Google Cloud Secret Manager, set `SECRETS_BACKEND=gcp` — the loader will read each secret from `projects/$GOOGLE_CLOUD_PROJECT/secrets/{name}/versions/latest` instead. The hyphenated GCP secret names (`mistral-api-key`, etc.) and the underscored env-var names (`MISTRAL_API_KEY`) refer to the same secret.

## Running the eval

Single architecture:

```bash
python -m eval.run_eval --towns warren --architectures hyb-mistral-pro-flash
```

Multiple architectures in one go:

```bash
python -m eval.run_eval --towns warren \
    --architectures e2e-pro,hyb-mistral-pro-flash,hyb-reducto-pro-flash
```

Everything you have keys for:

```bash
python -m eval.run_eval --towns warren --architectures all-available
```

Skip scoring (just produce candidate JSONs):

```bash
python -m eval.run_eval --towns warren --architectures e2e-pro --no-score
```

Outputs land under `/tmp/pdf-eval/eval/{arch_id}/warren-2026/`. Override the location with `CIVIC_EVAL_WORK_ROOT`.

A run-summary JSON aggregating every run from the most recent invocation is written to `/tmp/pdf-eval/eval/run-summary.json`.

## Optional: self-hosted VLM runners

Three architectures (`dec-paddleocr-vl`, `dec-mineru25`, `dec-chandra`) call open-weights document VLMs running on a self-hosted GPU VM. They aren't reproducible without that infrastructure. If you want to run them:

1. Spin up an L4 (or larger) GPU VM. The original eval used a `g2-standard-8` instance on GCP `us-east4-c`; any equivalent works.
2. Install vLLM on the VM and serve the model you want — e.g.:
   ```bash
   pip install vllm
   python -m vllm.entrypoints.openai.api_server \
       --model PaddlePaddle/PaddleOCR-VL --port 8000
   ```
3. Point `VLM_HTTP_BASE_URL` at the server (set in `.env` or in your shell).
4. Run the eval as usual; the `dec-*` runners will hit that endpoint.

See `src/eval/runners/_vllm_shared.py` for the full setup workflow.

## Repository layout

```
mixed-pdf-extraction-eval/
├── README.md
├── LICENSE                 — MIT
├── pyproject.toml          — `pip install -e .` installs the eval rig
├── .env.example            — every env var the runners might read
├── src/
│   ├── eval/               — top-level harness (run_eval, runner, scorer, registry)
│   │   └── runners/        — one file per architecture
│   ├── classifier/         — Pro recipe call + per-fund Flash-Lite classifier
│   ├── extractors/         — Mistral OCR + GCP Document AI wrappers
│   └── harness/            — common utilities (slice_pdf, get_secret, etc.)
└── fixtures/
    ├── warren-2026.pdf                            — public-domain VT town report
    └── warren-2026-ground-truth/
        ├── line-items.csv                         — 248 lines × 4 FY columns = 830 atomic facts
        ├── printed-totals.csv                     — 32 fund + document-rollup totals
        ├── fund-ids.txt                           — canonical fund ID list
        └── README.md                              — notes on the curation process
```

## Caveats

- **Reproducing exact numbers requires the model versions available at original scoring time (May 2026).** The runners pin model identifiers like `gemini-3.1-pro-preview`; if a vendor retires a model, the numbers may shift. Eval-rig recall has been observed within ±2pp across re-runs against the same model; cost ±10%; wall is heavily network-dependent.
- **Only Warren is scoreable in this repo.** The blog post references Middlesex and Proctor for relative ranking; those PDFs aren't bundled here because they don't have full ground truth.
- **The production-baseline row (`orig`) from the blog post is omitted.** Its runner pulled published JSON from a private GCS bucket; the 66.9% recall / 50% reconciliation figures it produced are historical.
- **API-surface drift.** External APIs (Mistral, Reducto, etc.) may change shapes between when the eval was scored and when you clone this repo. SDK pins in `pyproject.toml` approximate the May 2026 state.

## Citation

If you reference these results, please cite the blog post (link forthcoming) — and please tell me what you find. Real-world reproducibility on document-extraction benchmarks is generally lousy and an issue I'd appreciate company on.
