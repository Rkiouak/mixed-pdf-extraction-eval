"""Shared dataclasses + constants for the architecture eval rig.

A single eval run produces:

    /tmp/pdf-eval/eval/{arch_id}/{slug}-{fy}/
        candidate.json       — the architecture's PublishedBudget output
        summary.json         — wall_seconds, cost_usd, counts, errors
        recipe.json          — optional, for hybrid arches
        scores.json          — written by scorer.py

Every runner conforms to a tiny contract:

    async def extract(*, fixture: TownFixture, run_id: str, work_dir: Path)
        -> RunResult
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field, asdict
from datetime import date
from pathlib import Path
from typing import Optional


# Override via CIVIC_EVAL_WORK_ROOT (used by the Cloud Run worker, which
# stages each task's outputs in a temp dir before uploading to GCS).
WORK_ROOT = Path(os.environ.get("CIVIC_EVAL_WORK_ROOT", "/tmp/pdf-eval/eval"))


@dataclass
class TownFixture:
    slug: str
    fy: int
    pdf_path: Path
    total_pages: int
    town_meeting_date: Optional[date]
    town_name: str


# PDF paths resolve from the repo root. Only Warren is bundled in `fixtures/`
# with full ground truth; Middlesex and Proctor remain defined here for
# historical reference (the original eval ran against them too, on PDFs not
# currently checked in to this repo).
_REPO_ROOT = Path(__file__).resolve().parents[2]
_FIXTURES_DIR = _REPO_ROOT / "fixtures"

WARREN = TownFixture(
    slug="warren", fy=2026,
    pdf_path=_FIXTURES_DIR / "warren-2026.pdf",
    total_pages=78,
    town_meeting_date=date(2026, 3, 3),
    town_name="Warren",
)

MIDDLESEX = TownFixture(
    slug="middlesex", fy=2027,
    pdf_path=_FIXTURES_DIR / "middlesex-2027.pdf",
    total_pages=120,
    town_meeting_date=None,  # FY27 — meeting hasn't happened yet
    town_name="Middlesex",
)

PROCTOR = TownFixture(
    slug="proctor", fy=2024,
    pdf_path=_FIXTURES_DIR / "proctor-2024.pdf",
    total_pages=140,
    town_meeting_date=date(2024, 3, 5),
    town_name="Proctor",
)

ALL_FIXTURES = {f.slug: f for f in (WARREN, MIDDLESEX, PROCTOR)}


@dataclass
class ArchSpec:
    """Static metadata about an architecture; loaded from the registry."""
    arch_id: str
    label: str                  # e.g. "Gemini 3.1 Pro (E2E)"
    category: str               # A | B | C | D | E | F (per the plan)
    runner_module: str          # importable, e.g. "eval.runners.e2e_pro"
    requires_secrets: list[str] = field(default_factory=list)
    cost_estimate_usd_per_warren: float = 0.0
    notes: str = ""


@dataclass
class RunResult:
    arch_id: str
    slug: str
    fy: int
    run_id: str
    candidate_path: Path
    wall_seconds: float
    cost_usd: float
    n_line_items: int
    n_funds: int
    errors: list[str] = field(default_factory=list)
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["candidate_path"] = str(d["candidate_path"])
        return d


@dataclass
class Scores:
    arch_id: str
    slug: str
    fy: int
    # Tier 1 (vs hand-curated CSV)
    recall: Optional[float] = None
    precision: Optional[float] = None
    amount_accuracy: Optional[float] = None
    hierarchy_accuracy: Optional[float] = None
    hallucination_rate: Optional[float] = None
    # Tier 2 (arithmetic)
    reconciliation_pass_rate: Optional[float] = None
    funds_reconciled: int = 0
    funds_total: int = 0
    # Tier 3 (unit tests)
    unit_test_pass: int = 0
    unit_test_fail: int = 0
    unit_test_total: int = 0
    # Counts
    n_line_items: int = 0
    n_funds: int = 0
    # Cost / wall
    wall_seconds: float = 0.0
    cost_usd: float = 0.0
    # Notes / errors
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def work_dir_for(arch_id: str, fixture: TownFixture) -> Path:
    p = WORK_ROOT / arch_id / f"{fixture.slug}-{fixture.fy}"
    p.mkdir(parents=True, exist_ok=True)
    return p


def write_summary(result: RunResult, work_dir: Path) -> None:
    (work_dir / "summary.json").write_text(json.dumps(result.to_dict(), indent=2))


def write_scores(scores: Scores, work_dir: Path) -> None:
    (work_dir / "scores.json").write_text(json.dumps(scores.to_dict(), indent=2))
