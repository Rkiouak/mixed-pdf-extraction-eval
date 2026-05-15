"""Compose classified rows into LineItem dicts and assemble the
top-level PublishedBudget JSON.

Output JSON is intentionally produced as raw dicts (no Pydantic) so the
eval rig stays decoupled from any product schema package. Field names
follow the camelCase published-budget convention (`lineItems`, `funds`,
`townSlug`, etc.).
"""
from __future__ import annotations

import hashlib
import json
import logging
from datetime import datetime, timezone
from typing import Optional

from classifier._helpers import (
    _slug, _compute_fund_totals, AmountKind, LineItemFlow, LineItemCategory,
)

logger = logging.getLogger(__name__)


def _column_kind_for(target_fy: int, column_header_text: str, column_map: list) -> tuple[int, str]:
    """Resolve a column_header_text to (fiscal_year, kind) via the map.
    Falls back to (target_fy, AMOUNT_KIND_PROPOSED) on miss."""
    for ch in column_map:
        d = ch.model_dump() if hasattr(ch, "model_dump") else ch
        if d.get("column_header_text") == column_header_text:
            return int(d["fiscal_year"]), str(d["kind"])
    # Fallback — attempt fuzzy match on substring
    for ch in column_map:
        d = ch.model_dump() if hasattr(ch, "model_dump") else ch
        h = d.get("column_header_text") or ""
        if h and (h.lower() in (column_header_text or "").lower()
                  or (column_header_text or "").lower() in h.lower()):
            return int(d["fiscal_year"]), str(d["kind"])
    logger.warning("column_header miss: %r — defaulting to (%d, AMOUNT_KIND_PROPOSED)",
                   column_header_text, target_fy)
    return target_fy, AmountKind.PROPOSED.value


def compose_line_items(
    *,
    classified_rows_by_fund: dict[str, list[dict]],
    column_map: list,
    target_fy: int,
    town_slug: str,
    run_id: str,
) -> list[dict]:
    """Build LineItem dicts from per-fund classifier output."""
    out: list[dict] = []
    for fund_id, rows in classified_rows_by_fund.items():
        for row in rows:
            label = (row.get("label") or "").strip()
            if not label:
                continue
            path = list(row.get("path") or [])
            account_code = row.get("account_code") or None

            amounts = []
            for a in (row.get("amounts") or []):
                hdr = (a.get("column_header_text") or "").strip()
                val = a.get("value")
                if val is None:
                    continue
                # Skip blank/zero noise from delta columns; keep real zeros
                # for present-but-zero budget lines (rare but real).
                fy, kind = _column_kind_for(target_fy, hdr, column_map)
                # Skip delta columns
                is_delta = False
                for ch in column_map:
                    d = ch.model_dump() if hasattr(ch, "model_dump") else ch
                    if d.get("column_header_text") == hdr and d.get("is_precomputed_delta"):
                        is_delta = True
                        break
                if is_delta:
                    continue
                amounts.append({
                    "fiscalYear": fy,
                    "kind": kind,
                    "value": float(val),
                    "asOf": None,
                })

            if not amounts:
                continue

            # id: stable slug from fund + path + label, like _slug rule
            line_id = _slug(f"{fund_id}_{('_'.join(path)) or 'root'}_{label}")[:200]
            flow = row.get("flow") or LineItemFlow.UNSPECIFIED.value
            li = {
                "id": line_id,
                "townSlug": town_slug,
                "fiscalYear": target_fy,
                "fundId": fund_id,
                "originalFundId": None,
                "path": path,
                "label": label,
                "accountCode": account_code,
                "amounts": amounts,
                "flow": flow,
                "category": LineItemCategory.UNSPECIFIED.value,
                "precomputedDelta": None,
                "containsPii": False,
                "jointEntityRef": None,
                "notes": None,
                "summaryPlainEnglish": None,
                "source": None,
                "extraction": {
                    "model": "gemini-3.1-flash-lite-preview",
                    "runId": run_id,
                    "extractedAt": datetime.now(timezone.utc).isoformat(),
                    "passLabel": "stage2-hybrid",
                },
                "review": None,
                "recategorization": None,
            }
            out.append(li)
    return out


def compose_funds(
    *,
    recipe_funds: list,
    line_items: list[dict],
    town_slug: str,
    target_fy: int,
    run_id: str,
) -> list[dict]:
    """Build Fund records with totals rolled up per fund."""
    out: list[dict] = []
    by_fund: dict[str, list[dict]] = {}
    for li in line_items:
        by_fund.setdefault(li["fundId"], []).append(li)

    for f in recipe_funds:
        d = f.model_dump() if hasattr(f, "model_dump") else f
        fid = d.get("fund_id")
        if not fid:
            continue
        fund_lines = by_fund.get(fid, [])
        totals = _compute_fund_totals(fund_lines)
        out.append({
            "id": fid,
            "townSlug": town_slug,
            "fiscalYear": target_fy,
            "canonicalName": d.get("canonical_name") or fid.replace("_", " ").title(),
            "originalNames": [],
            "kind": "KIND_GENERAL" if "general" in fid.lower() else "KIND_OTHER",
            "fundNumber": None,
            "description": None,
            "totals": totals if totals["lineCount"] > 0 else None,
            "jointEntity": None,
            "summaryPlainEnglish": None,
            "source": None,
            "extraction": {
                "model": "gemini-3.1-flash-lite-preview",
                "runId": run_id,
                "extractedAt": datetime.now(timezone.utc).isoformat(),
                "passLabel": "stage2-hybrid",
            },
            "review": None,
        })
    return out


def _canonicalize_for_checksum(payload: dict) -> bytes:
    p = {k: v for k, v in payload.items() if k != "checksum"}
    return json.dumps(p, sort_keys=True, default=str, ensure_ascii=False).encode("utf-8")


def compose_published_budget(
    *,
    town_slug: str,
    town_name: str,
    fiscal_year: int,
    funds: list[dict],
    line_items: list[dict],
    run_id: str,
    source_doc_uri: Optional[str] = None,
) -> dict:
    """Top-level PublishedBudget dict matching the existing schema.

    Stage-2 scope: structured budget tables only. warrantArticles,
    specialArticles, narratives, taxRate, jointEntities,
    historicalAmounts intentionally empty so the line-item-accuracy
    comparison isn't muddied by section content the new pipeline
    doesn't (yet) handle.
    """
    payload = {
        "schemaVersion": 1,
        "town": {
            "slug": town_slug,
            "name": town_name,
            "shortName": None,
            "kind": "KIND_TOWN",
            "county": None,
            "populationBand": None,
            "fiscalYearStart": {"month": 1, "day": 1},
            "fiscalYearLabel": None,
            "branding": None,
            "contact": None,
            "departmentPrefixMap": {},
        },
        "report": {
            "townSlug": town_slug,
            "fiscalYear": fiscal_year,
            "status": "STATUS_DRAFT",
            "townMeetingDate": None,
            "sourceDocs": (
                [{"kind": "KIND_OTHER", "filename": source_doc_uri.rsplit("/", 1)[-1],
                  "gcsUri": source_doc_uri, "mimeType": "application/pdf",
                  "sourceUrl": None, "size": 0, "uploadedAt": None,
                  "uploadedBy": None}]
                if source_doc_uri else []
            ),
            "recipeId": None,
            "publishedAt": None,
            "publishedBuildId": None,
            "summaryPlainEnglish": None,
            "totals": None,
            "latestCompletedRunId": run_id,
        },
        "funds": funds,
        "lineItems": line_items,
        "warrantArticles": [],
        "specialArticles": [],
        "narratives": [],
        "taxRate": None,
        "jointEntities": [],
        "historicalAmounts": [],
        "publishedAt": datetime.now(timezone.utc).isoformat(),
        "publishedBuildId": run_id,
        "checksum": "",
    }
    payload["checksum"] = hashlib.sha256(_canonicalize_for_checksum(payload)).hexdigest()
    return payload
