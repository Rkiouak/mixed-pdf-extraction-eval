"""Shared utilities used by every extractor wrapper + the bake-off
orchestrator. Lifted from the original compare.py / proctor_deep.py."""
from __future__ import annotations

import os
import re
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from pypdf import PdfReader, PdfWriter


# ---- normalization --------------------------------------------------------


def normalize(s: str) -> str:
    s = (s or "").lower()
    s = re.sub(r"[^a-z0-9]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


_ACCOUNT_CODE_PREFIX = re.compile(r"^\s*\d+(?:[-.]\d+)+\s+")


def normalize_strip_account_code(s: str) -> str:
    """normalize() but strips a leading account-code prefix like
    '01-6-80 ' or '02-6-50 ' before normalizing."""
    return normalize(_ACCOUNT_CODE_PREFIX.sub("", s or ""))


# ---- PDF slicing ----------------------------------------------------------


def slice_pdf(src: Path, page_indices_1based: list[int], dest: Path) -> Path:
    reader = PdfReader(str(src))
    writer = PdfWriter()
    for one_idx in page_indices_1based:
        if 1 <= one_idx <= len(reader.pages):
            writer.add_page(reader.pages[one_idx - 1])
    with open(dest, "wb") as f:
        writer.write(f)
    return dest


# ---- amount parsing -------------------------------------------------------


def parse_amount(s: str) -> Optional[float]:
    """Parse '$ 1,234.56' / '(1,234)' / '-' to float; None for non-numeric."""
    s = (s or "").strip()
    if not s or s in ("-", "—", "–", "=", ""):
        return None
    neg = s.startswith("(") and s.endswith(")")
    cleaned = re.sub(r"[^\d.\-]", "", s)
    if not cleaned or cleaned in ("-", "."):
        return None
    try:
        v = float(cleaned)
        return -v if neg else v
    except ValueError:
        return None


# ---- extractor result dataclass ------------------------------------------


@dataclass
class ExtractorResult:
    """The shape every extractor wrapper returns. Comparable across
    PP-Structure, MinerU, Mistral OCR 3, Docling."""
    name: str
    cells: list[str] = field(default_factory=list)
    first_col_labels: list[str] = field(default_factory=list)
    raw_tables: list[dict] = field(default_factory=list)  # [{page, rows: [[cell, ...]]}]
    wall_seconds: float = 0.0
    pages_processed: int = 0
    tokens_used: Optional[int] = None
    cost_usd: Optional[float] = None
    error: Optional[str] = None


# ---- coverage analysis ----------------------------------------------------


def coverage(extracted: list[str], json_labels: dict[str, str]) -> dict:
    """Recall analysis — what fraction of the published JSON's
    normalized labels appear in the extractor's output?
    Reports both strict normalized match and account-code-stripped match.
    """
    extracted_norm = {normalize(s) for s in extracted if s}
    extracted_acstrip = {normalize_strip_account_code(s) for s in extracted if s}

    h1 = json_labels.keys() & extracted_norm
    h2 = json_labels.keys() & extracted_acstrip
    missing = json_labels.keys() - extracted_norm - extracted_acstrip
    return {
        "extracted_unique": len(extracted_norm),
        "json_unique": len(json_labels),
        "intersection_normalized": len(h1),
        "intersection_with_account_code_strip": len(h1 | h2),
        "recall_pct": round(len(h1 | h2) / max(len(json_labels), 1) * 100, 1),
        "missing_examples": [json_labels[n] for n in list(missing)[:10]],
    }


# ---- HTML table parser (cells in row-by-row order) -----------------------


from html.parser import HTMLParser


class TableHTMLParser(HTMLParser):
    """Parse a string of <table>...</table> HTML and yield rows of cells."""

    def __init__(self):
        super().__init__()
        self.rows: list[list[str]] = []
        self.cur_row: list[str] = []
        self.cur_buf: list[str] = []
        self.in_cell = False

    def handle_starttag(self, tag, attrs):
        if tag == "tr":
            self.cur_row = []
        elif tag in ("td", "th"):
            self.cur_buf = []
            self.in_cell = True

    def handle_endtag(self, tag):
        if tag in ("td", "th"):
            self.cur_row.append("".join(self.cur_buf).strip())
            self.in_cell = False
        elif tag == "tr":
            if any(c for c in self.cur_row):
                self.rows.append(self.cur_row)
            self.cur_row = []

    def handle_data(self, data):
        if self.in_cell:
            self.cur_buf.append(data)


def parse_html_tables(html: str) -> list[list[str]]:
    """Convenience: parse a chunk of HTML, return rows of cell strings."""
    p = TableHTMLParser()
    p.feed(html)
    return p.rows


# ---- secret manager helper -----------------------------------------------


_SECRET_CACHE: dict[str, str] = {}
_DOTENV_LOADED = False


def _name_to_env_var(name: str) -> str:
    """Translate `mistral-api-key` -> `MISTRAL_API_KEY`."""
    return name.upper().replace("-", "_")


def _load_dotenv_once() -> None:
    """Idempotently merge a `.env` file at the repo root into os.environ."""
    global _DOTENV_LOADED
    if _DOTENV_LOADED:
        return
    here = Path(__file__).resolve()
    for parent in [here.parent, *here.parents]:
        env_path = parent / ".env"
        if env_path.is_file():
            try:
                from dotenv import load_dotenv
                load_dotenv(env_path, override=False)
            except ImportError:
                for line in env_path.read_text().splitlines():
                    line = line.strip()
                    if not line or line.startswith("#") or "=" not in line:
                        continue
                    k, _, v = line.partition("=")
                    k, v = k.strip(), v.strip().strip('"').strip("'")
                    os.environ.setdefault(k, v)
            break
    _DOTENV_LOADED = True


def get_secret(name: str, project: Optional[str] = None) -> str:
    """Fetch a secret by its GCP-style hyphenated name.

    Two backends, selected by the SECRETS_BACKEND env var:

    - `env` (default) — translates `name` to an env var (e.g.
      `mistral-api-key` -> `MISTRAL_API_KEY`) and reads from os.environ,
      with a `.env` file at the repo root as a fallback.
    - `gcp` (opt-in) — reads from Google Cloud Secret Manager. Requires
      GOOGLE_CLOUD_PROJECT to be set and Application Default Credentials
      to be configured.

    Cached for the process lifetime."""
    if name in _SECRET_CACHE:
        return _SECRET_CACHE[name]

    backend = os.environ.get("SECRETS_BACKEND", "env").lower()

    if backend == "gcp":
        from google.cloud import secretmanager
        gcp_project = project or os.environ.get("GOOGLE_CLOUD_PROJECT")
        if not gcp_project:
            raise RuntimeError(
                "SECRETS_BACKEND=gcp requires GOOGLE_CLOUD_PROJECT to be set."
            )
        client = secretmanager.SecretManagerServiceClient()
        resource = f"projects/{gcp_project}/secrets/{name}/versions/latest"
        response = client.access_secret_version(request={"name": resource})
        val = response.payload.data.decode("utf-8")
    else:
        _load_dotenv_once()
        env_var = _name_to_env_var(name)
        val = os.environ.get(env_var)
        if not val:
            raise RuntimeError(
                f"Secret `{name}` not found. With SECRETS_BACKEND=env, set "
                f"`{env_var}` in your shell environment or in a `.env` file at "
                f"the repo root. See `.env.example` for the full list of "
                f"expected env vars and where to obtain each key."
            )

    _SECRET_CACHE[name] = val
    return val
