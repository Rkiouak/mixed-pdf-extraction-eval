"""Re-export of the canonical secret loader.

The actual implementation lives in `harness.common` since it's also used
by the OCR extractors. See that module's `get_secret` docstring for the
backend selection semantics.
"""
from harness.common import get_secret  # noqa: F401
