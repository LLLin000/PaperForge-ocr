from __future__ import annotations

import os
from pathlib import Path

import pytest

from paperforge_ocr.providers.mineru_api import MinerUApiProvider


@pytest.mark.skipif(
    not os.getenv("MINERU_API_KEY") or os.getenv("PAPERFORGE_LIVE_MINERU") != "1",
    reason="set MINERU_API_KEY and PAPERFORGE_LIVE_MINERU=1 to run the live MinerU Tasks API check",
)
def test_live_mineru_tasks_api() -> None:
    pdf = Path("build/promo_cache/attn_sub.pdf")
    if not pdf.is_file():
        pytest.skip(f"live-test PDF is unavailable: {pdf}")
    doc = MinerUApiProvider(api_protocol="v1", tier="basic").parse_document(pdf)
    assert doc.pages and any(page.blocks for page in doc.pages)
