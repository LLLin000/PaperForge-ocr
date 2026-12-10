"""v0.1.4: pixel-visible PDF coverage + nested duplicate sub-box suppression."""

from __future__ import annotations

from typing import Any

import numpy as np
from PIL import Image

from paperforge_ocr.evidence.pdf_spans import (
    backfill_missing_text_from_pdf,
    compute_pdf_native_text_coverage,
)
from paperforge_ocr.ir.geometry import BBox, CoordinateSpace
from paperforge_ocr.ir.layers import PageEvidence, PdfCharSpan, PdfLineEvidence
from paperforge_ocr.layout.ordering import merge_box_content

_PDF_W, _PDF_H = 612.0, 792.0


def _norm(x0: float, y0: float, x1: float, y1: float) -> BBox:
    return BBox(x0, y0, x1, y1, CoordinateSpace.PAGE_NORMALIZED)


def _pdf(x0: float, y0: float, x1: float, y1: float) -> BBox:
    return BBox(x0, y0, x1, y1, CoordinateSpace.PDF_USER)


def _block(bbox: list[float], text: str = "covered text") -> dict[str, Any]:
    return {
        "page": 1,
        "page_width": 1,
        "page_height": 1,
        "bbox": bbox,
        "raw_label": "text",
        "text": text,
    }


class _FakeDocHandle:
    """Fake handle returning a fixed raster; records render calls."""

    page_count = 1

    def __init__(self, raster: Any, words: tuple[tuple[BBox, str], ...] = ()) -> None:
        self._raster = raster
        self._words = words
        self.render_calls: list[tuple[int, float]] = []

    def render_page_rgb(self, page_index: int, dpi: float = 72.0) -> Any:
        self.render_calls.append((page_index, dpi))
        return self._raster

    def page_size(self, page_index: int) -> tuple[float, float]:
        return (_PDF_W, _PDF_H)

    def extract_page_words(self, page_index: int, clip: BBox | None = None) -> tuple[tuple[BBox, str], ...]:
        return self._words

    def close(self) -> None:
        pass


def _span_evidence(text: str, bbox: BBox) -> PageEvidence:
    return PageEvidence(
        page=1,
        page_width_pt=_PDF_W,
        page_height_pt=_PDF_H,
        spans_by_block={"b0": (PdfCharSpan(text=text, bbox=bbox),)},
    )


def test_invisible_white_masked_ghost_text_not_prose_orphan() -> None:
    raw = [_block([0.05, 0.05, 0.95, 0.30])]
    ev = _span_evidence("FOR PEER REVIEW masked ghost layer", _norm(0.10, 0.50, 0.60, 0.55))
    handle = _FakeDocHandle(Image.new("RGB", (612, 792), "white"))
    result = compute_pdf_native_text_coverage(raw, [ev], doc_handle=handle)
    assert result["prose_orphan_chars"] == 0
    assert result["invisible_ghost_chars"] > 0
    assert result["status"] == "ok"
    assert handle.render_calls == [(0, 72.0)]


def test_visible_dark_ink_orphan_detected() -> None:
    raw = [_block([0.05, 0.05, 0.95, 0.30])]
    text = "Genuine dropped paragraph text here."
    ev = _span_evidence(text, _norm(0.10, 0.50, 0.60, 0.55))
    handle = _FakeDocHandle(np.zeros((792, 612, 3), dtype=np.uint8))
    result = compute_pdf_native_text_coverage(raw, [ev], doc_handle=handle)
    assert result["prose_orphan_chars"] == len(text.strip())
    assert result["invisible_ghost_chars"] == 0
    assert result["status"] == "degraded"


def test_split_left_right_header_spans_no_false_orphan() -> None:
    raw = [
        _block([0.05, 0.05, 0.30, 0.12]),
        _block([0.80, 0.05, 0.97, 0.12]),
    ]
    left = PdfCharSpan(text="Journal of Testing", bbox=_norm(0.05, 0.06, 0.25, 0.10))
    right = PdfCharSpan(text="Page 1", bbox=_norm(0.85, 0.06, 0.95, 0.10))
    merged_line = PdfLineEvidence(
        page=1,
        text="Journal of Testing Page 1",
        bbox=_norm(0.05, 0.06, 0.95, 0.10),
    )
    ev = PageEvidence(
        page=1,
        page_width_pt=_PDF_W,
        page_height_pt=_PDF_H,
        spans_by_block={"hdr": (left, right)},
        lines=(merged_line,),
    )
    result = compute_pdf_native_text_coverage(raw, [ev])
    assert result["prose_orphan_chars"] == 0
    assert result["covered_pdf_chars"] == result["total_pdf_chars"] > 0
    assert result["status"] == "ok"


def test_nested_duplicate_subbox_suppressed() -> None:
    parent = {
        "block_id": "p1",
        "page": 1,
        "page_width": 612,
        "page_height": 792,
        "role": "frontmatter_body",
        "raw_label": "text",
        "text": "中图分类号：R687 文献标志码：A 文章编号：1000-1234",
        "bbox": [50.0, 50.0, 500.0, 90.0],
    }
    child = {
        "block_id": "c1",
        "page": 1,
        "page_width": 612,
        "page_height": 792,
        "role": "frontmatter_body",
        "raw_label": "text",
        "text": "文献标志码：A",
        "bbox": [200.0, 55.0, 300.0, 75.0],
    }
    other = {
        "block_id": "n1",
        "page": 1,
        "page_width": 612,
        "page_height": 792,
        "role": "frontmatter_body",
        "raw_label": "text",
        "text": "完全不同的备注文字XYZ",
        "bbox": [200.0, 52.0, 320.0, 72.0],
    }
    blocks = [parent, child, other]
    merge_box_content(blocks)
    assert child["role"] == "noise"
    assert child["render_default"] is False
    assert child["index_default"] is False
    assert child["_duplicate_of"] == "p1"
    assert parent["role"] != "noise"
    assert parent.get("render_default") is not False
    assert other["role"] != "noise"
    assert other.get("render_default") is not False


def test_backfill_zero_ink_empty_box_is_duplicate_ghost() -> None:
    block = {
        "block_id": "g1",
        "page": 1,
        "raw_label": "paragraph_title",
        "text": "",
        "bbox": [50.0, 50.0, 400.0, 90.0],
        "page_width": _PDF_W,
        "page_height": _PDF_H,
    }
    handle = _FakeDocHandle(Image.new("RGB", (612, 792), "white"))
    backfill_missing_text_from_pdf([block], None, doc_handle=handle)  # type: ignore[arg-type]
    assert block["_ocr_raw_status"] == "duplicate_ghost_box"
    assert block["render_default"] is False
    assert block["index_default"] is False
