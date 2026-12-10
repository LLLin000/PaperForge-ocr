"""Phase 0C: zero-API inverse PDF native text coverage audit tests."""

from __future__ import annotations

from typing import Any

from paperforge_ocr.evidence.pdf_spans import (
    backfill_missing_text_from_pdf,
    compute_pdf_native_text_coverage,
)
from paperforge_ocr.ir.geometry import BBox, CoordinateSpace
from paperforge_ocr.ir.layers import PageEvidence, PdfLineEvidence
from paperforge_ocr.quality.health import build_ocr_raw_integrity_health
from paperforge_ocr.quality.readiness import build_quality_indicators

_PDF_W, _PDF_H = 612.0, 792.0


def _norm(x0: float, y0: float, x1: float, y1: float) -> BBox:
    return BBox(x0, y0, x1, y1, CoordinateSpace.PAGE_NORMALIZED)


def _line(text: str, x0: float, y0: float, x1: float, y1: float) -> PdfLineEvidence:
    return PdfLineEvidence(page=1, text=text, bbox=_norm(x0, y0, x1, y1))


def _evidence(lines: tuple[PdfLineEvidence, ...]) -> PageEvidence:
    return PageEvidence(
        page=1, page_width_pt=_PDF_W, page_height_pt=_PDF_H, lines=lines
    )


def _block(bbox: list[float], label: str = "text") -> dict[str, Any]:
    return {
        "page": 1,
        "page_width": 1,
        "page_height": 1,
        "bbox": bbox,
        "raw_label": label,
        "text": "covered text",
    }


def test_full_coverage_native_pdf_page() -> None:
    raw = [_block([0.05, 0.05, 0.95, 0.40])]
    ev = _evidence(
        (
            _line("First covered line of prose.", 0.10, 0.10, 0.80, 0.15),
            _line("Second covered line here.", 0.10, 0.20, 0.80, 0.25),
        )
    )
    result = compute_pdf_native_text_coverage(raw, [ev])
    assert result["status"] == "ok"
    assert result["coverage_ratio"] == 1.0
    assert result["prose_orphan_chars"] == 0
    assert result["covered_pdf_chars"] == result["total_pdf_chars"] > 0
    assert result["applicable_pages"] == [1]
    assert result["worst_pages"] == []


def test_dropped_paragraph_is_prose_orphan() -> None:
    raw = [_block([0.05, 0.05, 0.95, 0.30])]
    ev = _evidence(
        (
            _line("Covered opening paragraph text.", 0.10, 0.10, 0.80, 0.15),
            _line("Dropped paragraph that OCR never emitted.", 0.10, 0.60, 0.80, 0.68),
        )
    )
    result = compute_pdf_native_text_coverage(raw, [ev])
    assert result["prose_orphan_chars"] > 0
    assert result["coverage_ratio"] < 1.0
    assert result["status"] == "degraded"
    assert result["orphan_line_count"] == 1
    assert result["worst_pages"][0]["page"] == 1
    assert result["worst_pages"][0]["prose_orphan_chars"] == result["prose_orphan_chars"]


def test_visual_orphan_does_not_count_as_prose() -> None:
    raw = [_block([0.05, 0.05, 0.95, 0.30])]
    ev = _evidence(
        (
            _line("Covered prose line.", 0.10, 0.10, 0.80, 0.15),
            _line("Axis label inside figure", 0.20, 0.55, 0.60, 0.65),
        )
    )
    result = compute_pdf_native_text_coverage(
        raw, [ev], visual_bboxes_by_page={1: [_norm(0.15, 0.50, 0.75, 0.75)]}
    )
    assert result["prose_orphan_chars"] == 0
    assert result["inside_visual_orphan_chars"] > 0
    assert result["orphan_line_count"] == 0


def test_scanned_pdf_not_applicable() -> None:
    raw = [_block([0.05, 0.05, 0.95, 0.40])]
    result = compute_pdf_native_text_coverage(raw, [_evidence(())])
    assert result["status"] == "not_applicable"
    assert result["total_pdf_chars"] == 0
    assert result["applicable_pages"] == []


def _readiness_status(health: dict[str, Any]) -> str:
    indicators = build_quality_indicators(health=health)
    return str(indicators["quality_indicators"]["rendered_text_integrity"]["status"])


def test_readiness_degrades_on_high_prose_orphan_ratio() -> None:
    base = {"rendered_text_gap_count": 0, "body_spine_quality": "strong"}
    yellow = {
        **base,
        "pdf_native_coverage": {
            "status": "degraded",
            "total_pdf_chars": 1000,
            "prose_orphan_ratio": 0.20,
        },
    }
    red = {
        **base,
        "pdf_native_coverage": {
            "status": "degraded",
            "total_pdf_chars": 1000,
            "prose_orphan_ratio": 0.40,
        },
    }
    small = {
        **base,
        "pdf_native_coverage": {
            "status": "degraded",
            "total_pdf_chars": 100,
            "prose_orphan_ratio": 0.90,
        },
    }
    scanned = {
        **base,
        "pdf_native_coverage": {"status": "not_applicable", "total_pdf_chars": 0, "prose_orphan_ratio": 0.0},
    }
    assert _readiness_status(yellow) == "yellow"
    assert _readiness_status(red) == "red"
    assert _readiness_status(small) == "green"
    assert _readiness_status(scanned) == "green"
    assert _readiness_status(base) == "green"


def test_readiness_degrades_from_computed_coverage() -> None:
    raw = [_block([0.05, 0.05, 0.95, 0.30])]
    covered = "c" * 120
    orphan = "o" * 200
    ev = _evidence(
        (
            _line(covered, 0.10, 0.10, 0.80, 0.15),
            _line(orphan, 0.10, 0.60, 0.80, 0.68),
        )
    )
    coverage = compute_pdf_native_text_coverage(raw, [ev])
    assert coverage["total_pdf_chars"] >= 200
    assert coverage["prose_orphan_ratio"] > 0.35
    health = {
        "rendered_text_gap_count": 0,
        "body_spine_quality": "strong",
        "pdf_native_coverage": coverage,
    }
    assert _readiness_status(health) == "red"


class _FakeHandle:
    page_count = 1

    def __init__(self, words: tuple[tuple[BBox, str], ...]) -> None:
        self._words = words

    def page_size(self, page_index: int) -> tuple[float, float]:
        return (_PDF_W, _PDF_H)

    def extract_page_words(self, page_index: int, clip: BBox | None = None) -> tuple[tuple[BBox, str], ...]:
        return self._words

    def close(self) -> None:
        pass


def _pdf_bbox(x0: float, y0: float, x1: float, y1: float) -> BBox:
    return BBox(x0, y0, x1, y1, CoordinateSpace.PDF_USER)


def _empty_title_block(bbox_text: str = "") -> dict[str, Any]:
    return {
        "block_id": "t1",
        "page": 1,
        "raw_label": "paragraph_title",
        "text": bbox_text,
        "bbox": [50.0, 50.0, 400.0, 90.0],
        "page_width": _PDF_W,
        "page_height": _PDF_H,
    }


def test_empty_paragraph_title_recovered_without_span_metadata() -> None:
    words = ((_pdf_bbox(60.0, 55.0, 300.0, 80.0), "Recovered heading text"),)
    block = _empty_title_block()
    backfill_missing_text_from_pdf([block], None, doc_handle=_FakeHandle(words))  # type: ignore[arg-type]
    assert block["_ocr_raw_status"] == "missing_text_recovered"
    assert block["text"] == "Recovered heading text"


def test_empty_paragraph_title_no_pdf_text_layer_counted() -> None:
    block = _empty_title_block()
    backfill_missing_text_from_pdf([block], None, doc_handle=_FakeHandle(()))  # type: ignore[arg-type]
    assert block["_ocr_raw_status"] == "no_pdf_text_layer"
    assert block["_ocr_raw_error_type"] == "no_pdf_text_layer"
    health = build_ocr_raw_integrity_health([block])
    assert health["no_pdf_text_layer_pages_or_blocks"] == 1
    assert health["no_pdf_text_layer_count"] == 1
    assert health["empty_text_candidate_count"] == 1


def test_empty_paragraph_title_rejected_counted() -> None:
    long_text = "Alpha beta gamma delta epsilon zeta eta theta iota kappa"
    words = ((_pdf_bbox(60.0, 55.0, 300.0, 80.0), long_text),)
    block = _empty_title_block()
    existing = {
        "block_id": "e1",
        "page": 1,
        "raw_label": "text",
        "text": long_text,
        "bbox": [50.0, 50.0, 400.0, 90.0],
        "page_width": _PDF_W,
        "page_height": _PDF_H,
    }
    backfill_missing_text_from_pdf([block, existing], None, doc_handle=_FakeHandle(words))  # type: ignore[arg-type]
    assert block["_ocr_raw_status"] == "missing_text_rejected"
    health = build_ocr_raw_integrity_health([block, existing])
    assert health["missing_text_rejected_count"] == 1
    assert health["empty_text_candidate_count"] == 1


def test_raw_integrity_counts_all_empty_outcomes() -> None:
    blocks = [
        {"_ocr_raw_status": "missing_text_recovered", "_ocr_raw_error_type": "empty_text_with_pdf_evidence"},
        {"_ocr_raw_status": "missing_text_rejected", "_ocr_raw_error_type": "backfill_overlaps_existing_text_block"},
        {"_ocr_raw_status": "no_pdf_text_layer", "_ocr_raw_error_type": "no_pdf_text_layer"},
        {"_ocr_raw_status": "missing_text_unrecovered", "_ocr_raw_error_type": "no_pdf_text_layer"},
        {"_ocr_raw_status": "missing_text_unrecovered", "_ocr_raw_error_type": "empty_text_with_pdf_evidence"},
    ]
    health = build_ocr_raw_integrity_health(blocks)
    assert health["empty_text_candidate_count"] == 5
    assert health["pdf_text_backfilled_count"] == 1
    assert health["missing_text_rejected_count"] == 1
    assert health["no_pdf_text_layer_pages_or_blocks"] == 2
    assert health["unrecovered_empty_text_count"] == 2
    assert health["pdf_text_mismatch_count"] == 1
