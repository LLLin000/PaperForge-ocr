"""Performance & caching contract tests (single-open PDF handle, ONNX/NPZ singleton, L2 evidence cache)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

from paperforge_ocr.arbiter import hybrid as hybrid_mod
from paperforge_ocr.arbiter.hybrid import create_ocr_arbiter
from paperforge_ocr.pdf import pdfium as pdfium_mod
from paperforge_ocr.pdf.pdfium import (
    _MAX_PAGE_CACHE,
    _MAX_RAW_CHAR_CACHE,
    PdfiumBackend,
    PdfiumDocumentHandle,
)
from paperforge_ocr.runtime import EngineOptions, derive_document, parse_document
from paperforge_ocr.runtime import pipeline as pipeline_mod
from paperforge_ocr.storage import DocumentBundle


def _block_pymupdf(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "fitz", None)
    monkeypatch.setitem(sys.modules, "pymupdf", None)


def _write_synthetic_pdf(pdf_path: Path, page_texts: list[str]) -> None:
    """Write a minimal valid multi-page PDF with real Helvetica text streams (no PyMuPDF)."""
    objs: list[bytes] = []
    # Obj 1: Catalog, Obj 2: Pages, Obj 3: Helvetica Font
    n_pages = len(page_texts)
    page_obj_nums = [4 + 2 * i for i in range(n_pages)]
    kids_str = " ".join(f"{n} 0 R" for n in page_obj_nums)

    objs.append(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n")
    objs.append(f"2 0 obj\n<< /Type /Pages /Kids [{kids_str}] /Count {n_pages} >>\nendobj\n".encode("ascii"))
    objs.append(b"3 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n")

    for i, text in enumerate(page_texts):
        page_num = 4 + 2 * i
        content_num = page_num + 1
        escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        stream = (
            f"BT /F1 11 Tf 72 720 Td ({escaped}) Tj "
            f"0 -24 Td (Page {i + 1} body line with empirical measurements.) Tj ET\n"
        ).encode("latin-1", errors="replace")
        objs.append(
            (
                f"{page_num} 0 obj\n"
                f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
                f"/Resources << /Font << /F1 3 0 R >> >> /Contents {content_num} 0 R >>\n"
                f"endobj\n"
            ).encode("ascii")
        )
        objs.append(
            f"{content_num} 0 obj\n<< /Length {len(stream)} >>\nstream\n".encode("ascii")
            + stream
            + b"endstream\nendobj\n"
        )

    chunks = [b"%PDF-1.4\n"]
    offsets = [0]
    for obj in objs:
        offsets.append(sum(len(c) for c in chunks))
        chunks.append(obj)
    xref_pos = sum(len(c) for c in chunks)
    xref_lines = [f"xref\n0 {len(offsets)}\n0000000000 65535 f \n".encode("ascii")]
    for off in offsets[1:]:
        xref_lines.append(f"{off:010d} 00000 n \n".encode("ascii"))
    trailer = (
        f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n"
    ).encode("ascii")
    pdf_path.write_bytes(b"".join(chunks + xref_lines + [trailer]))


def _sample_payload(n_pages: int = 6) -> dict[str, Any]:
    blocks: list[dict[str, Any]] = [
        {
            "page": 1,
            "page_width": 1224,
            "page_height": 1584,
            "block_id": "p1_title",
            "raw_label": "doc_title",
            "text": "Automated Multipage Study Title",
            "bbox": [120, 100, 1100, 170],
        },
        {
            "page": 1,
            "page_width": 1224,
            "page_height": 1584,
            "block_id": "p1_abs_h",
            "raw_label": "paragraph_title",
            "text": "Abstract",
            "bbox": [120, 190, 320, 230],
        },
        {
            "page": 1,
            "page_width": 1224,
            "page_height": 1584,
            "block_id": "p1_abs_b",
            "raw_label": "abstract",
            "text": "We evaluate single-open PDF caching across six pages.",
            "bbox": [120, 240, 1100, 340],
        },
    ]
    for pg in range(1, n_pages + 1):
        blocks.append(
            {
                "page": pg,
                "page_width": 1224,
                "page_height": 1584,
                "block_id": f"p{pg}_body",
                "raw_label": "text",
                "text": "" if pg == 2 else f"Body text on page {pg} discussing results and methods.",
                "bbox": [120, 120 if pg > 1 else 380, 1100, 260 if pg > 1 else 460],
            }
        )
    return {"blocks": blocks}


def test_single_open_pdf_handle_and_bounded_per_page_caches(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _block_pymupdf(monkeypatch)
    n_pages = 6
    pdf_path = tmp_path / "six_pages.pdf"
    _write_synthetic_pdf(pdf_path, [f"Heading {i + 1}: Empirical Section" for i in range(n_pages)])

    counts = {"open": 0, "raw_chars_miss": 0, "vectors_miss": 0, "hints_miss": 0}
    orig_open = PdfiumBackend.open
    orig_raw_chars = PdfiumDocumentHandle._extract_raw_chars
    orig_vectors = PdfiumDocumentHandle.extract_page_vectors
    orig_hints = PdfiumDocumentHandle.extract_native_hints

    def tracked_open(self: PdfiumBackend, path: str | Path) -> PdfiumDocumentHandle:
        counts["open"] += 1
        return orig_open(self, path)

    def tracked_raw_chars(self: PdfiumDocumentHandle, page_index: int) -> Any:
        if page_index not in self._raw_chars_cache:
            counts["raw_chars_miss"] += 1
        return orig_raw_chars(self, page_index)

    def tracked_vectors(self: PdfiumDocumentHandle, page_index: int) -> Any:
        if page_index not in self._vectors_cache:
            counts["vectors_miss"] += 1
        return orig_vectors(self, page_index)

    def tracked_hints(self: PdfiumDocumentHandle) -> Any:
        if not self._native_hints_loaded:
            counts["hints_miss"] += 1
        return orig_hints(self)

    monkeypatch.setattr(PdfiumBackend, "open", tracked_open)
    monkeypatch.setattr(PdfiumDocumentHandle, "_extract_raw_chars", tracked_raw_chars)
    monkeypatch.setattr(PdfiumDocumentHandle, "extract_page_vectors", tracked_vectors)
    monkeypatch.setattr(PdfiumDocumentHandle, "extract_native_hints", tracked_hints)

    bundle_dir = tmp_path / "bundle_single_open"
    res = parse_document(
        _sample_payload(n_pages),
        bundle_dir,
        doc_id="single_open_doc",
        pdf_path=pdf_path,
        options=EngineOptions(arbiter_mode="hybrid", pdf_backend="pdfium", materialize_assets=False),
    )
    assert res.consistency.passed is True, res.consistency.errors
    assert counts["open"] == 1
    assert counts["raw_chars_miss"] <= n_pages
    assert counts["vectors_miss"] <= n_pages
    assert counts["hints_miss"] == 1

    # Verify bounded LRU caches and cleanup on close()
    with orig_open(PdfiumBackend(), pdf_path) as handle:
        for pno in range(n_pages):
            handle.extract_page_spans(pno)
            handle.extract_page_lines(pno)
            handle.extract_page_words(pno)
            handle.extract_page_vectors(pno)
        assert len(handle._raw_chars_cache) <= _MAX_RAW_CHAR_CACHE == 4
        assert len(handle._spans_cache) <= _MAX_PAGE_CACHE
        assert len(handle._lines_cache) <= _MAX_PAGE_CACHE
        assert len(handle._words_cache) <= _MAX_PAGE_CACHE
        assert len(handle._vectors_cache) <= _MAX_PAGE_CACHE
    assert len(handle._raw_chars_cache) == 0
    assert len(handle._spans_cache) == 0
    assert len(handle._lines_cache) == 0
    assert len(handle._words_cache) == 0
    assert len(handle._vectors_cache) == 0


def test_arbiter_onnx_and_npz_singleton_caching(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _block_pymupdf(monkeypatch)
    import numpy as np
    import onnxruntime as ort

    hybrid_mod._BUNDLE_CACHE.clear()
    load_counts = {"ort_init": 0, "np_load": 0}
    orig_ort_init = ort.InferenceSession
    orig_np_load = np.load

    def tracked_ort_init(*args: Any, **kwargs: Any) -> Any:
        load_counts["ort_init"] += 1
        return orig_ort_init(*args, **kwargs)

    def tracked_np_load(*args: Any, **kwargs: Any) -> Any:
        load_counts["np_load"] += 1
        return orig_np_load(*args, **kwargs)

    monkeypatch.setattr(ort, "InferenceSession", tracked_ort_init)
    monkeypatch.setattr(np, "load", tracked_np_load)

    arb1 = create_ocr_arbiter(mode="hybrid", allow_onnx=True)
    arb2 = create_ocr_arbiter(mode="hybrid", allow_onnx=True)
    arb3 = create_ocr_arbiter(mode="hybrid", allow_onnx=True)
    try:
        assert load_counts["ort_init"] == 1
        assert load_counts["np_load"] == 1
        assert arb1._bundle is arb2._bundle is arb3._bundle
        assert arb1._bundle is not None
        assert arb1._bundle["ort_sess"] is not None
        assert arb1._bundle["ort_sess"] is arb2._bundle["ort_sess"] is arb3._bundle["ort_sess"]
        assert arb1._bundle["store"] is arb2._bundle["store"] is arb3._bundle["store"]

        # Running full parse_document calls reuses the singleton without reloading ONNX/NPZ
        payload = _sample_payload(2)
        res1 = parse_document(
            payload,
            tmp_path / "b1",
            doc_id="arb_b1",
            options=EngineOptions(arbiter_mode="hybrid", pdf_backend="pdfium", materialize_assets=False),
        )
        res2 = parse_document(
            payload,
            tmp_path / "b2",
            doc_id="arb_b2",
            options=EngineOptions(arbiter_mode="hybrid", pdf_backend="pdfium", materialize_assets=False),
        )
        assert res1.consistency.passed and res2.consistency.passed
        assert load_counts["ort_init"] == 1
        assert load_counts["np_load"] == 1

        # allow_onnx=False uses a distinct cache entry and does not load ONNX
        arb_geom = create_ocr_arbiter(mode="hybrid", allow_onnx=False)
        try:
            assert arb_geom._bundle is not None
            assert arb_geom._bundle["ort_sess"] is None
            assert load_counts["ort_init"] == 1
            assert load_counts["np_load"] == 2
        finally:
            arb_geom.close()
    finally:
        arb1.close()
        arb2.close()
        arb3.close()


def _snapshot_bundle_outputs(bundle_dir: Path) -> dict[str, bytes]:
    b = DocumentBundle(bundle_dir)
    return {
        "fulltext.md": (b.exports_dir / "fulltext.md").read_bytes(),
        "figure_inventory.json": (b.derived_dir / "figure_inventory.json").read_bytes(),
        "table_inventory.json": (b.derived_dir / "table_inventory.json").read_bytes(),
        "resolved_document.json": (b.derived_dir / "resolved_document.json").read_bytes(),
    }


def test_l2_evidence_cache_byte_identical_rebuild_and_invalidation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _block_pymupdf(monkeypatch)
    n_pages = 4
    pdf_v1 = tmp_path / "doc_v1.pdf"
    _write_synthetic_pdf(pdf_v1, [f"Section {i + 1}: Initial PDF content" for i in range(n_pages)])

    bundle_dir = tmp_path / "l2_cache_bundle"
    opts = EngineOptions(arbiter_mode="hybrid", pdf_backend="pdfium", materialize_assets=False)

    res_cold = parse_document(_sample_payload(n_pages), bundle_dir, doc_id="l2_doc", pdf_path=pdf_v1, options=opts)
    assert res_cold.consistency.passed is True, res_cold.consistency.errors

    cache_file = DocumentBundle(bundle_dir).evidence_dir / "evidence_cache.json"
    assert cache_file.is_file()
    cold_snap = _snapshot_bundle_outputs(bundle_dir)

    # 1. Warm rebuild must hit L2 evidence cache (0 extract_document_evidence calls, 0 PDF opens)
    calls = {"extract_ev": 0, "open": 0}
    orig_extract_ev = pipeline_mod.extract_document_evidence
    orig_open = pdfium_mod.PdfiumBackend.open

    def spy_extract_ev(*args: Any, **kwargs: Any) -> Any:
        calls["extract_ev"] += 1
        return orig_extract_ev(*args, **kwargs)

    def spy_open(self: PdfiumBackend, path: str | Path) -> PdfiumDocumentHandle:
        calls["open"] += 1
        return orig_open(self, path)

    monkeypatch.setattr(pipeline_mod, "extract_document_evidence", spy_extract_ev)
    monkeypatch.setattr(pdfium_mod.PdfiumBackend, "open", spy_open)

    res_warm = derive_document(bundle_dir, pdf_path=pdf_v1, options=opts)
    assert res_warm.consistency.passed is True, res_warm.consistency.errors
    assert calls["extract_ev"] == 0
    assert calls["open"] == 0
    assert res_warm.result_hash == res_cold.result_hash
    warm_snap = _snapshot_bundle_outputs(bundle_dir)
    for k, cold_bytes in cold_snap.items():
        assert warm_snap[k] == cold_bytes, f"Warm rebuild differed on {k}"

    # 2. pdf_fingerprint change invalidates cache cleanly
    pdf_v2 = tmp_path / "doc_v2.pdf"
    _write_synthetic_pdf(pdf_v2, [f"Section {i + 1}: Updated PDF content with different bytes" for i in range(n_pages)])
    res_fp_changed = derive_document(bundle_dir, pdf_path=pdf_v2, options=opts)
    assert res_fp_changed.consistency.passed is True
    assert calls["extract_ev"] == 1
    assert calls["open"] == 1
    cache_after_fp = json.loads(cache_file.read_text(encoding="utf-8"))
    assert cache_after_fp["cache_key"]["pdf_fingerprint"] != res_cold.manifest["fingerprints"]["pdf_fingerprint"]

    # 3. raw_hash mismatch in cache_key invalidates cache cleanly
    calls["extract_ev"] = 0
    calls["open"] = 0
    cache_after_fp["cache_key"]["raw_hash"] = "0" * 64
    cache_file.write_text(json.dumps(cache_after_fp), encoding="utf-8")
    res_raw_changed = derive_document(bundle_dir, pdf_path=pdf_v2, options=opts)
    assert res_raw_changed.consistency.passed is True
    assert calls["extract_ev"] == 1
    assert calls["open"] == 1
    restored_cache = json.loads(cache_file.read_text(encoding="utf-8"))
    assert restored_cache["cache_key"]["raw_hash"] == res_cold.raw_document.raw_hash

    # 4. Corrupt evidence_cache.json falls back cleanly without failing
    calls["extract_ev"] = 0
    cache_file.write_text("{not-valid-json", encoding="utf-8")
    res_corrupt = derive_document(bundle_dir, pdf_path=pdf_v2, options=opts)
    assert res_corrupt.consistency.passed is True
    assert calls["extract_ev"] == 1
    assert res_corrupt.result_hash == res_raw_changed.result_hash
