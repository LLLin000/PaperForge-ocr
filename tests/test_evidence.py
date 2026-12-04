"""Evidence Gate tests: pdf_spans and blueprint on PdfiumBackend with zero fitz required."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from fixture_paths import get_reference_fixtures_dir
from paperforge_ocr.evidence import (
    BlueprintAnalysis,
    backfill_missing_text_from_pdf,
    backfill_span_metadata_from_pdf,
    build_document_blueprint,
    decode_macro_zones,
    detect_split_paragraph_continuations,
    extract_document_evidence,
    extract_pdf_lines_normalized,
    extract_pdf_spans_for_block,
    infer_authoritative_heading_level,
    xy_cut_plus_order,
)
from paperforge_ocr.ir import BBox, PageEvidence, RawBlock, RawDocument, RawPage
from paperforge_ocr.pdf import PdfiumBackend


def _get_paper_pdf(name: str = "paper_a.pdf") -> Path:
    fixtures = get_reference_fixtures_dir()
    if fixtures is None:
        pytest.skip("reference fixtures directory not available")
    path = fixtures / "papers" / name
    if not path.is_file():
        pytest.skip(f"{name} not available")
    return path


def test_evidence_pipeline_runs_on_pdfium_without_fitz(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "fitz", None)
    monkeypatch.setitem(sys.modules, "pymupdf", None)

    pdf_path = _get_paper_pdf("paper_c.pdf")
    backend = PdfiumBackend()

    with backend.open(pdf_path) as doc:
        raw_pages: list[RawPage] = []
        for pno in range(doc.page_count):
            pw, ph = doc.page_size(pno)
            blocks = [
                RawBlock(
                    block_id=f"p{pno + 1}_b{idx}",
                    page=pno + 1,
                    text=txt.strip(),
                    raw_label="text",
                    raw_order=idx,
                    bbox=bb.normalize(pw, ph),
                    raw_bbox=bb,
                )
                for idx, (bb, txt) in enumerate(doc.extract_page_text_blocks(pno))
                if txt.strip()
            ]
            raw_pages.append(RawPage(page=pno + 1, width=pw, height=ph, blocks=tuple(blocks)))

        raw_doc = RawDocument(
            doc_id="paper_c",
            provider_name="preparsed",
            provider_version="2.0.0",
            pages=tuple(raw_pages),
        )

        # 1. extract_document_evidence via open PdfiumDocumentHandle
        evidences = extract_document_evidence(raw_doc, doc_handle=doc)
        assert len(evidences) == doc.page_count
        assert all(isinstance(ev, PageEvidence) for ev in evidences)
        assert any(ev.spans_by_block for ev in evidences)
        assert any(ev.lines for ev in evidences)

        # 2. extract_pdf_lines_normalized
        norm_lines = extract_pdf_lines_normalized(pdf_path, doc_handle=doc)
        assert set(norm_lines.keys()) == {1, 2, 3}
        assert all(norm_lines[pg] for pg in norm_lines)

        # 3. extract_pdf_spans_for_block
        first_block = raw_doc.pages[0].blocks[0]
        spans = extract_pdf_spans_for_block(
            doc,
            0,
            first_block.bbox.to_list(),
            page_width=1.0,
            page_height=1.0,
        )
        assert spans is not None and len(spans) >= 1
        assert all("size" in sp and "font" in sp for sp in spans)

        # 4. build_document_blueprint with spans_by_page_block + doc_handle
        spans_map = {
            (ev.page, bid): sp_tuple
            for ev in evidences
            for bid, sp_tuple in ev.spans_by_block.items()
        }
        bp = build_document_blueprint(
            raw_doc.all_blocks,
            doc_handle=doc,
            spans_by_page_block=spans_map,
        )
        assert isinstance(bp, BlueprintAnalysis)
        assert bp.total_pages == 3
        assert len(bp.macro_zone_by_key) == len(raw_doc.all_blocks)

        # 5. xy_cut_plus_order on normalized RawBlocks
        for rp in raw_doc.pages:
            ordered = xy_cut_plus_order(rp.blocks, page_width=1.0, page_height=1.0)
            assert len(ordered) == len(rp.blocks)
            assert {b.block_id for b in ordered} == {b.block_id for b in rp.blocks}


def test_backfill_span_metadata_and_missing_text(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "fitz", None)
    monkeypatch.setitem(sys.modules, "pymupdf", None)

    pdf_path = _get_paper_pdf("paper_a.pdf")
    backend = PdfiumBackend()
    with backend.open(pdf_path) as doc:
        pw, ph = doc.page_size(0)
        pdf_blocks = doc.extract_page_text_blocks(0)
    assert pdf_blocks

    bb, expected_text = pdf_blocks[0]
    row = {
        "block_id": "p1_b0",
        "page": 1,
        "raw_label": "text",
        "text": "",
        "bbox": bb.to_list(),
        "page_width": pw,
        "page_height": ph,
    }
    backfill_span_metadata_from_pdf([row], pdf_path, backend=backend)
    assert row.get("span_metadata"), "Expected span_metadata to be backfilled via PdfiumBackend"

    backfill_missing_text_from_pdf([row], pdf_path, backend=backend)
    assert row["_ocr_raw_status"] == "missing_text_recovered"
    assert row["text"]
    assert expected_text.split()[0] in row["text"]

    # Overlap rejection guard when an existing text block already holds the same text
    dup_row = {
        "block_id": "p1_b1",
        "page": 1,
        "raw_label": "text",
        "text": "",
        "bbox": bb.to_list(),
        "page_width": pw,
        "page_height": ph,
        "span_metadata": row["span_metadata"],
    }
    existing_row = {
        "block_id": "p1_b2",
        "page": 1,
        "raw_label": "text",
        "text": expected_text * 3,
        "bbox": bb.to_list(),
        "page_width": pw,
        "page_height": ph,
    }
    if len(expected_text) >= 40:
        backfill_missing_text_from_pdf([dup_row, existing_row], pdf_path, backend=backend)
        assert dup_row["_ocr_raw_status"] == "missing_text_rejected"


def test_blueprint_macro_zones_heading_levels_continuations_and_xy_cut() -> None:
    blocks = [
        {
            "block_id": "p1_t",
            "page": 1,
            "raw_label": "doc_title",
            "role": "section_heading",
            "text": "Sample Study Title",
            "bbox": [0.1, 0.08, 0.9, 0.14],
        },
        {
            "block_id": "p1_a",
            "page": 1,
            "raw_label": "abstract",
            "role": "abstract_heading",
            "text": "Abstract",
            "bbox": [0.1, 0.18, 0.3, 0.22],
        },
        {
            "block_id": "p1_b",
            "page": 1,
            "raw_label": "text",
            "role": "body_paragraph",
            "text": "This paragraph continues across a column break without ending punctuation",
            "bbox": [0.08, 0.26, 0.46, 0.50],
        },
        {
            "block_id": "p1_c",
            "page": 1,
            "raw_label": "text",
            "role": "body_paragraph",
            "text": "and finishes cleanly in the right column with a period.",
            "bbox": [0.54, 0.26, 0.92, 0.40],
        },
        {
            "block_id": "p2_r",
            "page": 2,
            "raw_label": "reference",
            "role": "reference_heading",
            "text": "References",
            "bbox": [0.1, 0.1, 0.3, 0.14],
        },
        {
            "block_id": "p2_r1",
            "page": 2,
            "raw_label": "reference_content",
            "role": "reference_item",
            "text": "1. Smith J. Example Journal. 2024;1(1):1-10.",
            "bbox": [0.1, 0.16, 0.9, 0.22],
        },
    ]
    bp = build_document_blueprint(blocks)
    zones = decode_macro_zones(blocks, chrome_keys=frozenset(), total_pages=2, ref_start_page=2)
    assert zones[(2, "p2_r1")] == "REFERENCES"

    cont = detect_split_paragraph_continuations(blocks, bp)
    assert cont.get((1, "p1_c")) == (1, "p1_b")

    assert infer_authoritative_heading_level("1. Introduction", {}, bp) == "section_heading"
    assert infer_authoritative_heading_level("1.1 Study Design", {}, bp) == "subsection_heading"
    assert infer_authoritative_heading_level("1.1.1 Inclusion Criteria", {}, bp) == "sub_subsection_heading"

    # XY-Cut++ should place spanning header first, then left column, then right column
    span_top = RawBlock("top", 1, "Title", "doc_title", 0, BBox(0.1, 0.05, 0.9, 0.12))
    right_col = RawBlock("right", 1, "R", "text", 1, BBox(0.55, 0.20, 0.92, 0.60))
    left_col = RawBlock("left", 1, "L", "text", 2, BBox(0.08, 0.20, 0.45, 0.60))
    ordered = xy_cut_plus_order([right_col, left_col, span_top], page_width=1.0, page_height=1.0)
    assert [b.block_id for b in ordered] == ["top", "left", "right"]
