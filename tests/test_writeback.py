"""Phase 3 Writeback & Phase 2->3 Integration Gate tests (real HybridOCRArbiter + association)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from fixture_paths import get_reference_fixtures_dir
from paperforge_ocr.arbiter import create_ocr_arbiter
from paperforge_ocr.association import (
    apply_object_writebacks,
    commit_object_roles,
    run_association_stage,
)
from paperforge_ocr.layout import order_document_blocks
from paperforge_ocr.semantics import assign_seed_roles, post_match_normalize, pre_match_normalize


def _get_paper_a_pdf() -> Path:
    fixtures = get_reference_fixtures_dir()
    if fixtures is None:
        pytest.skip("reference fixtures directory not available")
    pdf_path = fixtures / "papers" / "paper_a.pdf"
    if not pdf_path.is_file():
        pytest.skip("paper_a.pdf not available")
    return pdf_path


def test_end_to_end_phase2_arbiter_into_phase3_association_and_writeback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "fitz", None)
    monkeypatch.setitem(sys.modules, "pymupdf", None)

    pdf_path = _get_paper_a_pdf()
    raw_blocks = [
        {
            "block_id": "p1_title",
            "page": 1,
            "page_width": 612.0,
            "page_height": 792.0,
            "raw_label": "doc_title",
            "bbox": [72.0, 60.0, 540.0, 100.0],
            "text": "Evaluation of Hydrogel Scaffolds",
        },
        {
            "block_id": "p1_fig_img",
            "page": 1,
            "page_width": 612.0,
            "page_height": 792.0,
            "raw_label": "image",
            "bbox": [100.0, 140.0, 500.0, 380.0],
            "text": "",
        },
        {
            "block_id": "p1_inner",
            "page": 1,
            "page_width": 612.0,
            "page_height": 792.0,
            "raw_label": "text",
            "bbox": [72.0, 220.0, 98.0, 260.0],
            "text": "Intensity",
        },
        {
            "block_id": "p1_fig_cap",
            "page": 1,
            "page_width": 612.0,
            "page_height": 792.0,
            "raw_label": "text",
            "bbox": [100.0, 395.0, 500.0, 435.0],
            "text": "Figure 1. Fluorescence intensity profile across scaffold depth.",
        },
        {
            "block_id": "p2_tbl_cap",
            "page": 2,
            "page_width": 612.0,
            "page_height": 792.0,
            "raw_label": "table_title",
            "bbox": [72.0, 100.0, 540.0, 130.0],
            "text": "Table 1. Quantitative mechanical stiffness.",
        },
        {
            "block_id": "p2_tbl_html",
            "page": 2,
            "page_width": 612.0,
            "page_height": 792.0,
            "raw_label": "table",
            "bbox": [72.0, 140.0, 540.0, 320.0],
            "text": "<table><tr><th>Sample</th><th>kPa</th></tr><tr><td>Gel</td><td>42</td></tr></table>",
        },
    ]

    ordered, _ = order_document_blocks(raw_blocks)
    seeded = assign_seed_roles(ordered)
    arbiter = create_ocr_arbiter(mode="hybrid", pdf_path=pdf_path)
    try:
        live_rows, doc_struct = pre_match_normalize(seeded, arbiter=arbiter)
        stage_res = run_association_stage(live_rows, arbiter=arbiter)
        assert stage_res.figures["ledger_snapshot"]["conflict_count"] == 0
        assert stage_res.tables["ledger_snapshot"]["conflict_count"] == 0

        commit_object_roles(live_rows, stage_res.figures, stage_res.tables, arbiter=arbiter)
        final_rows, _ = post_match_normalize(
            live_rows,
            stage_res.figures,
            stage_res.tables,
            document_structure=doc_struct,
            arbiter=arbiter,
        )
    finally:
        arbiter.close()

    by_id = {r["block_id"]: r for r in final_rows}
    # Ownership evidence contract on figure asset, caption, inner_text, and table
    assert by_id["p1_fig_img"]["_object_owner_id"] == "figure_001"
    assert by_id["p1_fig_img"]["_object_owner_family"] == "figure"
    assert by_id["p1_fig_img"]["_object_association_reason"]
    assert by_id["p1_fig_img"]["role"] == "figure_asset"

    assert by_id["p1_fig_cap"]["role"] == "figure_caption"
    assert by_id["p1_fig_cap"]["render_default"] is True

    assert by_id["p1_inner"]["_object_owner_id"] == "figure_001"
    assert by_id["p1_inner"]["_object_owner_role"] == "inner_text"
    assert by_id["p1_inner"]["role"] == "figure_inner_text"

    assert by_id["p2_tbl_html"]["_object_owner_family"] == "table"
    assert by_id["p2_tbl_html"]["role"] == "table_html"


def test_apply_object_writebacks_stamps_side_adjacent_inner_text() -> None:
    blocks = [
        {
            "block_id": "img1",
            "page": 1,
            "page_width": 1200.0,
            "page_height": 1600.0,
            "raw_label": "image",
            "role": "figure_asset",
            "bbox": [160.0, 120.0, 900.0, 520.0],
            "text": "",
        },
        {
            "block_id": "cap1",
            "page": 1,
            "page_width": 1200.0,
            "page_height": 1600.0,
            "raw_label": "figure_title",
            "role": "figure_caption",
            "bbox": [160.0, 540.0, 900.0, 600.0],
            "text": "Figure 1. Stress-strain curves.",
        },
        {
            "block_id": "yaxis1",
            "page": 1,
            "page_width": 1200.0,
            "page_height": 1600.0,
            "raw_label": "text",
            "role": "body_paragraph",
            "bbox": [125.0, 220.0, 155.0, 380.0],
            "text": "Stress (MPa)",
        },
    ]
    fig_inv = {
        "matched_figures": [
            {
                "figure_id": "figure_001",
                "figure_number": 1,
                "page": 1,
                "legend_page": 1,
                "legend_block_id": "cap1",
                "matched_assets": [{"block_id": "img1", "page": 1, "bbox": [160.0, 120.0, 900.0, 520.0]}],
                "asset_block_ids": ["img1"],
                "cluster_bbox": [160.0, 120.0, 900.0, 520.0],
            }
        ]
    }
    report = apply_object_writebacks(
        structured_blocks=blocks,
        figure_inventory=fig_inv,
        table_inventory={"tables": []},
    )
    assert not report["conflicts"]
    assert blocks[2]["_object_owner_id"] == "figure_001"
    assert blocks[2]["_object_owner_role"] == "inner_text"
    assert blocks[2]["role"] == "figure_inner_text"
    assert "yaxis1" in fig_inv["matched_figures"][0]["associated_text_block_ids"]
