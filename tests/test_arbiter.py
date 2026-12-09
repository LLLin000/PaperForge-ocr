"""Phase 2 Arbiter Gate tests: ONNX+NumPy inference via PdfiumBackend and ML-First uncaging."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from fixture_paths import get_reference_fixtures_dir
from paperforge_ocr.arbiter import (
    HybridOCRArbiter,
    NoOpArbiter,
    OCRArbiter,
    create_ocr_arbiter,
    extract_asset_geom_features,
    extract_seam1_block_features,
)
from paperforge_ocr.ir import PageVectorLayout


def _get_paper_a_pdf() -> Path:
    fixtures = get_reference_fixtures_dir()
    if fixtures is None:
        pytest.skip("reference fixtures directory not available")
    pdf_path = fixtures / "papers" / "paper_a.pdf"
    if not pdf_path.is_file():
        pytest.skip("paper_a.pdf not available")
    return pdf_path


def test_arbiter_factory_noop_and_pdfium_vision_batch_scorers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "fitz", None)
    monkeypatch.setitem(sys.modules, "pymupdf", None)

    noop = create_ocr_arbiter(mode="off")
    assert isinstance(noop, NoOpArbiter)
    assert isinstance(noop, OCRArbiter)
    assert noop.runtime_identity()["arbiter_mode"] == "off"

    pdf_path = _get_paper_a_pdf()
    arbiter = create_ocr_arbiter(mode="hybrid", pdf_path=pdf_path)
    assert isinstance(arbiter, HybridOCRArbiter)
    assert isinstance(arbiter, OCRArbiter)
    ident = arbiter.runtime_identity()
    assert ident["arbiter_mode"] == "hybrid"
    assert ident["arbiter_backend"] == "onnx_vision"

    try:
        p1_blocks = [
            {
                "block_id": "p1_img",
                "page": 1,
                "page_width": 612.0,
                "page_height": 792.0,
                "raw_label": "image",
                "role": "figure_asset",
                "bbox": [72.0, 120.0, 290.0, 340.0],
                "text": "",
            },
            {
                "block_id": "p1_img2",
                "page": 1,
                "page_width": 612.0,
                "page_height": 792.0,
                "raw_label": "image",
                "role": "figure_asset",
                "bbox": [310.0, 120.0, 540.0, 340.0],
                "text": "",
            },
            {
                "block_id": "p1_cap",
                "page": 1,
                "page_width": 612.0,
                "page_height": 792.0,
                "raw_label": "figure_title",
                "role": "figure_caption",
                "bbox": [72.0, 350.0, 540.0, 395.0],
                "text": "Figure 1. Experimental setup and microscopy panels.",
            },
            {
                "block_id": "p1_inner",
                "page": 1,
                "page_width": 612.0,
                "page_height": 792.0,
                "raw_label": "text",
                "role": "unknown_structural",
                "bbox": [85.0, 200.0, 120.0, 220.0],
                "text": "A",
            },
            {
                "block_id": "p1_tbl",
                "page": 1,
                "page_width": 612.0,
                "page_height": 792.0,
                "raw_label": "table",
                "role": "table_asset",
                "bbox": [72.0, 440.0, 540.0, 620.0],
                "text": "<table><tr><th>Metric</th><th>Value</th></tr></table>",
            },
        ]
        bp = arbiter.prepare_document(p1_blocks)
        assert bp.total_pages == 1
        x_seam1, _, _ = extract_seam1_block_features(p1_blocks, bp)
        assert x_seam1.shape == (len(p1_blocks), 51)
        x_empty, _, _ = extract_seam1_block_features(p1_blocks, bp, indices=[])
        assert x_empty.shape == (0, 51)
        x_asset = extract_asset_geom_features(p1_blocks[0], p1_blocks, total_pages=1)
        assert x_asset.shape == (14,)
        vlayout = arbiter.get_page_vector_layout(1)
        assert isinstance(vlayout, PageVectorLayout)

        s_same = arbiter.score_same_figure_batch(1, [(p1_blocks[0], p1_blocks[1])], p1_blocks)
        assert s_same is not None and len(s_same) == 1 and 0.0 <= s_same[0] <= 1.0

        s_cap = arbiter.score_caption_match_batch(1, [(p1_blocks[2], [p1_blocks[0], p1_blocks[1]])], p1_blocks)
        assert s_cap is not None and len(s_cap) == 1 and s_cap[0] is not None and 0.0 <= s_cap[0] <= 1.0

        fig_obj = {"figure_id": "fig_1", "asset_block_ids": ["p1_img", "p1_img2"]}
        s_inner = arbiter.score_inner_text_batch(1, [p1_blocks[3]], fig_obj, p1_blocks)
        assert s_inner is not None and len(s_inner) == 1 and 0.0 <= s_inner[0] <= 1.0

        s_real = arbiter.score_assets_real_figure_batch(1, [p1_blocks[0], p1_blocks[1]], p1_blocks, total_pages=1)
        assert s_real is not None and len(s_real) == 2 and all(0.0 <= v <= 1.0 for v in s_real)

        s_tbl = arbiter.score_assets_is_table_batch(1, [p1_blocks[4]], p1_blocks, vlayout=vlayout)
        assert s_tbl is not None and len(s_tbl) == 1 and 0.0 <= s_tbl[0] <= 1.0
    finally:
        arbiter.close()


def test_ml_first_uncaging_rescues_non_unknown_while_pass1a_locks_invariants(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "fitz", None)
    monkeypatch.setitem(sys.modules, "pymupdf", None)

    def _mk_prose(
        pg: int,
        bid: str,
        y0: float,
        text: str,
        role: str = "body_paragraph",
        rl: str = "text",
        size: float = 10.0,
        flags: int = 0,
    ) -> dict[str, object]:
        return {
            "block_id": bid,
            "page": pg,
            "page_width": 1000.0,
            "page_height": 1400.0,
            "raw_label": rl,
            "seed_role": role,
            "role": role,
            "bbox": [80.0, y0, 920.0, y0 + 80.0],
            "text": text,
            "span_metadata": [{"size": size, "font": "Times-Roman", "flags": flags, "color": 0}],
        }

    # Multi-page doc with realistic typography: body 10pt, heading 12pt bold, caption 9pt, refs 8.5pt
    blocks = [
        _mk_prose(1, "p1_intro", 120.0, "1. Introduction", role="section_heading", rl="paragraph_title", size=12.0, flags=16),
        _mk_prose(1, "p1_b1", 220.0, "Articular cartilage exhibits limited intrinsic healing capacity following focal osteochondral injury in adult joints."),
        _mk_prose(1, "p1_b2", 320.0, "Previous longitudinal studies demonstrated progressive proteoglycan depletion within the adjacent extracellular matrix zone."),
        _mk_prose(1, "p1_fig1", 420.0, "Figure 1. Histological staining of regenerated cartilage at 12 weeks.", role="figure_caption", rl="figure_title", size=9.0),
        _mk_prose(2, "p2_b1", 150.0, "All specimens were evaluated histologically by two blinded observers using the OARSI scoring system across serial sections."),
        _mk_prose(2, "p2_b2", 250.0, "Quantitative T2 relaxation mapping confirmed improved collagen fibril organization in the scaffold-treated defects."),
        # Mislabeled structured_insert block (non-unknown_structural -> skipped when uncaged=False!)
        _mk_prose(
            2,
            "p2_ethics_insert",
            360.0,
            "All animal procedures were reviewed and approved by the Institutional Animal Care and Use Committee in accordance with national laboratory animal welfare guidelines.",
            role="structured_insert",
            rl="text",
        ),
        _mk_prose(3, "p3_ref_h", 120.0, "References", role="reference_heading", rl="reference", size=12.0, flags=16),
        _mk_prose(3, "p3_r1", 200.0, "1. Brittberg M, Lindahl A, Nilsson A, Ohlsson C, Isaksson O, Peterson L. Treatment of deep cartilage defects in the knee. N Engl J Med. 1994;331(14):889-895.", role="reference_item", rl="reference_content", size=8.5),
        _mk_prose(3, "p3_r2", 300.0, "2. Hunziker EB. Articular cartilage repair: basic science and clinical progress. Osteoarthritis Cartilage. 2002;10(6):432-463.", role="reference_item", rl="reference_content", size=8.5),
        # Post-ref Ethics block mislabeled as reference_item
        _mk_prose(
            4,
            "p4_ethics",
            150.0,
            "All animal procedures were reviewed and approved by the Institutional Animal Care and Use Committee in accordance with national laboratory animal welfare guidelines.",
            role="reference_item",
            rl="text",
        ),
    ]

    # 1. Caged mode (uncaged=False): structured_insert stays caged and untouched
    caged_blocks = [dict(b) for b in blocks]
    arb_caged = create_ocr_arbiter(mode="hybrid", allow_onnx=False)
    arb_caged.arbitrate_roles(caged_blocks, uncaged=False)
    caged_by_id = {b["block_id"]: b for b in caged_blocks}
    assert caged_by_id["p2_ethics_insert"]["role"] == "structured_insert"

    # 2. Uncaged ML-First mode (uncaged=True default): rescues both while preserving Pass 1A invariants
    uncaged_blocks = [dict(b) for b in blocks]
    arb_uncaged = create_ocr_arbiter(mode="hybrid", allow_onnx=False)
    decisions = arb_uncaged.arbitrate_roles(uncaged_blocks, uncaged=True)
    uncaged_by_id = {b["block_id"]: b for b in uncaged_blocks}

    assert uncaged_by_id["p2_ethics_insert"]["role"] == "body_paragraph"
    assert uncaged_by_id["p4_ethics"]["role"] == "body_paragraph"
    assert any(d["block_id"] == "p2_ethics_insert" and d["reason"] == "arbiter_uncaged_rescue_body" for d in decisions)
    assert any(d["block_id"] == "p4_ethics" and d["reason"] == "arbiter_false_reference_to_body" for d in decisions)

    # Pass 1A deterministic invariants remain strictly locked
    assert uncaged_by_id["p1_intro"]["role"] == "section_heading"
    assert uncaged_by_id["p1_fig1"]["role"] == "figure_caption"
    assert uncaged_by_id["p3_ref_h"]["role"] == "reference_heading"


def test_same_figure_context_features_and_arbiter_distinguish_side_by_side_vs_multipanel() -> None:
    from paperforge_ocr.arbiter import extract_same_figure_context_features

    pw, ph = 1200.0, 1600.0
    # Layout A: two separate figures side-by-side in left/right columns with Figure 1 / Figure 2 captions below
    left_chart = {"page": 3, "block_id": "2", "raw_label": "chart", "role": "figure_asset", "bbox": [80.0, 116.0, 546.0, 434.0], "page_width": pw, "page_height": ph, "text": ""}
    left_cap = {"page": 3, "block_id": "3", "raw_label": "figure_title", "role": "figure_caption", "bbox": [66.0, 446.0, 559.0, 628.0], "page_width": pw, "page_height": ph, "text": "Figure 1. Effect on DNA content after 72 h."}
    right_chart = {"page": 3, "block_id": "10", "raw_label": "chart", "role": "figure_asset", "bbox": [598.0, 114.0, 1063.0, 493.0], "page_width": pw, "page_height": ph, "text": ""}
    right_cap = {"page": 3, "block_id": "11", "raw_label": "figure_title", "role": "figure_caption", "bbox": [584.0, 503.0, 1079.0, 744.0], "page_width": pw, "page_height": ph, "text": "Figure 2. PEF signal and NO release."}
    sep_blocks = [left_chart, left_cap, right_chart, right_cap]

    ctx_sep = extract_same_figure_context_features(left_chart, right_chart, sep_blocks, [left_chart, right_chart])
    assert ctx_sep.shape == (16,)
    assert ctx_sep[13] == 0.0  # same_nearest_cap == 0
    assert ctx_sep[14] == 1.0  # distinct_local_caps == 1
    assert ctx_sep[15] == 0.0  # shared_cap_spans_both == 0

    # Layout B: two side-by-side panels sharing one wide caption across both columns
    pan_l = {"page": 5, "block_id": "15", "raw_label": "image", "role": "figure_asset", "bbox": [122.0, 868.0, 542.0, 1455.0], "page_width": pw, "page_height": ph, "text": ""}
    pan_r = {"page": 5, "block_id": "16", "raw_label": "image", "role": "figure_asset", "bbox": [554.0, 871.0, 1095.0, 1458.0], "page_width": pw, "page_height": ph, "text": ""}
    shared_cap = {"page": 5, "block_id": "17", "raw_label": "figure_title", "role": "figure_caption", "bbox": [272.0, 1472.0, 938.0, 1492.0], "page_width": pw, "page_height": ph, "text": "Figure 7. X-ray diffraction pattern."}
    shared_blocks = [pan_l, pan_r, shared_cap]

    ctx_shared = extract_same_figure_context_features(pan_l, pan_r, shared_blocks, [pan_l, pan_r])
    assert ctx_shared.shape == (16,)
    assert ctx_shared[13] == 1.0  # same_nearest_cap == 1
    assert ctx_shared[14] == 0.0  # distinct_local_caps == 0
    assert ctx_shared[15] == 1.0  # shared_cap_spans_both == 1

    arb = create_ocr_arbiter(mode="hybrid", allow_onnx=False)
    p_sep = arb.score_same_figure_pair(3, left_chart, right_chart, sep_blocks)
    p_shared = arb.score_same_figure_pair(5, pan_l, pan_r, shared_blocks)
    assert p_sep is not None and p_sep < 0.50
    assert p_shared is not None and p_shared > 0.58
