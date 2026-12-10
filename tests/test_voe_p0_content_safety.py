"""P0-D content-safety regressions: chrome captions, footer prose, unclaimed candidates."""

from __future__ import annotations

from paperforge_ocr.arbiter import create_ocr_arbiter
from paperforge_ocr.export.markdown import render_fulltext_markdown
from paperforge_ocr.semantics.normalize import _sync_render_index_defaults
from paperforge_ocr.semantics.seed_roles import assign_seed_role

PW, PH = 612.0, 792.0


def _block(bid, page, y0, text, role, rl):
    return {
        "block_id": bid,
        "page": page,
        "page_width": PW,
        "page_height": PH,
        "raw_label": rl,
        "block_label": rl,
        "seed_role": role,
        "role": role,
        "bbox": [72.0, y0, 540.0, y0 + 20.0],
        "text": text,
        "block_content": text,
        "span_metadata": [{"size": 10.0, "font": "Times-Roman", "flags": 0, "color": 0}],
    }


def _doc(chrome_text, chrome_role="figure_caption", chrome_rl="figure_title"):
    blocks = []
    for pg in range(1, 5):
        blocks.append(_block(f"c{pg}", pg, 10.0, chrome_text, chrome_role, chrome_rl))
        blocks.append(
            _block(
                f"b{pg}",
                pg,
                200.0,
                "Body prose discussing cartilage repair outcomes and scaffold performance in detail here.",
                "body_paragraph",
                "text",
            )
        )
    return blocks


def test_repeating_top_chrome_mislabeled_figure_caption_demoted():
    blocks = _doc("Pain Research and Management")
    arb = create_ocr_arbiter(mode="hybrid", allow_onnx=False)
    try:
        arb.arbitrate_roles(blocks, uncaged=True)
    finally:
        arb.close()
    assert all(b["role"] == "noise" for b in blocks if b["block_id"].startswith("c"))


def test_real_numbered_figure_caption_at_top_edge_not_demoted():
    blocks = _doc("Figure 1. Histological staining of regenerated cartilage.")
    arb = create_ocr_arbiter(mode="hybrid", allow_onnx=False)
    try:
        arb.arbitrate_roles(blocks, uncaged=True)
    finally:
        arb.close()
    assert all(b["role"] == "figure_caption" for b in blocks if b["block_id"].startswith("c"))


def test_real_numbered_table_caption_at_top_edge_not_demoted():
    blocks = _doc("Table 1. Baseline characteristics of the study cohort.", chrome_role="table_caption", chrome_rl="table_title")
    arb = create_ocr_arbiter(mode="hybrid", allow_onnx=False)
    try:
        arb.arbitrate_roles(blocks, uncaged=True)
    finally:
        arb.close()
    assert all(b["role"] == "table_caption" for b in blocks if b["block_id"].startswith("c"))


def _seed_footer(text):
    return assign_seed_role(_block("f1", 5, 740.0, text, "noise", "footer"))


def test_long_footer_prose_becomes_low_confidence_body():
    text = (
        "Carbon based conductive hydrogels and soft materials offer a wide range of "
        "properties that make them suitable for flexible wearable sensing applications."
    )
    result = _seed_footer(text)
    assert result.role == "body_paragraph"
    assert result.confidence == 0.62


def test_long_footer_cjk_prose_becomes_body():
    text = "这是一段关于导电水凝胶材料性能与生物医学应用前景的中文正文内容。" * 4
    assert len(text) >= 80
    assert _seed_footer(text).role == "body_paragraph"


def test_short_and_chrome_footers_stay_noise():
    assert _seed_footer("© 2024 Elsevier Ltd. All rights reserved.").role == "noise"
    assert _seed_footer("Downloaded from https://example.org/journal on 2024-01-01. Correspondence: a@b.org for reprints.").role == "noise"
    assert _seed_footer("PAIN RESEARCH AND MANAGEMENT JOURNAL VOLUME 2024 ISSUE 5 PAGES 123 456").role == "noise"
    assert _seed_footer("Received 1 Jan 2024; Accepted 3 Feb 2024; Published online 5 Mar 2024 in this journal volume.").role == "noise"


def test_sync_unclaimed_candidate_renderable_owned_not():
    rows = [
        {"role": "figure_caption_candidate", "block_id": "5", "page": 5, "text": "Figure 2. Unclaimed caption text."},
        {"role": "figure_caption_candidate", "block_id": "6", "page": 5, "text": "Figure 3. Owned caption text.", "_object_owner_id": "figure_001"},
    ]
    _sync_render_index_defaults(rows)
    assert rows[0]["render_default"] is True
    assert rows[1]["render_default"] is False


def test_unclaimed_candidate_rendered_even_with_stale_render_default():
    blocks = [
        {"page": 5, "block_id": "5", "role": "figure_caption_candidate", "text": "Figure 2. Unclaimed real caption survives.", "render_default": False},
    ]
    md = render_fulltext_markdown(structured_blocks=blocks, resolved_metadata={"title": "T"}, page_count=5)
    assert "Figure 2. Unclaimed real caption survives." in md


def test_owned_candidate_not_duplicated_in_markdown():
    caption = "Figure 1. Owned candidate caption emitted once."
    blocks = [
        {"page": 1, "block_id": "1", "role": "body_paragraph", "text": "Intro prose.", "render_default": True},
        {"page": 1, "block_id": "2", "role": "figure_caption_candidate", "text": caption, "render_default": True, "_object_owner_id": "figure_001"},
        {"page": 1, "block_id": "3", "role": "figure_asset", "text": "", "render_default": False},
    ]
    fig_inv = {
        "matched_figures": [
            {
                "figure_id": "figure_001",
                "figure_number": 1,
                "page": 1,
                "legend_block_id": "2",
                "legend_page": 1,
                "text": caption,
                "image_path": "assets/figures/figure_001.jpg",
                "matched_assets": [{"block_id": "3", "page": 1}],
            }
        ]
    }
    md = render_fulltext_markdown(
        structured_blocks=blocks,
        resolved_metadata={"title": "T"},
        figure_inventory=fig_inv,
        page_count=1,
    )
    assert md.count(caption) == 1
    assert "![Figure 1](assets/figures/figure_001.jpg)" in md


def test_springer_jurisdictional_disclaimer_footer_stays_noise():
    from paperforge_ocr.semantics.seed_roles import assign_seed_roles

    rows = assign_seed_roles(
        [
            {
                "page": 5,
                "block_id": "p5_b99",
                "raw_label": "footer",
                "text": (
                    "Springer Nature remains neutral with regard to jurisdictional claims "
                    "in published maps and institutional affiliations."
                ),
                "bbox": [50, 1500, 1100, 1550],
                "page_width": 1200,
                "page_height": 1600,
            }
        ]
    )
    assert rows[0]["role"] == "noise"
