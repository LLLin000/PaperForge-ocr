"""Targeted regression tests for layout reading-order, 4-state zones, cover/manuscript, Seam 4, and dual-ownership fixes."""

from __future__ import annotations

from typing import Any

from paperforge_ocr.association.figures.inventory import resolve_media_asset_conflicts
from paperforge_ocr.association.stage import run_association_stage
from paperforge_ocr.evidence.blueprint import decode_macro_zones, xy_cut_plus_order
from paperforge_ocr.export.markdown import render_fulltext_markdown
from paperforge_ocr.layout import order_page_blocks
from paperforge_ocr.pdf.backend import sanitize_native_hints
from paperforge_ocr.semantics.gates import build_document_abstract_span
from paperforge_ocr.semantics.normalize import _sync_render_index_defaults
from paperforge_ocr.semantics.seed_roles import assign_seed_roles


def test_two_col_centered_page_num_narrow_heading_and_narrow_gutter_zero_interleaving() -> None:
    """Centered page numbers, centered narrow headings, and tight gutters must not interleave L<->R."""
    pw, ph = 1200.0, 1600.0
    # Narrow gutter: left x1=596, right x0=604 -> gap=8px (0.0067*pw < 0.012*pw)
    # Centered page number at bottom spanning x=0.48..0.52 (576..624)
    # Centered narrow section heading in middle (w=0.38*pw, x=372..828) with zero Y-overlap on L/R prose
    blocks = [
        {"block_id": "hdr", "page": 2, "raw_label": "header", "role": "page_header", "bbox": [450.0, 20.0, 750.0, 45.0], "text": "Running Header"},
        {"block_id": "r1", "page": 2, "raw_label": "text", "role": "body_paragraph", "bbox": [604.0, 120.0, 1120.0, 300.0], "text": "Right top 1"},
        {"block_id": "l1", "page": 2, "raw_label": "text", "role": "body_paragraph", "bbox": [80.0, 125.0, 596.0, 305.0], "text": "Left top 1"},
        {"block_id": "r2", "page": 2, "raw_label": "text", "role": "body_paragraph", "bbox": [604.0, 320.0, 1120.0, 520.0], "text": "Right top 2"},
        {"block_id": "l2", "page": 2, "raw_label": "text", "role": "body_paragraph", "bbox": [80.0, 325.0, 596.0, 525.0], "text": "Left top 2"},
        {"block_id": "mid_h", "page": 2, "raw_label": "paragraph_title", "role": "section_heading", "bbox": [372.0, 560.0, 828.0, 600.0], "text": "2. Results"},
        {"block_id": "r3", "page": 2, "raw_label": "text", "role": "body_paragraph", "bbox": [604.0, 640.0, 1120.0, 900.0], "text": "Right bot 1"},
        {"block_id": "l3", "page": 2, "raw_label": "text", "role": "body_paragraph", "bbox": [80.0, 645.0, 596.0, 905.0], "text": "Left bot 1"},
        {"block_id": "r4", "page": 2, "raw_label": "text", "role": "body_paragraph", "bbox": [604.0, 920.0, 1120.0, 1200.0], "text": "Right bot 2"},
        {"block_id": "l4", "page": 2, "raw_label": "text", "role": "body_paragraph", "bbox": [80.0, 925.0, 596.0, 1205.0], "text": "Left bot 2"},
        {"block_id": "pgno", "page": 2, "raw_label": "number", "role": "noise", "bbox": [576.0, 1510.0, 624.0, 1545.0], "text": "2"},
    ]

    ordered = order_page_blocks(blocks, page_width=pw, page_height=ph)
    ids = [b["block_id"] for b in ordered]
    assert ids == ["hdr", "l1", "l2", "r1", "r2", "mid_h", "l3", "l4", "r3", "r4", "pgno"]

    ordered_xy = xy_cut_plus_order(blocks, page_width=pw, page_height=ph)
    assert [b["block_id"] for b in ordered_xy] == ids


def test_macro_zones_four_state_ref_exit_and_pdf_toc_ref_anchor() -> None:
    """decode_macro_zones uses 4 states, cleanly exits REFERENCES -> BODY on post-ref sections, and TOC sets ref_anchor_page."""
    hints = sanitize_native_hints(
        [
            (1, "1. Introduction", 1),
            (1, "2. Methods", 3),
            (1, "References", 7),
            (1, "Acknowledgements", 9),
        ],
        {},
        {},
        total_pages=10,
    )
    assert hints.ref_anchor_page == 7
    assert all("references" not in title.lower() for _, title, _ in hints.toc_entries)

    blocks = [
        {"block_id": "p1_t", "page": 1, "raw_label": "doc_title", "role": "paper_title", "text": "Study Title"},
        {"block_id": "p1_a", "page": 1, "raw_label": "abstract", "role": "abstract_body", "text": "Abstract text."},
        {"block_id": "p3_h", "page": 3, "raw_label": "paragraph_title", "role": "section_heading", "text": "2. Methods"},
        {"block_id": "p3_b", "page": 3, "raw_label": "text", "role": "body_paragraph", "text": "Body prose."},
        {"block_id": "p7_rh", "page": 7, "raw_label": "paragraph_title", "role": "reference_heading", "text": "References"},
        {"block_id": "p7_r1", "page": 7, "raw_label": "reference_content", "role": "reference_item", "text": "[1] Doe J. 2023."},
        {"block_id": "p7_r2", "page": 7, "raw_label": "reference_content", "role": "reference_item", "text": "[2] Roe J. 2024."},
        {"block_id": "p8_r3", "page": 8, "raw_label": "reference_content", "role": "reference_item", "text": "[3] Lee K. 2024."},
        {"block_id": "p9_eth_h", "page": 9, "raw_label": "paragraph_title", "role": "section_heading", "text": "Ethics Approval"},
        {"block_id": "p9_eth_b", "page": 9, "raw_label": "text", "role": "body_paragraph", "text": "Approved by IRB."},
        {"block_id": "p9_ack_h", "page": 9, "raw_label": "paragraph_title", "role": "section_heading", "text": "Acknowledgements"},
        {"block_id": "p9_ack_b", "page": 9, "raw_label": "text", "role": "body_paragraph", "text": "We thank staff."},
        {"block_id": "p9_fnd_h", "page": 9, "raw_label": "paragraph_title", "role": "section_heading", "text": "Funding"},
        {"block_id": "p9_fnd_b", "page": 9, "raw_label": "text", "role": "body_paragraph", "text": "Grant XYZ-123."},
        {"block_id": "p10_app_h", "page": 10, "raw_label": "paragraph_title", "role": "section_heading", "text": "Appendix A"},
        {"block_id": "p10_app_b", "page": 10, "raw_label": "text", "role": "body_paragraph", "text": "Supplemental proof."},
    ]
    zones = decode_macro_zones(blocks, total_pages=10, ref_start_page=hints.ref_anchor_page)
    assert set(zones.values()) <= {"FRONTMATTER", "ABSTRACT", "BODY", "REFERENCES"}
    assert "BACKMATTER" not in zones.values()
    assert zones[(7, "p7_r1")] == "REFERENCES"
    assert zones[(8, "p8_r3")] == "REFERENCES"
    for post_key in (
        (9, "p9_eth_h"),
        (9, "p9_eth_b"),
        (9, "p9_ack_h"),
        (9, "p9_ack_b"),
        (9, "p9_fnd_h"),
        (9, "p9_fnd_b"),
        (10, "p10_app_h"),
        (10, "p10_app_b"),
    ):
        assert zones[post_key] == "BODY", f"Expected BODY exit for {post_key}, got {zones[post_key]}"


def test_manuscript_preproof_cover_p2_affiliation_and_margin_line_numbers() -> None:
    """Journal Pre-proof cover never steals paper_title, shifts p2/p3 zones, ignores p2 affiliations, and maps margin line numbers to noise."""
    raw_blocks = [
        {
            "block_id": "p1_banner",
            "page": 1,
            "page_width": 1000.0,
            "page_height": 1400.0,
            "raw_label": "doc_title",
            "bbox": [300.0, 20.0, 700.0, 55.0],
            "text": "Journal Pre-proof",
        },
        {
            "block_id": "p1_note",
            "page": 1,
            "page_width": 1000.0,
            "page_height": 1400.0,
            "raw_label": "text",
            "bbox": [100.0, 600.0, 900.0, 660.0],
            "text": "This is a PDF file of an unedited manuscript that has been accepted for publication.",
        },
        {
            "block_id": "p2_ln",
            "page": 2,
            "page_width": 1000.0,
            "page_height": 1400.0,
            "raw_label": "aside_text",
            "bbox": [30.0, 180.0, 110.0, 260.0],
            "text": "1\n2\n3",
        },
        {
            "block_id": "p2_title",
            "page": 2,
            "page_width": 1000.0,
            "page_height": 1400.0,
            "raw_label": "doc_title",
            "bbox": [140.0, 120.0, 880.0, 180.0],
            "text": "Multicenter Evaluation of Automated Segmentation",
        },
        {
            "block_id": "p2_aff",
            "page": 2,
            "page_width": 1000.0,
            "page_height": 1400.0,
            "raw_label": "text",
            "bbox": [140.0, 220.0, 880.0, 260.0],
            "text": "1. Department of Radiology, University Medical Center, Boston, MA, USA",
        },
        {
            "block_id": "p3_abs_h",
            "page": 3,
            "page_width": 1000.0,
            "page_height": 1400.0,
            "raw_label": "paragraph_title",
            "bbox": [140.0, 100.0, 320.0, 130.0],
            "text": "Abstract",
        },
        {
            "block_id": "p3_abs_b",
            "page": 3,
            "page_width": 1000.0,
            "page_height": 1400.0,
            "raw_label": "abstract",
            "bbox": [140.0, 145.0, 880.0, 320.0],
            "text": "We evaluated automated segmentation across 200 patients.",
        },
        {
            "block_id": "p4_intro",
            "page": 4,
            "page_width": 1000.0,
            "page_height": 1400.0,
            "raw_label": "paragraph_title",
            "bbox": [140.0, 100.0, 420.0, 130.0],
            "text": "1. Introduction",
        },
    ]

    seeded = assign_seed_roles(raw_blocks)
    by_id = {b["block_id"]: b for b in seeded}

    assert by_id["p1_banner"]["seed_role"] == "frontmatter_noise"
    assert by_id["p2_title"]["seed_role"] == "paper_title"
    assert by_id["p2_aff"]["seed_role"] != "reference_item"
    assert by_id["p2_aff"]["seed_role"] == "body_paragraph"
    assert by_id["p2_ln"]["seed_role"] == "noise"

    zones = decode_macro_zones(seeded, total_pages=4)
    assert zones[(2, "p2_title")] == "FRONTMATTER"
    assert zones[(3, "p3_abs_h")] == "ABSTRACT"
    assert zones[(3, "p3_abs_b")] == "ABSTRACT"
    assert zones[(4, "p4_intro")] == "BODY"


def test_uncaged_seam4_p2_portrait_pruned_dual_owner_resolved_and_render_defaults() -> None:
    """Seam 4 prunes small p2 portraits, dual fig+table asset ownership resolves cleanly, and figure_inner_text gets render_default=False."""

    class _StubSeam4Arbiter:
        mode = "hybrid"

        def get_blueprint(self) -> None:
            return None

        def prepare_document(self, _blocks: list[dict[str, Any]]) -> None:
            return None

        def record_shadow_event(self, _event: dict[str, Any]) -> None:
            return None

        def score_same_figure_batch(self, *_args: Any, **_kwargs: Any) -> None:
            return None

        def score_caption_match_batch(self, *_args: Any, **_kwargs: Any) -> None:
            return None

        def score_assets_real_figure_batch(
            self,
            _page: int,
            assets: list[dict[str, Any]],
            *_args: Any,
        ) -> list[float]:
            return [0.08 for _ in assets]

    # 1. Uncaged Seam 4 prunes page-2 small portrait (< 0.08 area) & demotes adjacent unnumbered caption
    p2_blocks = [
        {
            "block_id": "p2_portrait",
            "page": 2,
            "page_width": 1000.0,
            "page_height": 1400.0,
            "raw_label": "image",
            "role": "media_asset",
            "role_candidate": "media_asset",
            "bbox": [80.0, 900.0, 240.0, 1120.0],  # 160*220 / 1.4e6 = 0.0251 < 0.08
            "text": "",
        },
        {
            "block_id": "p2_bio",
            "page": 2,
            "page_width": 1000.0,
            "page_height": 1400.0,
            "raw_label": "text",
            "role": "figure_caption_candidate",
            "role_candidate": "figure_caption_candidate",
            "bbox": [260.0, 900.0, 900.0, 1080.0],
            "text": "Dr. Jane Smith received her PhD in biomedical engineering.",
        },
    ]
    stage = run_association_stage(p2_blocks, arbiter=_StubSeam4Arbiter())
    assert stage.figures["unmatched_assets"] == []
    assert p2_blocks[0]["render_default"] is False
    assert p2_blocks[0]["role"] in {"author_bio_asset", "noise"}
    assert p2_blocks[1]["role"] == "body_paragraph"

    # 2. Zero figure+table dual-owned asset conflicts
    fig_inv = {
        "matched_figures": [
            {
                "figure_id": "figure_001",
                "page": 5,
                "legend_page": 5,
                "legend_block_id": "p5_fcap",
                "matched_assets": [{"page": 5, "block_id": "p5_shared"}],
                "asset_block_ids": ["p5_shared"],
                "association_score": 0.9,
            }
        ],
        "unmatched_assets": [],
        "held_figures": [],
        "ambiguous_figures": [],
        "ledger_snapshot": {"asset_owners": {(5, "p5_shared"): "figure_001"}},
    }
    tbl_inv = {
        "tables": [
            {
                "table_id": "table_001",
                "page": 5,
                "asset_page": 5,
                "has_asset": True,
                "caption_block_id": "p5_tcap",
                "asset_block_id": "p5_shared",
                "segments": [{"page": 5, "asset_block_id": "p5_shared"}],
                "association_score": 0.5,
            }
        ],
        "held_tables": [],
        "ambiguous_tables": [],
        "ledger_snapshot": {"asset_owners": {(5, "p5_shared"): "table_001"}},
    }
    shared_blocks = [
        {"block_id": "p5_shared", "page": 5, "raw_label": "table", "role": "figure_asset", "text": ""},
        {"block_id": "p5_fcap", "page": 5, "raw_label": "text", "role": "figure_caption", "text": "Figure 1."},
        {"block_id": "p5_tcap", "page": 5, "raw_label": "text", "role": "table_caption", "text": "Table 1."},
    ]
    resolutions = resolve_media_asset_conflicts(fig_inv, tbl_inv, structured=shared_blocks)
    assert len(resolutions) == 1
    fig_assets = {
        (int(ma.get("page") or 5), str(ma["block_id"]))
        for mf in fig_inv["matched_figures"]
        for ma in (mf.get("matched_assets") or ())
    }
    tbl_assets = {
        (int(t.get("asset_page") or 5), str(t["asset_block_id"]))
        for t in tbl_inv["tables"]
        if t.get("asset_block_id")
    }
    assert not (fig_assets & tbl_assets), f"Dual ownership remained: {fig_assets & tbl_assets}"

    # 3. _sync_render_index_defaults sets render_default=False for figure_inner_text
    rows = [{"block_id": "b_inner", "role": "figure_inner_text", "render_default": True}]
    _sync_render_index_defaults(rows)
    assert rows[0]["render_default"] is False


def test_frontmatter_noise_never_leaks_into_abstract_span_or_markdown() -> None:
    """Demoted pre-abstract frontmatter_noise (seed_role=body_paragraph) must not enter abstract_span or fulltext.md."""
    blocks = [
        {
            "block_id": "p1_title",
            "page": 1,
            "raw_label": "doc_title",
            "seed_role": "paper_title",
            "role": "paper_title",
            "render_default": False,
            "text": "Sample Biomedical Paper",
        },
        {
            "block_id": "p1_aff",
            "page": 1,
            "raw_label": "text",
            "seed_role": "body_paragraph",
            "role": "frontmatter_noise",
            "render_default": False,
            "text": "1 Department of Bioengineering, Example University",
        },
        {
            "block_id": "p1_dates",
            "page": 1,
            "raw_label": "text",
            "seed_role": "body_paragraph",
            "role": "frontmatter_noise",
            "render_default": False,
            "text": "Received: 1 January 2024 / Accepted: 15 March 2024",
        },
        {
            "block_id": "p1_abs_h",
            "page": 1,
            "raw_label": "paragraph_title",
            "seed_role": "abstract_heading",
            "role": "abstract_heading",
            "render_default": True,
            "text": "Abstract",
        },
        {
            "block_id": "p1_abs_b",
            "page": 1,
            "raw_label": "abstract",
            "seed_role": "abstract_body",
            "role": "abstract_body",
            "render_default": True,
            "text": "Background: We studied automated segmentation.",
        },
    ]

    span = build_document_abstract_span(blocks)
    assert span["body_block_ids"] == ["p1_abs_b"]

    # Even if a caller passes a synthetic abstract_span containing frontmatter_noise, render_fulltext_markdown guards it
    out = render_fulltext_markdown(
        structured_blocks=blocks,
        document_structure={"abstract_span": {"heading_block_id": "p1_abs_h", "body_block_ids": ["p1_aff", "p1_dates", "p1_abs_b"]}},
        return_events=True,
    )
    emitted_ids = {ev["block_id"] for ev in out.emitted_block_events}
    assert "p1_aff" not in emitted_ids
    assert "p1_dates" not in emitted_ids
    assert "p1_abs_b" in emitted_ids
    assert "Department of Bioengineering" not in out.markdown
    assert "Received: 1 January 2024" not in out.markdown
