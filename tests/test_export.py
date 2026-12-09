"""Phase 4 tests for pure GFM export projection and index extraction (Principle A5)."""

from __future__ import annotations

import copy
from typing import Any

from paperforge_ocr.export import (
    RenderOutput,
    build_render_map,
    build_role_index,
    build_structure_tree,
    extract_frontmatter_candidates,
    render_figure_markdown,
    render_fulltext_markdown,
    render_table_markdown,
)
from paperforge_ocr.ir.layers import MarkdownExport


def _sample_blocks() -> list[dict[str, Any]]:
    return [
        {
            "page": 1,
            "block_id": "b1",
            "role": "paper_title",
            "text": "Diagnostic Accuracy of AI Triage in Chest Radiography",
            "render_default": True,
        },
        {
            "page": 1,
            "block_id": "b2",
            "role": "authors",
            "text": "Alice Smith, Bob Jones",
            "render_default": True,
        },
        {
            "page": 1,
            "block_id": "b3",
            "role": "abstract_heading",
            "text": "Abstract",
            "render_default": True,
        },
        {
            "page": 1,
            "block_id": "b4",
            "role": "abstract_body",
            "text": "Background: We evaluated model sensitivity across 500 radiographs.",
            "render_default": True,
        },
        {
            "page": 1,
            "block_id": "b5",
            "role": "section_heading",
            "text": "1. Introduction",
            "render_default": True,
        },
        {
            "page": 1,
            "block_id": "b6",
            "role": "body_paragraph",
            "text": "Thoracic imaging relies on standardized clinical benchmarks (α = 0.05).",
            "render_default": True,
        },
        {
            "page": 1,
            "block_id": "b7",
            "role": "figure_inner_text",
            "text": "SECRET_Y_AXIS_LABEL_SHOULD_NOT_LEAK",
            "_object_owner_id": "figure_001",
            "_object_owner_role": "inner_text",
            "_object_consumed": True,
            "render_default": False,
        },
        {
            "page": 1,
            "block_id": "b8",
            "role": "figure_caption",
            "text": "Figure 1. Study flowchart showing screening and inclusion.",
            "render_default": True,
        },
        {
            "page": 2,
            "block_id": "b9",
            "role": "subsection_heading",
            "text": "1.1 Cohort Selection",
            "render_default": True,
        },
        {
            "page": 2,
            "block_id": "b10",
            "role": "body_paragraph",
            "text": "Patients were enrolled consecutively.",
            "render_default": True,
        },
        {
            "page": 2,
            "block_id": "b11",
            "role": "table_caption",
            "text": "Table 1. Baseline patient characteristics.",
            "render_default": True,
        },
        {
            "page": 2,
            "block_id": "b12",
            "role": "table_html",
            "text": "<table><tr><th>Metric</th><th>Value</th></tr><tr><td>N</td><td>500</td></tr></table>",
            "_object_owner_id": "table_001",
            "_object_owner_role": "table_asset",
            "_object_consumed": True,
            "render_default": False,
        },
        {
            "page": 2,
            "block_id": "b13",
            "role": "reference_heading",
            "text": "References",
            "render_default": True,
        },
        {
            "page": 2,
            "block_id": "b14",
            "role": "reference_item",
            "text": "1. Doe J et al. Radiology. 2024;310(1):e230001.",
            "render_default": True,
        },
    ]


def _sample_inventories() -> tuple[dict[str, Any], dict[str, Any]]:
    fig_inv = {
        "matched_figures": [
            {
                "figure_id": "figure_001",
                "figure_number": 1,
                "page": 1,
                "legend_block_id": "b8",
                "legend_page": 1,
                "text": "Figure 1. Study flowchart showing screening and inclusion.",
                "matched_assets": [{"block_id": "fig_asset_1", "page": 1}],
                "has_asset": True,
                "crop_bbox": [0.1, 0.2, 0.9, 0.5],
            }
        ],
        "held_figures": [],
        "unresolved_clusters": [],
        "unmatched_legends": [],
        "unmatched_assets": [],
    }
    tbl_inv = {
        "tables": [
            {
                "table_id": "table_001",
                "table_number": 1,
                "formal_table_number": 1,
                "page": 2,
                "caption_block_id": "b11",
                "caption_page": 2,
                "caption_text": "Table 1. Baseline patient characteristics.",
                "asset_block_id": "b12",
                "has_asset": True,
                "assistive_text": "<table><tr><th>Metric</th><th>Value</th></tr><tr><td>N</td><td>500</td></tr></table>",
                "note_texts": ["Values are counts unless noted otherwise."],
            }
        ],
        "held_tables": [],
        "unmatched_captions": [],
        "unmatched_assets": [],
    }
    return fig_inv, tbl_inv


def test_render_fulltext_pure_gfm_and_zero_input_mutation() -> None:
    blocks = _sample_blocks()
    fig_inv, tbl_inv = _sample_inventories()
    meta = {
        "title": "Diagnostic Accuracy of AI Triage in Chest Radiography",
        "authors": "Alice Smith, Bob Jones",
        "journal": "Radiology AI",
        "year": "2025",
        "doi": "10.1148/ryai.20250001",
    }

    blocks_snap = copy.deepcopy(blocks)
    fig_snap = copy.deepcopy(fig_inv)
    tbl_snap = copy.deepcopy(tbl_inv)
    meta_snap = copy.deepcopy(meta)

    out = render_fulltext_markdown(
        structured_blocks=blocks,
        resolved_metadata=meta,
        figure_inventory=fig_inv,
        table_inventory=tbl_inv,
        page_count=2,
        return_events=True,
    )
    assert isinstance(out, RenderOutput)

    # Principle A5: pure projection NEVER mutates input blocks or inventories
    assert blocks == blocks_snap
    assert fig_inv == fig_snap
    assert tbl_inv == tbl_snap
    assert meta == meta_snap

    md = out.markdown
    # Zero Obsidian syntax anywhere in exported GFM
    for forbidden in ("![[", "[!NOTE]", "[!info]", "[!warning]"):
        assert forbidden not in md

    # Design Rule 3: inner_text belongs to cropped figure only, never body text
    assert "SECRET_Y_AXIS_LABEL_SHOULD_NOT_LEAK" not in md

    # Standard GFM landmarks
    assert "# Diagnostic Accuracy of AI Triage in Chest Radiography" in md
    assert "**Journal:** Radiology AI" in md
    assert "## Abstract" in md
    assert "## 1. Introduction" in md
    assert "### 1.1 Cohort Selection" in md
    assert "![Figure 1](assets/figures/figure_001.jpg)" in md
    assert "![Table 1](assets/tables/table_001.jpg)" in md
    assert "<!-- page 1 -->" in md
    assert "<!-- page 2 -->" in md

    # Conversion to frozen L5 MarkdownExport IR layer
    export_ir = out.to_markdown_export("doc_export_001")
    assert isinstance(export_ir, MarkdownExport)
    assert export_ir.doc_id == "doc_export_001"
    assert export_ir.markdown == md
    assert "assets/figures/figure_001.jpg" in export_ir.asset_refs
    assert "assets/tables/table_001.jpg" in export_ir.asset_refs

    rmap = build_render_map(
        out.heading_events,
        out.emitted_block_events,
        figure_refs=out.figure_refs,
        table_refs=out.table_refs,
    )
    assert [f["figure_id"] for f in rmap["figures"]] == ["figure_001"]
    assert [t["table_id"] for t in rmap["tables"]] == ["table_001"]


def test_single_object_renderers_and_indexes() -> None:
    fig_inv, tbl_inv = _sample_inventories()
    fig_md = render_figure_markdown(fig_inv["matched_figures"][0])
    assert "![Figure 1](assets/figures/figure_001.jpg)" in fig_md
    assert "![[" not in fig_md

    tbl_no_asset = dict(tbl_inv["tables"][0])
    tbl_no_asset["has_asset"] = False
    tbl_md = render_table_markdown(tbl_no_asset)
    assert "| Metric | Value |" in tbl_md
    assert "> Values are counts unless noted otherwise." in tbl_md

    blocks = _sample_blocks()
    meta = {"title": "Diagnostic Accuracy", "authors": "Alice Smith", "year": "2025"}
    role_index = build_role_index(blocks, meta, doc_id="doc_idx")
    assert len(role_index["body"]) == 6  # abstract_heading + abstract_body + 2 headings + 2 body_paragraph
    assert len(role_index["captions"]) == 1
    assert len(role_index["tables"]) == 1
    assert len(role_index["references"]) == 2
    assert any(m["role"] == "metadata_title" for m in role_index["metadata"])

    out = render_fulltext_markdown(
        structured_blocks=blocks,
        resolved_metadata=meta,
        figure_inventory=fig_inv,
        table_inventory=tbl_inv,
        page_count=2,
        return_events=True,
    )
    assert isinstance(out, RenderOutput)
    tree = build_structure_tree(out.heading_events, out.emitted_block_events, blocks, doc_id="doc_idx")
    assert tree["doc_id"] == "doc_idx"
    assert len(tree["nodes"]) == 2  # 1. Introduction (with nested 1.1), References
    assert len(tree["nodes"][0]["children"]) == 1

    fm = extract_frontmatter_candidates(blocks)
    assert fm["title"] == "Diagnostic Accuracy of AI Triage in Chest Radiography"
    assert fm["authors_text"] == "Alice Smith, Bob Jones"


def test_per_page_block_ids_do_not_collide_across_pages_in_consumed_lookup() -> None:
    """Regression: PaddleOCR per-page block IDs (1, 2, ...) on later figures/tables must not swallow page-1 headings/text."""
    blocks = [
        {"page": 1, "block_id": "13", "role": "section_heading", "text": "MATERIALS AND METHODS", "render_default": True},
        {"page": 1, "block_id": "14", "role": "body_paragraph", "text": "Reagents were obtained from Sigma.", "render_default": True},
        {"page": 1, "block_id": "15", "role": "subsection_heading", "text": "Cell Culture", "render_default": True},
        {"page": 1, "block_id": "16", "role": "body_paragraph", "text": "Normal human chondrocytes were plated.", "render_default": True},
        {"page": 3, "block_id": "13", "role": "figure_asset", "text": "", "_object_consumed": True, "render_default": False},
        {"page": 3, "block_id": "14", "role": "figure_caption", "text": "Figure 3. cGMP generation.", "render_default": True},
        {"page": 4, "block_id": "14", "role": "table_html", "text": "<table><tr><th>A</th><th>B</th></tr></table>", "_object_consumed": True, "render_default": False},
        {"page": 4, "block_id": "15", "role": "table_caption", "text": "Table 1. Summary.", "render_default": True},
    ]
    fig_inv = {
        "matched_figures": [
            {
                "figure_id": "figure_003",
                "figure_number": 3,
                "page": 3,
                "legend_block_id": "14",
                "legend_page": 3,
                "text": "Figure 3. cGMP generation.",
                "matched_assets": [{"block_id": "13", "page": 3}],
                "consumed_block_ids": ["13"],
            }
        ]
    }
    tbl_inv = {
        "tables": [
            {
                "table_id": "table_001",
                "table_number": 1,
                "formal_table_number": 1,
                "page": 4,
                "caption_block_id": "15",
                "asset_block_id": "14",
                "asset_page": 4,
                "consumed_block_ids": ["15", "14"],
                "has_asset": True,
                "assistive_text": "<table><tr><th>A</th><th>B</th></tr></table>",
            }
        ]
    }
    out = render_fulltext_markdown(
        structured_blocks=blocks,
        resolved_metadata={"title": "Test"},
        figure_inventory=fig_inv,
        table_inventory=tbl_inv,
        page_count=4,
        return_events=True,
    )
    assert isinstance(out, RenderOutput)
    assert "## MATERIALS AND METHODS" in out.markdown
    assert "Reagents were obtained from Sigma." in out.markdown
    tree = build_structure_tree(out.heading_events, out.emitted_block_events, blocks, doc_id="doc_collision")
    assert [n["title"] for n in tree["nodes"]] == ["MATERIALS AND METHODS"]
    assert [c["title"] for c in tree["nodes"][0]["children"]] == ["Cell Culture"]
