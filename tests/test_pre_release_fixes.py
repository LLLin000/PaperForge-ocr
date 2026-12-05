"""Targeted regression tests for the 6 pre-release hardening & host-agnostic CLI fixes."""

from __future__ import annotations

import builtins
import json
import sys
from pathlib import Path
from typing import Any

import pytest

from paperforge_ocr.association.figures.inventory import build_figure_inventory
from paperforge_ocr.association.figures.scoring import (
    extract_figure_marker,
    is_figure_continuation_caption,
    is_formal_legend,
)
from paperforge_ocr.association.tables import build_table_inventory
from paperforge_ocr.association.tables.scoring import (
    assign_deterministic_table_ids,
    extract_table_marker,
    format_table_id,
)
from paperforge_ocr.association.writeback import apply_object_writebacks
from paperforge_ocr.cli import build_parser
from paperforge_ocr.cli import main as cli_main
from paperforge_ocr.evidence.blueprint import RE_BODY_VERB_AFTER_FIG
from paperforge_ocr.export.indexes import build_structure_tree
from paperforge_ocr.export.markdown import render_table_markdown
from paperforge_ocr.materialization.math_text import (
    normalize_display_math,
    normalize_inline_math_delimiters,
    normalize_math_prose_boundaries,
    normalize_ocr_math_text,
)
from paperforge_ocr.materialization.objects import render_table_object_markdown
from paperforge_ocr.providers.paddleocr import PaddleOCRTransport, _UrllibSession
from paperforge_ocr.quality.audit import audit_bundle_consistency
from paperforge_ocr.quality.readiness import load_readiness_policy
from paperforge_ocr.runtime import EngineOptions, parse_document
from paperforge_ocr.storage import DocumentBundle


def _block_pymupdf(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "fitz", None)
    monkeypatch.setitem(sys.modules, "pymupdf", None)


# ---------------------------------------------------------------------------
# 1. Deterministic table_id, numerical ordering, writeback & skipped no-asset
# ---------------------------------------------------------------------------


def test_table_marker_and_deterministic_id_ordering_and_writeback() -> None:
    assert extract_table_marker("Table 3. Results.") == {"namespace": "main", "number": 3, "alpha_prefix": None}
    assert extract_table_marker("Supplementary Table S2. Cohort.") == {
        "namespace": "supplementary",
        "number": 2,
        "alpha_prefix": None,
    }
    assert extract_table_marker("Extended Data Table 4. Overview.") == {
        "namespace": "extended_data",
        "number": 4,
        "alpha_prefix": None,
    }
    assert extract_table_marker("Table A1. Appendix values.") == {
        "namespace": "appendix",
        "number": 1,
        "alpha_prefix": "A",
    }
    assert format_table_id("main", 7) == "table_007"
    assert format_table_id("supplementary", 2) == "table_s002"
    assert format_table_id("extended_data", 4) == "table_ed004"
    assert format_table_id("appendix", 1, "A") == "table_a001"

    # Out-of-order formal table numbers [6, 2, 9, 1, 3] + unmatched duplicate of Table 3
    raw_tables = [
        {"page": 4, "caption_block_id": "c6", "caption_text": "Table 6.", "formal_table_number": 6, "has_asset": True},
        {"page": 2, "caption_block_id": "c2", "caption_text": "Table 2.", "formal_table_number": 2, "has_asset": True},
        {"page": 7, "caption_block_id": "c9", "caption_text": "Table 9.", "formal_table_number": 9, "has_asset": True},
        {"page": 1, "caption_block_id": "c1", "caption_text": "Table 1.", "formal_table_number": 1, "has_asset": True},
        {"page": 8, "caption_block_id": "c3_dup", "caption_text": "Table 3.", "formal_table_number": 3, "has_asset": False},
        {"page": 3, "caption_block_id": "c3", "caption_text": "Table 3.", "formal_table_number": 3, "has_asset": True},
    ]
    ordered = assign_deterministic_table_ids(raw_tables, sort_tables=True)
    assert [t["formal_table_number"] for t in ordered] == [1, 2, 3, 3, 6, 9]
    matched_by_num = {t["formal_table_number"]: t["table_id"] for t in ordered if t["has_asset"]}
    assert matched_by_num == {1: "table_001", 2: "table_002", 3: "table_003", 6: "table_006", 9: "table_009"}
    dup_entry = next(t for t in ordered if not t["has_asset"])
    assert dup_entry["table_id"] != "table_003"
    assert dup_entry["table_id"].startswith("table_003_")

    # End-to-end table inventory + writeback non-empty _object_owner_id on asset & caption
    blocks: list[dict[str, Any]] = [
        {
            "block_id": "t2_cap",
            "page": 2,
            "page_width": 1200.0,
            "page_height": 1600.0,
            "raw_label": "table_title",
            "role": "table_caption",
            "bbox": [100.0, 120.0, 1100.0, 165.0],
            "text": "Table 2. Second table encountered first in weird order.",
        },
        {
            "block_id": "t2_html",
            "page": 2,
            "page_width": 1200.0,
            "page_height": 1600.0,
            "raw_label": "table",
            "role": "table_html",
            "bbox": [100.0, 175.0, 1100.0, 420.0],
            "text": "<table><tr><td>B</td></tr></table>",
        },
        {
            "block_id": "t1_cap",
            "page": 1,
            "page_width": 1200.0,
            "page_height": 1600.0,
            "raw_label": "table_title",
            "role": "table_caption",
            "bbox": [100.0, 120.0, 1100.0, 165.0],
            "text": "Table 1. First table.",
        },
        {
            "block_id": "t1_html",
            "page": 1,
            "page_width": 1200.0,
            "page_height": 1600.0,
            "raw_label": "table",
            "role": "table_html",
            "bbox": [100.0, 175.0, 1100.0, 420.0],
            "text": "<table><tr><td>A</td></tr></table>",
        },
    ]
    tbl_inv = build_table_inventory(blocks)
    assert [t["table_id"] for t in tbl_inv["tables"]] == ["table_001", "table_002"]
    apply_object_writebacks(
        structured_blocks=blocks,
        figure_inventory={"matched_figures": [], "held_figures": [], "unresolved_clusters": []},
        table_inventory=tbl_inv,
    )
    by_id = {b["block_id"]: b for b in blocks}
    assert by_id["t1_html"]["_object_owner_id"] == "table_001"
    assert by_id["t1_cap"]["_object_owner_id"] == "table_001"
    assert by_id["t2_html"]["_object_owner_id"] == "table_002"
    assert by_id["t2_cap"]["_object_owner_id"] == "table_002"


def test_source_asset_unavailable_table_skipped_cleanly_in_pipeline(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _block_pymupdf(monkeypatch)
    # Multi-table legend caption with NO table asset block -> no standalone table_*.md & audit passes
    payload = {
        "blocks": [
            {
                "page": 1,
                "page_width": 1200,
                "page_height": 1600,
                "block_id": "b1",
                "raw_label": "doc_title",
                "text": "Clinical Study Title",
                "bbox": [100, 60, 1100, 130],
            },
            {
                "page": 1,
                "page_width": 1200,
                "page_height": 1600,
                "block_id": "b2",
                "raw_label": "paragraph_title",
                "text": "1. Results",
                "bbox": [100, 160, 600, 200],
            },
            {
                "page": 1,
                "page_width": 1200,
                "page_height": 1600,
                "block_id": "b3",
                "raw_label": "text",
                "text": "All cohorts completed follow-up without adverse events.",
                "bbox": [100, 210, 1100, 280],
            },
            {
                "page": 2,
                "page_width": 1200,
                "page_height": 1600,
                "block_id": "b4",
                "raw_label": "table_title",
                "text": "Table 1. Summary legend without embedded HTML table.",
                "bbox": [100, 120, 1100, 180],
            },
        ]
    }
    bundle_dir = tmp_path / "no_asset_tbl_bundle"
    res = parse_document(
        payload,
        bundle_dir,
        doc_id="NO_ASSET_TBL",
        options=EngineOptions(pdf_backend="pdfium", materialize_assets=True),
    )
    assert res.consistency.passed is True, res.consistency.errors
    assert not list((DocumentBundle(bundle_dir).exports_dir / "tables").glob("*.md"))


# ---------------------------------------------------------------------------
# 2. build_structure_tree sec:opening matches pre_body_events[0]
# ---------------------------------------------------------------------------


def test_build_structure_tree_sec_opening_matches_first_pre_body_event() -> None:
    blocks = [
        {"page": 4, "block_id": "p4_b4", "role": "body_paragraph", "text": "Hoisted pre-body paragraph on page 4."},
        {"page": 1, "block_id": "p1_b2", "role": "body_paragraph", "text": "Pre-body paragraph on page 1."},
        {"page": 2, "block_id": "p2_b1", "role": "section_heading", "text": "1. Introduction"},
        {"page": 2, "block_id": "p2_b2", "role": "body_paragraph", "text": "Body text under Introduction."},
    ]
    heading_events = [
        {
            "emitted_order": 2,
            "page": 2,
            "block_id": "p2_b1",
            "markdown_level": 2,
            "title": "1. Introduction",
        }
    ]
    emitted_events = [
        {"emitted_order": 0, "page": 4, "block_id": "p4_b4", "role": "body_paragraph", "emitted_as": "paragraph"},
        {"emitted_order": 1, "page": 1, "block_id": "p1_b2", "role": "body_paragraph", "emitted_as": "paragraph"},
        {"emitted_order": 2, "page": 2, "block_id": "p2_b1", "role": "section_heading", "emitted_as": "heading"},
        {"emitted_order": 3, "page": 2, "block_id": "p2_b2", "role": "body_paragraph", "emitted_as": "paragraph"},
    ]
    tree = build_structure_tree(heading_events, emitted_events, blocks, doc_id="PREPROOF_DOC")
    opening = tree["nodes"][0]
    assert opening["node_id"] == "sec:opening"
    assert opening["page"] == 4
    assert opening["block_id"] == "p4_b4"
    assert opening["page_span"] == [1, 4]
    assert f"p{opening['page']}:{opening['block_id']}" in opening["own_block_ids"]
    assert "p1:p4_b4" not in opening["own_block_ids"]


# ---------------------------------------------------------------------------
# 3. Panel labels adjacent to tables + truly orphan panel label demotion
# ---------------------------------------------------------------------------


def test_panel_labels_adjacent_to_table_claimed_and_orphan_demoted_without_audit_failure() -> None:
    blocks: list[dict[str, Any]] = [
        {
            "block_id": "fig_asset",
            "page": 1,
            "page_width": 1200.0,
            "page_height": 1600.0,
            "raw_label": "image",
            "role": "figure_asset",
            "bbox": [100.0, 120.0, 500.0, 400.0],
            "text": "",
        },
        {
            "block_id": "fig_cap",
            "page": 1,
            "page_width": 1200.0,
            "page_height": 1600.0,
            "raw_label": "figure_title",
            "role": "figure_caption",
            "bbox": [100.0, 410.0, 500.0, 460.0],
            "text": "Figure 1. Sample plot.",
        },
        {
            "block_id": "tbl_cap",
            "page": 1,
            "page_width": 1200.0,
            "page_height": 1600.0,
            "raw_label": "table_title",
            "role": "table_caption",
            "bbox": [100.0, 600.0, 1100.0, 645.0],
            "text": "Table 1. Forest plot summary table.",
        },
        {
            "block_id": "tbl_html",
            "page": 1,
            "page_width": 1200.0,
            "page_height": 1600.0,
            "raw_label": "table",
            "role": "table_html",
            "bbox": [100.0, 655.0, 1100.0, 950.0],
            "text": "<table><tr><th>Studies</th><th>Estimate</th></tr></table>",
        },
        {
            "block_id": "tbl_panel_a",
            "page": 1,
            "page_width": 1200.0,
            "page_height": 1600.0,
            "raw_label": "text",
            "seed_role": "figure_inner_text",
            "role": "figure_inner_text",
            "bbox": [45.0, 660.0, 85.0, 690.0],
            "text": "(A)",
        },
        {
            "block_id": "orphan_panel_b",
            "page": 1,
            "page_width": 1200.0,
            "page_height": 1600.0,
            "raw_label": "text",
            "seed_role": "figure_inner_text",
            "role": "figure_inner_text",
            "bbox": [1050.0, 1300.0, 1085.0, 1330.0],
            "text": "B)",
        },
    ]
    fig_inv = {
        "matched_figures": [
            {
                "figure_id": "figure_001",
                "figure_number": 1,
                "page": 1,
                "legend_block_id": "fig_cap",
                "legend_page": 1,
                "text": "Figure 1. Sample plot.",
                "matched_assets": [{"block_id": "fig_asset", "page": 1, "bbox": [100.0, 120.0, 500.0, 400.0]}],
                "has_asset": True,
                "crop_bbox": [100.0, 120.0, 500.0, 400.0],
            }
        ],
        "held_figures": [],
        "unresolved_clusters": [],
    }
    tbl_inv = {
        "tables": [
            {
                "table_id": "table_001",
                "page": 1,
                "asset_page": 1,
                "caption_block_id": "tbl_cap",
                "caption_text": "Table 1. Forest plot summary table.",
                "asset_block_id": "tbl_html",
                "asset_bbox": [100.0, 655.0, 1100.0, 950.0],
                "has_asset": True,
                "assistive_text": "<table><tr><th>Studies</th><th>Estimate</th></tr></table>",
            }
        ]
    }
    apply_object_writebacks(
        structured_blocks=blocks,
        figure_inventory=fig_inv,
        table_inventory=tbl_inv,
    )
    by_id = {b["block_id"]: b for b in blocks}

    # Panel label adjacent to matched table -> claimed onto table_001
    assert by_id["tbl_panel_a"]["_object_owner_family"] == "table"
    assert by_id["tbl_panel_a"]["_object_owner_id"] == "table_001"
    assert by_id["tbl_panel_a"]["_object_owner_role"] == "panel_label"
    assert by_id["tbl_panel_a"]["_object_consumed"] is True

    # Truly orphan unclaimable seed panel label -> cleanly demoted to noise
    assert by_id["orphan_panel_b"]["role"] == "noise"
    assert by_id["orphan_panel_b"]["_object_consumed"] is False
    assert by_id["orphan_panel_b"]["_demoted_reason"] == "unclaimed_panel_label"

    report = audit_bundle_consistency(
        doc_id="T",
        structured_blocks=blocks,
        figure_inventory=fig_inv,
        table_inventory=tbl_inv,
        render_map={"blocks": []},
        provenance=None,
    )
    assert report.passed is True, report.errors

    # Genuine non-panel unowned figure_inner_text MUST still fail strict audit
    blocks.append(
        {
            "block_id": "real_inner_leak",
            "page": 1,
            "page_width": 1200.0,
            "page_height": 1600.0,
            "raw_label": "text",
            "role": "figure_inner_text",
            "bbox": [900.0, 1250.0, 1080.0, 1290.0],
            "text": "Survival probability (%)",
        }
    )
    strict_report = audit_bundle_consistency(
        doc_id="T",
        structured_blocks=blocks,
        figure_inventory=fig_inv,
        table_inventory=tbl_inv,
        render_map={"blocks": []},
        provenance=None,
    )
    assert strict_report.passed is False
    assert any("unowned_inner_text" in err for err in strict_report.errors)


def test_plural_figs_prefix_parses_main_not_supplementary() -> None:
    plural_marker = extract_figure_marker("Figs. 2-A through 2-D show preoperative and postoperative views.")
    assert plural_marker["number"] == 2
    assert plural_marker["namespace"] == "main"
    assert plural_marker["prefix"] is None
    assert plural_marker["has_s"] is False

    supp_marker = extract_figure_marker("Fig. S2. Supplementary sensitivity analysis.")
    assert supp_marker["number"] == 2
    assert supp_marker["namespace"] == "supplementary"
    assert supp_marker["prefix"] == "S"
    assert supp_marker["has_s"] is True

    blocks: list[dict[str, Any]] = [
        {
            "block_id": "f2_img",
            "page": 4,
            "page_width": 1200.0,
            "page_height": 1600.0,
            "raw_label": "image",
            "role": "figure_asset",
            "bbox": [100.0, 120.0, 900.0, 520.0],
            "text": "",
        },
        {
            "block_id": "f2_cap",
            "page": 4,
            "page_width": 1200.0,
            "page_height": 1600.0,
            "raw_label": "figure_title",
            "role": "figure_caption",
            "bbox": [100.0, 530.0, 900.0, 590.0],
            "text": "Figs. 2-A through 2-D. Sequential clinical radiographs.",
        },
        {
            "block_id": "fs2_img",
            "page": 6,
            "page_width": 1200.0,
            "page_height": 1600.0,
            "raw_label": "image",
            "role": "figure_asset",
            "bbox": [100.0, 120.0, 900.0, 520.0],
            "text": "",
        },
        {
            "block_id": "fs2_cap",
            "page": 6,
            "page_width": 1200.0,
            "page_height": 1600.0,
            "raw_label": "figure_title",
            "role": "figure_caption",
            "bbox": [100.0, 530.0, 900.0, 590.0],
            "text": "Fig. S2. Supplementary sensitivity analysis.",
        },
    ]
    inv = build_figure_inventory(blocks)
    by_cap = {f["legend_block_id"]: f for f in inv["matched_figures"]}
    assert by_cap["f2_cap"]["figure_number"] == 2
    assert by_cap["f2_cap"]["figure_namespace"] == "main"
    assert by_cap["f2_cap"]["figure_id"] == "figure_002"
    assert by_cap["fs2_cap"]["figure_number"] == 2
    assert by_cap["fs2_cap"]["figure_namespace"] == "supplementary"
    assert by_cap["fs2_cap"]["figure_id"] == "figure_s002"


# ---------------------------------------------------------------------------
# 4. Figure 7. Cont. continuation & lowercase Figure 4a/4b vs inline prose
# ---------------------------------------------------------------------------


def test_figure_cont_without_parens_and_lowercase_subfigures_vs_inline_prose() -> None:
    assert is_figure_continuation_caption("Figure 7. Cont.") is True
    assert is_figure_continuation_caption("Fig. 7 Cont.") is True
    assert is_figure_continuation_caption("Control group characteristics.") is False
    assert is_figure_continuation_caption("Content validity score.") is False

    m4a = extract_figure_marker("Figure 4a: Two-year MRI of shoulder.")
    m4b = extract_figure_marker("Figure 4b: Postoperative radiograph.")
    assert m4a["number"] == 4 and m4a["figure_label"] == "4a"
    assert m4b["number"] == 4 and m4b["figure_label"] == "4b"

    # Inline prose references must be rejected by both is_formal_legend & RE_BODY_VERB_AFTER_FIG
    for prose in (
        "Figure 3a,b show the complex viscosity as a function of frequency.",
        "Figure 4a shows postoperative tendon continuity.",
        "Fig. 2a-c illustrate comparative outcomes.",
    ):
        assert is_formal_legend(prose) is False, prose
        assert RE_BODY_VERB_AFTER_FIG.match(prose) is not None, prose

    blocks = [
        {
            "block_id": "f4a_img",
            "page": 1,
            "page_width": 1200.0,
            "page_height": 1600.0,
            "raw_label": "image",
            "role": "figure_asset",
            "bbox": [100.0, 120.0, 500.0, 420.0],
            "text": "",
        },
        {
            "block_id": "f4a_cap",
            "page": 1,
            "page_width": 1200.0,
            "page_height": 1600.0,
            "raw_label": "figure_title",
            "role": "figure_caption",
            "bbox": [100.0, 430.0, 500.0, 480.0],
            "text": "Figure 4a: Two-year MRI findings.",
        },
        {
            "block_id": "f4b_img",
            "page": 1,
            "page_width": 1200.0,
            "page_height": 1600.0,
            "raw_label": "image",
            "role": "figure_asset",
            "bbox": [600.0, 120.0, 1050.0, 420.0],
            "text": "",
        },
        {
            "block_id": "f4b_cap",
            "page": 1,
            "page_width": 1200.0,
            "page_height": 1600.0,
            "raw_label": "figure_title",
            "role": "figure_caption",
            "bbox": [600.0, 430.0, 1050.0, 480.0],
            "text": "Figure 4b: Three-year follow-up MRI.",
        },
    ]
    fig_inv = build_figure_inventory(blocks)
    fig_ids = sorted(f["figure_id"] for f in fig_inv["matched_figures"])
    assert fig_ids == ["figure_004a", "figure_004b"]


# ---------------------------------------------------------------------------
# 5. Math delimiter normalization (no accidental $$ while keeping real $$...$$)
# ---------------------------------------------------------------------------


def test_math_text_delimiter_fixes_preserve_display_math_and_currency() -> None:
    # Adjacent inline spans must split rather than collapsing into $$
    fixed_adj = normalize_ocr_math_text(r"($386 \pm 160$$\mu$m)")
    assert "$$" not in fixed_adj
    assert r"$386 \pm 160$ $\mu$m" in fixed_adj

    # Interior spaces trimmed cleanly
    assert normalize_inline_math_delimiters("$ ^{3} $H") == "$^{3}$H"
    assert normalize_ocr_math_text("The $ ^{3} $H NMR spectrum") == "The $^{3}$H NMR spectrum"

    # Genuine $$...$$ display math stays intact
    disp = normalize_ocr_math_text("$$\n  E = mc^2  \n$$")
    assert disp == "$$E = mc^2$$"
    assert normalize_display_math("$$  \\alpha + \\beta  $$") == "$$\\alpha + \\beta$$"

    # Currency spans must not be treated as inline math delimiters
    currency = "Costs were $10 and $20 per sample."
    assert normalize_math_prose_boundaries(currency) == currency
    assert normalize_ocr_math_text(currency) == currency

    # HTML table cells emitted through markdown / table object renderers normalize math too
    tbl_payload = {
        "table_id": "table_001",
        "formal_table_number": 1,
        "page": 1,
        "caption": "Table 1. Defect volumes.",
        "html_content": "<table><tr><th>Model</th><th>Volume</th></tr><tr><td>Rat</td><td>2.17 mm $ ^{3} $</td></tr></table>",
        "assistive_text": "<table><tr><th>Model</th><th>Volume</th></tr><tr><td>Rat</td><td>2.17 mm $ ^{3} $</td></tr></table>",
    }
    tbl_md = render_table_markdown(tbl_payload)
    assert "2.17 mm $^{3}$" in tbl_md
    assert "$ ^{3} $" not in tbl_md
    obj_md = render_table_object_markdown(tbl_payload)
    assert "2.17 mm $^{3}$" in obj_md
    assert "$ ^{3} $" not in obj_md


# ---------------------------------------------------------------------------
# 6. Consistent CLI --output/-o flags & optional dependency fallbacks
# ---------------------------------------------------------------------------


def test_cli_consistent_output_flags_and_optional_dep_fallbacks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    parser = build_parser()
    p_args = parser.parse_args(["parse", "in.json", "--output", str(tmp_path / "b1")])
    assert p_args.bundle == str(tmp_path / "b1")
    p_args_short = parser.parse_args(["parse", "in.json", "-o", str(tmp_path / "b2")])
    assert p_args_short.bundle == str(tmp_path / "b2")

    s_args = parser.parse_args(["schema", "-o", str(tmp_path / "schema.json")])
    assert s_args.out == str(tmp_path / "schema.json")
    assert cli_main(["schema", "--output", str(tmp_path / "schema_cli.json")]) == 0
    schema_data = json.loads((tmp_path / "schema_cli.json").read_text(encoding="utf-8"))
    assert "BBox" in schema_data and "DecisionRecord" in schema_data

    e_args = parser.parse_args(["export", "bundle_dir", "-o", str(tmp_path / "out_exp"), "--format", "obsidian"])
    assert e_args.output == str(tmp_path / "out_exp")
    assert e_args.format == "obsidian"

    # Simulate missing `requests` and `yaml`
    real_import = builtins.__import__

    def _no_opt_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "requests" or name.startswith("requests."):
            raise ImportError("simulated missing requests")
        if name == "yaml" or name.startswith("yaml."):
            raise ImportError("simulated missing yaml")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _no_opt_import)

    transport = PaddleOCRTransport("dummy-token")
    sess = transport._get_session()
    assert isinstance(sess, _UrllibSession)

    json_pol = tmp_path / "policy.json"
    json_pol.write_text(json.dumps({"thresholds": {"min_pages": 1}}), encoding="utf-8")
    loaded = load_readiness_policy(policy_path=json_pol)
    assert loaded["thresholds"]["min_pages"] == 1

    yaml_pol = tmp_path / "policy.yaml"
    yaml_pol.write_text("thresholds:\n  min_pages: 1\n", encoding="utf-8")
    with pytest.raises(ImportError, match=r"paperforge-ocr\[yaml\]"):
        load_readiness_policy(policy_path=yaml_pol)
