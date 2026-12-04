"""Phase 4 tests for quality telemetry, readiness, feedback, and IR consistency audit."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from paperforge_ocr.ir.layers import HealthSummary
from paperforge_ocr.quality import (
    DEFAULT_READINESS_POLICY,
    append_mark,
    audit_bundle_consistency,
    build_ocr_health,
    build_quality_indicators,
    consistency_report_to_dict,
    evaluate_readiness,
    load_readiness_policy,
    read_feedback,
    resolve_human_validation,
    to_health_summary,
)


def _clean_blocks() -> list[dict[str, Any]]:
    blocks: list[dict[str, Any]] = [
        {"page": 1, "block_id": "b1", "role": "abstract_heading", "text": "Abstract", "span_metadata": {"font": 12}},
        {"page": 1, "block_id": "b2", "role": "abstract_body", "text": "Short abstract summary.", "span_metadata": {"font": 10}},
        {"page": 1, "block_id": "b3", "role": "section_heading", "text": "1. Intro", "span_metadata": {"font": 12}},
        {"page": 1, "block_id": "b4", "role": "body_paragraph", "text": "Intro body one.", "span_metadata": {"font": 10}},
        {"page": 2, "block_id": "b5", "role": "body_paragraph", "text": "Methods body two.", "span_metadata": {"font": 10}},
        {"page": 2, "block_id": "b6", "role": "body_paragraph", "text": "Methods body three.", "span_metadata": {"font": 10}},
        {"page": 3, "block_id": "b7", "role": "section_heading", "text": "2. Results", "span_metadata": {"font": 12}},
        {"page": 3, "block_id": "b8", "role": "body_paragraph", "text": "Results body four.", "span_metadata": {"font": 10}},
        {"page": 3, "block_id": "b9", "role": "body_paragraph", "text": "Results body five.", "span_metadata": {"font": 10}},
        {"page": 4, "block_id": "b10", "role": "reference_heading", "text": "References", "span_metadata": {"font": 12}},
        {"page": 4, "block_id": "b11", "role": "reference_item", "text": "1. Author et al. 2024.", "span_metadata": {"font": 9}},
        {
            "page": 2,
            "block_id": "b_inner",
            "role": "figure_inner_text",
            "text": "Axis label",
            "bbox": [200, 300, 300, 350],
            "_object_owner_id": "figure_001",
            "_object_owner_role": "inner_text",
            "_object_consumed": True,
            "span_metadata": {"font": 8},
        },
        {
            "page": 2,
            "block_id": "b_fig_asset",
            "role": "media_asset",
            "text": "",
            "bbox": [200, 200, 800, 500],
            "_object_owner_id": "figure_001",
            "_object_owner_role": "figure_asset",
            "_object_consumed": True,
            "span_metadata": {"font": 8},
        },
    ]
    return blocks


def _clean_inventories() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    fig_inv = {
        "matched_figures": [
            {
                "figure_id": "figure_001",
                "figure_number": 1,
                "page": 2,
                "legend_block_id": "b5",
                "crop_bbox": [150, 150, 850, 550],
                "matched_assets": [{"block_id": "b_fig_asset", "page": 2}],
                "associated_text_block_ids": ["b_inner"],
            }
        ],
        "held_figures": [],
        "unresolved_clusters": [],
        "unmatched_legends": [],
        "unmatched_assets": [],
        "ledger_snapshot": {"asset_owners": {"p2:b_fig_asset": "figure_001"}, "conflict_count": 0},
    }
    tbl_inv = {
        "tables": [],
        "held_tables": [],
        "unmatched_captions": [],
        "unmatched_assets": [],
        "ledger_snapshot": {"asset_owners": {}, "conflict_count": 0},
    }
    rmap = {
        "emitted_blocks": [
            {"page": 1, "block_id": "b4"},
            {"page": 2, "block_id": "b5"},
        ],
        "figures": [{"figure_id": "figure_001"}],
        "tables": [],
    }
    prov = {
        "objects": [
            {
                "kind": "figure",
                "object_id": "figure_001",
                "status": "materialized",
                "pdf_input": "available",
            }
        ]
    }
    return fig_inv, tbl_inv, rmap, prov


def test_health_and_explicit_degradations() -> None:
    blocks = _clean_blocks()
    fig_inv, tbl_inv, _, _ = _clean_inventories()

    health = build_ocr_health(
        page_count=4,
        raw_blocks_count=len(blocks),
        structured_blocks=blocks,
        figure_inventory=fig_inv,
        table_inventory=tbl_inv,
        rendered_markdown="Short abstract summary.\nIntro body one.\n",
        arbiter_identity={"arbiter_mode": "hybrid", "arbiter_fallback_reason": "none"},
        requested_arbiter_mode="hybrid",
        has_pdf=True,
        doc_id="doc_health_1",
    )
    assert health["overall"] == "green"
    assert health["degraded_mode_active"] is False
    summary = to_health_summary(health, doc_id="doc_health_1")
    assert isinstance(summary, HealthSummary)
    assert summary.overall_status == "green"
    assert summary.degradations == ()

    # Explicit degradation check (Principle A6): silent fallback forbidden
    low_span_blocks = [{k: v for k, v in b.items() if k != "span_metadata"} for b in blocks]
    degraded = build_ocr_health(
        page_count=4,
        raw_blocks_count=len(low_span_blocks),
        structured_blocks=low_span_blocks,
        figure_inventory=fig_inv,
        table_inventory=tbl_inv,
        arbiter_identity={
            "arbiter_mode": "geom_only",
            "arbiter_backend": "numpy_geom",
            "arbiter_fallback_reason": "onnx_missing",
        },
        requested_arbiter_mode="hybrid",
        has_pdf=True,
        doc_id="doc_health_2",
    )
    assert degraded["degraded_mode_active"] is True
    assert "arbiter_vision_degraded:numpy_geom" in degraded["degradations"]
    assert "weak_span_coverage" in degraded["degradations"]


def test_readiness_indicators_and_policy_gates() -> None:
    blocks = _clean_blocks()
    fig_inv, tbl_inv, _, _ = _clean_inventories()
    health = build_ocr_health(
        page_count=4,
        raw_blocks_count=len(blocks),
        structured_blocks=blocks,
        figure_inventory=fig_inv,
        table_inventory=tbl_inv,
        has_pdf=True,
        doc_id="doc_ready",
    )
    base = build_quality_indicators(
        health=health,
        figure_inventory=fig_inv,
        table_inventory=tbl_inv,
        structured_blocks=blocks,
        resolved_metadata={"title": "Test Title", "authors": "A. Smith"},
        run_integrity={"output_fulltext_chars": 5000},
    )
    assert set(base["quality_indicators"]) == {
        "rendered_text_integrity",
        "body_reference_structure",
        "figure_table_integrity",
        "metadata_frontmatter_quality",
        "confidence_and_fallbacks",
        "abstract_structure",
    }
    policy = load_readiness_policy({"weights": {"reading": 0.4}})
    assert policy["schema_version"] == DEFAULT_READINESS_POLICY["schema_version"]

    ready = evaluate_readiness(base)
    assert ready["user_readiness"]["status"] == "green"
    assert ready["user_readiness"]["hard_red_triggers"] == []
    assert ready["recommended_use"]["reading"]["status"] == "ok"

    # Hard-red rule should trigger when output_fulltext_chars < 2000
    short_base = build_quality_indicators(
        health=health,
        figure_inventory=fig_inv,
        table_inventory=tbl_inv,
        structured_blocks=blocks,
        run_integrity={"output_fulltext_chars": 150},
    )
    short_ready = evaluate_readiness(short_base)
    assert short_ready["user_readiness"]["status"] == "red"
    assert "fulltext_too_short" in short_ready["user_readiness"]["hard_red_triggers"]


def test_feedback_sidecar_hash_binding(tmp_path: Path) -> None:
    fb_path = tmp_path / "quality" / "feedback.json"
    assert read_feedback(fb_path) is None
    assert resolve_human_validation(None, "hash_v1")["status"] == "unreviewed"

    append_mark(
        fb_path,
        {"overall": "correct", "reviewer": "tester"},
        current_result_hash="hash_v1",
        current_fulltext_hash="ft_v1",
        doc_id="doc_fb",
    )
    fb = read_feedback(fb_path)
    assert fb is not None
    assert resolve_human_validation(fb, "hash_v1")["status"] == "confirmed"
    assert resolve_human_validation(fb, "hash_v2")["status"] == "stale"

    append_mark(
        fb_path,
        {"overall": "incorrect", "note": "missing table"},
        current_result_hash="hash_v2",
        current_fulltext_hash="ft_v2",
        doc_id="doc_fb",
    )
    fb2 = read_feedback(fb_path)
    assert resolve_human_validation(fb2, "hash_v2")["status"] == "disputed"


def test_audit_bundle_consistency_passes_and_catches_injected_anomalies() -> None:
    blocks = _clean_blocks()
    fig_inv, tbl_inv, rmap, prov = _clean_inventories()

    clean_report = audit_bundle_consistency(
        doc_id="doc_audit",
        structured_blocks=blocks,
        figure_inventory=fig_inv,
        table_inventory=tbl_inv,
        render_map=rmap,
        provenance=prov,
    )
    assert clean_report.passed is True
    assert clean_report.error_count == 0
    assert consistency_report_to_dict(clean_report)["passed"] is True

    # 1. Inject inner_text leaked to render_map
    bad_rmap = dict(rmap)
    bad_rmap["emitted_blocks"] = [*rmap["emitted_blocks"], {"page": 2, "block_id": "b_inner"}]
    r_leak = audit_bundle_consistency(
        doc_id="doc_audit",
        structured_blocks=blocks,
        figure_inventory=fig_inv,
        table_inventory=tbl_inv,
        render_map=bad_rmap,
        provenance=prov,
    )
    assert r_leak.passed is False
    assert any(e.startswith("inner_text_leaked_to_export:p2:b_inner") for e in r_leak.errors)

    # 2. Inject unexpanded inner_text crop bbox
    bad_fig_inv = {
        **fig_inv,
        "matched_figures": [
            {
                **fig_inv["matched_figures"][0],
                "crop_bbox": [500, 500, 850, 850],  # omits b_inner at [200, 300, 300, 350]
            }
        ],
    }
    r_crop = audit_bundle_consistency(
        doc_id="doc_audit",
        structured_blocks=blocks,
        figure_inventory=bad_fig_inv,
        table_inventory=tbl_inv,
        render_map=rmap,
        provenance=prov,
    )
    assert r_crop.passed is False
    assert any(e.startswith("unexpanded_inner_text_crop:p2:b_inner") for e in r_crop.errors)

    # 3. Inject unblocked ledger conflict + dangling render_map figure + missing provenance
    bad_conflict_inv = {
        **fig_inv,
        "ledger_snapshot": {"asset_owners": {}, "conflict_count": 2},
    }
    bad_rmap2 = {
        **rmap,
        "figures": [{"figure_id": "figure_001"}, {"figure_id": "figure_999"}],
    }
    r_multi = audit_bundle_consistency(
        doc_id="doc_audit",
        structured_blocks=blocks,
        figure_inventory=bad_conflict_inv,
        table_inventory=tbl_inv,
        render_map=bad_rmap2,
        provenance={"objects": []},
    )
    assert r_multi.passed is False
    assert any(e.startswith("ownership_ledger_conflict:figure") for e in r_multi.errors)
    assert "dangling_render_map_figure:figure_999" in r_multi.errors
    assert "figure_missing_from_provenance:figure_001" in r_multi.errors
