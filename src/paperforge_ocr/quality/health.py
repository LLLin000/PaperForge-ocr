"""Pipeline health report and explicit ML/PDF degradation telemetry (Principle A6)."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any

from paperforge_ocr.ir.layers import HealthSummary
from paperforge_ocr.layout.diagnostics import DIAG_CROSS_COLUMN_JUMP, diagnose_document_layout
from paperforge_ocr.semantics.decisions import collect_decisions, summarize_decisions

_HEADING_ROLES = frozenset({"section_heading", "subsection_heading", "sub_subsection_heading"})


def _normalize_gap_text(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip().lower()


def audit_rendered_text_coverage(*, rendered_markdown: str, pdf_segments: Sequence[str]) -> dict[str, Any]:
    """Check whether PDF-backed text segments survived into exported Markdown."""
    normalized_markdown = _normalize_gap_text(rendered_markdown)
    missing = [
        segment
        for segment in pdf_segments
        if segment and _normalize_gap_text(segment) not in normalized_markdown
    ]
    return {
        "rendered_text_gap_count": len(missing),
        "rendered_text_gap_examples": missing[:3],
    }


def build_span_coverage_health(blocks: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Compute PDF span metadata coverage across structured blocks."""
    total = len(blocks)
    if total == 0:
        return {
            "coverage_ratio": 0.0,
            "coverage_quality": "weak",
            "blocks_with_span": 0,
            "blocks_without_span": 0,
            "degraded_mode_active": True,
        }
    with_span = sum(1 for b in blocks if b.get("span_metadata"))
    ratio = with_span / total
    if ratio >= 0.7:
        quality = "strong"
    elif ratio >= 0.3:
        quality = "moderate"
    else:
        quality = "weak"
    return {
        "coverage_ratio": round(ratio, 4),
        "coverage_quality": quality,
        "blocks_with_span": with_span,
        "blocks_without_span": total - with_span,
        "degraded_mode_active": quality == "weak",
    }


def _compute_body_spine_health(blocks: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    body_blocks = [b for b in blocks if str(b.get("role") or "") == "body_paragraph"]
    anchor_pages = sorted({int(b.get("page") or 0) for b in body_blocks if int(b.get("page") or 0) > 0})
    sample_count = len(body_blocks)
    if sample_count >= 5 and len(anchor_pages) >= 2:
        quality = "strong"
    elif sample_count >= 1:
        quality = "partial"
    else:
        quality = "weak"
    return {
        "body_spine_quality": quality,
        "body_anchor_pages": anchor_pages,
        "body_spine_sample_count": sample_count,
    }


def build_ocr_raw_integrity_health(raw_blocks: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    """Compute health stats for OCR raw text backfill/recovery."""
    empty_candidates = 0
    backfilled = 0
    unrecovered = 0
    no_layer = 0
    mismatch = 0
    rejected = 0
    for block in raw_blocks:
        status = str(block.get("_ocr_raw_status") or "")
        error_type = str(block.get("_ocr_raw_error_type") or "")
        if error_type == "no_pdf_text_layer" or status == "no_pdf_text_layer":
            no_layer += 1
        if status == "missing_text_recovered":
            empty_candidates += 1
            backfilled += 1
        elif status == "missing_text_rejected":
            empty_candidates += 1
            rejected += 1
        elif status == "no_pdf_text_layer":
            empty_candidates += 1
        elif status == "missing_text_unrecovered":
            empty_candidates += 1
            unrecovered += 1
            if error_type != "no_pdf_text_layer":
                mismatch += 1
    return {
        "empty_text_candidate_count": empty_candidates,
        "pdf_text_backfilled_count": backfilled,
        "unrecovered_empty_text_count": unrecovered,
        "no_pdf_text_layer_count": no_layer,
        "pdf_text_mismatch_count": mismatch,
        "missing_text_rejected_count": rejected,
        "no_pdf_text_layer_pages_or_blocks": no_layer,
    }


def _figure_completeness(figure_inventory: Mapping[str, Any]) -> dict[str, int]:
    c = (
        figure_inventory.get("figure_legend_completeness")
        or figure_inventory.get("completeness")
        or {}
    )
    return {
        "total": int(c.get("total", c.get("total_numbered_legends", 0)) or 0),
        "accounted_for": int(c.get("accounted_for", 0) or 0),
        "gap_count": int(c.get("gap_count", 0) or 0),
    }


def _compute_figure_status(figure_inventory: Mapping[str, Any]) -> tuple[str, list[str]]:
    c = _figure_completeness(figure_inventory)
    total = c["total"]
    accounted = c["accounted_for"]
    gaps = c["gap_count"]
    if total == 0:
        return "green", ["no_numbered_figures"]
    ratio = accounted / total
    if gaps == 0 and ratio >= 0.9:
        return "green", [f"figure_accounting_ok:{accounted}/{total}"]
    if ratio >= 0.6:
        return "yellow", [f"partial_figure_accounting:{accounted}/{total}"]
    return "red", [f"poor_figure_accounting:{accounted}/{total}"]


def _compute_structure_status(
    structural_blockers: int,
    role_gate_status: str | None = None,
) -> tuple[str, list[str]]:
    if role_gate_status in {"HOLD", "degraded"}:
        return "yellow" if structural_blockers <= 1 else "red", [f"structural_gate:{role_gate_status}"]
    if structural_blockers >= 2:
        return "red", [f"structural_blockers:{structural_blockers}"]
    if structural_blockers == 1:
        return "yellow", [f"structural_blocker:{structural_blockers}"]
    return "green", ["all_structural_gates_passed"]


def _compute_table_status(
    *,
    formal_table_count: int,
    table_asset_count: int,
    ambiguous_count: int,
    low_confidence_count: int,
) -> tuple[str, list[str]]:
    if formal_table_count == 0:
        return "green", ["no_formal_tables"]
    if table_asset_count == 0:
        return "red", ["no_table_assets"]
    ratio = table_asset_count / formal_table_count
    if ratio >= 0.9 and ambiguous_count == 0 and low_confidence_count == 0:
        return "green", [f"table_assets_ok:{table_asset_count}/{formal_table_count}"]
    reasons = [f"partial_table_assets:{table_asset_count}/{formal_table_count}"]
    if ambiguous_count:
        reasons.append(f"ambiguous:{ambiguous_count}")
    if low_confidence_count:
        reasons.append(f"low_confidence:{low_confidence_count}")
    return ("yellow" if ratio >= 0.6 else "red"), reasons


def _doc_attr(doc_structure: Any, name: str, default: Any = None) -> Any:
    if doc_structure is None:
        return default
    if isinstance(doc_structure, Mapping):
        return doc_structure.get(name, default)
    return getattr(doc_structure, name, default)


def _collect_degradations(
    *,
    has_pdf: bool,
    requested_arbiter_mode: str | None,
    arbiter_identity: Mapping[str, Any] | None,
    span_health: Mapping[str, Any],
    extra_degradations: Sequence[str] | None,
) -> list[str]:
    degradations: list[str] = []
    if not has_pdf:
        degradations.append("pdf_unavailable")

    ident = dict(arbiter_identity or {})
    actual_mode = str(ident.get("arbiter_mode") or requested_arbiter_mode or "hybrid")
    backend = str(ident.get("arbiter_backend") or "")
    if actual_mode == "off":
        degradations.append("arbiter_off")
    elif requested_arbiter_mode == "hybrid" and backend == "numpy_geom":
        degradations.append("arbiter_vision_degraded:numpy_geom")
    elif requested_arbiter_mode == "geom_only":
        degradations.append("arbiter_geom_only")
    elif actual_mode != "off" and backend == "noop":
        degradations.append("arbiter_model_unavailable:noop")

    if has_pdf and span_health.get("coverage_quality") == "weak":
        degradations.append("weak_span_coverage")

    for item in extra_degradations or ():
        s = str(item).strip()
        if s and s not in degradations:
            degradations.append(s)
    return degradations


def build_ocr_health(
    *,
    page_count: int,
    raw_blocks_count: int,
    structured_blocks: Sequence[Mapping[str, Any]],
    figure_inventory: Mapping[str, Any],
    table_inventory: Mapping[str, Any],
    doc_structure: Any = None,
    reader_payload: Mapping[str, Any] | None = None,
    rendered_markdown: str | None = None,
    arbiter_identity: Mapping[str, Any] | None = None,
    requested_arbiter_mode: str | None = None,
    has_pdf: bool = True,
    degradations: Sequence[str] | None = None,
    pdf_native_coverage: Mapping[str, Any] | None = None,
    doc_id: str = "",
) -> dict[str, Any]:
    """Build document health report with split status axes and explicit degradations."""
    blocks_list = [dict(b) for b in structured_blocks]
    section_heading_count = sum(1 for b in blocks_list if b.get("role") in _HEADING_ROLES)
    abstract_found = any(
        b.get("role") in ("abstract_heading", "abstract_body") or b.get("raw_label") == "abstract"
        for b in blocks_list
    )
    reference_item_count = sum(1 for b in blocks_list if b.get("role") == "reference_item")
    references_found = reference_item_count > 0 or any(
        b.get("role") == "reference_heading" for b in blocks_list
    )

    abstract_span = _doc_attr(doc_structure, "abstract_span", {}) or {}
    abstract_span_status = str(abstract_span.get("status") or "")
    abstract_span_mode = str(abstract_span.get("selection_mode") or abstract_span.get("stop_reason") or "")
    abstract_island_count = int(abstract_span.get("island_count") or 1)

    figure_caption_count = sum(1 for b in blocks_list if b.get("role") == "figure_caption")
    table_caption_count = sum(1 for b in blocks_list if b.get("role") == "table_caption")

    matched_figures = figure_inventory.get("matched_figures") or ()
    figure_asset_count = len(matched_figures)
    grouped_figure_match_count = sum(1 for mf in matched_figures if len(mf.get("matched_assets") or ()) > 1)
    single_asset_figure_match_count = sum(1 for mf in matched_figures if len(mf.get("matched_assets") or ()) == 1)
    held_figure_count = len(figure_inventory.get("held_figures") or ())
    unmatched_legends = len(figure_inventory.get("unmatched_legends") or ())
    unmatched_figure_assets = len(figure_inventory.get("unmatched_assets") or ())

    tables = table_inventory.get("tables") or ()
    held_table_count = len(table_inventory.get("held_tables") or ())
    table_asset_count = sum(1 for t in tables if t.get("has_asset"))
    empty_tables = sum(1 for t in tables if not t.get("has_asset"))
    formal_table_count = len([t for t in tables if not t.get("is_continuation")])
    table_segment_count = table_asset_count + len(table_inventory.get("unmatched_assets") or ())
    ambiguous_table_match_count = sum(1 for t in tables if t.get("match_status") == "ambiguous")
    low_confidence_table_match_count = sum(
        1 for t in tables if t.get("match_status") == "matched_low_confidence"
    )

    media_without_caption = unmatched_figure_assets
    caption_without_media = unmatched_legends + len(table_inventory.get("unmatched_captions") or ())

    comp = _figure_completeness(figure_inventory)
    formal_legend_total = comp["total"]
    formal_legend_accounted = comp["accounted_for"]
    formal_legend_gaps = comp["gap_count"]

    profile = "short_form" if int(page_count or 0) <= 2 else "standard"
    waived_gates: list[str] = []
    structural_blockers = 0
    if profile == "short_form":
        waived_gates.extend(["abstract_found", "section_heading_count"])
    else:
        if not abstract_found:
            structural_blockers += 1
        if not references_found:
            structural_blockers += 1
        if section_heading_count < 2:
            structural_blockers += 1

    soft_issues = sum(
        1
        for val in (caption_without_media, media_without_caption, empty_tables, formal_legend_gaps)
        if val > 0
    )

    if structural_blockers == 0:
        overall = "green"
    elif structural_blockers == 1:
        overall = "yellow"
    else:
        overall = "red"

    needs_rebuild = structural_blockers >= 2 or (
        not abstract_found and not references_found and profile != "short_form"
    )

    span = build_span_coverage_health(blocks_list)
    spine = _compute_body_spine_health(blocks_list)
    layout_diags = diagnose_document_layout(blocks_list)
    anomaly_pages = sorted({d.page for d in layout_diags if d.kind == DIAG_CROSS_COLUMN_JUMP})
    layout_status = "warn" if anomaly_pages else "pass"

    decision_summary = summarize_decisions(collect_decisions(blocks_list))

    pdf_segments = [
        str(block.get("pdf_region_text") or "").strip()
        for block in blocks_list
        if str(block.get("pdf_region_text") or "").strip()
    ]
    rendered_gap = audit_rendered_text_coverage(
        rendered_markdown=rendered_markdown or "",
        pdf_segments=pdf_segments,
    )

    gate_info = _doc_attr(doc_structure, "gate", {}) or {}
    role_gate_status = str(gate_info.get("status") or "") or None
    fig_status, fig_reasons = _compute_figure_status(figure_inventory)
    struct_status, struct_reasons = _compute_structure_status(structural_blockers, role_gate_status)
    tbl_status, tbl_reasons = _compute_table_status(
        formal_table_count=formal_table_count,
        table_asset_count=table_asset_count,
        ambiguous_count=ambiguous_table_match_count,
        low_confidence_count=low_confidence_table_match_count,
    )

    explicit_degradations = _collect_degradations(
        has_pdf=has_pdf,
        requested_arbiter_mode=requested_arbiter_mode,
        arbiter_identity=arbiter_identity,
        span_health=span,
        extra_degradations=degradations,
    )

    ident = dict(arbiter_identity or {})
    ml_mode = str(requested_arbiter_mode or ident.get("arbiter_mode") or "hybrid")

    report: dict[str, Any] = {
        "doc_id": doc_id,
        "page_count": int(page_count),
        "blocks_count": int(raw_blocks_count),
        "section_heading_count": section_heading_count,
        "abstract_found": abstract_found,
        "abstract_span_status": abstract_span_status,
        "abstract_span_mode": abstract_span_mode,
        "abstract_island_count": abstract_island_count,
        "references_found": references_found,
        "reference_item_count": reference_item_count,
        "figure_caption_count": figure_caption_count,
        "figure_asset_count": figure_asset_count,
        "grouped_figure_match_count": grouped_figure_match_count,
        "single_asset_figure_match_count": single_asset_figure_match_count,
        "held_figure_count": held_figure_count,
        "table_caption_count": table_caption_count,
        "table_asset_count": table_asset_count,
        "held_table_count": held_table_count,
        "formal_table_count": formal_table_count,
        "table_segment_count": table_segment_count,
        "ambiguous_table_match_count": ambiguous_table_match_count,
        "low_confidence_table_match_count": low_confidence_table_match_count,
        "media_without_caption_count": media_without_caption,
        "caption_without_media_count": caption_without_media,
        "empty_table_count": empty_tables,
        "frontmatter_quality": 1.0 if abstract_found and references_found else 0.5,
        "overall": overall,
        "needs_rebuild": needs_rebuild,
        "structural_blockers": structural_blockers,
        "soft_issues": soft_issues,
        "health_profile": profile,
        "waived_gates": waived_gates,
        "span_coverage": span,
        "span_coverage_quality": span["coverage_quality"],
        "degraded_mode_active": bool(explicit_degradations) or span["degraded_mode_active"],
        "degradations": explicit_degradations,
        "ml_mode": ml_mode,
        "arbiter_identity": ident,
        "has_pdf": has_pdf,
        "body_spine_quality": spine["body_spine_quality"],
        "body_anchor_pages": spine["body_anchor_pages"],
        "body_spine_sample_count": spine["body_spine_sample_count"],
        "layout_audit_status": layout_status,
        "layout_anomaly_pages": anomaly_pages,
        "layout_anomaly_count": len(anomaly_pages),
        "rendered_text_gap_count": rendered_gap["rendered_text_gap_count"],
        "rendered_text_gap_examples": rendered_gap["rendered_text_gap_examples"],
        "pdf_native_coverage": dict(pdf_native_coverage) if pdf_native_coverage is not None else None,
        "figure_legend_completeness_total": formal_legend_total,
        "figure_legend_completeness_accounted": formal_legend_accounted,
        "figure_legend_completeness_gap_count": formal_legend_gaps,
        "figure_legend_completeness_ratio": (
            formal_legend_accounted / formal_legend_total if formal_legend_total > 0 else 1.0
        ),
        "matched_figure_count_v2": figure_asset_count,
        "unresolved_cluster_count": len(figure_inventory.get("unresolved_clusters") or ()),
        "structure_status": struct_status,
        "figure_status": fig_status,
        "table_status": tbl_status,
        "dimension_statuses": {
            "structure": struct_status,
            "figure": fig_status,
            "table": tbl_status,
        },
        "status_reasons": (
            [{"scope": "structure", "reason": r} for r in struct_reasons]
            + [{"scope": "figure", "reason": r} for r in fig_reasons]
            + [{"scope": "table", "reason": r} for r in tbl_reasons]
        ),
        **decision_summary,
    }

    if reader_payload is not None:
        rc = reader_payload.get("reader_coverage") or {}
        report["figure_reader_coverage_total"] = rc.get("total", 0)
        report["figure_reader_coverage_accounted"] = rc.get("accounted", 0)
        report["figure_reader_coverage_gap_count"] = rc.get("gap_count", 0)
        report["figure_reader_coverage_ratio"] = rc.get("ratio", 1.0)

    from paperforge_ocr.versioning import (
        compute_paper_signal_flags,
        get_stage_versions,
        load_engine_manifest,
    )

    manifest = load_engine_manifest()
    report["ocr_engine_version"] = str(manifest.get("engine_version") or "0.1.3")
    report["stage_versions"] = get_stage_versions()
    report["signal_flags"] = compute_paper_signal_flags(
        report,
        structured_blocks=structured_blocks,
        figure_inventory=figure_inventory,
        table_inventory=table_inventory,
    )

    return report


def to_health_summary(report: Mapping[str, Any], *, doc_id: str = "") -> HealthSummary:
    """Project a health dict into a frozen L5 ``HealthSummary`` IR."""
    resolved_id = doc_id or str(report.get("doc_id") or "")
    metrics = {
        "page_count": report.get("page_count", 0),
        "blocks_count": report.get("blocks_count", 0),
        "section_heading_count": report.get("section_heading_count", 0),
        "matched_figure_count": report.get("matched_figure_count_v2", 0),
        "formal_table_count": report.get("formal_table_count", 0),
        "structure_status": report.get("structure_status", "green"),
        "rendered_text_gap_count": report.get("rendered_text_gap_count", 0),
    }
    return HealthSummary(
        doc_id=resolved_id,
        overall_status=str(report.get("overall") or "unknown"),
        ml_mode=str(report.get("ml_mode") or "hybrid"),
        degradations=tuple(str(d) for d in (report.get("degradations") or ())),
        figure_status=str(report.get("figure_status") or "green"),
        table_status=str(report.get("table_status") or "green"),
        metrics=metrics,
    )
