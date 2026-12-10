"""Normalized 6-indicator OCR quality & readiness policy evaluation."""

from __future__ import annotations

import copy
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

DEFAULT_READINESS_POLICY: dict[str, Any] = {
    "schema_version": "ocr_readiness_policy_v1",
    "weights": {
        "rendered_text_integrity": 0.35,
        "body_reference_structure": 0.25,
        "figure_table_integrity": 0.20,
        "metadata_frontmatter_quality": 0.10,
        "confidence_and_fallbacks": 0.10,
    },
    "hard_red": [
        {
            "rule": "rendered_text_gap_excessive",
            "field": "quality_indicators.rendered_text_integrity.signals.gap_count",
            "op": "gt",
            "value": 10,
        },
        {
            "rule": "body_weak_and_no_refs",
            "condition": {
                "field_a": "quality_indicators.body_reference_structure.signals.body_spine_quality",
                "op_a": "eq",
                "value_a": "weak",
                "field_b": "quality_indicators.body_reference_structure.signals.references_found",
                "op_b": "eq",
                "value_b": False,
            },
        },
        {
            "rule": "fulltext_too_short",
            "field": "developer_diagnostics.run_integrity.output_fulltext_chars",
            "op": "lt",
            "value": 2000,
        },
    ],
    "use_cases": {
        "reading": {
            "gates": {
                "required": [
                    {"indicator": "rendered_text_integrity", "min_status": "yellow"},
                    {"indicator": "body_reference_structure", "min_status": "yellow"},
                ]
            }
        },
        "qa": {
            "gates": {
                "required": [
                    {"indicator": "rendered_text_integrity", "min_status": "yellow"},
                    {"indicator": "body_reference_structure", "min_status": "yellow"},
                ],
                "soft": [
                    {"indicator": "metadata_frontmatter_quality", "min_status": "yellow"},
                ],
            }
        },
        "figure_table_reasoning": {
            "if_no_figure_table_evidence": "not_applicable",
            "gates": {
                "required": [
                    {"indicator": "figure_table_integrity", "min_status": "yellow"},
                ]
            },
        },
        "section_chunking": {
            "gates": {
                "required": [
                    {"indicator": "body_reference_structure", "min_status": "green"},
                    {"indicator": "rendered_text_integrity", "min_status": "yellow"},
                ]
            }
        },
    },
}

STATUS_RANK: dict[str, int] = {"red": 0, "unknown": 1, "yellow": 2, "green": 3}
STATUS_SCORE: dict[str, float] = {"green": 1.0, "yellow": 0.6, "red": 0.2, "unknown": 0.5}


def _make_indicator(
    status: str = "unknown",
    applicability: str = "unknown",
    signals: dict[str, Any] | None = None,
    evidence: list[str] | None = None,
) -> dict[str, Any]:
    return {
        "status": status,
        "applicability": applicability,
        "signals": signals or {},
        "evidence": evidence or [],
    }


def _normalize_rendered_text_integrity(health: Mapping[str, Any]) -> dict[str, Any]:
    gap_count = int(health.get("rendered_text_gap_count", 0))
    body_spine = str(health.get("body_spine_quality") or "unknown")
    signals = {"gap_count": gap_count, "body_spine_quality": body_spine}
    evidence = [f"rendered_text_gap_count={gap_count}", f"body_spine_quality={body_spine}"]

    if gap_count > 10:
        status = "red"
    elif gap_count >= 4 or body_spine == "weak":
        status = "yellow"
    else:
        status = "green"

    coverage = health.get("pdf_native_coverage")
    if isinstance(coverage, Mapping):
        cov_status = str(coverage.get("status") or "")
        try:
            total_pdf_chars = int(coverage.get("total_pdf_chars") or 0)
            prose_orphan_ratio = float(coverage.get("prose_orphan_ratio") or 0.0)
        except (TypeError, ValueError):
            total_pdf_chars, prose_orphan_ratio = 0, 0.0
        if cov_status != "not_applicable" and total_pdf_chars >= 200:
            signals["pdf_native_total_chars"] = total_pdf_chars
            signals["pdf_native_prose_orphan_ratio"] = prose_orphan_ratio
            evidence.append(f"pdf_native_prose_orphan_ratio={prose_orphan_ratio}")
            rank = {"green": 3, "yellow": 2, "red": 0}
            if prose_orphan_ratio > 0.35 and rank[status] > 0:
                status = "red"
            elif prose_orphan_ratio > 0.15 and status == "green":
                status = "yellow"

    return _make_indicator(status, "applicable", signals, evidence)


def _normalize_body_reference_structure(
    health: Mapping[str, Any],
    structured_blocks: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    health_profile = str(health.get("health_profile") or "standard")
    layout_status = str(health.get("layout_audit_status") or "pass")
    anomaly_count = int(health.get("layout_anomaly_count", 0))
    body_spine = str(health.get("body_spine_quality") or "unknown")
    refs_found = bool(health.get("references_found", False))
    heading_count = int(health.get("section_heading_count", 0))

    if structured_blocks is not None:
        ref_item_count = sum(1 for b in structured_blocks if b.get("role") == "reference_item")
    else:
        ref_item_count = int(health.get("reference_item_count", 0))

    signals = {
        "health_profile": health_profile,
        "layout_audit_status": layout_status,
        "layout_anomaly_count": anomaly_count,
        "body_spine_quality": body_spine,
        "references_found": refs_found,
        "section_heading_count": heading_count,
        "reference_item_count": ref_item_count,
    }
    evidence = [f"{k}={v}" for k, v in signals.items()]

    if health_profile == "standard" and not refs_found and heading_count < 2:
        return _make_indicator("red", "applicable", signals, evidence)
    if layout_status == "fail" and body_spine == "weak":
        return _make_indicator("red", "applicable", signals, evidence)
    if anomaly_count > 0 or body_spine == "partial":
        return _make_indicator("yellow", "applicable", signals, evidence)
    return _make_indicator("green", "applicable", signals, evidence)


def _normalize_figure_table_integrity(
    health: Mapping[str, Any],
    figure_inventory: Mapping[str, Any] | None = None,
    table_inventory: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    if figure_inventory is not None:
        matched_count = len(figure_inventory.get("matched_figures") or ())
        unmatched_asset_count = len(figure_inventory.get("unmatched_assets") or ())
        unresolved_cluster_count = len(figure_inventory.get("unresolved_clusters") or ())
        unmatched_legend_count = len(figure_inventory.get("unmatched_legends") or ())
        held_count = len(figure_inventory.get("held_figures") or ())
        comp = (
            figure_inventory.get("figure_legend_completeness")
            or figure_inventory.get("completeness")
            or {}
        )
        accounted = int(comp.get("accounted_for", 0) or 0) if isinstance(comp, Mapping) else 0
        total = int(comp.get("total", comp.get("total_numbered_legends", 0)) or 0) if isinstance(comp, Mapping) else 0
        completeness_ratio = accounted / total if total > 0 else 1.0
    else:
        matched_count = int(health.get("matched_figure_count_v2", 0))
        unmatched_asset_count = int(health.get("media_without_caption_count", 0))
        unresolved_cluster_count = int(health.get("unresolved_cluster_count", 0))
        unmatched_legend_count = int(health.get("caption_without_media_count", 0))
        held_count = int(health.get("held_figure_count", 0))
        completeness_ratio = float(health.get("figure_legend_completeness_ratio", 1.0))

    caption_count = int(health.get("figure_caption_count", 0))
    reader_ratio = float(health.get("figure_reader_coverage_ratio", 1.0))

    if table_inventory is not None:
        tables = table_inventory.get("tables") or ()
        table_asset_count = sum(1 for t in tables if t.get("has_asset"))
        table_unmatched = len(table_inventory.get("unmatched_captions") or ())
    else:
        table_asset_count = int(health.get("table_asset_count", 0))
        table_unmatched = int(health.get("table_unmatched_count", 0))

    has_figure_evidence = any(
        val > 0
        for val in (
            caption_count,
            matched_count,
            unmatched_asset_count,
            unresolved_cluster_count,
            unmatched_legend_count,
            held_count,
        )
    )
    has_table_evidence = table_asset_count > 0 or table_unmatched > 0

    signals = {
        "matched_figure_count": matched_count,
        "unmatched_asset_count": unmatched_asset_count,
        "unresolved_cluster_count": unresolved_cluster_count,
        "unmatched_legend_count": unmatched_legend_count,
        "held_figure_count": held_count,
        "figure_caption_count": caption_count,
        "figure_reader_coverage_ratio": reader_ratio,
        "figure_legend_completeness_ratio": completeness_ratio,
        "table_asset_count": table_asset_count,
        "table_unmatched_count": table_unmatched,
    }
    evidence = [f"{k}={v}" for k, v in signals.items()]

    if has_figure_evidence and matched_count == 0 and (
        unmatched_legend_count > 0
        or unmatched_asset_count > 0
        or unresolved_cluster_count > 0
        or reader_ratio < 1.0
    ):
        return _make_indicator("red", "applicable", signals, evidence)
    if not has_figure_evidence and not has_table_evidence:
        return _make_indicator("green", "not_applicable", signals, evidence)
    return _make_indicator("green", "applicable", signals, evidence)


def _normalize_metadata_frontmatter_quality(
    health: Mapping[str, Any],
    resolved_metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    if resolved_metadata is not None:
        raw_title = resolved_metadata.get("title")
        title = raw_title.get("value", "") if isinstance(raw_title, Mapping) else str(raw_title or "")
        authors = resolved_metadata.get("authors_display") or resolved_metadata.get("authors_text") or resolved_metadata.get("authors") or ""
        raw_doi = resolved_metadata.get("doi")
        if isinstance(raw_doi, Mapping):
            doi = raw_doi.get("value", "")
        elif raw_doi:
            doi = str(raw_doi)
        else:
            cands = resolved_metadata.get("doi_candidates") or ()
            doi = str(cands[0]) if cands else ""
    else:
        title = health.get("title", "")
        authors = health.get("authors_display", "")
        doi = health.get("doi", "")

    abstract_found = bool(health.get("abstract_found", False))
    signals = {
        "title_present": bool(title),
        "authors_present": bool(authors),
        "doi_present": bool(doi),
        "abstract_found": abstract_found,
    }
    evidence = [f"{k}={v}" for k, v in signals.items()]

    if not title or not authors:
        return _make_indicator("yellow", "applicable", signals, evidence)
    return _make_indicator("green", "applicable", signals, evidence)


def _normalize_confidence_fallbacks(health: Mapping[str, Any]) -> dict[str, Any]:
    degraded = bool(health.get("degraded_mode_active", False))
    span_coverage = str(health.get("span_coverage_quality") or "good")
    degradations = list(health.get("degradations") or ())

    signals = {
        "degraded_mode_active": degraded,
        "span_coverage_quality": span_coverage,
        "degradations": degradations,
    }
    evidence = [f"{k}={v}" for k, v in signals.items()]

    if degraded:
        return _make_indicator("yellow", "applicable", signals, evidence + ["Degraded mode active"])
    if span_coverage not in ("good", "acceptable", "strong"):
        return _make_indicator(
            "yellow", "applicable", signals, evidence + [f"Span coverage: {span_coverage}"]
        )
    return _make_indicator("green", "applicable", signals, evidence)


def _normalize_abstract_structure(health: Mapping[str, Any]) -> dict[str, Any]:
    island_count = int(health.get("abstract_island_count", 1) or 1)
    span_status = str(health.get("abstract_span_status") or "")
    span_mode = str(health.get("abstract_span_mode") or "")
    signals = {
        "abstract_island_count": island_count,
        "abstract_span_status": span_status,
        "abstract_span_mode": span_mode,
    }
    evidence = [f"{k}={v}" for k, v in signals.items()]

    if island_count > 1 and span_mode == "headingless_ambiguous":
        return _make_indicator(
            "yellow",
            "applicable",
            signals,
            evidence + ["Ambiguous headingless abstract islands"],
        )
    if island_count > 1:
        return _make_indicator(
            "yellow",
            "applicable",
            signals,
            evidence + ["Multiple abstract islands resolved to canonical island"],
        )
    return _make_indicator("green", "applicable", signals, evidence)


def build_quality_indicators(
    *,
    health: Mapping[str, Any],
    figure_inventory: Mapping[str, Any] | None = None,
    table_inventory: Mapping[str, Any] | None = None,
    structured_blocks: Sequence[Mapping[str, Any]] | None = None,
    resolved_metadata: Mapping[str, Any] | None = None,
    reader_payload: Mapping[str, Any] | None = None,
    run_integrity: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the 6 normalized quality indicators from health and inventories."""
    _ = reader_payload
    developer_diagnostics = {
        "run_integrity": dict(run_integrity or {}),
        "raw_health_keys": sorted(str(k) for k in health.keys()),
    }
    return {
        "schema_version": "ocr_quality_v1",
        "quality_indicators": {
            "rendered_text_integrity": _normalize_rendered_text_integrity(health),
            "body_reference_structure": _normalize_body_reference_structure(health, structured_blocks),
            "figure_table_integrity": _normalize_figure_table_integrity(
                health, figure_inventory, table_inventory
            ),
            "metadata_frontmatter_quality": _normalize_metadata_frontmatter_quality(
                health, resolved_metadata
            ),
            "confidence_and_fallbacks": _normalize_confidence_fallbacks(health),
            "abstract_structure": _normalize_abstract_structure(health),
        },
        "developer_diagnostics": developer_diagnostics,
    }


def _deep_merge(base: dict[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    result = dict(base)
    for k, v in override.items():
        if k in result and isinstance(result[k], dict) and isinstance(v, Mapping):
            result[k] = _deep_merge(result[k], v)
        else:
            result[k] = copy.deepcopy(v)
    return result


def _resolve_field(data: Mapping[str, Any], path: str) -> Any:
    current: Any = data
    for part in path.split("."):
        if not isinstance(current, Mapping):
            return None
        current = current.get(part)
    return current


def _apply_op(value: Any, op: str, target: Any) -> bool:
    if op == "gt":
        return isinstance(value, (int, float)) and not isinstance(value, bool) and value > target
    if op == "lt":
        return isinstance(value, (int, float)) and not isinstance(value, bool) and value < target
    if op == "eq":
        return value == target
    return False


def _check_hard_red(policy: Mapping[str, Any], quality_report: Mapping[str, Any]) -> list[str]:
    triggered: list[str] = []
    for rule in policy.get("hard_red") or ():
        if "condition" in rule:
            cond = rule["condition"]
            val_a = _resolve_field(quality_report, cond["field_a"])
            val_b = _resolve_field(quality_report, cond["field_b"])
            if _apply_op(val_a, cond["op_a"], cond["value_a"]) and _apply_op(
                val_b, cond["op_b"], cond["value_b"]
            ):
                triggered.append(str(rule["rule"]))
        else:
            val = _resolve_field(quality_report, rule["field"])
            if _apply_op(val, rule["op"], rule["value"]):
                triggered.append(str(rule["rule"]))
    return triggered


def load_readiness_policy(
    policy: Mapping[str, Any] | None = None,
    *,
    policy_path: str | Path | None = None,
) -> dict[str, Any]:
    """Load built-in default readiness policy and optionally merge an external YAML/JSON or dict."""
    if policy is not None and policy_path is not None:
        raise ValueError("policy and policy_path are mutually exclusive")

    merged = copy.deepcopy(DEFAULT_READINESS_POLICY)
    if policy_path is not None:
        path = Path(policy_path)
        raw_text = path.read_text(encoding="utf-8")
        if path.suffix.lower() == ".json":
            override = json.loads(raw_text) or {}
        else:
            try:
                import yaml
            except ImportError as exc:
                raise ImportError(
                    "PyYAML is required to load YAML readiness policies; "
                    "install with `pip install paperforge-ocr[yaml]` or pass a .json policy file."
                ) from exc

            override = yaml.safe_load(raw_text) or {}
        merged = _deep_merge(merged, override)
    elif policy is not None:
        merged = _deep_merge(merged, policy)
    return merged


def _evaluate_gate(indicators: Mapping[str, Any], indicator_name: str, min_status: str) -> dict[str, Any]:
    ind = indicators.get(indicator_name, {})
    actual_status = str(ind.get("status") or "unknown")
    passes = STATUS_RANK.get(actual_status, 1) >= STATUS_RANK.get(min_status, 2)
    return {
        "indicator": indicator_name,
        "actual_status": actual_status,
        "min_status": min_status,
        "passes": passes,
    }


def compute_use_cases(policy: Mapping[str, Any], indicators: Mapping[str, Any]) -> dict[str, Any]:
    """Compute per-use-case readiness gates."""
    result: dict[str, Any] = {}
    for uc_name, uc_config in (policy.get("use_cases") or {}).items():
        if uc_config.get("if_no_figure_table_evidence") == "not_applicable":
            fig_ind = indicators.get("figure_table_integrity", {})
            if fig_ind.get("applicability") == "not_applicable":
                result[uc_name] = {
                    "status": "not_applicable",
                    "gates": [],
                    "reasons": ["No figure/table evidence detected"],
                }
                continue

        gates = uc_config.get("gates") or {}
        gate_results: list[dict[str, Any]] = []
        all_required_pass = True
        for gate in gates.get("required") or ():
            gr = _evaluate_gate(indicators, gate["indicator"], gate["min_status"])
            gr["required"] = True
            gate_results.append(gr)
            if not gr["passes"]:
                all_required_pass = False
        for gate in gates.get("soft") or ():
            gr = _evaluate_gate(indicators, gate["indicator"], gate["min_status"])
            gr["required"] = False
            gate_results.append(gr)

        result[uc_name] = {
            "status": "ok" if all_required_pass else "not_recommended",
            "gates": gate_results,
            "reasons": [] if all_required_pass else ["Required gates not satisfied"],
        }
    return result


def evaluate_readiness(
    quality_report_base: Mapping[str, Any],
    policy: Mapping[str, Any] | None = None,
    *,
    policy_path: str | Path | None = None,
) -> dict[str, Any]:
    """Evaluate readiness score, hard-red triggers, and use-case recommendations."""
    merged_policy = load_readiness_policy(policy, policy_path=policy_path)
    indicators = quality_report_base.get("quality_indicators") or {}
    triggered = _check_hard_red(merged_policy, quality_report_base)

    weights = merged_policy.get("weights") or {}
    total_weight = 0.0
    weighted_sum = 0.0
    for dim, weight in weights.items():
        ind = indicators.get(dim, {})
        if ind.get("applicability") == "not_applicable":
            continue
        status = str(ind.get("status") or "unknown")
        weighted_sum += float(weight) * STATUS_SCORE.get(status, 0.5)
        total_weight += float(weight)

    score = weighted_sum / total_weight if total_weight > 0 else 0.0
    if triggered:
        status = "red"
        score = min(score, 0.3)
    elif score >= 0.75:
        status = "green"
    elif score >= 0.40:
        status = "yellow"
    else:
        status = "red"

    return {
        "user_readiness": {
            "status": status,
            "score": round(score, 4),
            "policy_version": merged_policy.get("schema_version", ""),
            "basis": "policy_estimate",
            "hard_red_triggers": triggered,
        },
        "recommended_use": compute_use_cases(merged_policy, indicators),
    }
