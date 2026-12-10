"""Active vnext figure inventory builder, identity finalizer, conflict resolver, and role writeback."""

from __future__ import annotations

import json
import logging
import re
from dataclasses import asdict
from pathlib import Path
from typing import Any

from paperforge_ocr.association._helpers import match_role, resource_page
from paperforge_ocr.association.figures.domain import FigureCandidateIndex, FigureCorpus
from paperforge_ocr.association.figures.passes import (
    ClassicSequentialPass,
    CompositeParentPass,
    ContinuationCaptionPass,
    CrossPageCompletenessPass,
    CrossPageReservationPass,
    CrossPageSettlementPass,
    FinalAccountingPass,
    GroupSequentialPass,
    LegendBundlePass,
    LocatorBridgePass,
    PrimarySamePagePass,
    SidecarPass,
    UnresolvedClusterConsolidation,
)
from paperforge_ocr.association.figures.scoring import (
    _FIGURE_NUMBER_PATTERN,
    asset_page_id,
    cluster_bbox,
    enrich_figure_match_rotation,
    extract_figure_marker,
    extract_figure_number,
    format_figure_id,
)
from paperforge_ocr.association.pairing.framework import run_pairing_passes
from paperforge_ocr.association.pairing.state import OwnershipLedger, PairingState
from paperforge_ocr.association.tables.scoring import (
    asset_is_table_probability,
    score_table_match,
    table_has_rotated_content,
)
from paperforge_ocr.ir.schema import to_dict

logger = logging.getLogger(__name__)

_LEAK_ROLES = frozenset(
    {
        "body_paragraph",
        "section_heading",
        "subsection_heading",
        "sub_subsection_heading",
        "backmatter_heading",
        "backmatter_body",
        "tail_candidate_body",
        "footnote",
        "structured_insert",
        "non_body_insert",
        "frontmatter_noise",
        "figure_inner_text",
    }
)

_FIGURE_DESCRIPTION_OPENING = re.compile(r"^(this|the)\s+figure\b", re.IGNORECASE)

_INTERNAL_FIGURE_LABEL_PATTERN = re.compile(
    r"^(?:Figure|Fig\.?)\s+(\d+(?:\.\d+)?)(?:[A-Za-z])?(?:\.\:?\s*)?(?:\S.*)?$",
    flags=re.IGNORECASE,
)

_TABLE_ASSET_FIELDS = (
    "asset_block_id",
    "asset_bbox",
    "assistive_text",
    "segments",
    "render_bbox",
    "render_rotation_deg",
    "match_score",
    "match_status",
    "consumed_block_ids",
    "bridge_block_ids",
    "has_asset",
)


def _suppress_ghost_matched_figures(
    matched: list[dict[str, Any]], structured_blocks: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Suppress dominated 0-asset / identity-mismatched ghost entries."""
    if not matched:
        return [], []

    def _eff_num(m: dict[str, Any]) -> int | None:
        num = m.get("figure_number")
        if num is not None:
            return int(num)
        return extract_figure_number(str(m.get("text") or m.get("caption_text") or ""))

    def _owns_assets(m: dict[str, Any]) -> bool:
        return bool(m.get("asset_block_ids")) or bool(m.get("matched_assets"))

    by_number: dict[int, list[int]] = {}
    for i, m in enumerate(matched):
        eff = _eff_num(m)
        if eff is not None:
            by_number.setdefault(eff, []).append(i)

    block_text_by_id: dict[tuple[int, str], str] = {
        (resource_page(b) or 0, str(b.get("block_id", ""))): str(b.get("text", "") or "")
        for b in structured_blocks
    }

    kept: list[dict[str, Any]] = []
    suppressed: list[dict[str, Any]] = []
    for i, m in enumerate(matched):
        has_assets = _owns_assets(m)
        num = m.get("figure_number")
        eff = _eff_num(m)
        ghost = False

        if eff is not None and not has_assets:
            group = by_number.get(eff, [])
            if any(_owns_assets(matched[j]) for j in group if j != i):
                ghost = True

        if not ghost and num is not None and not has_assets:
            legend_id = str(m.get("legend_block_id", "") or "")
            page = resource_page(m) or 0
            block_num = extract_figure_number(block_text_by_id.get((page, legend_id), ""))
            if block_num is not None and block_num != int(num):
                ghost = True

        (suppressed if ghost else kept).append(m)
    return kept, suppressed


def _finalize_figure_identities(figure_inventory: dict[str, Any]) -> None:
    """Assign stable IDs, collapse repeated claims, and hold caption conflicts."""
    matched = figure_inventory.get("matched_figures", [])
    conflicts = figure_inventory.setdefault("identity_conflicts", [])
    kept: list[dict[str, Any]] = []
    bases: dict[tuple[str, str], dict[str, Any]] = {}
    used_ids: dict[str, tuple[int, str]] = {}
    asset_owners: dict[tuple[int, str], tuple[str, str, str, str, str]] = {}

    def claim_record(item: dict[str, Any], asset_ids: list[str]) -> dict[str, Any]:
        return {
            "settlement_type": item.get("settlement_type"),
            "legend_block_id": item.get("legend_block_id", ""),
            "asset_block_ids": list(asset_ids),
        }

    original_positions = {id(item): index for index, item in enumerate(matched)}
    legends_by_anchor = {
        (resource_page(legend) or 0, str(legend.get("block_id", ""))): legend
        for legend in figure_inventory.get("figure_legends", [])
    }

    def identity_sort_key(item: dict[str, Any]) -> tuple[Any, ...]:
        page = int(item.get("legend_page", item.get("page", 0)) or 0)
        block_id = str(item.get("legend_block_id", "") or "")
        legend = legends_by_anchor.get((page, block_id), {})
        bbox = legend.get("bbox") or item.get("legend_bbox") or []
        return (
            bool(item.get("is_continuation")),
            page,
            bbox[1] if len(bbox) >= 4 else float("inf"),
            bbox[0] if len(bbox) >= 4 else float("inf"),
            block_id,
            str(item.get("figure_id", "")),
            " ".join(str(item.get("text", "") or "").split()).casefold(),
            bool(not (item.get("matched_assets") or item.get("asset_block_ids"))),
            tuple(sorted(str(asset.get("block_id", "")) for asset in item.get("matched_assets", []))),
        )

    for entry in sorted(matched, key=identity_sort_key):
        marker = extract_figure_marker(str(entry.get("text", "") or ""))
        namespace = str(entry.get("figure_namespace") or marker["namespace"])
        label = marker["figure_label"]
        entry["figure_namespace"] = namespace
        entry["figure_label"] = label
        entry["display_label"] = marker["display_label"]
        entry["figure_number"] = marker["number"]

        if entry.get("is_continuation"):
            base = bases.get((namespace, label)) or next(
                (
                    item
                    for item in kept
                    if item.get("figure_namespace") == namespace and item.get("figure_label") == label
                ),
                None,
            )
            if base is not None:
                seen_assets = {str(a.get("block_id", "")) for a in base.get("matched_assets", [])}
                for asset in entry.get("matched_assets", []):
                    bid = str(asset.get("block_id", ""))
                    if bid not in seen_assets:
                        base.setdefault("matched_assets", []).append(asset)
                        seen_assets.add(bid)
                base["asset_block_ids"] = list(
                    dict.fromkeys(
                        [str(b) for b in base.get("asset_block_ids", []) if b]
                        + [str(b) for b in entry.get("asset_block_ids", []) if b]
                        + sorted(seen_assets)
                    )
                )
                continued = base.get("continued_from")
                if isinstance(continued, list):
                    continued.append(entry.get("legend_block_id"))
                elif continued:
                    base["continued_from"] = [continued, entry.get("legend_block_id")]
                else:
                    base["continued_from"] = [entry.get("legend_block_id")]
                flags = base.get("flags")
                if isinstance(flags, list):
                    flags.append("continuation")
                elif flags:
                    base["flags"] = [flags, "continuation"]
                else:
                    base["flags"] = ["continuation"]
                base_claims = base.setdefault(
                    "claims",
                    [
                        claim_record(
                            base,
                            sorted(
                                {
                                    str(a.get("block_id", ""))
                                    for a in base.get("matched_assets", [])
                                    if a.get("block_id")
                                }
                            )
                            or sorted(str(b) for b in base.get("asset_block_ids", []) if b),
                        )
                    ],
                )
                continuation_assets = sorted(
                    {str(a.get("block_id", "")) for a in entry.get("matched_assets", []) if a.get("block_id")}
                )
                continuation_claim = claim_record(
                    entry,
                    continuation_assets or sorted(str(b) for b in entry.get("asset_block_ids", []) if b),
                )
                if continuation_claim not in base_claims:
                    base_claims.append(continuation_claim)
                continue

        asset_ids = sorted(
            {str(a.get("block_id", "")) for a in entry.get("matched_assets", []) if a.get("block_id")}
        )
        if not asset_ids:
            asset_ids = sorted(str(b) for b in entry.get("asset_block_ids", []) if b)
        if not asset_ids:
            duplicate = next(
                (
                    item
                    for item in kept
                    if item.get("figure_namespace") == namespace
                    and item.get("figure_label") == label
                    and int(item.get("legend_page", item.get("page", 0)) or 0)
                    == int(entry.get("legend_page", entry.get("page", 0)) or 0)
                    and str(item.get("legend_block_id", "")) == str(entry.get("legend_block_id", ""))
                    and " ".join(str(item.get("text", "") or "").split()).casefold()
                    == " ".join(str(entry.get("text", "") or "").split()).casefold()
                ),
                None,
            )
            if duplicate is not None:
                claims = duplicate.setdefault(
                    "claims",
                    [
                        claim_record(
                            duplicate,
                            [
                                str(asset.get("block_id", ""))
                                for asset in duplicate.get("matched_assets", [])
                                if asset.get("block_id")
                            ],
                        )
                    ],
                )
                empty_claim = claim_record(entry, [])
                if empty_claim not in claims:
                    claims.append(empty_claim)
                continue
            entry["association_status"] = "HOLD"
            entry["hold_reason"] = entry.get("hold_reason") or (
                "assetless_sequence_match"
                if entry.get("settlement_type") in {"sequence", "sequence_match"}
                else "assetless_match"
            )
            figure_inventory.setdefault("held_figures", []).append(entry)
            unmatched = figure_inventory.setdefault("unmatched_legends", [])
            entry_page = entry.get("legend_page", entry.get("page", 0))
            if not any(
                item.get("page", 0) == entry_page
                and str(item.get("block_id", "")) == str(entry.get("legend_block_id", ""))
                for item in unmatched
            ):
                unmatched.append(
                    {
                        "block_id": entry.get("legend_block_id", ""),
                        "page": entry_page,
                        "text": entry.get("text", ""),
                    }
                )
            continue

        page = resource_page(entry) or 0
        block_id = str(entry.get("legend_block_id", "") or "")
        group = str(entry.get("group_id") or entry.get("group_identity") or ",".join(asset_ids))
        caption_identity = " ".join(str(entry.get("text", "") or "").split()).casefold()
        ownership_identity = (namespace, label, caption_identity)
        asset_pages = {
            str(asset.get("block_id", "")): int(asset.get("page", page) or page)
            for asset in entry.get("matched_assets", [])
            if asset.get("block_id")
        }
        rejected_asset_ids = [
            aid
            for aid in asset_ids
            if (owner := asset_owners.get((asset_pages.get(aid, page), aid))) is not None
            and owner[:3] != ownership_identity
        ]
        if rejected_asset_ids:
            conflicts.append(
                {
                    "type": "identity_conflict",
                    "status": "RESOLVED_EXCLUSIVE_OWNER",
                    "delivery_allowed": True,
                    "reason": "asset_already_owned_by_different_caption",
                    "figure_label": label,
                    "figure_namespace": namespace,
                    "page": page,
                    "legend_block_id": block_id,
                    "rejected_asset_block_ids": rejected_asset_ids,
                    "winning_claims": [
                        {
                            "asset_block_id": aid,
                            "legend_block_id": asset_owners[(asset_pages.get(aid, page), aid)][3],
                            "figure_label": asset_owners[(asset_pages.get(aid, page), aid)][1],
                            "caption": asset_owners[(asset_pages.get(aid, page), aid)][4],
                        }
                        for aid in rejected_asset_ids
                    ],
                }
            )
            asset_ids = [aid for aid in asset_ids if aid not in rejected_asset_ids]
            entry["matched_assets"] = [
                asset
                for asset in entry.get("matched_assets", [])
                if str(asset.get("block_id", "")) in asset_ids
            ]
            entry["asset_block_ids"] = list(asset_ids)

        same_page_label = (
            None
            if not label
            else next(
                (
                    item
                    for item in kept
                    if (item.get("figure_namespace"), item.get("figure_label"), int(item.get("page", 0) or 0))
                    == (namespace, label, page)
                    and " ".join(str(item.get("text", "") or "").split()).casefold() == caption_identity
                ),
                None,
            )
        )
        if same_page_label is None and label:
            different_caption = next(
                (
                    item
                    for item in kept
                    if (item.get("figure_namespace"), item.get("figure_label"), int(item.get("page", 0) or 0))
                    == (namespace, label, page)
                ),
                None,
            )
            if different_caption is not None:
                conflicts.append(
                    {
                        "type": "identity_conflict",
                        "status": "RESOLVED_UNIQUE_IDENTITY",
                        "delivery_allowed": True,
                        "figure_label": label,
                        "figure_namespace": namespace,
                        "page": page,
                        "kept_legend_block_id": different_caption.get("legend_block_id"),
                        "conflicting_legend_block_id": block_id,
                        "kept_asset_block_ids": sorted(
                            {
                                str(a.get("block_id", ""))
                                for a in different_caption.get("matched_assets", [])
                                if a.get("block_id")
                            }
                        ),
                        "conflicting_asset_block_ids": asset_ids,
                    }
                )

        if same_page_label is not None:
            kept_asset_ids = sorted(
                {str(a.get("block_id", "")) for a in same_page_label.get("matched_assets", []) if a.get("block_id")}
            ) or sorted(str(b) for b in same_page_label.get("asset_block_ids", []) if b)
            claims = same_page_label.setdefault("claims", [claim_record(same_page_label, kept_asset_ids)])
            incoming_claim = claim_record(entry, asset_ids)
            if incoming_claim not in claims:
                claims.append(incoming_claim)

            kept_set, incoming_set = set(kept_asset_ids), set(asset_ids)
            chosen_ids = kept_set | incoming_set
            overlap_conflict = False
            reason = ""
            overclaim = None
            if kept_set & incoming_set:
                if kept_set < incoming_set:
                    chosen_ids = kept_set
                    overclaim = incoming_claim
                    reason = "strict_superset_asset_claim"
                elif incoming_set < kept_set:
                    chosen_ids = incoming_set
                    overclaim = claim_record(same_page_label, kept_asset_ids)
                    reason = "strict_superset_asset_claim"
                elif not (kept_set <= incoming_set or incoming_set <= kept_set):
                    chosen_ids = min((kept_set, incoming_set), key=len)
                    overlap_conflict = True
                    reason = "partially_overlapping_asset_claims"
                if reason == "strict_superset_asset_claim" and overclaim is not None:
                    same_page_label.setdefault("overclaims", []).append({"claim": overclaim, "reason": reason})
                elif overlap_conflict:
                    conflicts.append(
                        {
                            "type": "identity_conflict",
                            "status": "HOLD",
                            "delivery_allowed": True,
                            "reason": reason,
                            "figure_label": label,
                            "figure_namespace": namespace,
                            "page": page,
                            "legend_block_id": block_id,
                            "claims": [claim_record(same_page_label, kept_asset_ids), incoming_claim],
                        }
                    )

            assets_by_id = {
                str(asset.get("block_id", "")): asset
                for source in (same_page_label.get("matched_assets", []), entry.get("matched_assets", []))
                for asset in source
                if asset.get("block_id")
            }
            same_page_label["matched_assets"] = [
                assets_by_id[aid] for aid in sorted(chosen_ids) if aid in assets_by_id
            ]
            same_page_label["asset_block_ids"] = sorted(chosen_ids)
            for released_id in set(kept_asset_ids) - chosen_ids:
                released_asset = assets_by_id.get(released_id, {})
                released_key = (int(released_asset.get("page", page) or page), released_id)
                owner = asset_owners.get(released_key)
                if owner is not None and owner[:3] == ownership_identity:
                    asset_owners.pop(released_key, None)
            for aid in chosen_ids:
                asset = assets_by_id.get(aid, {})
                asset_owners[(int(asset.get("page", page) or page), aid)] = (
                    namespace,
                    label,
                    caption_identity,
                    str(same_page_label.get("legend_block_id", block_id) or block_id),
                    str(same_page_label.get("text", "") or ""),
                )
            for fld in ("flags", "group_evidence", "bridge_block_ids"):
                same_page_label[fld] = list(
                    dict.fromkeys([*same_page_label.get(fld, []), *entry.get(fld, [])])
                )
            boxes = [
                a.get("bbox")
                for a in same_page_label.get("matched_assets", [])
                if len(a.get("bbox") or []) >= 4
            ]
            if boxes:
                same_page_label["cluster_bbox"] = cluster_bbox(boxes)
            same_page_label["asset_pages"] = sorted(
                {int(a.get("page", page) or page) for a in same_page_label.get("matched_assets", [])}
            )
            base_group = str(
                same_page_label.get("group_id")
                or same_page_label.get("group_identity")
                or ",".join(kept_asset_ids)
            )
            merged_groups = same_page_label.setdefault("merged_group_ids", [])
            for gid in (base_group, group):
                if gid and gid not in merged_groups:
                    merged_groups.append(gid)
            if entry.get("settlement_type") in {"composite_parent", "sidecar"}:
                same_page_label["settlement_type"] = entry["settlement_type"]
            continue

        if not label:
            base_id = (
                f"figure_{namespace}_p{page:03d}_b{re.sub(r'[^a-zA-Z0-9_-]+', '-', block_id) or 'unknown'}"
            )
        else:
            prefix = marker["prefix"]
            numeric_label = label[len(prefix) :] if prefix and label.startswith(prefix) else label
            numeric_match = re.fullmatch(r"(\d+)([A-Za-z]?)", numeric_label)
            if numeric_match:
                suffix = "" if numeric_match.group(2) == "A" else numeric_match.group(2)
                base_id = (
                    format_figure_id(
                        namespace, int(numeric_match.group(1)), alpha_prefix=marker["alpha_prefix"]
                    )
                    + suffix
                )
            else:
                id_prefix = {
                    "main": "figure_",
                    "supplementary": "figure_s",
                    "extended_data": "figure_ed",
                    "appendix": f"figure_{(marker['alpha_prefix'] or 'x').lower()}",
                }.get(namespace, f"figure_{namespace}_")
                parts = re.split(r"[.-]", numeric_label)
                if parts and parts[0].isdigit():
                    parts[0] = f"{int(parts[0]):03d}"
                base_id = id_prefix + "_".join(parts)

        anchor = (page, block_id)
        figure_id = base_id
        if figure_id in used_ids:
            previous_anchor = used_ids[figure_id]
            if previous_anchor == anchor:
                previous = next(item for item in kept if item.get("figure_id") == figure_id)
                conflicts.append(
                    {
                        "type": "identity_conflict",
                        "status": "HOLD",
                        "figure_label": label,
                        "figure_namespace": namespace,
                        "legend_block_id": block_id,
                        "reason": "same_identity_anchor_claimed_by_competing_objects",
                        "kept_asset_block_ids": sorted(
                            {
                                str(a.get("block_id", ""))
                                for a in previous.get("matched_assets", [])
                                if a.get("block_id")
                            }
                        ),
                        "conflicting_asset_block_ids": asset_ids,
                    }
                )
                continue
            suffix_block = re.sub(r"[^a-zA-Z0-9_-]+", "-", block_id) or "unknown"
            figure_id = f"{base_id}_p{page:03d}_b{suffix_block}"
            conflicts.append(
                {
                    "type": "identity_conflict",
                    "status": "CONFLICT",
                    "figure_label": label,
                    "figure_namespace": namespace,
                    "kept_figure_id": base_id,
                    "figure_id": figure_id,
                    "first_anchor": {"page": previous_anchor[0], "legend_block_id": previous_anchor[1]},
                    "conflicting_anchor": {"page": page, "legend_block_id": block_id},
                }
            )
        entry["figure_id"] = figure_id
        entry["claims"] = [claim_record(entry, asset_ids)]
        used_ids[figure_id] = anchor
        kept.append(entry)
        for aid in asset_ids:
            asset_owners[(asset_pages.get(aid, page), aid)] = (
                namespace,
                label,
                caption_identity,
                block_id,
                str(entry.get("text", "") or ""),
            )
        if label:
            bases.setdefault((namespace, label), entry)

    kept.sort(key=lambda item: (bool(item.get("is_continuation")), original_positions[id(item)]))
    figure_inventory["matched_figures"] = kept
    figure_inventory["official_figure_count"] = len(kept)


def _looks_like_internal_figure_label(text: str) -> bool:
    stripped = " ".join(text.split())
    if len(stripped) < 6 or len(stripped) > 200:
        return False
    if not _INTERNAL_FIGURE_LABEL_PATTERN.match(stripped):
        return False
    lower = stripped.lower()
    return not re.match(
        r"^(?:figure|fig\.?)\s+\d+\s+(?:shows|showed|demonstrates|illustrates|indicates)\b", lower
    )


def _needs_asset_internal_figure_number_recovery(fig: dict[str, Any]) -> bool:
    if fig.get("figure_number") is not None:
        return False
    figure_id = str(fig.get("figure_id") or "")
    is_synthetic = figure_id.startswith("synthetic_figure")
    is_unknown = figure_id.startswith("figure_unknown")
    if not is_synthetic and not is_unknown:
        return False
    if is_synthetic:
        flags = set(fig.get("flags") or [])
        if not ("bbox_only_asset" in flags or "synthetic_vector_asset" in flags):
            return False
    text = str(fig.get("text") or "").strip()
    if not text:
        return False
    lower = text.lower()
    return (
        bool(_FIGURE_DESCRIPTION_OPENING.match(text))
        or lower.startswith("this figure ")
        or lower.startswith("the figure ")
    )


def _line_inside_or_overlaps_asset(line_bbox: list[float], asset_bbox: list[float]) -> bool:
    lx1, ly1, lx2, ly2 = line_bbox
    ax1, ay1, ax2, ay2 = asset_bbox
    line_area = max(1e-6, (lx2 - lx1) * (ly2 - ly1))
    inter = max(0.0, min(lx2, ax2) - max(lx1, ax1)) * max(0.0, min(ly2, ay2) - max(ly1, ay1))
    cx = (lx1 + lx2) / 2.0
    cy = (ly1 + ly2) / 2.0
    return (ax1 <= cx <= ax2 and ay1 <= cy <= ay2) or (inter / line_area) >= 0.7


def _asset_edge_band_score(line_bbox: list[float], asset_bbox: list[float]) -> float:
    lx1, ly1, lx2, ly2 = line_bbox
    ax1, ay1, ax2, ay2 = asset_bbox
    asset_w = max(1e-6, ax2 - ax1)
    asset_h = max(1e-6, ay2 - ay1)
    if ((lx2 - lx1) * (ly2 - ly1)) / (asset_w * asset_h) > 0.15:
        return 0.0
    cx = (lx1 + lx2) / 2.0
    cy = (ly1 + ly2) / 2.0
    edge_dist = min(
        abs(cx - ax1) / asset_w,
        abs(cx - ax2) / asset_w,
        abs(cy - ay1) / asset_h,
        abs(cy - ay2) / asset_h,
    )
    if edge_dist <= 0.08:
        return 1.0
    if edge_dist <= 0.15:
        return 0.7
    if edge_dist <= 0.25:
        return 0.4
    return 0.0


def _recover_asset_internal_figure_number(
    pdf_lines: list[dict[str, Any]],
    asset: dict[str, Any],
    existing_numbers: set[tuple[str, Any]],
) -> dict[str, Any] | None:
    ab = asset.get("bbox")
    if not ab or len(ab) < 4:
        return None
    candidates: list[dict[str, Any]] = []
    for line in pdf_lines:
        lb = line.get("bbox")
        if not lb or len(lb) < 4 or not _line_inside_or_overlaps_asset(lb, ab):
            continue
        text = str(line.get("text") or "").strip()
        if not text or not _looks_like_internal_figure_label(text):
            continue
        m = _INTERNAL_FIGURE_LABEL_PATTERN.match(" ".join(text.split()))
        if m:
            number = int(float(m.group(1)))
            edge_score = _asset_edge_band_score(lb, ab)
            if edge_score > 0:
                candidates.append(
                    {
                        "figure_namespace": "figure",
                        "figure_number": number,
                        "text": text,
                        "bbox": lb,
                        "edge_score": edge_score,
                    }
                )
    if not candidates or len({(c["figure_namespace"], c["figure_number"]) for c in candidates}) > 1:
        return None
    best = max(candidates, key=lambda c: c["edge_score"])
    ns, number = best["figure_namespace"], best["figure_number"]
    if (ns, number) in existing_numbers:
        return None
    return {"figure_namespace": ns, "figure_number": number, "text": best["text"], "bbox": best["bbox"]}


def _recover_missing_figure_numbers_from_assets(
    inventory: dict[str, Any],
    page_pdf_lines_by_page: dict[int, list[dict[str, Any]]] | None,
) -> None:
    if not page_pdf_lines_by_page:
        return
    matched = inventory.setdefault("matched_figures", [])
    for idx, fig in enumerate(matched):
        if not _needs_asset_internal_figure_number_recovery(fig):
            continue
        page = resource_page(fig) or 0
        page_lines = page_pdf_lines_by_page.get(page, [])
        if not page_lines:
            continue
        existing_numbers = {
            (other.get("figure_namespace") or "figure", other.get("figure_number"))
            for j, other in enumerate(matched)
            if j != idx and other.get("figure_number") is not None
        }
        assets = [a for a in (fig.get("matched_assets") or []) if len(a.get("bbox") or []) >= 4]
        recovered = None
        for asset in assets:
            recovered = _recover_asset_internal_figure_number(page_lines, asset, existing_numbers)
            if recovered is not None:
                break
        if recovered is None:
            continue
        number = recovered["figure_number"]
        ns = recovered["figure_namespace"]
        fig["figure_namespace"] = ns
        fig["figure_number"] = number
        fig["figure_id"] = format_figure_id(ns, number)
        fig["recovered_label_text"] = recovered["text"]
        fig["recovered_label_bbox"] = recovered["bbox"]
        fig["figure_number_source"] = "asset_internal_pdf_line"
        fig["flags"] = list(
            dict.fromkeys((fig.get("flags") or []) + ["figure_number_recovered_from_asset_text"])
        )


def _recover_figure_heading_prefix(
    block: dict[str, Any],
    page_pdf_lines_by_page: dict[int, list[dict[str, Any]]],
) -> str | None:
    page = resource_page(block) or 0
    pdf_lines = page_pdf_lines_by_page.get(page)
    if not pdf_lines:
        return None
    block_text = str(block.get("text", "") or "").strip()
    if not block_text or len(block_text) < 20:
        return None
    sorted_lines = sorted(pdf_lines, key=lambda line: (line.get("bbox") or [0, 0, 0, 0])[1])
    for i, line in enumerate(sorted_lines):
        line_text = str(line.get("text", "") or "").strip()
        m = _FIGURE_NUMBER_PATTERN.match(line_text)
        if not m or m.start() != 0 or len(line_text) > 40 or i + 1 >= len(sorted_lines):
            continue
        next_text = str(sorted_lines[i + 1].get("text", "") or "").strip()
        if len(next_text) < 10:
            continue
        common = 0
        for a, b in zip(next_text.lower(), block_text.lower(), strict=False):
            if a == b:
                common += 1
            else:
                break
        if common >= 15:
            return line_text + "\n" + block_text
    return None


def build_figure_inventory(
    structured_blocks: list[dict[str, Any]],
    page_width: float = 1200.0,
    page_pdf_lines_by_page: dict[int, list[dict[str, Any]]] | None = None,
    *,
    arbiter: Any = None,
) -> dict[str, Any]:
    """Build vnext figure inventory with corrected post-pass ordering (Bug Fix #1).

    Ordering invariant:
      1. Pairing passes through ``CrossPageSettlementPass``
      2. Ghost suppression (``_suppress_ghost_matched_figures``)
      3. Asset-internal figure number recovery
      4. ``CrossPageCompletenessPass`` (claims assets in ``OwnershipLedger``!)
      5. ``_finalize_figure_identities``
      6. ``FinalAccountingPass`` (computes final completeness & checks ledger invariants)
    """
    if page_pdf_lines_by_page:
        for block in structured_blocks:
            if match_role(block) in {"figure_caption", "figure_caption_candidate"}:
                text = str(block.get("text", "") or "")
                if extract_figure_number(text) is None:
                    recovered = _recover_figure_heading_prefix(block, page_pdf_lines_by_page)
                    if recovered:
                        block["text"] = recovered

    corpus = FigureCorpus.from_blocks(structured_blocks, page_width=page_width)
    candidate_index = FigureCandidateIndex.from_corpus(corpus, arbiter=arbiter)
    state = PairingState(
        corpus=corpus,
        candidate_index=candidate_index,
        ledger=OwnershipLedger(),
        arbiter=arbiter,
    )
    state._match_pre_enricher = enrich_figure_match_rotation

    reports = run_pairing_passes(
        state,
        [
            ContinuationCaptionPass,
            PrimarySamePagePass,
            CompositeParentPass,
            SidecarPass,
            LocatorBridgePass,
            CrossPageReservationPass,
            LegendBundlePass,
            GroupSequentialPass,
            ClassicSequentialPass,
            UnresolvedClusterConsolidation,
            CrossPageSettlementPass,
        ],
    )

    kept_matches, suppressed_matches = _suppress_ghost_matched_figures(
        state.matches, structured_blocks
    )
    if suppressed_matches:
        logger.info("Figure inventory: suppressed %d ghost matched entries", len(suppressed_matches))
        state.matches[:] = kept_matches

    if page_pdf_lines_by_page:
        _recover_missing_figure_numbers_from_assets(
            {"matched_figures": state.matches}, page_pdf_lines_by_page
        )

    if arbiter is not None and getattr(arbiter, "mode", "off") == "hybrid":
        reports.append(CrossPageCompletenessPass().run(state))

    identity_view: dict[str, Any] = {
        "matched_figures": state.matches,
        "held_figures": state.holds,
        "unmatched_legends": [],
        "figure_legends": candidate_index.deduped_legends,
        "identity_conflicts": [],
    }
    _finalize_figure_identities(identity_view)
    state.matches[:] = identity_view["matched_figures"]
    state.holds[:] = identity_view["held_figures"]

    # Run FinalAccountingPass LAST so state.completeness & ledger invariants reflect all matches
    reports.append(FinalAccountingPass().run(state))

    matched_ids: set[tuple[Any, str]] = set()
    for m in state.matches:
        lid = m.get("legend_block_id")
        if not lid:
            continue
        mp = m.get("legend_page")
        if mp is None:
            mp = m.get("page")
        matched_ids.add((mp, str(lid)))

    extra_unmatched_by_key = {
        (u.get("page"), str(u.get("block_id", ""))): u
        for u in identity_view.get("unmatched_legends", [])
    }
    unmatched_legends = [
        b
        for b in candidate_index.deduped_legends
        if (resource_page(b), str(b.get("block_id", ""))) not in matched_ids
    ]
    seen_unmatched = {(resource_page(b), str(b.get("block_id", ""))) for b in unmatched_legends}
    for key, u in extra_unmatched_by_key.items():
        if key not in matched_ids and key not in seen_unmatched:
            unmatched_legends.append(u)

    result: dict[str, Any] = {
        "pipeline_mode": "vnext",
        "matched_figures": list(state.matches),
        "ambiguous_figures": [],
        "unmatched_legends": unmatched_legends,
        "unmatched_assets": [
            a
            for a in corpus.raw_assets
            if (ap := resource_page(a)) is not None
            and state.ledger.owner_of_asset(page=ap, block_id=str(a.get("block_id", ""))) is None
        ],
        "unresolved_clusters": list(state.unresolved),
        "unlabeled_figures": list((state.completeness or {}).get("unlabeled_figures", []) or []),
        "held_figures": [*candidate_index.held_legends, *state.holds],
        "rejected_legends": list(candidate_index.rejected_legends),
        "page_ledger": {},
        "residual_ledger": {},
        "local_pairing_hypotheses": [],
        "pass_reports": [asdict(r) for r in reports],
        "association_reservations": list(state.reservations),
        "identity_conflicts": identity_view["identity_conflicts"],
        "official_figure_count": identity_view.get("official_figure_count", len(state.matches)),
        "completeness": state.completeness
        or {
            "total_numbered_legends": len(candidate_index.deduped_legends),
            "accounted_for": len(state.matches),
            "details": [],
        },
        "ledger_snapshot": to_dict(state.ledger.to_ir_snapshot()),
    }
    return result


# ── Cross-type Conflict Arbitration & Role Writeback ────────────────────────


def _collect_matched_figure_asset_ids_from_list(matched_figures: list[dict[str, Any]]) -> set[tuple[int, str]]:
    consumed: set[tuple[int, str]] = set()
    for fig in matched_figures:
        fig_page = resource_page(fig) or 0
        asset_pages = [int(p) for p in (fig.get("asset_pages") or []) if p is not None]
        for asset in fig.get("matched_assets", []) or []:
            bid = str(asset.get("block_id") or "")
            if not bid:
                continue
            ap = (resource_page(asset) or 0) or fig_page
            if ap > 0:
                consumed.add((ap, bid))
        for bid_raw in fig.get("asset_block_ids", []) or []:
            bid = str(bid_raw or "")
            if not bid:
                continue
            if len(asset_pages) == 1:
                consumed.add((asset_pages[0], bid))
            elif fig_page > 0:
                consumed.add((fig_page, bid))
    return consumed


def _collect_figure_owned_asset_ids(figure_inventory: dict[str, Any]) -> set[tuple[int, str]]:
    return _collect_matched_figure_asset_ids_from_list(figure_inventory.get("matched_figures", []) or [])


def _collect_table_owned_asset_ids(table_inventory: dict[str, Any]) -> set[tuple[int, str]]:
    owned: set[tuple[int, str]] = set()
    for table in table_inventory.get("tables", []):
        if not table.get("has_asset"):
            continue
        owned.update(_table_asset_keys(table))
    return owned


def _table_ownership_strength(table: dict[str, Any]) -> tuple[int, int]:
    explicit = 1 if str(table.get("caption_text") or "").lower().startswith("table") else 0
    strong = 1 if str(table.get("match_status") or "") == "matched" else 0
    return (explicit, strong)


def _figure_ownership_strength(fig: dict[str, Any]) -> tuple[int, int]:
    text = str(fig.get("text") or "")
    explicit = 1 if text.lower().startswith(("figure", "fig.")) else 0
    strong = 1 if float((fig.get("match_score") or {}).get("score", 0.0) or 0.0) >= 0.70 else 0
    return (explicit, strong)


def _blocks_by_key(structured: list[dict[str, Any]]) -> dict[tuple[int, str], dict[str, Any]]:
    by_key: dict[tuple[int, str], dict[str, Any]] = {}
    for block in structured:
        page = resource_page(block)
        if page is not None:
            by_key.setdefault((page, str(block.get("block_id", ""))), block)
    return by_key


def _block_bbox(block: dict[str, Any] | None) -> list[float] | None:
    if not block:
        return None
    bbox = block.get("bbox") or block.get("block_bbox") or []
    return list(bbox) if len(bbox) >= 4 else None


def _edge_gap(caption: dict[str, Any] | None, asset: dict[str, Any] | None, page_height: float) -> float | None:
    cap_box = _block_bbox(caption)
    asset_box = _block_bbox(asset)
    if cap_box is None or asset_box is None or page_height <= 0:
        return None
    gap = max(0.0, asset_box[1] - cap_box[3], cap_box[1] - asset_box[3])
    return gap / page_height


def _is_table_kind(block: dict[str, Any]) -> bool:
    role = str(block.get("role") or "").lower()
    raw_label = str(block.get("raw_label") or "").lower()
    return role in {"table_html", "table_asset"} or raw_label in {"table", "table_image"}


def _table_asset_snapshot(table: dict[str, Any]) -> dict[str, Any]:
    return {fld: table.get(fld) for fld in _TABLE_ASSET_FIELDS}


def _migrate_table_asset(
    table: dict[str, Any],
    asset_block: dict[str, Any],
    caption_block: dict[str, Any] | None,
    *,
    page: int,
    evidence: dict[str, Any],
    reason: str,
) -> None:
    before = _table_asset_snapshot(table)
    old_block_id = str(table.get("asset_block_id", ""))
    new_block_id = str(asset_block.get("block_id", ""))
    bbox = list(asset_block.get("bbox") or [])
    is_continuation = bool(table.get("is_continuation"))

    score = (
        score_table_match(caption_block, asset_block, is_continuation=is_continuation)
        if caption_block
        else {"score": 0.0, "matched_asset_id": new_block_id, "decision": "reassigned", "evidence": []}
    )
    score["decision"] = "reassigned_after_conflict"
    score["previous_asset_block_id"] = old_block_id

    render_bbox = None
    render_rotation_deg = 0
    rotation = table_has_rotated_content(asset_block)
    if rotation:
        caption_bbox = list((caption_block or {}).get("bbox") or [])
        if len(caption_bbox) >= 4 and len(bbox) >= 4:
            render_bbox = [
                min(caption_bbox[0], bbox[0]),
                min(caption_bbox[1], bbox[1]),
                max(caption_bbox[2], bbox[2]),
                max(caption_bbox[3], bbox[3]),
            ]
            render_rotation_deg = rotation

    consumed = [bid for bid in (table.get("consumed_block_ids") or []) if str(bid) != old_block_id]
    if new_block_id and new_block_id not in {str(bid) for bid in consumed}:
        consumed.append(new_block_id)

    table.update(
        {
            "asset_block_id": new_block_id,
            "asset_bbox": bbox,
            "assistive_text": str(asset_block.get("text") or ""),
            "segments": [
                {
                    "page": page,
                    "asset_block_id": new_block_id,
                    "asset_bbox": bbox,
                    "is_continuation": is_continuation,
                }
            ],
            "render_bbox": render_bbox,
            "render_rotation_deg": render_rotation_deg,
            "match_score": score,
            "match_status": (
                "matched" if float(score.get("score", 0.0) or 0.0) >= 0.6 else "matched_low_confidence"
            ),
            "consumed_block_ids": consumed,
            "bridge_block_ids": [
                bid for bid in (table.get("bridge_block_ids") or []) if str(bid) != old_block_id
            ],
            "has_asset": True,
        }
    )
    table["asset_switch"] = {
        "reason": reason,
        "from": before,
        "to": _table_asset_snapshot(table),
        "evidence": evidence,
    }


def _withdraw_table_asset(
    table: dict[str, Any],
    *,
    old_block_id: str,
    evidence: dict[str, Any],
    reason: str,
) -> None:
    before = _table_asset_snapshot(table)
    table.update(
        {
            "asset_block_id": "",
            "asset_bbox": [],
            "assistive_text": "",
            "segments": [],
            "render_bbox": None,
            "render_rotation_deg": 0,
            "match_score": {
                "score": 0.0,
                "matched_asset_id": "",
                "decision": "withdrawn_after_conflict",
                "previous_asset_block_id": old_block_id,
                "evidence": [reason],
            },
            "match_status": "ambiguous",
            "consumed_block_ids": [
                bid for bid in (table.get("consumed_block_ids") or []) if str(bid) != old_block_id
            ],
            "bridge_block_ids": [
                bid for bid in (table.get("bridge_block_ids") or []) if str(bid) != old_block_id
            ],
            "has_asset": False,
        }
    )
    table["asset_switch"] = {
        "reason": reason,
        "from": before,
        "to": _table_asset_snapshot(table),
        "evidence": evidence,
    }


def _continuous_cross_type_evidence(
    fig: dict[str, Any],
    table: dict[str, Any],
    asset_id: tuple[int, str],
    structured: list[dict[str, Any]] | None,
) -> dict[str, Any] | None:
    """Continuous figure-vs-table evidence for one contested asset (None without asset block)."""
    if not structured:
        return None
    blocks = _blocks_by_key(structured)
    page, asset_block_id = asset_id
    asset = blocks.get((page, str(asset_block_id)))
    if asset is None:
        return None
    height = float(asset.get("page_height", 0) or 0)
    fig_page = int(fig.get("legend_page") or resource_page(fig) or 0)
    figure_caption = blocks.get((fig_page, str(fig.get("legend_block_id", "")))) or fig
    table_caption = blocks.get((resource_page(table) or 0, str(table.get("caption_block_id", "")))) or table
    fig_text = str((figure_caption.get("text") if isinstance(figure_caption, dict) else "") or fig.get("text") or "")
    tbl_text = str(
        (table_caption.get("text") if isinstance(table_caption, dict) else "")
        or table.get("caption_text")
        or ""
    )
    fig_score = max(0.0, min(1.0, float((fig.get("match_score") or {}).get("score", 0.0) or 0.0)))
    tbl_score = max(0.0, min(1.0, float((table.get("match_score") or {}).get("score", 0.0) or 0.0)))
    fig_ev = fig_score
    tbl_ev = tbl_score
    if fig_text.strip().lower().startswith(("figure", "fig.", "fig ")):
        fig_ev += 0.15
    if tbl_text.strip().lower().startswith(("table", "extended data table", "extended table")):
        tbl_ev += 0.15
    raw_label = str(asset.get("raw_label") or "").lower()
    role = str(asset.get("role") or "").lower()
    if raw_label in {"table", "table_image"} or role in {"table_html", "table_asset"}:
        tbl_ev += 0.25
    if raw_label in {"chart", "figure", "figure_title"} or role == "figure_asset":
        fig_ev += 0.20
    hint = str(asset.get("asset_family_hint") or "")
    if hint == "table_like":
        tbl_ev += 0.20
    elif hint == "figure_like":
        fig_ev += 0.20
    p_table = asset_is_table_probability(asset)
    if p_table:
        tbl_ev += 0.30 * p_table
    if (
        asset.get("_asset_is_table_scored")
        and raw_label not in {"table", "table_image"}
        and role not in {"table_html", "table_asset"}
        and not asset.get("_has_vector_table")
    ):
        fig_ev += 0.35 * (1.0 - p_table)
    for caption, is_table in ((figure_caption, False), (table_caption, True)):
        gap = _edge_gap(caption if isinstance(caption, dict) else None, asset, height)
        prox = 0.20 * max(0.0, 1.0 - gap / 0.25) if gap is not None else 0.0
        xov = 0.0
        cb = _block_bbox(caption if isinstance(caption, dict) else None)
        ab = _block_bbox(asset)
        if cb and ab:
            overlap = max(0.0, min(cb[2], ab[2]) - max(cb[0], ab[0]))
            denom = max(1e-6, min(cb[2] - cb[0], ab[2] - ab[0]))
            xov = 0.15 * min(1.0, overlap / denom)
        if is_table:
            tbl_ev += prox + xov
        else:
            fig_ev += prox + xov
    return {
        "figure_evidence": round(fig_ev, 4),
        "table_evidence": round(tbl_ev, 4),
        "figure_gap": _edge_gap(figure_caption if isinstance(figure_caption, dict) else None, asset, height),
        "table_gap": _edge_gap(table_caption if isinstance(table_caption, dict) else None, asset, height),
    }


def _cross_type_arbitration(
    fig: dict[str, Any],
    table: dict[str, Any],
    asset_id: tuple[int, str],
    structured: list[dict[str, Any]],
    figure_inventory: dict[str, Any],
    table_inventory: dict[str, Any],
) -> dict[str, Any] | None:
    blocks = _blocks_by_key(structured)
    page, asset_block_id = asset_id
    asset = blocks.get((page, str(asset_block_id)))
    if asset is None:
        return None
    height = float(asset.get("page_height", 0) or 0)
    figure_caption = blocks.get((resource_page(fig) or 0, str(fig.get("legend_block_id", ""))))
    table_caption = blocks.get((resource_page(table) or 0, str(table.get("caption_block_id", ""))))
    figure_gap = _edge_gap(figure_caption, asset, height)
    table_gap = _edge_gap(table_caption, asset, height)
    cont = _continuous_cross_type_evidence(fig, table, asset_id, structured)
    if figure_gap is None or table_gap is None:
        return None
    if cont is not None:
        cont_evidence = {
            "figure_evidence": cont["figure_evidence"],
            "table_evidence": cont["table_evidence"],
            "figure_gap": round(figure_gap, 4),
            "table_gap": round(table_gap, 4),
        }
        if float(cont["table_evidence"]) > float(cont["figure_evidence"]) + 0.03:
            return {
                "page": page,
                "block_id": str(asset_block_id),
                "winner": "table",
                "table_reassigned_to": None,
                "evidence": cont_evidence,
            }
        if abs(float(cont["table_evidence"]) - float(cont["figure_evidence"])) <= 0.03:
            return None
    close, far = 0.05, 0.12
    if not (min(figure_gap, table_gap) <= close and max(figure_gap, table_gap) >= far):
        return None
    if figure_gap > table_gap:
        return None

    figure_owned = _collect_figure_owned_asset_ids(figure_inventory)
    table_owned = _collect_table_owned_asset_ids(table_inventory)
    candidates: list[tuple[float, str]] = []
    for block in structured:
        block_page = resource_page(block)
        if block_page != page or not _is_table_kind(block):
            continue
        candidate_key = asset_page_id(page, block.get("block_id", ""))
        if candidate_key is None or candidate_key in figure_owned or candidate_key in table_owned:
            continue
        gap = _edge_gap(table_caption, block, height)
        if gap is not None and gap <= close:
            candidates.append((gap, str(block.get("block_id", ""))))
    candidates.sort()
    evidence = {"figure_gap": round(figure_gap, 4), "table_gap": round(table_gap, 4)}
    if len(candidates) == 1:
        target_block = blocks.get((page, candidates[0][1]))
        if target_block is not None and table_caption is not None:
            _migrate_table_asset(
                table,
                target_block,
                table_caption,
                page=page,
                evidence=evidence,
                reason="cross_type_conflict_table_asset_reassigned",
            )
            return {
                "page": page,
                "block_id": str(asset_block_id),
                "winner": "figure",
                "table_reassigned_to": candidates[0][1],
                "evidence": evidence,
            }
    _withdraw_table_asset(
        table,
        old_block_id=str(asset_block_id),
        evidence=evidence,
        reason="cross_type_conflict_no_unique_table_asset",
    )
    return {
        "page": page,
        "block_id": str(asset_block_id),
        "winner": "figure",
        "table_reassigned_to": None,
        "evidence": evidence,
    }


def _table_asset_keys(table: dict[str, Any]) -> list[tuple[int, str]]:
    """Collect all ``(page, block_id)`` keys owned by ``table`` across primary + segment refs."""
    keys: list[tuple[int, str]] = []
    seen: set[tuple[int, str]] = set()
    abid = table.get("asset_block_id")
    if abid and table.get("has_asset", True):
        segs = table.get("segments") or []
        seg_page = segs[0].get("page") if segs and isinstance(segs[0], dict) else None
        raw_ap = table.get("asset_page")
        ap = int(raw_ap) if raw_ap is not None else (int(seg_page) if seg_page is not None else (resource_page(table) or 0))
        key = (ap, str(abid))
        keys.append(key)
        seen.add(key)
    for seg in table.get("segments") or ():
        if not isinstance(seg, dict):
            continue
        sbid = seg.get("asset_block_id")
        if not sbid:
            continue
        sp = seg.get("page") if seg.get("page") is not None else resource_page(table)
        key = (int(sp or 0), str(sbid))
        if key not in seen:
            keys.append(key)
            seen.add(key)
    return keys


def _strip_asset_from_figure(
    fig: dict[str, Any],
    target_key: tuple[int, str],
) -> bool:
    """Remove ``target_key`` from ``fig``; return True if ``fig`` still owns >=1 asset."""
    default_page = _figure_asset_page(fig)
    remaining_assets: list[dict[str, Any]] = []
    for asset in fig.get("matched_assets") or ():
        if not isinstance(asset, dict):
            continue
        bid = str(asset.get("block_id") or "")
        ap = int(asset.get("page") if asset.get("page") is not None else default_page)
        if (ap, bid) == target_key:
            continue
        remaining_assets.append(asset)
    fig["matched_assets"] = remaining_assets

    fig_page = resource_page(fig) or 0
    asset_pages = [int(p) for p in (fig.get("asset_pages") or ()) if p is not None]
    default_id_page = asset_pages[0] if len(asset_pages) == 1 else fig_page
    remaining_ids: list[str] = []
    if remaining_assets:
        remaining_ids = [str(a.get("block_id")) for a in remaining_assets if a.get("block_id") is not None]
    else:
        for bid_raw in fig.get("asset_block_ids") or ():
            bid = str(bid_raw or "")
            if not bid:
                continue
            if (default_id_page, bid) == target_key:
                continue
            remaining_ids.append(bid)
    fig["asset_block_ids"] = list(dict.fromkeys(remaining_ids))

    if fig.get("consumed_block_ids"):
        fig["consumed_block_ids"] = [
            bid
            for bid in fig["consumed_block_ids"]
            if (default_id_page, str(bid)) != target_key
        ]

    boxes = [
        a["bbox"]
        for a in remaining_assets
        if isinstance(a.get("bbox"), list) and len(a["bbox"]) >= 4
    ]
    if boxes:
        fig["cluster_bbox"] = cluster_bbox(boxes)
    elif not remaining_ids:
        fig["cluster_bbox"] = []
    if remaining_assets:
        fig["asset_pages"] = sorted(
            {int(a.get("page") or default_page) for a in remaining_assets if (a.get("page") or default_page)}
        )
    return bool(remaining_assets or fig["asset_block_ids"])


def _strip_key_from_aux_inventories(
    asset_key: tuple[int, str],
    winner: str,
    figure_inventory: dict[str, Any],
    table_inventory: dict[str, Any],
) -> None:
    """Strip an arbitrated asset from unmatched/held/ambiguous buckets and losing ledger snapshot."""
    pg, bid = asset_key
    for bucket_name in ("unmatched_assets", "ambiguous_figures", "held_figures"):
        bucket = figure_inventory.get(bucket_name)
        if not isinstance(bucket, list):
            continue
        if bucket_name == "unmatched_assets":
            figure_inventory[bucket_name] = [
                a
                for a in bucket
                if (int(resource_page(a) or 0), str(a.get("block_id", ""))) != asset_key
            ]
        else:
            for item in bucket:
                if isinstance(item, dict) and (item.get("matched_assets") or item.get("asset_block_ids")):
                    _strip_asset_from_figure(item, asset_key)

    for bucket_name in ("unmatched_assets", "ambiguous_tables", "held_tables"):
        bucket = table_inventory.get(bucket_name)
        if not isinstance(bucket, list):
            continue
        if bucket_name == "unmatched_assets":
            table_inventory[bucket_name] = [
                a
                for a in bucket
                if (int(resource_page(a) or 0), str(a.get("block_id", ""))) != asset_key
            ]
        else:
            for item in bucket:
                if isinstance(item, dict) and asset_key in _table_asset_keys(item):
                    _withdraw_table_asset(
                        item,
                        old_block_id=bid,
                        evidence={"winner": winner},
                        reason=f"stripped_after_{winner}_win",
                    )

    ledger_key = f"{pg}:{bid}"
    losing_inv = table_inventory if winner == "figure" else figure_inventory
    snap = losing_inv.get("ledger_snapshot")
    if isinstance(snap, dict) and isinstance(snap.get("asset_owners"), dict):
        snap["asset_owners"].pop(ledger_key, None)


def _resolve_tie_winner(
    fig: dict[str, Any],
    table: dict[str, Any],
    asset_id: tuple[int, str],
    structured: list[dict[str, Any]] | None,
) -> str:
    """Continuous-evidence tie-breaker; defaults to figure only within epsilon 0.03."""
    cont = _continuous_cross_type_evidence(fig, table, asset_id, structured)
    if cont is not None:
        diff = float(cont["table_evidence"]) - float(cont["figure_evidence"])
        if diff > 0.03:
            return "table"
        if diff < -0.03:
            return "figure"
        return "figure"
    blocks = _blocks_by_key(structured) if structured else {}
    page, asset_block_id = asset_id
    asset = blocks.get((page, str(asset_block_id)))
    if asset is not None:
        raw_label = str(asset.get("raw_label") or "").lower()
        text_low = str(asset.get("text") or "").lower()
        if raw_label in {"table", "table_image"} and "<img" not in text_low:
            return "table"
        if raw_label in {"image", "chart", "figure", "figure_title"}:
            return "figure"
    f_score = float((fig.get("match_score") or {}).get("score", 0.0) or 0.0)
    t_score = float((table.get("match_score") or {}).get("score", 0.0) or 0.0)
    if abs(f_score - t_score) > 0.03:
        return "figure" if f_score >= t_score else "table"
    return "figure"


def resolve_media_asset_conflicts(
    figure_inventory: dict[str, Any],
    table_inventory: dict[str, Any],
    *,
    structured: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Arbitrate shared assets between figure and table inventories with zero dual-ownership."""
    resolutions: list[dict[str, Any]] = []
    tables_by_asset: dict[tuple[int, str], list[dict[str, Any]]] = {}
    for tbl in table_inventory.get("tables", []):
        if not isinstance(tbl, dict) or not tbl.get("has_asset"):
            continue
        for tkey in _table_asset_keys(tbl):
            tables_by_asset.setdefault(tkey, []).append(tbl)

    kept_figures: list[dict[str, Any]] = []
    blocks_map = _blocks_by_key(structured) if structured else {}
    losing_fig_ids: set[str] = set()
    dropped_fig_ids: set[str] = set()
    table_asset_regions: list[tuple[int, list[float]]] = []

    for fig in figure_inventory.get("matched_figures", []):
        fig_keys = sorted(_matched_asset_keys(fig))
        conflicts_for_fig = [k for k in fig_keys if k in tables_by_asset]
        if not conflicts_for_fig:
            kept_figures.append(fig)
            continue

        fig_survives = True
        for conflict_id in conflicts_for_fig:
            for table in list(tables_by_asset.get(conflict_id, [])):
                if conflict_id not in _table_asset_keys(table):
                    continue
                table_strength = _table_ownership_strength(table)
                figure_strength = _figure_ownership_strength(fig)

                winner: str | None = None
                resolution_record: dict[str, Any] | None = None
                cont = (
                    _continuous_cross_type_evidence(fig, table, conflict_id, structured)
                    if structured
                    else None
                )
                cont_diff = (
                    float(cont["table_evidence"]) - float(cont["figure_evidence"]) if cont else 0.0
                )
                if cont is not None and cont_diff > 0.03:
                    winner = "table"
                    resolution_record = {
                        "page": conflict_id[0],
                        "block_id": conflict_id[1],
                        "winner": "table",
                        "evidence": cont,
                        "reason": "continuous_cross_type_evidence",
                    }
                elif cont is not None and cont_diff < -0.03:
                    tie_fig = _cross_type_arbitration(
                        fig, table, conflict_id, structured, figure_inventory, table_inventory
                    )
                    if tie_fig is not None and str(tie_fig.get("winner") or "") == "figure":
                        winner = "figure"
                        resolution_record = tie_fig
                    else:
                        winner = "figure"
                        _withdraw_table_asset(
                            table,
                            old_block_id=conflict_id[1],
                            evidence={"continuous_evidence": cont},
                            reason="continuous_evidence_figure_wins",
                        )
                        resolution_record = {
                            "page": conflict_id[0],
                            "block_id": conflict_id[1],
                            "winner": "figure",
                            "evidence": cont,
                            "reason": "continuous_cross_type_evidence",
                        }
                elif table_strength > figure_strength:
                    winner = "table"
                    resolution_record = {
                        "page": conflict_id[0],
                        "block_id": conflict_id[1],
                        "winner": "table",
                    }
                elif figure_strength > table_strength:
                    winner = "figure"
                    _withdraw_table_asset(
                        table,
                        old_block_id=conflict_id[1],
                        evidence={"figure_strength": figure_strength, "table_strength": table_strength},
                        reason="figure_strength_exceeds_table",
                    )
                    resolution_record = {
                        "page": conflict_id[0],
                        "block_id": conflict_id[1],
                        "winner": "figure",
                    }
                else:
                    tie = (
                        _cross_type_arbitration(
                            fig, table, conflict_id, structured, figure_inventory, table_inventory
                        )
                        if structured
                        else None
                    )
                    if tie is not None:
                        winner = str(tie.get("winner") or "figure")
                        resolution_record = tie
                    else:
                        winner = _resolve_tie_winner(fig, table, conflict_id, structured)
                        if winner == "figure":
                            _withdraw_table_asset(
                                table,
                                old_block_id=conflict_id[1],
                                evidence={"tie_breaker": "cross_type_tie"},
                                reason="cross_type_conflict_tie_figure_wins",
                            )
                        resolution_record = {
                            "page": conflict_id[0],
                            "block_id": conflict_id[1],
                            "winner": winner,
                            "reason": "cross_type_tie_resolved",
                        }

                if resolution_record is not None:
                    resolutions.append(resolution_record)

                if winner == "table":
                    fig_survives = _strip_asset_from_figure(fig, conflict_id)
                    blk = blocks_map.get(conflict_id)
                    if blk is not None and blk.get("role") == "figure_asset":
                        blk["role"] = "table_html"
                        if blk.get("role_candidate") == "figure_asset":
                            blk["role_candidate"] = "table_html"
                    _fig_id = str(fig.get("figure_id") or "")
                    if _fig_id:
                        losing_fig_ids.add(_fig_id)
                        if not fig_survives:
                            dropped_fig_ids.add(_fig_id)
                    _tbl_bbox = (blk.get("bbox") if blk is not None else None) or table.get("asset_bbox") or []
                    if len(_tbl_bbox) >= 4:
                        table_asset_regions.append((int(conflict_id[0]), [float(_tbl_bbox[0]), float(_tbl_bbox[1]), float(_tbl_bbox[2]), float(_tbl_bbox[3])]))
                else:
                    tables_by_asset.pop(conflict_id, None)

                _strip_key_from_aux_inventories(conflict_id, winner, figure_inventory, table_inventory)
                if not fig_survives:
                    break

            if not fig_survives:
                break

        if fig_survives:
            kept_figures.append(fig)
        elif fig.get("legend_block_id"):
            fig["association_status"] = "HOLD"
            fig["hold_reason"] = "lost_cross_type_asset_conflict"
            figure_inventory.setdefault("held_figures", []).append(fig)
            unmatched = figure_inventory.setdefault("unmatched_legends", [])
            leg_page = int(fig.get("legend_page") or resource_page(fig) or 0)
            leg_bid = str(fig.get("legend_block_id") or "")
            if not any(
                int(u.get("page") or 0) == leg_page and str(u.get("block_id") or "") == leg_bid
                for u in unmatched
            ):
                unmatched.append({"block_id": leg_bid, "page": leg_page, "text": fig.get("text", "")})
    if structured and (losing_fig_ids or dropped_fig_ids or table_asset_regions):
        surviving_ids = {str(f.get("figure_id") or "") for f in kept_figures if f.get("figure_id")}
        for blk in structured:
            owner = str(blk.get("_object_owner_id") or "")
            if owner and owner in surviving_ids and owner not in losing_fig_ids:
                continue
            bb = blk.get("bbox") or []
            in_table_region = False
            if len(bb) >= 4:
                blk_page = resource_page(blk) or 0
                for tpg, tb in table_asset_regions:
                    if tpg == blk_page and float(bb[0]) >= tb[0] and float(bb[1]) >= tb[1] and not float(bb[2]) > tb[2] and not float(bb[3]) > tb[3]:
                        in_table_region = True
                        break
            reset_owner = bool(owner and (owner in dropped_fig_ids or (owner in losing_fig_ids and in_table_region)))
            clear_contained = bool(blk.get("_figure_contained") and in_table_region)
            if reset_owner:
                blk["_figure_contained"] = False
                for own_key in ("_object_owner_family", "_object_owner_id", "_object_owner_role", "_object_association_reason", "_object_writeback_phase", "_object_consumed"):
                    blk.pop(own_key, None)
                if str(blk.get("role") or "") == "figure_inner_text":
                    seed = str(blk.get("seed_role") or "")
                    blk["role"] = seed if seed and seed != "figure_inner_text" else "body_paragraph"
                    blk["render_default"] = True
                    blk["index_default"] = True
            elif clear_contained:
                blk["_figure_contained"] = False
                if str(blk.get("role") or "") == "figure_inner_text" and not owner:
                    blk["role"] = "body_paragraph"
                    blk["render_default"] = True
                    blk["index_default"] = True

    figure_inventory["matched_figures"] = kept_figures
    figure_inventory["official_figure_count"] = len(kept_figures)
    figure_inventory["ownership_resolutions"] = resolutions
    table_inventory["official_table_count"] = len(
        [
            t
            for t in table_inventory.get("tables", [])
            if isinstance(t, dict) and t.get("has_asset") and not t.get("is_continuation")
        ]
    )
    return resolutions


def _collect_table_withdrawals(table_inventory: dict[str, Any]) -> list[dict[str, Any]]:
    withdrawals: list[dict[str, Any]] = []
    for table in table_inventory.get("tables", []):
        switch = table.get("asset_switch") or {}
        previous = switch.get("from") or {}
        old_block_id = previous.get("asset_block_id")
        if not old_block_id or (switch.get("to") or {}).get("asset_block_id"):
            continue
        tpage = resource_page(table) or 0
        withdrawals.append(
            {
                "page": tpage,
                "block_id": str(old_block_id),
                "asset_page_id": [tpage, str(old_block_id)],
                "conflict_type": "ownership_withdrawn",
                "owners": ["figure"],
                "caption_block_id": str(table.get("caption_block_id", "")),
                "reason": switch.get("reason", ""),
            }
        )
    return withdrawals


def _build_ownership_conflicts(
    figure_inventory: dict[str, Any], table_inventory: dict[str, Any]
) -> list[dict[str, Any]]:
    figure_owned = _collect_figure_owned_asset_ids(figure_inventory)
    table_owned = _collect_table_owned_asset_ids(table_inventory)
    conflicts: list[dict[str, Any]] = []
    for page, block_id in sorted(figure_owned & table_owned):
        conflicts.append(
            {
                "asset_page_id": (page, block_id),
                "page": page,
                "block_id": block_id,
                "conflict_type": "ownership_conflict",
                "owners": ["figure", "table"],
            }
        )
    return conflicts


def attach_ownership_conflicts(figure_inventory: dict[str, Any], table_inventory: dict[str, Any]) -> None:
    figure_inventory["ownership_conflicts"] = _build_ownership_conflicts(figure_inventory, table_inventory)
    withdrawals = _collect_table_withdrawals(table_inventory)
    if withdrawals:
        figure_inventory["ownership_withdrawals"] = withdrawals


def write_back_figure_roles(inventory: dict[str, Any], structured_blocks: list[dict[str, Any]]) -> None:
    """Update structured block roles for matched figures from media_asset to figure_asset."""
    for figure in inventory.get("matched_figures", []):
        asset_pages = [p for p in (figure.get("asset_pages") or []) if p is not None]
        default_page = asset_pages[0] if len(asset_pages) == 1 else figure.get("page")
        for asset in figure.get("matched_assets", []):
            asset_bid = asset.get("block_id")
            if not asset_bid:
                continue
            asset_page = asset.get("page") or default_page
            for block in structured_blocks:
                if block.get("block_id") == asset_bid and resource_page(block) == asset_page:
                    if block.get("role") in {"media_asset", "figure_asset"}:
                        block["role"] = "figure_asset"
                    if block.get("role_candidate") in {"media_asset", "figure_asset"}:
                        block["role_candidate"] = "figure_asset"
                    break


def _container_area_ok(container_bbox: list[float], page_width: float, page_height: float) -> bool:
    if len(container_bbox) < 4 or page_width <= 0 or page_height <= 0:
        return False
    cw = container_bbox[2] - container_bbox[0]
    ch = container_bbox[3] - container_bbox[1]
    page_area = max(1e-6, page_width * page_height)
    if cw * ch >= page_area * 0.65:
        return False
    return not (cw >= page_width * 0.98 and ch >= page_height * 0.45)


def _is_contained(block_bbox: list[float], region_bbox: list[float]) -> bool:
    bx1, by1, bx2, by2 = block_bbox
    rx1, ry1, rx2, ry2 = region_bbox
    block_w = bx2 - bx1
    region_w = rx2 - rx1
    if block_w > region_w * 0.95:
        return False
    cx = (bx1 + bx2) / 2.0
    cy = (by1 + by2) / 2.0
    if not (rx1 <= cx <= rx2 and ry1 <= cy <= ry2):
        return False
    overlap = max(0.0, min(bx2, rx2) - max(bx1, rx1)) * max(0.0, min(by2, ry2) - max(by1, ry1))
    block_area = max(1e-6, block_w * (by2 - by1))
    return overlap / block_area >= 0.85


def _container_has_media_asset(container_bbox: list[float], page_blocks: list[dict[str, Any]]) -> bool:
    for block in page_blocks:
        if block.get("role") not in {"figure_asset", "media_asset"}:
            continue
        bbox = block.get("bbox") or [0, 0, 0, 0]
        if len(bbox) >= 4 and _is_contained(bbox, container_bbox):
            return True
    return False


def _validated_container_regions(
    page_blocks: list[dict[str, Any]], page_width: float, page_height: float
) -> list[list[float]]:
    regions: list[list[float]] = []
    seen: set[tuple[float, ...]] = set()
    for block in page_blocks:
        bbox = block.get("_container_bbox")
        if not bbox or len(bbox) < 4:
            continue
        tup = tuple(float(x) for x in bbox)
        if tup in seen:
            continue
        seen.add(tup)
        if _container_area_ok(list(tup), page_width, page_height) and _container_has_media_asset(
            list(tup), page_blocks
        ):
            regions.append(list(tup))
    return regions


def _cluster_bboxes_by_proximity(bboxes: list[list[float]], margin: float = 40.0) -> list[list[float]]:
    if not bboxes:
        return []
    if len(bboxes) == 1:
        return [list(bboxes[0])]
    n = len(bboxes)
    parent = list(range(n))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(x: int, y: int) -> None:
        px, py = _find(x), _find(y)
        if px != py:
            parent[py] = px

    for i in range(n):
        ax1, ay1, ax2, ay2 = bboxes[i]
        for j in range(i + 1, n):
            bx1, by1, bx2, by2 = bboxes[j]
            if max(ax1, bx1) - margin < min(ax2, bx2) + margin and max(ay1, by1) - margin < min(ay2, by2) + margin:
                _union(i, j)

    clusters: dict[int, list[list[float]]] = {}
    for i in range(n):
        clusters.setdefault(_find(i), []).append(bboxes[i])
    return [cluster_bbox(g) for g in clusters.values()]


def _highly_overlaps_any_matched_region(
    fallback_bbox: list[float], figure_regions: list[tuple[str, list[float], str]]
) -> bool:
    fx1, fy1, fx2, fy2 = fallback_bbox
    fallback_area = max(1e-6, (fx2 - fx1) * (fy2 - fy1))
    for tag, region_bbox, _ in figure_regions:
        if tag != "matched":
            continue
        rx1, ry1, rx2, ry2 = region_bbox
        overlap = max(0.0, min(fx2, rx2) - max(fx1, rx1)) * max(0.0, min(fy2, ry2) - max(fy1, ry1))
        if overlap / fallback_area > 0.5:
            return True
    return False


def _figure_region_bbox(mf: dict[str, Any]) -> list[float] | None:
    cluster = mf.get("cluster_bbox")
    if cluster and len(cluster) >= 4:
        return cluster
    asset = mf.get("asset_bbox")
    if asset and len(asset) >= 4:
        return asset
    bboxes = [a["bbox"] for a in mf.get("matched_assets", []) if len(a.get("bbox") or []) >= 4]
    return cluster_bbox(bboxes) if bboxes else None


def _figure_asset_page(mf: dict[str, Any]) -> int:
    for asset in mf.get("matched_assets") or []:
        if isinstance(asset, dict) and asset.get("page") is not None:
            return int(asset.get("page") or 0)
    asset_pages = [int(p) for p in (mf.get("asset_pages") or []) if p is not None]
    if asset_pages:
        return asset_pages[0]
    return resource_page(mf) or 0


def _figure_asset_pages(mf: dict[str, Any]) -> list[int]:
    pages: list[int] = []
    for asset in mf.get("matched_assets") or ():
        if isinstance(asset, dict) and asset.get("page") is not None:
            pg = int(asset.get("page") or 0)
            if pg > 0 and pg not in pages:
                pages.append(pg)
    for p in mf.get("asset_pages") or ():
        if p is not None:
            pg = int(p)
            if pg > 0 and pg not in pages:
                pages.append(pg)
    if not pages:
        pg = resource_page(mf) or 0
        if pg > 0:
            pages.append(pg)
    return pages


def _figure_page_region_bbox(mf: dict[str, Any], page: int) -> list[float] | None:
    page_asset_boxes = [
        a["bbox"]
        for a in mf.get("matched_assets") or ()
        if isinstance(a, dict)
        and (a.get("page") is None or int(a.get("page") or 0) == page)
        and len(a.get("bbox") or ()) >= 4
    ]
    if page_asset_boxes:
        return cluster_bbox(page_asset_boxes)
    return _figure_region_bbox(mf)


def _matched_asset_keys(mf: dict[str, Any]) -> set[tuple[int, str]]:
    keys: set[tuple[int, str]] = set()
    default_page = _figure_asset_page(mf)
    seen_ids: set[str] = set()
    for asset in mf.get("matched_assets", []):
        bid = asset.get("block_id")
        if bid is not None:
            ap = int(asset.get("page") or default_page)
            keys.add((ap, str(bid)))
            seen_ids.add(str(bid))
    for bid in mf.get("asset_block_ids", []):
        if bid is not None and str(bid) not in seen_ids:
            keys.add((default_page, str(bid)))
    return keys


def tag_figure_contained_text(
    blocks: list[dict[str, Any]], matched_figures: list[dict[str, Any]]
) -> None:
    pages = {p for b in blocks if (p := resource_page(b)) is not None}
    matched_by_page: dict[int, list[dict[str, Any]]] = {}
    for mf in matched_figures:
        for p in _figure_asset_pages(mf):
            matched_by_page.setdefault(p, []).append(mf)

    for page in sorted(pages):
        page_blocks = [b for b in blocks if resource_page(b) == page]
        figure_regions: list[tuple[str, list[float], str]] = []
        covered_asset_keys: set[tuple[int, str]] = set()
        for mf in matched_by_page.get(page, []):
            region = _figure_page_region_bbox(mf, page)
            if region:
                figure_regions.append(("matched", region, str(mf.get("figure_id", ""))))
                covered_asset_keys |= {k for k in _matched_asset_keys(mf) if k[0] == page}
        page_width = max((float(b.get("page_width") or 0.0) for b in page_blocks), default=0.0)
        page_height = max((float(b.get("page_height") or 0.0) for b in page_blocks), default=0.0)
        for cr in _validated_container_regions(page_blocks, page_width, page_height):
            if not _highly_overlaps_any_matched_region(cr, figure_regions):
                figure_regions.append(("container", cr, ""))
        fallback_assets = [
            b
            for b in page_blocks
            if (resource_page(b) or 0, str(b.get("block_id", ""))) not in covered_asset_keys
            and b.get("role") in {"figure_asset", "media_asset"}
            and b.get("role") not in {"table_html", "table_asset"}
            and (
                b.get("asset_family_hint") == "figure_like"
                or str(b.get("raw_label", "") or "") in {"image", "chart", "figure_title", "figure"}
            )
        ]
        if fallback_assets:
            fallback_bboxes = [b["bbox"] for b in fallback_assets if len(b.get("bbox") or []) >= 4]
            margin = max(40.0, page_width * 0.033) if page_width > 10.0 else 0.033
            for fr in _cluster_bboxes_by_proximity(fallback_bboxes, margin=margin):
                if not _highly_overlaps_any_matched_region(fr, figure_regions):
                    figure_regions.append(("fallback", fr, ""))
        if not figure_regions:
            continue

        for block in page_blocks:
            if (
                block.get("_object_owner_id")
                or block.get("_object_owner_family") == "author_bio"
                or block.get("_excluded_from_figure_inventory")
            ):
                continue
            role = str(block.get("role") or "")
            if role in {
                "figure_asset",
                "media_asset",
                "noise",
                "author_bio_asset",
                "figure_caption",
                "figure_caption_candidate",
                "table_html",
                "table_asset",
            }:
                continue
            bbox = block.get("bbox")
            if not bbox or len(bbox) < 4:
                continue
            for kind, fr, fid in figure_regions:
                if _is_contained(bbox, fr):
                    if kind == "matched" and fid:
                        block["_figure_contained"] = True
                        if role in _LEAK_ROLES:
                            block["role"] = "figure_inner_text"
                            block["_object_owner_id"] = fid
                            block["_object_owner_family"] = "figure"
                            block["_object_owner_role"] = "inner_text"
                            block["_object_association_reason"] = "contained"
                        break
                    if role == "figure_inner_text":
                        # Unowned fallback/container proximity must never masquerade as
                        # owned matched-figure containment (zero_unowned_inner_text_leak).
                        block.pop("_figure_contained", None)
                        block["_fallback_figure_proximity"] = True
                        break


def write_figure_inventory(dst: Path, inventory: dict[str, Any]) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f"{dst.name}.tmp")
    tmp.write_text(json.dumps(inventory, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(dst)
