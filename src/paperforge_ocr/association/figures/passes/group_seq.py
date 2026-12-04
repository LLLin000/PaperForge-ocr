"""GroupSequentialPass — match unmatched legends to unreserved semantic asset groups."""

from __future__ import annotations

from typing import Any

from paperforge_ocr.association._helpers import resource_page
from paperforge_ocr.association.figures.scoring import (
    allow_previous_page_sequential_match,
    estimate_page_height,
    extract_figure_namespace,
    extract_figure_number,
    filter_figure_assets,
    format_figure_id,
    project_asset_record,
    score_figure_caption,
    score_legend_to_group,
)
from paperforge_ocr.association.pairing.types import ClaimProposal, PassReport, ResourceRef


def _center_distance(block: dict[str, Any], other: dict[str, Any]) -> float:
    a = block.get("bbox") or block.get("block_bbox") or []
    b = other.get("bbox") or other.get("cluster_bbox") or []
    if len(a) < 4 or len(b) < 4:
        return float("inf")
    return abs((a[0] + a[2] - b[0] - b[2]) / 2.0) + abs((a[1] + a[3] - b[1] - b[3]) / 2.0)


def _group_evidence(group: dict[str, Any], assets_by_page_id: dict[tuple[int, str], dict[str, Any]]) -> dict[str, Any]:
    page = resource_page(group)
    assets = [
        {"page": page, "block_id": str(asset["block_id"]), "bbox": list(asset.get("bbox") or [])}
        for bid in (group.get("asset_block_ids") or [])
        if page is not None and (asset := assets_by_page_id.get((page, str(bid)))) is not None
    ]
    return {
        "group_id": group.get("group_id"),
        "page": page,
        "bbox": list(group.get("cluster_bbox") or []),
        "assets": assets,
    }


def _record_group_hold(
    state: Any,
    legend: dict[str, Any],
    groups: list[dict[str, Any]],
    assets_by_page_id: dict[tuple[int, str], dict[str, Any]],
    reason: str,
) -> None:
    page = resource_page(legend)
    evidence = [_group_evidence(group, assets_by_page_id) for group in groups]
    candidate_assets = {
        (asset["page"], asset["block_id"]): asset
        for group in evidence
        for asset in group["assets"]
    }
    state.hold_legend(
        {
            "association_status": "HOLD",
            "page": page,
            "legend_page": page,
            "legend_block_id": str(legend.get("block_id", "")),
            "text": str(legend.get("text") or ""),
            "legend_bbox": list(legend.get("bbox") or []),
            "hold_reason": reason,
            "candidate_groups": evidence,
            "candidate_assets": list(candidate_assets.values()),
            "candidate_asset_ids": [asset["block_id"] for asset in candidate_assets.values()],
            "evidence": [reason],
        }
    )


def _is_safe_unique_previous_asset(
    legend: dict[str, Any],
    first_asset: dict[str, Any] | None,
    prev_page_groups: list[dict[str, Any]],
    *,
    lg_page: int,
    per_page_caption_count: dict[int, int],
    page_width: float,
    page_height_map: dict[int, float],
) -> bool:
    """Simplified boundary check for a full-page figure on p-1 with lone top caption on p."""
    if first_asset is None or len(prev_page_groups) != 1:
        return False
    if per_page_caption_count.get(lg_page, 0) != 1 or per_page_caption_count.get(lg_page - 1, 0) != 0:
        return False
    lbb = legend.get("bbox") or [0, 0, 0, 0]
    abb = first_asset.get("bbox") or [0, 0, 0, 0]
    if len(lbb) < 4 or len(abb) < 4:
        return False
    leg_ph = float(legend.get("page_height") or page_height_map.get(lg_page, 1600.0))
    ast_pw = float(first_asset.get("page_width") or page_width)
    ast_ph = float(first_asset.get("page_height") or page_height_map.get(lg_page - 1, 1600.0))
    top_margin_ok = lbb[1] <= leg_ph * 0.2
    large_figure_ok = (abb[2] - abb[0]) >= ast_pw * 0.6 and (abb[3] - abb[1]) >= ast_ph * 0.5
    caption_ok = (
        score_figure_caption(
            legend, nearby_media=True, caption_style_match=False, body_prose_likelihood=False
        ).get("score", 0.0)
        >= 0.7
    )
    return top_margin_ok and large_figure_ok and caption_ok


def _group_is_claimable(state: Any, group: dict[str, Any]) -> bool:
    """Honor CrossPageReservationPass group reservations in OwnershipLedger."""
    gp = resource_page(group)
    gid = group.get("group_id")
    if gp is None or gid is None:
        return True
    return state.ledger.can_claim_group(
        ResourceRef(kind="group", page=gp, block_id=None, group_id=str(gid))
    )


class GroupSequentialPass:
    """Match unmatched numbered legends to unowned, unreserved distance_cluster/single_asset groups."""

    name = "group_sequential"

    def run(self, state: Any) -> PassReport:
        report = PassReport(pass_name=self.name)
        candidate_groups = state.candidate_index.candidate_groups or []
        unmatched_groups: list[dict[str, Any]] = []
        for g in candidate_groups:
            if g.get("group_type") not in {"distance_cluster", "single_asset"}:
                continue
            if not _group_is_claimable(state, g):
                continue
            gp = resource_page(g) or 0
            if any(
                bid is not None and state.ledger.owner_of_asset(page=gp, block_id=str(bid)) is not None
                for bid in (g.get("asset_block_ids") or ())
            ):
                continue
            unmatched_groups.append(g)

        if not unmatched_groups:
            return report

        unmatched_groups.sort(
            key=lambda g: (resource_page(g) or 0, (g.get("cluster_bbox") or [0, 0, 0, 0])[1])
        )

        page_width = float(getattr(state.corpus, "page_width", 1200.0))
        blocks = getattr(state.corpus, "blocks", []) or []
        page_blocks_map: dict[int, list[dict[str, Any]]] = {}
        for b in blocks:
            bp = resource_page(b)
            if bp is not None:
                page_blocks_map.setdefault(bp, []).append(b)
        page_height_map = {pg: estimate_page_height(blks) for pg, blks in page_blocks_map.items()}

        per_page_legend_count: dict[int, int] = {}
        per_page_caption_count: dict[int, int] = {}
        for leg in state.candidate_index.deduped_legends or []:
            lp = resource_page(leg)
            if lp is not None:
                per_page_caption_count[lp] = per_page_caption_count.get(lp, 0) + 1
                if extract_figure_number(str(leg.get("text", "") or "")) is not None:
                    per_page_legend_count[lp] = per_page_legend_count.get(lp, 0) + 1

        filtered_assets = filter_figure_assets(getattr(state.corpus, "raw_assets", []) or [])
        assets_by_page_id: dict[tuple[int, str], dict[str, Any]] = {}
        for ast in filtered_assets:
            ap = resource_page(ast)
            if ap is not None:
                assets_by_page_id[(ap, str(ast.get("block_id", "")))] = ast

        def _unowned_group_assets(group: dict[str, Any]) -> list[dict[str, Any]]:
            gp = resource_page(group)
            if gp is None:
                return []
            return [
                asset
                for bid in (group.get("asset_block_ids") or [])
                if (asset := assets_by_page_id.get((gp, str(bid)))) is not None
                and state.ledger.owner_of_asset(page=gp, block_id=str(bid)) is None
            ]

        def _score_same_page(legend: dict[str, Any], group: dict[str, Any]) -> dict[str, Any]:
            page = resource_page(legend) or 0
            return score_legend_to_group(
                legend,
                group,
                caption_score=score_figure_caption(
                    legend, nearby_media=True, caption_style_match=False, body_prose_likelihood=False
                ),
                page_width=page_width,
                page_blocks=page_blocks_map.get(page, []),
                page_height=page_height_map.get(page, 0.0),
                page_numbered_legend_count=per_page_legend_count.get(page, 0),
            )

        matched_legend_ids: set[tuple[Any, str]] = set()
        for m in state.matches:
            lid = m.get("legend_block_id")
            if lid:
                mp = m.get("legend_page")
                if mp is None:
                    mp = m.get("page")
                matched_legend_ids.add((mp, str(lid)))

        deduped_legends = state.candidate_index.deduped_legends or []
        for legend in deduped_legends:
            lid = str(legend.get("block_id", ""))
            lg_page = resource_page(legend)
            if lg_page is None or (lg_page, lid) in matched_legend_ids:
                continue

            cap_text = str(legend.get("text", "") or "")
            fn = extract_figure_number(cap_text)
            if fn is None:
                continue

            cap_ns = extract_figure_namespace(cap_text)
            fig_id = format_figure_id(cap_ns, fn)

            same_page = [g for g in unmatched_groups if resource_page(g) == lg_page and _group_is_claimable(state, g)]
            next_page = [g for g in unmatched_groups if resource_page(g) == lg_page + 1 and _group_is_claimable(state, g)]
            prev_page = [g for g in unmatched_groups if resource_page(g) == lg_page - 1 and _group_is_claimable(state, g)]
            margin = max(page_width, page_height_map.get(lg_page, 0.0)) * 0.05

            best_group = None
            same_page_candidates: list[dict[str, Any]] = []
            same_page_competition = False

            if same_page:
                scored = []
                for sg in same_page:
                    sg_result = _score_same_page(legend, sg)
                    if sg_result.get("decision") == "matched" and sg_result.get("score", 0.0) >= 0.5:
                        scored.append((sg, float(sg_result.get("score", 0.0)), _center_distance(legend, sg)))
                same_page_candidates = [item[0] for item in scored]
                if scored:
                    page_legends = [
                        item
                        for item in deduped_legends
                        if resource_page(item) == lg_page
                        and (lg_page, str(item.get("block_id", ""))) not in matched_legend_ids
                        and extract_figure_number(str(item.get("text", "") or "")) is not None
                    ]
                    ordered = sorted(scored, key=lambda item: (item[2], -item[1]))
                    if len(ordered) > 1:
                        by_score = sorted(scored, key=lambda item: item[1], reverse=True)
                        if by_score[0][1] - by_score[1][1] >= 0.15:
                            ordered = by_score
                        elif ordered[1][2] - ordered[0][2] < margin:
                            same_page_competition = True

                    if not same_page_competition:
                        for group, score, _ in ordered:
                            group_assets = _unowned_group_assets(group)
                            split_group = len(group_assets) >= 2 and len(page_legends) >= len(group_assets)
                            target = (
                                min(group_assets, key=lambda asset: _center_distance(legend, asset))
                                if split_group
                                else group
                            )
                            competing = []
                            for other in page_legends:
                                if str(other.get("block_id", "")) == lid:
                                    continue
                                other_result = _score_same_page(other, group)
                                if other_result.get("decision") == "matched" and other_result.get("score", 0.0) >= 0.5:
                                    competing.append((float(other_result.get("score", 0.0)), _center_distance(other, target)))
                            if competing:
                                current_distance = _center_distance(legend, target)
                                other_distance = min(d for _, d in competing)
                                strongest_other_score = max(s for s, _ in competing)
                                if current_distance + margin >= other_distance and score < strongest_other_score + 0.15:
                                    same_page_competition = True
                                    continue
                            best_group = group
                            break

            if best_group is None and same_page and not same_page_competition:
                page_legends = [
                    item
                    for item in deduped_legends
                    if resource_page(item) == lg_page
                    and (lg_page, str(item.get("block_id", ""))) not in matched_legend_ids
                    and extract_figure_number(str(item.get("text", "") or "")) is not None
                ]
                fallback_groups = [
                    group
                    for group in same_page
                    if group.get("group_type") == "distance_cluster"
                    and len(_unowned_group_assets(group)) >= 2
                    and len(page_legends) >= len(_unowned_group_assets(group))
                ]
                if len(fallback_groups) == 1:
                    best_group = fallback_groups[0]
                elif len(fallback_groups) > 1:
                    same_page_competition = True

            if best_group is None and same_page_competition:
                _record_group_hold(
                    state,
                    legend,
                    same_page_candidates or same_page,
                    assets_by_page_id,
                    "ambiguous_same_page_group_competition",
                )
                continue

            if best_group is None and same_page:
                _record_group_hold(state, legend, same_page, assets_by_page_id, "unresolved_same_page_group")
                continue

            if best_group is None and next_page:
                _record_group_hold(state, legend, next_page, assets_by_page_id, "unverified_forward_group")
                continue

            if best_group is None and prev_page:
                first_bid = (
                    str(prev_page[0]["asset_block_ids"][0])
                    if prev_page[0].get("asset_block_ids")
                    else ""
                )
                first_asset = assets_by_page_id.get((resource_page(prev_page[0]) or 0, first_bid))
                if first_asset and (
                    allow_previous_page_sequential_match(legend, first_asset)
                    or _is_safe_unique_previous_asset(
                        legend,
                        first_asset,
                        prev_page,
                        lg_page=lg_page,
                        per_page_caption_count=per_page_caption_count,
                        page_width=page_width,
                        page_height_map=page_height_map,
                    )
                ):
                    best_group = prev_page[0]

            if best_group is None:
                continue

            if not _group_is_claimable(state, best_group):
                _record_group_hold(state, legend, [best_group], assets_by_page_id, "group_reserved")
                continue

            group_page = resource_page(best_group) or 0
            group_assets = _unowned_group_assets(best_group)
            if not group_assets:
                _record_group_hold(
                    state, legend, [best_group], assets_by_page_id, "candidate_group_already_claimed"
                )
                continue

            keep_group_in_pool = False
            if len(group_assets) >= 2:
                page_legends = [
                    item
                    for item in deduped_legends
                    if (lg_page, str(item.get("block_id", ""))) not in matched_legend_ids
                    and resource_page(item) == lg_page
                    and extract_figure_number(str(item.get("text", "") or "")) is not None
                ]
                if len(page_legends) > 1 and len(group_assets) > len(page_legends):
                    _record_group_hold(
                        state, legend, [best_group], assets_by_page_id, "competing_captions_for_group"
                    )
                    continue
                if len(page_legends) >= len(group_assets):
                    closest_asset = min(group_assets, key=lambda asset: _center_distance(legend, asset))
                    current_distance = _center_distance(legend, closest_asset)
                    other_distances = [
                        _center_distance(other, closest_asset)
                        for other in page_legends
                        if str(other.get("block_id", "")) != lid
                    ]
                    if other_distances and current_distance + margin >= min(other_distances):
                        _record_group_hold(
                            state, legend, [best_group], assets_by_page_id, "ambiguous_asset_split"
                        )
                        continue
                    group_assets = [closest_asset]
                    keep_group_in_pool = True

            asset_refs = [
                ResourceRef(kind="asset", page=group_page, block_id=str(a.get("block_id", "")))
                for a in group_assets
            ]
            group_ref = ResourceRef(
                kind="group", page=group_page, block_id=None, group_id=str(best_group.get("group_id", ""))
            )
            legend_ref = ResourceRef(
                kind="legend", page=lg_page, block_id=lid, figure_no=fn, origin="deduped"
            )
            caption_score = score_figure_caption(
                legend, nearby_media=True, caption_style_match=False, body_prose_likelihood=False
            )
            match_record = {
                "figure_id": fig_id,
                "figure_namespace": cap_ns,
                "legend_block_id": lid,
                "page": group_page,
                "text": cap_text,
                "figure_number": fn,
                "matched_assets": [project_asset_record(a) for a in group_assets],
                "asset_block_ids": [str(a.get("block_id", "")) for a in group_assets],
                "bridge_block_ids": [],
                "group_type": best_group.get("group_type", ""),
                "group_evidence": (best_group.get("group_evidence") or []) + ["group_sequential_fallback"],
                "cluster_bbox": best_group.get("cluster_bbox", [0, 0, 0, 0]),
                "confidence": 0.45,
                "match_score": {
                    "score": 0.45,
                    "decision": "matched",
                    "evidence": ["group_sequential_fallback"],
                },
                "flags": ["group_sequential_match"],
                "caption_score": caption_score,
                "legend_page": lg_page,
                "asset_pages": sorted({resource_page(a) or 0 for a in group_assets}),
                "settlement_type": "group_sequential",
            }
            proposal = ClaimProposal(
                pass_name=self.name,
                figure_no=fn,
                claim_type="match",
                legends=[legend_ref],
                assets=asset_refs,
                groups=[group_ref],
                confidence=0.45,
                evidence_rank=5,
                reason=f"GroupSequentialPass matched legend {fig_id} to {best_group.get('group_type', 'unknown')} group",
            )
            conflict = state.ledger.try_claim_assets(
                asset_refs, owner=legend_ref, reason=f"group_sequential_match_for_{fig_id}"
            )
            if conflict is not None:
                report.conflicts.append(conflict)
                continue

            state.accept_match(proposal, match_record)
            matched_legend_ids.add((lg_page, lid))
            report.accepted.append(proposal)

            has_unmatched_sibling = any(
                resource_page(other) == lg_page
                and (lg_page, str(other.get("block_id", ""))) not in matched_legend_ids
                and extract_figure_number(str(other.get("text", "") or "")) is not None
                for other in deduped_legends
            )
            if not keep_group_in_pool and not has_unmatched_sibling:
                unmatched_groups = [g for g in unmatched_groups if g is not best_group]

        return report
