"""LocatorBridgePass — connects a full legend on page N to a visual group on page N+1 via locator."""

from __future__ import annotations

from typing import Any

from paperforge_ocr.association._helpers import resource_page
from paperforge_ocr.association.figures.scoring import (
    cluster_bbox,
    extract_figure_namespace,
    extract_figure_number,
    format_figure_id,
    is_previous_page_legend_locator,
    is_tight_asset_cluster,
    project_asset_record,
)
from paperforge_ocr.association.pairing.types import ClaimProposal, PassReport, ResourceRef


class LocatorBridgePass:
    """Bridge a full legend on page N to a visual group on page N+1 via a short locator caption."""

    name = "locator_bridge"

    def run(self, state: Any) -> PassReport:
        report = PassReport(pass_name=self.name)
        locators = state.candidate_index.locator_candidates
        if not locators:
            return report

        unmatched_by_number: dict[tuple[str, int], list[dict[str, Any]]] = {}
        matched_legend_ids: set[tuple[Any, str]] = set()
        for m in state.matches:
            lid = m.get("legend_block_id")
            if lid:
                mp = m.get("legend_page")
                if mp is None:
                    mp = m.get("page")
                matched_legend_ids.add((mp, str(lid)))

        for leg in state.candidate_index.deduped_legends:
            leg_text = str(leg.get("text", "") or "")
            fn = extract_figure_number(leg_text)
            if fn is None:
                continue
            bid = str(leg.get("block_id", ""))
            leg_page = resource_page(leg)
            if (leg_page, bid) in matched_legend_ids:
                continue
            ns = extract_figure_namespace(leg_text)
            unmatched_by_number.setdefault((ns, fn), []).append(leg)

        for leg in state.candidate_index.rejected_legends:
            leg_text = str(leg.get("text", "") or "")
            fn = extract_figure_number(leg_text)
            if fn is None:
                continue
            bid = str(leg.get("block_id", ""))
            leg_page = resource_page(leg)
            if (leg_page, bid) in matched_legend_ids:
                continue
            ns = extract_figure_namespace(leg_text)
            key = (ns, fn)
            if key in unmatched_by_number:
                continue
            style = str(leg.get("style_family") or "")
            zone = str(leg.get("zone") or "")
            if style == "legend_like" and zone in ("display_zone", ""):
                unmatched_by_number.setdefault(key, []).append(leg)

        for locator in locators:
            locator_text = str(locator.get("text", "") or "")
            fn = extract_figure_number(locator_text)
            if fn is None:
                continue
            ns = extract_figure_namespace(locator_text)
            locator_page = resource_page(locator) or 0
            if locator_page <= 1:
                continue
            prev_page = locator_page - 1

            full_legend = None
            for leg in unmatched_by_number.get((ns, fn), []):
                if (resource_page(leg) or 0) == prev_page:
                    leg_text = str(leg.get("text", "") or "")
                    if len(leg_text) >= 60 and not is_previous_page_legend_locator(leg):
                        full_legend = leg
                        break
            if full_legend is None:
                continue

            locator_bbox = locator.get("bbox") or [0, 0, 0, 0]
            locator_top = locator_bbox[1] if len(locator_bbox) >= 4 else 0
            best_group_assets: list[dict[str, Any]] = []

            scored_groups: list[tuple[tuple[int, int, float], dict[str, Any], list[str]]] = []
            for g in state.candidate_index.candidate_groups:
                gp = resource_page(g) or 0
                if gp != locator_page:
                    continue
                g_bbox = g.get("cluster_bbox") or [0, 0, 0, 0]
                if len(g_bbox) < 4 or g_bbox[3] > locator_top:
                    continue
                g_asset_ids = g.get("asset_block_ids", [])
                g_unowned = [
                    str(bid)
                    for bid in g_asset_ids
                    if state.ledger.owner_of(ResourceRef(kind="asset", page=locator_page, block_id=str(bid)))
                    is None
                ]
                if not g_unowned:
                    continue
                g_type = g.get("group_type", "")
                g_dist = abs(g_bbox[3] - locator_top)
                score = (
                    0 if g_type == "composite_parent" else 1 if g_type == "distance_cluster" else 2,
                    -len(g_unowned),
                    g_dist,
                )
                scored_groups.append((score, g, g_unowned))

            if scored_groups:
                scored_groups.sort(key=lambda x: x[0])
                g_unowned = scored_groups[0][2]
                best_group_assets = [
                    a
                    for a in state.corpus.raw_assets
                    if (resource_page(a) or 0) == locator_page
                    and str(a.get("block_id", "")) in g_unowned
                ]

            if not best_group_assets:
                page_assets = [
                    a for a in state.corpus.raw_assets if (resource_page(a) or 0) == locator_page
                ]
                above = [
                    a
                    for a in page_assets
                    if (a.get("bbox") or [0, 0, 0, 0])[3] <= locator_top
                    and state.ledger.owner_of(
                        ResourceRef(kind="asset", page=locator_page, block_id=str(a.get("block_id", "")))
                    )
                    is None
                ]
                if above and is_tight_asset_cluster(above, locator_top, page_width=state.corpus.page_width):
                    best_group_assets = above

            if not best_group_assets:
                continue

            figure_no = fn
            figure_id = format_figure_id(ns, figure_no)
            consumed = [project_asset_record(a) for a in best_group_assets]
            valid_bboxes = [
                b
                for a in best_group_assets
                if len(b := (a.get("bbox") or a.get("block_bbox") or [])) >= 4
                and b[2] > b[0]
                and b[3] > b[1]
            ]
            cbb = cluster_bbox(valid_bboxes) if valid_bboxes else [0, 0, 0, 0]

            legend_ref = ResourceRef(
                kind="legend",
                page=prev_page,
                block_id=str(full_legend.get("block_id", "")),
                figure_no=figure_no,
            )
            asset_refs = [
                ResourceRef(kind="asset", page=locator_page, block_id=str(a.get("block_id", "")))
                for a in best_group_assets
            ]
            proposal = ClaimProposal(
                pass_name=self.name,
                figure_no=figure_no,
                claim_type="match",
                legends=[legend_ref],
                assets=asset_refs,
                groups=[],
                confidence=0.5,
                evidence_rank=3,
                reason="previous_page_legend_locator",
                diagnostics={
                    "locator_block_id": str(locator.get("block_id", "")),
                    "bridge_block_ids": [str(locator.get("block_id", ""))],
                },
            )
            match_record = {
                "figure_id": figure_id,
                "figure_namespace": ns,
                "figure_number": figure_no,
                "legend_block_id": str(full_legend.get("block_id", "")),
                "legend_page": prev_page,
                "text": str(full_legend.get("text", "")),
                "matched_assets": consumed,
                "asset_block_ids": [c["block_id"] for c in consumed],
                "cluster_bbox": cbb,
                "group_type": "previous_page_locator_bridge",
                "group_evidence": [
                    "explicit_previous_page_locator",
                    "previous_page_full_legend",
                    "same_page_visual_group",
                ],
                "bridge_block_ids": [str(locator.get("block_id", ""))],
                "match_score": {
                    "score": 0.5,
                    "decision": "matched",
                    "evidence": ["previous_page_locator_bridge"],
                },
                "confidence": 0.5,
                "flags": ["previous_page_locator_match"],
                "page": locator_page,
                "locator_block_id": str(locator.get("block_id", "")),
                "locator_page": locator_page,
                "asset_pages": [locator_page],
                "settlement_type": "previous_page_legend_locator",
                "pass_name": self.name,
            }

            conflict = state.ledger.try_claim_assets(
                proposal.assets, owner=proposal.legends[0], reason=proposal.reason
            )
            if conflict is not None:
                report.conflicts.append(conflict)
                report.rejected.append(proposal)
                continue

            state.accept_match(proposal, match_record)
            report.accepted.append(proposal)
            report.proposals.append(proposal)
            unmatched_by_number.pop((ns, figure_no), None)

        return report
