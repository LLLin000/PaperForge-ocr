"""ClassicSequentialPass and UnresolvedClusterConsolidation — last-resort ungrouped fallbacks."""

from __future__ import annotations

from typing import Any

from paperforge_ocr.association._helpers import resource_page
from paperforge_ocr.association.figures.scoring import (
    allow_previous_page_sequential_match,
    cluster_bbox,
    extract_figure_namespace,
    extract_figure_number,
    format_figure_id,
    grouped_asset_page_ids,
    media_clusters,
    project_asset_record,
)
from paperforge_ocr.association.pairing.types import ClaimProposal, PassReport, ResourceRef


def _reserved_group_asset_keys(state: Any) -> set[tuple[int, str]]:
    reserved: set[tuple[int, str]] = set()
    for grp in getattr(state.candidate_index, "candidate_groups", None) or ():
        gp = resource_page(grp)
        gid = grp.get("group_id")
        if gp is None or gid is None:
            continue
        group_ref = ResourceRef(kind="group", page=gp, block_id=None, group_id=str(gid))
        if not state.ledger.can_claim_group(group_ref):
            for bid in grp.get("asset_block_ids") or ():
                if bid is not None:
                    reserved.add((gp, str(bid)))
            for mb in grp.get("media_blocks") or ():
                if mb.get("block_id") is not None:
                    reserved.add((gp, str(mb.get("block_id"))))
    return reserved


class ClassicSequentialPass:
    """Last-resort matcher: match unmatched numbered captions to remaining ungrouped assets."""

    name = "classic_sequential"

    def run(self, state: Any) -> PassReport:
        report = PassReport(pass_name=self.name)

        matched_legend_ids: set[tuple[Any, str]] = set()
        for m in state.matches:
            lid = m.get("legend_block_id")
            if lid:
                mp = m.get("legend_page")
                if mp is None:
                    mp = m.get("page")
                matched_legend_ids.add((mp, str(lid)))

        unmatched_legends = [
            leg
            for leg in state.candidate_index.deduped_legends
            if (resource_page(leg), str(leg.get("block_id", ""))) not in matched_legend_ids
            and extract_figure_number(str(leg.get("text", "") or "")) is not None
        ]
        if not unmatched_legends:
            return report

        grouped_ids = grouped_asset_page_ids(state.candidate_index.candidate_groups)
        reserved_assets = _reserved_group_asset_keys(state)
        ungrouped_unmatched: list[dict[str, Any]] = []
        for ast in state.corpus.raw_assets:
            page = resource_page(ast)
            if page is None:
                continue
            bid = str(ast.get("block_id", ""))
            if (page, bid) in reserved_assets or (page, bid) in grouped_ids:
                continue
            if state.ledger.owner_of_asset(page=page, block_id=bid) is not None:
                continue
            ungrouped_unmatched.append(ast)

        if not ungrouped_unmatched:
            return report

        sorted_caps = sorted(
            unmatched_legends,
            key=lambda b: (resource_page(b) or 0, (b.get("bbox") or [0, 0, 0, 0])[1]),
        )
        sorted_asts = sorted(
            ungrouped_unmatched,
            key=lambda b: (resource_page(b) or 0, (b.get("bbox") or [0, 0, 0, 0])[1]),
        )

        ai = 0
        for cap in sorted_caps:
            cap_text = str(cap.get("text", "") or "")
            fn = extract_figure_number(cap_text)
            if fn is None:
                continue
            cap_ns = extract_figure_namespace(cap_text)
            cp = resource_page(cap) or 0

            previous_page_asset: dict[str, Any] | None = None
            future_page_asset: dict[str, Any] | None = None
            scan_index = ai
            while scan_index < len(sorted_asts):
                asset = sorted_asts[scan_index]
                ap = resource_page(asset) or 0
                asset_bid = str(asset.get("block_id", ""))
                if (ap, asset_bid) in reserved_assets or (
                    asset_bid and state.ledger.owner_of_asset(page=ap, block_id=asset_bid) is not None
                ):
                    scan_index += 1
                    continue
                if ap == cp - 1:
                    previous_page_asset = asset
                    scan_index += 1
                    continue
                if ap >= cp:
                    if ap > cp:
                        future_page_asset = asset
                    break
                scan_index += 1

            chosen_asset: dict[str, Any] | None = None
            if previous_page_asset is not None and allow_previous_page_sequential_match(cap, previous_page_asset):
                chosen_asset = previous_page_asset
            elif future_page_asset is not None and (resource_page(future_page_asset) or 0) >= cp:
                chosen_asset = future_page_asset

            if chosen_asset is None:
                continue

            asset_bid = str(chosen_asset.get("block_id", ""))
            asset_page = resource_page(chosen_asset) or 0
            if (asset_page, asset_bid) in reserved_assets or (
                asset_bid and state.ledger.owner_of_asset(page=asset_page, block_id=asset_bid) is not None
            ):
                continue

            while ai < len(sorted_asts):
                ai_asset = sorted_asts[ai]
                ai += 1
                if str(ai_asset.get("block_id", "")) == asset_bid and (resource_page(ai_asset) or 0) == asset_page:
                    break

            fig_id = format_figure_id(cap_ns, fn)
            legend_ref = ResourceRef(kind="legend", page=cp, block_id=str(cap.get("block_id", "")))
            asset_ref = ResourceRef(kind="asset", page=asset_page, block_id=asset_bid)
            proposal = ClaimProposal(
                pass_name=self.name,
                figure_no=fn,
                claim_type="match",
                legends=[legend_ref],
                assets=[asset_ref],
                groups=[],
                confidence=0.35,
                evidence_rank=6,
                reason="sequential_match",
                diagnostics={"evidence": ["sequential_fallback"]},
            )
            conflict = state.ledger.try_claim_assets(
                [asset_ref], owner=legend_ref, reason="sequential_match"
            )
            if conflict is not None:
                report.conflicts.append(conflict)
                report.rejected.append(proposal)
                continue

            match_record = {
                "figure_id": fig_id,
                "figure_namespace": cap_ns,
                "figure_number": fn,
                "legend_block_id": str(cap.get("block_id", "")),
                "page": asset_page,
                "text": cap_text,
                "matched_assets": [project_asset_record(chosen_asset)],
                "asset_block_ids": [asset_bid] if asset_bid else [],
                "group_type": "",
                "group_evidence": [],
                "confidence": 0.35,
                "match_score": {
                    "score": 0.35,
                    "decision": "matched",
                    "evidence": ["sequential_fallback"],
                },
                "flags": ["sequential_match"],
                "settlement_type": "sequential",
            }
            state.accept_match(proposal, match_record)
            report.accepted.append(proposal)

        return report


class UnresolvedClusterConsolidation:
    """Consolidate remaining unowned, unreserved assets on pages with rejected legends."""

    name = "unresolved_cluster"

    def run(self, state: Any) -> PassReport:
        report = PassReport(pass_name=self.name)
        reserved_assets = _reserved_group_asset_keys(state)
        unmatched_assets: list[dict[str, Any]] = []
        for ast in state.corpus.raw_assets:
            page = resource_page(ast)
            if page is None:
                continue
            bid = str(ast.get("block_id", ""))
            if (page, bid) in reserved_assets:
                continue
            if state.ledger.owner_of_asset(page=page, block_id=bid) is not None:
                continue
            unmatched_assets.append(ast)

        if not unmatched_assets or not state.candidate_index.rejected_legends:
            return report

        rejected_pages: set[int] = {
            pg for leg in state.candidate_index.rejected_legends if (pg := resource_page(leg)) is not None
        }
        page_width = state.corpus.page_width
        for cluster in media_clusters(unmatched_assets, page_width):
            if len(cluster) < 2:
                continue
            cluster_page = resource_page(cluster[0]) or 0
            if cluster_page not in rejected_pages:
                continue

            cluster_id = f"unresolved_cluster_{len(state.unresolved) + 1:03d}"
            cluster_ids = [str(b.get("block_id", "")) for b in cluster]
            cluster_bboxes = [b.get("bbox", [0, 0, 0, 0]) for b in cluster]
            cluster_dict = {
                "cluster_id": cluster_id,
                "media_block_ids": cluster_ids,
                "cluster_bbox": cluster_bbox(cluster_bboxes),
                "page": cluster_page,
            }
            asset_refs = [
                ResourceRef(kind="asset", page=cluster_page, block_id=bid)
                for bid in cluster_ids
                if bid
            ]
            owner_ref = ResourceRef(
                kind="group", page=cluster_page, block_id=None, group_id=cluster_id
            )
            conflict = state.ledger.try_claim_assets(
                asset_refs, owner=owner_ref, reason="unresolved_cluster"
            )
            if conflict is not None:
                report.conflicts.append(conflict)
                continue

            state.unresolved.append(cluster_dict)
            proposal = ClaimProposal(
                pass_name=self.name,
                figure_no=None,
                claim_type="unresolved_cluster",
                legends=[],
                assets=asset_refs,
                groups=[owner_ref],
                confidence=0.2,
                evidence_rank=7,
                reason="unresolved_cluster_consolidation",
                diagnostics={"rejected_page": cluster_page},
            )
            report.proposals.append(proposal)
            report.accepted.append(proposal)

        return report
