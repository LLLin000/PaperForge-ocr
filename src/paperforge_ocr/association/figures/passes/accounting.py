"""Whole-document completeness pass and final accounting pass.

Bug Fix #1: ``CrossPageCompletenessPass`` claims completeness-matched assets in
``OwnershipLedger`` and accepts them into ``state.matches`` BEFORE
identity finalization and BEFORE ``FinalAccountingPass`` runs.
"""

from __future__ import annotations

import math
from typing import Any

from paperforge_ocr.association._helpers import (
    bp_fig_anchor_pages,
    record_arbiter_event,
    resolve_arbiter_method,
    resource_page,
)
from paperforge_ocr.association.figures.scoring import (
    cluster_bbox,
    extract_figure_marker,
    extract_figure_number,
    format_figure_id,
    project_asset_record,
)
from paperforge_ocr.association.pairing.solver import plan_cross_page_completeness_matches
from paperforge_ocr.association.pairing.types import ClaimProposal, PassReport, ResourceRef


def _entry_asset_ids(entry: dict[str, Any]) -> list[str]:
    ids = [str(bid) for bid in (entry.get("media_block_ids") or []) if bid is not None]
    if not ids:
        ids = [str(bid) for bid in (entry.get("candidate_asset_ids") or []) if bid is not None]
    if not ids:
        ids = [
            str(a.get("block_id"))
            for a in (entry.get("candidate_assets") or [])
            if isinstance(a, dict) and a.get("block_id") is not None
        ]
    if not ids:
        for grp in entry.get("candidate_groups") or []:
            if isinstance(grp, dict):
                ids.extend(str(bid) for bid in (grp.get("asset_block_ids") or []) if bid is not None)
                for asset in grp.get("assets") or []:
                    if isinstance(asset, dict) and asset.get("block_id") is not None:
                        ids.append(str(asset.get("block_id")))
    return ids


def _collect_unlabeled_figures(state: Any) -> list[dict[str, Any]]:
    """Project cohesive unclaimed visual clusters with no formal caption.

    A candidate group qualifies when it has >= 2 assets, none are claimed by a
    match (or the ledger), and it is not already represented in
    ``unresolved``/``holds``. ``unresolved_clusters`` is left untouched.
    """
    claimed: set[tuple[int | None, str]] = set()
    for match in getattr(state, "matches", []) or []:
        if not isinstance(match, dict):
            continue
        match_page_raw = match.get("page", match.get("legend_page"))
        try:
            match_page = int(match_page_raw) if match_page_raw is not None else None
        except (TypeError, ValueError):
            match_page = None
        for asset in match.get("matched_assets") or []:
            if isinstance(asset, dict) and asset.get("block_id") is not None:
                claimed.add((resource_page(asset) or match_page, str(asset.get("block_id"))))
        for bid in match.get("asset_block_ids") or []:
            if bid is not None:
                claimed.add((match_page, str(bid)))

    unresolved_sets: list[tuple[int | None, frozenset[str]]] = []
    for entry in [*(getattr(state, "unresolved", []) or []), *(getattr(state, "holds", []) or [])]:
        if isinstance(entry, dict):
            ids = _entry_asset_ids(entry)
            if ids:
                unresolved_sets.append((resource_page(entry), frozenset(ids)))

    ledger = getattr(state, "ledger", None)
    results: list[dict[str, Any]] = []
    seen: set[tuple[int | None, frozenset[str]]] = set()

    def _emit(cluster_id: str, page: int | None, asset_ids: list[str], bbox: list[float]) -> None:
        key = (page, frozenset(asset_ids))
        if key in seen or len(asset_ids) < 2:
            return
        seen.add(key)
        results.append(
            {
                "cluster_id": cluster_id,
                "page": page,
                "asset_block_ids": list(asset_ids),
                "crop_bbox": list(bbox),
                "asset_count": len(asset_ids),
                "reason": "no_formal_caption",
            }
        )

    def _is_unresolved(page: int | None, asset_ids: list[str]) -> bool:
        id_set = frozenset(asset_ids)
        return any(upage == page and id_set <= uset for upage, uset in unresolved_sets)

    candidate_groups = getattr(getattr(state, "candidate_index", None), "candidate_groups", []) or []
    for group in candidate_groups:
        if not isinstance(group, dict):
            continue
        assets = [a for a in (group.get("media_blocks") or []) if isinstance(a, dict)]
        asset_ids = [str(a.get("block_id")) for a in assets if a.get("block_id") is not None]
        if len(asset_ids) < 2:
            asset_ids = [str(bid) for bid in (group.get("asset_block_ids") or []) if bid is not None]
        if len(asset_ids) < 2:
            continue
        page = resource_page(group)
        if page is None and assets:
            page = resource_page(assets[0])
        if _is_unresolved(page, asset_ids):
            continue
        skip = False
        for asset, bid in zip(assets, asset_ids, strict=False):
            apage = resource_page(asset) or page
            if (apage, bid) in claimed or (page, bid) in claimed:
                skip = True
                break
            if ledger is not None and apage is not None and ledger.owner_of_asset(page=apage, block_id=bid) is not None:
                skip = True
                break
        if skip:
            continue
        bboxes = [a.get("bbox") for a in assets if a.get("bbox") and len(a.get("bbox") or []) >= 4]
        if not bboxes:
            continue
        cluster_id = str(group.get("group_id") or f"unlabeled_{page}_{asset_ids[0]}")
        _emit(cluster_id, page, asset_ids, cluster_bbox(bboxes))

    return results


class CrossPageCompletenessPass:
    """Whole-document figure-number conservation matcher wired into OwnershipLedger."""

    name = "cross_page_completeness"

    def run(self, state: Any) -> PassReport:
        report = PassReport(pass_name=self.name)
        matched_ids: set[tuple[int | None, str]] = set()
        for m in state.matches:
            lid = m.get("legend_block_id")
            if not lid:
                continue
            mp = m.get("legend_page")
            if mp is None:
                mp = m.get("page")
            matched_ids.add((int(mp) if mp is not None else None, str(lid)))

        unmatched_legends = [
            b
            for b in state.candidate_index.deduped_legends
            if (resource_page(b), str(b.get("block_id", ""))) not in matched_ids
        ]
        unmatched_assets = [
            a
            for a in state.corpus.raw_assets
            if (pg := resource_page(a)) is not None
            and state.ledger.owner_of_asset(page=pg, block_id=str(a.get("block_id", ""))) is None
        ]
        if not unmatched_legends or not unmatched_assets:
            return report

        arbiter = getattr(state, "arbiter", None)
        get_bp = resolve_arbiter_method(arbiter, "get_blueprint")
        bp_obj = get_bp() if get_bp is not None else None
        fig_mentions = getattr(bp_obj, "fig_mention_pages", None) if bp_obj is not None else None
        pdf_fig_anchors = bp_fig_anchor_pages(bp_obj)

        pblks_by_pg: dict[int, list[dict[str, Any]]] = {}
        for sb in state.corpus.blocks:
            pg = resource_page(sb)
            if pg is not None:
                pblks_by_pg.setdefault(pg, []).append(sb)

        def _extract_fig_key_fn(text: str) -> tuple[str, int] | None:
            mk = extract_figure_marker(text)
            if mk["number"] is None:
                return None
            return (str(mk["namespace"] or "main"), int(mk["number"]))

        plans = plan_cross_page_completeness_matches(
            state.matches,
            unmatched_legends,
            unmatched_assets,
            extract_figure_number=extract_figure_number,
            extract_figure_key=_extract_fig_key_fn,
            fig_mention_pages=fig_mentions,
            pdf_fig_anchor_pages=pdf_fig_anchors,
            page_blocks_by_page=pblks_by_pg,
        )

        for leg, ast_list, reason in plans:
            leg_text = str(leg.get("text") or "")
            marker = extract_figure_marker(leg_text)
            fnum = marker["number"]
            if fnum is None or not ast_list:
                continue
            fig_id = format_figure_id(
                marker["namespace"], fnum, alpha_prefix=marker["alpha_prefix"]
            )
            ast_page = resource_page(ast_list[0]) or 0
            leg_page = resource_page(leg) or 0
            leg_bid = str(leg.get("block_id", ""))

            legend_ref = ResourceRef(
                kind="legend", page=leg_page, block_id=leg_bid, figure_no=fnum
            )
            asset_refs = [
                ResourceRef(
                    kind="asset",
                    page=resource_page(a) or ast_page,
                    block_id=str(a.get("block_id", "")),
                )
                for a in ast_list
                if a.get("block_id") is not None
            ]
            if not asset_refs:
                continue

            proposal = ClaimProposal(
                pass_name=self.name,
                figure_no=fnum,
                claim_type="match",
                legends=[legend_ref],
                assets=asset_refs,
                groups=[],
                confidence=0.85,
                evidence_rank=2,
                reason=reason,
                diagnostics={"evidence": [reason]},
            )
            report.proposals.append(proposal)

            conflict = state.ledger.try_claim_assets(asset_refs, owner=legend_ref, reason=reason)
            if conflict is not None:
                report.conflicts.append(conflict)
                report.rejected.append(proposal)
                continue

            ast_ids = sorted(str(a.get("block_id", "")) for a in ast_list if a.get("block_id") is not None)
            match_record = {
                "figure_id": fig_id,
                "figure_namespace": marker["namespace"],
                "figure_number": fnum,
                "legend_block_id": leg.get("block_id"),
                "legend_page": leg_page,
                "asset_pages": sorted({resource_page(a) or ast_page for a in ast_list}),
                "page": ast_page,
                "text": leg_text,
                "matched_assets": [project_asset_record(a) for a in ast_list],
                "asset_block_ids": ast_ids,
                "settlement_type": "cross_page",
                "confidence": 0.85,
                "match_score": {"score": 0.85, "decision": "matched", "evidence": [reason]},
                "flags": ["cross_page_completeness"],
                "bridge_block_ids": [],
            }
            state.accept_match(proposal, match_record)
            report.accepted.append(proposal)

            # Release any prior HOLD on this legend now that completeness matched it
            state.holds[:] = [
                h
                for h in state.holds
                if not (
                    (h.get("legend_page") if h.get("legend_page") is not None else h.get("page")) == leg_page
                    and str(h.get("legend_block_id", h.get("block_id", ""))) == leg_bid
                )
            ]

            record_arbiter_event(
                arbiter,
                {
                    "seam": "seam2_cross_page_completeness",
                    "legend_page": leg_page,
                    "asset_page": ast_page,
                    "figure_number": fnum,
                    "reason": reason,
                    "applied": True,
                },
            )

        return report


class FinalAccountingPass:
    """Post-processing pass that computes completeness accounting and checks invariants.

    Must run LAST after completeness matching, asset-number recovery, and
    identity finalization so ``state.completeness`` and ``OwnershipLedger``
    invariants reflect the final inventory state.
    """

    name = "final_accounting"

    def run(self, state: Any) -> PassReport:
        report = PassReport(pass_name=self.name)

        numbered_legends: list[dict[str, Any]] = []
        for legend in state.candidate_index.deduped_legends:
            if extract_figure_number(str(legend.get("text", ""))) is not None:
                numbered_legends.append(legend)

        def _page(item: dict[str, Any]) -> int | None:
            page = item.get("legend_page")
            if page is None:
                page = item.get("page", item.get("page_num"))
            try:
                return int(page) if page is not None else None
            except (TypeError, ValueError):
                return None

        def _legend_key(item: dict[str, Any]) -> tuple[int | None, str] | None:
            block_id = item.get("legend_block_id")
            if block_id is None:
                block_id = item.get("block_id")
            return (_page(item), str(block_id)) if block_id is not None else None

        def _has_resolved_assets(match: dict[str, Any]) -> bool:
            assets = match.get("matched_assets") or []
            asset_ids: set[str] = set()
            for asset in assets:
                block_id = asset.get("block_id")
                page = asset.get("page")
                bbox = asset.get("bbox") or []
                if block_id in (None, "") or page is None or len(bbox) < 4:
                    return False
                try:
                    asset_page = int(page)
                    coords = [float(value) for value in bbox[:4]]
                except (TypeError, ValueError):
                    return False
                if asset_page < 1 or not all(math.isfinite(value) for value in coords):
                    return False
                if coords[2] <= coords[0] or coords[3] <= coords[1]:
                    return False
                asset_ids.add(str(block_id))
            declared_ids = {
                str(block_id) for block_id in match.get("asset_block_ids", []) if block_id is not None
            }
            return bool(assets) and bool(declared_ids) and declared_ids == asset_ids

        invalid_matches = [
            match
            for match in state.matches
            if match.get("association_status") in {"HOLD", "RESERVED"} or not _has_resolved_assets(match)
        ]
        for match in invalid_matches:
            page = _page(match)
            block_id = match.get("legend_block_id")
            group = {
                "group_id": match.get("group_id"),
                "page": match.get("page"),
                "bbox": match.get("cluster_bbox"),
                "assets": list(match.get("matched_assets") or []),
            }
            state.hold_legend(
                {
                    "association_status": "HOLD",
                    "page": page,
                    "legend_page": page,
                    "legend_block_id": block_id,
                    "figure_id": match.get("figure_id"),
                    "figure_number": match.get("figure_number"),
                    "text": match.get("text", ""),
                    "hold_reason": match.get("hold_reason") or "asset_evidence_invalid",
                    "candidate_groups": [group],
                    "candidate_assets": list(match.get("matched_assets") or []),
                    "candidate_asset_ids": list(match.get("asset_block_ids") or []),
                    "evidence": list(match.get("group_evidence") or []),
                }
            )
        if invalid_matches:
            invalid_ids = {id(match) for match in invalid_matches}
            state.matches[:] = [match for match in state.matches if id(match) not in invalid_ids]

        matched_legend_keys = {
            key
            for match in state.matches
            if match.get("association_status") not in {"HOLD", "RESERVED"}
            and _has_resolved_assets(match)
            and (key := _legend_key(match)) is not None
        }
        unresolved_legend_keys = {
            key
            for entry in [*state.unresolved, *state.holds]
            if (key := _legend_key(entry)) is not None
        }

        details: list[dict[str, Any]] = []
        matched_count = 0
        unmatched_count = 0
        gap_count = 0

        for legend in numbered_legends:
            key = _legend_key(legend)
            lid = str(legend.get("block_id", ""))
            fig_no = extract_figure_number(str(legend.get("text", "")))

            if key in matched_legend_keys:
                status = "matched"
                matched_count += 1
            elif key in unresolved_legend_keys:
                status = "unmatched"
                unmatched_count += 1
            else:
                status = "gap"
                gap_count += 1

            details.append(
                {
                    "legend_block_id": lid,
                    "page": _page(legend),
                    "figure_number": fig_no,
                    "status": status,
                }
            )

        total = len(numbered_legends)
        accounted_for = matched_count + unmatched_count
        unlabeled_figures = _collect_unlabeled_figures(state)
        state.completeness = {
            "total_numbered_legends": total,
            "accounted_for": accounted_for,
            "gap_count": gap_count,
            "details": details,
            "unlabeled_figures": unlabeled_figures,
        }
        if hasattr(state, "__dict__"):
            state.unlabeled_figures = unlabeled_figures

        for match in state.matches:
            legend_id = str(match.get("legend_block_id", ""))
            asset_records = match.get("matched_assets") or []
            declared_ids = {str(bid) for bid in match.get("asset_block_ids", []) if bid is not None}
            recorded_ids = {str(asset.get("block_id")) for asset in asset_records if asset.get("block_id") is not None}
            if declared_ids != recorded_ids:
                report.invariant_errors.append(
                    f"Legend {legend_id} asset ids do not match page-scoped asset evidence"
                )
            for asset in asset_records:
                page = asset.get("page")
                bid = asset.get("block_id")
                try:
                    ref = ResourceRef(kind="asset", page=int(page), block_id=str(bid))
                except (TypeError, ValueError):
                    report.invariant_errors.append(
                        f"Asset page={page} block_id={bid} for legend {legend_id} has no valid page-scoped identity"
                    )
                    continue
                if state.ledger.owner_of(ref) is None:
                    report.invariant_errors.append(
                        f"Asset page={page} block_id={bid} for legend {legend_id} is not owned in the ledger"
                    )

        if accounted_for != total - gap_count:
            report.invariant_errors.append(
                f"Accounting mismatch: accounted_for={accounted_for} != total={total} - gap_count={gap_count}"
            )

        return report
