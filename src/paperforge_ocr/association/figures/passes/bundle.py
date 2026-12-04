"""LegendBundlePass — match >=3 orphan captions on a pure-caption page to subsequent asset pages."""

from __future__ import annotations

from typing import Any

from paperforge_ocr.association._helpers import resource_page
from paperforge_ocr.association.figures.scoring import (
    extract_figure_marker,
    extract_figure_number,
    format_figure_id,
    project_asset_record,
)
from paperforge_ocr.association.pairing.types import ClaimProposal, PassReport, ResourceRef

_NON_PURE_ROLES = frozenset(
    {
        "body_paragraph",
        "section_heading",
        "subsection_heading",
        "table_caption",
        "table_asset",
        "table_html",
        "backmatter_heading",
        "backmatter_body",
        "reference_item",
    }
)


def _reserved_group_asset_keys(state: Any) -> tuple[set[int], set[tuple[int, str]]]:
    """Collect pages and (page, asset_id) keys covered by reserved groups in OwnershipLedger."""
    reserved_pages: set[int] = set()
    reserved_assets: set[tuple[int, str]] = set()
    for grp in getattr(state.candidate_index, "candidate_groups", None) or ():
        gp = resource_page(grp)
        gid = grp.get("group_id")
        if gp is None or gid is None:
            continue
        group_ref = ResourceRef(kind="group", page=gp, block_id=None, group_id=str(gid))
        if not state.ledger.can_claim_group(group_ref):
            reserved_pages.add(gp)
            for bid in grp.get("asset_block_ids") or ():
                if bid is not None:
                    reserved_assets.add((gp, str(bid)))
            for mb in grp.get("media_blocks") or ():
                if mb.get("block_id") is not None:
                    reserved_assets.add((gp, str(mb.get("block_id"))))
    return reserved_pages, reserved_assets


class LegendBundlePass:
    """Fallback pass: bundle >=3 orphan captions to subsequent pure-asset pages."""

    name = "legend_bundle"

    def run(self, state: Any) -> PassReport:
        report = PassReport(pass_name=self.name)

        matched_legend_ids: set[tuple[Any, str]] = set()
        for m in state.matches:
            lid = m.get("legend_block_id")
            if not lid:
                continue
            mp = m.get("legend_page")
            if mp is None:
                mp = m.get("page")
            matched_legend_ids.add((mp, str(lid)))

        matched_figure_keys: set[tuple[str | None, int]] = set()
        for match in state.matches:
            marker = extract_figure_marker(str(match.get("text") or ""))
            if marker and marker.get("number") is not None:
                matched_figure_keys.add((marker.get("namespace"), marker["number"]))

        unmatched_legends = [
            leg
            for leg in state.candidate_index.deduped_legends
            if (resource_page(leg), str(leg.get("block_id", ""))) not in matched_legend_ids
        ]

        reserved_pages, reserved_assets = _reserved_group_asset_keys(state)
        unmatched_assets: list[dict[str, Any]] = []
        for ast in state.corpus.raw_assets:
            page = resource_page(ast)
            bid = ast.get("block_id")
            if page is None or bid is None:
                continue
            if (page, str(bid)) in reserved_assets or page in reserved_pages:
                continue
            if state.ledger.owner_of_asset(page=page, block_id=str(bid)) is None:
                unmatched_assets.append(ast)

        if not unmatched_legends or not unmatched_assets:
            return report

        bundle_source_ids = state.candidate_index.bundle_source_legend_ids
        page_captions: dict[int, list[dict[str, Any]]] = {}
        for leg in unmatched_legends:
            cp = resource_page(leg)
            if cp is None or extract_figure_number(str(leg.get("text", ""))) is None:
                continue
            if str(leg.get("block_id", "")) in bundle_source_ids:
                marker = extract_figure_marker(str(leg.get("text") or ""))
                if marker and (marker.get("namespace"), marker.get("number")) in matched_figure_keys:
                    continue
            page_captions.setdefault(cp, []).append(leg)

        for cp, caps in sorted(page_captions.items()):
            has_bundle_source = any(str(cap.get("block_id", "")) in bundle_source_ids for cap in caps)
            if len(caps) < 3 and not has_bundle_source:
                continue
            if any(resource_page(a) == cp for a in unmatched_assets):
                continue

            caps_sorted = sorted(caps, key=lambda b: (b.get("bbox") or [0, 0, 0, 0])[1])
            asset_pages: dict[int, list[dict[str, Any]]] = {}
            for ast in unmatched_assets:
                ap = resource_page(ast)
                if ap is None or ap <= cp:
                    continue
                if state.ledger.owner_of_asset(page=ap, block_id=str(ast.get("block_id", ""))) is not None:
                    continue
                asset_pages.setdefault(ap, []).append(ast)

            page_order = sorted(asset_pages.keys())
            if not page_order:
                continue

            intervening_pages = set(range(cp + 1, page_order[0]))
            if any(
                resource_page(b) in intervening_pages and b.get("role", "") in _NON_PURE_ROLES
                for b in state.corpus.blocks
            ):
                continue

            valid_pages = [
                ap
                for ap in page_order
                if ap not in reserved_pages
                and not any(
                    resource_page(b) == ap and b.get("role", "") in _NON_PURE_ROLES
                    for b in state.corpus.blocks
                )
            ]
            if not valid_pages:
                continue

            for idx, cap in enumerate(caps_sorted[: len(valid_pages)]):
                ap = valid_pages[idx]
                page_assets = asset_pages.get(ap, [])
                if not page_assets:
                    continue

                figure_no = extract_figure_number(str(cap.get("text", "")))
                marker = extract_figure_marker(str(cap.get("text", "")))
                namespace = marker["namespace"]

                legend_ref = ResourceRef(
                    kind="legend", page=cp, block_id=cap.get("block_id"), figure_no=figure_no
                )
                asset_refs = [
                    ResourceRef(kind="asset", page=ap, block_id=ast.get("block_id"))
                    for ast in page_assets
                ]
                proposal = ClaimProposal(
                    pass_name=self.name,
                    figure_no=figure_no,
                    claim_type="match",
                    legends=[legend_ref],
                    assets=asset_refs,
                    groups=[],
                    confidence=0.3,
                    evidence_rank=4,
                    reason="legend_bundle",
                    diagnostics={"evidence": ["legend_bundle_fallback"]},
                )

                conflict = state.ledger.try_claim_assets(
                    asset_refs, owner=legend_ref, reason="legend_bundle"
                )
                if conflict is not None:
                    report.conflicts.append(conflict)
                    report.rejected.append(proposal)
                    continue

                matched_assets = [project_asset_record(a) for a in page_assets]
                figure_id = (
                    format_figure_id(
                        marker["namespace"], figure_no, alpha_prefix=marker["alpha_prefix"]
                    )
                    if figure_no is not None
                    else f"figure_unknown_{len(state.matches):03d}"
                )
                match_record = {
                    "figure_id": figure_id,
                    "figure_namespace": namespace,
                    "figure_number": figure_no,
                    "legend_block_id": cap.get("block_id", ""),
                    "page": ap,
                    "text": str(cap.get("text", "")),
                    "matched_assets": matched_assets,
                    "asset_block_ids": sorted(str(a.get("block_id", "")) for a in page_assets),
                    "settlement_type": "legend_bundle",
                    "confidence": 0.3,
                    "match_score": {
                        "score": 0.3,
                        "decision": "matched",
                        "evidence": ["legend_bundle_fallback"],
                    },
                    "flags": ["legend_bundle_match"],
                    "bridge_block_ids": [],
                }
                state.accept_match(proposal, match_record)
                report.accepted.append(proposal)

            newly_matched_count = len(
                [
                    p
                    for p in report.accepted
                    if p.pass_name == self.name
                    and p.diagnostics.get("evidence") == ["legend_bundle_fallback"]
                ]
            )
            if newly_matched_count > 0:
                claimed_ids = {
                    str(a.get("block_id", ""))
                    for m in state.matches[-newly_matched_count:]
                    for a in m.get("matched_assets", [])
                }
                if claimed_ids:
                    unmatched_assets = [
                        a for a in unmatched_assets if str(a.get("block_id", "")) not in claimed_ids
                    ]

        return report
