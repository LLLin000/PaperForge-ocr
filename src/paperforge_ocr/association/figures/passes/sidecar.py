"""SidecarPass — rescue narrow side-column or row-coupled figure captions."""

from __future__ import annotations

from typing import Any

from paperforge_ocr.association._helpers import resource_page
from paperforge_ocr.association.figures.scoring import (
    estimate_page_height,
    extract_figure_marker,
    extract_figure_number,
    format_figure_id,
    has_protected_figure_ownership,
    partition_assets_by_caption_bands,
    project_asset_record,
)
from paperforge_ocr.association.pairing.types import ClaimProposal, PassReport, ResourceRef


class SidecarPass:
    """Fallback pass matching narrow captions to same-page assets via caption-aligned bands."""

    name = "sidecar"

    def run(self, state: Any) -> PassReport:
        report = PassReport(pass_name=self.name)
        sidecar_candidates = getattr(state.candidate_index, "sidecar_candidates", None) or {}

        for page, narrow_captions in sidecar_candidates.items():
            page_assets = [a for a in state.corpus.raw_assets if resource_page(a) == page]
            if not page_assets:
                continue

            page_blocks = [b for b in state.corpus.blocks if resource_page(b) == page]
            page_height = estimate_page_height(page_blocks)
            bands = partition_assets_by_caption_bands(
                narrow_captions,
                page_assets,
                page_height,
                page_width=state.corpus.page_width,
            )

            for caption in narrow_captions:
                cid = str(caption.get("block_id", ""))
                caption_page = resource_page(caption)
                if len(narrow_captions) == 1:
                    already_matched = any(
                        str(m.get("legend_block_id", "")) == cid
                        and (
                            (m.get("legend_page") if m.get("legend_page") is not None else m.get("page"))
                            == caption_page
                        )
                        for m in state.matches
                    )
                    if already_matched:
                        continue
                else:
                    protected = any(
                        str(match.get("legend_block_id", "")) == cid
                        and (
                            (
                                match.get("legend_page")
                                if match.get("legend_page") is not None
                                else match.get("page")
                            )
                            == caption_page
                        )
                        and has_protected_figure_ownership(match)
                        for match in state.matches
                    )
                    if protected:
                        continue

                band_assets = bands.get(cid, [])
                existing_asset_ids = {
                    str(asset_id)
                    for match in state.matches
                    if str(match.get("legend_block_id", "")) == cid
                    and (
                        match.get("legend_page")
                        if match.get("legend_page") is not None
                        else match.get("page")
                    )
                    == caption_page
                    for asset_id in match.get("asset_block_ids", [])
                }
                band_assets = [
                    asset
                    for asset in band_assets
                    if str(asset.get("block_id", "")) not in existing_asset_ids
                ]
                if not band_assets:
                    continue

                asset_refs = [
                    ResourceRef(kind="asset", page=apage, block_id=str(asset.get("block_id", "")))
                    for asset in band_assets
                    if (apage := resource_page(asset)) is not None
                ]
                if not asset_refs:
                    continue

                legend_ref = ResourceRef(kind="legend", page=page, block_id=cid)
                figure_text = str(caption.get("text", ""))
                figure_no = extract_figure_number(figure_text)

                proposal = ClaimProposal(
                    pass_name=self.name,
                    figure_no=figure_no,
                    claim_type="match",
                    legends=[legend_ref],
                    assets=asset_refs,
                    groups=[],
                    confidence=0.3,
                    evidence_rank=5,
                    reason="sidecar_match",
                    diagnostics={"caption_block_id": cid, "page": page},
                )
                conflict = state.ledger.try_claim_assets(
                    proposal.assets, owner=proposal.legends[0], reason=proposal.reason
                )
                if conflict is not None:
                    report.conflicts.append(conflict)
                    report.rejected.append(proposal)
                    continue

                marker = extract_figure_marker(figure_text)
                if figure_no is None:
                    figure_id = f"figure_unknown_{len(state.matches):03d}"
                else:
                    figure_id = format_figure_id(
                        marker["namespace"],
                        marker["number"],
                        alpha_prefix=marker["alpha_prefix"],
                    )

                match_record = {
                    "legend_block_id": cid,
                    "figure_id": figure_id,
                    "figure_number": figure_no,
                    "text": figure_text,
                    "settlement_type": "sidecar",
                    "flags": ["sidecar_match"],
                    "page": page,
                    "matched_assets": [project_asset_record(a) for a in band_assets],
                    "asset_block_ids": sorted({str(a.get("block_id", "")) for a in band_assets}),
                    "legend_page": page,
                    "asset_pages": sorted(
                        {ap for a in band_assets if (ap := resource_page(a)) is not None}
                    ),
                    "evidence": [],
                    "pass_name": self.name,
                }
                state.accept_match(proposal, match_record)
                report.accepted.append(proposal)

        return report
