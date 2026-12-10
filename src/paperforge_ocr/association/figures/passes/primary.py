"""Primary same-page, continuation, and cross-page reservation/settlement figure passes."""

from __future__ import annotations

import math
from typing import Any

from paperforge_ocr.association._helpers import (
    infer_page_dims,
    record_arbiter_event,
    resolve_arbiter_method,
    resource_page,
)
from paperforge_ocr.association.figures.scoring import (
    _FIGURE_CONTINUATION_PATTERN,
    cluster_bbox,
    estimate_page_height,
    extract_figure_marker,
    extract_figure_number,
    format_figure_id,
    has_strong_interruption,
    is_previous_page_legend_locator,
    is_short_numbered_figure_caption,
    partition_assets_by_caption_bands,
    project_asset_record,
    score_figure_caption,
    score_legend_to_group,
)
from paperforge_ocr.association.pairing.solver import solve_optimal_bipartite_assignment
from paperforge_ocr.association.pairing.types import ClaimProposal, PassReport, ResourceRef


def _asset_area_ratio(asset: dict[str, Any], fpw: float, fph: float) -> float:
    bb = asset.get("bbox") or [0, 0, 0, 0]
    if len(bb) < 4:
        return 1.0
    pw = float(asset.get("page_width") or fpw)
    ph = float(asset.get("page_height") or fph)
    return ((float(bb[2]) - float(bb[0])) * (float(bb[3]) - float(bb[1]))) / max(1e-6, pw * ph)


def _group_is_seam4_non_figure(
    group: dict[str, Any],
    page: int,
    page_blocks: list[dict[str, Any]],
    total_pages: int,
    arbiter: Any,
) -> bool:
    """Return True if all assets in ``group`` are small (<0.08) and Seam 4 scores p_real < 0.20."""
    mbs = group.get("media_blocks") or []
    if not mbs or arbiter is None or getattr(arbiter, "mode", "off") != "hybrid":
        return False
    fpw, fph = infer_page_dims(page_blocks or mbs)
    if any(_asset_area_ratio(a, fpw, fph) >= 0.08 for a in mbs):
        return False
    need_eval = [a for a in mbs if "_seam4_p_real" not in a]
    if need_eval:
        score_fn = resolve_arbiter_method(arbiter, "score_assets_real_figure_batch")
        if score_fn is None:
            return False
        probs = score_fn(page, need_eval, page_blocks, total_pages)
        if not probs:
            return False
        for a, p_val in zip(need_eval, probs, strict=False):
            a["_seam4_p_real"] = float(p_val)
    return all(float(a.get("_seam4_p_real", 1.0)) < 0.20 for a in mbs)


def _closest_asset_to_legend(
    legend: dict[str, Any], assets: list[dict[str, Any]]
) -> dict[str, Any] | None:
    """Return the panel spatially closest/best-aligned to ``legend`` (bbox gap distance)."""
    lb = legend.get("bbox") or legend.get("block_bbox") or [0, 0, 0, 0]
    if len(lb) < 4:
        return None
    best: dict[str, Any] | None = None
    best_key: tuple[float, float] | None = None
    for asset in assets:
        ab = asset.get("bbox") or [0, 0, 0, 0]
        if len(ab) < 4:
            continue
        dx = max(0.0, float(ab[0]) - float(lb[2]), float(lb[0]) - float(ab[2]))
        dy = max(0.0, float(ab[1]) - float(lb[3]), float(lb[1]) - float(ab[3]))
        x_overlap = max(0.0, min(float(ab[2]), float(lb[2])) - max(float(ab[0]), float(lb[0])))
        key = (dx + dy, -x_overlap)
        if best_key is None or key < best_key:
            best_key = key
            best = asset
    return best


def _caption_guided_split_proposals(
    state: Any, proposals: list[ClaimProposal]
) -> tuple[list[ClaimProposal], set[int]]:
    """Split an over-merged multi-asset group competed for by 2+ numbered legends.

    When ``partition_assets_by_caption_bands`` (restricted to the group's own
    assets) assigns >= 1 distinct asset to each competing formal legend, replace
    the whole-group proposals with per-legend band pieces BEFORE bipartite
    commitment, so the losing caption is not dropped. Returns the new proposal
    list plus ``id()``s of the split pieces (for post-B&B re-admission).
    """
    split_ids: set[int] = set()
    if len(proposals) < 2:
        return proposals, split_ids
    candidate_index = getattr(state, "candidate_index", None)
    candidate_groups = getattr(candidate_index, "candidate_groups", []) or []
    group_by_key = {
        (resource_page(g), str(g.get("group_id", ""))): g
        for g in candidate_groups
        if g.get("group_id")
    }
    legend_by_key = {
        (resource_page(leg), str(leg.get("block_id", ""))): leg
        for leg in (getattr(candidate_index, "deduped_legends", []) or [])
    }
    ledger = getattr(state, "ledger", None)
    page_width = float(getattr(getattr(state, "corpus", None), "page_width", 1200.0) or 1200.0)
    by_group: dict[tuple[Any, str], list[ClaimProposal]] = {}
    for prop in proposals:
        if prop.claim_type != "match" or len(prop.legends) != 1 or prop.figure_no is None:
            continue
        if len(prop.groups) != 1 or not prop.groups[0].group_id or len(prop.assets) < 2:
            continue
        by_group.setdefault((prop.legends[0].page, str(prop.groups[0].group_id)), []).append(prop)

    remove_ids: set[int] = set()
    additions: list[ClaimProposal] = []
    for (page, gid), group_props in by_group.items():
        if page is None:
            continue
        per_legend: dict[str, ClaimProposal] = {}
        for prop in group_props:
            lid = str(prop.legends[0].block_id)
            if lid not in per_legend or prop.confidence > per_legend[lid].confidence:
                per_legend[lid] = prop
        if len(per_legend) < 2:
            continue
        captions: list[dict[str, Any]] = []
        for lid in per_legend:
            caption = legend_by_key.get((page, lid))
            if caption is None or extract_figure_number(str(caption.get("text", ""))) is None:
                captions = []
                break
            captions.append(caption)
        if len(captions) != len(per_legend):
            continue
        group = group_by_key.get((page, gid))
        group_asset_ids = frozenset(
            str(bid) for bid in ((group or {}).get("asset_block_ids") or []) if bid is not None
        )
        if len(group_asset_ids) < 2:
            best_prop = max(group_props, key=lambda p: p.confidence)
            group_asset_ids = frozenset(str(a.block_id) for a in best_prop.assets if a.block_id is not None)
        if len(group_asset_ids) < 2:
            continue
        if ledger is not None and any(
            ledger.owner_of_asset(page=int(page), block_id=bid) is not None for bid in group_asset_ids
        ):
            continue
        group_assets = [
            a
            for a in (getattr(state.corpus, "raw_assets", []) or [])
            if resource_page(a) == page and str(a.get("block_id", "")) in group_asset_ids
        ]
        if len(group_assets) < 2 and group is not None:
            group_assets = [
                a
                for a in (group.get("media_blocks") or [])
                if str(a.get("block_id", "")) in group_asset_ids
            ]
        if len(group_assets) < 2:
            continue
        page_height = estimate_page_height(
            [b for b in (getattr(state.corpus, "blocks", []) or []) if resource_page(b) == page]
        )
        bands = partition_assets_by_caption_bands(
            sorted(captions, key=lambda cap: (cap.get("bbox") or [0, 0, 0, 0])[1]),
            group_assets,
            page_height,
            page_width=page_width,
        )
        partitioned: dict[str, list[str]] = {}
        seen: set[str] = set()
        clean = True
        for lid in per_legend:
            ids = [
                str(a.get("block_id"))
                for a in bands.get(lid, [])
                if a.get("block_id") is not None and str(a.get("block_id")) in group_asset_ids
            ]
            if not ids or seen.intersection(ids):
                clean = False
                break
            seen.update(ids)
            partitioned[lid] = ids
        if not clean:
            continue
        for lid, prop in per_legend.items():
            diagnostics = dict(prop.diagnostics or {})
            diagnostics["evidence"] = list(diagnostics.get("evidence") or []) + [
                "caption_guided_group_split",
                "shared_group_caption_band_ownership",
            ]
            piece = ClaimProposal(
                pass_name=prop.pass_name,
                figure_no=prop.figure_no,
                claim_type=prop.claim_type,
                legends=prop.legends,
                assets=[
                    ResourceRef(kind="asset", page=page, block_id=bid) for bid in partitioned[lid]
                ],
                groups=prop.groups,
                confidence=prop.confidence,
                evidence_rank=prop.evidence_rank,
                reason="same_page_caption_guided_split",
                diagnostics=diagnostics,
            )
            additions.append(piece)
            split_ids.add(id(piece))
        remove_ids.update(
            id(p) for p in group_props if str(p.legends[0].block_id) in per_legend
        )
    if not additions:
        return proposals, split_ids
    return [p for p in proposals if id(p) not in remove_ids] + additions, split_ids

def _unnumbered_caption_between(
    upper: dict[str, Any], lower: dict[str, Any], page_blocks: list[dict[str, Any]]
) -> dict[str, Any] | None:
    ub = upper.get("bbox") or []
    lb = lower.get("bbox") or []
    if len(ub) < 4 or len(lb) < 4:
        return None
    up_page = resource_page(upper)
    for blk in page_blocks:
        if up_page is not None and resource_page(blk) != up_page:
            continue
        if str(blk.get("role") or blk.get("seed_role") or "") not in {
            "figure_caption",
            "figure_caption_candidate",
        }:
            continue
        txt = str(blk.get("text") or "").strip()
        if len(txt) < 25 or extract_figure_number(txt) is not None:
            continue
        cbb = blk.get("bbox") or []
        if len(cbb) < 4:
            continue
        if not (float(cbb[1]) >= float(ub[3]) and float(cbb[3]) <= float(lb[1])):
            continue
        if all(
            max(0.0, min(float(cbb[2]), float(xbb[2])) - max(float(cbb[0]), float(xbb[0])))
            / max(1e-6, min(float(cbb[2]) - float(cbb[0]), float(xbb[2]) - float(xbb[0])))
            >= 0.45
            for xbb in (ub, lb)
        ):
            return blk
    return None


def _split_group_by_unnumbered_captions(
    group: dict[str, Any], page_blocks: list[dict[str, Any]]
) -> list[list[dict[str, Any]]]:
    assets = list(group.get("media_blocks") or [])
    if len(assets) < 2:
        return [assets] if assets else []
    ordered = sorted(
        assets,
        key=lambda a: (
            float((a.get("bbox") or [0, 0, 0, 0])[1]),
            float((a.get("bbox") or [0, 0, 0, 0])[0]),
        ),
    )
    subgroups: list[list[dict[str, Any]]] = [[ordered[0]]]
    for asset in ordered[1:]:
        ab = asset.get("bbox") or [0, 0, 0, 0]
        separated = any(
            len(prev.get("bbox") or []) >= 4
            and len(ab) >= 4
            and float((prev.get("bbox") or [0, 0, 0, 0])[3]) <= float(ab[1])
            and _unnumbered_caption_between(prev, asset, page_blocks) is not None
            for prev in subgroups[-1]
        )
        if separated:
            subgroups.append([asset])
        else:
            subgroups[-1].append(asset)
    return subgroups


class PrimarySamePagePass:
    """Match formal legends to same-page semantic candidate groups."""

    name = "primary_same_page"

    def _collect_proposals(self, state: Any) -> list[ClaimProposal]:
        proposals: list[ClaimProposal] = []
        numbered_count_by_page: dict[int, int] = {}
        short_caption_count_by_page: dict[int, int] = {}
        page_blocks_map: dict[int, list[dict[str, Any]]] = {}
        page_height_map: dict[int, float] = {}

        for leg in state.candidate_index.deduped_legends:
            lp = resource_page(leg)
            if lp is not None:
                if extract_figure_number(str(leg.get("text", ""))) is not None:
                    numbered_count_by_page[lp] = numbered_count_by_page.get(lp, 0) + 1
                if is_short_numbered_figure_caption(leg):
                    short_caption_count_by_page[lp] = short_caption_count_by_page.get(lp, 0) + 1

        for blk in state.corpus.blocks:
            bp = resource_page(blk)
            if bp is not None:
                page_blocks_map.setdefault(bp, []).append(blk)
        for bp, blks in page_blocks_map.items():
            page_height_map[bp] = estimate_page_height(blks)

        arbiter = getattr(state, "arbiter", None)
        arb_active = arbiter is not None and getattr(arbiter, "mode", "off") != "off"
        arb_hybrid = arb_active and getattr(arbiter, "mode", "off") == "hybrid"
        total_pages = max((resource_page(b) or 0 for b in state.corpus.blocks), default=1)

        for legend in state.candidate_index.deduped_legends:
            page = resource_page(legend)
            if page is None:
                continue
            if is_previous_page_legend_locator(legend):
                continue
            if legend.get("_figure_continuation"):
                continue

            legend_fig_no = extract_figure_number(str(legend.get("text", "")))
            raw_page_groups = [
                g for g in state.candidate_index.candidate_groups if resource_page(g) == page
            ]
            page_groups: list[dict[str, Any]] = []
            for grp in raw_page_groups:
                pieces = _split_group_by_unnumbered_captions(grp, page_blocks_map.get(page, []))
                if len(pieces) <= 1:
                    page_groups.append(grp)
                    continue
                for k, piece_assets in enumerate(pieces):
                    sub = dict(grp)
                    sub["media_blocks"] = piece_assets
                    sub["asset_block_ids"] = [
                        a.get("block_id") for a in piece_assets if a.get("block_id") is not None
                    ]
                    sub["cluster_bbox"] = cluster_bbox(
                        [a.get("bbox", [0, 0, 0, 0]) for a in piece_assets]
                    )
                    sub["group_id"] = f"{grp.get('group_id') or 'group'}__sep{k}"
                    sub["group_evidence"] = list(grp.get("group_evidence") or []) + [
                        "unnumbered_caption_separator"
                    ]
                    page_groups.append(sub)
            is_complex_page = len(page_groups) >= 2 or numbered_count_by_page.get(page, 0) >= 2
            cand_evals: list[tuple[dict[str, Any], dict[str, Any], bool, float]] = []
            batch_items: list[tuple[dict[str, Any], list[dict[str, Any]]]] = []
            batch_meta: list[tuple[int, bool]] = []

            for group in page_groups:
                if legend_fig_no is None and _group_is_seam4_non_figure(
                    group, page, page_blocks_map.get(page, []), total_pages, arbiter
                ):
                    continue
                gt = group.get("group_type", "")
                n_assets = len(group.get("media_blocks", []))
                if (
                    gt == "distance_cluster"
                    and n_assets >= 2
                    and short_caption_count_by_page.get(page, 0) > 1
                    and is_short_numbered_figure_caption(legend)
                ):
                    continue
                score = score_legend_to_group(
                    legend,
                    group,
                    caption_score=score_figure_caption(
                        legend,
                        nearby_media=True,
                        caption_style_match=False,
                        body_prose_likelihood=False,
                    ),
                    page_width=state.corpus.page_width,
                    page_height=page_height_map.get(page, 0.0),
                    page_blocks=page_blocks_map.get(page, []),
                    page_numbered_legend_count=numbered_count_by_page.get(page, 0),
                )
                v3_matched = score.get("decision") == "matched"
                v3_conf = float(score.get("score", 0.0))
                eval_idx = len(cand_evals)
                cand_evals.append((group, score, v3_matched, v3_conf))
                if arb_active and is_complex_page and (v3_matched or v3_conf >= 0.25):
                    media_blocks = group.get("media_blocks", [])
                    batch_items.append((legend, media_blocks))
                    batch_meta.append((eval_idx, False))
                    if len(media_blocks) >= 3:
                        closest_panel = _closest_asset_to_legend(legend, media_blocks)
                        if closest_panel is not None:
                            batch_items.append((legend, [closest_panel]))
                            batch_meta.append((eval_idx, True))

            p_vis_by_idx: dict[int, float] = {}
            p_panel_by_idx: dict[int, float] = {}
            if batch_items:
                batch_fn = resolve_arbiter_method(
                    arbiter, "score_caption_match_batch", "score_caption_match_groups_batch"
                )
                if batch_fn is not None:
                    res_list = batch_fn(page, batch_items, page_blocks_map.get(page, []))
                    if res_list:
                        for (eval_idx, is_panel), pv in zip(batch_meta, res_list, strict=False):
                            if pv is not None:
                                (p_panel_by_idx if is_panel else p_vis_by_idx)[eval_idx] = float(pv)
                else:
                    single_fn = resolve_arbiter_method(arbiter, "score_caption_match_group")
                    if single_fn is not None:
                        for (eval_idx, is_panel), (lg, mbs) in zip(batch_meta, batch_items, strict=True):
                            pv = single_fn(page, lg, mbs, page_blocks_map.get(page, []))
                            if pv is not None:
                                (p_panel_by_idx if is_panel else p_vis_by_idx)[eval_idx] = float(pv)

            for eval_idx, (group, score, v3_matched, v3_conf) in enumerate(cand_evals):
                final_matched = v3_matched
                final_conf = v3_conf
                extra_evidence: list[str] = []

                if eval_idx in p_vis_by_idx or eval_idx in p_panel_by_idx:
                    p_vis = p_vis_by_idx.get(eval_idx, 0.0)
                    p_panel = p_panel_by_idx.get(eval_idx)
                    if p_panel is not None and p_panel > p_vis:
                        p_vis = p_panel
                        extra_evidence.append("arbiter_caption_match_closest_panel")
                    fused = round(0.40 * v3_conf + 0.60 * p_vis, 4)
                    if v3_matched and p_vis < 0.15 and len(page_groups) >= 2:
                        record_arbiter_event(
                            arbiter,
                            {
                                "seam": "seam2_caption_match",
                                "page": page,
                                "legend_block_id": legend.get("block_id"),
                                "group_id": group.get("group_id"),
                                "action": "veto_match",
                                "v3_conf": round(v3_conf, 4),
                                "p_vis": round(p_vis, 4),
                                "applied": arb_hybrid,
                            },
                        )
                        if arb_hybrid:
                            final_matched = False
                    elif v3_matched:
                        if arb_hybrid:
                            final_conf = fused
                            extra_evidence.append("arbiter_late_fusion")
                    elif not v3_matched and p_vis >= 0.80 and v3_conf >= 0.25:
                        record_arbiter_event(
                            arbiter,
                            {
                                "seam": "seam2_caption_match",
                                "page": page,
                                "legend_block_id": legend.get("block_id"),
                                "group_id": group.get("group_id"),
                                "action": "rescue_match",
                                "v3_conf": round(v3_conf, 4),
                                "p_vis": round(p_vis, 4),
                                "applied": arb_hybrid,
                            },
                        )
                        if arb_hybrid:
                            final_matched = True
                            final_conf = fused
                            extra_evidence.append("arbiter_caption_rescue")

                if not final_matched:
                    continue
                figure_no = extract_figure_number(str(legend.get("text", "")))
                proposals.append(
                    ClaimProposal(
                        pass_name=self.name,
                        figure_no=figure_no,
                        claim_type="match",
                        legends=[
                            ResourceRef(
                                kind="legend", page=page, block_id=legend.get("block_id"), figure_no=figure_no
                            )
                        ],
                        assets=[
                            ResourceRef(kind="asset", page=page, block_id=bid)
                            for bid in group.get("asset_block_ids", [])
                        ],
                        groups=[
                            ResourceRef(
                                kind="group", page=page, block_id=None, group_id=group.get("group_id")
                            )
                        ],
                        confidence=final_conf,
                        evidence_rank=1,
                        reason="same_page_primary",
                        diagnostics={
                            "evidence": list(score.get("evidence", [])) + extra_evidence,
                            "legend_block_id": str(legend.get("block_id", "")),
                        },
                    )
                )

        proposals, split_ids = _caption_guided_split_proposals(state, proposals)

        if arb_hybrid and len(proposals) >= 2:
            by_pg: dict[int, list[ClaimProposal]] = {}
            for prop in proposals:
                pg = prop.legends[0].page
                if pg is not None:
                    by_pg.setdefault(pg, []).append(prop)

            optimized: list[ClaimProposal] = []
            for pg, pg_props in by_pg.items():
                leg_ids = list(dict.fromkeys(str(p.legends[0].block_id) for p in pg_props))
                grp_ids = list(dict.fromkeys(str(p.groups[0].group_id) for p in pg_props))
                if len(leg_ids) < 2 or len(grp_ids) < 2:
                    optimized.extend(pg_props)
                    continue

                grp_y: dict[str, tuple[float, float]] = {}
                for g in state.candidate_index.candidate_groups:
                    if resource_page(g) == pg:
                        cb = g.get("cluster_bbox") or [0, 0, 0, 0]
                        grp_y[str(g.get("group_id"))] = (float(cb[1]), float(cb[0]))
                sorted_grps = sorted(grp_ids, key=lambda gid: grp_y.get(gid, (0.0, 0.0)))
                grp_rank = {gid: idx for idx, gid in enumerate(sorted_grps)}

                leg_fnum: dict[str, int | None] = {}
                for p in pg_props:
                    lid = str(p.legends[0].block_id)
                    if lid not in leg_fnum:
                        leg_fnum[lid] = p.figure_no
                numbered_lids = sorted(
                    (lid for lid, fn in leg_fnum.items() if fn is not None),
                    key=lambda lid: int(leg_fnum[lid] or 0),
                )
                leg_rank = {lid: idx for idx, lid in enumerate(numbered_lids)}
                can_check_mono = len(numbered_lids) == len(leg_ids) and len(leg_ids) == len(grp_ids)

                l_idx_map = {lid: i for i, lid in enumerate(leg_ids)}
                g_idx_map = {gid: j for j, gid in enumerate(grp_ids)}
                weights: dict[tuple[int, int], float] = {}
                prop_by_pair: dict[tuple[int, int], ClaimProposal] = {}
                for p in pg_props:
                    lid = str(p.legends[0].block_id)
                    gid = str(p.groups[0].group_id)
                    i, j = l_idx_map[lid], g_idx_map[gid]
                    w = float(p.confidence)
                    if can_check_mono:
                        dr = abs(leg_rank[lid] - grp_rank[gid])
                        w += 0.05 if dr == 0 else -0.06 * dr
                    if (i, j) not in weights or w > weights[(i, j)]:
                        weights[(i, j)] = w
                        prop_by_pair[(i, j)] = p

                chosen = solve_optimal_bipartite_assignment(
                    len(leg_ids), len(grp_ids), weights, min_weight=0.25
                )
                for i, j, _ in chosen:
                    p = prop_by_pair[(i, j)]
                    ev = list((p.diagnostics or {}).get("evidence") or [])
                    if "bipartite_monotonic_assignment" not in ev:
                        ev.append("bipartite_monotonic_assignment")
                    p.diagnostics["evidence"] = ev
                    optimized.append(p)
            if split_ids:
                covered_legends = {
                    (p.legends[0].page, str(p.legends[0].block_id)) for p in optimized
                }
                covered_assets = {
                    (a.page, str(a.block_id)) for p in optimized for a in p.assets
                }
                for prop in proposals:
                    if id(prop) not in split_ids:
                        continue
                    legend_key = (prop.legends[0].page, str(prop.legends[0].block_id))
                    asset_keys = {(a.page, str(a.block_id)) for a in prop.assets}
                    if legend_key not in covered_legends and asset_keys.isdisjoint(covered_assets):
                        optimized.append(prop)
                        covered_legends.add(legend_key)
                        covered_assets.update(asset_keys)
            return optimized
        return proposals

    def _materialize_match(self, state: Any, proposal: ClaimProposal) -> dict[str, Any]:
        legend = proposal.legends[0]
        page = legend.page
        asset_ids = {str(r.block_id) for r in proposal.assets}
        matched_assets = [
            project_asset_record(a)
            for a in state.corpus.raw_assets
            if resource_page(a) == page and str(a.get("block_id", "")) in asset_ids
        ]
        legend_text = next(
            (
                str(b.get("text", ""))
                for b in state.candidate_index.deduped_legends
                if resource_page(b) == page and str(b.get("block_id", "")) == str(legend.block_id)
            ),
            "",
        )
        figure_no = proposal.figure_no
        marker = extract_figure_marker(legend_text)
        namespace = marker["namespace"]
        if figure_no is None:
            figure_id = f"figure_unknown_{len(state.matches):03d}"
        else:
            figure_id = format_figure_id(
                marker["namespace"],
                marker["number"],
                alpha_prefix=marker["alpha_prefix"],
            )
        return {
            "figure_id": figure_id,
            "figure_namespace": namespace,
            "figure_number": proposal.figure_no,
            "legend_block_id": legend.block_id,
            "page": page,
            "text": legend_text,
            "matched_assets": matched_assets,
            "asset_block_ids": sorted(asset_ids),
            "settlement_type": "same_page",
            "confidence": proposal.confidence,
            "match_score": {
                "score": proposal.confidence,
                "decision": "matched",
                "evidence": proposal.diagnostics["evidence"],
            },
            "flags": [],
            "bridge_block_ids": [],
        }

    def run(self, state: Any) -> PassReport:
        report = PassReport(pass_name=self.name)
        proposals = self._collect_proposals(state)
        sidecar_candidates = state.candidate_index.sidecar_candidates or {}
        for page, captions in sidecar_candidates.items():
            page = int(page)
            caption_ids = {str(caption.get("block_id", "")) for caption in captions}
            numbered_ids = {
                str(legend.get("block_id", ""))
                for legend in state.candidate_index.deduped_legends
                if resource_page(legend) == page
                and extract_figure_number(str(legend.get("text") or "")) is not None
            }
            if len(caption_ids) < 2 or caption_ids != numbered_ids:
                continue

            best_by_caption: dict[tuple[int | None, str], ClaimProposal] = {}
            for proposal in proposals:
                legend = proposal.legends[0]
                key = (legend.page, str(legend.block_id))
                if legend.page == page and str(legend.block_id) in caption_ids:
                    current = best_by_caption.get(key)
                    if current is None or proposal.confidence > current.confidence:
                        best_by_caption[key] = proposal
            if not best_by_caption:
                continue

            best_score = max(proposal.confidence for proposal in best_by_caption.values())
            near_best = [
                (key, proposal)
                for key, proposal in best_by_caption.items()
                if best_score - proposal.confidence < 0.15
            ]
            caption_by_id = {str(caption.get("block_id", "")): caption for caption in captions}
            chosen_key, chosen = min(
                near_best,
                key=lambda item: (
                    (caption_by_id[item[0][1]].get("bbox") or [0, 0, 0, 0])[1],
                    item[0][1],
                ),
            )
            ordered_captions = sorted(
                captions,
                key=lambda caption: (caption.get("bbox") or [0, 0, 0, 0])[1],
            )
            page_assets = [asset for asset in state.corpus.raw_assets if resource_page(asset) == page]
            page_height = estimate_page_height(
                [b for b in state.corpus.blocks if resource_page(b) == page]
            )
            bands = partition_assets_by_caption_bands(
                ordered_captions,
                page_assets,
                page_height,
                page_width=state.corpus.page_width,
            )
            band_assets = bands.get(chosen_key[1], [])
            asset_refs = [
                ResourceRef(kind="asset", page=page, block_id=asset.get("block_id"))
                for asset in band_assets
                if asset.get("block_id") is not None
            ]
            if not asset_refs:
                continue

            diagnostics = dict(chosen.diagnostics)
            diagnostics["evidence"] = list(diagnostics.get("evidence") or []) + ["sidecar_band_ownership"]
            band_proposal = ClaimProposal(
                pass_name=chosen.pass_name,
                figure_no=chosen.figure_no,
                claim_type=chosen.claim_type,
                legends=chosen.legends,
                assets=asset_refs,
                groups=chosen.groups,
                confidence=chosen.confidence,
                evidence_rank=chosen.evidence_rank,
                reason="same_page_sidecar_band",
                diagnostics=diagnostics,
            )
            proposals = [
                proposal
                for proposal in proposals
                if not (
                    proposal.legends[0].page == page
                    and str(proposal.legends[0].block_id) in caption_ids
                )
            ]
            proposals.append(band_proposal)

        shared_groups: dict[tuple[int | None, str | None], list[ClaimProposal]] = {}
        for proposal in proposals:
            if proposal.claim_type != "match" or len(proposal.legends) != 1:
                continue
            group_refs = [group for group in proposal.groups if group.group_id]
            if len(group_refs) == 1:
                key = (proposal.legends[0].page, group_refs[0].group_id)
                shared_groups.setdefault(key, []).append(proposal)

        replaced: set[int] = set()
        band_proposals: list[ClaimProposal] = []
        for (page, _group_id), group_proposals in shared_groups.items():
            by_caption: dict[str, ClaimProposal] = {}
            for proposal in group_proposals:
                if proposal.figure_no is None:
                    continue
                caption_id = str(proposal.legends[0].block_id)
                current = by_caption.get(caption_id)
                if current is None or proposal.confidence > current.confidence:
                    by_caption[caption_id] = proposal
            if len(by_caption) < 2 or page is None:
                continue

            asset_sets = {
                frozenset(str(asset.block_id) for asset in proposal.assets)
                for proposal in by_caption.values()
            }
            if len(asset_sets) != 1 or not next(iter(asset_sets)):
                continue
            group_asset_ids = next(iter(asset_sets))
            captions = {
                str(caption.get("block_id")): caption
                for caption in state.candidate_index.deduped_legends
                if resource_page(caption) == page and str(caption.get("block_id")) in by_caption
            }
            if len(captions) != len(by_caption):
                continue
            page_assets = [asset for asset in state.corpus.raw_assets if resource_page(asset) == page]
            page_height = estimate_page_height(
                [b for b in state.corpus.blocks if resource_page(b) == page]
            )
            bands = partition_assets_by_caption_bands(
                sorted(captions.values(), key=lambda caption: (caption.get("bbox") or [0, 0, 0, 0])[1]),
                page_assets,
                page_height,
                page_width=state.corpus.page_width,
            )
            partitioned = {
                caption_id: [
                    str(asset.get("block_id"))
                    for asset in bands.get(caption_id, [])
                    if asset.get("block_id") is not None
                ]
                for caption_id in by_caption
            }
            assigned_ids = [asset_id for asset_ids in partitioned.values() for asset_id in asset_ids]
            if (
                any(
                    not asset_ids or not set(asset_ids).issubset(group_asset_ids)
                    for asset_ids in partitioned.values()
                )
                or set(assigned_ids) != group_asset_ids
                or len(assigned_ids) != len(set(assigned_ids))
            ):
                continue

            for caption_id, proposal in by_caption.items():
                diagnostics = dict(proposal.diagnostics)
                diagnostics["evidence"] = list(diagnostics.get("evidence") or []) + [
                    "shared_group_caption_band_ownership"
                ]
                band_proposals.append(
                    ClaimProposal(
                        pass_name=proposal.pass_name,
                        figure_no=proposal.figure_no,
                        claim_type=proposal.claim_type,
                        legends=proposal.legends,
                        assets=[
                            ResourceRef(kind="asset", page=page, block_id=asset_id)
                            for asset_id in partitioned[caption_id]
                        ],
                        groups=proposal.groups,
                        confidence=proposal.confidence,
                        evidence_rank=proposal.evidence_rank,
                        reason="same_page_shared_group_band",
                        diagnostics=diagnostics,
                    )
                )
            replaced.update(id(proposal) for proposal in group_proposals)

        if replaced:
            proposals = [p for p in proposals if id(p) not in replaced] + band_proposals

        report.proposals.extend(proposals)
        for proposal in sorted(proposals, key=lambda p: (p.evidence_rank, -p.confidence, -(p.figure_no or -1))):
            conflict = state.ledger.try_claim_assets(
                proposal.assets, owner=proposal.legends[0], reason=proposal.reason
            )
            if conflict is not None:
                report.conflicts.append(conflict)
                report.rejected.append(proposal)
                continue
            state.accept_match(proposal, self._materialize_match(state, proposal))
            report.accepted.append(proposal)

        return report


class CrossPageReservationPass:
    """Reserve unambiguous forward-page asset groups for unmatched captions."""

    name = "cross_page_reservation"

    def run(self, state: Any) -> PassReport:
        report = PassReport(pass_name=self.name)
        unmatched_legends = [
            legend
            for legend in state.candidate_index.deduped_legends
            if not any(
                str(match.get("legend_block_id", "")) == str(legend.get("block_id", ""))
                and (
                    match.get("legend_page")
                    if match.get("legend_page") is not None
                    else match.get("page")
                )
                == resource_page(legend)
                for match in state.matches
            )
        ]

        def group_evidence(group: dict[str, Any]) -> dict[str, Any]:
            group_page = resource_page(group)
            assets = [
                {
                    "page": resource_page(asset) or group_page,
                    "block_id": str(asset.get("block_id")),
                    "bbox": list(asset.get("bbox") or []),
                }
                for asset in group.get("media_blocks", [])
                if asset.get("block_id") is not None
            ]
            return {
                "group_id": group.get("group_id"),
                "page": group_page,
                "bbox": list(group.get("cluster_bbox") or []),
                "assets": assets,
            }

        def hold(legend: dict[str, Any], groups: list[dict[str, Any]], reason: str) -> None:
            candidate_groups = [group_evidence(group) for group in groups]
            candidate_assets = [
                asset for candidate in candidate_groups for asset in candidate["assets"]
            ]
            state.hold_legend(
                {
                    "page": resource_page(legend),
                    "legend_page": resource_page(legend),
                    "legend_block_id": str(legend.get("block_id", "")),
                    "text": str(legend.get("text") or ""),
                    "legend_bbox": list(legend.get("bbox") or []),
                    "association_status": "HOLD",
                    "hold_reason": reason,
                    "candidate_groups": candidate_groups,
                    "candidate_assets": candidate_assets,
                    "candidate_asset_ids": [asset["block_id"] for asset in candidate_assets],
                    "evidence": ["page_gap", reason],
                }
            )

        def group_is_unclaimed(group: dict[str, Any]) -> bool:
            group_page = int(resource_page(group) or 0)
            asset_ids = group.get("asset_block_ids") or [
                asset.get("block_id") for asset in group.get("media_blocks", [])
            ]
            return not any(
                block_id is not None
                and state.ledger.owner_of_asset(page=group_page, block_id=str(block_id)) is not None
                for block_id in asset_ids
            )

        for legend in unmatched_legends:
            page = resource_page(legend)
            if page is None:
                continue
            forward_groups = [
                group
                for group in state.candidate_index.candidate_groups
                if resource_page(group) == page + 1
                and state.ledger.can_claim_group(
                    ResourceRef(
                        kind="group",
                        page=resource_page(group),
                        block_id=None,
                        group_id=group.get("group_id"),
                    )
                )
            ]
            if not forward_groups:
                continue
            if len(forward_groups) > 1:
                hold(legend, forward_groups, "competing_forward_groups")
                continue
            group = forward_groups[0]
            if not group_is_unclaimed(group):
                hold(legend, [group], "forward_group_assets_already_owned")
                continue
            group_page = resource_page(group)
            competing_captions = [
                candidate
                for candidate in unmatched_legends
                if resource_page(candidate) == page
                and str(candidate.get("block_id", "")) != str(legend.get("block_id", ""))
            ]
            local_captions = [
                candidate
                for candidate in unmatched_legends
                if resource_page(candidate) == group_page
            ]
            if competing_captions or local_captions:
                hold(legend, [group], "competing_caption_candidates")
                continue

            group_ref = ResourceRef(
                kind="group", page=group_page, block_id=None, group_id=group.get("group_id")
            )
            candidate_group = group_evidence(group)
            proposal = ClaimProposal(
                pass_name=self.name,
                figure_no=None,
                claim_type="reserve",
                legends=[
                    ResourceRef(
                        kind="legend", page=page, block_id=legend.get("block_id"), figure_no=None
                    )
                ],
                assets=[],
                groups=[group_ref],
                confidence=0.6,
                evidence_rank=2,
                reason="forward_cross_page_candidate",
                diagnostics={
                    "evidence": ["page_gap", "same_page_miss"],
                    "caption_text": str(legend.get("text") or ""),
                    "legend_bbox": list(legend.get("bbox") or []),
                    "candidate_group": candidate_group,
                },
            )
            report.proposals.append(proposal)
            state.ledger.reserve_group(group_ref, reason=proposal.reason)
            state.accept_reservation(proposal)
            report.accepted.append(proposal)
        return report


class CrossPageSettlementPass:
    """Validate or hold cross-page reservations and release group reservations."""

    name = "cross_page_settlement"

    def run(self, state: Any) -> PassReport:
        report = PassReport(pass_name=self.name)
        for reservation in state.reservations:
            if (
                reservation.get("status") != "RESERVED"
                or reservation.get("association_status") == "RESOLVED"
            ):
                continue

            legend = reservation["legends"][0]
            group = reservation["groups"][0]
            legend_page = int(legend["page"])
            legend_id = str(legend["block_id"])
            legend_block = next(
                (
                    item
                    for item in state.candidate_index.deduped_legends
                    if resource_page(item) == legend_page
                    and str(item.get("block_id", "")) == legend_id
                ),
                {},
            )
            caption_text = str(legend_block.get("text") or "").strip()
            caption_bbox = legend_block.get("bbox") or []

            def valid_bbox(bbox: Any) -> bool:
                try:
                    if len(bbox) < 4:
                        return False
                    x1, y1, x2, y2 = (float(value) for value in bbox[:4])
                except (TypeError, ValueError):
                    return False
                return all(math.isfinite(value) for value in (x1, y1, x2, y2)) and x2 > x1 and y2 > y1

            caption_verified = bool(
                caption_text
                and extract_figure_number(caption_text) is not None
                and valid_bbox(caption_bbox)
            )

            def match_caption_page(match: dict[str, Any]) -> int | None:
                page = match.get("legend_page")
                if page is None:
                    page = match.get("page")
                try:
                    return int(page) if page is not None else None
                except (TypeError, ValueError):
                    return None

            matches = [
                match
                for match in state.matches
                if str(match.get("legend_block_id", "")) == legend_id
                and match_caption_page(match) == legend_page
            ]

            def has_resolved_assets(match: dict[str, Any]) -> bool:
                assets = match.get("matched_assets") or []
                declared_ids = {
                    str(block_id)
                    for block_id in match.get("asset_block_ids", [])
                    if block_id not in (None, "")
                }
                asset_ids: set[str] = set()
                asset_keys: set[tuple[int, str]] = set()
                if not assets or not match.get("figure_id") or not declared_ids:
                    return False
                for asset in assets:
                    page = asset.get("page")
                    block_id = asset.get("block_id")
                    bbox = asset.get("bbox") or []
                    if page is None or block_id in (None, "") or not valid_bbox(bbox):
                        return False
                    try:
                        page_i = int(page)
                    except (TypeError, ValueError):
                        return False
                    if page_i < 1 or (page_i, str(block_id)) in asset_keys:
                        return False
                    asset_keys.add((page_i, str(block_id)))
                    asset_ids.add(str(block_id))
                return declared_ids == asset_ids

            resolved_matches = [
                match for match in matches if caption_verified and has_resolved_assets(match)
            ]
            resolved_match_ids = {id(match) for match in resolved_matches}
            invalid_matches = [match for match in matches if id(match) not in resolved_match_ids]
            if not caption_verified:
                hold_reason = "caption_not_verified"
            elif len({match.get("figure_id") for match in resolved_matches}) > 1:
                invalid_matches.extend(resolved_matches)
                resolved_matches = []
                hold_reason = "multiple_matches_for_caption"
            elif resolved_matches:
                hold_reason = ""
            else:
                hold_reason = "asset_evidence_invalid" if matches else "reservation_unresolved"

            invalid_match_ids = {id(match) for match in invalid_matches}
            if invalid_match_ids:
                state.matches[:] = [match for match in state.matches if id(match) not in invalid_match_ids]

            if resolved_matches:
                for match in resolved_matches:
                    match["association_status"] = "RESOLVED"
                    match["delivery_status"] = "PENDING"
                reservation.update(
                    {
                        "status": "RESERVED",
                        "association_status": "RESOLVED",
                        "delivery_allowed": True,
                        "delivery_status": "PENDING",
                        "resolved_by": list(
                            dict.fromkeys(str(match.get("settlement_type") or "") for match in resolved_matches)
                        ),
                        "resolved_figure_id": resolved_matches[0].get("figure_id"),
                        "resolved_caption": {
                            "page": legend_page,
                            "block_id": legend_id,
                            "text": caption_text,
                            "bbox": [float(value) for value in caption_bbox[:4]],
                        },
                        "resolved_assets": [
                            {
                                "page": int(asset["page"]),
                                "block_id": str(asset["block_id"]),
                                "bbox": [float(value) for value in asset["bbox"][:4]],
                            }
                            for match in resolved_matches
                            for asset in match.get("matched_assets", [])
                        ],
                    }
                )
            else:
                diagnostics = reservation.get("diagnostics") or {}
                candidate_group = diagnostics.get("candidate_group") or {
                    "group_id": group.get("group_id"),
                    "page": group.get("page"),
                    "bbox": None,
                    "assets": [],
                }
                reservation.update(
                    {
                        "status": "HOLD",
                        "association_status": "HOLD",
                        "delivery_allowed": False,
                        "delivery_status": "NOT_DELIVERABLE",
                        "hold_reason": hold_reason,
                    }
                )
                state.hold_legend(
                    {
                        "association_status": "HOLD",
                        "page": legend_page,
                        "legend_page": legend_page,
                        "legend_block_id": legend_id,
                        "text": str(legend_block.get("text") or diagnostics.get("caption_text") or ""),
                        "legend_bbox": list(legend_block.get("bbox") or diagnostics.get("legend_bbox") or []),
                        "hold_reason": hold_reason,
                        "candidate_groups": [candidate_group],
                        "candidate_asset_ids": [
                            asset.get("block_id")
                            for asset in candidate_group.get("assets", [])
                            if asset.get("block_id") is not None
                        ],
                        "evidence": list(diagnostics.get("evidence") or []),
                    }
                )

            group_ref = ResourceRef(
                kind="group",
                page=int(group["page"]),
                block_id=None,
                group_id=group.get("group_id"),
            )
            state.ledger.release_group_reservation(
                group_ref,
                reason=f"cross_page_settlement_{reservation.get('association_status', reservation['status']).lower()}",
            )
            state.diagnostics.append(
                {
                    "event": "reservation_settled",
                    "status": reservation.get("association_status", reservation["status"]),
                    "reservation_status": reservation["status"],
                    "legend_page": legend_page,
                    "legend_block_id": legend_id,
                    "group_page": group.get("page"),
                    "group_id": group.get("group_id"),
                }
            )
        return report


class ContinuationCaptionPass:
    """Match continuation captions (e.g. 'Figure 2 (continued)') to same-page or adjacent-page groups."""

    name = "continuation_caption"

    def _collect_proposals(self, state: Any) -> list[ClaimProposal]:
        proposals: list[ClaimProposal] = []
        for legend in state.candidate_index.deduped_legends:
            if not legend.get("_figure_continuation"):
                continue
            page = resource_page(legend)
            if page is None:
                continue
            base_number = legend.get("_continuation_base_number")
            if base_number is None:
                continue

            cleaned = _FIGURE_CONTINUATION_PATTERN.sub("", str(legend.get("text", ""))).strip()
            marker = extract_figure_marker(cleaned)

            page_groups = [g for g in state.candidate_index.candidate_groups if resource_page(g) == page]
            same_page_proposals: list[ClaimProposal] = []
            for group in page_groups:
                score = score_legend_to_group(
                    legend,
                    group,
                    caption_score=score_figure_caption(
                        legend, nearby_media=True, caption_style_match=False, body_prose_likelihood=False
                    ),
                    page_width=state.corpus.page_width,
                )
                if score.get("decision") != "matched":
                    continue
                same_page_proposals.append(
                    ClaimProposal(
                        pass_name=self.name,
                        figure_no=base_number,
                        claim_type="match",
                        legends=[
                            ResourceRef(
                                kind="legend", page=page, block_id=legend.get("block_id"), figure_no=base_number
                            )
                        ],
                        assets=[
                            ResourceRef(kind="asset", page=page, block_id=bid)
                            for bid in group.get("asset_block_ids", [])
                        ],
                        groups=[
                            ResourceRef(
                                kind="group", page=page, block_id=None, group_id=group.get("group_id")
                            )
                        ],
                        confidence=float(score.get("score", 0.85)),
                        evidence_rank=0,
                        reason="continuation_same_page",
                        diagnostics={
                            "evidence": list(score.get("evidence", [])),
                            "legend_block_id": str(legend.get("block_id", "")),
                            "base_number": base_number,
                            "namespace": marker["namespace"],
                            "alpha_prefix": marker["alpha_prefix"],
                        },
                    )
                )
            proposals.extend(same_page_proposals)

            if not same_page_proposals:
                # Pages that carry their own distinct figure legend must not be raided by a
                # neighboring page's continuation caption.
                other_fig_nums_by_page: dict[int, set[int]] = {}
                for leg in state.candidate_index.deduped_legends:
                    if leg.get("_figure_continuation"):
                        continue
                    lpg = resource_page(leg)
                    lfn = extract_figure_number(str(leg.get("text", "")))
                    if lpg is not None and lfn is not None and lfn != base_number:
                        other_fig_nums_by_page.setdefault(lpg, set()).add(lfn)

                for offset in (-1, 1):
                    np = page + offset
                    if np < 1 or has_strong_interruption(np, state.corpus.blocks):
                        continue
                    if other_fig_nums_by_page.get(np):
                        continue
                    np_groups = [
                        g
                        for g in state.candidate_index.candidate_groups
                        if resource_page(g) == np
                        and not any(
                            bid is not None
                            and state.ledger.owner_of_asset(page=np, block_id=str(bid)) is not None
                            for bid in (g.get("asset_block_ids") or ())
                        )
                    ]
                    if not np_groups:
                        continue
                    for group in np_groups:
                        proposals.append(
                            ClaimProposal(
                                pass_name=self.name,
                                figure_no=base_number,
                                claim_type="match",
                                legends=[
                                    ResourceRef(
                                        kind="legend",
                                        page=page,
                                        block_id=legend.get("block_id"),
                                        figure_no=base_number,
                                    )
                                ],
                                assets=[
                                    ResourceRef(kind="asset", page=np, block_id=bid)
                                    for bid in group.get("asset_block_ids", [])
                                ],
                                groups=[
                                    ResourceRef(
                                        kind="group", page=np, block_id=None, group_id=group.get("group_id")
                                    )
                                ],
                                confidence=0.7,
                                evidence_rank=0,
                                reason="continuation_cross_page",
                                diagnostics={
                                    "evidence": [],
                                    "legend_block_id": str(legend.get("block_id", "")),
                                    "base_number": base_number,
                                    "namespace": marker["namespace"],
                                    "alpha_prefix": marker["alpha_prefix"],
                                    "group_page": np,
                                },
                            )
                        )
                    break
        return proposals

    def _materialize_match(self, state: Any, proposal: ClaimProposal) -> dict[str, Any]:
        legend = proposal.legends[0]
        page = legend.page
        legend_text = next(
            (
                str(leg.get("text", ""))
                for leg in state.candidate_index.deduped_legends
                if str(leg.get("block_id", "")) == str(legend.block_id) and resource_page(leg) == page
            ),
            next(
                (
                    str(leg.get("text", ""))
                    for leg in state.candidate_index.deduped_legends
                    if str(leg.get("block_id", "")) == str(legend.block_id)
                ),
                "",
            ),
        )
        marker = extract_figure_marker(legend_text)
        namespace = marker["namespace"]
        base_number = proposal.figure_no
        base_figure_id = (
            format_figure_id(namespace, base_number, alpha_prefix=marker["alpha_prefix"])
            if base_number is not None
            else f"figure_unknown_{len(state.matches):03d}"
        )
        asset_ids = {str(r.block_id) for r in proposal.assets}
        asset_pages = {r.page for r in proposal.assets}
        matched_assets = [
            project_asset_record(a)
            for a in state.corpus.raw_assets
            if str(a.get("block_id", "")) in asset_ids
            and (resource_page(a) in asset_pages or not asset_pages)
        ]
        return {
            "figure_id": base_figure_id,
            "figure_namespace": namespace,
            "figure_number": base_number,
            "legend_block_id": legend.block_id,
            "page": page,
            "text": legend_text,
            "matched_assets": matched_assets,
            "asset_block_ids": sorted(asset_ids),
            "settlement_type": proposal.reason,
            "confidence": proposal.confidence,
            "match_score": {
                "score": proposal.confidence,
                "decision": "matched",
                "evidence": proposal.diagnostics.get("evidence", []),
            },
            "flags": ["continuation"],
            "bridge_block_ids": [],
            "continued_from": base_figure_id,
            "is_continuation": True,
        }

    def run(self, state: Any) -> PassReport:
        report = PassReport(pass_name=self.name)
        proposals = self._collect_proposals(state)
        report.proposals.extend(proposals)

        for proposal in sorted(proposals, key=lambda p: (p.evidence_rank, -p.confidence, -(p.figure_no or -1))):
            conflict = state.ledger.try_claim_assets(
                proposal.assets, owner=proposal.legends[0], reason=proposal.reason
            )
            if conflict is not None:
                report.conflicts.append(conflict)
                report.rejected.append(proposal)
                continue
            state.accept_match(proposal, self._materialize_match(state, proposal))
            report.accepted.append(proposal)
        return report
