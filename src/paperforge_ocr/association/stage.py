"""Single figure/table association orchestration stage (zero ocr_bio)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from paperforge_ocr.association._helpers import (
    infer_page_dims,
    match_role,
    record_arbiter_event,
    resolve_arbiter_method,
    resource_page,
)
from paperforge_ocr.association.figures.inventory import (
    attach_ownership_conflicts,
    build_figure_inventory,
    resolve_media_asset_conflicts,
    write_back_figure_roles,
)
from paperforge_ocr.association.figures.reader import synthesize_reader_figures
from paperforge_ocr.association.figures.scoring import extract_figure_number
from paperforge_ocr.association.tables.inventory import (
    build_table_inventory,
    write_back_table_roles,
)
from paperforge_ocr.association.writeback import apply_object_writebacks


@dataclass
class ObjectStageResult:
    """Combined figure, table, and reader projection output from one association pass."""

    figures: dict[str, Any]
    tables: dict[str, Any]
    reader_payload: dict[str, Any]


def _resolve_ref_start_page(structured: list[dict[str, Any]], arbiter: Any = None) -> int | None:
    get_bp = resolve_arbiter_method(arbiter, "get_blueprint")
    if get_bp is not None:
        bp = get_bp()
        bp_ref = getattr(bp, "ref_start_page", None)
        if bp_ref is not None:
            return int(bp_ref)
    for b in structured:
        role = str(b.get("role") or "")
        zone = str(b.get("macro_zone") or b.get("zone") or "").lower()
        if role == "reference_heading" or zone == "references":
            pg = resource_page(b)
            if pg is not None and pg > 0:
                return pg
    return None


def _demote_caption_next_to_pruned_assets(
    structured: list[dict[str, Any]],
    figures: dict[str, Any],
    pruned_assets_by_page: dict[int, list[dict[str, Any]]],
) -> None:
    """Demote unnumbered unmatched captions adjacent to Seam-4-pruned non-figure assets."""
    if not pruned_assets_by_page:
        return
    matched_legend_keys: set[tuple[int, str]] = set()
    for mf in figures.get("matched_figures") or ():
        lpg = int(mf.get("legend_page") or resource_page(mf) or 0)
        lbid = mf.get("legend_block_id")
        if lbid is not None:
            matched_legend_keys.add((lpg, str(lbid)))

    demoted_keys: set[tuple[int, str]] = set()
    for blk in structured:
        pg = resource_page(blk) or 0
        pruned_list = pruned_assets_by_page.get(pg)
        if not pruned_list:
            continue
        bid = str(blk.get("block_id") or "")
        if (pg, bid) in matched_legend_keys or blk.get("_object_owner_id"):
            continue
        if match_role(blk) not in {"figure_caption", "figure_caption_candidate"}:
            continue
        text = str(blk.get("text") or "").strip()
        if not text or extract_figure_number(text) is not None:
            continue
        bb = blk.get("bbox") or []
        if len(bb) < 4:
            continue
        pw = float(blk.get("page_width") or 1200.0)
        ph = float(blk.get("page_height") or 1600.0)
        max_xgap = max(80.0, pw * 0.08) if pw > 10.0 else 0.08
        max_ygap = max(60.0, ph * 0.04) if ph > 10.0 else 0.04
        for pa in pruned_list:
            pbb = pa.get("bbox") or []
            if len(pbb) < 4:
                continue
            y_ov = max(0.0, min(float(bb[3]), float(pbb[3])) - max(float(bb[1]), float(pbb[1])))
            x_ov = max(0.0, min(float(bb[2]), float(pbb[2])) - max(float(bb[0]), float(pbb[0])))
            x_gap = max(0.0, float(bb[0]) - float(pbb[2]), float(pbb[0]) - float(bb[2]))
            y_gap = max(0.0, float(bb[1]) - float(pbb[3]), float(pbb[1]) - float(bb[3]))
            if (y_ov > 0 and x_gap <= max_xgap) or (x_ov > 0 and y_gap <= max_ygap):
                blk["role"] = "body_paragraph"
                blk["role_candidate"] = "body_paragraph"
                demoted_keys.add((pg, bid))
                break

    if demoted_keys and figures.get("unmatched_legends"):
        figures["unmatched_legends"] = [
            u
            for u in figures["unmatched_legends"]
            if (int(resource_page(u) or 0), str(u.get("block_id") or "")) not in demoted_keys
        ]


def run_association_stage(
    structured: list[dict[str, Any]],
    *,
    page_pdf_lines_by_page: dict[int, list[dict[str, Any]]] | None = None,
    arbiter: Any = None,
) -> ObjectStageResult:
    """Match figures and tables, resolve cross-type conflicts, and run Seam 4 semantic asset filter."""
    if arbiter is not None and getattr(arbiter, "mode", "off") != "off":
        get_bp = resolve_arbiter_method(arbiter, "get_blueprint")
        prep_fn = resolve_arbiter_method(arbiter, "prepare_document")
        if prep_fn is not None and (get_bp is None or get_bp() is None):
            prep_fn(structured)

    figures = build_figure_inventory(
        structured,
        page_pdf_lines_by_page=page_pdf_lines_by_page,
        arbiter=arbiter,
    )
    # Build tables from the SAME unmodified snapshot: figure writeback would
    # pre-mutate ambiguous media_asset blocks into figure_asset and starve tables.
    tables = build_table_inventory(structured, arbiter=arbiter)
    resolve_media_asset_conflicts(figures, tables, structured=structured)
    write_back_figure_roles(figures, structured)

    # Seam 4 visual asset semantic filter (uncaged across all pages):
    # prune decorative badges & author portraits AFTER table inventory + conflict resolution.
    if (
        arbiter is not None
        and getattr(arbiter, "mode", "off") == "hybrid"
        and figures.get("unmatched_assets")
    ):
        score_assets_fn = resolve_arbiter_method(arbiter, "score_assets_real_figure_batch")
        if score_assets_fn is not None:
            ref_start_page = _resolve_ref_start_page(structured, arbiter)
            total_pages = max((resource_page(b) or 0 for b in structured), default=1)
            by_pg_blocks: dict[int, list[dict[str, Any]]] = {}
            for b in structured:
                pg = resource_page(b)
                if pg is not None:
                    by_pg_blocks.setdefault(pg, []).append(b)
            cand_by_pg: dict[int, list[tuple[dict[str, Any], float]]] = {}
            for ua in figures["unmatched_assets"]:
                upg = resource_page(ua) or 0
                pg_blks = by_pg_blocks.get(upg, [])
                fpw, fph = infer_page_dims(pg_blks or [ua])
                bb = ua.get("bbox") or [0, 0, 0, 0]
                pw = float(ua.get("page_width") or fpw)
                ph = float(ua.get("page_height") or fph)
                area = (
                    ((float(bb[2]) - float(bb[0])) * (float(bb[3]) - float(bb[1]))) / max(1e-6, pw * ph)
                    if len(bb) >= 4
                    else 1.0
                )
                if area < 0.08:
                    cand_by_pg.setdefault(upg, []).append((ua, area))

            pruned_keys: set[tuple[int, str]] = set()
            pruned_by_pg: dict[int, list[dict[str, Any]]] = {}
            for upg, ulist_with_area in cand_by_pg.items():
                pg_blks = by_pg_blocks.get(upg, [])
                need_eval = [ua for ua, _ in ulist_with_area if "_seam4_p_real" not in ua]
                if need_eval:
                    probs = score_assets_fn(upg, need_eval, pg_blks, total_pages)
                    if probs:
                        for ua, p_val in zip(need_eval, probs, strict=False):
                            ua["_seam4_p_real"] = float(p_val)
                for ua, area in ulist_with_area:
                    if "_seam4_p_real" not in ua:
                        continue
                    p_real = float(ua["_seam4_p_real"])
                    if p_real < 0.20 and area < 0.08:
                        pruned_keys.add((upg, str(ua.get("block_id", ""))))
                        pruned_by_pg.setdefault(upg, []).append(ua)
                        ua["_non_body_media"] = True
                        ua["render_default"] = False
                        ua["index_default"] = False
                        if ref_start_page is not None and upg >= ref_start_page:
                            ua["role"] = "author_bio_asset"
                            ua["_object_owner_family"] = "author_bio"
                        elif upg == 1:
                            ua["role"] = "noise"
                        else:
                            ua["role"] = "author_bio_asset"
                        ua["role_candidate"] = ua["role"]
                        record_arbiter_event(
                            arbiter,
                            {
                                "seam": "seam4_asset_semantic",
                                "page": upg,
                                "block_id": ua.get("block_id"),
                                "action": "prune_non_figure_asset",
                                "p_real_figure": round(p_real, 4),
                                "area": round(area, 4),
                                "applied": True,
                            },
                        )
            if pruned_keys:
                figures["unmatched_assets"] = [
                    ua
                    for ua in figures["unmatched_assets"]
                    if (resource_page(ua) or 0, str(ua.get("block_id", ""))) not in pruned_keys
                ]
                _demote_caption_next_to_pruned_assets(structured, figures, pruned_by_pg)
            for b in structured:
                b.pop("_seam4_p_real", None)

    attach_ownership_conflicts(figures, tables)
    reader_payload = synthesize_reader_figures(figures, structured_blocks=structured)
    return ObjectStageResult(figures=figures, tables=tables, reader_payload=reader_payload)


def commit_object_roles(
    structured: list[dict[str, Any]],
    figures: dict[str, Any],
    tables: dict[str, Any],
    *,
    arbiter: Any = None,
) -> None:
    """Apply resolved ownership & Seam 4 inner_text veto/rescue onto structured blocks."""
    if arbiter is not None and getattr(arbiter, "mode", "off") != "off":
        get_bp = resolve_arbiter_method(arbiter, "get_blueprint")
        prep_fn = resolve_arbiter_method(arbiter, "prepare_document")
        if prep_fn is not None and (get_bp is None or get_bp() is None):
            prep_fn(structured)

    apply_object_writebacks(
        structured_blocks=structured,
        figure_inventory=figures,
        table_inventory=tables,
        arbiter=arbiter,
    )
    write_back_table_roles(tables, structured)
