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
from paperforge_ocr.association.figures.scoring import (
    cluster_bbox,
    extract_figure_number,
    project_asset_record,
)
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

def _valid_bbox(obj: Any) -> list[float] | None:
    if not isinstance(obj, dict):
        return None
    for key in ("bbox", "cluster_bbox", "crop_bbox", "asset_bbox", "_container_bbox"):
        bb = obj.get(key)
        if isinstance(bb, (list, tuple)) and len(bb) >= 4:
            return [float(bb[0]), float(bb[1]), float(bb[2]), float(bb[3])]
    return None


def _union_bbox(bbs: list[list[float]]) -> list[float] | None:
    valid = [b for b in bbs if len(b) >= 4]
    if not valid:
        return None
    return cluster_bbox(valid)


def _overlap_ratio(a: list[float], b: list[float], *, vertical: bool) -> float:
    if vertical:
        ov = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
        denom = max(1e-6, min(a[3] - a[1], b[3] - b[1]))
    else:
        ov = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
        denom = max(1e-6, min(a[2] - a[0], b[2] - b[0]))
    return ov / denom


def _h_gap(a: list[float], b: list[float]) -> float:
    return max(0.0, float(b[0]) - float(a[2]), float(a[0]) - float(b[2]))


_PROSE_LIKE_ROLES = frozenset(
    {"body_paragraph", "section_heading", "subsection_heading", "sub_subsection_heading"}
)
_INTERVENING_CAPTION_ROLES = _PROSE_LIKE_ROLES | frozenset(
    {"figure_caption", "figure_caption_candidate"}
)


def _has_intervening(
    structured: list[dict[str, Any]],
    page: int,
    excluded: set[str],
    first: list[float],
    second: list[float],
    roles: frozenset[str],
    *,
    vertical: bool = True,
) -> bool:
    if vertical:
        top, bottom = (first, second) if first[1] <= second[1] else (second, first)
        for blk in structured:
            if (resource_page(blk) or 0) != page or str(blk.get("block_id", "")) in excluded:
                continue
            if match_role(blk) not in roles and str(blk.get("role", "") or "") not in roles:
                continue
            bb = _valid_bbox(blk)
            if bb is None:
                continue
            if float(bb[1]) >= float(top[3]) - 1.0 and float(bb[3]) <= float(bottom[1]) + 1.0:
                if float(bb[3]) > float(top[3]) and float(bb[1]) < float(bottom[1]):
                    if _overlap_ratio(bb, top, vertical=False) > 0 or _overlap_ratio(bb, bottom, vertical=False) > 0:
                        return True
    else:
        left, right = (first, second) if first[0] <= second[0] else (second, first)
        for blk in structured:
            if (resource_page(blk) or 0) != page or str(blk.get("block_id", "")) in excluded:
                continue
            if match_role(blk) not in roles and str(blk.get("role", "") or "") not in roles:
                continue
            bb = _valid_bbox(blk)
            if bb is None:
                continue
            if float(bb[0]) >= float(left[2]) - 1.0 and float(bb[2]) <= float(right[0]) + 1.0:
                if float(bb[2]) > float(left[2]) and float(bb[0]) < float(right[0]):
                    if _overlap_ratio(bb, left, vertical=True) > 0 or _overlap_ratio(bb, right, vertical=True) > 0:
                        return True
    return False


def _table_asset_ids(tbl: dict[str, Any]) -> set[str]:
    ids: set[str] = set()
    if tbl.get("asset_block_id"):
        ids.add(str(tbl.get("asset_block_id")))
    for seg in tbl.get("segments") or []:
        if isinstance(seg, dict) and seg.get("asset_block_id"):
            ids.add(str(seg.get("asset_block_id")))
    return ids


def _resolve_composite_figure_table_objects(
    figures: dict[str, Any], tables: dict[str, Any], structured: list[dict[str, Any]]
) -> None:
    """Absorb tightly-adjacent table/visual panels across figure/table inventories (zero dual-ownership)."""
    if not structured or not isinstance(figures, dict) or not isinstance(tables, dict):
        return
    by_key: dict[tuple[int, str], dict[str, Any]] = {
        (resource_page(b) or 0, str(b.get("block_id", ""))): b for b in structured
    }
    table_entries: list[dict[str, Any]] = [t for t in (tables.get("tables") or []) if isinstance(t, dict)]
    blocks_by_page: dict[int, list[dict[str, Any]]] = {}
    for b in structured:
        blocks_by_page.setdefault(resource_page(b) or 0, []).append(b)

    def page_dims(page: int, ref: dict[str, Any] | None) -> tuple[float, float]:
        if ref is not None:
            pw = float(ref.get("page_width") or 0.0)
            ph = float(ref.get("page_height") or 0.0)
            if pw > 10.0 and ph > 10.0:
                return pw, ph
        return infer_page_dims(blocks_by_page.get(page) or structured)

    # 图包表: numbered figure absorbs a tightly side-by-side unnumbered/unowned table panel.
    absorbed_table_ids: set[tuple[int, str]] = set()
    for fig in figures.get("matched_figures") or []:
        if not isinstance(fig, dict):
            continue
        fig_page = int(fig.get("legend_page") or fig.get("page") or resource_page(fig) or 0)
        legend_blk = by_key.get((fig_page, str(fig.get("legend_block_id", ""))))
        fig_text = str(fig.get("text") or fig.get("caption_text") or "")
        if not fig_text and legend_blk is not None:
            fig_text = str(legend_blk.get("text", "") or "")
        if extract_figure_number(fig_text) is None:
            continue
        caption_bbox = _valid_bbox(legend_blk) if legend_blk is not None else None
        if caption_bbox is None and isinstance(fig.get("legend_bbox"), (list, tuple)) and len(fig["legend_bbox"]) >= 4:
            caption_bbox = [float(x) for x in fig["legend_bbox"][:4]]
        fig_asset_blocks: list[dict[str, Any]] = []
        seen_asset_ids: set[str] = set()
        for entry in fig.get("matched_assets") or []:
            if not isinstance(entry, dict):
                continue
            bid = str(entry.get("block_id", ""))
            if not bid or bid in seen_asset_ids:
                continue
            seen_asset_ids.add(bid)
            blk = by_key.get((int(entry.get("page") or fig_page), bid))
            if blk is not None:
                fig_asset_blocks.append(blk)
            elif _valid_bbox(entry) is not None:
                fig_asset_blocks.append({**entry, "page": entry.get("page") or fig_page})
        for bid_raw in fig.get("asset_block_ids") or []:
            bid = str(bid_raw)
            if bid and bid not in seen_asset_ids:
                blk = by_key.get((fig_page, bid))
                if blk is not None:
                    fig_asset_blocks.append(blk)
                    seen_asset_ids.add(bid)
        fig_bbs = [bb for b in fig_asset_blocks if (bb := _valid_bbox(b)) is not None]
        fig_bbox = _union_bbox(fig_bbs)
        if fig_bbox is None:
            continue
        pw, ph = page_dims(fig_page, legend_blk or (fig_asset_blocks[0] if fig_asset_blocks else None))
        for tbl_blk in blocks_by_page.get(fig_page, []):
            if match_role(tbl_blk) not in {"table_html", "table_asset"} and str(tbl_blk.get("role", "") or "") not in {
                "table_html",
                "table_asset",
            }:
                continue
            bid = str(tbl_blk.get("block_id", ""))
            if not bid or (fig_page, bid) in absorbed_table_ids or bid in seen_asset_ids:
                continue
            tbbox = _valid_bbox(tbl_blk)
            if tbbox is None:
                continue
            owners = [t for t in table_entries if t.get("has_asset") and bid in _table_asset_ids(t)]
            if any(t.get("formal_table_number") is not None for t in owners):
                continue
            if _overlap_ratio(fig_bbox, tbbox, vertical=True) < 0.55:
                continue
            if _h_gap(fig_bbox, tbbox) > 0.05 * pw:
                continue
            combined = _union_bbox([fig_bbox, tbbox])
            if combined is None:
                continue
            if caption_bbox is not None:
                if _overlap_ratio(combined, caption_bbox, vertical=False) < 0.45:
                    continue
                if combined[3] <= caption_bbox[1]:
                    v_gap = float(caption_bbox[1]) - float(combined[3])
                elif caption_bbox[3] <= combined[1]:
                    v_gap = float(combined[1]) - float(caption_bbox[3])
                else:
                    v_gap = -1.0
                if v_gap < -0.01 * ph or v_gap > 0.05 * ph:
                    continue
                excluded = {str(fig.get("legend_block_id", "")), bid} | seen_asset_ids
                if _has_intervening(structured, fig_page, excluded, combined, caption_bbox, _PROSE_LIKE_ROLES):
                    continue
            fig.setdefault("embedded_table_block_ids", [])
            if bid not in [str(x) for x in fig["embedded_table_block_ids"]]:
                fig["embedded_table_block_ids"].append(bid)
            matched_assets = fig.setdefault("matched_assets", [])
            if bid not in {str(a.get("block_id", "")) for a in matched_assets if isinstance(a, dict)}:
                matched_assets.append(project_asset_record(tbl_blk))
            asset_ids = fig.setdefault("asset_block_ids", [])
            if bid not in [str(x) for x in asset_ids]:
                asset_ids.append(bid)
            expanded = _union_bbox([combined, *[bb for b in (_valid_bbox(fig),) if bb is not None]])
            fig["cluster_bbox"] = expanded
            fig["crop_bbox"] = expanded
            for owner in owners:
                if owner.get("formal_table_number") is not None:
                    continue
                owner["has_asset"] = False
                owner["match_status"] = "absorbed_into_figure"
                owner["absorbed_by_figure_id"] = fig.get("figure_id", "")
                owner["segments"] = []
                owner["asset_block_id"] = None
                owner["asset_bbox"] = []
                if isinstance(owner.get("consumed_block_ids"), list):
                    owner["consumed_block_ids"] = [
                        c for c in owner["consumed_block_ids"] if str(c) != bid
                    ]
            if isinstance(tables.get("unmatched_assets"), list):
                tables["unmatched_assets"] = [
                    a
                    for a in tables["unmatched_assets"]
                    if not (isinstance(a, dict) and (resource_page(a) or 0) == fig_page and str(a.get("block_id", "")) == bid)
                ]
            absorbed_table_ids.add((fig_page, bid))
            seen_asset_ids.add(bid)
            fig_bbox = combined

    # 表包图: numbered table absorbs a tightly adjacent unmatched visual asset.
    removed_keys: set[tuple[int, str]] = set()
    unmatched_assets = figures.get("unmatched_assets") or []
    for tbl in table_entries:
        if tbl.get("formal_table_number") is None or not tbl.get("has_asset"):
            continue
        tbl_page = int(tbl.get("page") or resource_page(tbl) or 0)
        tbl_bbs: list[list[float]] = []
        if isinstance(tbl.get("asset_bbox"), (list, tuple)) and len(tbl["asset_bbox"]) >= 4:
            tbl_bbs.append([float(x) for x in tbl["asset_bbox"][:4]])
        for seg in tbl.get("segments") or []:
            if isinstance(seg, dict):
                if isinstance(seg.get("asset_bbox"), (list, tuple)) and len(seg["asset_bbox"]) >= 4:
                    tbl_bbs.append([float(x) for x in seg["asset_bbox"][:4]])
                seg_blk = by_key.get((int(seg.get("page") or tbl_page), str(seg.get("asset_block_id", ""))))
                if seg_blk is not None and (bb := _valid_bbox(seg_blk)) is not None:
                    tbl_bbs.append(bb)
        if tbl.get("asset_block_id"):
            ablk = by_key.get((tbl_page, str(tbl["asset_block_id"])))
            if ablk is not None and (bb := _valid_bbox(ablk)) is not None:
                tbl_bbs.append(bb)
        tbl_bbox = _union_bbox(tbl_bbs)
        if tbl_bbox is None:
            continue
        cap_blk = by_key.get((tbl_page, str(tbl.get("caption_block_id", ""))))
        pw, ph = page_dims(tbl_page, cap_blk or tbl)
        owned_ids = _table_asset_ids(tbl) | {str(c) for c in (tbl.get("consumed_block_ids") or [])}
        for ua in list(unmatched_assets):
            if not isinstance(ua, dict) or (resource_page(ua) or 0) != tbl_page:
                continue
            raw = str(ua.get("raw_label", "") or "").strip().lower()
            role = match_role(ua)
            if raw not in {"image", "chart", "figure"} and role not in {"media_asset", "figure_asset"}:
                continue
            bid = str(ua.get("block_id", ""))
            if not bid or bid in owned_ids or (tbl_page, bid) in removed_keys:
                continue
            ubbox = _valid_bbox(ua)
            if ubbox is None:
                continue
            side = _overlap_ratio(tbl_bbox, ubbox, vertical=True) >= 0.55 and _h_gap(tbl_bbox, ubbox) <= 0.04 * pw
            v_gap = float(ubbox[1]) - float(tbl_bbox[3])
            below = (
                _overlap_ratio(tbl_bbox, ubbox, vertical=False) >= 0.65
                and 0.0 <= v_gap <= 0.03 * ph
            )
            if not side and not below:
                continue
            excluded = owned_ids | {bid, str(tbl.get("caption_block_id", ""))}
            if below and _has_intervening(
                structured, tbl_page, excluded, tbl_bbox, ubbox, _INTERVENING_CAPTION_ROLES
            ):
                continue
            if side and _has_intervening(
                structured,
                tbl_page,
                excluded,
                tbl_bbox,
                ubbox,
                _INTERVENING_CAPTION_ROLES,
                vertical=False,
            ):
                continue
            tbl.setdefault("segments", []).append(
                {
                    "page": tbl_page,
                    "asset_block_id": bid,
                    "asset_bbox": ubbox,
                    "segment_kind": "embedded_visual",
                    "is_continuation": False,
                }
            )
            consumed = tbl.setdefault("consumed_block_ids", [])
            if bid not in [str(c) for c in consumed]:
                consumed.append(bid)
            owned_ids.add(bid)
            removed_keys.add((tbl_page, bid))
            tbl_bbox = _union_bbox([tbl_bbox, ubbox]) or tbl_bbox
    if removed_keys:
        figures["unmatched_assets"] = [
            ua
            for ua in unmatched_assets
            if (resource_page(ua) or 0, str(ua.get("block_id", ""))) not in removed_keys
        ]


def _record_text_box_figures(figures: dict[str, Any], structured: list[dict[str, Any]]) -> None:
    """Record legends framed by an L2 visual container of text/formula blocks (no suppression)."""
    if not structured or not isinstance(figures, dict):
        return
    by_key: dict[tuple[int, str], dict[str, Any]] = {
        (resource_page(b) or 0, str(b.get("block_id", ""))): b for b in structured
    }
    containers: dict[tuple[int, tuple[float, ...] | str], dict[str, Any]] = {}
    for blk in structured:
        if not blk.get("_in_visual_container"):
            continue
        page = resource_page(blk) or 0
        cb = blk.get("_container_bbox")
        explicit = (
            tuple(float(x) for x in cb[:4])
            if isinstance(cb, (list, tuple)) and len(cb) >= 4
            else None
        )
        key: tuple[int, tuple[float, ...] | str] = (page, explicit if explicit is not None else "page")
        entry = containers.setdefault(key, {"bbox": list(explicit) if explicit else None, "members": [], "has_image": False})
        raw = str(blk.get("raw_label", "") or "").strip().lower()
        role = match_role(blk)
        if raw in {"image", "chart", "figure", "table", "table_image"} or role in {
            "media_asset",
            "figure_asset",
            "table_html",
            "table_asset",
        }:
            entry["has_image"] = True
        else:
            entry["members"].append(blk)
    for entry in containers.values():
        if entry["bbox"] is None:
            entry["bbox"] = _union_bbox([bb for b in entry["members"] if (bb := _valid_bbox(b)) is not None])
    records = figures.setdefault("text_box_figures", [])
    recorded = {(int(r.get("page") or 0), str(r.get("legend_block_id", ""))) for r in records if isinstance(r, dict)}
    for legend in figures.get("unmatched_legends") or []:
        if not isinstance(legend, dict):
            continue
        page = int(legend.get("page") or resource_page(legend) or 0)
        bid = str(legend.get("block_id", "") or legend.get("legend_block_id", ""))
        if not bid or (page, bid) in recorded:
            continue
        legend_blk = by_key.get((page, bid), legend)
        text = str(legend.get("text") or legend_blk.get("text", "") or "")
        fig_no = extract_figure_number(text)
        if fig_no is None:
            continue
        lbbox = _valid_bbox(legend_blk) or _valid_bbox(legend)
        if lbbox is None:
            continue
        pw = float(legend_blk.get("page_width") or legend.get("page_width") or 0.0)
        ph = float(legend_blk.get("page_height") or legend.get("page_height") or 0.0)
        if pw <= 10.0 or ph <= 10.0:
            pw, ph = infer_page_dims([b for b in structured if (resource_page(b) or 0) == page] or [legend_blk])
        best: tuple[float, dict[str, Any], list[dict[str, Any]]] | None = None
        for (cpage, _ckey), entry in containers.items():
            if cpage != page or entry.get("has_image") or entry.get("bbox") is None:
                continue
            members = [m for m in entry["members"] if str(m.get("block_id", "")) != bid]
            if len(members) < 2:
                continue
            cbbox = entry["bbox"]
            if lbbox[1] >= cbbox[3]:
                gap = float(lbbox[1]) - float(cbbox[3])
            elif cbbox[1] >= lbbox[3]:
                gap = float(cbbox[1]) - float(lbbox[3])
            else:
                gap = -max(0.0, min(lbbox[3], cbbox[3]) - max(lbbox[1], cbbox[1]))
            if gap < -0.01 * ph or gap > 0.06 * ph:
                continue
            if _overlap_ratio(lbbox, cbbox, vertical=False) < 0.20:
                continue
            if best is None or gap < best[0]:
                best = (gap, entry, members)
        if best is None:
            continue
        _gap, entry, members = best
        records.append(
            {
                "figure_number": fig_no,
                "page": page,
                "legend_block_id": bid,
                "container_bbox": [float(x) for x in entry["bbox"]],
                "member_block_ids": [str(m.get("block_id", "")) for m in members],
            }
        )
        recorded.add((page, bid))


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
    _resolve_composite_figure_table_objects(figures, tables, structured)
    resolve_media_asset_conflicts(figures, tables, structured=structured)
    _record_text_box_figures(figures, structured)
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
