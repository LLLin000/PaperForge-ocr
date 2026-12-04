"""Single figure/table association orchestration stage (zero ocr_bio)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from paperforge_ocr.association._helpers import (
    infer_page_dims,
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
    write_back_figure_roles(figures, structured)

    tables = build_table_inventory(structured, arbiter=arbiter)
    resolve_media_asset_conflicts(figures, tables, structured=structured)

    # Seam 4 visual asset semantic filter (un-preempted by legacy ocr_bio):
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
            cand_by_pg: dict[int, list[dict[str, Any]]] = {}
            for ua in figures["unmatched_assets"]:
                upg = resource_page(ua) or 0
                if upg == 1 or (ref_start_page is not None and upg >= ref_start_page):
                    cand_by_pg.setdefault(upg, []).append(ua)

            pruned_keys: set[tuple[int, str]] = set()
            for upg, ulist in cand_by_pg.items():
                pg_blks = by_pg_blocks.get(upg, [])
                probs = score_assets_fn(upg, ulist, pg_blks, total_pages)
                if not probs:
                    continue
                fpw, fph = infer_page_dims(pg_blks or ulist)
                for ua, p_real in zip(ulist, probs, strict=False):
                    bb = ua.get("bbox") or [0, 0, 0, 0]
                    pw = float(ua.get("page_width") or fpw)
                    ph = float(ua.get("page_height") or fph)
                    area = ((bb[2] - bb[0]) * (bb[3] - bb[1])) / max(1e-6, pw * ph) if len(bb) >= 4 else 1.0
                    if p_real < 0.20 and area < 0.06:
                        pruned_keys.add((upg, str(ua.get("block_id", ""))))
                        ua["_non_body_media"] = True
                        if ref_start_page is not None and upg >= ref_start_page:
                            ua["role"] = "author_bio_asset"
                            ua["_object_owner_family"] = "author_bio"
                            ua["render_default"] = False
                            ua["index_default"] = False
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
