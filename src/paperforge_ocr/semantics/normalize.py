"""V3 candidate pre-match & post-match claim-reassertion normalization.

Replaces the legacy double-pass `ocr_document.normalize_document_structure`,
`ocr_bio`, `ocr_families`, `ocr_profiles`, and `ocr_tail_settlement` with an
ML-First pipeline:
  1. `pre_match_normalize`: builds clean `DocumentBlueprint` on seed/provider
     blocks and populates `role_candidate` (via arbiter when active) while
     keeping `role = seed_role` for figure/table matching.
  2. `post_match_normalize`: commits roles, runs arbiter if needed, enforces
     `_reassert_claimed_roles` so figure/table ownership claims outrank Seam 1,
     and syncs `render_default`/`index_default`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from paperforge_ocr.evidence.blueprint import BlueprintAnalysis, build_document_blueprint
from paperforge_ocr.layout.ordering import merge_box_content
from paperforge_ocr.semantics.seed_roles import (
    CANDIDATE_ROLES,
    assign_seed_role,
    has_table_prefix,
)


@dataclass
class DocumentStructure:
    """Lightweight document-level structure metadata carried across pipeline stages."""

    blueprint: BlueprintAnalysis | None = None
    abstract_span: dict[str, Any] = field(default_factory=dict)
    gate: dict[str, Any] = field(default_factory=dict)


def _sync_render_index_defaults(rows: list[dict[str, Any]]) -> None:
    """Synchronize `render_default` and `index_default` with final block roles."""
    non_render = {
        "noise",
        "page_header",
        "page_footer",
        "frontmatter_noise",
        "frontmatter_heading",
        "non_body_insert",
        "structured_insert",
        "author_bio_asset",
        "figure_inner_text",
        "formula_number",
        "ocr_raw_error",
        "unknown_structural",
    }
    non_index = {
        "noise",
        "frontmatter_noise",
        "frontmatter_heading",
        "table_html",
        "non_body_insert",
        "structured_insert",
        "author_bio_asset",
        "formula_number",
        "ocr_raw_error",
    }
    for row in rows:
        role = str(row.get("role") or "")
        if row.get("_container_of"):
            row["render_default"] = False
            row["index_default"] = role not in CANDIDATE_ROLES
            continue
        if row.get("_suppressed_heading"):
            row["render_default"] = False
            row["index_default"] = False
            continue
        if role == "figure_caption_candidate" and not row.get("_object_owner_id") and not row.get("_object_consumed"):
            row["render_default"] = True
        else:
            row["render_default"] = role not in (non_render | CANDIDATE_ROLES)
        row["index_default"] = role not in (non_index | CANDIDATE_ROLES)


def _inventory_claimed_roles(
    rows: list[dict[str, Any]],
    figure_inventory: dict[str, Any] | None,
    table_inventory: dict[str, Any] | None,
) -> tuple[dict[tuple[int, str], str], dict[tuple[int, str], str]]:
    """Collect roles committed by figure/table inventories before writeback."""
    claimed: dict[tuple[int, str], str] = {}
    families: dict[tuple[int, str], set[str]] = {}

    def _claim(page: object, block_id: object, role: str, family: str) -> None:
        if block_id is None or block_id == "":
            return
        try:
            page_number = int(page or 0)
        except (TypeError, ValueError):
            return
        key = (page_number, str(block_id))
        claimed[key] = role
        families.setdefault(key, set()).add(family)

    for figure in (figure_inventory or {}).get("matched_figures", []) or []:
        legend_page = figure.get("legend_page") or figure.get("page", 0)
        _claim(legend_page, figure.get("legend_block_id"), "figure_caption", "figure")
        matched_assets = figure.get("matched_assets") or []
        asset_pages = [p for p in (figure.get("asset_pages") or []) if p is not None]
        default_asset_page = asset_pages[0] if len(asset_pages) == 1 else figure.get("page", 0)
        claimed_asset_ids: set[str] = set()
        for asset in matched_assets:
            if not isinstance(asset, dict):
                continue
            bid = asset.get("block_id")
            if bid is None or bid == "":
                continue
            ap = asset.get("page") or default_asset_page
            _claim(ap, bid, "figure_asset", "figure")
            claimed_asset_ids.add(str(bid))
        for block_id in figure.get("asset_block_ids") or []:
            if block_id is None or block_id == "" or str(block_id) in claimed_asset_ids:
                continue
            _claim(default_asset_page, block_id, "figure_asset", "figure")

    for table in (table_inventory or {}).get("tables", []) or []:
        page = table.get("page", 0)
        _claim(page, table.get("caption_block_id"), "table_caption", "table")
        if table.get("has_asset"):
            tbl_asset_page = table.get("asset_page")
            if tbl_asset_page is None:
                segs = table.get("segments") or []
                if segs and isinstance(segs[0], dict) and segs[0].get("page"):
                    tbl_asset_page = segs[0].get("page")
                else:
                    tbl_asset_page = page
            _claim(tbl_asset_page, table.get("asset_block_id"), "table_html", "table")

    counts: dict[tuple[int, str], int] = {}
    for row in rows:
        key = (int(row.get("page", 0) or 0), str(row.get("block_id", "")))
        counts[key] = counts.get(key, 0) + 1

    unsafe: dict[tuple[int, str], str] = {}
    for key in claimed:
        if counts.get(key, 0) > 1:
            unsafe[key] = "duplicate_identity"
        elif len(families.get(key, set())) > 1:
            unsafe[key] = "contested_ownership"
    for key in unsafe:
        claimed.pop(key, None)
    return claimed, unsafe


def _reassert_claimed_roles(rows: list[dict[str, Any]], claimed: dict[tuple[int, str], str]) -> None:
    """Enforce ownership supremacy: inventory-claimed blocks keep their committed object role."""
    for row in rows:
        key = (int(row.get("page", 0) or 0), str(row.get("block_id", "")))
        expected = claimed.get(key)
        if expected is None:
            continue
        actual = str(row.get("role") or "")
        if actual != expected:
            row["_post_match_role_override"] = {
                "role": actual,
                "expected": expected,
                "source": "figure_table_inventory",
            }
        row["role"] = expected


def pre_match_normalize(
    rows: list[dict[str, Any]],
    *,
    document_structure: DocumentStructure | None = None,
    arbiter: Any | None = None,
) -> tuple[list[dict[str, Any]], DocumentStructure]:
    """Compute clean Blueprint + ML-First `role_candidate` while keeping `role = seed_role`."""
    live_rows = [dict(row) for row in rows]
    for row in live_rows:
        if not row.get("seed_role"):
            sr = assign_seed_role(row, live_rows).role
            row["seed_role"] = sr
        if not row.get("role"):
            row["role"] = row["seed_role"]
        cand = str(row.get("role_candidate") or row.get("role") or row.get("seed_role") or "")
        if cand in {"figure_caption", "figure_caption_candidate"} and has_table_prefix(str(row.get("text") or "")):
            cand = "table_caption"
        row["role_candidate"] = cand
        row["render_default"] = row.get("render_default", True)

    merge_box_content(live_rows)

    bp = (
        arbiter.prepare_document(live_rows)
        if arbiter is not None and getattr(arbiter, "mode", "off") != "off" and hasattr(arbiter, "prepare_document")
        else build_document_blueprint(live_rows)
    )
    for row in live_rows:
        row["zone"] = bp.macro_zone_for(row)
        if arbiter is not None and getattr(arbiter, "mode", "off") == "hybrid":
            prev_cont = bp.split_continuation_prev.get((int(row.get("page") or 1), str(row.get("block_id") or "")))
            if prev_cont is not None:
                row["_continues_prev_paragraph"] = [prev_cont[0], prev_cont[1]]

    if arbiter is not None and getattr(arbiter, "mode", "off") != "off":
        if hasattr(arbiter, "arbitrate_roles"):
            arbiter.arbitrate_roles(live_rows, candidate_only=True)
        elif hasattr(arbiter, "arbitrate_ambiguous_roles"):
            # Fallback for stub arbiters without candidate_only kwarg
            shadow_rows = [dict(r) for r in live_rows]
            arbiter.arbitrate_ambiguous_roles(shadow_rows)
            for live, sh in zip(live_rows, shadow_rows, strict=True):
                if sh.get("role") and sh["role"] != live.get("role"):
                    live["role_candidate"] = sh["role"]

    doc_struct = document_structure or DocumentStructure()
    doc_struct.blueprint = bp
    return live_rows, doc_struct


def post_match_normalize(
    rows: list[dict[str, Any]],
    figure_inventory: dict[str, Any] | None,
    table_inventory: dict[str, Any] | None,
    *,
    document_structure: DocumentStructure | None = None,
    arbiter: Any | None = None,
) -> tuple[list[dict[str, Any]], DocumentStructure]:
    """Commit final roles after matching, run ML-First Seam 1, and reassert object claims."""
    live_rows = [dict(row) for row in rows]
    claimed_roles, unsafe_roles = _inventory_claimed_roles(live_rows, figure_inventory, table_inventory)

    for row in live_rows:
        key = (int(row.get("page", 0) or 0), str(row.get("block_id", "")))
        if key in unsafe_roles:
            row["_post_match_role_ambiguous"] = {"reason": unsafe_roles[key]}
        if row.get("_object_owner_id") and key not in unsafe_roles and key not in claimed_roles:
            claimed_roles[key] = str(row.get("role") or "")

        cand = str(row.get("role_candidate") or "")
        if key not in claimed_roles and cand and row.get("role") == row.get("seed_role"):
            if cand == "backmatter_heading_candidate":
                row["role"] = "backmatter_heading"
            elif cand == "structured_insert_candidate":
                row["role"] = "structured_insert"
            else:
                row["role"] = cand

    if arbiter is not None and getattr(arbiter, "mode", "off") != "off":
        if hasattr(arbiter, "arbitrate_roles"):
            arbiter.arbitrate_roles(live_rows)
        elif hasattr(arbiter, "arbitrate_ambiguous_roles"):
            arbiter.arbitrate_ambiguous_roles(live_rows)

    if claimed_roles:
        _reassert_claimed_roles(live_rows, claimed_roles)

    _sync_render_index_defaults(live_rows)

    doc_struct = document_structure or DocumentStructure()
    if doc_struct.blueprint is None:
        doc_struct.blueprint = (
            arbiter.get_blueprint()
            if arbiter is not None and hasattr(arbiter, "get_blueprint")
            else None
        ) or build_document_blueprint(live_rows)
    return live_rows, doc_struct
