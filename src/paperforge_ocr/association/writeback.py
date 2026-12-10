"""Post-inventory figure/table ownership writeback and Seam 4 inner_text veto/rescue."""

from __future__ import annotations

import re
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
    tag_figure_contained_text,
)

_RE_FORMAL_CAPTION_START = re.compile(
    r"^\s*(?:fig(?:ure)?\.?|table|supplementary\s+(?:fig(?:ure)?\.?|table)|extended\s+data\s+fig(?:ure)?\.?)\s*[A-Z]?\d+",
    re.I,
)

_RE_PAGE_NUM_OR_MARKER = re.compile(
    r"^\s*(?:page\s+\d+(?:\s+of\s+\d+)?(?:\s+\d+)?|p\.?\s*\d+|\d{1,4}|article|research\s+article|original\s+article)\s*$",
    re.I,
)

_RE_PANEL_LABEL = re.compile(r"^\(?[A-Za-z]\)?[\.:]?$")

_INNER_TEXT_SKIP_ROLES = frozenset(
    {
        "figure_asset",
        "media_asset",
        "table_html",
        "figure_caption",
        "figure_caption_candidate",
        "table_caption",
        "table_caption_candidate",
        "noise",
        "page_header",
        "page_footer",
        "header",
        "footer",
    }
)

PROTECTED_ROLES = frozenset(
    {
        "reference_item",
        "reference_heading",
        "section_heading",
        "subsection_heading",
        "sub_subsection_heading",
        "abstract_heading",
        "display_formula",
        "paper_title",
        "authors",
        "author_bio",
        "footnote",
        "table_cell",
        "table_caption",
        "figure_caption",
    }
)


def _resolve_figure_asset_page(fig: dict[str, Any], asset: dict[str, Any] | None = None) -> int:
    if isinstance(asset, dict) and resource_page(asset) is not None:
        return resource_page(asset) or 0
    for a in fig.get("matched_assets") or []:
        if isinstance(a, dict) and resource_page(a) is not None:
            return resource_page(a) or 0
    asset_pages = [int(p) for p in (fig.get("asset_pages") or []) if p is not None]
    if asset_pages:
        return asset_pages[0]
    return resource_page(fig) or 0


def _resolve_figure_asset_pages(fig: dict[str, Any]) -> list[int]:
    pages: list[int] = []
    for a in fig.get("matched_assets") or []:
        if isinstance(a, dict) and resource_page(a) is not None:
            pg = resource_page(a) or 0
            if pg > 0 and pg not in pages:
                pages.append(pg)
    for p in fig.get("asset_pages") or []:
        if p is not None:
            pg = int(p)
            if pg > 0 and pg not in pages:
                pages.append(pg)
    if not pages:
        pg = resource_page(fig) or 0
        if pg > 0:
            pages.append(pg)
    return pages


def _figure_page_bbox(fig: dict[str, Any], page: int) -> list[float] | None:
    xs: list[float] = []
    ys: list[float] = []
    for a in fig.get("matched_assets") or ():
        if not isinstance(a, dict):
            continue
        ap = resource_page(a)
        if ap is not None and ap != page:
            continue
        ab = a.get("bbox") or []
        if len(ab) >= 4:
            xs.extend([float(ab[0]), float(ab[2])])
            ys.extend([float(ab[1]), float(ab[3])])
    if xs:
        return [min(xs), min(ys), max(xs), max(ys)]
    reg = fig.get("cluster_bbox") or fig.get("asset_bbox")
    if reg and len(reg) >= 4:
        return [float(v) for v in reg[:4]]
    return None


@dataclass(frozen=True)
class ObjectOwnershipClaim:
    owner_family: str
    owner_id: str
    owner_role: str
    association_reason: str
    confidence: float
    source_phase: str
    source_block_ids: tuple[str, ...]


@dataclass
class ObjectWritebackReport:
    claims: list[dict[str, Any]]
    applied: list[dict[str, Any]]
    skipped: list[dict[str, Any]]
    conflicts: list[dict[str, Any]]
    consumed_block_ids: dict[str, list[str]]


def _mark_owned(
    block: dict[str, Any], *, family: str, owner_id: str, owner_role: str, reason: str
) -> None:
    """Stamp the ownership-evidence contract onto a structured block."""
    block["_object_owner_family"] = family
    block["_object_owner_id"] = owner_id
    block["_object_owner_role"] = owner_role
    block["_object_association_reason"] = reason
    block["_object_writeback_phase"] = "post_inventory"
    block["_object_consumed"] = True


_PROSE_ROLES = frozenset(
    {
        "body_paragraph",
        "section_heading",
        "subsection_heading",
        "sub_subsection_heading",
        "backmatter_heading",
        "backmatter_body",
        "tail_candidate_body",
    }
)

_OWNER_KEYS = (
    "_object_owner_family",
    "_object_owner_id",
    "_object_owner_role",
    "_object_association_reason",
    "_object_writeback_phase",
    "_object_consumed",
    "_owning_asset_block_id",
)


def _clear_ownership(block: dict[str, Any]) -> None:
    for key in _OWNER_KEYS:
        block.pop(key, None)


def _median(values: list[float]) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[mid]
    return (ordered[mid - 1] + ordered[mid]) / 2.0


def _font_size_of(block: dict[str, Any]) -> float | None:
    def _as_float(value: Any) -> float | None:
        try:
            return float(value) if value is not None else None
        except (TypeError, ValueError):
            return None

    sig = block.get("span_signature") or {}
    if isinstance(sig, dict):
        for key in ("font_size_median", "font_size", "size"):
            val = _as_float(sig.get(key))
            if val is not None:
                return val
    meta = block.get("span_metadata") or {}
    if isinstance(meta, list):
        meta = meta[0] if meta and isinstance(meta[0], dict) else {}
    if isinstance(meta, dict):
        for key in ("size", "font_size", "font_size_median"):
            val = _as_float(meta.get(key))
            if val is not None:
                return val
    for key in ("font_size_median", "font_size"):
        val = _as_float(block.get(key))
        if val is not None:
            return val
    return None


def _font_family_of(block: dict[str, Any]) -> str | None:
    sig = block.get("span_signature") or {}
    if isinstance(sig, dict) and sig.get("font_family_norm"):
        return str(sig["font_family_norm"])
    meta = block.get("span_metadata") or {}
    if isinstance(meta, list):
        meta = meta[0] if meta and isinstance(meta[0], dict) else {}
    if isinstance(meta, dict):
        fam = meta.get("font") or meta.get("font_family")
        if fam:
            return str(fam)
    return None


def _reference_body_font_size(
    page_blocks: list[dict[str, Any]], bp: Any = None
) -> float | None:
    bp_size = getattr(bp, "body_font_size", None) if bp is not None else None
    try:
        if bp_size is not None and float(bp_size) > 0:
            return float(bp_size)
    except (TypeError, ValueError):
        pass
    sizes: list[float] = []
    for b in page_blocks:
        if str(b.get("role") or b.get("seed_role") or "") in _PROSE_ROLES:
            size_b = _font_size_of(b)
            if size_b is not None:
                sizes.append(size_b)
    return _median(sizes)


def _matches_body_style(
    block: dict[str, Any],
    matches_fn: Any,
    page_blocks: list[dict[str, Any]],
    bp: Any = None,
) -> bool:
    if callable(matches_fn):
        try:
            if matches_fn(block):
                return True
        except Exception:  # noqa: BLE001 - arbiter stub must not break writeback
            pass
    size = _font_size_of(block)
    ref = _reference_body_font_size(page_blocks, bp)
    if size is not None and ref:
        return abs(size - ref) <= max(1.0, ref * 0.10)
    return False


def _is_distinct_from_body(
    block: dict[str, Any],
    matches_fn: Any,
    page_blocks: list[dict[str, Any]],
    bp: Any = None,
) -> bool:
    size = _font_size_of(block)
    if size is None:
        return False
    bp_family = getattr(bp, "body_font_family", None) if bp is not None else None
    family = _font_family_of(block)
    if bp_family and family and family.strip().lower() != str(bp_family).strip().lower():
        return True
    all_sizes: list[float] = []
    for b in page_blocks:
        size_b = _font_size_of(b)
        if size_b is not None:
            all_sizes.append(size_b)
    refs = [
        ref
        for ref in (_reference_body_font_size(page_blocks, bp), _median(all_sizes))
        if ref
    ]
    if any(size <= ref - max(0.8, ref * 0.08) for ref in refs):
        return True
    if callable(matches_fn):
        try:
            if not matches_fn(block) and any(size < ref - max(0.45, ref * 0.05) for ref in refs):
                return True
        except Exception:  # noqa: BLE001
            pass
    if callable(matches_fn):
        try:
            if not matches_fn(block):
                return True
        except Exception:  # noqa: BLE001
            pass
    return False


def _looks_like_short_prose(
    block: dict[str, Any],
    *,
    matches_fn: Any = None,
    page_blocks: list[dict[str, Any]] = (),
    bp: Any = None,
) -> bool:
    text = str(block.get("text") or "").strip()
    if len(text) < 15 or _RE_PANEL_LABEL.match(text):
        return False
    words = text.split()
    has_sentence = bool(re.search(r"[.!?]+(?:\s|$|[\"')\]])", text)) or text.endswith((".", "!", "?"))
    if has_sentence and len(words) >= 3:
        return True
    if _matches_body_style(block, matches_fn, list(page_blocks), bp) and len(words) >= 3:
        return True
    roles = {
        str(block.get(k) or "")
        for k in ("role", "seed_role", "role_candidate")
    }
    if roles & _PROSE_ROLES and len(words) >= 4:
        return not _is_distinct_from_body(block, matches_fn, list(page_blocks), bp)
    return False


def _figure_asset_bboxes(
    fig: dict[str, Any], page: int
) -> list[tuple[str, list[float]]]:
    out: list[tuple[str, list[float]]] = []
    for asset in fig.get("matched_assets") or ():
        if not isinstance(asset, dict):
            continue
        ap = resource_page(asset)
        if ap is not None and ap != page:
            continue
        ab = asset.get("bbox") or []
        if len(ab) >= 4:
            out.append((str(asset.get("block_id", "")), [float(x) for x in ab[:4]]))
    return out


def _bbox_gap(block_bbox: list[float], region: list[float]) -> tuple[float, float]:
    xg = max(0.0, max(float(block_bbox[0]) - float(region[2]), float(region[0]) - float(block_bbox[2])))
    yg = max(0.0, max(float(block_bbox[1]) - float(region[3]), float(region[1]) - float(block_bbox[3])))
    return xg, yg


def _owning_asset(
    block_bbox: list[float], asset_bboxes: list[tuple[str, list[float]]]
) -> tuple[str | None, bool, float]:
    """Return ``(asset_block_id, strictly_inside_any, nearest_gap_sum)``."""
    best_contained: tuple[float, str] | None = None
    best_near: tuple[float, str] | None = None
    bx1, by1, bx2, by2 = (float(block_bbox[i]) for i in range(4))
    for bid, reg in asset_bboxes:
        if bx1 >= reg[0] and by1 >= reg[1] and bx2 <= reg[2] and by2 <= reg[3]:
            area = max(0.0, reg[2] - reg[0]) * max(0.0, reg[3] - reg[1])
            if best_contained is None or area < best_contained[0]:
                best_contained = (area, bid)
        xg, yg = _bbox_gap(block_bbox, reg)
        dist = xg + yg
        if best_near is None or dist < best_near[0]:
            best_near = (dist, bid)
    if best_contained is not None:
        return best_contained[1], True, 0.0
    if best_near is not None:
        return best_near[1], False, best_near[0]
    return None, False, float("inf")


def _side_adjacent_evidence(
    block: dict[str, Any],
    figure: dict[str, Any],
    *,
    page_blocks: list[dict[str, Any]] = (),
    page_figures: list[dict[str, Any]] = (),
) -> tuple[float, float]:
    """Compute ``(evidence_score, evidence_coverage)`` for a side-adjacent figure text block."""
    bbox = block.get("bbox") or [0, 0, 0, 0]
    page = resource_page(block) or 0
    if page not in _resolve_figure_asset_pages(figure):
        return 0.0, 0.0
    figure_bbox = _figure_page_bbox(figure, page) or [0, 0, 0, 0]
    if len(bbox) < 4 or len(figure_bbox) < 4 or figure_bbox == [0, 0, 0, 0]:
        return 0.0, 0.0
    fpw, _fph = infer_page_dims(page_blocks or [block])
    page_width = float(block.get("page_width") or figure.get("page_width") or fpw)
    if page_width <= 0.0:
        page_width = max((float((c.get("bbox") or [0, 0, 0, 0])[2]) for c in page_blocks), default=1200.0)
    max_side_gap = max(40.0, page_width * 0.034) if page_width > 10.0 else 0.04

    y_overlap = max(0.0, min(bbox[3], figure_bbox[3]) - max(bbox[1], figure_bbox[1]))
    horizontal_gap = min(abs(figure_bbox[0] - bbox[2]), abs(bbox[0] - figure_bbox[2]))
    if y_overlap <= 0 or horizontal_gap > max_side_gap:
        return 0.0, 0.0
    if str(block.get("role") or "") in PROTECTED_ROLES:
        return 0.0, 0.0
    raw_label = str(block.get("raw_label") or "").lower()
    if str(block.get("role") or "") == "figure_inner_text":
        if raw_label not in ("text", "figure_title", "aside_text", "formula", ""):
            return 0.0, 0.0
    elif raw_label != "text":
        return 0.0, 0.0
    text = str(block.get("text") or "").strip()
    if not text or len(text.split()) > 80:
        return 0.0, 0.0

    score = 0.30
    visual_bbox = figure.get("visual_bbox") or figure_bbox
    in_visual = bool(block.get("_in_visual_container"))
    if len(visual_bbox) >= 4:
        in_visual |= (
            bbox[0] >= visual_bbox[0]
            and bbox[1] >= visual_bbox[1]
            and bbox[2] <= visual_bbox[2]
            and bbox[3] <= visual_bbox[3]
        )
    if in_visual:
        score += 0.25
    elif y_overlap >= (bbox[3] - bbox[1]) * 0.5 and horizontal_gap <= max_side_gap:
        score += 0.20

    caption_ids = {
        str(value.get("block_id")) if isinstance(value, dict) else str(value)
        for value in (
            figure.get("matched_caption_blocks")
            or figure.get("caption_blocks")
            or [figure.get("legend_block_id")]
        )
        if value is not None
    }
    captions = [
        candidate
        for candidate in page_blocks
        if str(candidate.get("block_id")) in caption_ids
        and resource_page(candidate) == page
        and candidate.get("role") in {"figure_caption", "figure_caption_candidate"}
    ]
    block_signature = block.get("span_signature") or {}
    block_meta = block.get("span_metadata") or {}
    if isinstance(block_meta, list):
        block_meta = block_meta[0] if block_meta else {}
    block_font = block_signature.get("font_family_norm") or block_meta.get("font") or block_meta.get("font_family")
    block_size = block_signature.get("font_size_median")
    if block_size is None:
        block_size = block_meta.get("size")

    style_matches = False
    style_evaluable = False
    for caption in captions:
        signature = caption.get("span_signature") or {}
        metadata = caption.get("span_metadata") or {}
        if isinstance(metadata, list):
            metadata = metadata[0] if metadata else {}
        caption_font = signature.get("font_family_norm") or metadata.get("font") or metadata.get("font_family")
        caption_size = signature.get("font_size_median")
        if caption_size is None:
            caption_size = metadata.get("size")
        comparable = False
        agrees = True
        if block_font and caption_font:
            comparable = True
            agrees &= str(block_font).strip().lower() == str(caption_font).strip().lower()
        if block_size is not None and caption_size is not None:
            comparable = True
            agrees &= abs(float(block_size) - float(caption_size)) <= 1.0
        if comparable:
            style_evaluable = True
        if comparable and agrees:
            style_matches = True
            break

    denominator = 1.0
    if style_matches:
        score += 0.20
    elif not style_evaluable:
        denominator -= 0.20

    competing = False
    for other in page_figures:
        if other is figure or other.get("figure_id") == figure.get("figure_id"):
            continue
        if (resource_page(other) or 0) != page:
            continue
        other_bbox = other.get("cluster_bbox") or other.get("asset_bbox")
        if not other_bbox or len(other_bbox) < 4:
            continue
        other_y_overlap = max(0.0, min(bbox[3], other_bbox[3]) - max(bbox[1], other_bbox[1]))
        other_gap = min(abs(other_bbox[0] - bbox[2]), abs(bbox[0] - other_bbox[2]))
        if other_y_overlap > 0 and other_gap <= max_side_gap:
            competing = True
            break
    if not competing:
        score += 0.15

    x1, x2 = (
        sorted((bbox[2], figure_bbox[0]))
        if bbox[2] <= figure_bbox[0]
        else sorted((figure_bbox[2], bbox[0]))
    )
    separator = any(
        candidate is not block
        and resource_page(candidate) == page
        and len(candidate.get("bbox") or []) >= 4
        and candidate["bbox"][0] >= x1
        and candidate["bbox"][2] <= x2
        and max(
            0.0,
            min(candidate["bbox"][3], bbox[3], figure_bbox[3])
            - max(candidate["bbox"][1], bbox[1], figure_bbox[1]),
        )
        > 0
        and (
            candidate.get("raw_label") != "text"
            or candidate.get("role") in {"figure_asset", "media_asset", "table_html"}
            or candidate.get("_in_visual_container")
        )
        for candidate in page_blocks
    )
    gutter = page_width / 2.0
    crosses_column_boundary = (
        page_width > 0
        and x1 < gutter < x2
        and max(bbox[2], figure_bbox[2]) - min(bbox[0], figure_bbox[0]) < page_width * 0.65
    )
    if not separator and not crosses_column_boundary:
        score += 0.10
    return round(min(1.0, score / denominator), 4), denominator


def _score_side_adjacent_text_claim(
    block: dict[str, Any],
    figure: dict[str, Any],
    *,
    page_blocks: list[dict[str, Any]] = (),
    page_figures: list[dict[str, Any]] = (),
) -> float:
    return _side_adjacent_evidence(
        block, figure, page_blocks=page_blocks, page_figures=page_figures
    )[0]


def apply_object_writebacks(
    *,
    structured_blocks: list[dict[str, Any]],
    figure_inventory: dict[str, Any],
    table_inventory: dict[str, Any],
    arbiter: Any = None,
) -> dict[str, Any]:
    """Apply post-inventory object writebacks and Seam 4 inner_text veto/rescue."""
    claims: list[dict[str, Any]] = []
    applied: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    consumed_block_ids: dict[str, list[str]] = {}

    arb_active = arbiter is not None and getattr(arbiter, "mode", "off") != "off"
    arb_hybrid = arb_active and getattr(arbiter, "mode", "off") == "hybrid"
    arb_bp = None
    if arb_active:
        get_bp = resolve_arbiter_method(arbiter, "get_blueprint")
        if get_bp is not None:
            arb_bp = get_bp()
    matches_body_style_fn = getattr(arb_bp, "matches_body_style", None) if arb_bp is not None else None

    block_by_page_and_id: dict[tuple[int, str], dict[str, Any]] = {}
    page_blocks_by_page: dict[int, list[dict[str, Any]]] = {}
    for b in structured_blocks:
        bid = b.get("block_id")
        page = resource_page(b) or 0
        page_blocks_by_page.setdefault(page, []).append(b)
        if bid is not None:
            block_by_page_and_id[(page, str(bid))] = b

    # --- Figure asset writeback ---
    for fig in figure_inventory.get("matched_figures", []):
        figure_id = str(fig.get("figure_id", ""))
        fig_consumed: list[str] = []
        for asset in fig.get("matched_assets", []):
            asset_bid = str(asset.get("block_id", ""))
            fig_page = _resolve_figure_asset_page(fig, asset)
            block = block_by_page_and_id.get((fig_page, asset_bid))
            if block is None or block.get("_object_writeback_phase"):
                continue
            block["role"] = "figure_asset"
            _mark_owned(block, family="figure", owner_id=figure_id, owner_role="asset", reason="matched_asset")
            claims.append(
                {
                    "owner_family": "figure",
                    "owner_id": figure_id,
                    "owner_role": "asset",
                    "association_reason": "matched_asset",
                    "confidence": 1.0,
                    "source_phase": "post_inventory",
                    "source_block_ids": [asset_bid],
                }
            )
            applied.append({"block_id": asset_bid, "role": "figure_asset"})
            fig_consumed.append(asset_bid)
        if fig_consumed:
            fig.setdefault("consumed_block_ids", []).extend(fig_consumed)
            consumed_block_ids.setdefault(figure_id, []).extend(fig_consumed)

    # --- Table asset & caption writeback ---
    for idx, tbl in enumerate(table_inventory.get("tables", [])):
        table_id = str(tbl.get("table_id") or f"table_{idx + 1:03d}")
        if not tbl.get("table_id"):
            tbl["table_id"] = table_id
        tbl_consumed: list[str] = []
        asset_bid = str(tbl.get("asset_block_id") or "")
        tbl_asset_page = tbl.get("asset_page")
        if tbl_asset_page is None:
            segs = tbl.get("segments") or []
            if segs and isinstance(segs[0], dict) and segs[0].get("page"):
                tbl_asset_page = segs[0].get("page")
            else:
                tbl_asset_page = resource_page(tbl) or 0
        tbl_page = int(tbl_asset_page or 0)
        block = block_by_page_and_id.get((tbl_page, asset_bid)) if asset_bid else None
        if block is not None and not block.get("_object_writeback_phase"):
            block["role"] = "table_html"
            _mark_owned(block, family="table", owner_id=table_id, owner_role="asset", reason="matched_asset")
            claims.append(
                {
                    "owner_family": "table",
                    "owner_id": table_id,
                    "owner_role": "asset",
                    "association_reason": "matched_asset",
                    "confidence": 1.0,
                    "source_phase": "post_inventory",
                    "source_block_ids": [asset_bid],
                }
            )
            applied.append({"block_id": asset_bid, "role": "table_html"})
            tbl_consumed.append(asset_bid)

        cap_bid = str(tbl.get("caption_block_id") or "")
        cap_page = int(resource_page(tbl) or 0)
        cap_block = block_by_page_and_id.get((cap_page, cap_bid)) if cap_bid else None
        if tbl.get("has_asset") and cap_block is not None and not cap_block.get("_object_writeback_phase"):
            cap_block["_object_owner_family"] = "table"
            cap_block["_object_owner_id"] = table_id
            cap_block["_object_owner_role"] = "caption"
            cap_block["_object_association_reason"] = "matched_caption"
            cap_block["_object_writeback_phase"] = "post_inventory"
            claims.append(
                {
                    "owner_family": "table",
                    "owner_id": table_id,
                    "owner_role": "caption",
                    "association_reason": "matched_caption",
                    "confidence": 1.0,
                    "source_phase": "post_inventory",
                    "source_block_ids": [cap_bid],
                }
            )
            applied.append({"block_id": cap_bid, "role": str(cap_block.get("role") or "table_caption")})
            if cap_bid not in tbl_consumed:
                tbl_consumed.append(cap_bid)

        if tbl_consumed:
            existing_tbl_consumed = set(tbl.setdefault("consumed_block_ids", []))
            for cbid in tbl_consumed:
                if cbid not in existing_tbl_consumed:
                    tbl["consumed_block_ids"].append(cbid)
                    existing_tbl_consumed.add(cbid)
                if cbid not in consumed_block_ids.setdefault(table_id, []):
                    consumed_block_ids[table_id].append(cbid)

    attach_ownership_conflicts(figure_inventory, table_inventory)

    # --- Contained text tagging ---
    pre_contained_roles = {id(b): b.get("role") for b in structured_blocks}
    tag_figure_contained_text(structured_blocks, figure_inventory.get("matched_figures", []))

    score_inner_batch_fn = resolve_arbiter_method(arbiter, "score_inner_text_batch")
    score_inner_single_fn = resolve_arbiter_method(arbiter, "score_inner_text_ownership")

    def _score_single_inner(pg: int, blk: dict[str, Any], fig: dict[str, Any], pg_blks: list[dict[str, Any]]) -> float | None:
        if score_inner_batch_fn is not None:
            res = score_inner_batch_fn(pg, [blk], fig, pg_blks)
            if res:
                return float(res[0])
        if score_inner_single_fn is not None:
            val = score_inner_single_fn(pg, blk, fig, pg_blks)
            if val is not None:
                return float(val)
        return None

    def _restore_contained_block(
        blk: dict[str, Any], fig_obj: dict[str, Any], bid_val: Any, score_val: float | None, reason: str
    ) -> None:
        blk["_figure_contained"] = False
        _clear_ownership(blk)
        restored_role = pre_contained_roles.get(id(blk)) or "body_paragraph"
        if restored_role == "figure_inner_text":
            restored_role = "body_paragraph"
        blk["role"] = restored_role
        blk["render_default"] = True
        blk["index_default"] = True
        bid_s = str(bid_val)
        for list_key in ("consumed_block_ids", "associated_text_block_ids"):
            existing = fig_obj.get(list_key) or []
            if bid_s in existing:
                fig_obj[list_key] = [x for x in existing if x != bid_s]
        skipped.append(
            {"block_id": bid_s, "score": score_val if score_val is not None else 0.0, "reason": reason}
        )

    for fig in figure_inventory.get("matched_figures", []):
        figure_id = str(fig.get("figure_id", ""))
        for fig_page in _resolve_figure_asset_pages(fig):
            region = _figure_page_bbox(fig, fig_page)
            if not region or len(region) < 4:
                continue

            same_pg_blocks = page_blocks_by_page.get(fig_page, [])
            asset_bboxes = _figure_asset_bboxes(fig, fig_page)
            for block in same_pg_blocks:
                if block.get("_object_writeback_phase") or not block.get("_figure_contained"):
                    continue
                existing_owner = block.get("_object_owner_id")
                if existing_owner and str(existing_owner) != figure_id:
                    continue
                bid = block.get("block_id")
                if bid is None:
                    continue
                bbox = block.get("bbox") or [0, 0, 0, 0]
                if len(bbox) < 4:
                    continue
                fx1, fy1, fx2, fy2 = region[:4]
                bx1, by1, bx2, by2 = bbox[:4]
                already_tagged = (
                    str(existing_owner or "") == figure_id
                    and block.get("_object_owner_role") == "inner_text"
                )
                if not already_tagged and not (bx1 >= fx1 and by1 >= fy1 and bx2 <= fx2 and by2 <= fy2):
                    continue
                owning_asset_id, inside_any_asset, _nearest_gap = (
                    _owning_asset(bbox, asset_bboxes) if asset_bboxes else (None, False, float("inf"))
                )
                txt_short = str(block.get("text") or "").strip()
                if (
                    asset_bboxes
                    and not inside_any_asset
                    and len(txt_short) < 60
                    and _looks_like_short_prose(
                        block,
                        matches_fn=matches_body_style_fn,
                        page_blocks=same_pg_blocks,
                        bp=arb_bp,
                    )
                ):
                    if arb_hybrid:
                        p_short = _score_single_inner(fig_page, block, fig, same_pg_blocks)
                        if p_short is None or p_short < 0.55:
                            record_arbiter_event(
                                arbiter,
                                {
                                    "seam": "seam4_inner_text",
                                    "page": fig_page,
                                    "block_id": bid,
                                    "figure_id": figure_id,
                                    "action": "veto_short_prose_gap",
                                    "p_inner": round(p_short, 4) if p_short is not None else 0.0,
                                    "applied": True,
                                },
                            )
                            _restore_contained_block(block, fig, bid, p_short, "arbiter_veto_short_prose_gap")
                            continue
                    elif arb_active:
                        p_short = _score_single_inner(fig_page, block, fig, same_pg_blocks)
                        if p_short is not None and p_short < 0.55:
                            record_arbiter_event(
                                arbiter,
                                {
                                    "seam": "seam4_inner_text",
                                    "page": fig_page,
                                    "block_id": bid,
                                    "figure_id": figure_id,
                                    "action": "veto_short_prose_gap",
                                    "p_inner": round(p_short, 4),
                                    "applied": False,
                                },
                            )
                    else:
                        _restore_contained_block(block, fig, bid, 0.0, "short_prose_outside_asset")
                        continue

                if arb_active:
                    txt_contained = str(block.get("text") or "").strip()
                    if len(txt_contained) >= 60:
                        p_inner = _score_single_inner(fig_page, block, fig, same_pg_blocks)
                        if callable(matches_body_style_fn) and matches_body_style_fn(block):
                            veto_thr = 0.60
                        elif len(txt_contained) >= 240 and txt_contained.count(". ") >= 2:
                            veto_thr = 0.45
                        else:
                            veto_thr = 0.20
                        if p_inner is not None and p_inner < veto_thr:
                            record_arbiter_event(
                                arbiter,
                                {
                                    "seam": "seam4_inner_text",
                                    "page": fig_page,
                                    "block_id": bid,
                                    "figure_id": figure_id,
                                    "action": "veto_contained_swallow",
                                    "p_inner": round(p_inner, 4),
                                    "applied": arb_hybrid,
                                },
                            )
                            if arb_hybrid:
                                block["_figure_contained"] = False
                                for own_key in (
                                    "_object_owner_family",
                                    "_object_owner_id",
                                    "_object_owner_role",
                                    "_object_association_reason",
                                    "_object_writeback_phase",
                                    "_object_consumed",
                                ):
                                    block.pop(own_key, None)
                                restored_role = pre_contained_roles.get(id(block)) or "body_paragraph"
                                if restored_role == "figure_inner_text":
                                    restored_role = "body_paragraph"
                                block["role"] = restored_role
                                block["render_default"] = True
                                block["index_default"] = True
                                skipped.append(
                                    {"block_id": str(bid), "score": p_inner, "reason": "arbiter_veto_contained"}
                                )
                                continue

                block["role"] = "figure_inner_text"
                _mark_owned(
                    block, family="figure", owner_id=figure_id, owner_role="inner_text", reason="contained"
                )
                if owning_asset_id:
                    block["_owning_asset_block_id"] = owning_asset_id
                bid_str = str(bid)
                if bid_str not in fig.setdefault("consumed_block_ids", []):
                    fig["consumed_block_ids"].append(bid_str)
                if bid_str not in fig.setdefault("associated_text_block_ids", []):
                    fig["associated_text_block_ids"].append(bid_str)
                if bid_str not in consumed_block_ids.setdefault(figure_id, []):
                    consumed_block_ids[figure_id].append(bid_str)
                claims.append(
                    {
                        "owner_family": "figure",
                        "owner_id": figure_id,
                        "owner_role": "inner_text",
                        "association_reason": "contained",
                        "confidence": 0.8,
                        "source_phase": "post_inventory",
                        "source_block_ids": [bid_str],
                    }
                )
                applied.append({"block_id": bid_str, "role": "figure_inner_text"})

    # --- Side-adjacent & Seam 4 arbiter figure text claims ---
    for fig in figure_inventory.get("matched_figures", []):
        figure_id = str(fig.get("figure_id", ""))
        for fig_page in _resolve_figure_asset_pages(fig):
            fig_region = _figure_page_bbox(fig, fig_page)
            same_page_blocks = page_blocks_by_page.get(fig_page, [])
            fpw, fph = infer_page_dims(same_page_blocks or [fig])
            asset_bboxes_side = _figure_asset_bboxes(fig, fig_page)
            eval_rows: list[tuple[dict[str, Any], float, float, str | None]] = []
            arb_cand_indices: list[int] = []
            arb_cand_blocks: list[dict[str, Any]] = []

            for block in same_page_blocks:
                bid = block.get("block_id")
                if bid is None or block.get("_object_writeback_phase"):
                    continue
                score, coverage = _side_adjacent_evidence(
                    block,
                    fig,
                    page_blocks=same_page_blocks,
                    page_figures=figure_inventory.get("matched_figures", []),
                )
                arb_kind: str | None = None
                if arb_active:
                    if score >= 0.9:
                        if len(str(block.get("text") or "").strip()) >= 60:
                            arb_kind = "veto"
                    elif fig_region and len(fig_region) >= 4:
                        role_s = str(block.get("role") or "")
                        raw_lbl = str(block.get("raw_label") or "").lower()
                        txt_cand = str(block.get("text") or "").strip()
                        bb = block.get("bbox") or []
                        if (
                            txt_cand
                            and len(txt_cand) <= 100
                            and role_s not in PROTECTED_ROLES
                            and role_s not in _INNER_TEXT_SKIP_ROLES
                            and raw_lbl in ("text", "formula", "figure_title", "aside_text", "")
                            and not _RE_FORMAL_CAPTION_START.match(txt_cand)
                            and not _RE_PAGE_NUM_OR_MARKER.match(txt_cand)
                            and len(bb) >= 4
                        ):
                            pw = float(block.get("page_width") or fig.get("page_width") or fpw)
                            ph = float(block.get("page_height") or fig.get("page_height") or fph)
                            xg = max(
                                0.0, max(float(bb[0]) - float(fig_region[2]), float(fig_region[0]) - float(bb[2]))
                            )
                            yg = max(
                                0.0, max(float(bb[1]) - float(fig_region[3]), float(fig_region[1]) - float(bb[3]))
                            )
                            x_lim = max(120.0, pw * 0.12) if pw > 10.0 else 0.12
                            y_lim = max(120.0, ph * 0.08) if ph > 10.0 else 0.08
                            if xg <= x_lim and yg <= y_lim:
                                arb_kind = "rescue"
                                if (
                                    asset_bboxes_side
                                    and len(txt_cand) <= 40
                                    and not _looks_like_short_prose(
                                        block,
                                        matches_fn=matches_body_style_fn,
                                        page_blocks=same_page_blocks,
                                        bp=arb_bp,
                                    )
                                ):
                                    ax_lim = pw * 0.03 if pw > 10.0 else 0.03
                                    ay_lim = ph * 0.03 if ph > 10.0 else 0.03
                                    for _said, _areg in asset_bboxes_side:
                                        _axg, _ayg = _bbox_gap(bb, _areg)
                                        if _axg <= ax_lim and _ayg <= ay_lim:
                                            arb_kind = "asset_rescue"
                                            break
                row_idx = len(eval_rows)
                eval_rows.append((block, score, coverage, arb_kind))
                if arb_kind is not None:
                    arb_cand_indices.append(row_idx)
                    arb_cand_blocks.append(block)

            arb_scores: dict[int, float] = {}
            if arb_cand_blocks:
                if score_inner_batch_fn is not None:
                    scores = score_inner_batch_fn(fig_page, arb_cand_blocks, fig, same_page_blocks)
                    if scores:
                        for row_idx, p_val in zip(arb_cand_indices, scores, strict=False):
                            arb_scores[row_idx] = float(p_val)
                elif score_inner_single_fn is not None:
                    for row_idx, blk in zip(arb_cand_indices, arb_cand_blocks, strict=True):
                        p_val = score_inner_single_fn(fig_page, blk, fig, same_page_blocks)
                        if p_val is not None:
                            arb_scores[row_idx] = float(p_val)

            for row_idx, (block, score, coverage, arb_kind) in enumerate(eval_rows):
                bid = block.get("block_id")
                claim_reason: str | None = None
                claim_conf = score

                if score >= 0.9:
                    claim_reason = "side_adjacent"
                    p_inner = arb_scores.get(row_idx)
                    txt_side = str(block.get("text") or "").strip()
                    if callable(matches_body_style_fn) and matches_body_style_fn(block):
                        veto_thr = 0.60
                    elif len(txt_side) >= 240 and txt_side.count(". ") >= 2:
                        veto_thr = 0.45
                    else:
                        veto_thr = 0.20
                    if arb_kind == "veto" and p_inner is not None and p_inner < veto_thr:
                        record_arbiter_event(
                            arbiter,
                            {
                                "seam": "seam4_inner_text",
                                "page": fig_page,
                                "block_id": bid,
                                "figure_id": figure_id,
                                "action": "veto_side_adjacent_swallow",
                                "p_inner": round(p_inner, 4),
                                "applied": arb_hybrid,
                            },
                        )
                        if arb_hybrid:
                            claim_reason = None
                            skipped.append(
                                {"block_id": str(bid), "score": p_inner, "reason": "arbiter_veto_side_adjacent"}
                            )
                elif arb_kind in ("rescue", "asset_rescue"):
                    p_inner = arb_scores.get(row_idx)
                    rescue_thr = 0.78
                    if arb_kind == "asset_rescue" and _is_distinct_from_body(
                        block, matches_body_style_fn, same_page_blocks, arb_bp
                    ):
                        rescue_thr = 0.65
                    if p_inner is not None and p_inner >= rescue_thr:
                        record_arbiter_event(
                            arbiter,
                            {
                                "seam": "seam4_inner_text",
                                "page": fig_page,
                                "block_id": bid,
                                "figure_id": figure_id,
                                "action": "rescue_inner_text",
                                "p_inner": round(p_inner, 4),
                                "applied": arb_hybrid,
                            },
                        )
                        if arb_hybrid:
                            claim_reason = "arbiter_inner_text"
                            claim_conf = round(p_inner, 4)

                if claim_reason is not None:
                    block["role"] = "figure_inner_text"
                    _mark_owned(
                        block,
                        family="figure",
                        owner_id=figure_id,
                        owner_role="inner_text",
                        reason=claim_reason,
                    )
                    block["_object_association_reason"] = claim_reason
                    _own_bbox = block.get("bbox") or []
                    if asset_bboxes_side and len(_own_bbox) >= 4:
                        _own_id_tmp, _own_in_tmp, _own_dist_tmp = _owning_asset(_own_bbox, asset_bboxes_side)
                        if _own_id_tmp:
                            block["_owning_asset_block_id"] = _own_id_tmp
                    bid_str = str(bid)
                    if bid_str not in fig.setdefault("associated_text_block_ids", []):
                        fig["associated_text_block_ids"].append(bid_str)
                    if bid_str not in fig.setdefault("consumed_block_ids", []):
                        fig["consumed_block_ids"].append(bid_str)
                    if bid_str not in consumed_block_ids.setdefault(figure_id, []):
                        consumed_block_ids[figure_id].append(bid_str)
                    claims.append(
                        {
                            "owner_family": "figure",
                            "owner_id": figure_id,
                            "owner_role": "inner_text",
                            "association_reason": claim_reason,
                            "confidence": claim_conf,
                            "evidence_coverage": coverage,
                            "source_phase": "post_inventory",
                            "source_block_ids": [bid_str],
                        }
                    )
                    applied.append({"block_id": bid_str, "role": "figure_inner_text"})
                elif score > 0:
                    skipped.append({"block_id": str(bid), "score": score, "reason": "below_threshold"})

    # --- Claim remaining unowned pre-tagged panel labels near matched figures on the same page ---
    matched_by_page: dict[int, list[tuple[dict[str, Any], list[float]]]] = {}
    for fig in figure_inventory.get("matched_figures", []):
        for fpg in _resolve_figure_asset_pages(fig):
            freg = _figure_page_bbox(fig, fpg)
            if fpg and freg and len(freg) >= 4:
                matched_by_page.setdefault(fpg, []).append((fig, [float(x) for x in freg[:4]]))

    for fpg, fig_entries in matched_by_page.items():
        same_page_blocks = page_blocks_by_page.get(fpg, [])
        fpw, fph = infer_page_dims(same_page_blocks)
        for block in same_page_blocks:
            if (
                block.get("_object_writeback_phase")
                or block.get("_object_owner_id")
                or str(block.get("role") or "") != "figure_inner_text"
            ):
                continue
            bid = block.get("block_id")
            bb = block.get("bbox") or []
            if bid is None or len(bb) < 4:
                continue
            pw = float(block.get("page_width") or fpw)
            ph = float(block.get("page_height") or fph)
            x_lim = max(80.0, pw * 0.08) if pw > 10.0 else 0.08
            y_lim = max(80.0, ph * 0.08) if ph > 10.0 else 0.08
            bx0, by0, bx1, by1 = float(bb[0]), float(bb[1]), float(bb[2]), float(bb[3])

            best_fig: dict[str, Any] | None = None
            best_dist = float("inf")
            for fig, freg in fig_entries:
                fx0, fy0, fx1, fy1 = freg
                xg = max(0.0, max(bx0 - fx1, fx0 - bx1))
                yg = max(0.0, max(by0 - fy1, fy0 - by1))
                if xg <= x_lim and yg <= y_lim:
                    dist = xg + yg
                    if dist < best_dist:
                        best_dist = dist
                        best_fig = fig
            if best_fig is None:
                continue
            figure_id = str(best_fig.get("figure_id", ""))
            _mark_owned(
                block,
                family="figure",
                owner_id=figure_id,
                owner_role="inner_text",
                reason="panel_label_adjacent",
            )
            if len(bb) >= 4:
                _panel_own_id, _panel_in_tmp, _panel_dist_tmp = _owning_asset(
                    bb, _figure_asset_bboxes(best_fig, fpg)
                )
                if _panel_own_id:
                    block["_owning_asset_block_id"] = _panel_own_id
            bid_str = str(bid)
            if bid_str not in best_fig.setdefault("associated_text_block_ids", []):
                best_fig["associated_text_block_ids"].append(bid_str)
            if bid_str not in best_fig.setdefault("consumed_block_ids", []):
                best_fig["consumed_block_ids"].append(bid_str)
            if bid_str not in consumed_block_ids.setdefault(figure_id, []):
                consumed_block_ids[figure_id].append(bid_str)
            claims.append(
                {
                    "owner_family": "figure",
                    "owner_id": figure_id,
                    "owner_role": "inner_text",
                    "association_reason": "panel_label_adjacent",
                    "confidence": 0.85,
                    "source_phase": "post_inventory",
                    "source_block_ids": [bid_str],
                }
            )
            applied.append({"block_id": bid_str, "role": "figure_inner_text"})

    # --- Claim remaining unowned pre-tagged panel labels near matched tables on the same page ---
    matched_tables_by_page: dict[int, list[tuple[dict[str, Any], list[float]]]] = {}
    for idx, tbl in enumerate(table_inventory.get("tables", [])):
        if not tbl.get("has_asset"):
            continue
        treg = tbl.get("render_bbox") or tbl.get("asset_bbox")
        if not treg or len(treg) < 4:
            continue
        tpg = tbl.get("asset_page")
        if tpg is None:
            segs = tbl.get("segments") or []
            if segs and isinstance(segs[0], dict) and segs[0].get("page"):
                tpg = segs[0].get("page")
            else:
                tpg = resource_page(tbl) or 0
        tpg_int = int(tpg or 0)
        if tpg_int > 0:
            if not tbl.get("table_id"):
                tbl["table_id"] = f"table_{idx + 1:03d}"
            matched_tables_by_page.setdefault(tpg_int, []).append((tbl, [float(x) for x in treg[:4]]))

    for tpg, tbl_entries in matched_tables_by_page.items():
        same_page_blocks = page_blocks_by_page.get(tpg, [])
        fpw, fph = infer_page_dims(same_page_blocks)
        for block in same_page_blocks:
            if (
                block.get("_object_writeback_phase")
                or block.get("_object_owner_id")
                or str(block.get("role") or "") != "figure_inner_text"
            ):
                continue
            txt_panel = str(block.get("text") or "").strip()
            if not (_RE_PANEL_LABEL.match(txt_panel) or str(block.get("seed_role") or "") == "figure_inner_text"):
                continue
            bid = block.get("block_id")
            bb = block.get("bbox") or []
            if bid is None or len(bb) < 4:
                continue
            pw = float(block.get("page_width") or fpw)
            ph = float(block.get("page_height") or fph)
            x_lim = max(80.0, pw * 0.08) if pw > 10.0 else 0.08
            y_lim = max(80.0, ph * 0.08) if ph > 10.0 else 0.08
            bx0, by0, bx1, by1 = float(bb[0]), float(bb[1]), float(bb[2]), float(bb[3])

            best_tbl: dict[str, Any] | None = None
            best_dist = float("inf")
            for tbl, treg in tbl_entries:
                tx0, ty0, tx1, ty1 = treg
                xg = max(0.0, max(bx0 - tx1, tx0 - bx1))
                yg = max(0.0, max(by0 - ty1, ty0 - by1))
                if xg <= x_lim and yg <= y_lim:
                    dist = xg + yg
                    if dist < best_dist:
                        best_dist = dist
                        best_tbl = tbl
            if best_tbl is None:
                continue
            table_id = str(best_tbl.get("table_id") or "")
            _mark_owned(
                block,
                family="table",
                owner_id=table_id,
                owner_role="panel_label",
                reason="panel_label_adjacent_table",
            )
            bid_str = str(bid)
            if bid_str not in best_tbl.setdefault("consumed_block_ids", []):
                best_tbl["consumed_block_ids"].append(bid_str)
            if bid_str not in consumed_block_ids.setdefault(table_id, []):
                consumed_block_ids[table_id].append(bid_str)
            claims.append(
                {
                    "owner_family": "table",
                    "owner_id": table_id,
                    "owner_role": "panel_label",
                    "association_reason": "panel_label_adjacent_table",
                    "confidence": 0.85,
                    "source_phase": "post_inventory",
                    "source_block_ids": [bid_str],
                }
            )
            applied.append({"block_id": bid_str, "role": "figure_inner_text"})

    # --- Claim remaining unowned inner_text / contained blocks for unresolved figure clusters ---
    clusters_by_page: dict[int, list[tuple[dict[str, Any], list[float]]]] = {}
    for idx, cluster in enumerate(figure_inventory.get("unresolved_clusters", []) or ()):
        if not isinstance(cluster, dict):
            continue
        cpg = resource_page(cluster) or 0
        creg = cluster.get("crop_bbox") or cluster.get("cluster_bbox")
        if cpg and isinstance(creg, list) and len(creg) >= 4:
            cluster.setdefault("cluster_id", f"unresolved_cluster_{idx + 1:03d}")
            clusters_by_page.setdefault(cpg, []).append((cluster, [float(x) for x in creg[:4]]))

    for cpg, cluster_entries in clusters_by_page.items():
        same_page_blocks = page_blocks_by_page.get(cpg, [])
        fpw, fph = infer_page_dims(same_page_blocks)
        for block in same_page_blocks:
            if block.get("_object_writeback_phase") or block.get("_object_owner_id"):
                continue
            if (
                str(block.get("role") or "") != "figure_inner_text"
                and not block.get("_figure_contained")
                and not block.get("_fallback_figure_proximity")
            ):
                continue
            bid = block.get("block_id")
            bb = block.get("bbox") or []
            if bid is None or len(bb) < 4:
                continue
            pw = float(block.get("page_width") or fpw)
            ph = float(block.get("page_height") or fph)
            x_lim = max(80.0, pw * 0.08) if pw > 10.0 else 0.08
            y_lim = max(80.0, ph * 0.08) if ph > 10.0 else 0.08
            bx0, by0, bx1, by1 = float(bb[0]), float(bb[1]), float(bb[2]), float(bb[3])

            best_cluster: dict[str, Any] | None = None
            best_dist = float("inf")
            for cluster, creg in cluster_entries:
                cx0, cy0, cx1, cy1 = creg
                xg = max(0.0, max(bx0 - cx1, cx0 - bx1))
                yg = max(0.0, max(by0 - cy1, cy0 - by1))
                if xg <= x_lim and yg <= y_lim:
                    dist = xg + yg
                    if dist < best_dist:
                        best_dist = dist
                        best_cluster = cluster
            if best_cluster is None:
                continue
            cluster_id = str(best_cluster.get("cluster_id", ""))
            block["role"] = "figure_inner_text"
            _mark_owned(
                block,
                family="figure",
                owner_id=cluster_id,
                owner_role="inner_text",
                reason="unresolved_cluster_inner_text",
            )
            bid_str = str(bid)
            if bid_str not in best_cluster.setdefault("associated_text_block_ids", []):
                best_cluster["associated_text_block_ids"].append(bid_str)
            if bid_str not in best_cluster.setdefault("consumed_block_ids", []):
                best_cluster["consumed_block_ids"].append(bid_str)
            if bid_str not in consumed_block_ids.setdefault(cluster_id, []):
                consumed_block_ids[cluster_id].append(bid_str)
            base_cbox = best_cluster.get("crop_bbox") or best_cluster.get("cluster_bbox")
            if isinstance(base_cbox, list) and len(base_cbox) >= 4:
                expanded_cbox = [
                    min(float(base_cbox[0]), bx0),
                    min(float(base_cbox[1]), by0),
                    max(float(base_cbox[2]), bx1),
                    max(float(base_cbox[3]), by1),
                ]
                best_cluster["crop_bbox"] = expanded_cbox
                best_cluster["cluster_bbox"] = expanded_cbox
            claims.append(
                {
                    "owner_family": "figure",
                    "owner_id": cluster_id,
                    "owner_role": "inner_text",
                    "association_reason": "unresolved_cluster_inner_text",
                    "confidence": 0.80,
                    "source_phase": "post_inventory",
                    "source_block_ids": [bid_str],
                }
            )
            applied.append({"block_id": bid_str, "role": "figure_inner_text"})

    # --- Hard invariant: ZERO blocks exit with role=figure_inner_text and no owner ---
    sweep_by_page: dict[
        int, list[tuple[str, str, str, list[float], str | None, dict[str, Any]]]
    ] = {}
    survivor_ids: set[str] = set()
    sweep_fig_by_id: dict[str, dict[str, Any]] = {}
    for fig_s in figure_inventory.get("matched_figures", []):
        fid_s = str(fig_s.get("figure_id", ""))
        if not fid_s:
            continue
        survivor_ids.add(fid_s)
        sweep_fig_by_id[fid_s] = fig_s
        for fpg_s in _resolve_figure_asset_pages(fig_s):
            aboxes_s = _figure_asset_bboxes(fig_s, fpg_s)
            if aboxes_s:
                for abid_s, areg_s in aboxes_s:
                    sweep_by_page.setdefault(fpg_s, []).append(
                        ("figure", fid_s, "inner_text", areg_s, abid_s or None, fig_s)
                    )
            else:
                reg_s = _figure_page_bbox(fig_s, fpg_s)
                if reg_s and len(reg_s) >= 4:
                    sweep_by_page.setdefault(fpg_s, []).append(
                        ("figure", fid_s, "inner_text", [float(x) for x in reg_s[:4]], None, fig_s)
                    )
    for idx_s, tbl_s in enumerate(table_inventory.get("tables", [])):
        if not tbl_s.get("has_asset"):
            continue
        treg_s = tbl_s.get("render_bbox") or tbl_s.get("asset_bbox")
        if not treg_s or len(treg_s) < 4:
            continue
        tid_s = str(tbl_s.get("table_id") or f"table_{idx_s + 1:03d}")
        tbl_s.setdefault("table_id", tid_s)
        survivor_ids.add(tid_s)
        tpg_s = tbl_s.get("asset_page")
        if tpg_s is None:
            segs_s = tbl_s.get("segments") or []
            if segs_s and isinstance(segs_s[0], dict) and segs_s[0].get("page"):
                tpg_s = segs_s[0].get("page")
            else:
                tpg_s = resource_page(tbl_s) or 0
        if int(tpg_s or 0) > 0:
            sweep_by_page.setdefault(int(tpg_s), []).append(
                (
                    "table",
                    tid_s,
                    "panel_label",
                    [float(x) for x in treg_s[:4]],
                    None,
                    tbl_s,
                )
            )
    for idx_s, cluster_s in enumerate(figure_inventory.get("unresolved_clusters", []) or ()):
        if not isinstance(cluster_s, dict):
            continue
        cid_s = str(cluster_s.get("cluster_id") or f"unresolved_cluster_{idx_s + 1:03d}")
        cluster_s.setdefault("cluster_id", cid_s)
        survivor_ids.add(cid_s)
        creg_s = cluster_s.get("crop_bbox") or cluster_s.get("cluster_bbox")
        cpg_s = resource_page(cluster_s) or 0
        if cpg_s and isinstance(creg_s, list) and len(creg_s) >= 4:
            sweep_by_page.setdefault(cpg_s, []).append(
                ("figure", cid_s, "inner_text", [float(x) for x in creg_s[:4]], None, cluster_s)
            )

    for block in structured_blocks:
        if str(block.get("role") or "") != "figure_inner_text":
            continue
        pg_sweep = resource_page(block) or 0
        bb_sweep = block.get("bbox") or []
        owner_id_sweep = block.get("_object_owner_id")
        if owner_id_sweep and str(owner_id_sweep) in survivor_ids:
            if not block.get("_object_consumed"):
                block["_object_consumed"] = True
                block["_object_writeback_phase"] = "post_inventory"
                if (
                    block.get("_object_owner_family") == "figure"
                    and str(owner_id_sweep) in sweep_fig_by_id
                    and len(bb_sweep) >= 4
                    and not block.get("_owning_asset_block_id")
                ):
                    _own_tmp, _in_tmp, _dist_tmp = _owning_asset(
                        bb_sweep, _figure_asset_bboxes(sweep_fig_by_id[str(owner_id_sweep)], pg_sweep)
                    )
                    if _own_tmp:
                        block["_owning_asset_block_id"] = _own_tmp
            continue
        if owner_id_sweep:
            _clear_ownership(block)
        bid_sweep = str(block.get("block_id", ""))
        best_sweep: tuple[str, str, str, list[float], str | None, dict[str, Any]] | None = None
        best_dist_sweep = float("inf")
        if len(bb_sweep) >= 4 and pg_sweep in sweep_by_page:
            fpw_sweep, fph_sweep = infer_page_dims(page_blocks_by_page.get(pg_sweep, []) or [block])
            pw_sweep = float(block.get("page_width") or fpw_sweep)
            ph_sweep = float(block.get("page_height") or fph_sweep)
            x_lim_sweep = pw_sweep * 0.10 if pw_sweep > 10.0 else 0.10
            y_lim_sweep = ph_sweep * 0.10 if ph_sweep > 10.0 else 0.10
            for cand_sweep in sweep_by_page[pg_sweep]:
                xg_sweep, yg_sweep = _bbox_gap(bb_sweep, cand_sweep[3])
                if xg_sweep <= x_lim_sweep and yg_sweep <= y_lim_sweep:
                    dist_sweep = xg_sweep + yg_sweep
                    if dist_sweep < best_dist_sweep:
                        best_dist_sweep = dist_sweep
                        best_sweep = cand_sweep
        if best_sweep is not None:
            fam_sweep, oid_sweep, orole_sweep, _reg_sweep, asset_bid_sweep, obj_sweep = best_sweep
            block["role"] = "figure_inner_text"
            _mark_owned(
                block,
                family=fam_sweep,
                owner_id=oid_sweep,
                owner_role=orole_sweep,
                reason="unowned_inner_text_nearest_visual",
            )
            if asset_bid_sweep:
                block["_owning_asset_block_id"] = asset_bid_sweep
            if bid_sweep:
                if fam_sweep != "table" and bid_sweep not in obj_sweep.setdefault(
                    "associated_text_block_ids", []
                ):
                    obj_sweep["associated_text_block_ids"].append(bid_sweep)
                if bid_sweep not in obj_sweep.setdefault("consumed_block_ids", []):
                    obj_sweep["consumed_block_ids"].append(bid_sweep)
                if bid_sweep not in consumed_block_ids.setdefault(oid_sweep, []):
                    consumed_block_ids[oid_sweep].append(bid_sweep)
            claims.append(
                {
                    "owner_family": fam_sweep,
                    "owner_id": oid_sweep,
                    "owner_role": orole_sweep,
                    "association_reason": "unowned_inner_text_nearest_visual",
                    "confidence": 0.8,
                    "source_phase": "post_inventory",
                    "source_block_ids": [bid_sweep] if bid_sweep else [],
                }
            )
            applied.append({"block_id": bid_sweep, "role": "figure_inner_text"})
            continue
        _clear_ownership(block)
        block["_figure_contained"] = False
        block["_object_consumed"] = False
        txt_sweep = str(block.get("text") or "").strip()
        if _RE_PANEL_LABEL.match(txt_sweep) or len(txt_sweep) <= 12:
            block["role"] = "noise"
            block["role_candidate"] = "noise"
            block["render_default"] = False
            block["index_default"] = False
            block["_demoted_reason"] = "unclaimed_panel_label"
            skipped.append(
                {"block_id": bid_sweep, "score": 0.0, "reason": "unclaimed_panel_label"}
            )
        else:
            restored_sweep = str(block.get("seed_role") or "")
            if not restored_sweep or restored_sweep == "figure_inner_text":
                restored_sweep = "body_paragraph"
            block["role"] = restored_sweep
            block["render_default"] = True
            block["index_default"] = True
            block["_demoted_reason"] = "unowned_inner_text_restored"
            skipped.append(
                {"block_id": bid_sweep, "score": 0.0, "reason": "unowned_inner_text_restored"}
            )

    # --- Ensure figure crop_bbox expands to cover all claimed inner_text blocks ---
    for fig in figure_inventory.get("matched_figures", []):
        fid = str(fig.get("figure_id", ""))
        fpg = _resolve_figure_asset_page(fig)
        base_box = fig.get("crop_bbox") or fig.get("cluster_bbox") or fig.get("asset_bbox")
        if not base_box or len(base_box) < 4:
            abbs = [
                a.get("bbox", [0, 0, 0, 0])
                for a in (fig.get("matched_assets") or [])
                if len(a.get("bbox") or []) >= 4
            ]
            if abbs:
                base_box = [
                    min(b[0] for b in abbs),
                    min(b[1] for b in abbs),
                    max(b[2] for b in abbs),
                    max(b[3] for b in abbs),
                ]
        if not base_box or len(base_box) < 4:
            continue
        boxes_to_union = [[float(x) for x in base_box[:4]]]
        for blk in page_blocks_by_page.get(fpg, []):
            if (
                str(blk.get("_object_owner_id") or "") == fid
                and blk.get("_object_owner_family") == "figure"
                and blk.get("_object_owner_role") == "inner_text"
                and len(blk.get("bbox") or []) >= 4
            ):
                boxes_to_union.append([float(x) for x in blk["bbox"][:4]])
        if len(boxes_to_union) > 1:
            fig["crop_bbox"] = [
                min(b[0] for b in boxes_to_union),
                min(b[1] for b in boxes_to_union),
                max(b[2] for b in boxes_to_union),
                max(b[3] for b in boxes_to_union),
            ]

    for fig in figure_inventory.get("matched_figures", []):
        fid = str(fig.get("figure_id", ""))
        for cb in fig.get("consumed_block_ids", []):
            if cb not in consumed_block_ids.get(fid, []):
                consumed_block_ids.setdefault(fid, []).append(cb)
    for tbl in table_inventory.get("tables", []):
        tid = str(tbl.get("table_id", ""))
        for cb in tbl.get("consumed_block_ids", []):
            if cb not in consumed_block_ids.get(tid, []):
                consumed_block_ids.setdefault(tid, []).append(cb)

    return {
        "claims": claims,
        "applied": applied,
        "skipped": skipped,
        "conflicts": figure_inventory.get("ownership_conflicts", []),
        "consumed_block_ids": consumed_block_ids,
        "applied_count": len(applied),
    }
