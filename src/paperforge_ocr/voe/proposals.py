"""Unified non-siloed Stage-1 proposals (VOE Phase 2B).

Pure, deterministic, immutable builders over ``PageEvidenceBundle``:

* ``build_asset_proposals`` puts every visual OCR block, recovered
  text-block assets and uncovered PDF-native images into ONE shared
  pool.  No figure/table family, area or label hard filters are applied;
  family hints travel as soft ``features``.
* ``build_text_candidates`` collects non-visual text near any asset or
  float region (expanded halo), excluding only high-confidence long
  body prose that does not overlap an asset.

Inputs are never mutated.  Float regions are soft evidence only.
"""

from __future__ import annotations

import re
import statistics
from collections.abc import Sequence

from paperforge_ocr.ir.geometry import BBox
from paperforge_ocr.voe.schema import (
    AssetProposal,
    EvidenceBlock,
    FloatRegionProposal,
    PageEvidenceBundle,
    TextCandidate,
)

__all__ = ["build_asset_proposals", "build_text_candidates"]

_Rect = tuple[float, float, float, float]  # x0, y0, x1, y1

_VISUAL_RAW_LABELS = frozenset({"image", "chart", "figure", "table", "table_image"})
_VISUAL_ROLES = frozenset({"figure_asset", "media_asset", "table_asset", "table_html"})
_TABLE_RAW_LABELS = frozenset({"table", "table_image"})
_TABLE_ROLES = frozenset({"table_asset", "table_html"})
_CHART_RAW_LABELS = frozenset({"chart"})
_IMAGE_RAW_LABELS = frozenset({"image", "figure"})
_FORMAL_CAPTION_ROLES = frozenset({"figure_caption", "table_caption", "caption", "formal_caption"})
_LONG_BODY_ROLES = frozenset({"body_paragraph", "abstract_body", "reference_item"})
_CHROME_RAW_LABELS = frozenset({"header", "footer", "number", "aside_text", "header_image", "footer_image"})
_CHROME_ROLES = frozenset({"noise", "watermark", "page_header", "page_footer", "author_bio_asset"})
_PROTECTED_HEADING_ROLES = frozenset(
    {
        "section_heading",
        "subsection_heading",
        "sub_subsection_heading",
        "abstract_heading",
        "paper_title",
        "title",
        "backmatter_heading",
        "backmatter_boundary_heading",
        "reference_heading",
    }
)
_OUTSIDE_EXCLUDED_ROLES = _PROTECTED_HEADING_ROLES | frozenset({"reference_item"})
_NON_PROSE_TOKENS = ("caption", "inner", "label", "heading", "footnote", "noise", "title")
_FORMAL_CAPTION_RE = re.compile(
    r"^\s*(figure|fig\.?|figs\.?|table|tab\.?|tbl\.?|scheme|chart|plate)\s+[\dIVXLCDM\w-]*[\.:)]?",
    re.IGNORECASE,
)

_PDF_IMAGE_MIN_AREA = 0.004
_PDF_IMAGE_COVER_IOU = 0.25
_RECOVER_IOU = 0.45
_HEADER_FOOTER_AREA = 0.015


def _rect(bbox: BBox) -> _Rect:
    return (float(bbox.x0), float(bbox.y0), float(bbox.x1), float(bbox.y1))


def _area(r: _Rect) -> float:
    return max(0.0, r[2] - r[0]) * max(0.0, r[3] - r[1])


def _inter_area(a: _Rect, b: _Rect) -> float:
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    return w * h if w > 0.0 and h > 0.0 else 0.0


def _iou(a: _Rect, b: _Rect) -> float:
    inter = _inter_area(a, b)
    if inter <= 0.0:
        return 0.0
    denom = _area(a) + _area(b) - inter
    return inter / denom if denom > 0.0 else 0.0


def _overlaps(a: _Rect, b: _Rect) -> bool:
    return _inter_area(a, b) > 0.0


def _intersects_closed(a: _Rect, b: _Rect) -> bool:
    return a[0] <= b[2] and b[0] <= a[2] and a[1] <= b[3] and b[1] <= a[3]


def _has_table_html(block: EvidenceBlock) -> bool:
    return bool(block.has_table_html or "<table" in (block.text or "").lower())


def _is_unified_visual(block: EvidenceBlock) -> bool:
    return bool(
        block.is_visual
        or (block.raw_label or "").strip().lower() in _VISUAL_RAW_LABELS
        or (block.current_role or "").strip().lower() in _VISUAL_ROLES
        or block.has_table_html
        or _has_table_html(block)
    )


def _is_formal_caption(block: EvidenceBlock) -> bool:
    role = (block.current_role or "").strip().lower()
    if role in _FORMAL_CAPTION_ROLES:
        return True
    return bool(_FORMAL_CAPTION_RE.match(block.text or ""))


def _rule_rects(bundle: PageEvidenceBundle) -> tuple[set[_Rect], set[_Rect]]:
    h_rects: set[_Rect] = set()
    v_rects: set[_Rect] = set()
    for path in bundle.pdf_paths:
        r = _rect(path.bbox)
        if path.kind == "h_rule":
            h_rects.add(r)
        elif path.kind == "v_rule":
            v_rects.add(r)
    layout = bundle.vector_layout
    if layout is not None:
        for rule in layout.h_rules:
            h_rects.add(_rect(rule.bbox))
        for rule in layout.v_rules:
            v_rects.add(_rect(rule.bbox))
    return h_rects, v_rects


def _count_h_rules(rect: _Rect, rules: set[_Rect]) -> int:
    cnt = 0
    for r in rules:
        cy = 0.5 * (r[1] + r[3])
        if rect[1] - 0.015 <= cy <= rect[3] + 0.015:
            ov = max(0.0, min(rect[2], r[2]) - max(rect[0], r[0]))
            if ov > 0.0 and ov >= 0.55 * max(1e-4, rect[2] - rect[0]):
                cnt += 1
    return cnt


def _count_v_rules(rect: _Rect, rules: set[_Rect]) -> int:
    cnt = 0
    for r in rules:
        cx = 0.5 * (r[0] + r[2])
        if rect[0] - 0.015 <= cx <= rect[2] + 0.015:
            ov = max(0.0, min(rect[3], r[3]) - max(rect[1], r[1]))
            if ov > 0.0 and ov >= 0.55 * max(1e-4, rect[3] - rect[1]):
                cnt += 1
    return cnt


def _in_table_band(rect: _Rect, bundle: PageEvidenceBundle) -> bool:
    layout = bundle.vector_layout
    if layout is None:
        return False
    ba = max(1e-6, _area(rect))
    for tb in layout.table_bands:
        tr = _rect(tb)
        inter = _inter_area(rect, tr)
        if inter <= 0.0:
            continue
        if inter / min(ba, max(1e-6, _area(tr))) >= 0.25:
            return True
    return False


def _features(
    rect: _Rect,
    *,
    bundle: PageEvidenceBundle,
    float_regions: Sequence[FloatRegionProposal],
    pdf_image_rects: Sequence[_Rect],
    h_rules: set[_Rect],
    v_rules: set[_Rect],
    has_table_html: bool,
    raw_label: str,
    current_role: str,
    recovered: bool,
) -> dict[str, float]:
    area = _area(rect)
    height = max(0.0, rect[3] - rect[1])
    pdf_cov = 0.0
    if area > 0.0:
        # ponytail: sum of intersections (clamped); exact union if overlapping
        # PDF images on one asset ever matter.
        pdf_cov = min(1.0, sum(_inter_area(rect, r) for r in pdf_image_rects) / area)

    overlapping = [fr for fr in float_regions if _overlaps(rect, _rect(fr.bbox))]
    raw = (raw_label or "").strip().lower()
    role = (current_role or "").strip().lower()
    return {
        "area_ratio": float(area),
        "aspect_ratio": float((rect[2] - rect[0]) / height) if height > 0.0 else 0.0,
        "has_table_html": 1.0 if has_table_html else 0.0,
        "h_rule_count": float(_count_h_rules(rect, h_rules)),
        "v_rule_count": float(_count_v_rules(rect, v_rules)),
        "in_table_band": 1.0 if _in_table_band(rect, bundle) else 0.0,
        "pdf_image_coverage": float(pdf_cov),
        "overlapping_float_region_count": float(len(overlapping)),
        "max_float_region_iou": float(max((_iou(rect, _rect(fr.bbox)) for fr in overlapping), default=0.0)),
        "raw_is_table": 1.0 if (raw in _TABLE_RAW_LABELS or role in _TABLE_ROLES or has_table_html) else 0.0,
        "raw_is_chart": 1.0 if raw in _CHART_RAW_LABELS else 0.0,
        "raw_is_image": 1.0 if raw in _IMAGE_RAW_LABELS else 0.0,
        "recovered_from_text_block": 1.0 if recovered else 0.0,
    }


def build_asset_proposals(
    bundle: PageEvidenceBundle,
    float_regions: Sequence[FloatRegionProposal] = (),
) -> tuple[AssetProposal, ...]:
    """Build the unified (non-siloed) asset pool for one page.

    Includes every visual block, recovered non-visual text blocks acting
    as sub-panel/table assets, and uncovered PDF-native images.  No
    figure/table/chart family or area hard filter is applied to OCR
    blocks; all hints are soft ``features``.
    """
    # Dedupe float regions by id (first wins), deterministic order.
    regions_by_id: dict[str, FloatRegionProposal] = {}
    for fr in float_regions:
        regions_by_id.setdefault(fr.region_id, fr)
    regions = tuple(regions_by_id.values())

    visual_ids = {b.block_id for b in bundle.visual_blocks}
    pdf_images = tuple(bundle.pdf_images)
    pdf_rects = [_rect(img.visible_bbox) for img in pdf_images]
    h_rules, v_rules = _rule_rects(bundle)

    # --- collect OCR source blocks: visual_blocks unconditionally, then
    # --- text_blocks meeting the unified predicate, then recovered ones.
    chosen: dict[str, tuple[EvidenceBlock, bool]] = {}  # block_id -> (block, recovered)

    for block in bundle.visual_blocks:
        if block.bbox.is_empty or block.block_id in chosen:
            continue
        if (block.raw_label or "").strip().lower() in {"header_image", "footer_image"}:
            continue
        if (block.current_role or "").strip().lower() in _CHROME_ROLES:
            continue
        chosen[block.block_id] = (block, False)
    for block in bundle.text_blocks:
        if block.bbox.is_empty or block.block_id in chosen:
            continue
        has_html = _has_table_html(block)
        recovered = False
        if block.block_id not in visual_ids:
            if has_html:
                recovered = True
            elif (
                len((block.text or "").strip()) <= 40
                and not _is_formal_caption(block)
                and any(_iou(_rect(block.bbox), r) >= _RECOVER_IOU for r in pdf_rects)
            ):
                recovered = True
        if _is_unified_visual(block):
            chosen[block.block_id] = (block, recovered)
        elif recovered:
            chosen[block.block_id] = (block, True)

    proposals: list[AssetProposal] = []
    ocr_rects: list[_Rect] = []

    for block_id in sorted(chosen):
        block, recovered = chosen[block_id]
        rect = _rect(block.bbox)
        ocr_rects.append(rect)
        pdf_ids = tuple(
            sorted(
                img.source_obj_id
                for img, r in zip(pdf_images, pdf_rects, strict=True)
                if _overlaps(rect, r)
            )
        )
        path_ids = tuple(
            sorted(p.source_obj_id for p in bundle.pdf_paths if _intersects_closed(rect, _rect(p.bbox)))
        )
        region_ids = tuple(sorted(fr.region_id for fr in regions if _overlaps(rect, _rect(fr.bbox))))
        proposals.append(
            AssetProposal(
                proposal_id=f"asset:{block.block_id}",
                page=bundle.page,
                bbox=block.bbox,
                source_block_ids=(block.block_id,),
                pdf_image_ids=pdf_ids,
                pdf_path_ids=path_ids,
                raw_label=block.raw_label or "",
                has_table_html=_has_table_html(block),
                float_region_ids=region_ids,
                features=_features(
                    rect,
                    bundle=bundle,
                    float_regions=regions,
                    pdf_image_rects=pdf_rects,
                    h_rules=h_rules,
                    v_rules=v_rules,
                    has_table_html=_has_table_html(block),
                    raw_label=block.raw_label,
                    current_role=block.current_role,
                    recovered=recovered,
                ),
            )
        )

    # --- recover uncovered PDF-native images.
    for img in pdf_images:
        rect = _rect(img.visible_bbox)
        area = _area(rect)
        if area < _PDF_IMAGE_MIN_AREA:
            continue
        # Tiny header/footer icons are the only excluded natives.
        if area < _HEADER_FOOTER_AREA and (rect[3] <= 0.09 or rect[1] >= 0.92):
            continue
        if ocr_rects and max(_iou(rect, r) for r in ocr_rects) >= _PDF_IMAGE_COVER_IOU:
            continue
        path_ids = tuple(
            sorted(
                p.source_obj_id
                for p in bundle.pdf_paths
                if _intersects_closed(rect, _rect(p.bbox))
            )
        )
        region_ids = tuple(sorted(fr.region_id for fr in regions if _overlaps(rect, _rect(fr.bbox))))
        proposals.append(
            AssetProposal(
                proposal_id=f"asset:pdf:{img.source_obj_id}",
                page=bundle.page,
                bbox=img.visible_bbox,
                source_block_ids=(),
                pdf_image_ids=(img.source_obj_id,),
                pdf_path_ids=path_ids,
                raw_label="pdf_native_image",
                has_table_html=False,
                float_region_ids=region_ids,
                features=_features(
                    rect,
                    bundle=bundle,
                    float_regions=regions,
                    pdf_image_rects=pdf_rects,
                    h_rules=h_rules,
                    v_rules=v_rules,
                    has_table_html=False,
                    raw_label="pdf_native_image",
                    current_role="",
                    recovered=False,
                ),
            )
        )

    proposals.sort(key=lambda p: (round(p.bbox.y0, 4), round(p.bbox.x0, 4), p.proposal_id))
    return tuple(proposals)


def _body_median_font(bundle: PageEvidenceBundle) -> float | None:
    body_sizes = [
        float(b.font_size)
        for b in bundle.text_blocks
        if b.font_size is not None
        and (b.current_role or "").strip().lower() in _LONG_BODY_ROLES
    ]
    pool = body_sizes or [
        float(b.font_size) for b in bundle.text_blocks if b.font_size is not None
    ]
    return float(statistics.median(pool)) if pool else None


def _style_deviates(block: EvidenceBlock, body_median: float | None) -> bool:
    text = (block.text or "").strip()
    if len(text) <= 45:
        return True
    role = (block.current_role or "").strip().lower()
    if any(tok in role for tok in _NON_PROSE_TOKENS):
        return True
    if block.font_size is not None and body_median is not None:
        return float(body_median) - float(block.font_size) >= 0.8
    return False


def build_text_candidates(
    bundle: PageEvidenceBundle,
    asset_proposals: Sequence[AssetProposal],
    float_regions: Sequence[FloatRegionProposal] = (),
    *,
    halo_x: float = 0.14,
    halo_y: float = 0.10,
) -> tuple[TextCandidate, ...]:
    """Collect all non-visual text blocks within the halo of any asset/float.

    The only exclusion is high-confidence long body prose
    (``body_paragraph``/``abstract_body``/``reference_item``, len > 140)
    that does not overlap any asset bbox.  Caption-like, inner-text,
    footnote, noise and other labelled blocks inside/adjacent to an
    asset are always kept as reversible candidates.
    """
    asset_rects = [_rect(a.bbox) for a in asset_proposals]
    anchor_rects = asset_rects + [_rect(fr.bbox) for fr in float_regions]
    if not anchor_rects:
        return ()

    expanded = [
        (max(0.0, r[0] - halo_x), max(0.0, r[1] - halo_y), min(1.0, r[2] + halo_x), min(1.0, r[3] + halo_y))
        for r in anchor_rects
    ]
    asset_block_ids = {bid for a in asset_proposals for bid in a.source_block_ids}
    body_median = _body_median_font(bundle)

    out: list[TextCandidate] = []
    seen: set[str] = set()
    for block in bundle.text_blocks:
        if block.block_id in seen or block.block_id in asset_block_ids:
            continue
        seen.add(block.block_id)
        if block.is_visual or block.bbox.is_empty:
            continue
        text = block.text or ""
        if not text.strip():
            continue
        rect = _rect(block.bbox)
        if not any(_intersects_closed(rect, e) for e in expanded):
            continue
        role = (block.current_role or "").strip().lower()
        seed_r = (block.seed_role or "").strip().lower()
        raw_l = (block.raw_label or "").strip().lower()
        overlaps_asset = any(_overlaps(rect, ar) for ar in asset_rects)
        # Anti-Swallow invariant: confirmed headings, titles, references, and long body prose
        # are NEVER child text candidates (cannot be swallowed into figure_inner_text).
        if role in _OUTSIDE_EXCLUDED_ROLES or seed_r in _PROTECTED_HEADING_ROLES:
            continue
        if role in {"abstract_body", "reference_item"}:
            continue
        if raw_l in _CHROME_RAW_LABELS and (role in _CHROME_ROLES or role == "unknown_structural" or not overlaps_asset):
            continue
        if role in _CHROME_ROLES and not overlaps_asset:
            continue
        if role in _LONG_BODY_ROLES and (len(text) >= 80 or not overlaps_asset):
            continue
        out.append(
            TextCandidate(
                block_id=block.block_id,
                page=bundle.page,
                bbox=block.bbox,
                text=text,
                candidate_role=block.current_role or block.seed_role or "",
                style_deviates_from_body=_style_deviates(block, body_median),
            )
        )

    out.sort(key=lambda c: (round(c.bbox.y0, 4), round(c.bbox.x0, 4), c.block_id))
    return tuple(out)
