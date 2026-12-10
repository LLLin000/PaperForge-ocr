"""Stage 2 factorized ML scoring (VOE Phase 3B-1): 4-axis profiles + pair edges.

Combines the optional v7 arbiter batch heads (real-figure / is-table /
same-figure) with soft ``AssetProposal.features`` evidence.  With no arbiter
(or an ``"off"`` one returning ``None``) deterministic geometric/feature
fallbacks are used.  Float regions are strictly soft boosting evidence --
``same_float_region == 0`` never vetoes a pair.  The only hard barriers are
confirmed intervening body-prose walls and distinct formal numbered captions
cleanly separating two assets; arbitrary PDF vector lines are never barriers.

Pure Python + NumPy-free: no host imports beyond the arbiter object handed in.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from typing import Any

from paperforge_ocr.evidence.float_regions import compute_pair_float_features
from paperforge_ocr.ir.geometry import BBox
from paperforge_ocr.voe.schema import (
    AssetProposal,
    CaptionUnit,
    FloatRegionProposal,
    ObjectProfile,
    PageEvidenceBundle,
    PairEdgeScore,
)

__all__ = ["score_asset_pair_edges", "score_asset_profiles"]

_BODY_ROLE_TOKENS = ("body", "paragraph", "backmatter", "prose")
_SCHEME_WORDS = ("scheme", "sch", "diagram", "flowchart", "reaction")


def _clamp01(v: float) -> float:
    return min(1.0, max(0.0, float(v)))


def _feat(asset: AssetProposal, key: str) -> float:
    try:
        return float(asset.features.get(key, 0.0) or 0.0)
    except (TypeError, ValueError):
        return 0.0


def _asset_dict(asset: AssetProposal) -> dict[str, Any]:
    b = asset.bbox
    return {
        "block_id": asset.source_block_ids[0] if asset.source_block_ids else asset.proposal_id,
        "proposal_id": asset.proposal_id,
        "page": asset.page,
        "page_num": asset.page,
        "raw_label": asset.raw_label,
        "bbox": [float(b.x0), float(b.y0), float(b.x1), float(b.y1)],
        "page_width": 1.0,
        "page_height": 1.0,
        **{k: float(v) for k, v in asset.features.items() if isinstance(v, (int, float))},
    }


def _block_dicts(raw_page_blocks: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    return [dict(b) for b in raw_page_blocks]


def _call(fn: Any, *args: Any) -> list[float] | None:
    """Call an arbiter batch head defensively; None when unavailable/off."""
    if fn is None or not callable(fn):
        return None
    try:
        out = fn(*args)
    except TypeError:
        return None
    except Exception:  # arbiter failure must not kill association
        return None
    if out is None:
        return None
    try:
        vals = [float(v) for v in out]
    except (TypeError, ValueError):
        return None
    return vals


def _resolve(arbiter: Any, name: str) -> Any:
    if arbiter is None:
        return None
    if str(getattr(arbiter, "mode", "") or "").lower() == "off":
        return None
    fn = getattr(arbiter, name, None)
    return fn if callable(fn) else None


# ---------------------------------------------------------------------------
# score_asset_profiles
# ---------------------------------------------------------------------------

def _heuristic_real_fig(asset: AssetProposal) -> float:
    area = _feat(asset, "area_ratio") or asset.bbox.area
    if _feat(asset, "pdf_image_coverage") >= 0.25:
        return 0.85
    if _feat(asset, "raw_is_image") >= 0.5 or _feat(asset, "raw_is_chart") >= 0.5:
        return 0.8 if area >= 0.04 else 0.55
    if area >= 0.04:
        return 0.65
    if area >= 0.01:
        return 0.35
    return 0.12  # tiny icon with no supporting evidence


def score_asset_profiles(
    bundle: PageEvidenceBundle,
    assets: Sequence[AssetProposal],
    raw_page_blocks: Sequence[Mapping[str, Any]],
    *,
    arbiter: Any = None,
) -> dict[str, ObjectProfile]:
    """Emit the 4-axis ``ObjectProfile`` per asset proposal id."""
    assets = list(assets)
    if not assets:
        return {}
    dicts = [_asset_dict(a) for a in assets]
    blocks = _block_dicts(raw_page_blocks)

    real_scores = _call(_resolve(arbiter, "score_assets_real_figure_batch"), bundle.page, dicts, blocks)
    if real_scores is not None and len(real_scores) != len(assets):
        real_scores = None
    table_scores = None
    fn_tbl = _resolve(arbiter, "score_assets_is_table_batch")
    if fn_tbl is not None:
        table_scores = _call(fn_tbl, bundle.page, dicts, blocks, bundle.vector_layout)
        if table_scores is None:
            table_scores = _call(fn_tbl, bundle.page, dicts, blocks)
        if table_scores is not None and len(table_scores) != len(assets):
            table_scores = None

    out: dict[str, ObjectProfile] = {}
    for i, asset in enumerate(assets):
        has_html = bool(asset.has_table_html) or _feat(asset, "has_table_html") >= 0.5
        raw_table = _feat(asset, "raw_is_table") >= 0.5
        raw_chart = _feat(asset, "raw_is_chart") >= 0.5
        in_band = _feat(asset, "in_table_band") >= 0.5
        h_rules = _feat(asset, "h_rule_count")
        pdf_cov = _feat(asset, "pdf_image_coverage")
        area = _feat(asset, "area_ratio") or asset.bbox.area
        raw_label = re.sub(r"[^a-z]", "", (asset.raw_label or "").lower())

        p_real = _clamp01(real_scores[i]) if real_scores is not None else _heuristic_real_fig(asset)
        p_table_ml = _clamp01(table_scores[i]) if table_scores is not None else 0.0
        table_ev = max(
            p_table_ml,
            0.92 if has_html else 0.0,
            0.75 if (raw_table and (in_band or h_rules >= 2.0)) else 0.0,
            0.6 if raw_table else 0.0,
        )
        chart_ev = 0.8 if raw_chart else _clamp01(0.25 * p_real * (1.0 - table_ev))
        figure_ev = _clamp01(p_real * (0.35 if raw_chart else 0.9) * (1.0 - 0.6 * table_ev))
        scheme_ev = 0.6 if raw_label in _SCHEME_WORDS else _clamp01(0.05 * p_real)
        plate_ev = 0.5 if raw_label == "plate" else 0.02

        raw_probs = {
            "table": _clamp01(table_ev),
            "chart": _clamp01(chart_ev),
            "figure": figure_ev,
            "scheme": scheme_ev,
            "plate": plate_ev,
        }
        best_kind = max(raw_probs, key=lambda k: raw_probs[k])
        best_val = raw_probs[best_kind]
        semantic_kind = best_kind if best_val >= 0.35 else "unknown"
        unknown_ev = _clamp01(1.0 - best_val)
        total = sum(raw_probs.values()) + unknown_ev
        kind_probs = {k: v / total for k, v in raw_probs.items()} if total > 0 else {}
        kind_probs["unknown"] = unknown_ev / total if total > 0 else 1.0

        if has_html:
            representation = "html_table"
        elif semantic_kind == "table" and pdf_cov < 0.3:
            representation = "html_table" if (raw_table or h_rules >= 2.0) else "text_native"
        elif pdf_cov >= 0.1 or _feat(asset, "raw_is_image") >= 0.5:
            representation = "raster"
        elif len(asset.pdf_path_ids) >= 3 or raw_chart:
            representation = "vector"
        elif semantic_kind == "table":
            representation = "text_native"
        else:
            representation = "raster"

        is_tableish = table_ev >= 0.5 or raw_table or has_html
        decorative = (
            area < 0.04
            and p_real < 0.22
            and not is_tableish
            and not raw_chart
        )
        role = "decorative" if decorative else "scientific"
        role_probs = (
            {"decorative": 0.9, "scientific": 0.1}
            if decorative
            else {"scientific": 0.9, "decorative": 0.1}
        )

        out[asset.proposal_id] = ObjectProfile(
            semantic_kind=semantic_kind,  # type: ignore[arg-type]
            representation=representation,  # type: ignore[arg-type]
            composition="single",
            role=role,  # type: ignore[arg-type]
            kind_probs=kind_probs,
            role_probs=role_probs,
        )
    return out


# ---------------------------------------------------------------------------
# Hard barriers: confirmed prose walls / formal captions only
# ---------------------------------------------------------------------------

def _rect_of_bbox(bbox: Any) -> tuple[float, float, float, float] | None:
    if isinstance(bbox, BBox):
        return (float(bbox.x0), float(bbox.y0), float(bbox.x1), float(bbox.y1))
    if isinstance(bbox, (list, tuple)) and len(bbox) >= 4:
        try:
            return tuple(float(v) for v in bbox[:4])  # type: ignore[return-value]
        except (TypeError, ValueError):
            return None
    if isinstance(bbox, Mapping):
        try:
            return (
                float(bbox["x0"]), float(bbox["y0"]), float(bbox["x1"]), float(bbox["y1"]),
            )
        except (KeyError, TypeError, ValueError):
            return None
    # attribute-style bbox
    if all(hasattr(bbox, k) for k in ("x0", "y0", "x1", "y1")):
        return (float(bbox.x0), float(bbox.y0), float(bbox.x1), float(bbox.y1))
    return None


def _raw_rect(block: Mapping[str, Any]) -> tuple[float, float, float, float] | None:
    for key in ("bbox", "block_bbox"):
        rect = _rect_of_bbox(block.get(key))
        if rect is not None:
            return rect
    if all(k in block for k in ("x0", "y0", "x1", "y1")):
        try:
            return (float(block["x0"]), float(block["y0"]), float(block["x1"]), float(block["y1"]))
        except (TypeError, ValueError):
            return None
    return None


def _overlap_len(a0: float, a1: float, b0: float, b1: float) -> float:
    return max(0.0, min(a1, b1) - max(a0, b0))


def _strictly_between(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
    wall: tuple[float, float, float, float],
    *,
    tol: float = 0.008,
) -> bool:
    """Wall between a and b on one axis (with tiny OCR edge tolerance), overlapping both on the other."""
    # Vertical stacking (a above b or b above a): wall between on y, x-overlap both.
    if (a[3] <= wall[1] + tol and wall[3] <= b[1] + tol) or (
        b[3] <= wall[1] + tol and wall[3] <= a[1] + tol
    ):
        w_cy = 0.5 * (wall[1] + wall[3])
        a_cy = 0.5 * (a[1] + a[3])
        b_cy = 0.5 * (b[1] + b[3])
        if (min(a_cy, b_cy) < w_cy < max(a_cy, b_cy)) and (
            _overlap_len(wall[0], wall[2], a[0], a[2]) > 0
            and _overlap_len(wall[0], wall[2], b[0], b[2]) > 0
        ):
            return True
    # Horizontal stacking: wall between on x, y-overlap both.
    if (a[2] <= wall[0] + tol and wall[2] <= b[0] + tol) or (
        b[2] <= wall[0] + tol and wall[2] <= a[0] + tol
    ):
        w_cx = 0.5 * (wall[0] + wall[2])
        a_cx = 0.5 * (a[0] + a[2])
        b_cx = 0.5 * (b[0] + b[2])
        if (min(a_cx, b_cx) < w_cx < max(a_cx, b_cx)) and (
            _overlap_len(wall[1], wall[3], a[1], a[3]) > 0
            and _overlap_len(wall[1], wall[3], b[1], b[3]) > 0
        ):
            return True
    return False

def _is_body_block(block: Mapping[str, Any], text: str) -> bool:
    if len(text.strip()) < 60:
        return False
    roleblob = " ".join(
        str(block.get(k) or "")
        for k in ("current_role", "role", "role_candidate", "seed_role", "raw_label")
    ).lower()
    if any(tok in roleblob for tok in ("caption", "inner", "heading", "title", "label")):
        return False
    if any(tok in roleblob for tok in _BODY_ROLE_TOKENS):
        return True
    # No explicit role: long multi-word prose text still counts as a wall.
    if not roleblob.strip():
        return len(text.split()) >= 10
    return len(text.split()) >= 10


def _gather_barrier_rects(
    bundle: PageEvidenceBundle,
    raw_page_blocks: Sequence[Mapping[str, Any]],
    captions: Sequence[CaptionUnit],
) -> tuple[tuple[tuple[float, float, float, float], ...], tuple[tuple[float, float, float, float], ...]]:
    walls: list[tuple[float, float, float, float]] = []
    seen: set[tuple[float, float, float, float]] = set()

    def _consider(rect: tuple[float, float, float, float] | None, *, is_wall: bool) -> None:
        if rect is not None and is_wall and rect not in seen:
            seen.add(rect)
            walls.append(rect)

    for block in raw_page_blocks:
        rect = _raw_rect(block)
        if rect is not None and 0.0 <= rect[0] <= 1.0 and 0.0 <= rect[1] <= 1.0 and rect[2] <= 1.0 and rect[3] <= 1.0:
            text = str(block.get("text") or "")
            _consider(rect, is_wall=_is_body_block(block, text))
    for block in bundle.text_blocks:
        rect = (float(block.bbox.x0), float(block.bbox.y0), float(block.bbox.x1), float(block.bbox.y1))
        roleblob = f"{block.current_role} {block.seed_role} {block.raw_label}".lower()
        fake = {"current_role": roleblob}
        _consider(rect, is_wall=_is_body_block(fake, block.text))
    cap_rects: list[tuple[float, float, float, float]] = []
    for cap in captions:
        ref = cap.caption_ref
        is_formal_cap = ref is not None and (ref.number is not None or cap.is_formal)
        is_long_desc = len(str(cap.text or "").strip()) >= 30
        if not (is_formal_cap or is_long_desc):
            continue
        cap_rects.append((float(cap.bbox.x0), float(cap.bbox.y0), float(cap.bbox.x1), float(cap.bbox.y1)))
    return tuple(walls), tuple(cap_rects)


def _geometric_pair_prob(a: BBox, b: BBox) -> tuple[float, float]:
    ra = (a.x0, a.y0, a.x1, a.y1)
    rb = (b.x0, b.y0, b.x1, b.y1)
    dx = max(rb[0] - ra[2], ra[0] - rb[2], 0.0)
    dy = max(rb[1] - ra[3], ra[1] - rb[3], 0.0)
    gap = math.hypot(dx, dy)
    inter_w = _overlap_len(ra[0], ra[2], rb[0], rb[2])
    inter_h = _overlap_len(ra[1], ra[3], rb[1], rb[3])
    overlap = inter_w * inter_h
    prob = 0.75 * math.exp(-gap / 0.06) if gap > 0 else 0.85
    if overlap > 0:
        prob = max(prob, 0.7)
    # Gentle alignment bonuses.
    if inter_h > 0 and dy == 0.0:
        prob += 0.05
    if inter_w > 0 and dx == 0.0:
        prob += 0.05
    return _clamp01(prob), gap


# ---------------------------------------------------------------------------
# score_asset_pair_edges
# ---------------------------------------------------------------------------

def score_asset_pair_edges(
    bundle: PageEvidenceBundle,
    assets: Sequence[AssetProposal],
    float_regions: Sequence[FloatRegionProposal],
    raw_page_blocks: Sequence[Mapping[str, Any]],
    captions: Sequence[CaptionUnit] = (),
    *,
    arbiter: Any = None,
) -> tuple[PairEdgeScore, ...]:
    """Score every unordered asset pair; soft float boost, confirmed barriers only."""
    assets = list(assets)
    if len(assets) < 2:
        return ()
    pairs: list[tuple[AssetProposal, AssetProposal]] = []
    for i in range(len(assets)):
        for j in range(i + 1, len(assets)):
            a, b = assets[i], assets[j]
            # Canonical src<dst by proposal_id for determinism.
            if b.proposal_id < a.proposal_id:
                a, b = b, a
            pairs.append((a, b))
    pairs.sort(key=lambda p: (p[0].proposal_id, p[1].proposal_id))

    blocks = _block_dicts(raw_page_blocks)
    pair_dicts = [(_asset_dict(a), _asset_dict(b)) for a, b in pairs]
    ml_scores = _call(
        _resolve(arbiter, "score_same_figure_batch"), bundle.page, pair_dicts, blocks
    )
    if ml_scores is not None and len(ml_scores) != len(pairs):
        ml_scores = None
    same_fn = _resolve(arbiter, "score_same_figure_pairs_batch")
    if ml_scores is None and same_fn is not None:
        ml_scores = _call(same_fn, bundle.page, pair_dicts, blocks)
        if ml_scores is not None and len(ml_scores) != len(pairs):
            ml_scores = None

    walls, cap_rects = _gather_barrier_rects(bundle, raw_page_blocks, captions)
    regions = list(float_regions)

    formal_caps = [
        c for c in captions
        if c.is_formal and c.caption_ref is not None and c.caption_ref.number is not None
    ]
    tight_cap_for_asset: dict[str, tuple[str, str, int]] = {}
    if len(formal_caps) >= 2:
        for a in assets:
            ra = (float(a.bbox.x0), float(a.bbox.y0), float(a.bbox.x1), float(a.bbox.y1))
            aw = max(1e-6, ra[2] - ra[0])
            best_c: tuple[float, tuple[str, str, int]] | None = None
            for c in formal_caps:
                rc = (float(c.bbox.x0), float(c.bbox.y0), float(c.bbox.x1), float(c.bbox.y1))
                cw = max(1e-6, rc[2] - rc[0])
                hov = _overlap_len(ra[0], ra[2], rc[0], rc[2]) / min(aw, cw)
                vgap = max(rc[1] - ra[3], ra[1] - rc[3], 0.0)
                hgap = max(rc[0] - ra[2], ra[0] - rc[2], 0.0)
                if hgap <= 0.01 and vgap <= 0.065 and hov >= 0.45:
                    ref = c.caption_ref
                    assert ref is not None and ref.number is not None
                    ck = (ref.kind, ref.namespace, int(ref.number))
                    if best_c is None or vgap < best_c[0]:
                        best_c = (vgap, ck)
            if best_c is not None:
                tight_cap_for_asset[a.proposal_id] = best_c[1]

    out: list[PairEdgeScore] = []
    for idx, (a, b) in enumerate(pairs):
        ra = (float(a.bbox.x0), float(a.bbox.y0), float(a.bbox.x1), float(a.bbox.y1))
        rb = (float(b.bbox.x0), float(b.bbox.y0), float(b.bbox.x1), float(b.bbox.y1))
        geo, gap = _geometric_pair_prob(a.bbox, b.bbox)
        base = _clamp01(ml_scores[idx]) if ml_scores is not None else geo
        feats = compute_pair_float_features(a.bbox, b.bbox, regions)
        same_float = float(feats.get("same_float_region_score", 0.0) or 0.0)
        # Soft boost only -- never a veto when same_float_region_score == 0.
        prob = _clamp01(base + 0.10 * same_float * (1.0 - base))

        barrier: str | None = None
        a_is_tbl = bool(a.has_table_html) or (a.raw_label or "").strip().lower() in ("table", "table_image")
        b_is_tbl = bool(b.has_table_html) or (b.raw_label or "").strip().lower() in ("table", "table_image")
        if a_is_tbl != b_is_tbl:
            barrier = "cross_modality_table_figure"
        if barrier is None:
            ca = tight_cap_for_asset.get(a.proposal_id)
            cb = tight_cap_for_asset.get(b.proposal_id)
            if ca is not None and cb is not None and ca != cb:
                barrier = "distinct_formal_captions"
        if barrier is None:
            for wall in walls:
                if _strictly_between(ra, rb, wall):
                    barrier = "prose_wall"
                    break
        if barrier is None:
            for crect in cap_rects:
                if _strictly_between(ra, rb, crect):
                    barrier = "caption_separator"
                    break
        if barrier is not None:
            prob = min(prob, 0.09)
        factors: dict[str, float] = {
            "arbiter_same_figure": float(base) if ml_scores is not None else 0.0,
            "geometric": float(geo),
            "gap": float(gap),
            "same_float_region_score": same_float,
            "max_shared_region_iou": float(feats.get("max_shared_region_iou", 0.0) or 0.0),
            "hard_barrier": 1.0 if barrier else 0.0,
        }
        out.append(
            PairEdgeScore(
                src_id=a.proposal_id,
                dst_id=b.proposal_id,
                probability=prob,
                hard_barrier=barrier,
                factors=factors,
            )
        )
    return tuple(out)
