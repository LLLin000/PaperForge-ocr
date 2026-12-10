"""Figure caption/asset scoring, clustering, and geometric helpers.

Cleanly extracted from the active V3/vnext path with zero legacy or
domain-overfit word lists (no biomedical axis_words, no corpus-specific hacks).
"""

from __future__ import annotations

import itertools
import re
from typing import Any

from paperforge_ocr.association._helpers import (
    infer_page_dims,
    match_role,
    record_arbiter_event,
    resolve_arbiter_method,
    resource_page,
    vec_has_separator_between,
)
from paperforge_ocr.association.pairing.solver import solve_correlation_clustering
from paperforge_ocr.evidence.blueprint import ROMAN_NUMERAL_TOKEN, norm_box, roman_to_int

TABLE_LIKE_RAW = frozenset({"table", "table_image"})

_PANEL_LABEL_PATTERN = re.compile(r"^\(?[A-Za-z]\)?[\.:]?$")

_TABLE_PREFIX_PATTERN = re.compile(
    r"^(?:Table|Supplementary\s+Table|Extended\s+Data\s+Table|表|(?:\ufffc|\ufffd\ufffd))\s*"
    r"(?:S\.?\s*)?(?:[A-Z]\d+(?:\.\d+)?|\d+(?:\.\d+)?|[IVXLCDM]+)\b",
    flags=re.IGNORECASE,
)

_FIGURE_NUMBER_PATTERN = re.compile(
    r"(?:Figure|Figs?\.?|Supplementary\s+Figure|Supplementary\s+Figs?\.?|"
    r"Extended\s+Data\s+Figure|Extended\s+Data\s+Figs?\.?|图|圖|ͼ)"
    r"\s*(?:(?P<prefix>[A-Z])\.?\s*)?"
    r"(?>(?P<number>\d+(?:\.\d+)?(?:[-–—]\d+(?:\.\d+)?)?)"
    r"(?P<alpha_suffix>[A-Za-z](?![A-Za-z]))?)"
    r"(?!(?:\s*[,–—-]\s*[A-Za-z])*\s+"
    r"(?:shows?|illustrates?|demonstrates?|depicts?|presents?|compares?|summarizes?|indicates?|reveals?|are|is|was|were|(?-i:in|and))\b)",
    flags=re.IGNORECASE,
)

_FIGURE_ROMAN_PATTERN = re.compile(
    rf"(?:Figure|Figs?\.?|Supplementary\s+Figure|Supplementary\s+Figs?\.?|"
    rf"Extended\s+Data\s+Figure|Extended\s+Data\s+Figs?\.?)"
    rf"\s+(?:(?P<prefix>(?-i:[A-Z]))(?:\s*\.\s*|\s+))?"
    rf"(?P<roman>{ROMAN_NUMERAL_TOKEN})"
    rf"(?=\s*[:.\|—–-]|\s+[A-Z0-9]|\s*$)"
    rf"(?!(?:\s*[,–—-]\s*[A-Za-z])*\s+"
    rf"(?:shows?|illustrates?|demonstrates?|depicts?|presents?|compares?|summarizes?|indicates?|reveals?|are|is|was|were|in|and)\b)",
    flags=re.IGNORECASE,
)

_FIGURE_INLINE_PROSE_PATTERN = re.compile(
    rf"^\s*(?:Figure|Fig\.?|Supplementary\s+Figure|Supplementary\s+Fig\.?|"
    rf"Extended\s+Data\s+Figure|Extended\s+Data\s+Fig\.?)\s*"
    rf"(?:[A-Z]\.?\s*)?(?:\d+(?:\.\d+)?(?:[-–—]\d+(?:\.\d+)?)?|{ROMAN_NUMERAL_TOKEN})"
    rf"(?:[A-Za-z](?:\s*[,–—-]\s*[A-Za-z])*)?\s+"
    r"(?:shows?|illustrates?|demonstrates?|depicts?|presents?|compares?|summarizes?|indicates?|reveals?|are|is|was|were|(?-i:in|and))\b",
    flags=re.IGNORECASE,
)

_FIGURE_NUMBER_SCORE_PATTERN = re.compile(
    rf"\b(?:fig(?:ure)?\.?|extended data fig(?:ure)?\.?|supplementary fig(?:ure)?\.?|图|圖|ͼ|\uFFFD{{1,2}})\s*"
    rf"(?:(?:[A-Z]\.?\s*)?\d+|{ROMAN_NUMERAL_TOKEN}(?=\s*[:.\|—–-]|\s+[A-Z0-9]|\s*$))",
    re.I,
)

_FIGURE_DESCRIPTION_OPENING = re.compile(
    r"^(?:This figure|The figure|This Fig\.?|The Fig\.?|Figure\s+\d+|Fig\.?\s+\d+)\b",
    flags=re.IGNORECASE,
)

_PANEL_SUBCAPTION_PATTERN = re.compile(r"^\s*[a-z][\.\)]\s")

_TRUNCATED_LEGEND_ONLY_PATTERN = re.compile(
    r"^(?:Figure|Fig\.?|Supplementary\s+Figure|Supplementary\s+Fig\.?|"
    r"Extended\s+Data\s+Figure|Extended\s+Data\s+Fig\.?)\s+(?:S)?\d+(?:\.0+)?\.?$",
    flags=re.IGNORECASE,
)

_FIGURE_CONTINUATION_PATTERN = re.compile(
    r"\(\s*cont(?:inued)?\.?\s*\)|\bcontinued\b|\bcont\.(?=\s|$|[:\-–—])|\bcont\s*$",
    re.IGNORECASE,
)

_PREVIOUS_PAGE_LOCATOR_PATTERN = re.compile(
    r"(?:see|refer)\s+(?:to\s+)?(?:the\s+)?(?:legend|figure|caption)\s+(?:on\s+)?(?:the\s+)?(?:preceding|previous|facing)\s+page",
    re.IGNORECASE,
)

_SEPARATOR_ROLES = frozenset(
    {
        "body_paragraph",
        "section_heading",
        "subsection_heading",
        "sub_subsection_heading",
        "backmatter_heading",
        "backmatter_body",
        "tail_candidate_body",
        "reference_heading",
        "reference_item",
    }
)

INTERRUPTION_ROLES = frozenset(
    {
        "section_heading",
        "subsection_heading",
        "sub_subsection_heading",
        "table_caption",
        "table_html",
        "reference_heading",
        "reference_item",
        "backmatter_heading",
        "backmatter_body",
    }
)


def has_table_prefix(text: str) -> bool:
    return bool(_TABLE_PREFIX_PATTERN.match(str(text or "").strip()))


def extract_figure_number(text: str) -> int | None:
    raw = str(text or "")
    m = _FIGURE_NUMBER_PATTERN.search(raw)
    if m:
        number_match = re.match(r"\d+(?:\.\d+)?", m.group("number") or "")
        try:
            return int(float(number_match.group(0))) if number_match else None
        except (ValueError, TypeError):
            pass
    rm = _FIGURE_ROMAN_PATTERN.search(raw)
    if rm:
        return roman_to_int(rm.group("roman"))
    return None


def extract_figure_namespace(text: str, prefix: str | None = None) -> str:
    lower = str(text or "").lower()
    if "extended data" in lower or "extended figure" in lower:
        return "extended_data"
    if prefix == "S":
        return "supplementary"
    if "supplementary" in lower or "supporting" in lower or "additional file" in lower:
        return "supplementary"
    if prefix and prefix != "S":
        return "appendix"
    return "main"


def extract_figure_marker(text: str) -> dict[str, Any]:
    raw = str(text or "")
    m = _FIGURE_NUMBER_PATTERN.search(raw)
    rm = None if m else _FIGURE_ROMAN_PATTERN.search(raw)
    if not m and not rm:
        return {
            "namespace": "main",
            "number": None,
            "number_text": "",
            "figure_label": "",
            "display_label": "",
            "prefix": None,
            "alpha_prefix": None,
            "has_s": False,
            "has_alpha_prefix": False,
            "raw_prefix": "",
            "has_s_prefix": False,
            "marker_text": "",
        }
    active_m = m or rm
    assert active_m is not None
    prefix_raw = active_m.group("prefix")
    prefix = (prefix_raw or "").upper() or None
    if m:
        number_raw = m.group("number")
        number_match = re.match(r"\d+(?:\.\d+)?", number_raw or "")
        try:
            number = int(float(number_match.group(0))) if number_match else None
        except (ValueError, TypeError):
            number = None
        alpha_suffix = m.group("alpha_suffix") or ""
    else:
        roman_tok = rm.group("roman") if rm else ""
        number = roman_to_int(roman_tok)
        number_raw = str(number) if number is not None else roman_tok
        alpha_suffix = ""

    namespace = extract_figure_namespace(raw, prefix)
    figure_label = f"{prefix or ''}{(number_raw or '').replace('–', '-').replace('—', '-')}{alpha_suffix}"
    marker_prefix = "Figure"
    if re.search(r"supplementary", active_m.group(0), re.IGNORECASE):
        marker_prefix = "Supplementary Figure"
    elif re.search(r"extended\s+data", active_m.group(0), re.IGNORECASE):
        marker_prefix = "Extended Data Figure"
    elif any(char in active_m.group(0) for char in "图圖ͼ"):
        marker_prefix = "图"
    return {
        "namespace": namespace,
        "number": number,
        "number_text": number_raw or "",
        "figure_label": figure_label,
        "display_label": f"{marker_prefix} {figure_label}".strip(),
        "prefix": prefix,
        "alpha_prefix": prefix if prefix and prefix != "S" else None,
        "has_s": prefix == "S",
        "has_alpha_prefix": prefix is not None and prefix != "S",
        "raw_prefix": prefix or "",
        "has_s_prefix": prefix == "S",
        "marker_text": active_m.group(0) or "",
    }


def format_figure_id(namespace: str, number: int, alpha_prefix: str | None = None) -> str:
    if namespace == "supplementary":
        return f"figure_s{number:03d}"
    if namespace == "extended_data":
        return f"figure_ed{number:03d}"
    if namespace == "appendix":
        return f"figure_{(alpha_prefix or 'x').lower()}{number:03d}"
    return f"figure_{number:03d}"


def is_figure_continuation_caption(text: str) -> bool:
    return bool(_FIGURE_CONTINUATION_PATTERN.search(text or ""))


def extract_base_figure_number(text: str) -> int | None:
    cleaned = _FIGURE_CONTINUATION_PATTERN.sub("", text or "").strip()
    return extract_figure_number(cleaned)


def is_short_numbered_figure_caption(block: dict[str, Any]) -> bool:
    text = str(block.get("text") or "").strip()
    if not _TRUNCATED_LEGEND_ONLY_PATTERN.fullmatch(text):
        return False
    return (
        str(block.get("zone") or "") == "display_zone"
        or str(block.get("style_family") or "") == "legend_like"
        or str(block.get("raw_label") or "") == "figure_title"
    )


def is_previous_page_legend_locator(block: dict[str, Any]) -> bool:
    role = str(block.get("role") or "")
    if role not in {"figure_caption", "figure_caption_candidate"}:
        return False
    text = str(block.get("text") or "").strip()
    if not text or extract_figure_number(text) is None:
        return False
    return bool(_PREVIOUS_PAGE_LOCATOR_PATTERN.search(text))


def is_formal_legend(text: str, block: dict[str, Any] | None = None, page_width: float = 1200.0) -> bool:
    """Determine if a caption candidate is a formal figure legend using structural/prefix signals."""
    if not text:
        return False
    if has_table_prefix(text):
        return False
    if _FIGURE_INLINE_PROSE_PATTERN.match(text):
        return False
    if _FIGURE_NUMBER_PATTERN.search(text) or _FIGURE_ROMAN_PATTERN.search(text):
        return True
    if block is not None:
        bbox = block.get("bbox") or block.get("block_bbox")
        if bbox and len(bbox) >= 4 and page_width > 0:
            block_width = float(bbox[2] - bbox[0])
            if block_width < page_width * 0.3:
                return False
        stripped = text.strip()
        words = stripped.split()
        # Unnumbered very short label without sentence structure is axis/panel noise, not a legend
        if len(stripped) < 40 and len(words) <= 4 and not any(p in stripped for p in (". ", ": ", "; ")):
            return False
    return not (_PANEL_SUBCAPTION_PATTERN.match(text) and not _FIGURE_NUMBER_PATTERN.search(text))


def is_tight_asset_cluster(assets: list[dict[str, Any]], below_top: float, page_width: float = 1200.0) -> bool:
    if not assets:
        return False
    bboxes = [a.get("bbox") or a.get("block_bbox") or [0, 0, 0, 0] for a in assets]
    valid = [b for b in bboxes if len(b) >= 4 and b[2] > b[0] and b[3] > b[1]]
    if not valid:
        return False
    union_top = min(b[1] for b in valid)
    union_bot = max(b[3] for b in valid)
    union_left = min(b[0] for b in valid)
    union_right = max(b[2] for b in valid)
    spread_x = union_right - union_left
    spread_y = union_bot - union_top
    max_x_spread = max(1500.0, page_width * 1.25)
    return spread_y < (below_top - union_top) * 0.9 and spread_x < max_x_spread


def cluster_bbox(bboxes: list[list[float]]) -> list[float]:
    if not bboxes:
        return [0, 0, 0, 0]
    return [
        min(b[0] for b in bboxes),
        min(b[1] for b in bboxes),
        max(b[2] for b in bboxes),
        max(b[3] for b in bboxes),
    ]


def _bbox_x_overlap_ratio(a: list[float], b: list[float]) -> float:
    if len(a) < 4 or len(b) < 4:
        return 0.0
    overlap = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    denom = max(1e-6, min(a[2] - a[0], b[2] - b[0]))
    return overlap / denom


def _rect_intersection_area(a: list[float], b: list[float]) -> float:
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def column_band_id(bbox: list[float], page_width: float) -> int | None:
    if not bbox or len(bbox) < 4 or page_width <= 0:
        return None
    center_x = (bbox[0] + bbox[2]) / 2.0
    if center_x < page_width * 0.45:
        return 0
    if center_x > page_width * 0.55:
        return 1
    return None


def is_full_width_bbox(bbox: list[float], page_width: float) -> bool:
    if not bbox or len(bbox) < 4 or page_width <= 0:
        return False
    return (bbox[2] - bbox[0]) >= page_width * 0.8


def group_column_band(media_blocks: list[dict[str, Any]], page_width: float) -> int | None:
    bands: set[int | None] = set()
    for mb in media_blocks:
        bbox = mb.get("bbox") or [0, 0, 0, 0]
        if is_full_width_bbox(bbox, page_width):
            return None
        bands.add(column_band_id(bbox, page_width))
    non_none = {b for b in bands if b is not None}
    if len(non_none) != 1 or None in bands:
        return None
    return next(iter(non_none))


def has_text_separator(a: dict[str, Any], b: dict[str, Any], page_blocks: list[dict[str, Any]]) -> bool:
    ab = a.get("bbox", [0, 0, 0, 0])
    bb = b.get("bbox", [0, 0, 0, 0])
    a_page = resource_page(a)

    a_y1, a_y2 = ab[1], ab[3]
    b_y1, b_y2 = bb[1], bb[3]
    a_x1, a_x2 = ab[0], ab[2]
    b_x1, b_x2 = bb[0], bb[2]

    v_overlap = max(0.0, min(a_y2, b_y2) - max(a_y1, b_y1))
    h_gap = max(0.0, b_x1 - a_x2, a_x1 - b_x2)
    h_overlap = max(0.0, min(a_x2, b_x2) - max(a_x1, b_x1))
    v_gap = max(0.0, b_y1 - a_y2, a_y1 - b_y2)

    if v_overlap > 0 and h_gap > 0:
        gap_rect = [min(a_x2, b_x2), max(a_y1, b_y1), max(a_x1, b_x1), min(a_y2, b_y2)]
    elif h_overlap > 0 and v_gap > 0:
        gap_rect = [max(a_x1, b_x1), min(a_y2, b_y2), min(a_x2, b_x2), max(a_y1, b_y1)]
    else:
        gap_rect = [min(a_x1, b_x1), min(a_y1, b_y1), max(a_x2, b_x2), max(a_y2, b_y2)]

    for block in page_blocks:
        if resource_page(block) != a_page:
            continue
        role = str(block.get("role", "") or "")
        txt = str(block.get("text", "") or "").strip()
        is_sep_role = role in _SEPARATOR_ROLES
        is_table_sep = role in {"table_caption", "table_html", "table_asset"}
        is_full_fig_cap_sep = (
            role == "figure_caption"
            and not _PANEL_SUBCAPTION_PATTERN.match(txt)
            and extract_figure_number(txt) is not None
            and len(txt) >= 20
        )
        if not (is_sep_role or is_table_sep or is_full_fig_cap_sep):
            continue
        if is_sep_role and len(txt) < 10:
            continue
        cb = block.get("bbox", [0, 0, 0, 0])
        block_area = max(1e-6, (cb[2] - cb[0]) * (cb[3] - cb[1]))
        if _rect_intersection_area(gap_rect, cb) / block_area >= 0.3:
            return True
    return False


_PANEL_MARKER_SINGLE_RE = re.compile(r"^\s*[\(\[]?([A-Fa-f])[\)\]\.:]?\s*$")
_CAPTION_PANEL_MENTION_RE = re.compile(
    r"(?:^|[\s(,;])[\(\[]?([A-Fa-f])[\)\]]?(?=\s*[:.\),;—–-]|\s+(?:and|&)\b)",
)


def _compute_caption_attachment_hard_cuts(
    page_assets: list[dict[str, Any]],
    page_blocks: list[dict[str, Any]],
    page_no: int,
    page_width: float,
    page_height: float,
) -> tuple[set[tuple[int, int]], list[tuple[list[float], int, str]]]:
    """Compute hard non-merge cuts from distinct numbered captions & L-shape non-intrusion."""
    formal_numbered_caps: list[tuple[list[float], int, str]] = []
    for blk in page_blocks:
        if resource_page(blk) != page_no:
            continue
        if match_role(blk) not in {"figure_caption", "figure_caption_candidate"}:
            continue
        cap_txt = str(blk.get("text") or "").strip()
        if len(cap_txt) < 20:
            continue
        cap_bb = blk.get("bbox") or []
        if len(cap_bb) < 4:
            continue
        fnum = extract_figure_number(cap_txt)
        if fnum is not None:
            formal_numbered_caps.append((cap_bb, int(fnum), cap_txt))

    distinct_nums = {fn for _, fn, _ in formal_numbered_caps}
    if len(distinct_nums) < 2:
        return set(), formal_numbered_caps

    max_vgap = max(page_height * 0.08, 90.0 if page_height > 10.0 else 0.08)
    y_tol = max(page_height * 0.01, 10.0 if page_height > 10.0 else 0.01)
    asset_bboxes = [(a.get("bbox") or [0.0, 0.0, 0.0, 0.0]) for a in page_assets]
    min_cap_top = min(cb[1] for cb, _, _ in formal_numbered_caps)
    assets_precede_caps = any(len(ab) >= 4 and ab[3] <= min_cap_top + y_tol for ab in asset_bboxes)

    attached_fig: dict[int, int] = {}
    for idx, ab in enumerate(asset_bboxes):
        if len(ab) < 4:
            continue
        best_score: tuple[int, float] | None = None
        best_fn: int | None = None
        for cbb, fnum, _ in formal_numbered_caps:
            if _bbox_x_overlap_ratio(ab, cbb) < 0.35:
                continue
            vgap = max(0.0, cbb[1] - ab[3], ab[1] - cbb[3])
            if vgap > max_vgap:
                continue
            is_below = cbb[1] >= ab[3] - y_tol
            is_above = cbb[3] <= ab[1] + y_tol
            if not (is_below or is_above):
                continue
            # Check for any intervening asset vertically between ab and cbb in shared x-span
            band_top = min(ab[3], cbb[3])
            band_bot = max(ab[1], cbb[1])
            band_x0 = min(ab[0], cbb[0])
            band_x1 = max(ab[2], cbb[2])
            intervening = False
            for k, ob in enumerate(asset_bboxes):
                if k == idx or len(ob) < 4:
                    continue
                cy = (ob[1] + ob[3]) / 2.0
                if not (band_top < cy < band_bot):
                    continue
                ov_x = max(0.0, min(band_x1, ob[2]) - max(band_x0, ob[0]))
                if ov_x / max(1e-6, min(band_x1 - band_x0, ob[2] - ob[0])) >= 0.35:
                    intervening = True
                    break
            if intervening:
                continue
            pref_rank = 0 if (assets_precede_caps and is_below) or (not assets_precede_caps and is_above) else 1
            cand_key = (pref_rank, vgap)
            if best_score is None or cand_key < best_score:
                best_score = cand_key
                best_fn = fnum
        if best_fn is not None:
            attached_fig[idx] = best_fn

    hard_cuts: set[tuple[int, int]] = set()
    n_assets = len(page_assets)
    for i in range(n_assets):
        for j in range(i + 1, n_assets):
            fn_i = attached_fig.get(i)
            fn_j = attached_fig.get(j)
            if fn_i is not None and fn_j is not None and fn_i != fn_j:
                hard_cuts.add((i, j))
                continue
            bi = asset_bboxes[i]
            bj = asset_bboxes[j]
            if len(bi) < 4 or len(bj) < 4:
                continue
            union_bb = [min(bi[0], bj[0]), min(bi[1], bj[1]), max(bi[2], bj[2]), max(bi[3], bj[3])]
            intruded = False
            for k, fn_k in attached_fig.items():
                if k in (i, j):
                    continue
                if fn_k != fn_i and fn_k != fn_j:
                    bk = asset_bboxes[k]
                    area_k = max(1e-6, (bk[2] - bk[0]) * (bk[3] - bk[1]))
                    if _rect_intersection_area(union_bb, bk) / area_k >= 0.40:
                        intruded = True
                        break
            if not intruded:
                for cbb, fnum, _ in formal_numbered_caps:
                    if fnum != fn_i and fnum != fn_j:
                        area_c = max(1e-6, (cbb[2] - cbb[0]) * (cbb[3] - cbb[1]))
                        if _rect_intersection_area(union_bb, cbb) / area_c >= 0.40:
                            intruded = True
                            break
            if intruded:
                hard_cuts.add((i, j))
    return hard_cuts, formal_numbered_caps


def _detect_shared_caption_panel_letters(
    page_assets: list[dict[str, Any]],
    page_blocks: list[dict[str, Any]],
    page_no: int,
    shared_cap_txt: str,
    page_width: float,
    page_height: float,
) -> dict[int, str]:
    """Map assets to single-letter A..F panel labels when the page has one shared figure caption."""
    mentioned = {m.upper() for m in _CAPTION_PANEL_MENTION_RE.findall(shared_cap_txt or "")}
    if len(mentioned) < 2:
        return {}
    max_w = page_width * 0.08
    max_h = page_height * 0.06
    pad_x = max(page_width * 0.04, 40.0 if page_width > 10.0 else 0.04)
    pad_y = max(page_height * 0.04, 40.0 if page_height > 10.0 else 0.04)
    asset_letters: dict[int, str] = {}
    asset_dists: dict[int, float] = {}
    for blk in page_blocks:
        if resource_page(blk) != page_no:
            continue
        if match_role(blk) in {"figure_asset", "media_asset", "table_asset", "table_html", "figure_caption"}:
            continue
        t = str(blk.get("text") or "").strip()
        m = _PANEL_MARKER_SINGLE_RE.match(t)
        if not m:
            continue
        letter = m.group(1).upper()
        if letter not in mentioned:
            continue
        bb = blk.get("bbox") or []
        if len(bb) < 4 or (bb[2] - bb[0]) > max_w or (bb[3] - bb[1]) > max_h:
            continue
        best_idx: int | None = None
        best_dist = float("inf")
        for i, a in enumerate(page_assets):
            ab = a.get("bbox") or []
            if len(ab) < 4:
                continue
            dx = max(0.0, bb[0] - ab[2], ab[0] - bb[2])
            dy = max(0.0, bb[1] - ab[3], ab[1] - bb[3])
            if dx <= pad_x and dy <= pad_y:
                dist = dx / max(1e-6, page_width) + dy / max(1e-6, page_height)
                if dist < best_dist:
                    best_dist = dist
                    best_idx = i
        if best_idx is not None and best_dist < asset_dists.get(best_idx, float("inf")):
            asset_dists[best_idx] = best_dist
            asset_letters[best_idx] = letter
    return asset_letters


def filter_figure_assets(assets: list[dict[str, Any]]) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for b in assets:
        if b.get("_non_body_media"):
            continue
        role = match_role(b)
        if role == "figure_asset":
            result.append(b)
        elif role == "media_asset":
            rl = str(b.get("raw_label", "") or "")
            if (
                rl in {"image", "chart", "figure"}
                or not rl.strip()
                or (rl == "table" and "<img" in str(b.get("text", "") or "").lower())
            ):
                result.append(b)
    return result


def media_clusters(blocks: list[dict[str, Any]], page_width: float = 1200.0) -> list[list[dict[str, Any]]]:
    media = [
        b
        for b in blocks
        if not b.get("_non_body_media")
        and (
            b.get("role") == "figure_asset"
            or (
                b.get("role") == "media_asset"
                and (
                    b.get("raw_label", "") in {"image", "chart", "figure"}
                    or (b.get("raw_label", "") == "table" and "<img" in str(b.get("text") or "").lower())
                )
            )
        )
    ]
    media.sort(
        key=lambda b: (
            resource_page(b) or 0,
            (b.get("bbox") or [0, 0, 0, 0])[1],
            (b.get("bbox") or [0, 0, 0, 0])[0],
        )
    )
    h_gap_tol = max(1e-4, page_width * 0.042)
    clusters: list[list[dict[str, Any]]] = []
    for m in media:
        page = resource_page(m) or 0
        bbox = m.get("bbox", [0, 0, 0, 0])
        placed = False
        for cluster in clusters:
            c_page = resource_page(cluster[0]) or 0
            if c_page != page:
                continue
            c_bbox = cluster_bbox([cb.get("bbox", [0, 0, 0, 0]) for cb in cluster])
            mx1, my1, mx2, my2 = bbox
            cx1, cy1, cx2, cy2 = c_bbox
            h_overlap = mx1 < cx2 and cx1 < mx2
            v_overlap = my1 < cy2 and cy1 < my2
            h_gap = max(cx1 - mx2, mx1 - cx2, 0.0)
            v_gap = max(cy1 - my2, my1 - cy2, 0.0)
            small_h = min(my2 - my1, cy2 - cy1)
            if h_overlap and v_gap < small_h * 0.3:
                cluster.append(m)
                placed = True
                break
            if v_overlap and h_gap < h_gap_tol:
                cluster.append(m)
                placed = True
                break
        if not placed:
            clusters.append([m])
    return clusters


def estimate_page_height(page_blocks: list[dict[str, Any]]) -> float:
    explicit = [float(b["page_height"]) for b in page_blocks if b.get("page_height")]
    if explicit:
        return max(explicit)
    bottoms = [float((b.get("bbox") or [0, 0, 0, 0])[3]) for b in page_blocks if len(b.get("bbox") or []) >= 4]
    if bottoms and max(bottoms) <= 1.0:
        return 1.0
    return max(bottoms, default=1600.0)


def _cluster_semantic_page_assets(
    page_assets: list[dict[str, Any]],
    page_blocks: list[dict[str, Any]],
    page_width: float,
    page_height: float,
    *,
    arbiter: Any = None,
    pair_metadata: dict[str, Any] | None = None,
) -> list[list[dict[str, Any]]]:
    if pair_metadata is not None:
        pair_metadata.setdefault("pair_scores", {})
        pair_metadata.setdefault("hard_cut_pairs", set())
    if not page_assets:
        return []
    if len(page_assets) == 1:
        return [list(page_assets)]

    h_threshold = max(page_width * 0.03, 40.0 if page_width > 10.0 else 0.03)
    v_threshold = max(min(page_width, page_height) * 0.08, 40.0 if page_width > 10.0 else 0.05)
    arb_active = arbiter is not None and getattr(arbiter, "mode", "off") != "off"
    arb_hybrid = arb_active and getattr(arbiter, "mode", "off") == "hybrid"
    rescue_h_cap = max(page_width * 0.14, 100.0 if page_width > 10.0 else 0.14)
    rescue_v_cap = max(page_height * 0.10, 100.0 if page_height > 10.0 else 0.10)
    parent = list(range(len(page_assets)))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(x: int, y: int) -> None:
        px, py = find(x), find(y)
        if px != py:
            parent[py] = px

    same_column_neighbors: set[int] = set()
    for i, a in enumerate(page_assets):
        ab = a.get("bbox", [0, 0, 0, 0])
        a_band = column_band_id(ab, page_width)
        for j in range(i + 1, len(page_assets)):
            b = page_assets[j]
            bb = b.get("bbox", [0, 0, 0, 0])
            if a_band is None or a_band != column_band_id(bb, page_width):
                continue
            h_gap = max(0.0, bb[0] - ab[2], ab[0] - bb[2])
            v_gap = max(0.0, bb[1] - ab[3], ab[1] - bb[3])
            if h_gap <= h_threshold and v_gap <= v_threshold and not has_text_separator(a, b, page_blocks):
                same_column_neighbors.update((i, j))

    pair_decisions: list[tuple[int, int, bool, bool]] = []
    batch_indices: list[int] = []
    batch_pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
    page_no = resource_page(page_assets[0]) or 0
    caption_hard_cuts, formal_numbered_caps = _compute_caption_attachment_hard_cuts(
        page_assets, page_blocks, page_no, page_width, page_height
    )
    single_shared_cap_txt = (
        formal_numbered_caps[0][2]
        if len({fn for _, fn, _ in formal_numbered_caps}) == 1
        else ""
    )
    eff_rescue_h = rescue_h_cap * (1.5 if single_shared_cap_txt else 1.0)
    eff_rescue_v = rescue_v_cap * (1.5 if single_shared_cap_txt else 1.0)
    def _shares_full_width_caption(ab: list[float], bb: list[float]) -> bool:
        if len(ab) < 4 or len(bb) < 4:
            return False
        row_top = min(float(ab[1]), float(bb[1]))
        row_bot = max(float(ab[3]), float(bb[3]))
        y_tol = max(page_height * 0.01, 10.0 if page_height > 10.0 else 0.01)
        for cbb, _fnum, _txt in formal_numbered_caps:
            if len(cbb) < 4:
                continue
            spans_both = all(
                max(0.0, min(float(cbb[2]), float(xbb[2])) - max(float(cbb[0]), float(xbb[0])))
                >= 0.5 * max(1e-6, float(xbb[2]) - float(xbb[0]))
                for xbb in (ab, bb)
            )
            if not spans_both:
                continue
            if -y_tol <= float(cbb[1]) - row_bot <= page_height * 0.12:
                return True
            if -y_tol <= row_top - float(cbb[3]) <= page_height * 0.12:
                return True
        return False


    def _nearest_caption_idx(asset_bbox: list[float]) -> int | None:
        best_idx: int | None = None
        best_dist = float("inf")
        for cap_idx, (cbb, _fnum, _txt) in enumerate(formal_numbered_caps):
            if len(cbb) < 4 or len(asset_bbox) < 4:
                continue
            dist = max(0.0, cbb[0] - asset_bbox[2], asset_bbox[0] - cbb[2]) + max(
                0.0, cbb[1] - asset_bbox[3], asset_bbox[1] - cbb[3]
            )
            if dist < best_dist:
                best_dist = dist
                best_idx = cap_idx
        return best_idx

    nearest_cap_by_asset = [
        _nearest_caption_idx(asset.get("bbox") or [0, 0, 0, 0]) for asset in page_assets
    ]

    def _seam3_rescue_threshold(i: int, j: int) -> float:
        """Calibrated off-rule rescue bar: 0.68 when both assets share the same
        single nearest formal caption (and no different-numbered caption
        intervenes in their union rect), else 0.78."""
        ni = nearest_cap_by_asset[i] if i < len(nearest_cap_by_asset) else None
        nj = nearest_cap_by_asset[j] if j < len(nearest_cap_by_asset) else None
        if ni is None or nj is None:
            return 0.78
        if ni != nj and not single_shared_cap_txt:
            return 0.78
        shared_fnum = formal_numbered_caps[ni][1]
        if ni != nj and formal_numbered_caps[nj][1] != shared_fnum:
            return 0.78
        ab_i = page_assets[i].get("bbox") or [0, 0, 0, 0]
        ab_j = page_assets[j].get("bbox") or [0, 0, 0, 0]
        if len(ab_i) >= 4 and len(ab_j) >= 4:
            union_bb = [
                min(ab_i[0], ab_j[0]),
                min(ab_i[1], ab_j[1]),
                max(ab_i[2], ab_j[2]),
                max(ab_i[3], ab_j[3]),
            ]
            for cbb, fnum, _txt in formal_numbered_caps:
                if fnum == shared_fnum or len(cbb) < 4:
                    continue
                area_c = max(1e-6, (cbb[2] - cbb[0]) * (cbb[3] - cbb[1]))
                if _rect_intersection_area(union_bb, cbb) / area_c >= 0.30:
                    return 0.78
        return 0.68

    for i in range(len(page_assets)):
        for j in range(i + 1, len(page_assets)):
            a, b = page_assets[i], page_assets[j]
            ab = a.get("bbox", [0, 0, 0, 0])
            bb = b.get("bbox", [0, 0, 0, 0])
            h_gap = max(0.0, bb[0] - ab[2], ab[0] - bb[2])
            v_gap = max(0.0, bb[1] - ab[3], ab[1] - bb[3])
            has_sep = has_text_separator(a, b, page_blocks) or (i, j) in caption_hard_cuts
            a_band = column_band_id(ab, page_width)
            b_band = column_band_id(bb, page_width)
            _y_ov_ratio = max(0.0, min(ab[3], bb[3]) - max(ab[1], bb[1])) / max(
                1e-6, min(ab[3] - ab[1], bb[3] - bb[1])
            )
            _aligned_shared_fw = (
                _y_ov_ratio >= 0.65
                and h_gap <= h_threshold
                and _shares_full_width_caption(ab, bb)
            )
            cross_col_stack_veto = (
                h_gap > 0
                and a_band is not None
                and b_band is not None
                and a_band != b_band
                and (i in same_column_neighbors or j in same_column_neighbors)
                and not _aligned_shared_fw
            )
            rule_merge = (
                h_gap <= h_threshold
                and v_gap <= v_threshold
                and not has_sep
                and not cross_col_stack_veto
            )
            idx_in_list = len(pair_decisions)
            pair_decisions.append((i, j, rule_merge, has_sep))
            if arb_active and not has_sep and (rule_merge or (h_gap <= eff_rescue_h and v_gap <= eff_rescue_v)):
                batch_indices.append(idx_in_list)
                batch_pairs.append((a, b))

    batch_scores: dict[int, float] = {}
    if batch_pairs:
        batch_fn = resolve_arbiter_method(
            arbiter, "score_same_figure_batch", "score_same_figure_pairs_batch"
        )
        if batch_fn is not None:
            scores = batch_fn(page_no, batch_pairs, page_blocks)
            if scores:
                for dec_idx, p_val in zip(batch_indices, scores, strict=False):
                    batch_scores[dec_idx] = float(p_val)
        else:
            pair_fn = resolve_arbiter_method(arbiter, "score_same_figure_pair")
            if pair_fn is not None:
                for dec_idx, (a, b) in zip(batch_indices, batch_pairs, strict=True):
                    p_val = pair_fn(page_no, a, b, page_blocks)
                    if p_val is not None:
                        batch_scores[dec_idx] = float(p_val)

    if arb_hybrid and len(page_assets) >= 2:
        get_vl = resolve_arbiter_method(arbiter, "get_page_vector_layout")
        vlayout = get_vl(page_no) if get_vl is not None else None
        fpw, fph = infer_page_dims(page_blocks or page_assets) if vlayout is not None else (1200.0, 1600.0)

        col_distinct_caps: dict[int, set[str]] = {}
        col_distinct_cap_boxes: dict[int, list[tuple[str, list[float]]]] = {}
        for blk in page_blocks:
            cap_txt = str(blk.get("text") or "").strip()
            cap_bb = blk.get("bbox")
            if not cap_txt or not cap_bb or is_full_width_bbox(cap_bb, page_width):
                continue
            cap_band = column_band_id(cap_bb, page_width)
            if cap_band is None or not is_formal_legend(cap_txt, blk, page_width=page_width):
                continue
            fnum = extract_figure_number(cap_txt)
            if fnum is not None:
                col_distinct_caps.setdefault(cap_band, set()).add(str(fnum))
                col_distinct_cap_boxes.setdefault(cap_band, []).append((str(fnum), cap_bb))

        def _near_distinct_fnums(band: int | None, asset_bb: list[float]) -> set[str]:
            if band is None or len(asset_bb) < 4:
                return set()
            out: set[str] = set()
            for fnum_s, cbb in col_distinct_cap_boxes.get(band, []):
                if len(cbb) < 4:
                    continue
                v_gap = max(0.0, float(cbb[1]) - float(asset_bb[3]), float(asset_bb[1]) - float(cbb[3]))
                if v_gap <= page_height * 0.18:
                    out.add(fnum_s)
            return out

        corr_scores: dict[tuple[int, int], float] = {}
        hard_cuts: set[tuple[int, int]] = set(caption_hard_cuts)
        shared_panel_letters = (
            _detect_shared_caption_panel_letters(
                page_assets, page_blocks, page_no, single_shared_cap_txt, page_width, page_height
            )
            if single_shared_cap_txt
            else {}
        )
        for dec_idx, (i, j, rule_merge, has_sep) in enumerate(pair_decisions):
            if has_sep or (i, j) in caption_hard_cuts:
                hard_cuts.add((i, j))
                continue
            a, b = page_assets[i], page_assets[j]
            a_band = column_band_id(a.get("bbox", [0, 0, 0, 0]), page_width)
            b_band = column_band_id(b.get("bbox", [0, 0, 0, 0]), page_width)
            _near_a = _near_distinct_fnums(a_band, a.get("bbox", [0, 0, 0, 0]))
            _near_b = _near_distinct_fnums(b_band, b.get("bbox", [0, 0, 0, 0]))
            if (
                not rule_merge
                and a_band is not None
                and b_band is not None
                and a_band != b_band
                and col_distinct_caps.get(a_band)
                and col_distinct_caps.get(b_band)
                and col_distinct_caps[a_band].isdisjoint(col_distinct_caps[b_band])
                and (_near_a - _near_b)
                and (_near_b - _near_a)
                and not _shares_full_width_caption(a.get("bbox", [0, 0, 0, 0]), b.get("bbox", [0, 0, 0, 0]))
            ):
                hard_cuts.add((i, j))
                continue
            if vlayout is not None and vec_has_separator_between(
                vlayout, norm_box(a, fpw, fph), norm_box(b, fpw, fph)
            ):
                hard_cuts.add((i, j))
                continue
            p_same = batch_scores.get(dec_idx)
            if p_same is not None:
                if rule_merge and p_same < 0.20:
                    record_arbiter_event(
                        arbiter,
                        {
                            "seam": "seam3_same_figure",
                            "page": page_no,
                            "asset_a": a.get("block_id"),
                            "asset_b": b.get("block_id"),
                            "action": "veto_merge",
                            "p_same": round(p_same, 4),
                            "applied": True,
                        },
                    )
                    hard_cuts.add((i, j))
                elif not rule_merge and p_same >= _seam3_rescue_threshold(i, j):
                    record_arbiter_event(
                        arbiter,
                        {
                            "seam": "seam3_same_figure",
                            "page": page_no,
                            "asset_a": a.get("block_id"),
                            "asset_b": b.get("block_id"),
                            "action": "rescue_merge",
                            "p_same": round(p_same, 4),
                            "applied": True,
                        },
                    )
                    corr_scores[(i, j)] = max(0.85, float(p_same))
                elif rule_merge:
                    corr_scores[(i, j)] = max(0.65, float(p_same))
                else:
                    corr_scores[(i, j)] = float(p_same)
            elif rule_merge:
                corr_scores[(i, j)] = 0.75

            if (
                (i, j) not in hard_cuts
                and shared_panel_letters
                and p_same is not None
                and p_same >= 0.35
            ):
                li = shared_panel_letters.get(i)
                lj = shared_panel_letters.get(j)
                if li and lj and li != lj:
                    corr_scores[(i, j)] = max(
                        corr_scores.get((i, j), 0.0), min(0.85, float(p_same) + 0.15)
                    )

        if pair_metadata is not None:
            for dec_idx, (i, j, _rule_merge, _has_sep) in enumerate(pair_decisions):
                if dec_idx in batch_scores:
                    pair_metadata["pair_scores"][(i, j)] = float(batch_scores[dec_idx])
            pair_metadata["hard_cut_pairs"] = set(hard_cuts)
        idx_clusters = solve_correlation_clustering(
            len(page_assets), corr_scores, hard_cuts, merge_min_mean=0.58, merge_min_edge=0.25
        )
        return [[page_assets[k] for k in grp] for grp in idx_clusters]

    for dec_idx, (i, j, rule_merge, has_sep) in enumerate(pair_decisions):
        should_merge = rule_merge
        p_same = batch_scores.get(dec_idx)
        if p_same is not None:
            a, b = page_assets[i], page_assets[j]
            if rule_merge and p_same < 0.20:
                record_arbiter_event(
                    arbiter,
                    {
                        "seam": "seam3_same_figure",
                        "page": page_no,
                        "asset_a": a.get("block_id"),
                        "asset_b": b.get("block_id"),
                        "action": "veto_merge",
                        "p_same": round(p_same, 4),
                        "applied": arb_hybrid,
                    },
                )
                if arb_hybrid:
                    should_merge = False
            elif not rule_merge and not has_sep and p_same >= _seam3_rescue_threshold(i, j):
                record_arbiter_event(
                    arbiter,
                    {
                        "seam": "seam3_same_figure",
                        "page": page_no,
                        "asset_a": a.get("block_id"),
                        "asset_b": b.get("block_id"),
                        "action": "rescue_merge",
                        "p_same": round(p_same, 4),
                        "applied": arb_hybrid,
                    },
                )
                if arb_hybrid:
                    should_merge = True
        if should_merge:
            union(i, j)

    if pair_metadata is not None:
        for dec_idx, (i, j, rule_merge, has_sep) in enumerate(pair_decisions):
            p_val = batch_scores.get(dec_idx)
            if p_val is not None:
                pair_metadata["pair_scores"][(i, j)] = float(p_val)
            if has_sep or (rule_merge and p_val is not None and p_val < 0.20):
                pair_metadata["hard_cut_pairs"].add((i, j))

    clusters: dict[int, list[dict[str, Any]]] = {}
    for i, block in enumerate(page_assets):
        clusters.setdefault(find(i), []).append(block)
    return list(clusters.values())


def _candidate_group_entry(
    group_id: str,
    page: int,
    media_blocks: list[dict[str, Any]],
    group_type: str,
    evidence: list[str],
) -> dict[str, Any]:
    return {
        "group_id": group_id,
        "page": page,
        "group_type": group_type,
        "asset_block_ids": [b.get("block_id") for b in media_blocks if b.get("block_id") is not None],
        "media_blocks": media_blocks,
        "cluster_bbox": cluster_bbox([b.get("bbox", [0, 0, 0, 0]) for b in media_blocks]),
        "group_evidence": evidence,
    }


def _build_semantic_figure_groups_from_assets(
    assets: list[dict[str, Any]],
    all_blocks: list[dict[str, Any]],
    *,
    page_width: float = 1200.0,
    arbiter: Any = None,
) -> list[dict[str, Any]]:
    media = filter_figure_assets(assets)
    groups: list[dict[str, Any]] = []
    next_id = 1

    by_page: dict[int, list[dict[str, Any]]] = {}
    for block in media:
        by_page.setdefault(resource_page(block) or 0, []).append(block)

    for page, page_media in by_page.items():
        page_blocks = [b for b in all_blocks if (resource_page(b) or 0) == page]
        page_height = estimate_page_height(page_blocks)
        pair_metadata: dict[str, Any] = {}
        clusters = _cluster_semantic_page_assets(
            page_media, page_blocks, page_width, page_height, arbiter=arbiter, pair_metadata=pair_metadata
        )
        index_by_obj = {id(block): idx for idx, block in enumerate(page_media)}
        pair_scores: dict[tuple[int, int], float] = pair_metadata.get("pair_scores", {})
        hard_cut_pairs: set[tuple[int, int]] = set(pair_metadata.get("hard_cut_pairs", set()))
        page_groups: list[dict[str, Any]] = []
        for cluster in clusters:
            gt = "distance_cluster" if len(cluster) >= 2 else "single_asset"
            entry = _candidate_group_entry(
                f"group_{next_id:04d}",
                page,
                cluster,
                gt,
                ["same_page", "distance_clustered" if gt == "distance_cluster" else "single_asset"],
            )
            page_groups.append(entry)
            next_id += 1
            entry["column_band"] = group_column_band(cluster, page_width)
            if len(cluster) >= 2:
                cluster_idx = {index_by_obj[id(block)] for block in cluster if id(block) in index_by_obj}

                media_ids = [str(b.get("block_id", "")) for b in page_media]
                entry["_pair_scores"] = {
                    f"{media_ids[pair[0]]}|{media_ids[pair[1]]}": round(float(score), 4)
                    for pair, score in pair_scores.items()
                    if pair[0] in cluster_idx and pair[1] in cluster_idx
                }
                entry["_hard_cut_pairs"] = sorted(
                    f"{media_ids[pair[0]]}|{media_ids[pair[1]]}"
                    for pair in hard_cut_pairs
                    if pair[0] in cluster_idx and pair[1] in cluster_idx
                )

        page_group_count = len(page_groups)
        page_distance_cluster_count = sum(1 for g in page_groups if g["group_type"] == "distance_cluster")
        for g in page_groups:
            g["page_group_count"] = page_group_count
            g["page_distance_cluster_count"] = page_distance_cluster_count
            g["safe_auto_match"] = (
                page_group_count == 1
                and g["group_type"] == "distance_cluster"
                and len(g.get("media_blocks", [])) >= 2
            )

        groups.extend(page_groups)
    return groups


def _caption_width_ratio(block: dict[str, Any], page_width: float) -> float:
    bbox = block.get("bbox") or [0, 0, 0, 0]
    if len(bbox) < 4 or page_width <= 0:
        return 0.0
    return max(0.0, float(bbox[2] - bbox[0]) / float(page_width))


def caption_row_coupled_assets(
    caption: dict[str, Any],
    assets: list[dict[str, Any]],
    *,
    page_width: float = 1200.0,
) -> list[dict[str, Any]]:
    caption_bbox = caption.get("bbox") or [0, 0, 0, 0]
    if len(caption_bbox) < 4:
        return []
    caption_height = max(1e-6, float(caption_bbox[3] - caption_bbox[1]))
    coupled: list[dict[str, Any]] = []
    for asset in assets:
        asset_bbox = asset.get("bbox") or [0, 0, 0, 0]
        if len(asset_bbox) < 4:
            continue
        y_overlap = max(0.0, min(caption_bbox[3], asset_bbox[3]) - max(caption_bbox[1], asset_bbox[1]))
        x_gap = min(abs(asset_bbox[0] - caption_bbox[2]), abs(caption_bbox[0] - asset_bbox[2]))
        if y_overlap >= caption_height * 0.5 and x_gap <= float(page_width) * 0.25:
            coupled.append(asset)
    return coupled


def partition_assets_by_caption_bands(
    page_captions: list[dict[str, Any]],
    page_assets: list[dict[str, Any]],
    page_height: float,
    page_width: float = 1200.0,
) -> dict[str, list[dict[str, Any]]]:
    if len(page_captions) < 2:
        if len(page_captions) == 1:
            caption = page_captions[0]
            coupled = caption_row_coupled_assets(caption, page_assets, page_width=page_width)
            return {str(caption.get("block_id", "")): coupled}
        return {}

    ordered = sorted(page_captions, key=lambda cap: (cap.get("bbox") or [0, 0, 0, 0])[1])
    result: dict[str, list[dict[str, Any]]] = {str(cap.get("block_id", "")): [] for cap in ordered}
    cap_bboxes = [(cap.get("bbox") or [0, 0, 0, 0]) for cap in ordered]
    side_by_side = all(cap_bboxes[i][2] <= cap_bboxes[i + 1][0] for i in range(len(cap_bboxes) - 1))

    if side_by_side:
        for asset in page_assets:
            bbox = asset.get("bbox") or [0, 0, 0, 0]
            ax = (bbox[0] + bbox[2]) / 2.0
            best_idx = min(
                range(len(ordered)),
                key=lambda idx: abs(ax - (cap_bboxes[idx][0] + cap_bboxes[idx][2]) / 2.0),
            )
            result[str(ordered[best_idx].get("block_id", ""))].append(asset)
        return result

    caption_tops = [cb[1] for cb in cap_bboxes]
    asset_centers = [
        (((asset.get("bbox") or [0, 0, 0, 0])[1] + (asset.get("bbox") or [0, 0, 0, 0])[3]) / 2.0)
        for asset in page_assets
    ]
    captions_precede_assets = bool(asset_centers) and min(caption_tops) <= min(asset_centers)

    boundaries: list[float] = [0.0]
    for upper, lower in zip(ordered, ordered[1:], strict=False):
        ub = upper.get("bbox") or [0, 0, 0, 0]
        lb = lower.get("bbox") or [0, 0, 0, 0]
        boundaries.append(((ub[1] + ub[3]) / 2.0 + (lb[1] + lb[3]) / 2.0) / 2.0)
    boundaries.append(float(page_height))

    for asset in page_assets:
        bbox = asset.get("bbox") or [0, 0, 0, 0]
        cy = (bbox[1] + bbox[3]) / 2.0 if len(bbox) >= 4 else 0.0
        if captions_precede_assets:
            for idx, cap in enumerate(ordered):
                if boundaries[idx] <= cy < boundaries[idx + 1]:
                    result[str(cap.get("block_id", ""))].append(asset)
                    break
        else:
            assigned = False
            for cap in ordered:
                cap_bbox = cap.get("bbox") or [0, 0, 0, 0]
                cap_top = cap_bbox[1] if len(cap_bbox) >= 4 else float(page_height)
                if cy <= cap_top:
                    result[str(cap.get("block_id", ""))].append(asset)
                    assigned = True
                    break
            if not assigned:
                result[str(ordered[-1].get("block_id", ""))].append(asset)
    return result


def _build_caption_band_group_assist(
    semantic_groups: list[dict[str, Any]],
    page_legends: list[dict[str, Any]],
    page_media: list[dict[str, Any]],
    page_height: float,
) -> dict[str, dict[str, Any]]:
    if len(page_legends) < 2 or not semantic_groups or not page_media:
        return {}

    band_map = partition_assets_by_caption_bands(page_legends, page_media, page_height)
    assist: dict[str, dict[str, Any]] = {}
    for group in semantic_groups:
        asset_ids = {str(bid) for bid in group.get("asset_block_ids", []) if bid is not None}
        if not asset_ids:
            assist[str(group.get("group_id", ""))] = {
                "caption_band_ids": [],
                "best_caption_band_id": None,
                "overlap_ratio": 0.0,
                "band_overlap": {},
                "evidence": [],
            }
            continue
        overlap_by_band: dict[str, float] = {}
        for band_id, band_assets in band_map.items():
            band_asset_ids = {str(a.get("block_id", "")) for a in band_assets if a.get("block_id") is not None}
            if not band_asset_ids:
                continue
            overlap = len(asset_ids & band_asset_ids) / max(1, len(asset_ids))
            if overlap > 0:
                overlap_by_band[str(band_id)] = overlap

        best_caption_band_id = None
        overlap_ratio = 0.0
        if overlap_by_band:
            best_caption_band_id, overlap_ratio = max(overlap_by_band.items(), key=lambda item: item[1])

        assist[str(group.get("group_id", ""))] = {
            "caption_band_ids": sorted(overlap_by_band),
            "best_caption_band_id": best_caption_band_id,
            "overlap_ratio": overlap_ratio,
            "band_overlap": overlap_by_band,
            "evidence": ["caption_band_assist"] if overlap_by_band else [],
        }
    return assist


def build_candidate_figure_groups_from_assets(
    assets: list[dict[str, Any]],
    all_blocks: list[dict[str, Any]],
    legends: list[dict[str, Any]],
    page_width: float = 1200.0,
    *,
    arbiter: Any = None,
) -> list[dict[str, Any]]:
    groups = _build_semantic_figure_groups_from_assets(
        assets, all_blocks, page_width=page_width, arbiter=arbiter
    )
    groups_by_page: dict[int, list[dict[str, Any]]] = {}
    media_by_page: dict[int, list[dict[str, Any]]] = {}
    for group in groups:
        groups_by_page.setdefault(resource_page(group) or 0, []).append(group)
    for block in filter_figure_assets(assets):
        media_by_page.setdefault(resource_page(block) or 0, []).append(block)

    for page, page_groups in groups_by_page.items():
        page_blocks = [b for b in all_blocks if (resource_page(b) or 0) == page]
        page_height = estimate_page_height(page_blocks)
        page_legends = [leg for leg in legends if resource_page(leg) == page]
        band_assist = _build_caption_band_group_assist(
            page_groups,
            page_legends,
            media_by_page.get(page, []),
            page_height,
        )
        for group in page_groups:
            group["page_legend_count"] = len(page_legends)
            group["assist"] = band_assist.get(
                str(group.get("group_id", "")),
                {
                    "caption_band_ids": [],
                    "best_caption_band_id": None,
                    "overlap_ratio": 0.0,
                    "band_overlap": {},
                    "evidence": [],
                },
            )
    return groups


def same_page_narrow_caption_column(
    page_captions: list[dict[str, Any]], page_width: float
) -> list[dict[str, Any]]:
    formal = [
        cap
        for cap in page_captions
        if extract_figure_number(str(cap.get("text", ""))) is not None
        and _caption_width_ratio(cap, page_width) < 0.6
        and not _PANEL_LABEL_PATTERN.match(str(cap.get("text", "")).strip())
    ]
    if len(formal) < 2:
        return []

    def _center_x(cap: dict[str, Any]) -> float:
        bb = cap.get("bbox") or [0, 0, 0, 0]
        return (bb[0] + bb[2]) / 2.0

    max_spread = page_width * 0.08
    centers = [_center_x(cap) for cap in formal]
    if max(centers) - min(centers) <= max_spread:
        return sorted(formal, key=lambda cap: (cap.get("bbox") or [0, 0, 0, 0])[1])

    ordered_by_x = sorted(formal, key=_center_x)
    clusters: list[list[dict[str, Any]]] = []
    for cap in ordered_by_x:
        cx = _center_x(cap)
        placed = False
        for cluster in clusters:
            cluster_centers = [_center_x(c) for c in cluster]
            if abs(cx - sum(cluster_centers) / len(cluster_centers)) <= max_spread:
                cluster.append(cap)
                placed = True
                break
        if not placed:
            clusters.append([cap])

    viable = [c for c in clusters if len(c) >= 2]
    if not viable:
        return []
    best = max(viable, key=lambda c: (len(c), -_center_x(c[0])))
    best_centers = [_center_x(c) for c in best]
    if max(best_centers) - min(best_centers) > max_spread:
        return []
    return sorted(best, key=lambda cap: (cap.get("bbox") or [0, 0, 0, 0])[1])


def is_single_narrow_sidecar_caption(
    caption: dict[str, Any],
    page_assets: list[dict[str, Any]],
    *,
    page_width: float = 1200.0,
) -> bool:
    """Generalized side-by-side rescue for a narrow caption row-coupled with an asset."""
    if extract_figure_number(str(caption.get("text", ""))) is None:
        return False
    if _caption_width_ratio(caption, page_width) >= 0.6:
        return False
    if _PANEL_LABEL_PATTERN.match(str(caption.get("text", "")).strip()):
        return False
    return len(caption_row_coupled_assets(caption, page_assets, page_width=page_width)) > 0


def identify_bundle_source_legend_ids(
    legends: list[dict[str, Any]], assets: list[dict[str, Any]]
) -> set[str]:
    assets_by_page: dict[int, int] = {}
    for asset in assets:
        page = resource_page(asset) or 0
        assets_by_page[page] = assets_by_page.get(page, 0) + 1

    legends_by_page: dict[int, list[dict[str, Any]]] = {}
    for legend in legends:
        if extract_figure_number(str(legend.get("text", "") or "")) is None:
            continue
        page = resource_page(legend) or 0
        legends_by_page.setdefault(page, []).append(legend)

    bundle_source_ids: set[str] = set()
    for page, page_legends in legends_by_page.items():
        if len(page_legends) < 3 or assets_by_page.get(page, 0) > 0:
            continue
        for legend in page_legends:
            bundle_source_ids.add(str(legend.get("block_id", "")))
    return bundle_source_ids


def build_composite_parent_figure_groups_visual_only(
    atomic_groups: list[dict[str, Any]],
    assets: list[dict[str, Any]],
    structured_blocks: list[dict[str, Any]],
    page_width: float,
) -> list[dict[str, Any]]:
    del assets, page_width
    groups_by_page: dict[int, list[dict[str, Any]]] = {}
    for group in atomic_groups:
        groups_by_page.setdefault(resource_page(group) or 0, []).append(group)

    results: list[dict[str, Any]] = []
    for page, page_groups in groups_by_page.items():
        if len(page_groups) < 2:
            continue
        n = len(page_groups)

        def _x_overlap_ratio(b1: list[float], b2: list[float]) -> float:
            if len(b1) < 4 or len(b2) < 4:
                return 0.0
            overlap = max(0.0, min(b1[2], b2[2]) - max(b1[0], b2[0]))
            min_w = min(b1[2] - b1[0], b2[2] - b2[0])
            return overlap / min_w if min_w > 0 else 0.0

        def _has_intervening_unnumbered_caption(
            b1: list[float], b2: list[float], _page: int = page
        ) -> bool:
            if len(b1) < 4 or len(b2) < 4:
                return False
            if float(b1[3]) <= float(b2[1]):
                upper, lower = b1, b2
            elif float(b2[3]) <= float(b1[1]):
                upper, lower = b2, b1
            else:
                return False
            for blk in structured_blocks:
                if resource_page(blk) != _page:
                    continue
                if str(blk.get("role") or blk.get("seed_role") or "") not in {
                    "figure_caption",
                    "figure_caption_candidate",
                }:
                    continue
                txt_c = str(blk.get("text") or "").strip()
                if len(txt_c) < 25 or extract_figure_number(txt_c) is not None:
                    continue
                cbb = blk.get("bbox") or []
                if len(cbb) < 4 or not (float(cbb[1]) >= float(upper[3]) and float(cbb[3]) <= float(lower[1])):
                    continue
                if all(
                    max(0.0, min(float(cbb[2]), float(xbb[2])) - max(float(cbb[0]), float(xbb[0])))
                    / max(1e-6, min(float(cbb[2]) - float(cbb[0]), float(xbb[2]) - float(xbb[0])))
                    >= 0.45
                    for xbb in (upper, lower)
                ):
                    return True
            return False

        def _sim(b1: list[float], b2: list[float], idx0: int, idx1: int) -> float:
            if len(b1) < 4 or len(b2) < 4:
                return 0.0
            d1, d2 = b1[idx1] - b1[idx0], b2[idx1] - b2[idx0]
            return min(d1, d2) / max(d1, d2) if max(d1, d2) > 0 else 0.0

        parent = list(range(n))

        def find(i: int, p: list[int] = parent) -> int:
            while p[i] != i:
                p[i] = p[p[i]]
                i = p[i]
            return i

        def union(i: int, j: int, p: list[int] = parent) -> None:
            ri, rj = find(i, p), find(j, p)
            if ri != rj:
                p[ri] = rj

        for i in range(n):
            for j in range(i + 1, n):
                bi = page_groups[i].get("cluster_bbox") or [0, 0, 0, 0]
                bj = page_groups[j].get("cluster_bbox") or [0, 0, 0, 0]
                if len(bi) < 4 or len(bj) < 4:
                    continue
                if (
                    _x_overlap_ratio(bi, bj) >= 0.5
                    and (
                        _sim(bi, bj, 1, 3) >= 0.4 or _sim(bi, bj, 0, 2) >= 0.5
                    )
                    and not _has_intervening_unnumbered_caption(bi, bj)
                ):
                    union(i, j)

        components: dict[int, list[int]] = {}
        for i in range(n):
            components.setdefault(find(i), []).append(i)

        for indices in components.values():
            if len(indices) < 2:
                continue
            child_groups = [page_groups[i] for i in indices]
            child_ids = [str(g.get("group_id", "")) for g in child_groups]
            all_assets = [bid for g in child_groups for bid in g.get("asset_block_ids", [])]
            all_bboxes = [b for g in child_groups if (b := g.get("cluster_bbox")) and len(b) >= 4]
            cbb = cluster_bbox(all_bboxes) if all_bboxes else [0, 0, 0, 0]

            confidence = 0.50
            if len(child_groups) >= 3:
                confidence += 0.05
            if len(child_groups) >= 4:
                confidence += 0.05
            widths = [cb[2] - cb[0] for g in child_groups if len(cb := g.get("cluster_bbox") or []) >= 4]
            heights = [cb[3] - cb[1] for g in child_groups if len(cb := g.get("cluster_bbox") or []) >= 4]
            for vals in (widths, heights):
                if len(vals) >= 2:
                    mean_v = sum(vals) / len(vals)
                    if mean_v > 0:
                        cv = (sum((v - mean_v) ** 2 for v in vals) / len(vals)) ** 0.5 / mean_v
                        if cv < 0.25:
                            confidence += 0.05
            confidence = min(0.75, confidence)

            results.append(
                {
                    "group_id": f"composite_parent_{page:04d}_{len(results):03d}",
                    "group_type": "composite_parent",
                    "page": page,
                    "child_group_ids": child_ids,
                    "asset_block_ids": list(dict.fromkeys(all_assets)),
                    "cluster_bbox": cbb,
                    "parent_evidence": [
                        "same_page",
                        "horizontal_alignment",
                        f"{len(child_groups)}_child_groups",
                    ],
                    "parent_confidence": confidence,
                    "ownership_enabled": False,
                }
            )
    return results


def _is_safe_page_assets_group(
    group: dict[str, Any],
    legend: dict[str, Any],
    page_blocks: list[dict[str, Any]],
    page_numbered_legend_count: int,
    page_width: float,
    page_height: float,
) -> tuple[bool, list[str]]:
    if extract_figure_number(str(legend.get("text") or "")) is None:
        return False, ["legend_not_numbered"]
    if page_numbered_legend_count != 1:
        return False, ["multiple_numbered_legends"]
    if not page_blocks or page_height <= 0:
        return False, ["missing_page_context"]

    media_blocks = group.get("media_blocks", [])
    cbb = group.get("cluster_bbox")
    if not cbb or len(cbb) < 4:
        return False, ["invalid_cluster_bbox"]
    if len(media_blocks) < 3:
        return False, ["insufficient_media_count"]

    cw = cbb[2] - cbb[0]
    ch = cbb[3] - cbb[1]
    page_area = max(1e-6, page_width * page_height)
    cluster_area = max(1e-6, cw * ch)
    coverage_ratio = cluster_area / page_area
    asset_area_sum = sum(
        max(0.0, (bb[2] - bb[0]) * (bb[3] - bb[1]))
        for mb in media_blocks
        if len(bb := mb.get("bbox") or []) >= 4
    )
    fill_ratio = asset_area_sum / cluster_area if cluster_area > 0 else 0.0
    if coverage_ratio > 0.75:
        return False, ["excessive_page_coverage"]
    if coverage_ratio > 0.65 and fill_ratio < 0.25:
        return False, ["excessive_coverage_low_fill"]

    semantic_clusters = _cluster_semantic_page_assets(media_blocks, page_blocks, page_width, page_height)
    group_block_ids = {str(b.get("block_id")) for b in media_blocks if b.get("block_id")}
    cluster_member_ids = [
        {str(b.get("block_id")) for b in cluster if b.get("block_id")} for cluster in semantic_clusters
    ]
    if group_block_ids not in cluster_member_ids:
        return False, ["media_not_compact"]

    for a, b in itertools.combinations(media_blocks, 2):
        if has_text_separator(a, b, page_blocks):
            return False, ["text_separator_between_assets"]

    for mb in media_blocks:
        raw_label = str(mb.get("raw_label") or "").lower()
        text = str(mb.get("text") or "").lower()
        if raw_label in TABLE_LIKE_RAW and "<img" not in text:
            return False, ["group_contains_table_like_asset"]
        if str(mb.get("asset_family_hint") or "") == "table_like":
            if float(mb.get("asset_family_confidence", 0) or 0) >= 0.70:
                return False, ["group_contains_table_like_asset"]

    full_width_group = cw >= page_width * 0.65 and page_numbered_legend_count == 1
    if not full_width_group:
        bands = {column_band_id(mb.get("bbox") or [0, 0, 0, 0], page_width) for mb in media_blocks}
        bands.discard(None)
        if len(bands) > 1:
            return False, ["cross_column_media"]
    return True, []


def score_figure_caption(
    block: dict[str, Any],
    *,
    nearby_media: bool = False,
    caption_style_match: bool = False,
    body_prose_likelihood: bool = False,
) -> dict[str, Any]:
    text = str(block.get("text", ""))
    score = 0.0
    evidence: list[str] = []
    if _FIGURE_NUMBER_SCORE_PATTERN.search(text):
        score += 0.4
        evidence.append("figure_number")
    if nearby_media:
        score += 0.3
        evidence.append("nearby_media")
    if caption_style_match:
        score += 0.2
        evidence.append("caption_style")
    if body_prose_likelihood:
        score -= 0.5
        evidence.append("body_prose_likelihood")
    score = max(0.0, min(1.0, score))
    if score >= 0.7:
        decision = "figure_caption"
    elif score >= 0.4:
        decision = "figure_caption_candidate"
    else:
        decision = "rejected"
    return {"score": score, "decision": decision, "evidence": evidence}


def score_figure_match(
    legend: dict[str, Any],
    asset: dict[str, Any],
    *,
    caption_score: dict[str, Any] | None = None,
    anchor_supported: bool = False,
    caption_text_supported: bool = False,
    family_supported: bool = False,
    zone_supported: bool = False,
    page_width: float = 1200.0,
) -> dict[str, Any]:
    legend_bbox = legend.get("bbox") or legend.get("block_bbox") or [0, 0, 0, 0]
    asset_bbox = asset.get("bbox") or asset.get("block_bbox") or [0, 0, 0, 0]
    score = 0.0
    evidence: list[str] = []
    has_x_overlap = False

    caption_value = float((caption_score or {}).get("score", 0.0))
    if caption_value < 0.4:
        evidence.append("low_caption_score")
        return {
            "score": caption_value,
            "matched_asset_id": asset.get("block_id", ""),
            "decision": "rejected",
            "evidence": evidence,
        }

    if resource_page(legend) == resource_page(asset):
        score += 0.3
        evidence.append("same_page")
    if _bbox_x_overlap_ratio(legend_bbox, asset_bbox) >= 0.4:
        has_x_overlap = True
        score += 0.25
        evidence.append("x_overlap")
    elif len(legend_bbox) >= 4 and len(asset_bbox) >= 4:
        gap = max(0.0, asset_bbox[0] - legend_bbox[2], legend_bbox[0] - asset_bbox[2])
        narrow_w = min(legend_bbox[2] - legend_bbox[0], asset_bbox[2] - asset_bbox[0])
        max_adj_gap = max(80.0, float(page_width) * 0.067) if page_width > 10.0 else 0.067
        if gap < narrow_w * 0.3 and gap < max_adj_gap:
            has_x_overlap = True
            score += 0.20
            evidence.append("adjacent_x")
    if len(legend_bbox) >= 4 and len(asset_bbox) >= 4 and "side_adjacent" not in evidence:
        v_overlap = max(0.0, min(legend_bbox[3], asset_bbox[3]) - max(legend_bbox[1], asset_bbox[1]))
        min_h = max(1e-6, min(legend_bbox[3] - legend_bbox[1], asset_bbox[3] - asset_bbox[1]))
        v_ratio = v_overlap / min_h
        gap = max(0.0, asset_bbox[0] - legend_bbox[2], legend_bbox[0] - asset_bbox[2])
        if v_ratio >= 0.5 and gap <= float(page_width) * 0.05:
            has_x_overlap = True
            score += 0.20
            evidence.append("side_adjacent")
    if len(legend_bbox) >= 4 and len(asset_bbox) >= 4:
        ph = float(legend.get("page_height") or asset.get("page_height") or 1600.0)
        nearby_y_lim = max(300.0, ph * 0.19) if ph > 10.0 else 0.19
        vertical_gap = min(abs(legend_bbox[1] - asset_bbox[3]), abs(asset_bbox[1] - legend_bbox[3]))
        if vertical_gap <= nearby_y_lim:
            score += 0.2
            evidence.append("nearby_y")
        if asset_bbox[3] <= legend_bbox[1] or asset_bbox[1] >= legend_bbox[3]:
            score += 0.1
            evidence.append("caption_above_or_below")

    score += min(0.15, caption_value * 0.15)
    score = max(0.0, min(1.0, score))
    if anchor_supported:
        score += 0.05
        evidence.append("anchor_supported")
    if caption_text_supported:
        score += 0.05
        evidence.append("caption_text_supported")
    if family_supported:
        score += 0.03
        evidence.append("family_supported")
    if zone_supported:
        score += 0.02
        evidence.append("zone_supported")
    score = max(0.0, min(1.0, score))
    strong_geometry = (
        "same_page" in evidence and "nearby_y" in evidence and "caption_above_or_below" in evidence
    )
    contextual_support = anchor_supported or family_supported or zone_supported
    if score >= 0.6 and (has_x_overlap or (strong_geometry and (contextual_support or caption_text_supported))):
        decision = "matched"
    elif score >= 0.4:
        decision = "ambiguous"
    else:
        decision = "rejected"
    return {"score": score, "matched_asset_id": asset.get("block_id", ""), "decision": decision, "evidence": evidence}


def caption_has_rotated_text(caption: dict[str, Any]) -> bool:
    span = caption.get("span_metadata") or []
    if isinstance(span, dict):
        span = [span]
    if not isinstance(span, list):
        return False
    for entry in span:
        if not isinstance(entry, dict):
            continue
        direction = entry.get("dir")
        if not isinstance(direction, (list, tuple)) or len(direction) != 2:
            continue
        if abs(float(direction[1])) > abs(float(direction[0])):
            return True
    return False


def _rotate_rect_within_union(
    rect: list[float], union: list[float], *, clockwise: bool
) -> list[float]:
    ux1, uy1, ux2, uy2 = union
    rx1, ry1, rx2, ry2 = rect
    width = max(0.0, ux2 - ux1)
    height = max(0.0, uy2 - uy1)
    pts = [
        (rx1 - ux1, ry1 - uy1),
        (rx2 - ux1, ry1 - uy1),
        (rx2 - ux1, ry2 - uy1),
        (rx1 - ux1, ry2 - uy1),
    ]
    rotated = [(height - y, x) for x, y in pts] if clockwise else [(y, width - x) for x, y in pts]
    xs = [p[0] for p in rotated]
    ys = [p[1] for p in rotated]
    return [min(xs), min(ys), max(xs), max(ys)]


def prepare_rotated_caption_normalization(
    legend: dict[str, Any], asset: dict[str, Any]
) -> dict[str, Any] | None:
    if not caption_has_rotated_text(legend):
        return None
    lb = legend.get("bbox") or legend.get("block_bbox") or [0, 0, 0, 0]
    ab = asset.get("bbox") or asset.get("block_bbox") or [0, 0, 0, 0]
    if len(lb) < 4 or len(ab) < 4:
        return None
    if (resource_page(legend) or 0) != (resource_page(asset) or 0):
        return None
    lx1, ly1, lx2, ly2 = lb
    ax1, ay1, ax2, ay2 = ab
    vertical_overlap = max(0.0, min(ly2, ay2) - max(ly1, ay1))
    min_height = max(1e-6, min(ly2 - ly1, ay2 - ay1))
    y_ratio = vertical_overlap / min_height
    x_gap = max(ax1 - lx2, lx1 - ax2, 0.0)
    pw = float(legend.get("page_width") or asset.get("page_width") or 1200.0)
    max_gap = max(80.0, pw * 0.067) if pw > 10.0 else 0.067
    if y_ratio < 0.5 or x_gap > max_gap:
        return None
    union = [min(lx1, ax1), min(ly1, ay1), max(lx2, ax2), max(ly2, ay2)]
    clockwise = lx1 >= ax2
    return {
        "legend_bbox": _rotate_rect_within_union(lb, union, clockwise=clockwise),
        "asset_bbox": _rotate_rect_within_union(ab, union, clockwise=clockwise),
        "rotation_correction_deg": 270 if clockwise else 90,
        "rotation_union_bbox": union,
    }


def enrich_figure_match_rotation(proposal: Any, match_record: dict[str, Any], state: Any) -> None:
    if not state.corpus or not proposal.legends:
        return
    legend_ref = proposal.legends[0]
    legend_block = next(
        (
            b
            for b in state.corpus.blocks
            if str(b.get("block_id", "")) == str(legend_ref.block_id)
            and resource_page(b) == legend_ref.page
        ),
        None,
    )
    if legend_block is None or not caption_has_rotated_text(legend_block):
        return
    if not proposal.assets or not state.corpus.raw_assets:
        return
    asset_ref = proposal.assets[0]
    asset_block = next(
        (
            a
            for a in state.corpus.raw_assets
            if str(a.get("block_id", "")) == str(asset_ref.block_id)
            and resource_page(a) == asset_ref.page
        ),
        None,
    )
    if asset_block is None:
        return
    normalized = prepare_rotated_caption_normalization(legend_block, asset_block)
    if normalized is not None:
        match_record["rotation_correction_deg"] = normalized["rotation_correction_deg"]
        match_record["cluster_bbox"] = normalized["rotation_union_bbox"]


def _score_legend_to_asset_with_orientation(
    legend: dict[str, Any],
    asset: dict[str, Any],
    *,
    caption_score: dict[str, Any],
    anchor_supported: bool = False,
    caption_text_supported: bool = False,
    family_supported: bool = False,
    zone_supported: bool = False,
    page_width: float = 1200.0,
) -> dict[str, Any]:
    normalized = prepare_rotated_caption_normalization(legend, asset)
    if normalized is not None:
        norm_legend = dict(legend)
        norm_asset = dict(asset)
        norm_legend["bbox"] = normalized["legend_bbox"]
        norm_asset["bbox"] = normalized["asset_bbox"]
        match_score = dict(
            score_figure_match(
                norm_legend,
                norm_asset,
                caption_score=caption_score,
                anchor_supported=anchor_supported,
                caption_text_supported=caption_text_supported,
                family_supported=family_supported,
                zone_supported=zone_supported,
                page_width=page_width,
            )
        )
        match_score.setdefault("evidence", []).append("rotated_caption_normalized")
        match_score["rotation_correction_deg"] = normalized["rotation_correction_deg"]
        match_score["rotation_union_bbox"] = normalized["rotation_union_bbox"]
        return match_score
    return score_figure_match(
        legend,
        asset,
        caption_score=caption_score,
        anchor_supported=anchor_supported,
        caption_text_supported=caption_text_supported,
        family_supported=family_supported,
        zone_supported=zone_supported,
        page_width=page_width,
    )


def score_legend_to_group(
    legend: dict[str, Any],
    group: dict[str, Any],
    *,
    caption_score: dict[str, Any],
    page_width: float = 1200.0,
    page_height: float = 0.0,
    page_blocks: list[dict[str, Any]] | None = None,
    page_numbered_legend_count: int = 0,
    anchor_supported: bool = False,
    caption_text_supported: bool = False,
    family_supported: bool = False,
    zone_supported: bool = False,
) -> dict[str, Any]:
    legend_bbox = legend.get("bbox") or legend.get("block_bbox") or [0, 0, 0, 0]
    side_adjacent_ok = False
    if len(legend_bbox) >= 4:
        gb = group.get("cluster_bbox") or group.get("bbox") or [0, 0, 0, 0]
        if (not gb or len(gb) < 4) and group.get("media_blocks"):
            gb = group["media_blocks"][0].get("bbox") or [0, 0, 0, 0]
        if len(gb) >= 4:
            vo = max(0.0, min(legend_bbox[3], gb[3]) - max(legend_bbox[1], gb[1]))
            mh = max(1e-6, min(legend_bbox[3] - legend_bbox[1], gb[3] - gb[1]))
            gap = max(0.0, gb[0] - legend_bbox[2], legend_bbox[0] - gb[2])
            if vo / mh >= 0.5 and gap <= page_width * 0.05:
                side_adjacent_ok = True
                legend_band = column_band_id(legend_bbox, page_width)
                group_band = group.get("column_band")
                if group_band is None:
                    group_band = group_column_band(group.get("media_blocks", []), page_width)
                if legend_band is not None and group_band is not None and legend_band != group_band:
                    grp_bbox = group.get("cluster_bbox") or group.get("bbox") or [0, 0, 0, 0]
                    if len(grp_bbox) >= 4:
                        def _vgap(x: list[float], y: list[float]) -> float:
                            if x[3] < y[1]:
                                return y[1] - x[3]
                            if y[3] < x[1]:
                                return x[1] - y[3]
                            return 0.0

                        nearer = False
                        for other in page_blocks or ():
                            if other is legend:
                                continue
                            if match_role(other) not in {"figure_caption", "figure_caption_candidate"}:
                                continue
                            obbox = other.get("bbox") or other.get("block_bbox") or [0, 0, 0, 0]
                            if len(obbox) < 4 or column_band_id(obbox, page_width) != group_band:
                                continue
                            if _vgap(obbox, grp_bbox) <= max(24.0 if page_width > 10.0 else 0.02, page_height * 0.03):
                                nearer = True
                                break
                        if nearer:
                            side_adjacent_ok = False
        if not legend.get("_rotated_caption_prematch") and not side_adjacent_ok:
            group_band = group.get("column_band")
            if group_band is None:
                group_band = group_column_band(group.get("media_blocks", []), page_width)
            legend_band = column_band_id(legend_bbox, page_width)
            if legend_band is not None and group_band is not None and legend_band != group_band:
                return {
                    "score": 0.0,
                    "decision": "rejected",
                    "evidence": [f"column_incompatible: legend band={legend_band} group band={group_band}"],
                }

    if is_short_numbered_figure_caption(legend):
        sc_gt = group.get("group_type", "")
        sc_geom_bypass = (
            group.get("safe_auto_match")
            and len(group.get("media_blocks", [])) >= 2
            and not (page_numbered_legend_count > 1 and is_short_numbered_figure_caption(legend))
        )
        if sc_gt != "page_assets" and not sc_geom_bypass:
            leg_bbox = legend.get("bbox") or legend.get("block_bbox") or [0, 0, 0, 0]
            grp_bbox = group.get("cluster_bbox", [0, 0, 0, 0])
            cap_top = leg_bbox[1]
            grp_bot = grp_bbox[3]
            short_caption_matched = False
            ph_eff = page_height if page_height > 0 else 1600.0
            gap_min = -max(20.0, ph_eff * 0.0125) if ph_eff > 10.0 else -0.015
            gap_max = max(220.0, ph_eff * 0.14) if ph_eff > 10.0 else 0.14
            if grp_bot > 0 and cap_top > 0:
                gap = cap_top - grp_bot
                if gap_min <= gap <= gap_max:
                    leg_band = column_band_id(leg_bbox, page_width)
                    grp_band = group.get("column_band")
                    if grp_band is None:
                        grp_band = group_column_band(group.get("media_blocks", []), page_width)
                    if not (leg_band is not None and grp_band is not None and leg_band != grp_band):
                        xol = max(0.0, min(leg_bbox[2], grp_bbox[2]) - max(leg_bbox[0], grp_bbox[0]))
                        if xol > 0:
                            if page_numbered_legend_count > 1 and page_blocks:
                                same_band = [
                                    b
                                    for b in page_blocks
                                    if b.get("block_id") != legend.get("block_id")
                                    and extract_figure_number(str(b.get("text", ""))) is not None
                                    and column_band_id(b.get("bbox") or [0, 0, 0, 0], page_width) == leg_band
                                ]
                                if not same_band:
                                    short_caption_matched = True
                            elif page_numbered_legend_count <= 1:
                                short_caption_matched = True
                if short_caption_matched:
                    n_assets = len(group.get("media_blocks", []))
                    return {
                        "score": 0.65 if n_assets >= 2 else 0.62,
                        "decision": "matched",
                        "evidence": ["short_caption_geometry", f"gap={int(gap)}"],
                    }

    gt = group.get("group_type", "")
    if gt == "distance_cluster":
        num_assets = len(group.get("media_blocks", []))
        if (
            group.get("safe_auto_match")
            and num_assets >= 2
            and extract_figure_number(str(legend.get("text") or "")) is not None
        ):
            if not (page_numbered_legend_count > 1 and is_short_numbered_figure_caption(legend)):
                return {
                    "score": 0.85,
                    "decision": "matched",
                    "evidence": ["same_page", "distance_clustered", "safe_auto_match"],
                }
        cbb = group.get("cluster_bbox", [0, 0, 0, 0])
        match_score = _score_legend_to_asset_with_orientation(
            legend,
            {"bbox": cbb, "page": resource_page(group) or 0},
            caption_score=caption_score,
            anchor_supported=anchor_supported,
            caption_text_supported=caption_text_supported,
            family_supported=family_supported,
            zone_supported=zone_supported,
            page_width=page_width,
        )
        if num_assets >= 2 and match_score.get("score", 0) > 0:
            match_score = dict(match_score)
            match_score["score"] = min(1.0, match_score["score"] + 0.15)
            match_score.setdefault("evidence", []).append("multi_asset_coherence_bonus")
            if match_score["score"] >= 0.5 and match_score.get("decision") in ("candidate", "ambiguous"):
                match_score["decision"] = "matched"
        return match_score

    if gt == "page_assets":
        if not page_blocks or page_height <= 0:
            return {"score": 0.0, "decision": "rejected", "evidence": ["page_assets_missing_page_context"]}
        safe, gate_evidence = _is_safe_page_assets_group(
            group, legend, page_blocks, page_numbered_legend_count, page_width, page_height
        )
        if not safe:
            return {"score": 0.0, "decision": "rejected", "evidence": ["page_assets_requires_gate"] + gate_evidence}
        basic: dict[str, Any] = {
            "score": 0.72,
            "decision": "matched",
            "evidence": ["same_page", "page_assets_safe_gate"] + gate_evidence,
        }
        if family_supported:
            basic["score"] = min(1.0, basic["score"] + 0.1)
            basic["evidence"].append("family_supported")
        return basic

    if gt == "single_asset":
        return _score_legend_to_asset_with_orientation(
            legend,
            group["media_blocks"][0],
            caption_score=caption_score,
            anchor_supported=anchor_supported,
            caption_text_supported=caption_text_supported,
            family_supported=family_supported,
            zone_supported=zone_supported,
            page_width=page_width,
        )

    cbb = group.get("cluster_bbox", [0, 0, 0, 0])
    match_score = _score_legend_to_asset_with_orientation(
        legend,
        {"bbox": cbb, "page": resource_page(group) or 0},
        caption_score=caption_score,
        anchor_supported=anchor_supported,
        caption_text_supported=caption_text_supported,
        family_supported=family_supported,
        zone_supported=zone_supported,
        page_width=page_width,
    )
    num_assets = len(group.get("media_blocks", []))
    if num_assets > 1 and match_score.get("score", 0) > 0:
        match_score = dict(match_score)
        match_score["score"] = min(1.0, match_score["score"] + 0.15)
        match_score.setdefault("evidence", []).append("multi_asset_coherence_bonus")
        if match_score["score"] >= 0.5 and match_score.get("decision") in ("ambiguous", "candidate"):
            match_score["decision"] = "matched"
        if match_score.get("decision") == "rejected":
            match_score["decision"] = "candidate"
    return match_score


def project_asset_record(asset: dict[str, Any]) -> dict[str, Any]:
    record: dict[str, Any] = {
        "block_id": asset.get("block_id", ""),
        "bbox": asset.get("bbox", [0, 0, 0, 0]),
        "page": resource_page(asset) or 0,
    }
    for key in ("asset_family_hint", "asset_family_confidence", "asset_family_evidence"):
        if key in asset:
            record[key] = asset.get(key)
    return record


def has_protected_figure_ownership(entry: dict[str, Any], *, unresolved_legend_ids: set[str] | None = None) -> bool:
    settlement_type = str(entry.get("settlement_type") or "")
    if settlement_type not in {"same_page", "grouped_approximate", "composite_parent", "scoped_composite_parent"}:
        return False
    matched_assets = entry.get("matched_assets", []) or []
    if not matched_assets:
        return False
    flags = set(entry.get("flags", []) or [])
    if "ordering_violation" in flags or "ownership_ambiguous" in flags:
        return False
    unresolved = unresolved_legend_ids or set()
    if settlement_type == "same_page":
        if len(matched_assets) > 1 and "composite_parent_match" not in flags:
            return False
        if unresolved and str(entry.get("legend_block_id", "")) not in unresolved and len(matched_assets) > 1:
            return False
    return True


def grouped_asset_page_ids(candidate_groups: list[dict[str, Any]]) -> set[tuple[int, str]]:
    return {
        (resource_page(group) or 0, str(bid))
        for group in candidate_groups
        for bid in group.get("asset_block_ids", [])
        if bid is not None
    }


def has_strong_interruption(page: int, structured_blocks: list[dict[str, Any]]) -> bool:
    body_count = sum(
        1 for b in structured_blocks if resource_page(b) == page and b.get("role") == "body_paragraph"
    )
    if body_count >= 3:
        return True
    return any(
        resource_page(b) == page and b.get("role", "") in INTERRUPTION_ROLES for b in structured_blocks
    )


def allow_previous_page_sequential_match(cap: dict[str, Any], asset: dict[str, Any]) -> bool:
    cp = resource_page(cap) or 0
    ap = resource_page(asset) or 0
    if ap != cp - 1:
        return False
    cap_bbox = cap.get("bbox") or [0, 0, 0, 0]
    asset_bbox = asset.get("bbox") or [0, 0, 0, 0]
    if len(cap_bbox) < 4 or len(asset_bbox) < 4:
        return False
    page_width = float(cap.get("page_width") or asset.get("page_width") or 1200.0)
    page_height = float(cap.get("page_height") or asset.get("page_height") or 1600.0)
    cap_top = cap_bbox[1]
    cap_width = cap_bbox[2] - cap_bbox[0]
    asset_bottom = asset_bbox[3]
    asset_width = asset_bbox[2] - asset_bbox[0]
    strong_numbered_caption = extract_figure_number(str(cap.get("text", ""))) is not None
    post_reference_layout = str(cap.get("zone") or "") in {"post_reference_backmatter_zone", "display_zone"}
    starts_page = cap_top <= (page_height * 0.14 if page_height > 0 else 220.0)
    prior_asset_near_bottom = asset_bottom >= page_height * 0.7
    wide_caption = cap_width >= page_width * 0.6
    substantial_asset = asset_width >= page_width * 0.2
    return (
        strong_numbered_caption
        and post_reference_layout
        and starts_page
        and prior_asset_near_bottom
        and wide_caption
        and substantial_asset
    )


def asset_page_id(page: Any, block_id: Any) -> tuple[int, str] | None:
    if block_id in (None, ""):
        return None
    return (int(page or 0), str(block_id))
