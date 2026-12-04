"""Table number parsing, caption evidence checks, and table-asset match scoring."""

from __future__ import annotations

import re
from typing import Any

from paperforge_ocr.association._helpers import match_role, resource_page

_TABLE_NUM_TOKEN = r"(?:[A-Z]\d+(?:\.\d+)?|\d+(?:\.\d+)?|[IVXLCDM]+)"

_TABLE_PREFIX_PATTERN = re.compile(
    rf"^(?:Table|Supplementary\s+Table|Extended\s+Data\s+Table|表|(?:\ufffc|\ufffd\ufffd))\s*"
    rf"(?:S\.?\s*)?({_TABLE_NUM_TOKEN})\b",
    flags=re.IGNORECASE,
)

_CONTINUATION_PATTERN = re.compile(r"\(cont(?:inued)?\.?\)", re.IGNORECASE)

_TRUNCATED_TABLE_ONLY_PATTERN = re.compile(
    rf"^(?:Table|Supplementary\s+Table|Extended\s+Data\s+Table|表|(?:\ufffc|\ufffd\ufffd))\s*"
    rf"(?:S\.?\s*)?{_TABLE_NUM_TOKEN}\.?"
    rf"(?:\s*\(cont(?:inued)?\.?\))?$",
    re.IGNORECASE,
)


def _roman_to_int(roman: str) -> int | None:
    roman_values = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100, "D": 500, "M": 1000}
    s = roman.strip().upper()
    if not re.fullmatch(r"[IVXLCDM]+", s):
        return None
    total = 0
    prev = 0
    for c in reversed(s):
        val = roman_values.get(c, 0)
        total = total - val if val < prev else total + val
        prev = val
    return total


def _parse_table_number_token(token: str) -> int | None:
    token = token.strip().rstrip(".")
    if re.fullmatch(r"[A-Z]\d+(?:\.\d+)?", token, re.IGNORECASE):
        token = token[1:]
    if re.fullmatch(r"\d+(?:\.\d+)?", token):
        return int(float(token))
    if re.fullmatch(r"[IVXLCDM]+", token, re.IGNORECASE):
        return _roman_to_int(token)
    return None


def extract_table_number(text: str) -> int | None:
    m = _TABLE_PREFIX_PATTERN.search(str(text or ""))
    return _parse_table_number_token(m.group(1)) if m else None


def is_continuation_caption(text: str) -> bool:
    return bool(_CONTINUATION_PATTERN.search(str(text or "")))


def extract_base_table_number(text: str) -> int | None:
    cleaned = _CONTINUATION_PATTERN.sub("", str(text or "")).strip()
    return extract_table_number(cleaned)


def table_has_rotated_content(asset: dict[str, Any]) -> int:
    """Return rotation correction degrees (270) if table spans are vertical, else 0."""
    if not asset:
        return 0
    span = asset.get("span_metadata") or []
    if isinstance(span, dict):
        span = [span]
    if not isinstance(span, list):
        return 0
    for entry in span:
        if not isinstance(entry, dict):
            continue
        d = entry.get("dir")
        if isinstance(d, (list, tuple)) and len(d) == 2 and abs(float(d[1])) > abs(float(d[0])):
            return 270
    return 0


def is_validation_first_table_candidate(block: dict[str, Any]) -> bool:
    role = match_role(block)
    if role in {"table_caption", "table_caption_candidate"}:
        return False
    marker_type = (block.get("marker_signature") or {}).get("type") or "none"
    zone = str(block.get("zone", "") or "")
    style_family = str(block.get("style_family", "") or "")
    raw_label = str(block.get("raw_label", "") or "")
    text = str(block.get("text", "") or "")
    if marker_type == "table_number" and zone == "display_zone" and style_family == "table_caption_like":
        return True
    return (
        raw_label == "figure_title"
        and style_family == "table_caption_like"
        and extract_table_number(text) is not None
    )


def is_insufficient_table_caption_evidence(block: dict[str, Any]) -> bool:
    return bool(_TRUNCATED_TABLE_ONLY_PATTERN.fullmatch(str(block.get("text", "") or "").strip()))


def is_weak_explicit_table_caption(block: dict[str, Any]) -> bool:
    role = match_role(block)
    if role in {"table_caption", "table_caption_candidate"}:
        return is_insufficient_table_caption_evidence(block)
    return is_validation_first_table_candidate(block) and is_insufficient_table_caption_evidence(block)


def _bbox_x_overlap_ratio(a: list[float], b: list[float]) -> float:
    if len(a) < 4 or len(b) < 4:
        return 0.0
    overlap = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    denom = max(1e-6, min(a[2] - a[0], b[2] - b[0]))
    return overlap / denom


def score_table_match(
    caption: dict[str, Any], asset: dict[str, Any], *, is_continuation: bool = False
) -> dict[str, Any]:
    caption_bbox = caption.get("bbox") or caption.get("block_bbox") or [0, 0, 0, 0]
    asset_bbox = asset.get("bbox") or asset.get("block_bbox") or [0, 0, 0, 0]
    score = 0.0
    evidence: list[str] = []
    caption_page = resource_page(caption)
    asset_page = resource_page(asset)
    same_page = caption_page is not None and caption_page == asset_page
    if same_page:
        score += 0.35
        evidence.append("same_page")
    elif asset_page is not None and caption_page is not None and asset_page == caption_page - 1:
        score += 0.2
        evidence.append("previous_page")

    pw = float(caption.get("page_width") or asset.get("page_width") or 1200.0)
    ph = float(caption.get("page_height") or asset.get("page_height") or 1600.0)

    if _bbox_x_overlap_ratio(caption_bbox, asset_bbox) >= 0.5:
        score += 0.25
        evidence.append("x_overlap")
    elif len(caption_bbox) >= 4 and len(asset_bbox) >= 4:
        span = caption.get("span_metadata") or []
        if isinstance(span, dict):
            span = [span]
        is_rotated = any(
            isinstance(entry, dict)
            and isinstance(entry.get("dir"), (list, tuple))
            and len(entry["dir"]) == 2
            and abs(float(entry["dir"][1])) > abs(float(entry["dir"][0]))
            for entry in (span if isinstance(span, list) else ())
        )
        if is_rotated:
            gap = max(0.0, asset_bbox[0] - caption_bbox[2], caption_bbox[0] - asset_bbox[2])
            narrow_w = min(caption_bbox[2] - caption_bbox[0], asset_bbox[2] - asset_bbox[0])
            max_gap = max(80.0, pw * 0.067) if pw > 10.0 else 0.067
            if gap < narrow_w * 0.3 and gap < max_gap:
                score += 0.20
                evidence.append("adjacent_x")
            by1, by2 = caption_bbox[1], caption_bbox[3]
            oy1, oy2 = asset_bbox[1], asset_bbox[3]
            y_overlap = max(0.0, min(by2, oy2) - max(by1, oy1))
            min_span = min(by2 - by1, oy2 - oy1)
            if min_span > 0 and y_overlap / min_span >= 0.3:
                score += 0.15
                evidence.append("y_overlap_with_asset")

    if len(caption_bbox) >= 4 and len(asset_bbox) >= 4:
        if same_page and asset_bbox[1] >= caption_bbox[3]:
            score += 0.25
            evidence.append("asset_below_caption")
        elif asset_page is not None and caption_page is not None and asset_page == caption_page - 1:
            top_thresh = ph * 0.10 if ph > 0 else 160.0
            bot_thresh = ph * 0.56 if ph > 0 else 900.0
            if caption_bbox[1] <= max(160.0 if ph > 10.0 else 0.10, top_thresh):
                score += 0.1
                evidence.append("caption_near_top")
            if asset_bbox[3] >= (bot_thresh if ph <= 10.0 else min(900.0, ph * 0.56)):
                score += 0.1
                evidence.append("asset_near_previous_page_bottom")

    if is_continuation and same_page:
        score += 0.15
        evidence.append("continuation_same_page")

    score = max(0.0, min(1.0, score))
    if is_continuation and score >= 0.6:
        decision = "continuation"
    elif score >= 0.6:
        decision = "matched"
    else:
        decision = "ambiguous"
    return {
        "score": score,
        "matched_asset_id": asset.get("block_id", ""),
        "decision": decision,
        "evidence": evidence,
    }
