"""Table number parsing, caption evidence checks, and table-asset match scoring."""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

from paperforge_ocr.association._helpers import match_role, resource_page
from paperforge_ocr.evidence.blueprint import roman_to_int

_TABLE_NUM_TOKEN = r"(?:[A-Z]\d+(?:\.\d+)?|\d+(?:\.\d+)?|[IVXLCDM]+)"

_TABLE_PREFIX_PATTERN = re.compile(
    rf"^(?:Table|Supplementary\s+Table|Extended\s+Data\s+Table|表|(?:\ufffc|\ufffd\ufffd))\s*"
    rf"(?:(?P<s_prefix>S)\.?\s*)?(?P<token>{_TABLE_NUM_TOKEN})\b",
    flags=re.IGNORECASE,
)

_TABLE_NAMESPACE_RANK: dict[str, int] = {
    "main": 0,
    "supplementary": 1,
    "extended_data": 2,
    "appendix": 3,
}

_CONTINUATION_PATTERN = re.compile(r"\(cont(?:inued)?\.?\)", re.IGNORECASE)

_TRUNCATED_TABLE_ONLY_PATTERN = re.compile(
    rf"^(?:Table|Supplementary\s+Table|Extended\s+Data\s+Table|表|(?:\ufffc|\ufffd\ufffd))\s*"
    rf"(?:S\.?\s*)?{_TABLE_NUM_TOKEN}\.?"
    rf"(?:\s*\(cont(?:inued)?\.?\))?$",
    re.IGNORECASE,
)


def _parse_table_number_token(token: str) -> int | None:
    token = token.strip().rstrip(".")
    if re.fullmatch(r"[A-Z]\d+(?:\.\d+)?", token, re.IGNORECASE):
        token = token[1:]
    if re.fullmatch(r"\d+(?:\.\d+)?", token):
        return int(float(token))
    if re.fullmatch(r"[IVXLCDM]+", token, re.IGNORECASE):
        return roman_to_int(token)
    return None


def extract_table_number(text: str) -> int | None:
    m = _TABLE_PREFIX_PATTERN.search(str(text or ""))
    return _parse_table_number_token(m.group("token")) if m else None


def extract_table_marker(text: str) -> dict[str, Any]:
    """Extract normalized namespace, number, and prefix metadata from a table caption."""
    raw = str(text or "")
    m = _TABLE_PREFIX_PATTERN.search(raw)
    if not m:
        return {
            "namespace": "main",
            "number": None,
            "alpha_prefix": None,
        }
    token = m.group("token") or ""
    s_prefix = bool(m.group("s_prefix"))
    lower = raw.lower()
    alpha_prefix: str | None = None
    alpha_match = re.fullmatch(r"([A-Za-z])\d+(?:\.\d+)?", token)
    if alpha_match:
        letter = alpha_match.group(1).upper()
        if letter == "S":
            s_prefix = True
        else:
            alpha_prefix = letter

    if "extended data" in lower or "extended table" in lower:
        namespace = "extended_data"
    elif s_prefix or "supplementary" in lower or "supporting" in lower or "additional file" in lower:
        namespace = "supplementary"
    elif alpha_prefix:
        namespace = "appendix"
    else:
        namespace = "main"

    return {
        "namespace": namespace,
        "number": _parse_table_number_token(token),
        "alpha_prefix": alpha_prefix,
    }


def extract_table_namespace(text: str) -> str:
    return str(extract_table_marker(text)["namespace"])


def format_table_id(namespace: str, number: int, alpha_prefix: str | None = None) -> str:
    """Format canonical table ID matching the figure ID namespace convention."""
    if namespace == "supplementary":
        return f"table_s{number:03d}"
    if namespace == "extended_data":
        return f"table_ed{number:03d}"
    if namespace == "appendix":
        return f"table_{(alpha_prefix or 'x').lower()}{number:03d}"
    return f"table_{number:03d}"


def table_sort_key(table: Mapping[str, Any]) -> tuple[int, float, int, str]:
    """Deterministic sort key: ``(table_namespace_rank, table_number_or_inf, page, first_block_id)``."""
    marker = extract_table_marker(str(table.get("caption_text") or table.get("caption") or ""))
    ns = str(table.get("table_namespace") or marker["namespace"] or "main")
    ns_rank = _TABLE_NAMESPACE_RANK.get(ns, 4)
    raw_num = table.get("formal_table_number")
    if raw_num is None:
        raw_num = table.get("table_number")
    if raw_num is None:
        raw_num = marker["number"]
    try:
        num_key = float(raw_num) if raw_num is not None else float("inf")
    except (TypeError, ValueError):
        num_key = float("inf")
    page_key = int(table.get("page") or 0)
    first_bid = str(table.get("caption_block_id") or table.get("asset_block_id") or "")
    return (ns_rank, num_key, page_key, first_bid)


def assign_deterministic_table_ids(
    tables: list[dict[str, Any]],
    *,
    sort_tables: bool = True,
) -> list[dict[str, Any]]:
    """Sort tables deterministically and assign unique non-empty ``table_id`` on every entry."""
    if sort_tables:
        tables.sort(key=table_sort_key)

    # Assign canonical IDs to matched tables first so unmatched duplicates never steal table_001..N.
    ordered_for_ids = [t for t in tables if t.get("has_asset")] + [
        t for t in tables if not t.get("has_asset")
    ]
    used_ids: set[str] = set()
    for tbl in ordered_for_ids:
        marker = extract_table_marker(str(tbl.get("caption_text") or tbl.get("caption") or ""))
        ns = str(tbl.get("table_namespace") or marker["namespace"] or "main")
        tbl["table_namespace"] = ns

        raw_num = tbl.get("formal_table_number")
        if raw_num is None:
            raw_num = tbl.get("table_number")
        if raw_num is None:
            raw_num = marker["number"]
        try:
            num_int = int(raw_num) if raw_num is not None else None
        except (TypeError, ValueError):
            num_int = None

        page = int(tbl.get("page") or 0)
        raw_bid = str(tbl.get("caption_block_id") or tbl.get("asset_block_id") or "")
        safe_bid = re.sub(r"[^a-zA-Z0-9_-]+", "-", raw_bid).strip("-") or "unknown"

        if num_int is not None and num_int > 0:
            base_id = format_table_id(ns, num_int, alpha_prefix=marker["alpha_prefix"])
        else:
            base_id = f"table_{ns}_p{page:03d}_b{safe_bid}"

        tid = base_id
        if tid in used_ids:
            if tbl.get("is_continuation") and f"{base_id}_cont" not in used_ids:
                tid = f"{base_id}_cont"
            else:
                tid = f"{base_id}_p{page:03d}_b{safe_bid}"
        seq = 2
        while tid in used_ids:
            tid = f"{base_id}_{seq}"
            seq += 1
        used_ids.add(tid)
        tbl["table_id"] = tid

    if sort_tables:
        tables.sort(key=table_sort_key)
    return tables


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


def asset_is_table_probability(asset: dict[str, Any]) -> float:
    """Best available ML/vector estimate that ``asset`` is a table (0 when absent)."""
    if not isinstance(asset, dict):
        return 0.0
    for key in ("asset_is_table", "_asset_is_table", "p_table", "table_probability", "asset_table_probability"):
        val = asset.get(key)
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            return max(0.0, min(1.0, float(val)))
    if asset.get("asset_family_hint") == "table_like":
        conf = asset.get("asset_family_confidence")
        if isinstance(conf, (int, float)) and not isinstance(conf, bool):
            return max(0.0, min(1.0, float(conf)))
    return 0.0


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
    elif asset_page is not None and caption_page is not None and asset_page == caption_page + 1:
        score += 0.2
        evidence.append("next_page")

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
            gap = float(asset_bbox[1]) - float(caption_bbox[3])
            gap_norm = gap / ph if ph > 10.0 else gap
            if gap_norm > 0.12:
                penalty = min(0.15, round((gap_norm - 0.12) * 0.5, 4))
                score -= penalty
                evidence.append("distant_below_caption")
        elif asset_page is not None and caption_page is not None and asset_page == caption_page - 1:
            top_thresh = ph * 0.10 if ph > 0 else 160.0
            bot_thresh = ph * 0.56 if ph > 0 else 900.0
            if caption_bbox[1] <= max(160.0 if ph > 10.0 else 0.10, top_thresh):
                score += 0.1
                evidence.append("caption_near_top")
            if asset_bbox[3] >= (bot_thresh if ph <= 10.0 else min(900.0, ph * 0.56)):
                score += 0.1
                evidence.append("asset_near_previous_page_bottom")
        elif asset_page is not None and caption_page is not None and asset_page == caption_page + 1:
            norm_cap_bot = float(caption_bbox[3]) / ph if ph > 10.0 else float(caption_bbox[3])
            norm_asset_top = float(asset_bbox[1]) / ph if ph > 10.0 else float(asset_bbox[1])
            if norm_cap_bot >= 0.75:
                score += 0.1
                evidence.append("caption_near_bottom")
            if norm_asset_top <= 0.25:
                score += 0.1
                evidence.append("asset_near_next_page_top")

    if is_continuation and same_page:
        score += 0.15
        evidence.append("continuation_same_page")

    asset_raw = str(asset.get("raw_label", "") or "").strip()
    asset_role = match_role(asset)
    if (
        asset.get("asset_family_hint") == "table_like"
        or asset_raw in {"table", "table_image"}
        or asset_role in {"table_html", "table_asset"}
    ):
        score += 0.15
        evidence.append("table_family")
    p_table = asset_is_table_probability(asset)
    if p_table >= 0.45 and "table_family" not in evidence:
        score += 0.15 * p_table
        evidence.append("ml_table_evidence")
    if asset.get("_has_vector_table") and "table_family" not in evidence:
        score += 0.15
        evidence.append("vector_table_evidence")
    # ponytail: blind geometry fallback only when no ML score exists (non-hybrid);
    # scored assets rely on ml/vector evidence above, never on x-overlap alone.
    if (
        not asset.get("_asset_is_table_scored")
        and "table_family" not in evidence
        and len(caption_bbox) >= 4
        and len(asset_bbox) >= 4
        and _bbox_x_overlap_ratio(caption_bbox, asset_bbox) >= 0.5
        and asset_page is not None
        and caption_page is not None
        and abs(int(asset_page) - int(caption_page)) in {0, 1}
    ):
        score += 0.10
        evidence.append("geometry_table_candidate")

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
