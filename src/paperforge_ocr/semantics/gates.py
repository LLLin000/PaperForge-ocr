"""Thin structural gate & abstract span extractor (`ACCEPT`/`HOLD`/`MISSING`).

Preserves `build_document_abstract_span` and a non-destructive `evaluate_structural_gate`
without demoting unverified blocks to `unknown_structural` or depending on host Zotero anchors.
"""

from __future__ import annotations

import re
from typing import Any

from paperforge_ocr.semantics.structural_cues import (
    FRONTMATTER_EXCLUDED_PREFIXES,
    RE_BODY_VERB_AFTER_FIG,
    RE_EDITORIAL_HISTORY,
    RE_FIG_CAP,
    RE_FRONTMATTER_META,
    RE_REF_HEAD,
    RE_TBL_CAP,
)

__all__ = [
    "FRONTMATTER_EXCLUDED_PREFIXES",
    "RE_BODY_VERB_AFTER_FIG",
    "RE_EDITORIAL_HISTORY",
    "RE_FIG_CAP",
    "RE_FRONTMATTER_META",
    "RE_REF_HEAD",
    "RE_TBL_CAP",
    "build_document_abstract_span",
    "evaluate_structural_gate",
]

_HEADING_ROLES = frozenset({"section_heading", "subsection_heading", "sub_subsection_heading"})
_NON_ABSTRACT_ROLES = frozenset(
    {
        "frontmatter_noise",
        "frontmatter_heading",
        "noise",
        "page_header",
        "page_footer",
        "watermark",
        "figure_inner_text",
        "author_bio_asset",
    }
)
_EXCLUDED_FRONTMATTER_SEED_ROLES = frozenset(
    {
        "authors",
        "email",
        "affiliation",
        "doi",
        "correspondence",
        "keywords",
        "highlights",
        "author_contribution",
        "data_availability",
        *_NON_ABSTRACT_ROLES,
    }
)
_EXCLUDED_FRONTMATTER_PREFIXES = FRONTMATTER_EXCLUDED_PREFIXES
_STRUCTURED_ABSTRACT_HEADS = frozenset(
    {
        "background", "objective", "objectives", "methods", "method", "results",
        "conclusions", "conclusion", "purpose", "purposes", "questions/purposes",
        "questions / purposes", "aim", "aims", "context", "importance", "relevance",
        "meaning", "design", "setting", "patients", "participants", "intervention",
        "interventions", "measurements", "main outcome measures", "findings",
        "interpretation", "limitations", "trial registration", "summary",
        "significance", "overview", "rationale", "introduction",
        "目的", "方法", "结果", "结论", "背景",
    }
)
_LEADING_SECTION_PREFIX_RE = re.compile(
    r"^(?:(?:[ivxlcdm]{1,5}|\d+(?:\.\d+){0,3})[\.\):]?\s+|第[一二三四五六七八九十百\d]+[章节部分]\s*)",
    re.I,
)
_INTRO_LIKE_PREFIXES = ("introduction", "前言", "引言", "绪论")
_NON_ABSTRACT_HEADINGS = frozenset(
    {
        "references", "bibliography", "acknowledgements", "acknowledgments",
        "contents", "table of contents", "affiliations", "associated content",
        "materials and methods", "patients and methods", "experimental",
        "experimental section", "discussion", "key issues", "nomenclature",
        "abbreviations", "目录", "材料与方法", "对象与方法", "资料与方法",
        "研究对象", "研究方法", "讨论", "参考文献", "致谢",
    }
)
_ABSTRACT_MAX_PAGE_SPAN = 1
_ABSTRACT_SOFT_CHAR_LIMIT = 4500
_ABSTRACT_HARD_CHAR_LIMIT = 6000


def _duplicate_block_ids(blocks: list[dict[str, Any]]) -> set[str]:
    counts: dict[str, int] = {}
    for block in blocks:
        bid = block.get("block_id")
        if bid is None:
            continue
        k = str(bid)
        counts[k] = counts.get(k, 0) + 1
    return {k for k, c in counts.items() if c > 1}


def _artifact_block_id(block: dict[str, Any], duplicate_ids: set[str]) -> str | int | None:
    bid = block.get("block_id")
    if bid is None:
        return None
    if str(bid) in duplicate_ids:
        return f"p{int(block.get('page', 0) or 0)}:{bid}"
    return bid


def _effective_role(block: dict[str, Any]) -> str:
    return str(block.get("role") or block.get("seed_role") or "")


def _group_abstract_islands(blocks: list[dict[str, Any]], duplicate_ids: set[str]) -> list[list[tuple[int, str | int | None]]]:
    islands: list[list[tuple[int, str | int | None]]] = []
    current: list[tuple[int, str | int | None]] | None = None
    prev_page: int | None = None
    for idx, block in enumerate(blocks):
        if not block.get("render_default", True):
            continue
        if _effective_role(block) != "abstract_body":
            continue
        page = int(block.get("page", 0) or 0)
        if current is None or (prev_page is not None and page - prev_page > 1):
            current = []
            islands.append(current)
        current.append((idx, _artifact_block_id(block, duplicate_ids)))
        prev_page = page
    return islands


def _island_distance(island: list[tuple[int, str | int | None]], boundary_idx: int) -> int:
    lo, hi = island[0][0], island[-1][0]
    if hi < boundary_idx:
        return boundary_idx - hi
    if lo > boundary_idx:
        return lo - boundary_idx
    return 0


def build_document_abstract_span(
    blocks: list[dict[str, Any]],
    context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Locate canonical abstract span and return `ACCEPT` / `HOLD` / `MISSING` gate status."""
    ctx = context or {}
    duplicate_ids = _duplicate_block_ids(blocks)
    support_ids = (
        set(ctx.get("frontmatter_support_zone_ids", set()))
        | set(ctx.get("publisher_sidebar_zone_ids", set()))
        | set(ctx.get("correspondence_zone_ids", set()))
        | set(ctx.get("affiliation_zone_ids", set()))
    )
    main_ids = set(ctx.get("frontmatter_main_zone_ids", set()))
    body_start_id = ctx.get("body_start_block_id")

    heading_index = next(
        (idx for idx, block in enumerate(blocks) if block.get("role") == "abstract_heading"),
        None,
    )
    if heading_index is None:
        heading_index = next(
            (
                idx
                for idx, block in enumerate(blocks)
                if str(block.get("role") or "") not in _HEADING_ROLES
                and (
                    block.get("seed_role") == "abstract_heading"
                    or re.sub(r"\s+", "", str(block.get("text", "")).strip().lower()) == "abstract"
                )
            ),
            None,
        )
    if heading_index is None:
        islands = _group_abstract_islands(blocks, duplicate_ids)
        if len(islands) <= 1:
            return {
                "heading_block_id": None,
                "body_block_ids": [bid for _, bid in islands[0]] if len(islands) == 1 else [],
                "excluded_support_block_ids": [],
                "status": "ACCEPT" if len(islands) == 1 else "MISSING",
                "stop_reason": "single_headingless_island" if len(islands) == 1 else "missing_heading",
                "confidence": 0.75 if len(islands) == 1 else 0.0,
                "island_count": len(islands),
            }
        boundary_idx = (
            next(
                (
                    idx
                    for idx, b in enumerate(blocks)
                    if b.get("block_id") == body_start_id or _artifact_block_id(b, duplicate_ids) == body_start_id
                ),
                None,
            )
            if body_start_id is not None
            else None
        )
        if boundary_idx is not None:
            pre_boundary = [isl for isl in islands if isl[-1][0] < boundary_idx]
            candidates = pre_boundary or islands
            distances = [_island_distance(isl, boundary_idx) for isl in candidates]
            best = min(distances)
            if distances.count(best) == 1:
                chosen = candidates[distances.index(best)]
                return {
                    "heading_block_id": None,
                    "body_block_ids": [bid for _, bid in chosen],
                    "excluded_support_block_ids": [],
                    "status": "ACCEPT",
                    "stop_reason": "headingless_canonical_island",
                    "confidence": 0.8,
                    "island_count": len(islands),
                }
        rejected = [bid for isl in islands for _, bid in isl]
        return {
            "heading_block_id": None,
            "body_block_ids": [],
            "excluded_support_block_ids": [],
            "status": "HOLD",
            "stop_reason": "headingless_ambiguous_islands",
            "confidence": 0.0,
            "island_count": len(islands),
            "rejected_abstract_block_ids": rejected,
        }

    body_ids: list[Any] = []
    excluded: list[Any] = []
    stop_reason = "document_end"
    heading_page = int(blocks[heading_index].get("page", 0) or 0)
    heading_bbox = blocks[heading_index].get("bbox")
    heading_pw = float(blocks[heading_index].get("page_width") or 0.0)
    if not heading_pw:
        heading_pw = max(
            (
                float((b.get("bbox") or [0, 0, 0, 0])[2])
                for b in blocks
                if int(b.get("page", 0) or 0) == heading_page and len(b.get("bbox") or []) >= 4
            ),
            default=0.0,
        )

    leading_body_ids: list[Any] = []
    for block in reversed(blocks[:heading_index]):
        if int(block.get("page", 0) or 0) != heading_page:
            break
        block_id = _artifact_block_id(block, duplicate_ids)
        eff_role = _effective_role(block)
        text = str(block.get("text", "") or "").strip().lower()
        if block_id in support_ids:
            excluded.insert(0, block_id)
            continue
        if not block.get("render_default", True) or eff_role in _NON_ABSTRACT_ROLES:
            break
        if eff_role in {"abstract_body", "body_paragraph"} and text and not any(
            text.startswith(w)
            for w in ("keywords", "key words", "highlights", "palabras clave", "mots clés", "schlagwörter")
        ):
            leading_body_ids.insert(0, block_id)
            continue
        break

    body_ids.extend(leading_body_ids)
    abstract_chars = sum(
        len(str(b.get("text", "") or "").strip())
        for b in blocks[:heading_index]
        if _artifact_block_id(b, duplicate_ids) in set(leading_body_ids)
    )
    accepted_inside = {"abstract_body", "body_paragraph", "section_heading", "subsection_heading"}
    seen_structured_subhead = False
    seen_conclusions = False

    for block in blocks[heading_index + 1 :]:
        block_id = _artifact_block_id(block, duplicate_ids)
        if block_id == body_start_id or block.get("block_id") == body_start_id:
            stop_reason = "body_start"
            break
        block_page = int(block.get("page", 0) or 0)
        if heading_page > 0 and block_page > 0 and block_page > heading_page + _ABSTRACT_MAX_PAGE_SPAN:
            stop_reason = "page_limit"
            break
        raw_text = str(block.get("text", "") or "").strip()
        text = raw_text.lower()
        eff_role = _effective_role(block)
        if eff_role in {"reference_heading", "reference_item"}:
            stop_reason = "reference_zone"
            break
        if body_ids and eff_role in {"figure_caption", "table_caption"}:
            stop_reason = "object_caption"
            break
        if body_ids and text in {"case report", "case presentation", "case description", "clinical case"}:
            stop_reason = "section_heading"
            break
        if (
            not block.get("render_default", True)
            or eff_role in _EXCLUDED_FRONTMATTER_SEED_ROLES
            or text.startswith(_EXCLUDED_FRONTMATTER_PREFIXES)
        ):
            excluded.append(block_id)
            continue
        if eff_role in _HEADING_ROLES:
            stripped_h = _LEADING_SECTION_PREFIX_RE.sub("", text).strip()
            has_prefix = bool(_LEADING_SECTION_PREFIX_RE.match(text))
            is_sub = any(text == h or text.startswith(f"{h}:") or text.startswith(f"{h} ") for h in _STRUCTURED_ABSTRACT_HEADS)
            if stripped_h.startswith(_INTRO_LIKE_PREFIXES):
                stop_reason = "intro_like_heading"
                break
            if stripped_h == "background" and body_ids and (seen_conclusions or (not seen_structured_subhead and abstract_chars >= 500)):
                stop_reason = "intro_like_heading"
                break
            if stripped_h in _NON_ABSTRACT_HEADINGS or text in _NON_ABSTRACT_HEADINGS:
                stop_reason = "section_heading"
                break
            if has_prefix and not is_sub:
                stop_reason = "numbered_section_heading"
                break
            if body_ids and not is_sub and block_id not in main_ids:
                stop_reason = "section_heading"
                break
        if text.startswith(("keywords", "key words", "关键词", "关键字")):
            blk_bbox = block.get("bbox")
            is_left_sidebar = bool(
                heading_page == 1
                and block_page == 1
                and isinstance(heading_bbox, (list, tuple))
                and len(heading_bbox) >= 4
                and isinstance(blk_bbox, (list, tuple))
                and len(blk_bbox) >= 4
                and heading_pw > 0
                and float(blk_bbox[2]) <= float(heading_bbox[0]) - 0.02 * heading_pw
            )
            if not body_ids or is_left_sidebar:
                excluded.append(block_id)
                continue
            stop_reason = "keywords"
            break
        if text.startswith("highlights"):
            stop_reason = "highlights"
            break
        if block_id in support_ids:
            excluded.append(block_id)
            continue
        if any(text.startswith(h) for h in _STRUCTURED_ABSTRACT_HEADS):
            if eff_role in {"section_heading", "subsection_heading", "abstract_body", "body_paragraph"}:
                if body_ids and abstract_chars >= _ABSTRACT_HARD_CHAR_LIMIT:
                    stop_reason = "char_limit"
                    break
                if eff_role in _HEADING_ROLES:
                    seen_structured_subhead = True
                if text.startswith(("conclusion", "结论")):
                    seen_conclusions = True
                body_ids.append(block_id)
                abstract_chars += len(raw_text)
                continue
            stop_reason = "structured_abstract_head"
            break
        if main_ids and block_page == heading_page and block_id not in main_ids:
            continue
        if eff_role in accepted_inside:
            if body_ids and (
                abstract_chars >= _ABSTRACT_HARD_CHAR_LIMIT
                or (abstract_chars >= _ABSTRACT_SOFT_CHAR_LIMIT and eff_role != "abstract_body")
            ):
                stop_reason = "char_limit"
                break
            body_ids.append(block_id)
            abstract_chars += len(raw_text)

    return {
        "heading_block_id": _artifact_block_id(blocks[heading_index], duplicate_ids),
        "body_block_ids": body_ids,
        "excluded_support_block_ids": excluded,
        "status": "ACCEPT" if body_ids else "HOLD",
        "stop_reason": stop_reason,
        "confidence": 0.9 if body_ids else 0.2,
    }


def evaluate_structural_gate(
    blocks: list[dict[str, Any]],
    *,
    abstract_span: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate non-destructive document-level structural gate (`ACCEPT` / `HOLD`)."""
    abs_span = abstract_span if abstract_span is not None else build_document_abstract_span(blocks)
    body_count = sum(1 for b in blocks if b.get("role") in {"body_paragraph", "abstract_body"})
    heading_count = sum(1 for b in blocks if b.get("role") in _HEADING_ROLES)
    unknown_count = sum(1 for b in blocks if b.get("role") == "unknown_structural")

    reasons: list[str] = []
    if body_count == 0 and len(blocks) > 3:
        reasons.append("no_body_blocks")
    if abs_span.get("status") == "HOLD":
        reasons.append(f"abstract_{abs_span.get('stop_reason', 'hold')}")

    status = "HOLD" if "no_body_blocks" in reasons else "ACCEPT"
    return {
        "status": status,
        "reasons": reasons,
        "abstract_span": abs_span,
        "body_count": body_count,
        "heading_count": heading_count,
        "unknown_count": unknown_count,
    }
