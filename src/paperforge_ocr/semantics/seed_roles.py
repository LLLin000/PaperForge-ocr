"""Thin deterministic seed-role assignment and pre-seed structural hygiene.

Maps provider raw labels and deterministic invariants (`display_formula`,
`formula_number`, `table_html`, `media_asset`, `header`/`footer`/`number`,
explicit `Figure N` / `Table N` prefixes, reference headings, adjacent heading
merging, and page-1 cover detection) without frontmatter regex bloat.
"""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

from paperforge_ocr.evidence.blueprint import norm_box
from paperforge_ocr.semantics.structural_cues import (
    RE_BACKMATTER_ANCHOR,
    RE_BODY_VERB_AFTER_FIG,
    RE_BODY_VERB_AFTER_TBL,
    RE_CAPTION_DELIM,
    RE_EDITORIAL_HISTORY,
    RE_FIG_CAP,
    RE_FIG_DESC_OPEN,
    RE_FRONTIERS_FIG,
    RE_FRONTMATTER_META,
    RE_H1_NUM,
    RE_H2_NUM,
    RE_H3_NUM,
    RE_PANEL_LABEL,
    RE_PREPROOF,
    RE_REF_HEAD,
    RE_ROMAN_TBL_CAP,
    RE_TBL_CAP,
    RE_TOP_LEVEL_ANCHOR,
    ROMAN_NUMERAL_TOKEN,
)

__all__ = [
    "RE_BACKMATTER_ANCHOR",
    "RE_BODY_VERB_AFTER_FIG",
    "RE_BODY_VERB_AFTER_TBL",
    "RE_EDITORIAL_HISTORY",
    "RE_FIG_CAP",
    "RE_FRONTMATTER_META",
    "RE_H1_NUM",
    "RE_H2_NUM",
    "RE_H3_NUM",
    "RE_REF_HEAD",
    "RE_TBL_CAP",
    "RE_TOP_LEVEL_ANCHOR",
    "ROMAN_NUMERAL_TOKEN",
    "CANDIDATE_ROLES",
    "RoleAssignment",
    "annotate_cover_page_drop",
    "assign_seed_role",
    "assign_seed_roles",
    "has_figure_prefix",
    "has_nonpreproof_cover_page_one",
    "has_preproof_cover_page_one",
    "has_table_prefix",
    "is_preproof_marker",
    "merge_adjacent_headings",
]

CANDIDATE_ROLES = frozenset(
    {
        "figure_caption_candidate",
        "table_caption_candidate",
        "backmatter_heading_candidate",
        "structured_insert_candidate",
    }
)

_NON_RENDER_ROLES = frozenset(
    {
        "noise",
        "page_header",
        "page_footer",
        "frontmatter_noise",
        "non_body_insert",
        "structured_insert",
        "author_bio_asset",
        "figure_inner_text",
        "formula_number",
        "ocr_raw_error",
        "unknown_structural",
    }
)

_PREPROOF_RE = RE_PREPROOF
_ROMAN_TBL_CAP_RE = RE_ROMAN_TBL_CAP
_ROMAN_TBL_BODY_VERB_RE = RE_BODY_VERB_AFTER_TBL
_PANEL_LABEL_RE = RE_PANEL_LABEL
_FRONTIERS_FIG_RE = RE_FRONTIERS_FIG
_CAPTION_DELIM_RE = RE_CAPTION_DELIM
_REF_HEAD_RE = RE_REF_HEAD
_REF_ITEM_RE = re.compile(
    r"^\s*(?:\[\d+\]\s+\S|\(\d+\)\s+[A-Z]|\d+\.\s+[A-Z][A-Za-z'\-]+|[A-Z][A-Za-z'\-]+(?:\s+[A-Z]{1,3})?,.*\(\d{4}[a-z]?\))"
)
_FIG_DESC_OPEN_RE = RE_FIG_DESC_OPEN
_ROMAN_HEAD_RE = re.compile(r"^\s*[IVXLCDM]{1,4}\.\s+[A-Z]")
_ALPHA_SUB_RE = re.compile(r"^\s*[A-Z]\.\s+[A-Z]")
_HEADING_NUM_DEPTH_RE = re.compile(r"^\s*(\d+(?:\.\d+)*)")

_PAGE1_ARTICLE_TYPES = frozenset(
    {
        "review",
        "review article",
        "research article",
        "original article",
        "case report",
        "brief communication",
        "rapid communication",
    }
)
_EXPLICIT_SUBHEAD_PREFIX_RE = re.compile(
    r"^\s*(?:[\(（]\s*(?:\d+|[A-Za-z]|[一二三四五六七八九十]+)\s*[\)）]|\d+(?:\.\d+)*\.?\s+\S|[A-Za-z]\.\s+\S|[一二三四五六七八九十]+[、.])"
)
_MULTILINE_SPLIT_HEAD_RE = re.compile(
    r"^\s*(?:\d+(?:\.\d+){0,2}\.?\s+\S|[一二三四五六七八九十]+[、.]\s*\S)"
)
_CJK_CHAR_RE = re.compile(r"[\u4e00-\u9fff]")


def _is_cjk_dominant(text: str) -> bool:
    if not text:
        return False
    cjk_cnt = len(_CJK_CHAR_RE.findall(text))
    return cjk_cnt >= max(2, int(len(text) * 0.25))

_CHROME_FOOTER_RE = re.compile(
    r"(https?://|www\.|\bdoi\b|10\.\d{4,9}/|©|copyright|all rights reserved|creative commons|\blicen[cs]e\b"
    r"|downloaded from|correspondence|e-?mail|[a-z0-9._%+\-]+@[a-z0-9.\-]+\.[a-z]{2,}"
    r"|\breceived\b|\baccepted\b|published online|\bvol(?:ume)?\.?\s*\d+|\bissue\b"
    r"|neutral with regard to jurisdictional|jurisdictional claims|institutional affiliations"
    r"|open access article distributed|permission to reproduce)",
    re.I,
)


def _is_long_footer_prose(text: str) -> bool:
    if 80 > len(text):
        return False
    if _CHROME_FOOTER_RE.search(text):
        return False
    alpha = [ch for ch in text if ch.isalpha()]
    if len(alpha) >= 10 and sum(ch.isupper() for ch in alpha) >= 0.8 * len(alpha):
        return False
    return len(text.split()) >= 10 or len(_CJK_CHAR_RE.findall(text)) >= 30



_PAGE1_CALLOUT_HEADS = frozenset(
    {
        "key points",
        "highlights",
        "graphical abstract",
        "authors",
        "author",
        "article info",
        "contents",
        "keywords",
        "key words",
        "summary",
        "in brief",
        "editor's note",
        "editorial note",
    }
)
_EDITORIAL_HISTORY_RE = RE_EDITORIAL_HISTORY
_COVER_MARKERS = (
    "just accepted",
    "accepted manuscript",
    "this is a pdf file of an unedited manuscript",
    "this is a pdf file of a manuscript that has been accepted",
    "manuscript has been accepted",
)


@dataclass
class RoleAssignment:
    """Seed role classification result for a single block."""

    role: str
    confidence: float = 0.5
    evidence: list[str] = field(default_factory=list)


def has_figure_prefix(text: str) -> bool:
    return bool(RE_FIG_CAP.match(text.strip()))


def has_table_prefix(text: str) -> bool:
    s = text.strip()
    return bool(RE_TBL_CAP.match(s) or _ROMAN_TBL_CAP_RE.match(s))


def is_preproof_marker(text: str) -> bool:
    return bool(_PREPROOF_RE.match(text.strip()))


def _is_textual_table(text: str) -> bool:
    if text.strip().lower().startswith("<table"):
        return False
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        return False
    bullets = sum(1 for ln in lines if ln.startswith(("•", "-", "*")) or (ln[0].isdigit() and ". " in ln[:4]))
    return bullets >= 2


def _near_figure_media(block: dict[str, Any], page_blocks: list[dict[str, Any]], max_gap_norm: float = 0.14) -> bool:
    pw = float(block.get("page_width") or 1.0)
    ph = float(block.get("page_height") or 1.0)
    ax0, ay0, ax1, _ = norm_box(block, pw, ph)
    for other in page_blocks:
        if other is block:
            continue
        rl = str(other.get("raw_label") or other.get("block_label") or "").lower()
        if rl not in {"image", "chart", "figure"}:
            continue
        ox0, _, ox1, oy1 = norm_box(other, pw, ph)
        if ax0 < ox1 and ox0 < ax1:
            gap = ay0 - oy1
            if -0.05 <= gap <= max_gap_norm:
                return True
    return False

_FOOTNOTE_ABBREV_MARKER_RE = re.compile(r"^(?:[*†‡§a-d]\s|NOTE\.|[A-Z]{2,6}\s*[=:,]\s)")


def _near_asset_unnumbered_caption(
    block: dict[str, Any], page_blocks: list[dict[str, Any]], pw: float, ph: float
) -> bool:
    text = str(block.get("block_content") or block.get("text") or "").strip()
    if len(text) < 25 or _FOOTNOTE_ABBREV_MARKER_RE.match(text):
        return False
    rx0, ry0, rx1, _ry1 = norm_box(block, pw, ph)
    rw = max(1e-6, rx1 - rx0)
    near_media = False
    table_above = False
    for other in page_blocks:
        if other is block:
            continue
        rl = str(other.get("raw_label") or other.get("block_label") or "").strip().lower()
        ox0, _oy0, ox1, oy1 = norm_box(other, pw, ph)
        ov = max(0.0, min(rx1, ox1) - max(rx0, ox0))
        if ov / max(1e-6, min(rw, ox1 - ox0)) < 0.45:
            continue
        gap = ry0 - oy1
        if not (-0.005 <= gap <= 0.055):
            continue
        if rl in {"chart", "image", "figure"}:
            near_media = True
        if rl == "table" or str(other.get("role") or "") == "table_html":
            table_above = True
    return near_media and not table_above


def _heading_depth(text: str) -> int:
    m = _HEADING_NUM_DEPTH_RE.match(text.strip())
    if not m:
        return 0
    return m.group(1).count(".") + 1


def _heading_role_for_text(text: str) -> str:
    if RE_H3_NUM.match(text):
        return "sub_subsection_heading"
    if RE_H2_NUM.match(text) or _ALPHA_SUB_RE.match(text):
        return "subsection_heading"
    if RE_H1_NUM.match(text) or _ROMAN_HEAD_RE.match(text) or RE_TOP_LEVEL_ANCHOR.match(text):
        return "section_heading"
    return "subsection_heading"


def _non_space_spans(b: dict[str, Any]) -> list[dict[str, Any]]:
    spans = b.get("span_metadata")
    if not isinstance(spans, list):
        return []
    out: list[dict[str, Any]] = []
    for s in spans:
        if not isinstance(s, dict):
            continue
        if "text" in s and not str(s.get("text") or "").strip():
            continue
        if str(s.get("font") or "").lower().startswith("dummy-space"):
            continue
        if s.get("size") is None:
            continue
        out.append(s)
    return out


def _dominant_font_size(b: dict[str, Any]) -> float | None:
    counts: dict[float, int] = {}
    for s in _non_space_spans(b):
        sz = round(float(s["size"]), 2)
        w = max(len(str(s.get("text") or "").strip()), 1)
        counts[sz] = counts.get(sz, 0) + w
    if not counts:
        return None
    return max(counts, key=lambda k: counts[k])


def _dominant_font_name(b: dict[str, Any]) -> str | None:
    counts: dict[str, int] = {}
    for s in _non_space_spans(b):
        fn = str(s.get("font") or "").strip()
        if not fn:
            continue
        w = max(len(str(s.get("text") or "").strip()), 1)
        counts[fn] = counts.get(fn, 0) + w
    if not counts:
        return None
    return max(counts, key=lambda k: counts[k])


def _font_styles_compatible(a: dict[str, Any], b: dict[str, Any]) -> bool:
    sa, sb = _dominant_font_size(a), _dominant_font_size(b)
    if sa is not None and sb is not None and abs(sa - sb) > 0.6:
        return False
    fa, fb = _dominant_font_name(a), _dominant_font_name(b)
    if fa is not None and fb is not None and fa.lower() != fb.lower():
        return False
    return True


def _split_multilevel_paragraph_titles(rows: list[dict[str, Any]]) -> None:
    """Split single `paragraph_title` blocks that contain multiple headings at distinct font sizes."""
    expanded: list[dict[str, Any]] = []
    for row in rows:
        label = str(row.get("raw_label") or row.get("block_label") or "").lower()
        raw_text = str(row.get("text") or row.get("block_content") or "")
        spans = _non_space_spans(row)
        if label != "paragraph_title" or "\n" not in raw_text or len(spans) < 2:
            expanded.append(row)
            continue

        runs: list[list[dict[str, Any]]] = [[spans[0]]]
        cur_size = float(spans[0]["size"])
        for sp in spans[1:]:
            sp_size = float(sp["size"])
            if abs(sp_size - cur_size) > 0.6:
                runs.append([sp])
                cur_size = sp_size
            else:
                runs[-1].append(sp)

        if len(runs) < 2:
            expanded.append(row)
            continue

        lines = [ln.strip() for ln in raw_text.split("\n") if ln.strip()]
        has_span_text = all(bool(str(s.get("text") or "").strip()) for s in spans)
        if len(lines) != len(runs) and not has_span_text:
            expanded.append(row)
            continue

        bbox = row.get("bbox")
        has_bbox = isinstance(bbox, list) and len(bbox) >= 4
        n_runs = len(runs)
        for idx, run in enumerate(runs):
            if len(lines) == n_runs:
                seg_text = lines[idx]
            else:
                seg_text = " ".join(str(s.get("text") or "").strip() for s in run).strip()
            if not seg_text:
                continue
            part = dict(row)
            part["text"] = seg_text
            if "block_content" in part:
                part["block_content"] = seg_text
            part["span_metadata"] = run
            if idx > 0:
                if part.get("id") is not None:
                    part["id"] = f"{part['id']}_sub{idx}"
                if part.get("block_id") is not None:
                    part["block_id"] = f"{part['block_id']}_sub{idx}"
            if has_bbox:
                x0, y0, x1, y1 = bbox[0], bbox[1], bbox[2], bbox[3]
                h = y1 - y0
                part["bbox"] = [
                    x0,
                    y0 + (h * idx) / n_runs,
                    x1,
                    y0 + (h * (idx + 1)) / n_runs,
                ]
            expanded.append(part)
    rows[:] = expanded


def merge_adjacent_headings(rows: list[dict[str, Any]]) -> None:
    """Merge consecutive `paragraph_title` blocks split by OCR line wraps in the same column."""
    _split_multilevel_paragraph_titles(rows)
    for row in rows:
        if str(row.get("raw_label") or row.get("block_label") or "").lower() == "paragraph_title":
            row["text"] = str(row.get("text") or "").replace("\n", " ")

    def _col(b: dict[str, Any]) -> int:
        pw = float(b.get("page_width") or 1.0)
        ph = float(b.get("page_height") or 1.0)
        x0, _, x1, _ = norm_box(b, pw, ph)
        return 0 if (x0 + x1) * 0.5 < 0.5 else 1

    def _case_style(b: dict[str, Any]) -> str:
        t = str(b.get("text") or "")
        if not t:
            return "empty"
        upper = sum(1 for c in t if c.isupper())
        return "upper" if upper / max(len(t), 1) > 0.7 else "mixed"

    def _norm_vgap(a: dict[str, Any], b: dict[str, Any]) -> float:
        pw = float(a.get("page_width") or b.get("page_width") or 1.0)
        ph = float(a.get("page_height") or b.get("page_height") or 1.0)
        _, _, _, ay1 = norm_box(a, pw, ph)
        _, by0, _, _ = norm_box(b, pw, ph)
        return by0 - ay1

    i = 0
    while i < len(rows) - 1:
        cur, nxt = rows[i], rows[i + 1]
        cur_txt = str(cur.get("text") or "").strip()
        nxt_txt = str(nxt.get("text") or "").strip()
        if (
            str(cur.get("raw_label") or cur.get("block_label") or "").lower() == "paragraph_title"
            and str(nxt.get("raw_label") or nxt.get("block_label") or "").lower() == "paragraph_title"
            and cur.get("page") == nxt.get("page")
            and _col(cur) == _col(nxt)
            and -0.005 <= _norm_vgap(cur, nxt) <= 0.022
            and _heading_depth(cur_txt) >= _heading_depth(nxt_txt)
            and not _EXPLICIT_SUBHEAD_PREFIX_RE.match(nxt_txt)
            and cur_txt.lower().rstrip(":") not in (_PAGE1_CALLOUT_HEADS | {"abstract", "summary", "introduction"})
            and not cur_txt.endswith(("?", "？", ".", "!", ":", "："))
            and not nxt_txt.endswith(("?", "？"))
            and _case_style(cur) == _case_style(nxt)
            and _font_styles_compatible(cur, nxt)
        ):
            cur["text"] = f"{str(cur.get('text') or '').strip()} {str(nxt.get('text') or '').strip()}".strip()
            ba, bb = cur.get("bbox"), nxt.get("bbox")
            if isinstance(ba, list) and isinstance(bb, list) and len(ba) >= 4 and len(bb) >= 4:
                cur["bbox"] = [min(ba[0], bb[0]), min(ba[1], bb[1]), max(ba[2], bb[2]), max(ba[3], bb[3])]
            nxt["_merged_into"] = str(cur.get("block_id") or "")
            nxt["text"] = ""
            nxt["raw_label"] = "footer"
            i += 2
        else:
            i += 1


def has_preproof_cover_page_one(rows: list[dict[str, Any]]) -> bool:
    for row in rows:
        if int(row.get("page", 0) or 0) != 1:
            continue
        marker_type = str((row.get("marker_signature") or {}).get("type") or "")
        text = str(row.get("text") or row.get("block_content") or "")
        if marker_type == "preproof_marker" or is_preproof_marker(text):
            return True
    return False


def has_nonpreproof_cover_page_one(rows: list[dict[str, Any]]) -> bool:
    page1_blocks = [r for r in rows if int(r.get("page", 0) or 0) == 1]
    if not page1_blocks:
        return False
    texts_lower = " ".join(str(r.get("text") or "").lower() for r in page1_blocks)
    if not any(m in texts_lower for m in _COVER_MARKERS):
        return False
    for r in page1_blocks:
        role = r.get("seed_role", "")
        if role in {"section_heading", "subsection_heading", "sub_subsection_heading", "abstract_body", "abstract_heading", "authors"}:
            return False
        if role == "body_paragraph" and len(str(r.get("text") or "").split()) >= 20:
            return False
    return True


def annotate_cover_page_drop(rows: list[dict[str, Any]], *, reason: str) -> None:
    for row in rows:
        if int(row.get("page", 0) or 0) <= 1:
            continue
        evidence = row.setdefault("evidence", [])
        label = f"page_1_cover_dropped_upstream:{reason}"
        if label not in evidence:
            evidence.append(label)
        return


def assign_seed_role(
    block: dict[str, Any],
    page_blocks: list[dict[str, Any]] | None = None,
    page_width: float = 0.0,
    page_height: float = 0.0,
) -> RoleAssignment:
    """Assign a clean deterministic seed role based on provider label and invariants."""
    pblocks = page_blocks or [block]
    raw_label = str(block.get("block_label") or block.get("raw_label") or "").strip().lower()
    text = str(block.get("block_content") or block.get("text") or "").strip()
    pw = float(block.get("page_width") or page_width or 1.0)
    ph = float(block.get("page_height") or page_height or 1.0)
    x0, y0, x1, y1 = norm_box(block, pw, ph)
    page_num = int(block.get("page", 1) or 1)

    if block.get("_merged_into"):
        return RoleAssignment("noise", 0.99, ["merged into preceding heading"])

    ocr_status = block.get("_ocr_raw_status")
    if ocr_status in ("missing_text_unrecovered", "missing_text_rejected"):
        return RoleAssignment("ocr_raw_error", 0.99, [f"unrecovered empty text: {block.get('_ocr_raw_error_type', 'unknown')}"])
    if ocr_status is None and raw_label in ("text", "") and not text and (x1 - x0) > 0.02 and (y1 - y0) > 0.008:
        return RoleAssignment("ocr_text_missing", 0.80, [f"empty text region (raw_label={raw_label})"])

    if raw_label == "display_formula":
        return RoleAssignment("display_formula", 0.95, ["display_formula raw_label"])
    if raw_label == "formula_number":
        return RoleAssignment("formula_number", 0.95, ["formula_number raw_label"])
    if text.lower().startswith("<table"):
        return RoleAssignment("table_html", 0.95, ["inline table HTML"])
    if raw_label == "table" and _is_textual_table(text):
        return RoleAssignment("structured_insert_candidate", 0.70, ["bulleted list labeled table"])
    if raw_label in {"image", "chart", "figure", "table"}:
        return RoleAssignment("media_asset", 0.90, [f"media label: {raw_label}"])
    if raw_label == "footer" and _is_long_footer_prose(text):
        return RoleAssignment("body_paragraph", 0.62, ["long footer prose guard"])
    if raw_label in {"header", "header_image", "footer", "footer_image", "number"}:
        return RoleAssignment("noise", 0.90, [f"chrome label: {raw_label}"])
    if raw_label == "aside_text" and x1 <= 0.14 and text and all(ch.isdigit() or ch.isspace() for ch in text):
        return RoleAssignment("noise", 0.92, ["left-margin line numbers (aside_text)"])
    if raw_label == "reference_content":
        return RoleAssignment("reference_item", 0.85, ["reference_content raw_label"])

    if _PREPROOF_RE.match(text) and ((page_num == 1 and len(text) <= 80) or y0 < 0.06):
        return RoleAssignment("frontmatter_noise", 0.95, ["journal pre-proof/accepted cover marker"])

    if (
        page_num == 1
        and len(text) <= 400
        and raw_label in {"", "text", "aside_text", "header", "paragraph_title"}
        and _EDITORIAL_HISTORY_RE.match(text)
    ):
        return RoleAssignment("frontmatter_noise", 0.95, ["page-1 editorial history/journal chrome"])

    if text and _PANEL_LABEL_RE.match(text):
        return RoleAssignment("figure_inner_text", 0.88, [f"panel label: {text}"])

    if _FRONTIERS_FIG_RE.match(text):
        return RoleAssignment("figure_caption", 0.92, ["Frontiers figure title"])

    if has_figure_prefix(text):
        if RE_BODY_VERB_AFTER_FIG.match(text):
            return RoleAssignment("body_paragraph", 0.82, [f"inline figure mention: {text[:50]}"])
        near_media = _near_figure_media(block, pblocks)
        if raw_label == "figure_title" or (near_media and _CAPTION_DELIM_RE.match(text)):
            return RoleAssignment("figure_caption", 0.92, [f"formal figure caption: {text[:50]}"])
        return RoleAssignment("figure_caption_candidate", 0.85, [f"figure caption candidate: {text[:50]}"])

    if has_table_prefix(text):
        if RE_BODY_VERB_AFTER_FIG.match(text) or _ROMAN_TBL_BODY_VERB_RE.match(text):
            return RoleAssignment("body_paragraph", 0.82, [f"inline table mention: {text[:50]}"])
        return RoleAssignment("table_caption", 0.92, [f"table caption prefix: {text[:50]}"])

    if raw_label == "figure_title":
        return RoleAssignment("figure_caption", 0.85, ["figure_title raw_label"])
    if raw_label == "table_title":
        return RoleAssignment("table_caption", 0.85, ["table_title raw_label"])

    if raw_label == "doc_title" and page_num <= 2 and text:
        lower_dt = text.lower().strip().rstrip(":")
        if page_num == 1 and lower_dt in _PAGE1_ARTICLE_TYPES:
            return RoleAssignment("frontmatter_noise", 0.90, [f"page-1 article-type doc_title: {lower_dt}"])
        if len(text) <= 28 and y0 < 0.25:
            my_cjk = _is_cjk_dominant(text)
            for ob in pblocks:
                if ob is block:
                    continue
                if str(ob.get("block_label") or ob.get("raw_label") or "").strip().lower() != "doc_title":
                    continue
                ob_txt = str(ob.get("block_content") or ob.get("text") or "").strip()
                _, ob_y0, _, _ = norm_box(ob, pw, ph)
                if (
                    ob_y0 > y0
                    and len(ob_txt) >= max(25, len(text) * 2)
                    and _is_cjk_dominant(ob_txt) == my_cjk
                ):
                    return RoleAssignment("frontmatter_noise", 0.88, ["short kicker doc_title above primary title"])
        if len(text) > 10:
            return RoleAssignment("paper_title", 0.80, ["doc_title on page 1-2"])

    if raw_label == "abstract":
        return RoleAssignment("abstract_body", 0.85, ["abstract raw_label"])

    if raw_label in {"footnote", "vision_footnote"}:
        if _FIG_DESC_OPEN_RE.match(text) and _near_figure_media(block, pblocks):
            return RoleAssignment("figure_caption", 0.88, ["footnote with figure opening near media"])
        if raw_label == "vision_footnote" and _near_asset_unnumbered_caption(block, pblocks, pw, ph):
            return RoleAssignment(
                "figure_caption_candidate",
                0.72,
                ["near-asset unnumbered vision_footnote -> figure_caption_candidate"],
            )
        return RoleAssignment("footnote", 0.72, [f"{raw_label} raw_label"])

    lower = text.lower().strip().rstrip(":")
    if re.sub(r"\s+", "", lower) == "abstract" and len(text) <= 24:
        return RoleAssignment("abstract_heading", 0.92, ["abstract heading"])
    if _REF_HEAD_RE.match(text):
        return RoleAssignment("reference_heading", 0.90, ["references heading"])

    if raw_label == "paragraph_title":
        if page_num == 1 and lower in _PAGE1_ARTICLE_TYPES:
            return RoleAssignment("frontmatter_noise", 0.85, [f"page-1 article-type label: {lower}"])
        has_doc_title = any(
            str(ob.get("block_label") or ob.get("raw_label") or "").strip().lower() == "doc_title"
            and len(str(ob.get("block_content") or ob.get("text") or "").strip()) > 10
            for ob in pblocks
        )
        if (
            page_num == 1
            and y0 < 0.25
            and not has_doc_title
            and len(text) >= 15
            and lower not in _PAGE1_CALLOUT_HEADS
            and not _heading_depth(text)
            and not RE_TOP_LEVEL_ANCHOR.match(text)
        ):
            return RoleAssignment("paper_title", 0.72, ["page-1 top paragraph_title"])
        return RoleAssignment(_heading_role_for_text(text), 0.78, [f"paragraph_title heading: {text[:50]}"])

    if raw_label == "reference":
        return RoleAssignment("reference_item", 0.70, ["reference raw_label"])

    if page_num >= 3 and _REF_ITEM_RE.match(text):
        if len(pblocks) <= 1:
            return RoleAssignment("reference_item", 0.70, ["reference pattern"])
        ref_signals_on_page = 0
        for ob in pblocks:
            ob_rl = str(ob.get("block_label") or ob.get("raw_label") or "").strip().lower()
            ob_txt = str(ob.get("block_content") or ob.get("text") or "").strip()
            if ob_rl in {"reference", "reference_content"} or _REF_HEAD_RE.match(ob_txt):
                ref_signals_on_page += 1
            elif ob_rl in {"text", "content", ""} and _REF_ITEM_RE.match(ob_txt):
                ref_signals_on_page += 1
        if ref_signals_on_page >= 2:
            return RoleAssignment("reference_item", 0.70, ["reference pattern"])

    if raw_label in {"text", "content", ""}:
        return RoleAssignment("body_paragraph", 0.65, ["default prose block"])

    return RoleAssignment("unknown_structural", 0.40, [f"unmapped raw_label={raw_label}"])


def _reconcile_page_figure_table_contexts(pblocks: list[dict[str, Any]], pw: float, ph: float) -> None:
    """Resolve raw `figure_title` mislabels against adjacent table/figure geometry."""
    tables = [b for b in pblocks if str(b.get("raw_label") or "").lower() == "table" or str(b.get("role") or "") == "table_html"]
    table_nums = [
        b for b in pblocks
        if str(b.get("role") or "") == "table_caption" and len(str(b.get("text") or "").strip()) <= 24
    ]
    media_boxes = [
        b for b in pblocks
        if str(b.get("raw_label") or "").lower() in {"image", "chart", "figure"}
    ]

    for row in pblocks:
        if str(row.get("raw_label") or "").lower() != "figure_title":
            continue
        if str(row.get("role") or "") not in {"figure_caption", "figure_caption_candidate"}:
            continue
        txt = str(row.get("text") or "").strip()
        if has_figure_prefix(txt) or has_table_prefix(txt):
            continue
        rx0, ry0, rx1, ry1 = norm_box(row, pw, ph)
        rw = max(1e-6, rx1 - rx0)

        # Case A: Split Table Caption ("Table 2" followed by unnumbered title row directly above <table>)
        near_tbl_num = any(
            abs(rx0 - norm_box(tb, pw, ph)[0]) <= 0.15
            and -0.005 <= (ry0 - norm_box(tb, pw, ph)[3]) <= 0.030
            for tb in table_nums
        )
        near_tbl_above = False
        matched_tbl: dict[str, Any] | None = None
        for tbl in tables:
            tx0, ty0, tx1, _ = norm_box(tbl, pw, ph)
            h_ov = max(0.0, min(rx1, tx1) - max(rx0, tx0))
            if (h_ov / min(rw, max(1e-6, tx1 - tx0))) >= 0.40 and -0.005 <= (ty0 - ry1) <= 0.035:
                near_tbl_above = True
                matched_tbl = tbl
                break
        is_running_header = ry1 <= 0.11 or (
            ry0 <= 0.08 and len(txt) <= 45 and not has_table_prefix(txt)
        )
        has_explicit_cap_between = False
        if matched_tbl is not None:
            tx0, ty0, tx1, _ = norm_box(matched_tbl, pw, ph)
            for tb in pblocks:
                if tb is row or tb is matched_tbl:
                    continue
                if str(tb.get("role") or "") != "table_caption":
                    continue
                if not has_table_prefix(str(tb.get("text") or "").strip()):
                    continue
                bx0, _by0, bx1, by1 = norm_box(tb, pw, ph)
                ov_tb = max(0.0, min(bx1, tx1) - max(bx0, tx0))
                if ov_tb / max(1e-6, min(bx1 - bx0, tx1 - tx0)) < 0.40:
                    continue
                if by1 >= ry1 - 0.005 and -0.005 <= (ty0 - by1) <= 0.05:
                    has_explicit_cap_between = True
                    break
        if near_tbl_num or (near_tbl_above and not is_running_header and not has_explicit_cap_between):
            row["role"] = "table_caption"
            row["seed_role"] = "table_caption"
            row["role_confidence"] = 0.90
            row["render_default"] = True
            row.setdefault("evidence", []).append("split/table-adjacent raw figure_title -> table_caption")
            continue

        # Case B: Short unnumbered figure_title trapped inside figure media region -> figure_inner_text
        if len(txt) <= 42 and not txt.endswith((".", "。")) and media_boxes:
            rcx, rcy = (rx0 + rx1) * 0.5, (ry0 + ry1) * 0.5
            for mb in media_boxes:
                mx0, my0, mx1, my1 = norm_box(mb, pw, ph)
                if (mx0 - 0.02) <= rcx <= (mx1 + 0.02) and (my0 - 0.01) <= rcy <= (my1 + 0.01):
                    row["role"] = "figure_inner_text"
                    row["seed_role"] = "figure_inner_text"
                    row["role_confidence"] = 0.88
                    row["render_default"] = False
                    row.setdefault("evidence", []).append("short unnumbered figure_title inside media -> figure_inner_text")
                    break


    for row in pblocks:
        if str(row.get("raw_label") or "").lower() != "vision_footnote":
            continue
        if str(row.get("role") or "") not in {"footnote", "figure_caption_candidate"}:
            continue
        if _near_asset_unnumbered_caption(row, pblocks, pw, ph):
            row["role"] = "figure_caption_candidate"
            row["seed_role"] = "figure_caption_candidate"
            row["role_confidence"] = 0.72
            row["render_default"] = True
            row.setdefault("evidence", []).append(
                "near-asset unnumbered vision_footnote -> figure_caption_candidate"
            )
def _split_first_line_spans(
    row: dict[str, Any],
    first_ln: str,
) -> tuple[bool, list[dict[str, Any]], list[dict[str, Any]]]:
    """Detect first-line style transition and partition `span_metadata` into head vs tail spans."""
    spans = _non_space_spans(row)
    if len(spans) < 2:
        return False, [], []
    first_comp = re.sub(r"\s+", "", first_ln)
    if not first_comp:
        return False, [], []

    head_spans: list[dict[str, Any]] = []
    tail_spans: list[dict[str, Any]] = []
    acc = 0
    target_len = len(first_comp)
    for sp in spans:
        sp_txt = re.sub(r"\s+", "", str(sp.get("text") or ""))
        if not sp_txt:
            tail_spans.append(sp)
            continue
        if acc < target_len:
            head_spans.append(sp)
            acc += len(sp_txt)
        else:
            tail_spans.append(sp)
    if not head_spans or not tail_spans:
        return False, [], []

    head_bold = sum(1 for s in head_spans if s.get("is_bold")) / len(head_spans)
    tail_bold = sum(1 for s in tail_spans if s.get("is_bold")) / len(tail_spans)
    if head_bold >= 0.80 and tail_bold <= 0.25:
        return True, head_spans, tail_spans

    head_sizes = sorted(float(s["size"]) for s in head_spans)
    tail_sizes = sorted(float(s["size"]) for s in tail_spans)
    head_med = head_sizes[len(head_sizes) // 2]
    tail_med = tail_sizes[len(tail_sizes) // 2]
    return head_med >= tail_med + 0.6, head_spans, tail_spans


def _split_inline_multiline_heading_prose(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Split raw `text` blocks whose first line is a standalone section heading followed by `\n` prose."""
    out: list[dict[str, Any]] = []
    for row in rows:
        rl = str(row.get("raw_label") or "").lower()
        txt = str(row.get("text") or "").strip()
        if rl == "text" and "\n" in txt and str(row.get("role") or "") == "body_paragraph":
            first_ln, rest = txt.split("\n", 1)
            first_ln = first_ln.strip()
            rest = rest.strip()
            valid_head_shape = (
                4 <= len(first_ln) <= 60
                and len(rest) >= 25
                and not first_ln.endswith((".", "。", "?", "!", ";", "；", ",", "，", ":", "："))
            )
            if valid_head_shape:
                has_spans = len(_non_space_spans(row)) >= 2
                has_trans, head_spans, tail_spans = _split_first_line_spans(row, first_ln)
                l2_transition = has_trans and (
                    first_ln[0].isupper() or first_ln[0].isdigit() or bool(_CJK_CHAR_RE.match(first_ln[0]))
                )
                regex_fallback = (not has_spans) and bool(_MULTILINE_SPLIT_HEAD_RE.match(first_ln))
                if l2_transition or regex_fallback:
                    head_row = dict(row)
                    head_row["text"] = first_ln
                    if "block_content" in head_row:
                        head_row["block_content"] = first_ln
                    if l2_transition and head_spans:
                        head_row["span_metadata"] = head_spans
                    head_role = _heading_role_for_text(first_ln)
                    head_row["role"] = head_role
                    head_row["seed_role"] = head_role
                    head_row["role_confidence"] = 0.86
                    head_row["render_default"] = True
                    head_row.setdefault("evidence", []).append(
                        "split multiline raw text first-line heading (l2_style)"
                        if l2_transition
                        else "split multiline raw text first-line heading (numbered)"
                    )

                    body_row = dict(row)
                    if row.get("block_id") is not None:
                        body_row["block_id"] = f"{row['block_id']}__body2"
                    body_row["text"] = rest
                    if "block_content" in body_row:
                        body_row["block_content"] = rest
                    if l2_transition and tail_spans:
                        body_row["span_metadata"] = tail_spans
                    body_row["role"] = "body_paragraph"
                    body_row["seed_role"] = "body_paragraph"
                    body_row["render_default"] = True
                    body_row.setdefault("evidence", []).append("split multiline raw text trailing prose")
                    out.append(head_row)
                    out.append(body_row)
                    continue
        out.append(row)
    return out


def assign_seed_roles(raw_blocks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Run pre-seed heading merge and deterministic seed-role assignment on raw blocks."""
    rows = [dict(b) for b in raw_blocks]
    merge_adjacent_headings(rows)

    by_page: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_page[int(row.get("page", 1) or 1)].append(row)

    for _pg, pblocks in by_page.items():
        pw = max((float(b.get("page_width") or 0.0) for b in pblocks), default=1.0) or 1.0
        ph = max((float(b.get("page_height") or 0.0) for b in pblocks), default=1.0) or 1.0
        for row in pblocks:
            res = assign_seed_role(row, pblocks, pw, ph)
            row["seed_role"] = res.role
            row["role"] = res.role
            row["role_confidence"] = res.confidence
            row["role_source"] = "seed_roles"
            if res.evidence:
                row["evidence"] = list(row.get("evidence") or []) + res.evidence
            row["render_default"] = res.role not in (_NON_RENDER_ROLES | CANDIDATE_ROLES)
            row["index_default"] = res.role not in (CANDIDATE_ROLES | {"noise", "frontmatter_noise", "table_html", "formula_number", "ocr_raw_error"})
        _reconcile_page_figure_table_contexts(pblocks, pw, ph)

    rows = _split_inline_multiline_heading_prose(rows)

    if has_preproof_cover_page_one(rows):
        annotate_cover_page_drop(rows, reason="preproof_marker")
    elif has_nonpreproof_cover_page_one(rows):
        annotate_cover_page_drop(rows, reason="cover_marker_no_body")

    return rows
