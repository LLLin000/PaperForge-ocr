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

from paperforge_ocr.evidence.blueprint import (
    RE_BODY_VERB_AFTER_FIG,
    RE_FIG_CAP,
    RE_H1_NUM,
    RE_H2_NUM,
    RE_H3_NUM,
    RE_TBL_CAP,
    RE_TOP_LEVEL_ANCHOR,
    norm_box,
)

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

_PREPROOF_RE = re.compile(
    r"^(?:(?:journal\s+)?pre-?proof\b|accepted\s+manuscript\b|just\s+accepted(?:\s+manuscript)?\b)",
    re.I,
)
_ROMAN_TBL_CAP_RE = re.compile(
    r"^\s*(?:[Ss]upplementary\s+)?(?:[Tt]able|TABLE|[Tt][Bb][Ll]\.?|TBL\.?)\s+"
    r"(?:[IVXLCDM]{1,6})(?=\s*[:.\-–—]|\s+[A-Z0-9]|\s*$)"
)
_ROMAN_TBL_BODY_VERB_RE = re.compile(
    r"^\s*(?:[Tt]able|[Tt][Bb][Ll]\.?)\s+[IVXLCDM]{1,6}\s+"
    r"(?:shows?|demonstrates?|illustrates?|presents?|summarizes?|depicts?|reveals?|compares?|indicates?|displays?|lists?|is\s+shown|was\s+used|can\s+be)\b",
    re.I,
)
_PANEL_LABEL_RE = re.compile(r"^\(?[A-Za-z]\)?[\.:]?$")
_FRONTIERS_FIG_RE = re.compile(r"^FIGURE\s+\d+[A-Za-z]?\s*\|\s+.+", re.I)
_CAPTION_DELIM_RE = re.compile(r"^\s*(?:supplementary\s+|extended\s+data\s+)?(?:figure|fig\.?)\s*[sS]?\d+[a-z]?\s*[.:|—–-]", re.I)
_REF_HEAD_RE = re.compile(
    r"^(?:references?(?:\s+and\s+(?:notes?|further\s+reading))?|bibliography|cited\s+references?|works?\s+cited|literature\s+cited|reference\s+list|参考文献)\s*:?\s*$",
    re.I,
)
_REF_ITEM_RE = re.compile(
    r"^\s*(?:\[\d+\]\s+\S|\(\d+\)\s+[A-Z]|\d+\.\s+[A-Z][A-Za-z'\-]+|[A-Z][A-Za-z'\-]+(?:\s+[A-Z]{1,3})?,.*\(\d{4}[a-z]?\))"
)
_FIG_DESC_OPEN_RE = re.compile(r"^(?:this\s+fig(?:ure|\.)?|the\s+fig(?:ure|\.)?|fig(?:ure|\.)?\s*\d+)\b", re.I)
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


def merge_adjacent_headings(rows: list[dict[str, Any]]) -> None:
    """Merge consecutive `paragraph_title` blocks split by OCR line wraps in the same column."""
    for row in rows:
        if str(row.get("raw_label") or "").lower() == "paragraph_title":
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
        if (
            str(cur.get("raw_label") or "").lower() == "paragraph_title"
            and str(nxt.get("raw_label") or "").lower() == "paragraph_title"
            and cur.get("page") == nxt.get("page")
            and _col(cur) == _col(nxt)
            and -0.005 <= _norm_vgap(cur, nxt) <= 0.022
            and _heading_depth(str(cur.get("text") or "")) >= _heading_depth(str(nxt.get("text") or ""))
            and _case_style(cur) == _case_style(nxt)
        ):
            cur["text"] = f"{str(cur.get('text') or '').strip()} {str(nxt.get('text') or '').strip()}".strip()
            ba, bb = cur.get("bbox"), nxt.get("bbox")
            if isinstance(ba, list) and isinstance(bb, list) and len(ba) >= 4 and len(bb) >= 4:
                cur["bbox"] = [min(ba[0], bb[0]), min(ba[1], bb[1]), max(ba[2], bb[2]), max(ba[3], bb[3])]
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
    if raw_label in {"header", "header_image", "footer", "footer_image", "number"}:
        return RoleAssignment("noise", 0.90, [f"chrome label: {raw_label}"])
    if raw_label == "aside_text" and x1 <= 0.14 and text and all(ch.isdigit() or ch.isspace() for ch in text):
        return RoleAssignment("noise", 0.92, ["left-margin line numbers (aside_text)"])
    if raw_label == "reference_content":
        return RoleAssignment("reference_item", 0.85, ["reference_content raw_label"])

    if _PREPROOF_RE.match(text) and ((page_num == 1 and len(text) <= 80) or y0 < 0.06):
        return RoleAssignment("frontmatter_noise", 0.95, ["journal pre-proof/accepted cover marker"])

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

    if raw_label == "doc_title" and page_num <= 2 and len(text) > 10:
        return RoleAssignment("paper_title", 0.80, ["doc_title on page 1-2"])

    if raw_label == "abstract":
        return RoleAssignment("abstract_body", 0.85, ["abstract raw_label"])

    if raw_label in {"footnote", "vision_footnote"}:
        if _FIG_DESC_OPEN_RE.match(text) and _near_figure_media(block, pblocks):
            return RoleAssignment("figure_caption", 0.88, ["footnote with figure opening near media"])
        return RoleAssignment("footnote", 0.72, [f"{raw_label} raw_label"])

    lower = text.lower().strip().rstrip(":")
    if re.sub(r"\s+", "", lower) == "abstract" and len(text) <= 24:
        return RoleAssignment("abstract_heading", 0.92, ["abstract heading"])
    if _REF_HEAD_RE.match(text):
        return RoleAssignment("reference_heading", 0.90, ["references heading"])

    if raw_label == "paragraph_title":
        if page_num == 1 and lower in _PAGE1_ARTICLE_TYPES:
            return RoleAssignment("frontmatter_noise", 0.85, [f"page-1 article-type label: {lower}"])
        if page_num == 1 and y0 < 0.25 and not _heading_depth(text) and not RE_TOP_LEVEL_ANCHOR.match(text):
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

    if has_preproof_cover_page_one(rows):
        annotate_cover_page_drop(rows, reason="preproof_marker")
    elif has_nonpreproof_cover_page_one(rows):
        annotate_cover_page_drop(rows, reason="cover_marker_no_body")

    return rows
