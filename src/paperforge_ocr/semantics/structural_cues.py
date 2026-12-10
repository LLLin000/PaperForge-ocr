"""Canonical structural text cues — single source of truth (pure stdlib).

Formal caption prefixes, heading-numbering hierarchy, and frontmatter /
editorial boilerplate cues formerly duplicated (with drift) across
``evidence.blueprint``, ``semantics.seed_roles``, and ``semantics.gates``.
Every consumer imports (and re-exports) these exact objects so behaviour
cannot drift. This module imports nothing from the host package,
which keeps it safe to import from ``evidence.blueprint`` without cycles.
"""

from __future__ import annotations

import re

__all__ = [
    "FRONTMATTER_EXCLUDED_PREFIXES",
    "ROMAN_NUMERAL_TOKEN",
    "RE_BACKMATTER_ANCHOR",
    "RE_BODY_VERB_AFTER_FIG",
    "RE_BODY_VERB_AFTER_TBL",
    "RE_CAPTION_DELIM",
    "RE_COVER_P1_MARKER",
    "RE_EDITORIAL_HISTORY",
    "RE_FIG_CAP",
    "RE_FIG_DESC_OPEN",
    "RE_FRONTIERS_FIG",
    "RE_FRONTMATTER_META",
    "RE_H1_NUM",
    "RE_H2_NUM",
    "RE_H3_NUM",
    "RE_IN_TEXT_FIG_MENTION",
    "RE_IN_TEXT_TBL_MENTION",
    "RE_LEADING_SEC_NUM",
    "RE_PANEL_LABEL",
    "RE_POST_REF_SECTION_HEAD",
    "RE_PREPROOF",
    "RE_REF_HEAD",
    "RE_REF_HEADING_EXACT",
    "RE_ROMAN_TBL_CAP",
    "RE_TBL_CAP",
    "RE_TOP_LEVEL_ANCHOR",
    "has_figure_prefix",
    "has_formal_table_caption",
    "has_table_prefix",
    "is_body_verb_caption",
    "is_editorial_history_text",
    "is_formal_figure_caption",
    "is_frontmatter_meta_text",
    "is_preproof_marker",
    "is_reference_heading",
    "roman_to_int",
]

ROMAN_NUMERAL_TOKEN = r"(?-i:I{1,3}|IV|VI{0,3}|IX|X{1,3})"

# Caption number: Arabic/alphanumeric (``3``, ``S1``, ``3A``) or an uppercase
# Roman numeral guarded by a formal delimiter so prose like ``Figure in ...``
# never matches. The optional panel letter uses a lookahead so ``Figure 3
# shows ...`` still yields a prefix match (rejected later by the body-verb
# guard) while ``Figure 3A:`` / ``Figs. 2A,`` match as formal captions.
_FIG_NUM = (
    rf"(?:[sS]?\d+[A-Za-z](?=[\s,.\-–—:\)\]]|$)|[sS]?\d+|"
    rf"{ROMAN_NUMERAL_TOKEN}(?=\s*[:.\|—–-]|\s+[A-Z0-9]|\s*$))"
)
_TBL_NUM = _FIG_NUM

RE_FIG_CAP = re.compile(
    rf"^\s*(?:(?:supplementary|extended\s+data)\s+)?(?:fig(?:ure)?s?\.?|图)\s*{_FIG_NUM}",
    re.I,
)
RE_TBL_CAP = re.compile(
    rf"^\s*(?:(?:supplementary|extended\s+data)\s+)?(?:tables?|tbls?\.?|表|附表|续表)\s*{_TBL_NUM}",
    re.I,
)
# Roman-only table caption (kept for backward-compatible private aliases).
RE_ROMAN_TBL_CAP = re.compile(
    rf"^\s*(?:(?:supplementary|extended\s+data)\s+)?(?:tables?|tbls?\.?|表)\s+"
    rf"{ROMAN_NUMERAL_TOKEN}(?=\s*[:.\|—–-]|\s+[A-Z0-9]|\s*$)",
    re.I,
)
_BODY_VERB = (
    r"(?:shows?|demonstrates?|illustrates?|presents?|summari[sz]es?|depicts?|"
    r"reveals?|compares?|indicates?|displays?|lists?|provides?|"
    r"is\s+shown|was\s+used|can\s+be)\b"
)
_CAP_NUM = (
    rf"(?:[sS]?\d+(?:\s*[-–—,]\s*(?:[sS]?\d+)?[A-Za-z]?|[A-Za-z](?:\s*[-–—,]\s*[A-Za-z])*)?|"
    rf"{ROMAN_NUMERAL_TOKEN})"
)
RE_BODY_VERB_AFTER_FIG = re.compile(
    rf"^\s*(?:(?:supplementary|extended\s+data)\s+)?(?:fig(?:ure)?s?\.?|tables?|tbls?\.?|图|表)\s*"
    rf"{_CAP_NUM}(?:\s*\([a-zA-Z0-9,\s\-–]+\))?\s+{_BODY_VERB}",
    re.I,
)
RE_BODY_VERB_AFTER_TBL = RE_BODY_VERB_AFTER_FIG

RE_CAPTION_DELIM = re.compile(
    rf"^\s*(?:supplementary\s+|extended\s+data\s+)?(?:figure|fig\.?|figs\.?)\s*"
    rf"(?:[sS]?\d+[a-z]?|{ROMAN_NUMERAL_TOKEN})\s*[.:|—–-]",
    re.I,
)
RE_FRONTIERS_FIG = re.compile(rf"^FIGURE\s+(?:\d+[A-Za-z]?|{ROMAN_NUMERAL_TOKEN})\s*\|\s+.+", re.I)
RE_PANEL_LABEL = re.compile(
    r"^(?:\(?[A-Za-z]\)?[\.:]?|(?:Fig(?:ure)?\.?)\s*\d+\s*[-–—.]?\s*[A-Za-z])$",
    re.I,
)
RE_FIG_DESC_OPEN = re.compile(
    rf"^(?:this\s+fig(?:ure|\.)?|the\s+fig(?:ure|\.)?|fig(?:ure|\.)?\s*(?:\d+|{ROMAN_NUMERAL_TOKEN}))\b",
    re.I,
)
RE_IN_TEXT_FIG_MENTION = re.compile(
    r"\b(?:fig(?:ure|\.|s\.)?\s*[sS]?(\d{1,2})(?:\s*[a-zA-Z])?|图\s*(\d{1,2}))\b",
    re.I,
)
RE_IN_TEXT_TBL_MENTION = re.compile(
    r"\b(?:tables?|tbl\.?)\s*[sS]?(\d{1,2})\b|表\s*(\d{1,2})",
    re.I,
)

RE_H3_NUM = re.compile(r"^\s*\d+\.\d+\.\d+\.?\s+\S")
RE_H2_NUM = re.compile(r"^\s*(?:\d+\.\d+\.?\s+\S|[A-Z]\.\s+[A-Z])")
RE_H1_NUM = re.compile(
    r"^\s*(?:\d+\.?\s+[A-Za-z\u4e00-\u9fff]|[IVX]{1,4}\.\s+[A-Z]|"
    r"第[一二三四五六七八九十\d]+[章节篇]|[一二三四五六七八九十]+[、.])"
)
RE_TOP_LEVEL_ANCHOR = re.compile(
    r"^\s*(?:introduction|background|materials?\s+and\s+methods?|patients?\s+and\s+methods?|"
    r"methods?|experimental(?:\s+section)?|results?(?:\s+and\s+discussion)?|discussion|"
    r"conclusions?|summary|acknowledg(?:e)?ments?|references|bibliography|"
    r"author\s+contributions?|competing\s+interests?|conflict\s+of\s+interest|"
    r"data\s+availability(?:\s+statement)?|funding|ethics(?:\s+statement)?|"
    r"目录|缩略语|引言|前言|材料与方法|资料与方法|结果|讨论|结论|参考文献)\s*$",
    re.I,
)
RE_BACKMATTER_ANCHOR = re.compile(
    r"^\s*(?:acknowledg(?:e)?ments?|author\s+contributions?|competing\s+interests?|"
    r"conflict\s+of\s+interest|data\s+availability(?:\s+statement)?|funding|"
    r"ethics(?:\s+statement)?|declarations?|appendix(?:\s+[a-z0-9]+)?|"
    r"supplementary(?:\s+(?:material|data|information))?|supporting\s+information|"
    r"致谢|声明|附录)\s*:?\s*$",
    re.I,
)
RE_POST_REF_SECTION_HEAD = re.compile(
    r"^\s*(?:appendix(?:\s+[a-z0-9]+)?|supplementary(?:\s+(?:material|data|information))?|"
    r"supporting\s+information|declarations?)\s*:?\s*$",
    re.I,
)
RE_REF_HEAD = re.compile(
    r"^\s*(?:\d+(?:\.\d+)*\.?\s+)?(?:references?(?:\s+and\s+(?:notes?|further\s+reading))?|"
    r"bibliography|cited\s+references?|works?\s+cited|literature\s+cited|reference\s+list|参考文献)\s*:?\s*$",
    re.I,
)
RE_REF_HEADING_EXACT = RE_REF_HEAD
RE_LEADING_SEC_NUM = re.compile(
    r"^\s*(?:\d+(?:\.\d+){0,3}\.?|[IVX]{1,4}\.|[A-Z]\.|第[一二三四五六七八九十\d]+[章节篇]|[一二三四五六七八九十]+[、.])\s+"
)

RE_PREPROOF = re.compile(
    r"^(?:(?:journal\s+)?pre-?proof\b|accepted\s+manuscript\b|just\s+accepted(?:\s+manuscript)?\b)",
    re.I,
)
RE_COVER_P1_MARKER = re.compile(
    r"(?:pre-?proof|just\s+accepted|accepted\s+manuscript|unedited\s+manuscript|"
    r"manuscript\s+has\s+been\s+accepted|this\s+is\s+a\s+pdf\s+file\s+of\s+an?\s+(?:unedited\s+)?manuscript)",
    re.I,
)
RE_EDITORIAL_HISTORY = re.compile(
    r"^(?:article\s+history\s*:|contents\s+lists\s+available\s+at\b|journal\s+homepage\s*:|"
    r"received\s+(?:\d{1,2}\s+)?[a-z]+\s+\d{4}\b.{0,120}\b(?:revised|accepted|published|available\s+online)\b)",
    re.I | re.S,
)
RE_FRONTMATTER_META = re.compile(
    r"^\s*(?:doi\b|article\s+history\b|received\s+\d|revised\s*:|accepted\s*:|"
    r"available\s+online\b|correspondence\b|corresponding\s+author\b|keywords?\s*:|"
    r"key\s+words\s*:|journal\s+pre-?proof\b|just\s+accepted\b|accepted\s+manuscript\b|"
    r"contents\s+lists\s+available\b|journal\s+homepage\s*:|open\s+access\b|"
    r"关键词\s*[:：]?|关键字\s*[:：]?)",
    re.I,
)
# Canonical excluded-frontmatter prefixes (lowercase, matched via startswith).
FRONTMATTER_EXCLUDED_PREFIXES = (
    "doi", "submitted", "accepted", "published", "open access",
    "distributed under", "corresponding author", "correspondence",
    "academic editor", "subjects", "article history", "received ",
    "available online", "contents lists available",
)


def roman_to_int(roman: str) -> int | None:
    """Convert an uppercase Roman numeral string (I..XXX+) to int, or None if invalid."""
    roman_values = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100, "D": 500, "M": 1000}
    s = (roman or "").strip().upper()
    if not s or not re.fullmatch(r"[IVXLCDM]+", s):
        return None
    total = 0
    prev = 0
    for ch in reversed(s):
        val = roman_values.get(ch, 0)
        total = total - val if val < prev else total + val
        prev = val
    return total if total > 0 else None


def has_figure_prefix(text: str) -> bool:
    return bool(RE_FIG_CAP.match(str(text or "").strip()))


def has_table_prefix(text: str) -> bool:
    return bool(RE_TBL_CAP.match(str(text or "").strip()))


def is_body_verb_caption(text: str) -> bool:
    """True when a caption-like prefix is actually inline prose (``Figure 3 shows ...``)."""
    return bool(RE_BODY_VERB_AFTER_FIG.match(str(text or "").strip()))


def is_formal_figure_caption(text: str) -> bool:
    s = str(text or "").strip()
    return bool(RE_FIG_CAP.match(s)) and not RE_BODY_VERB_AFTER_FIG.match(s)


def has_formal_table_caption(text: str) -> bool:
    s = str(text or "").strip()
    return bool(RE_TBL_CAP.match(s)) and not RE_BODY_VERB_AFTER_FIG.match(s)


def is_reference_heading(text: str) -> bool:
    return bool(RE_REF_HEAD.match(str(text or "").strip()))


def is_preproof_marker(text: str) -> bool:
    return bool(RE_PREPROOF.match(str(text or "").strip()))


def is_editorial_history_text(text: str) -> bool:
    return bool(RE_EDITORIAL_HISTORY.match(str(text or "").strip()))


def is_frontmatter_meta_text(text: str) -> bool:
    return bool(RE_FRONTMATTER_META.match(str(text or "").strip()))
