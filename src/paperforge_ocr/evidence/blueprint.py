"""Layer 0: Document-Wide Deterministic Blueprint & PDF Native Style Authority.

Pure-stdlib / IR / PdfBackend module (zero fitz/pymupdf imports, zero ML/numpy).
Provides:
- PdfNativeHints extraction via PdfDocumentHandle
- PageVectorLayout query helpers
- DocumentBlueprint (IR) & BlueprintAnalysis builder
- 1D Viterbi decode_macro_zones
- detect_split_paragraph_continuations
- infer_authoritative_heading_level
- xy_cut_plus_order (fast 0.11ms/pg primary layout ordering)
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from typing import Any

from paperforge_ocr.ir.geometry import BBox, CoordinateSpace
from paperforge_ocr.ir.layers import (
    DocumentBlueprint,
    PageVectorLayout,
    PdfCharSpan,
    PdfNativeHints,
)
from paperforge_ocr.pdf.backend import (
    PdfDocumentHandle,
    sanitize_native_hints,
    strip_font_subset_prefix,
)

__all__ = [
    "RE_BACKMATTER_ANCHOR",
    "RE_BODY_VERB_AFTER_FIG",
    "RE_BODY_VERB_AFTER_TBL",
    "RE_COVER_P1_MARKER",
    "RE_FIG_CAP",
    "RE_FRONTMATTER_META",
    "RE_H1_NUM",
    "RE_H2_NUM",
    "RE_H3_NUM",
    "RE_POST_REF_SECTION_HEAD",
    "RE_REF_HEAD",
    "RE_TBL_CAP",
    "RE_TOP_LEVEL_ANCHOR",
    "ROMAN_NUMERAL_TOKEN",
    "ROLE_CLASSES",
    "BlueprintAnalysis",
    "build_document_blueprint",
    "count_h_rules_in_box",
    "decode_macro_zones",
    "detect_cover_page_one",
    "detect_split_paragraph_continuations",
    "extract_pdf_native_hints",
    "extract_pdf_style",
    "has_separator_between",
    "infer_authoritative_heading_level",
    "is_layout_chrome_block",
    "norm_box",
    "overlaps_table_band",
    "parse_pdf_native_hints_raw",
    "roman_to_int",
    "xy_cut_plus_order",
]


ROLE_CLASSES = ("body", "heading", "figure_caption", "table_caption", "reference", "other")
_CLASS_TO_IDX = {c: i for i, c in enumerate(ROLE_CLASSES)}

_ROLE_TO_COARSE_CLASS = {
    "body_paragraph": "body",
    "abstract_body": "body",
    "backmatter_body": "body",
    "tail_candidate_body": "body",
    "section_heading": "heading",
    "subsection_heading": "heading",
    "sub_subsection_heading": "heading",
    "abstract_heading": "heading",
    "reference_heading": "heading",
    "backmatter_heading": "heading",
    "backmatter_boundary_heading": "heading",
    "figure_caption": "figure_caption",
    "figure_caption_candidate": "figure_caption",
    "table_caption": "table_caption",
    "table_caption_candidate": "table_caption",
    "reference_item": "reference",
}

_RE_BOLD_FONT_NAME = re.compile(
    r"(?:bold|black|heavy|demi|semi|medi|simhei|heiti|\.b$|-b$|bd$)", re.I
)
_RE_ITALIC_FONT_NAME = re.compile(r"(?:ital|obliq|slant|\.i$|-i$)", re.I)
_RE_DIGITS = re.compile(r"\d+")
_RE_FORMULA_CONNECTOR = re.compile(
    r"^\s*(?:and|or|where|with|for|when|if|then|thus|hence|here|such\s+that|subject\s+to|in\s+which|[,;:=])\s*[,;:]?\s*$",
    re.I,
)
_RE_STAT_OR_VALUE_EXPR = re.compile(
    r"(?:\b[npzr]\s*[=<>≤≥]\s*[#\d]|[±%°]|(?:\b(?:sd|se|ci|iqr|hr|or|rr)\b))",
    re.I,
)

_MACRO_ZONES = ("FRONTMATTER", "ABSTRACT", "BODY", "REFERENCES")
_MACRO_TRANSITION_LOGP = {
    ("FRONTMATTER", "FRONTMATTER"): 0.0,
    ("FRONTMATTER", "ABSTRACT"): -0.4,
    ("FRONTMATTER", "BODY"): -0.8,
    ("FRONTMATTER", "REFERENCES"): -6.0,
    ("ABSTRACT", "FRONTMATTER"): -3.5,
    ("ABSTRACT", "ABSTRACT"): 0.0,
    ("ABSTRACT", "BODY"): -0.3,
    ("ABSTRACT", "REFERENCES"): -5.5,
    ("BODY", "FRONTMATTER"): -7.0,
    ("BODY", "ABSTRACT"): -5.5,
    ("BODY", "BODY"): 0.0,
    ("BODY", "REFERENCES"): -0.6,
    ("REFERENCES", "FRONTMATTER"): -8.0,
    ("REFERENCES", "ABSTRACT"): -8.0,
    ("REFERENCES", "BODY"): -1.2,
    ("REFERENCES", "REFERENCES"): 0.0,
}

_LAYOUT_CHROME_ROLES = frozenset(
    {
        "page_header",
        "page_footer",
        "noise",
        "frontmatter_noise",
        "watermark",
        "formula_number",
        "figure_inner_text",
    }
)
_LAYOUT_CHROME_RAW_LABELS = frozenset(
    {
        "header",
        "header_image",
        "footer",
        "footer_image",
        "number",
    }
)


def parse_pdf_native_hints_raw(
    toc: Sequence[Any] | None,
    named_dests: dict[str, Any] | None,
    xref_placements: dict[int, list[tuple[int, tuple[float, float, float, float], float]]] | None,
    total_pages: int,
) -> PdfNativeHints:
    """Pure-stdlib sanitizer turning raw TOC / named_dests / image placements into PdfNativeHints."""
    return sanitize_native_hints(toc, named_dests, xref_placements, total_pages=total_pages)


def extract_pdf_native_hints(doc_handle: PdfDocumentHandle) -> PdfNativeHints:
    """Extract sanitized PdfNativeHints through an open PdfDocumentHandle."""
    try:
        return doc_handle.extract_native_hints()
    except Exception:
        return PdfNativeHints()


def _norm_heading_match_text(text: str) -> str:
    s = _RE_LEADING_SEC_NUM.sub("", str(text or "").strip())
    s = re.sub(r"[^\w\u4e00-\u9fff]+", " ", s.lower()).strip()
    return s


# ── PageVectorLayout Query Helpers (operating on ir.PageVectorLayout) ─────────


def count_h_rules_in_box(
    layout: PageVectorLayout,
    box: tuple[float, float, float, float] | BBox,
    min_rel_w: float = 0.55,
) -> int:
    x0, y0, x1, y1 = box.to_tuple() if isinstance(box, BBox) else box
    bw = max(1e-4, x1 - x0)
    cnt = 0
    for rule in layout.h_rules:
        ry = rule.bbox.y0
        if y0 - 0.015 <= ry <= y1 + 0.015:
            ov = max(0.0, min(x1, rule.bbox.x1) - max(x0, rule.bbox.x0))
            if ov / bw >= min_rel_w:
                cnt += 1
    return cnt


def overlaps_table_band(
    layout: PageVectorLayout,
    box: tuple[float, float, float, float] | BBox,
    min_iou: float = 0.25,
) -> bool:
    x0, y0, x1, y1 = box.to_tuple() if isinstance(box, BBox) else box
    ba = max(1e-6, (x1 - x0) * (y1 - y0))
    for tb in layout.table_bands:
        ox = max(0.0, min(x1, tb.x1) - max(x0, tb.x0))
        oy = max(0.0, min(y1, tb.y1) - max(y0, tb.y0))
        inter = ox * oy
        if inter <= 0.0:
            continue
        ta = max(1e-6, tb.area)
        if inter / min(ba, ta) >= min_iou:
            return True
    return False


def has_separator_between(
    layout: PageVectorLayout,
    box_a: tuple[float, float, float, float] | BBox,
    box_b: tuple[float, float, float, float] | BBox,
) -> bool:
    ax0, ay0, ax1, ay1 = box_a.to_tuple() if isinstance(box_a, BBox) else box_a
    bx0, by0, bx1, by1 = box_b.to_tuple() if isinstance(box_b, BBox) else box_b
    top_y1 = min(ay1, by1)
    bot_y0 = max(ay0, by0)
    if bot_y0 > top_y1 + 0.004:
        ux0, ux1 = min(ax0, bx0), max(ax1, bx1)
        uw = max(1e-4, ux1 - ux0)
        for rule in layout.h_rules:
            ry = rule.bbox.y0
            if top_y1 <= ry <= bot_y0:
                ov = max(0.0, min(ux1, rule.bbox.x1) - max(ux0, rule.bbox.x0))
                if ov / uw >= 0.55 and rule.bbox.width >= 0.50:
                    return True
    left_x1 = min(ax1, bx1)
    right_x0 = max(ax0, bx0)
    if right_x0 > left_x1 + 0.004:
        uy0, uy1 = min(ay0, by0), max(ay1, by1)
        uh = max(1e-4, uy1 - uy0)
        for rule in layout.v_rules:
            rx = rule.bbox.x0
            if left_x1 <= rx <= right_x0:
                ov = max(0.0, min(uy1, rule.bbox.y1) - max(uy0, rule.bbox.y0))
                if ov / uh >= 0.55 and rule.bbox.height >= 0.35:
                    return True
    return False


# ── Block Adapter Helpers (accepts both IR blocks and dict rows) ─────────────


def _b_get(b: Any, key: str, default: Any = None) -> Any:
    if isinstance(b, Mapping):
        return b.get(key, default)
    return getattr(b, key, default)


def _b_page(b: Any) -> int:
    return int(_b_get(b, "page", 1) or 1)


def _b_id(b: Any) -> str:
    return str(_b_get(b, "block_id", "") or "")


def _b_text(b: Any) -> str:
    return str(_b_get(b, "text", "") or "")


def _b_raw_label(b: Any) -> str:
    return str(_b_get(b, "raw_label", "") or "")


def _b_role(b: Any) -> str:
    val = _b_get(b, "role", "")
    return str(val.value if hasattr(val, "value") else val or "")


def _b_role_candidate(b: Any) -> str:
    val = _b_get(b, "role_candidate", "")
    return str(val.value if hasattr(val, "value") else val or "") or _b_role(b)


def _infer_page_dims(blocks: Sequence[Any]) -> tuple[float, float]:
    max_x, max_y = 0.0, 0.0
    for b in blocks:
        pw = float(_b_get(b, "page_width", 0.0) or 0.0)
        ph = float(_b_get(b, "page_height", 0.0) or 0.0)
        if pw > 1.0 and ph > 1.0:
            return (pw, ph)
        bb = _b_get(b, "bbox") or _b_get(b, "block_bbox")
        if isinstance(bb, BBox):
            if bb.space == CoordinateSpace.PAGE_NORMALIZED:
                return (1.0, 1.0)
            max_x = max(max_x, bb.x1)
            max_y = max(max_y, bb.y1)
        elif isinstance(bb, (list, tuple)) and len(bb) >= 4:
            max_x = max(max_x, float(bb[2]))
            max_y = max(max_y, float(bb[3]))
    if max_x <= 1.0 and max_y <= 1.0 and max_x > 0.0:
        return (1.0, 1.0)
    return (max(1.0, max_x) if max_x > 1.0 else 1200.0, max(1.0, max_y) if max_y > 1.0 else 1600.0)


def norm_box(
    b: Any,
    fallback_pw: float = 0.0,
    fallback_ph: float = 0.0,
) -> tuple[float, float, float, float]:
    bb = _b_get(b, "bbox") or _b_get(b, "block_bbox")
    if isinstance(bb, BBox):
        if bb.space == CoordinateSpace.PAGE_NORMALIZED:
            return bb.clamped(0.0, 0.0, 1.0, 1.0).to_tuple()
        pw = float(_b_get(b, "page_width", 0.0) or fallback_pw or 0.0)
        ph = float(_b_get(b, "page_height", 0.0) or fallback_ph or 0.0)
        if pw > 0.0 and ph > 0.0:
            return bb.normalize(pw, ph).to_tuple()
        return (0.0, 0.0, 0.0, 0.0)

    pw = float(_b_get(b, "page_width", 0.0) or fallback_pw or 0.0)
    ph = float(_b_get(b, "page_height", 0.0) or fallback_ph or 0.0)
    if not (isinstance(bb, (list, tuple)) and len(bb) >= 4 and pw > 0 and ph > 0):
        return (0.0, 0.0, 0.0, 0.0)
    x0 = max(0.0, min(1.0, float(bb[0]) / pw))
    y0 = max(0.0, min(1.0, float(bb[1]) / ph))
    x1 = max(x0, min(1.0, float(bb[2]) / pw))
    y1 = max(y0, min(1.0, float(bb[3]) / ph))
    return (x0, y0, x1, y1)


def extract_pdf_style(
    block: Any,
    spans_override: Sequence[PdfCharSpan] | None = None,
) -> dict[str, Any]:
    """Extract authoritative PDF native typography from PdfCharSpan or span_metadata."""
    sig = _b_get(block, "span_signature")
    sig = sig if isinstance(sig, Mapping) else {}
    meta = spans_override if spans_override is not None else _b_get(block, "span_metadata")

    font_size: float | None = None
    for k in ("font_size_median", "font_size"):
        v = sig.get(k)
        if v is not None:
            try:
                fv = float(v)
                if fv > 0.0:
                    font_size = fv
                    break
            except (TypeError, ValueError):
                pass

    family = str(sig.get("font_family_norm") or "").strip()
    is_bold = bool(sig.get("bold"))
    is_italic = bool(sig.get("italic"))
    is_colored = bool(sig.get("is_colored"))
    rel_override: float | None = None

    if isinstance(meta, Mapping):
        if font_size is None and meta.get("size") is not None:
            try:
                fv = float(meta["size"])
                if fv > 0.0:
                    font_size = fv
            except (TypeError, ValueError):
                pass
        for rk in ("relative_font_size", "font_size_ratio"):
            if meta.get(rk) is not None:
                try:
                    rel_override = float(meta[rk])
                    break
                except (TypeError, ValueError):
                    pass
        if not family:
            family = str(meta.get("font") or meta.get("font_family") or "").strip()
        is_bold = is_bold or bool(meta.get("is_bold") or meta.get("bold"))
        is_italic = is_italic or bool(meta.get("is_italic") or meta.get("italic"))
        if meta.get("color") not in (None, 0):
            is_colored = True
    elif isinstance(meta, (list, tuple)) and meta:
        sizes: list[float] = []
        fams: list[str] = []
        for s in meta:
            if isinstance(s, PdfCharSpan):
                if s.size > 0.0:
                    sizes.append(s.size)
                if s.font:
                    fams.append(s.font)
                is_bold = is_bold or s.is_bold
                is_italic = is_italic or s.is_italic
                if s.color != 0:
                    is_colored = True
            elif isinstance(s, Mapping):
                if s.get("size") is not None:
                    try:
                        fv = float(s["size"])
                        if fv > 0.0:
                            sizes.append(fv)
                    except (TypeError, ValueError):
                        pass
                fn = str(s.get("font") or s.get("font_family") or "").strip()
                if fn:
                    fams.append(fn)
                if s.get("bold") or s.get("is_bold"):
                    is_bold = True
                if s.get("italic") or s.get("is_italic"):
                    is_italic = True
                if s.get("color") not in (None, 0):
                    is_colored = True
        if font_size is None and sizes:
            sizes.sort()
            font_size = sizes[len(sizes) // 2]
        if not family and fams:
            family = Counter(fams).most_common(1)[0][0]

    family = strip_font_subset_prefix(family)
    fam_norm = family.lower()
    if fam_norm:
        if _RE_BOLD_FONT_NAME.search(fam_norm):
            is_bold = True
        if _RE_ITALIC_FONT_NAME.search(fam_norm):
            is_italic = True

    return {
        "font_size": font_size,
        "font_size_bucket": round(font_size * 2.0) / 2.0 if font_size is not None else None,
        "font_family": fam_norm,
        "is_bold": is_bold,
        "is_italic": is_italic,
        "is_colored": is_colored,
        "rel_override": rel_override,
        "has_style": (font_size is not None and font_size > 0.0) or rel_override is not None,
    }

_PHYS_EXCLUDED_RAW_LABELS = frozenset(
    {
        "table", "image", "figure", "chart", "formula", "display_formula",
        "header", "footer", "header_image", "footer_image", "number",
        "reference", "reference_content",
    }
)


def _physical_span_observations(
    raw_spans: Any,
    block_char_len: int,
) -> list[tuple[float, float, str, bool, bool, bool]]:
    """Per-span ``(size, char_weight, family, bold, italic, colored)`` observations.

    Weight is the span's character count; spans without text share the block
    length evenly. Returns ``[]`` when no raw PDF spans are present, which
    routes the caller to the seed-role fallback estimate.
    """
    if isinstance(raw_spans, Mapping):
        spans: list[Any] = [raw_spans]
    elif isinstance(raw_spans, (list, tuple)):
        spans = list(raw_spans)
    else:
        spans = []
    parsed: list[tuple[float, str, bool, bool, bool]] = []
    text_lens: list[int] = []
    for s in spans:
        if isinstance(s, PdfCharSpan):
            size = float(s.size or 0.0)
            fam = s.font or ""
            txt = s.text or ""
            bold, italic, colored = bool(s.is_bold), bool(s.is_italic), int(s.color or 0) != 0
        elif isinstance(s, Mapping):
            size = 0.0
            for k in ("size", "font_size", "fontSize"):
                if s.get(k) is not None:
                    try:
                        size = float(s[k])
                    except (TypeError, ValueError):
                        size = 0.0
                    break
            fam = str(s.get("font") or s.get("font_family") or "")
            txt = str(s.get("text") or "")
            bold = bool(s.get("bold") or s.get("is_bold"))
            italic = bool(s.get("italic") or s.get("is_italic"))
            colored = s.get("color") not in (None, 0)
        else:
            continue
        if size <= 0.0:
            continue
        fam_norm = strip_font_subset_prefix(fam).strip().lower()
        if fam_norm:
            if _RE_BOLD_FONT_NAME.search(fam_norm):
                bold = True
            if _RE_ITALIC_FONT_NAME.search(fam_norm):
                italic = True
        parsed.append((size, fam_norm, bold, italic, colored))
        text_lens.append(len(txt))
    if not parsed:
        return []
    default_w = block_char_len / len(parsed) if not any(text_lens) else 1.0
    return [
        (size, float(tl) if tl > 0 else float(default_w), fam, bold, italic, colored)
        for (size, fam, bold, italic, colored), tl in zip(parsed, text_lens, strict=True)
    ]


@dataclass(frozen=True, slots=True)
class BlueprintAnalysis:
    """Layer-0 blueprint runtime wrapper with query methods and IR conversion."""

    repeating_chrome_keys: frozenset[tuple[int, str]] = frozenset()
    watermark_keys: frozenset[tuple[int, str]] = frozenset()
    non_figure_icon_keys: frozenset[tuple[int, str]] = frozenset()
    formula_connector_keys: frozenset[tuple[int, str]] = frozenset()
    has_body_style: bool = False
    body_font_size: float | None = None
    body_font_family: str = ""
    body_is_bold: bool = False
    body_is_italic: bool = False
    body_is_colored: bool = False
    body_style_source: str = "seed_fallback"
    has_caption_style: bool = False
    caption_font_size: float | None = None
    caption_font_family: str = ""
    caption_style_distinct_from_body: bool = False
    tier_by_sig: dict[tuple[float | None, str], str] = field(default_factory=dict)
    max_heading_fs: float = 0.0
    cluster_by_key: dict[tuple[int, str], tuple[float | None, str, bool, bool, bool]] = field(default_factory=dict)
    cluster_page_spread: dict[tuple[float | None, str, bool, bool, bool], int] = field(default_factory=dict)
    cluster_role_priors: dict[tuple[float | None, str, bool, bool, bool], tuple[int, list[float]]] = field(default_factory=dict)
    fig_mention_pages: dict[int, tuple[int, ...]] = field(default_factory=dict)
    table_mention_pages: dict[int, tuple[int, ...]] = field(default_factory=dict)
    macro_zone_by_key: dict[tuple[int, str], str] = field(default_factory=dict)
    split_continuation_prev: dict[tuple[int, str], tuple[int, str]] = field(default_factory=dict)
    toc_heading_level_by_key: dict[tuple[int, str], str] = field(default_factory=dict)
    toc_is_flat: bool = False
    pdf_fig_anchor_pages: dict[int, int] = field(default_factory=dict)
    pdf_table_anchor_pages: dict[int, int] = field(default_factory=dict)
    pdf_fig_dest_pages: frozenset[int] = frozenset()
    pdf_table_dest_pages: frozenset[int] = frozenset()
    total_pages: int = 1
    ref_start_page: int | None = None
    has_cover_p1: bool = False
    block_order_index_by_key: dict[tuple[int, str], int] = field(default_factory=dict)
    title_index: int | None = None
    first_body_anchor_index: int | None = None
    native_hints: PdfNativeHints = field(default_factory=PdfNativeHints)

    def first_fig_mention_page(self, fig_num: int) -> int | None:
        pgs = self.fig_mention_pages.get(int(fig_num))
        return pgs[0] if pgs else None

    def first_table_mention_page(self, tbl_num: int) -> int | None:
        pgs = self.table_mention_pages.get(int(tbl_num))
        return pgs[0] if pgs else None

    def macro_zone_for(self, block: Any) -> str:
        return self.macro_zone_by_key.get((_b_page(block), _b_id(block)), "BODY")

    def is_before_first_body_section(self, block: Any) -> bool:
        """True when block appears strictly before the first BODY section anchor, regardless of page number."""
        idx = self.block_order_index_by_key.get((_b_page(block), _b_id(block)))
        if idx is None or self.first_body_anchor_index is None:
            return self.macro_zone_for(block) in ("FRONTMATTER", "ABSTRACT")
        return idx < self.first_body_anchor_index

    def is_backmatter_meta_region(self, block: Any) -> bool:
        """True for tail/declaration blocks on or after the references start or on the final document page."""
        pg = _b_page(block)
        if self.ref_start_page is not None and pg >= self.ref_start_page:
            return True
        return self.total_pages >= 2 and pg == self.total_pages

    def matches_body_style(self, block: Any) -> bool:
        if not self.has_body_style or self.body_font_size is None:
            return False
        st = extract_pdf_style(block)
        if not st["has_style"] or st["font_size"] is None:
            return False
        if abs(st["font_size"] - self.body_font_size) > max(0.45, self.body_font_size * 0.05):
            return False
        if self.body_font_family and st["font_family"] and st["font_family"] != self.body_font_family:
            return False
        return st["is_bold"] == self.body_is_bold and st["is_italic"] == self.body_is_italic

    def matches_caption_style(self, block: Any) -> bool:
        if not self.has_caption_style or self.caption_font_size is None:
            return False
        st = extract_pdf_style(block)
        if not st["has_style"] or st["font_size"] is None:
            return False
        if abs(st["font_size"] - self.caption_font_size) > max(0.45, self.caption_font_size * 0.05):
            return False
        if self.caption_font_family and st["font_family"] and st["font_family"] != self.caption_font_family:
            return False
        return True

    def is_body_prose_masquerading_as_caption(self, block: Any) -> bool:
        txt = _b_text(block).strip()
        if not txt:
            return False
        if RE_BODY_VERB_AFTER_FIG.match(txt):
            if not self.has_body_style or self.matches_body_style(block) or not self.matches_caption_style(block):
                return True
        if (
            self.caption_style_distinct_from_body
            and not RE_FIG_CAP.match(txt)
            and not RE_TBL_CAP.match(txt)
            and len(txt) >= 45
            and self.matches_body_style(block)
            and not self.matches_caption_style(block)
        ):
            return True
        return False

    def to_ir(self) -> DocumentBlueprint:
        """Project to frozen L2 IR DocumentBlueprint."""
        priors_ir = {
            f"{cid[0]}|{cid[1]}|{int(cid[2])}{int(cid[3])}{int(cid[4])}": {
                ROLE_CLASSES[i]: float(p) for i, p in enumerate(probs)
            }
            for cid, (_cnt, probs) in self.cluster_role_priors.items()
        }
        page_zone_votes: dict[int, Counter[str]] = defaultdict(Counter)
        for (pg, _bid), zone in self.macro_zone_by_key.items():
            page_zone_votes[pg][zone] += 1
        page_zones = {pg: cnt.most_common(1)[0][0] for pg, cnt in page_zone_votes.items()}

        return DocumentBlueprint(
            total_pages=self.total_pages,
            body_font_size=float(self.body_font_size or 0.0),
            body_font_family=self.body_font_family,
            caption_font_size=float(self.caption_font_size or 0.0),
            caption_style_distinct=self.caption_style_distinct_from_body,
            ref_start_page=self.ref_start_page,
            running_header_keys=self.repeating_chrome_keys,
            running_footer_keys=frozenset(),
            watermark_keys=self.watermark_keys,
            formula_connector_keys=self.formula_connector_keys,
            non_figure_icon_keys=self.non_figure_icon_keys,
            cluster_role_priors=priors_ir,
            page_zones=page_zones,
            native_hints=self.native_hints,
        )


def is_layout_chrome_block(block: Any) -> bool:
    """Return True when block is non-content chrome/noise excluded from layout cuts."""
    role = _b_role(block).lower()
    if role in _LAYOUT_CHROME_ROLES:
        return True
    return _b_raw_label(block).lower() in _LAYOUT_CHROME_RAW_LABELS


def detect_cover_page_one(blocks: Sequence[Any]) -> bool:
    """Detect whether page 1 is a journal cover/pre-proof sheet without body sections."""
    has_marker = False
    for b in blocks:
        if _b_page(b) != 1:
            continue
        role = _b_role(b)
        if role in ("abstract_heading", "abstract_body", "section_heading"):
            return False
        txt = _b_text(b)
        marker_sig = _b_get(b, "marker_signature")
        marker_type = str(marker_sig.get("type") or "") if isinstance(marker_sig, Mapping) else ""
        if marker_type == "preproof_marker" or _RE_COVER_P1_MARKER.search(txt):
            has_marker = True
    return has_marker


def decode_macro_zones(
    blocks: Sequence[Any],
    *,
    chrome_keys: set[tuple[int, str]] | frozenset[tuple[int, str]] = frozenset(),
    total_pages: int = 1,
    ref_start_page: int | None = None,
    has_cover_p1: bool | None = None,
) -> dict[tuple[int, str], str]:
    """1D Viterbi decoder over 4 academic paper macro zones (<0.5 ms)."""
    n_blocks = len(blocks)
    if n_blocks == 0:
        return {}
    n_states = len(_MACRO_ZONES)
    dp = [[-1e9] * n_states for _ in range(n_blocks)]
    back = [[0] * n_states for _ in range(n_blocks)]
    cover_p1 = detect_cover_page_one(blocks) if has_cover_p1 is None else bool(has_cover_p1)

    def _emission(b: Any, idx: int) -> list[float]:
        pg = _b_page(b)
        eff_pg = max(1, pg - 1) if cover_p1 else pg
        bid = _b_id(b)
        role = _b_role(b)
        rc = _b_role_candidate(b)
        rl = _b_raw_label(b).lower()
        txt = _b_text(b).strip()
        e = [0.0, 0.0, 0.0, 0.0]
        if (pg, bid) in chrome_keys or role in ("noise", "page_header", "page_footer"):
            return e
        if rl in ("doc_title",) or role in ("paper_title", "authors", "affiliation", "frontmatter_noise"):
            e[0] += 3.5
        if rl == "abstract" or role in ("abstract_heading", "abstract_body") or rc in ("abstract_heading", "abstract_body"):
            e[1] += 4.0 if eff_pg <= 2 else 0.5
        if re.match(r"^\s*(?:abstract|summary|lay\s+summary|摘要|摘\s*要)\b", txt, re.I) and len(txt) <= 40 and eff_pg <= 2:
            e[1] += 3.5
        is_ref_head = bool(_RE_REF_HEADING_EXACT.match(txt))
        if re.match(r"^\s*(?:1\.?\s+)?(?:introduction|background|引言|前言)\s*$", txt, re.I):
            e[2] += 4.5
        if role in ("section_heading", "subsection_heading", "sub_subsection_heading", "backmatter_heading", "backmatter_boundary_heading") and not is_ref_head:
            e[2] += 2.2
        elif (
            role in ("body_paragraph", "unknown_structural")
            and not is_ref_head
            and len(txt) <= 80
            and not txt.endswith(".")
            and (RE_TOP_LEVEL_ANCHOR.match(txt) or _RE_POST_REF_SECTION_HEAD.match(txt))
        ):
            e[2] += 2.2
        elif role in ("body_paragraph", "backmatter_body") and rl != "reference_content":
            e[2] += 1.2
        if role in ("reference_heading", "reference_item") or rl in ("reference", "reference_content"):
            e[3] += 4.5
        if is_ref_head:
            e[3] += 5.0
        if pg == 1 and idx < min(12, n_blocks):
            e[0] += 0.8
            e[3] -= 3.0
        elif eff_pg >= 3:
            e[0] -= 3.0
            e[1] -= 2.0
        if ref_start_page is not None:
            if pg < ref_start_page:
                e[3] -= 2.0
            elif pg > ref_start_page:
                e[2] -= 0.4
        return e

    em0 = _emission(blocks[0], 0)
    init_bias = [0.6, 0.0, -0.3, -4.0]
    for s in range(n_states):
        dp[0][s] = em0[s] + init_bias[s]

    for t in range(1, n_blocks):
        em = _emission(blocks[t], t)
        prev_dp = dp[t - 1]
        for s in range(n_states):
            zs = _MACRO_ZONES[s]
            best_v = -1e18
            best_p = 0
            for p in range(n_states):
                v = prev_dp[p] + _MACRO_TRANSITION_LOGP[(_MACRO_ZONES[p], zs)]
                if v > best_v:
                    best_v = v
                    best_p = p
            dp[t][s] = best_v + em[s]
            back[t][s] = best_p

    best_last = max(range(n_states), key=lambda s: dp[n_blocks - 1][s])
    states = [0] * n_blocks
    states[n_blocks - 1] = best_last
    for t in range(n_blocks - 2, -1, -1):
        states[t] = back[t + 1][states[t + 1]]

    return {(_b_page(b), _b_id(b)): _MACRO_ZONES[st_i] for b, st_i in zip(blocks, states, strict=True)}


def detect_split_paragraph_continuations(
    blocks: Sequence[Any],
    blueprint: BlueprintAnalysis,
) -> dict[tuple[int, str], tuple[int, str]]:
    """Detect body paragraphs split across page/column breaks or floating objects."""
    cont_map: dict[tuple[int, str], tuple[int, str]] = {}
    last_body: tuple[int, str, Any] | None = None
    _FLOAT_OR_CHROME = frozenset({
        "noise", "page_header", "page_footer", "figure_asset", "media_asset",
        "figure_caption", "figure_caption_candidate", "figure_inner_text",
        "table_html", "table_asset", "table_caption", "table_caption_candidate",
        "table_note", "footnote", "display_formula", "formula_number",
    })
    for b in blocks:
        pg = _b_page(b)
        bid = _b_id(b)
        role = _b_role(b)
        rc = _b_role_candidate(b)
        if (pg, bid) in blueprint.repeating_chrome_keys or role in _FLOAT_OR_CHROME or rc in _FLOAT_OR_CHROME:
            continue
        if role not in ("body_paragraph", "abstract_body") and rc not in ("body_paragraph", "abstract_body"):
            last_body = None
            continue
        txt = _b_text(b).strip()
        if len(txt) < 20:
            last_body = None
            continue
        if last_body is not None:
            prev_pg, prev_bid, prev_b = last_body
            prev_txt = _b_text(prev_b).strip()
            if (
                0 <= (pg - prev_pg) <= 1
                and prev_txt
                and prev_txt[-1] not in '.?!。？！:;"”’)'
                and (txt[0].islower() or prev_txt.endswith("-") or (ord(txt[0]) >= 0x4E00 and not RE_H1_NUM.match(txt)))
                and not RE_FIG_CAP.match(txt)
                and not RE_TBL_CAP.match(txt)
                and (not blueprint.has_body_style or (blueprint.matches_body_style(prev_b) and blueprint.matches_body_style(b)))
            ):
                cont_map[(pg, bid)] = (prev_pg, prev_bid)
        last_body = (pg, bid, b)
    return cont_map


def infer_authoritative_heading_level(
    text: str,
    style: Mapping[str, Any],
    blueprint: BlueprintAnalysis | DocumentBlueprint,
    seed_role: str = "",
) -> str:
    """Resolve H1/H2/H3 by explicit numbering > standard anchors > PDF native style > seed."""
    if RE_H3_NUM.match(text):
        return "sub_subsection_heading"
    if RE_H2_NUM.match(text):
        return "subsection_heading"
    if RE_H1_NUM.match(text) or RE_TOP_LEVEL_ANCHOR.match(text):
        return "section_heading"

    has_body = (
        blueprint.has_body_style
        if isinstance(blueprint, BlueprintAnalysis)
        else blueprint.body_font_size > 0.0
    )
    body_fs = blueprint.body_font_size
    if style.get("has_style") and has_body and body_fs:
        fs_ratio = (
            float(style["rel_override"])
            if style.get("rel_override") is not None
            else (float(style["font_size"]) / body_fs if style.get("font_size") is not None else 1.0)
        )
        if isinstance(blueprint, BlueprintAnalysis):
            matched_tier = blueprint.tier_by_sig.get((style.get("font_size_bucket"), style.get("font_family", "")))
            if matched_tier in ("section_heading", "subsection_heading", "sub_subsection_heading"):
                if matched_tier == "sub_subsection_heading" and fs_ratio >= 1.22:
                    return "section_heading"
                return matched_tier
        if fs_ratio >= 1.18:
            return "section_heading"
        bold_over = bool(style.get("is_bold")) and not (
            blueprint.body_is_bold if isinstance(blueprint, BlueprintAnalysis) else False
        )
        fam_diff = bool(style.get("font_family")) and style.get("font_family") != blueprint.body_font_family
        if fs_ratio >= 1.05 or bold_over or fam_diff:
            return "subsection_heading"
        return "sub_subsection_heading"

    if seed_role in ("section_heading", "subsection_heading", "sub_subsection_heading"):
        return seed_role
    return "subsection_heading"


def build_document_blueprint(
    blocks: Sequence[Any],
    *,
    pdf_hints: PdfNativeHints | None = None,
    doc_handle: PdfDocumentHandle | None = None,
    spans_by_page_block: Mapping[tuple[int, str], Sequence[PdfCharSpan]] | None = None,
) -> BlueprintAnalysis:
    """Compute Layer 0 global document blueprint once per paper (<2 ms, pure stdlib)."""
    if not blocks:
        return BlueprintAnalysis()

    if pdf_hints is None and doc_handle is not None:
        pdf_hints = extract_pdf_native_hints(doc_handle)

    by_page: dict[int, list[int]] = defaultdict(list)
    for idx, b in enumerate(blocks):
        by_page[_b_page(b)].append(idx)
    total_pages = max(by_page.keys(), default=1)
    page_dims = {pg: _infer_page_dims([blocks[i] for i in idxs]) for pg, idxs in by_page.items()}

    # 1. Cross-page repeating chrome
    slot_pages: dict[tuple[Any, ...], set[int]] = defaultdict(set)
    slot_keys: dict[tuple[Any, ...], list[tuple[int, str]]] = defaultdict(list)
    edge_text_pages: dict[tuple[str, str], set[int]] = defaultdict(set)
    edge_text_keys: dict[tuple[str, str], list[tuple[int, str]]] = defaultdict(list)

    for b in blocks:
        pg = _b_page(b)
        bid = _b_id(b)
        txt = _b_text(b).strip()
        rl = _b_raw_label(b).lower()
        if not txt or len(txt) > 120 or rl in ("image", "figure", "chart", "table"):
            continue
        if RE_FIG_CAP.match(txt) or RE_TBL_CAP.match(txt) or RE_TOP_LEVEL_ANCHOR.match(txt):
            continue
        fpw, fph = page_dims[pg]
        x0, y0, x1, y1 = norm_box(b, fpw, fph)
        band = (
            "top"
            if y1 <= 0.13
            else "bottom"
            if y0 >= 0.87
            else "side"
            if (x1 <= 0.12 or x0 >= 0.88 or rl == "aside_text")
            else "chrome_rl"
            if rl in ("header", "footer", "number")
            else ""
        )
        if not band:
            continue
        masked = _RE_DIGITS.sub("#", " ".join(txt.lower().split()))
        if not masked:
            continue
        if _RE_STAT_OR_VALUE_EXPR.search(masked) and rl not in ("header", "footer", "number", "aside_text"):
            continue
        slot = (round(x0 * 20), round(y0 * 20), round(x1 * 20), round(y1 * 20), masked)
        slot_pages[slot].add(pg)
        slot_keys[slot].append((pg, bid))
        if band in ("top", "bottom", "side"):
            ek = (band, masked)
            edge_text_pages[ek].add(pg)
            edge_text_keys[ek].append((pg, bid))

    chrome_keys: set[tuple[int, str]] = set()
    min_repeat = 3 if total_pages >= 4 else 2
    for slot, pgs in slot_pages.items():
        if len(pgs) >= min_repeat:
            chrome_keys.update(slot_keys[slot])
    for ek, pgs in edge_text_pages.items():
        if len(pgs) >= min_repeat:
            chrome_keys.update(edge_text_keys[ek])

    # 1b. Non-figure micro-icons & repeating corner image badges
    icon_keys: set[tuple[int, str]] = set()
    img_badge_pages: dict[tuple[int, int, int, int], set[int]] = defaultdict(set)
    img_badge_keys: dict[tuple[int, int, int, int], list[tuple[int, str]]] = defaultdict(list)
    for b in blocks:
        rl = _b_raw_label(b).lower()
        role = _b_role(b)
        if rl not in ("image", "figure", "chart") and role not in ("figure_asset", "media_asset"):
            continue
        pg = _b_page(b)
        bid = _b_id(b)
        fpw, fph = page_dims[pg]
        x0, y0, x1, y1 = norm_box(b, fpw, fph)
        w, h = max(0.0, x1 - x0), max(0.0, y1 - y0)
        area = w * h
        if area > 0.0 and area < 0.003 and max(w, h) < 0.075:
            icon_keys.add((pg, bid))
            continue
        if area > 0.0 and area < 0.035 and (y1 <= 0.14 or y0 >= 0.86):
            bslot = (round(x0 * 20), round(y0 * 20), round(x1 * 20), round(y1 * 20))
            img_badge_pages[bslot].add(pg)
            img_badge_keys[bslot].append((pg, bid))
    for bslot, pgs in img_badge_pages.items():
        if len(pgs) >= 2:
            icon_keys.update(img_badge_keys[bslot])

    # 1c. L2 Physical vertical/rotated side-margin watermarks (language-agnostic)
    media_boxes_by_pg: dict[int, list[tuple[float, float, float, float]]] = defaultdict(list)
    for b in blocks:
        if _b_raw_label(b).lower() in ("table", "image", "chart", "figure"):
            pg = _b_page(b)
            fpw, fph = page_dims[pg]
            media_boxes_by_pg[pg].append(norm_box(b, fpw, fph))

    watermark_keys: set[tuple[int, str]] = set()
    for b in blocks:
        rl = _b_raw_label(b).lower()
        if rl in ("table", "image", "chart", "figure", "header_image", "footer_image"):
            continue
        pg = _b_page(b)
        bid = _b_id(b)
        fpw, fph = page_dims[pg]
        x0, y0, x1, y1 = norm_box(b, fpw, fph)
        in_outer_margin = (x1 <= 0.14 or x0 >= 0.86) or (
            rl == "aside_text" and (x1 <= 0.16 or x0 >= 0.84)
        )
        if not in_outer_margin:
            continue
        b_area = max(1e-6, (x1 - x0) * (y1 - y0))
        overlaps_media = any(
            (max(0.0, min(x1, mx1) - max(x0, mx0)) * max(0.0, min(y1, my1) - max(y0, my0))) / b_area > 0.25
            for mx0, my0, mx1, my1 in media_boxes_by_pg.get(pg, ())
        )
        if overlaps_media:
            continue

        raw_spans = (
            spans_by_page_block.get((pg, bid))
            if spans_by_page_block is not None
            else None
        ) or b.get("span_metadata")
        oriented_cnt = 0
        vert_cnt = 0
        if isinstance(raw_spans, (list, tuple)):
            for sp in raw_spans:
                if isinstance(sp, PdfCharSpan):
                    d_val = sp.direction
                    wmode = int(sp.wmode or 0)
                elif isinstance(sp, Mapping):
                    d_val = sp.get("dir") if sp.get("dir") is not None else sp.get("direction")
                    wmode = int(sp.get("wmode") or 0)
                else:
                    continue
                if wmode == 1:
                    oriented_cnt += 1
                    vert_cnt += 1
                    continue
                if isinstance(d_val, (list, tuple)) and len(d_val) >= 2:
                    dx, dy = float(d_val[0]), float(d_val[1])
                    oriented_cnt += 1
                    if abs(dy) > 0.70 and abs(dx) < 0.35:
                        vert_cnt += 1
        if oriented_cnt > 0 and (vert_cnt / oriented_cnt) >= 0.60:
            watermark_keys.add((pg, bid))
        elif oriented_cnt == 0 and rl == "aside_text":
            txt = _b_text(b).strip()
            if (x1 <= 0.10 or x0 >= 0.90) and (y1 - y0) > 3.5 * max(1e-4, x1 - x0) and len(txt) >= 25:
                watermark_keys.add((pg, bid))

    # 2. Formula context connectors
    formula_conn: set[tuple[int, str]] = set()
    formula_rls = {"display_formula", "formula", "formula_number"}
    for pg, idxs in by_page.items():
        fpw, fph = page_dims[pg]
        for pos, idx in enumerate(idxs):
            b = blocks[idx]
            rl = _b_raw_label(b).lower()
            txt = _b_text(b).strip()
            if _b_role(b) not in ("unknown_structural", "unknown", "") or rl != "text" or not txt or len(txt) > 30:
                continue
            if not _RE_FORMULA_CONNECTOR.match(txt):
                continue
            _, y0, _, y1 = norm_box(b, fpw, fph)
            near_formula = False
            if pos > 0:
                pb = blocks[idxs[pos - 1]]
                _, _, _, py1 = norm_box(pb, fpw, fph)
                if (_b_raw_label(pb).lower() in formula_rls or _b_role(pb) in ("display_formula", "formula")) and -0.02 <= (y0 - py1) <= 0.06:
                    near_formula = True
            if not near_formula and pos + 1 < len(idxs):
                nb = blocks[idxs[pos + 1]]
                _, ny0, _, _ = norm_box(nb, fpw, fph)
                if (_b_raw_label(nb).lower() in formula_rls or _b_role(nb) in ("display_formula", "formula")) and -0.02 <= (ny0 - y1) <= 0.06:
                    near_formula = True
            if near_formula:
                formula_conn.add((pg, _b_id(b)))

    # 3. Document Typography Graph — L2 physical-first body style.
    # Primary estimate: character-length-weighted PDF span statistics over
    # interior prose blocks, completely independent of seed_role (breaking
    # the seed_roles -> blueprint circularity). The seed-role median below
    # is retained ONLY as a fallback when no span metadata exists at all.
    body_sizes: list[float] = []
    body_fams: Counter[str] = Counter()
    body_bold_cnt = body_italic_cnt = body_color_cnt = body_total = 0
    phys_bin_weight: dict[float, float] = {}
    phys_bin_sizes: dict[float, list[tuple[float, float]]] = defaultdict(list)
    phys_bin_fams: dict[float, Counter[str]] = defaultdict(Counter)
    phys_bin_bold: dict[float, float] = defaultdict(float)
    phys_bin_italic: dict[float, float] = defaultdict(float)
    phys_bin_colored: dict[float, float] = defaultdict(float)
    cap_sizes: list[float] = []
    cap_fams: Counter[str] = Counter()
    ref_start_page: int | None = None
    styles_cache = [
        extract_pdf_style(
            b,
            spans_override=(
                spans_by_page_block.get((_b_page(b), _b_id(b)))
                if spans_by_page_block
                else None
            ),
        )
        for b in blocks
    ]

    for b, st in zip(blocks, styles_cache, strict=True):
        role = _b_role(b)
        txt = _b_text(b).strip()
        pg = _b_page(b)
        bid = _b_id(b)
        if role == "reference_heading" or (role == "reference_item" and pg >= max(2, total_pages // 2)):
            if ref_start_page is None or pg < ref_start_page:
                ref_start_page = pg
        if (
            len(txt) >= 60
            and (pg, bid) not in chrome_keys
            and (pg, bid) not in watermark_keys
            and _b_raw_label(b).lower() not in _PHYS_EXCLUDED_RAW_LABELS
        ):
            _, py0, _, py1 = norm_box(b, *page_dims[pg])
            if 0.08 <= py0 and py1 <= 0.92:
                raw_spans = spans_by_page_block.get((pg, bid)) if spans_by_page_block else None
                if raw_spans is None:
                    raw_spans = _b_get(b, "span_metadata")
                for sz, wgt, fam, bld, itl, col in _physical_span_observations(raw_spans, len(txt)):
                    bucket = round(sz * 2.0) / 2.0
                    phys_bin_weight[bucket] = phys_bin_weight.get(bucket, 0.0) + wgt
                    phys_bin_sizes[bucket].append((sz, wgt))
                    if fam:
                        phys_bin_fams[bucket][fam] += wgt  # type: ignore[assignment]
                    phys_bin_bold[bucket] += wgt * int(bld)
                    phys_bin_italic[bucket] += wgt * int(itl)
                    phys_bin_colored[bucket] += wgt * int(col)
        if not st["has_style"]:
            continue
        if role == "body_paragraph" and len(txt) >= 60:
            body_total += 1
            if st["font_size"] is not None:
                body_sizes.append(st["font_size"])
            if st["font_family"]:
                body_fams[st["font_family"]] += 1
            body_bold_cnt += int(st["is_bold"])
            body_italic_cnt += int(st["is_italic"])
            body_color_cnt += int(st["is_colored"])
        elif (
            role in ("figure_caption", "table_caption")
            and (RE_FIG_CAP.match(txt) or RE_TBL_CAP.match(txt))
            and not RE_BODY_VERB_AFTER_FIG.match(txt)
            and len(txt) >= 25
        ):
            if st["font_size"] is not None:
                cap_sizes.append(st["font_size"])
            if st["font_family"]:
                cap_fams[st["font_family"]] += 1

    body_sizes.sort()
    if phys_bin_weight:
        # Character-weighted mode (0.5pt bins), weighted median inside it.
        dom_bucket = max(phys_bin_weight.items(), key=lambda kv: kv[1])[0]
        dom_total = phys_bin_weight[dom_bucket]
        body_fs: float | None = None
        cum = 0.0
        for sz, wgt in sorted(phys_bin_sizes[dom_bucket]):
            cum += wgt
            body_fs = sz
            if cum >= dom_total / 2.0:
                break
        fam_weights = phys_bin_fams.get(dom_bucket)
        body_fam = max(fam_weights.items(), key=lambda kv: kv[1])[0] if fam_weights else ""
        body_is_bold = dom_total > 0 and (phys_bin_bold[dom_bucket] / dom_total) >= 0.6
        body_is_italic = dom_total > 0 and (phys_bin_italic[dom_bucket] / dom_total) >= 0.6
        body_is_colored = dom_total > 0 and (phys_bin_colored[dom_bucket] / dom_total) >= 0.6
        body_style_source = "pdf_physical_spans"
    else:
        body_fs = body_sizes[len(body_sizes) // 2] if body_sizes else None
        body_fam = body_fams.most_common(1)[0][0] if body_fams else ""
        body_is_bold = body_total > 0 and (body_bold_cnt / body_total) >= 0.6
        body_is_italic = body_total > 0 and (body_italic_cnt / body_total) >= 0.6
        body_is_colored = body_total > 0 and (body_color_cnt / body_total) >= 0.6
        body_style_source = "seed_fallback"

    cap_sizes.sort()
    cap_fs = cap_sizes[len(cap_sizes) // 2] if cap_sizes else None
    cap_fam = cap_fams.most_common(1)[0][0] if cap_fams else ""
    cap_distinct = bool(
        body_fs is not None
        and cap_fs is not None
        and (abs(cap_fs - body_fs) >= 0.45 or (cap_fam and body_fam and cap_fam != body_fam))
    )

    heading_style_votes: dict[tuple[float | None, str], Counter[str]] = defaultdict(Counter)
    max_heading_fs = body_fs or 0.0
    cluster_by_key: dict[tuple[int, str], tuple[float | None, str, bool, bool, bool]] = {}
    cluster_pages: dict[tuple[float | None, str, bool, bool, bool], set[int]] = defaultdict(set)
    cluster_class_counts: dict[tuple[float | None, str, bool, bool, bool], list[int]] = defaultdict(
        lambda: [0] * len(ROLE_CLASSES)
    )

    for b, st in zip(blocks, styles_cache, strict=True):
        pg = _b_page(b)
        bid = _b_id(b)
        role = _b_role(b)
        if not st["has_style"]:
            continue
        cid = (
            st["font_size_bucket"],
            st["font_family"],
            st["is_bold"] and not body_is_bold,
            st["is_italic"] and not body_is_italic,
            st["is_colored"] and not body_is_colored,
        )
        cluster_by_key[(pg, bid)] = cid
        cluster_pages[cid].add(pg)
        if role in ("section_heading", "subsection_heading", "sub_subsection_heading"):
            heading_style_votes[(st["font_size_bucket"], st["font_family"])][role] += 1
            if st["font_size_bucket"] is not None:
                max_heading_fs = max(max_heading_fs, st["font_size_bucket"])
        if role not in ("unknown_structural", "unknown", "") and (pg, bid) not in chrome_keys:
            coarse = _ROLE_TO_COARSE_CLASS.get(role, "other")
            cluster_class_counts[cid][_CLASS_TO_IDX[coarse]] += 1

    tier_by_sig = {sig: votes.most_common(1)[0][0] for sig, votes in heading_style_votes.items()}
    cluster_page_spread = {cid: len(pgs) for cid, pgs in cluster_pages.items()}
    cluster_role_priors: dict[tuple[float | None, str, bool, bool, bool], tuple[int, list[float]]] = {}
    for cid, cnts in cluster_class_counts.items():
        tot = sum(cnts)
        if tot > 0:
            denom = float(tot + len(ROLE_CLASSES))
            cluster_role_priors[cid] = (tot, [(c + 1.0) / denom for c in cnts])

    # 4. In-text citation anchors
    fig_mentions_raw: dict[int, set[int]] = defaultdict(set)
    tbl_mentions_raw: dict[int, set[int]] = defaultdict(set)
    for b in blocks:
        role = _b_role(b)
        rl = _b_raw_label(b).lower()
        if role in ("figure_caption", "table_caption", "reference_item", "noise", "page_header", "page_footer"):
            continue
        if rl in ("image", "figure", "chart", "table", "header", "footer", "number", "reference", "reference_content"):
            continue
        txt = _b_text(b).strip()
        if len(txt) < 25:
            continue
        pg = _b_page(b)
        if ref_start_page is not None and pg > ref_start_page and role not in ("body_paragraph", "backmatter_body"):
            continue
        is_cap_start = bool(
            (RE_FIG_CAP.match(txt) or RE_TBL_CAP.match(txt)) and not RE_BODY_VERB_AFTER_FIG.match(txt)
        )
        scan_txt = txt[24:] if is_cap_start else txt
        for m in _RE_IN_TEXT_FIG_MENTION.finditer(scan_txt):
            num_s = m.group(1) or m.group(2)
            if num_s and num_s.isdigit():
                n = int(num_s)
                if 1 <= n <= 40:
                    fig_mentions_raw[n].add(pg)
        for m in _RE_IN_TEXT_TBL_MENTION.finditer(scan_txt):
            num_s = m.group(1) or m.group(2)
            if num_s and num_s.isdigit():
                n = int(num_s)
                if 1 <= n <= 30:
                    tbl_mentions_raw[n].add(pg)

    fig_mention_pages = {n: tuple(sorted(pgs)) for n, pgs in fig_mentions_raw.items()}
    table_mention_pages = {n: tuple(sorted(pgs)) for n, pgs in tbl_mentions_raw.items()}

    # 5. Merge sanitized PDF Native Hints
    toc_heading_level_by_key: dict[tuple[int, str], str] = {}
    toc_is_flat = False
    pdf_fig_anchor_pages: dict[int, int] = {}
    pdf_table_anchor_pages: dict[int, int] = {}
    pdf_fig_dest_pages: frozenset[int] = frozenset()
    pdf_table_dest_pages: frozenset[int] = frozenset()

    if pdf_hints is not None:
        toc_is_flat = bool(pdf_hints.toc_is_flat)
        pdf_fig_anchor_pages = dict(pdf_hints.fig_anchor_pages)
        pdf_table_anchor_pages = dict(pdf_hints.table_anchor_pages)
        pdf_fig_dest_pages = pdf_hints.fig_dest_pages
        pdf_table_dest_pages = pdf_hints.table_dest_pages
        if ref_start_page is None and pdf_hints.ref_anchor_page is not None:
            ref_start_page = pdf_hints.ref_anchor_page

        if pdf_hints.repeating_small_xref_boxes:
            fig_cap_boxes_by_pg: dict[int, list[tuple[float, float, float, float]]] = defaultdict(list)
            for b in blocks:
                txt_c = _b_text(b).strip()
                if txt_c and RE_FIG_CAP.match(txt_c) and not RE_BODY_VERB_AFTER_FIG.match(txt_c):
                    cpg = _b_page(b)
                    fig_cap_boxes_by_pg[cpg].append(norm_box(b, *page_dims[cpg]))
            for b in blocks:
                rl = _b_raw_label(b).lower()
                role = _b_role(b)
                if rl not in ("image", "figure", "chart") and role not in ("figure_asset", "media_asset"):
                    continue
                pg = _b_page(b)
                rep_boxes = pdf_hints.repeating_small_xref_boxes.get(pg)
                if not rep_boxes:
                    continue
                fpw, fph = page_dims[pg]
                bx0, by0, bx1, by1 = norm_box(b, fpw, fph)
                b_area = max(0.0, (bx1 - bx0) * (by1 - by0))
                in_margin = by1 <= 0.16 or by0 >= 0.84 or bx1 <= 0.12 or bx0 >= 0.88
                if b_area >= 0.06 or not in_margin:
                    continue
                near_fig_cap = any(
                    max(0.0, max(bx0, cx0) - min(bx1, cx1)) <= 0.08
                    and max(0.0, max(by0, cy0) - min(by1, cy1)) <= 0.08
                    for cx0, cy0, cx1, cy1 in fig_cap_boxes_by_pg.get(pg, ())
                )
                if near_fig_cap:
                    continue
                for rbox in rep_boxes:
                    rx0, ry0, rx1, ry1 = rbox.to_tuple() if isinstance(rbox, BBox) else rbox
                    ox = max(0.0, min(bx1, rx1) - max(bx0, rx0))
                    oy = max(0.0, min(by1, ry1) - max(by0, ry0))
                    inter = ox * oy
                    if inter <= 0.0:
                        continue
                    r_area = max(1e-6, (rx1 - rx0) * (ry1 - ry0))
                    union = max(1e-6, b_area + r_area - inter)
                    if (inter / union) >= 0.45 or (inter / max(1e-6, b_area)) >= 0.75:
                        icon_keys.add((pg, _b_id(b)))
                        break

        if pdf_hints.toc_entries:
            _LVL_TO_ROLE = {
                1: "section_heading",
                2: "subsection_heading",
                3: "sub_subsection_heading",
            }
            for eff_lvl, toc_title, toc_pg in pdf_hints.toc_entries:
                norm_toc = _norm_heading_match_text(toc_title)
                if len(norm_toc) < 2:
                    continue
                chosen_key: tuple[int, str] | None = None
                for offset_idx, cand_pg in enumerate((toc_pg, toc_pg + 1, toc_pg - 1)):
                    if cand_pg not in by_page:
                        continue
                    min_sim = 0.90 if offset_idx == 0 else 1.0
                    hits: list[tuple[float, tuple[int, str]]] = []
                    for idx in by_page[cand_pg]:
                        b = blocks[idx]
                        bid = _b_id(b)
                        if (cand_pg, bid) in chrome_keys or (cand_pg, bid) in toc_heading_level_by_key:
                            continue
                        rl = _b_raw_label(b).lower()
                        if rl in ("image", "figure", "chart", "table", "header", "footer", "number", "reference", "reference_content"):
                            continue
                        txt = _b_text(b).strip()
                        if not txt or len(txt) > 140 or (len(txt) > 65 and txt.endswith(".")):
                            continue
                        if RE_FIG_CAP.match(txt) or RE_TBL_CAP.match(txt):
                            continue
                        norm_blk = _norm_heading_match_text(txt)
                        if not norm_blk:
                            continue
                        if norm_blk == norm_toc:
                            sim = 1.0
                        elif min_sim < 1.0 and len(norm_toc) >= 6 and abs(len(norm_blk) - len(norm_toc)) <= max(4, int(len(norm_toc) * 0.2)):
                            sim = SequenceMatcher(None, norm_toc, norm_blk).ratio()
                        else:
                            sim = 0.0
                        if sim >= min_sim:
                            hits.append((sim, (cand_pg, bid)))
                    if len(hits) == 1:
                        chosen_key = hits[0][1]
                        break
                    if len(hits) >= 2:
                        hits.sort(key=lambda t: t[0], reverse=True)
                        if hits[0][0] >= 0.98 and hits[0][0] - hits[1][0] >= 0.05:
                            chosen_key = hits[0][1]
                        break
                if chosen_key is not None:
                    toc_heading_level_by_key[chosen_key] = _LVL_TO_ROLE.get(eff_lvl, "subsection_heading")

    has_cover_p1 = detect_cover_page_one(blocks)
    macro_zone_by_key = decode_macro_zones(
        blocks,
        chrome_keys=chrome_keys,
        total_pages=total_pages,
        ref_start_page=ref_start_page,
        has_cover_p1=has_cover_p1,
    )

    block_order_index_by_key: dict[tuple[int, str], int] = {}
    title_index: int | None = None
    first_body_anchor_index: int | None = None
    for idx, blk in enumerate(blocks):
        k = (_b_page(blk), _b_id(blk))
        if k not in block_order_index_by_key:
            block_order_index_by_key[k] = idx
        rl = _b_raw_label(blk).lower()
        role_s = _b_role(blk)
        txt_s = _b_text(blk).strip()
        if title_index is None and (rl == "doc_title" or role_s == "paper_title"):
            title_index = idx
        if first_body_anchor_index is None and k not in chrome_keys:
            is_intro = bool(re.match(r"^\s*(?:1\.?\s+)?(?:introduction|background|引言|前言)\s*$", txt_s, re.I))
            is_num_h1 = bool(RE_H1_NUM.match(txt_s)) and len(txt_s) <= 100
            is_body_h = role_s in ("section_heading", "subsection_heading") and RE_TOP_LEVEL_ANCHOR.match(txt_s)
            if (is_intro or is_num_h1 or is_body_h) and not (title_index is not None and idx <= title_index):
                first_body_anchor_index = idx
    if first_body_anchor_index is None:
        for idx, blk in enumerate(blocks):
            k = (_b_page(blk), _b_id(blk))
            if macro_zone_by_key.get(k) == "BODY" and k not in chrome_keys:
                first_body_anchor_index = idx
                break

    prelim = BlueprintAnalysis(
        repeating_chrome_keys=frozenset(chrome_keys),
        watermark_keys=frozenset(watermark_keys),
        non_figure_icon_keys=frozenset(icon_keys),
        formula_connector_keys=frozenset(formula_conn),
        has_body_style=body_fs is not None and body_fs > 0,
        body_font_size=body_fs,
        body_font_family=body_fam,
        body_is_bold=body_is_bold,
        body_is_italic=body_is_italic,
        body_is_colored=body_is_colored,
        body_style_source=body_style_source,
        has_caption_style=cap_fs is not None and cap_fs > 0,
        caption_font_size=cap_fs,
        caption_font_family=cap_fam,
        caption_style_distinct_from_body=cap_distinct,
        tier_by_sig=tier_by_sig,
        max_heading_fs=max_heading_fs,
        cluster_by_key=cluster_by_key,
        cluster_page_spread=cluster_page_spread,
        cluster_role_priors=cluster_role_priors,
        fig_mention_pages=fig_mention_pages,
        table_mention_pages=table_mention_pages,
        macro_zone_by_key=macro_zone_by_key,
        toc_heading_level_by_key=toc_heading_level_by_key,
        toc_is_flat=toc_is_flat,
        pdf_fig_anchor_pages=pdf_fig_anchor_pages,
        pdf_table_anchor_pages=pdf_table_anchor_pages,
        pdf_fig_dest_pages=pdf_fig_dest_pages,
        pdf_table_dest_pages=pdf_table_dest_pages,
        total_pages=total_pages,
        ref_start_page=ref_start_page,
        has_cover_p1=has_cover_p1,
        block_order_index_by_key=block_order_index_by_key,
        title_index=title_index,
        first_body_anchor_index=first_body_anchor_index,
        native_hints=pdf_hints or PdfNativeHints(),
    )
    cont = detect_split_paragraph_continuations(blocks, prelim)
    object.__setattr__(prelim, "split_continuation_prev", cont)
    return prelim


def xy_cut_plus_order(
    blocks: Sequence[Any],
    page_width: float = 1.0,
    page_height: float = 1.0,
    *,
    vlayout: PageVectorLayout | None = None,
) -> list[Any]:
    """XY-Cut++ hierarchical-mask reading order for multi-column/spanning/sidebar pages (<0.5 ms).

    Supports both PAGE_NORMALIZED BBox objects and pixel/dict blocks seamlessly.
    """
    if len(blocks) <= 1:
        return list(blocks)

    chrome_raw: list[tuple[int, tuple[float, float, float, float] | None, Any]] = []
    no_bbox: list[Any] = []
    indexed: list[tuple[int, float, float, float, float, Any]] = []
    max_x, max_y = float(page_width or 0.0), float(page_height or 0.0)
    for orig_i, b in enumerate(blocks):
        bb = _b_get(b, "bbox") or _b_get(b, "block_bbox")
        coords: tuple[float, float, float, float] | None = None
        if isinstance(bb, BBox):
            if not bb.is_empty:
                coords = (bb.x0, bb.y0, bb.x1, bb.y1)
        elif (
            isinstance(bb, (list, tuple))
            and len(bb) >= 4
            and float(bb[2]) > float(bb[0])
            and float(bb[3]) > float(bb[1])
        ):
            coords = (float(bb[0]), float(bb[1]), float(bb[2]), float(bb[3]))

        if coords is not None:
            max_x = max(max_x, coords[2])
            max_y = max(max_y, coords[3])

        if is_layout_chrome_block(b):
            chrome_raw.append((orig_i, coords, b))
        elif coords is not None:
            indexed.append((orig_i, coords[0], coords[1], coords[2], coords[3], b))
        else:
            no_bbox.append(b)

    pw = max(1e-6, max_x)
    ph = max(1e-6, max_y)

    top_chrome_items: list[tuple[float, float, int, Any]] = []
    bot_chrome_items: list[tuple[float, float, int, Any]] = []
    for orig_i, coords, b in chrome_raw:
        if coords is None:
            bot_chrome_items.append((float("inf"), float("inf"), orig_i, b))
        elif 0.5 * (coords[1] + coords[3]) < ph * 0.5:
            top_chrome_items.append((coords[1], coords[0], orig_i, b))
        else:
            bot_chrome_items.append((coords[1], coords[0], orig_i, b))
    top_chrome_items.sort(key=lambda t: (t[0], t[1], t[2]))
    bot_chrome_items.sort(key=lambda t: (t[0], t[1], t[2]))
    top_chrome = [t[3] for t in top_chrome_items]
    bot_chrome = [t[3] for t in bot_chrome_items]

    if len(indexed) <= 1:
        return top_chrome + no_bbox + [t[5] for t in indexed] + bot_chrome

    # Threshold scales cleanly for both PAGE_NORMALIZED [0,1] and pixel coordinates
    min_x_gap = pw * 0.012
    tight_x_gap = pw * 0.004
    min_y_gap = ph * 0.008
    if pw > 20.0:
        min_x_gap = max(4.0, min_x_gap)
        tight_x_gap = max(1.5, tight_x_gap)
    if ph > 20.0:
        min_y_gap = max(3.0, min_y_gap)

    def _find_cuts(
        items: list[tuple[int, float, float, float, float, Any]],
        axis: str,
        min_gap: float,
    ) -> list[list[tuple[int, float, float, float, float, Any]]]:
        if len(items) <= 1:
            return [items]
        lo_i, hi_i = (1, 3) if axis == "x" else (2, 4)
        s_items = sorted(items, key=lambda t: (t[lo_i], t[hi_i], t[0]))
        groups: list[list[tuple[int, float, float, float, float, Any]]] = [[s_items[0]]]
        cur_max = s_items[0][hi_i]
        for it in s_items[1:]:
            if it[lo_i] - cur_max >= min_gap:
                groups.append([it])
                cur_max = it[hi_i]
            else:
                groups[-1].append(it)
                if it[hi_i] > cur_max:
                    cur_max = it[hi_i]
        return groups

    def _find_tight_gutter_groups(
        items: list[tuple[int, float, float, float, float, Any]],
    ) -> list[list[tuple[int, float, float, float, float, Any]]] | None:
        tight_groups = _find_cuts(items, "x", tight_x_gap)
        if len(tight_groups) >= 2:
            if len(tight_groups) == 2:
                g_l, g_r = tight_groups
                cut_x = 0.5 * (max(it[3] for it in g_l) + min(it[1] for it in g_r))
                y_l = max(it[4] for it in g_l) - min(it[2] for it in g_l)
                y_r = max(it[4] for it in g_r) - min(it[2] for it in g_r)
                if (0.32 * pw <= cut_x <= 0.68 * pw) and (
                    len(g_l) >= 2 or len(g_r) >= 2 or min(y_l, y_r) >= ph * 0.04
                ):
                    return tight_groups
            if any(
                len(g) >= 2 and (max(it[4] for it in g) - min(it[2] for it in g)) >= ph * 0.06
                for g in tight_groups
            ):
                return tight_groups

        if vlayout is not None and vlayout.v_rules:
            items_y0 = min(it[2] for it in items)
            items_y1 = max(it[4] for it in items)
            for vr in vlayout.v_rules:
                rx_norm = vr.bbox.x0
                if not (0.42 <= rx_norm <= 0.58 and (vr.bbox.y1 - vr.bbox.y0) >= 0.20):
                    continue
                if vr.bbox.y1 * ph < items_y0 or vr.bbox.y0 * ph > items_y1:
                    continue
                rx = rx_norm * pw
                left_v = [it for it in items if 0.5 * (it[1] + it[3]) <= rx]
                right_v = [it for it in items if 0.5 * (it[1] + it[3]) > rx]
                if (
                    left_v
                    and right_v
                    and all(it[3] <= rx + pw * 0.02 for it in left_v)
                    and all(it[1] >= rx - pw * 0.02 for it in right_v)
                ):
                    return [left_v, right_v]

        if len(items) >= 4:
            cand_xs = sorted({it[3] for it in items if pw * 0.42 <= it[3] <= pw * 0.58})
            tol = pw * 0.003
            for cx in cand_xs:
                left_p = [it for it in items if 0.5 * (it[1] + it[3]) <= cx]
                right_p = [it for it in items if 0.5 * (it[1] + it[3]) > cx]
                if len(left_p) < 2 or len(right_p) < 2:
                    continue
                if max(it[3] for it in left_p) > cx + tol or min(it[1] for it in right_p) < cx - tol:
                    continue
                ly0, ly1 = min(it[2] for it in left_p), max(it[4] for it in left_p)
                ry0, ry1 = min(it[2] for it in right_p), max(it[4] for it in right_p)
                if min(ly1, ry1) > max(ly0, ry0):
                    return [left_p, right_p]
        return None

    def _recursive_xy(
        items: list[tuple[int, float, float, float, float, Any]],
        depth: int = 0,
    ) -> list[Any]:
        if len(items) <= 1:
            return [t[5] for t in items]
        if depth > 14:
            return [t[5] for t in sorted(items, key=lambda t: (t[2], t[1], t[0]))]

        v_groups = _find_cuts(items, "x", min_x_gap)
        if len(v_groups) < 2:
            tight_groups = _find_tight_gutter_groups(items)
            if tight_groups is not None:
                v_groups = tight_groups
        if len(v_groups) >= 2:
            out: list[Any] = []
            for vg in v_groups:
                out.extend(_recursive_xy(vg, depth + 1))
            return out

        h_groups = _find_cuts(items, "y", min_y_gap)
        if len(h_groups) >= 2:
            out = []
            for hg in h_groups:
                out.extend(_recursive_xy(hg, depth + 1))
            return out

        return [t[5] for t in sorted(items, key=lambda t: (t[2], t[1], t[0]))]

    narrow_items = [it for it in indexed if (it[3] - it[1]) < pw * 0.52]
    col_narrow_items = [
        it for it in narrow_items if not (it[1] < pw * 0.48 and it[3] > pw * 0.52)
    ]
    spanning: list[tuple[int, float, float, float, float, Any]] = []
    regular: list[tuple[int, float, float, float, float, Any]] = []
    if len(narrow_items) >= 2:
        for it in indexed:
            orig_i, x0, y0, x1, y1, _ = it
            w = x1 - x0
            h = y1 - y0
            crosses_mid = x0 < pw * 0.44 and x1 > pw * 0.56
            if w >= pw * 0.58 and crosses_mid:
                spanning.append(it)
            elif len(col_narrow_items) >= 2 and x0 < pw * 0.48 and x1 > pw * 0.52:
                has_col_overlap = False
                for o_i, _ox0, oy0, _ox1, oy1, _ in col_narrow_items:
                    if o_i == orig_i:
                        continue
                    ov_y = min(y1, oy1) - max(y0, oy0)
                    if ov_y > max(ph * 0.004, min(h, oy1 - oy0) * 0.15):
                        has_col_overlap = True
                        break
                if not has_col_overlap:
                    spanning.append(it)
                else:
                    regular.append(it)
            else:
                regular.append(it)
    else:
        regular = indexed

    if not spanning:
        return top_chrome + no_bbox + _recursive_xy(regular) + bot_chrome

    spanning.sort(key=lambda t: (t[2], t[1], t[0]))
    bands: list[list[tuple[int, float, float, float, float, Any]]] = [[] for _ in range(len(spanning) + 1)]
    for it in regular:
        y_mid = 0.5 * (it[2] + it[4])
        placed = len(spanning)
        for s_idx, sp in enumerate(spanning):
            sp_mid = 0.5 * (sp[2] + sp[4])
            if y_mid < sp_mid:
                placed = s_idx
                break
        bands[placed].append(it)

    ordered: list[Any] = list(top_chrome) + list(no_bbox)
    for b_idx, band_items in enumerate(bands):
        if band_items:
            ordered.extend(_recursive_xy(band_items))
        if b_idx < len(spanning):
            ordered.append(spanning[b_idx][5])
    ordered.extend(bot_chrome)
    return ordered

# Deferred SSOT import: semantics/__init__ -> normalize -> this module, so a
# top-level import here would circularly fail on a partially-initialized
# blueprint. By EOF every symbol normalize needs is defined. Runtime callers
# only read these globals after module load completes.
from paperforge_ocr.semantics.structural_cues import (  # noqa: E402
    RE_BACKMATTER_ANCHOR,
    RE_BODY_VERB_AFTER_FIG,
    RE_BODY_VERB_AFTER_TBL,
    RE_COVER_P1_MARKER,
    RE_FIG_CAP,
    RE_FRONTMATTER_META,
    RE_H1_NUM,
    RE_H2_NUM,
    RE_H3_NUM,
    RE_IN_TEXT_FIG_MENTION,
    RE_IN_TEXT_TBL_MENTION,
    RE_LEADING_SEC_NUM,
    RE_POST_REF_SECTION_HEAD,
    RE_REF_HEAD,
    RE_TBL_CAP,
    RE_TOP_LEVEL_ANCHOR,
    ROMAN_NUMERAL_TOKEN,
    roman_to_int,
)

_RE_COVER_P1_MARKER = RE_COVER_P1_MARKER
_RE_REF_HEADING_EXACT = RE_REF_HEAD
_RE_POST_REF_SECTION_HEAD = RE_POST_REF_SECTION_HEAD
_RE_IN_TEXT_FIG_MENTION = RE_IN_TEXT_FIG_MENTION
_RE_IN_TEXT_TBL_MENTION = RE_IN_TEXT_TBL_MENTION
_RE_LEADING_SEC_NUM = RE_LEADING_SEC_NUM
