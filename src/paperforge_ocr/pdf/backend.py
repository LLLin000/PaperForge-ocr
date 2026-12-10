"""PDF backend protocols and pure-stdlib vector/hint distillation helpers."""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from PIL import Image

from paperforge_ocr.ir.geometry import BBox, CoordinateSpace
from paperforge_ocr.ir.layers import (
    PageVectorLayout,
    PdfCharSpan,
    PdfLineEvidence,
    PdfNativeHints,
    VectorRect,
    VectorRule,
)

if TYPE_CHECKING:
    from paperforge_ocr.voe.schema import PdfImageObj

_RE_TOC_OPAQUE_CODE = re.compile(r"^[a-zA-Z]{1,3}\d+[a-zA-Z]?$")
_RE_TOC_REFERENCE = re.compile(
    r"^\s*(?:\d+(?:\.\d+)*\.?\s+)?(?:references?(?:\s+and\s+(?:notes?|further\s+reading))?|"
    r"bibliography|works?\s+cited|literature\s+cited|reference\s+list|cited\s+references?|参\s*考\s*文\s*献)\s*:?\s*$",
    re.I,
)
_RE_TOC_NON_SECTION = re.compile(
    r"^\s*(?:abstract|summary|lay\s+summary|keywords?|key\s+words?|references|bibliography|"
    r"works?\s+cited|literature\s+cited|reference\s+list|cited\s+references?|"
    r"acknowledg(?:e)?ments?|author\s+contributions?|authors['’]?\s+contributions?|"
    r"credit\s+authorship.*|author\s+details?|author\s+information|affiliations?|"
    r"rights\s+and\s+permissions|about\s+this\s+article|competing\s+interests?|"
    r"conflict\s+of\s+interest|funding|data\s+availability|ethics(?:\s+statement)?|"
    r"supplementary.*|electronic\s+supplementary.*|appendix.*|supporting\s+information|"
    r"(?:fig(?:ure|\.)?|table|tbl\.?)\s*[sS]?\d+.*|cover|"
    r"中\s*文\s*摘\s*要|英\s*文\s*摘\s*要|摘\s*要|关\s*键\s*词|目\s*录|参\s*考\s*文\s*献|致\s*谢|附\s*录.*|缩\s*略\s*语.*|个\s*人\s*简\s*历)\s*$",
    re.I,
)
_RE_H1_NUM = re.compile(
    r"^\s*(?:\d+\.?\s+[A-Za-z\u4e00-\u9fff]|[IVX]{1,4}\.\s+[A-Z]|"
    r"第[一二三四五六七八九十\d]+[章节篇]|[一二三四五六七八九十]+[、.])"
)
_RE_TOP_LEVEL_ANCHOR = re.compile(
    r"^\s*(?:introduction|background|materials?\s+and\s+methods?|patients?\s+and\s+methods?|"
    r"methods?|experimental(?:\s+section)?|results?(?:\s+and\s+discussion)?|discussion|"
    r"conclusions?|summary|acknowledg(?:e)?ments?|references|bibliography|"
    r"author\s+contributions?|competing\s+interests?|conflict\s+of\s+interest|"
    r"data\s+availability(?:\s+statement)?|funding|ethics(?:\s+statement)?|"
    r"目录|缩略语|引言|前言|材料与方法|资料与方法|结果|讨论|结论|参考文献)\s*$",
    re.I,
)
_RE_DEST_FIG_EXPLICIT = re.compile(
    r"^(?:(?:link_)?l?fig(?:ure)?[\._-]?|[a-z0-9]+-fig-)0*(\d{1,2})$",
    re.I,
)
_RE_DEST_TBL_EXPLICIT = re.compile(
    r"^(?:(?:link_)?l?tab(?:le)?[\._-]?|[a-z0-9]+-tbl-)0*(\d{1,2})$",
    re.I,
)
_RE_DEST_FIG_ELSEVIER = re.compile(r"^(?:f|fig)0\d{3}(?:_\d+)?$", re.I)
_RE_DEST_TBL_ELSEVIER = re.compile(r"^(?:t|tab)0\d{3}(?:_\d+)?$", re.I)
_RE_DEST_REF = re.compile(r"^(?:b0\d{3}(?:_\d+)?|CR\d+|(?:bib|ref|cite)[\._-]?\w+)$", re.I)


def strip_font_subset_prefix(font_name: str) -> str:
    """Strip 6-char uppercase PDF subset tag like 'ABCDEF+CharisSIL'."""
    if "+" in font_name:
        prefix, rest = font_name.split("+", 1)
        if len(prefix) == 6 and prefix.isalpha() and prefix.isupper():
            return rest
    return font_name


def sanitize_native_hints(
    toc: Sequence[Any] | None,
    named_dests: dict[str, Any] | None,
    xref_placements: dict[int, list[tuple[int, tuple[float, float, float, float], float]]] | None,
    total_pages: int,
) -> PdfNativeHints:
    """Anti-pollution-validated native structural hints from TOC, named dests, and image placements."""
    max_pg = max(1, int(total_pages or 1))

    clean_toc: list[tuple[int, str, int]] = []
    toc_is_flat = False
    toc_ref_pages: list[int] = []
    raw_toc = [
        (int(item[0]), str(item[1] or "").strip(), int(item[2]))
        for item in (toc or [])
        if isinstance(item, (list, tuple)) and len(item) >= 3 and str(item[1] or "").strip()
    ]
    if len(raw_toc) >= 2:
        opaque_cnt = sum(1 for _, t, _ in raw_toc if _RE_TOC_OPAQUE_CODE.match(t))
        bad_pg_cnt = sum(1 for _, _, pg in raw_toc if pg < 1 or pg > max_pg)
        if opaque_cnt / len(raw_toc) <= 0.35 and bad_pg_cnt / len(raw_toc) <= 0.25:
            lvl1_entries = [t for t in raw_toc if t[0] == 1]
            lvl2_entries = [t for t in raw_toc if t[0] == 2]
            is_title_wrapper = (
                len(lvl1_entries) == 1
                and lvl1_entries[0][2] == 1
                and len(lvl2_entries) >= 2
                and not _RE_TOP_LEVEL_ANCHOR.match(lvl1_entries[0][1])
                and not _RE_H1_NUM.match(lvl1_entries[0][1])
            )
            root_offset = 1 if is_title_wrapper else 0
            eff_levels: set[int] = set()
            for lvl, title, pg in raw_toc:
                if pg < 1 or pg > max_pg or _RE_TOC_OPAQUE_CODE.match(title):
                    continue
                eff = lvl - root_offset
                if eff >= 1 and _RE_TOC_REFERENCE.match(title):
                    if pg >= 2 or max_pg == 1:
                        toc_ref_pages.append(pg)
                    continue
                if eff < 1 or _RE_TOC_NON_SECTION.match(title):
                    continue
                eff_clamped = min(3, eff)
                eff_levels.add(eff_clamped)
                clean_toc.append((eff_clamped, title, pg))
            if len(clean_toc) >= 2 and eff_levels == {1}:
                toc_is_flat = True

    fig_anchor_pages: dict[int, int] = {}
    table_anchor_pages: dict[int, int] = {}
    fig_dest_pages: set[int] = set()
    table_dest_pages: set[int] = set()
    ref_dest_pages: list[int] = []

    for name, info in (named_dests or {}).items():
        if not isinstance(info, dict) or "page" not in info:
            continue
        try:
            pg1 = int(info["page"]) + 1  # 0-indexed page -> 1-based
        except (TypeError, ValueError):
            continue
        if pg1 < 1 or pg1 > max_pg:
            continue
        key_s = str(name or "").strip()
        if not key_s:
            continue
        if _RE_DEST_FIG_ELSEVIER.match(key_s):
            fig_dest_pages.add(pg1)
            continue
        if _RE_DEST_TBL_ELSEVIER.match(key_s):
            table_dest_pages.add(pg1)
            continue
        mf = _RE_DEST_FIG_EXPLICIT.match(key_s)
        if mf:
            fnum = int(mf.group(1))
            if 1 <= fnum <= 40:
                fig_anchor_pages.setdefault(fnum, pg1)
                fig_dest_pages.add(pg1)
            continue
        mt = _RE_DEST_TBL_EXPLICIT.match(key_s)
        if mt:
            tnum = int(mt.group(1))
            if 1 <= tnum <= 30:
                table_anchor_pages.setdefault(tnum, pg1)
                table_dest_pages.add(pg1)
            continue
        if _RE_DEST_REF.match(key_s) and pg1 >= max(2, max_pg // 2):
            ref_dest_pages.append(pg1)

    if len(fig_anchor_pages) >= 2 and all(k % 5 == 0 for k in fig_anchor_pages):
        fig_anchor_pages.clear()
    if len(table_anchor_pages) >= 2 and all(k % 5 == 0 for k in table_anchor_pages):
        table_anchor_pages.clear()

    if toc_ref_pages and len(ref_dest_pages) >= 3:
        ref_anchor_page: int | None = min(min(toc_ref_pages), min(ref_dest_pages))
    elif toc_ref_pages:
        ref_anchor_page = min(toc_ref_pages)
    elif len(ref_dest_pages) >= 3:
        ref_anchor_page = min(ref_dest_pages)
    else:
        ref_anchor_page = None

    rep_boxes_by_pg: dict[int, list[BBox]] = defaultdict(list)
    for _xr, places in (xref_placements or {}).items():
        distinct_pgs = {p for p, _, _ in places}
        if len(distinct_pgs) < 2:
            continue
        max_area = max((a for _, _, a in places), default=1.0)
        all_in_margin = all(
            (bb[3] <= 0.16 or bb[1] >= 0.84 or bb[2] <= 0.12 or bb[0] >= 0.88)
            for _, bb, _ in places
        )
        if all_in_margin and (max_area < 0.04 or (len(distinct_pgs) >= 3 and max_area < 0.06)):
            for pg1, bb, _ in places:
                if 1 <= pg1 <= max_pg:
                    rep_boxes_by_pg[pg1].append(
                        BBox(bb[0], bb[1], bb[2], bb[3], CoordinateSpace.PAGE_NORMALIZED)
                    )

    return PdfNativeHints(
        toc_entries=tuple(clean_toc),
        toc_is_flat=toc_is_flat,
        fig_anchor_pages=fig_anchor_pages,
        table_anchor_pages=table_anchor_pages,
        fig_dest_pages=frozenset(fig_dest_pages),
        table_dest_pages=frozenset(table_dest_pages),
        ref_anchor_page=ref_anchor_page,
        repeating_small_xref_boxes={pg: tuple(bxs) for pg, bxs in rep_boxes_by_pg.items()},
    )


def distill_page_vector_layout(
    page: int,
    raw_items: Sequence[dict[str, Any]],
    page_w: float,
    page_h: float,
) -> PageVectorLayout:
    """Distill normalized PDF vector drawing primitives into IR PageVectorLayout."""
    pw = max(1.0, float(page_w))
    ph = max(1.0, float(page_h))
    raw_h: list[tuple[float, float, float, float, bool]] = []
    raw_v: list[tuple[float, float, float, float, bool]] = []
    raw_rects: list[VectorRect] = []

    for d in raw_items:
        rect = d.get("rect")
        if rect is None:
            continue
        if hasattr(rect, "x0"):
            rx0, ry0, rx1, ry1 = float(rect.x0), float(rect.y0), float(rect.x1), float(rect.y1)
        elif isinstance(rect, (list, tuple)) and len(rect) >= 4:
            rx0, ry0, rx1, ry1 = float(rect[0]), float(rect[1]), float(rect[2]), float(rect[3])
        else:
            continue

        x0 = max(0.0, min(1.0, rx0 / pw))
        y0 = max(0.0, min(1.0, ry0 / ph))
        x1 = max(x0, min(1.0, rx1 / pw))
        y1 = max(y0, min(1.0, ry1 / ph))
        w, h = x1 - x0, y1 - y0

        stroke_width = float(d.get("stroke_width") or 0.5)
        is_dashed = bool(d.get("is_dashed", False))
        is_filled = bool(d.get("is_filled", d.get("fill") is not None))
        is_stroked = bool(d.get("is_stroked", d.get("color") is not None))
        fill_color = d.get("fill_color")
        stroke_color = d.get("stroke_color")

        if w >= 0.18 and h <= 0.008:
            raw_h.append((x0, 0.5 * (y0 + y1), x1, stroke_width, is_dashed))
        elif h >= 0.15 and w <= 0.008:
            raw_v.append((0.5 * (x0 + x1), y0, y1, stroke_width, is_dashed))
        elif 0.01 <= w <= 0.96 and 0.008 <= h <= 0.85 and (is_filled or is_stroked):
            raw_rects.append(
                VectorRect(
                    page=page,
                    bbox=BBox(x0, y0, x1, y1, CoordinateSpace.PAGE_NORMALIZED),
                    is_filled=is_filled,
                    is_stroked=is_stroked,
                    fill_color=fill_color if isinstance(fill_color, int) else None,
                    stroke_color=stroke_color if isinstance(stroke_color, int) else None,
                )
            )

    h_dedup: dict[tuple[int, int, int], tuple[float, float, float, float, bool]] = {}
    for x0, y, x1, sw, dashed in raw_h:
        key = (round(y * 250), round(x0 * 40), round(x1 * 40))
        prev = h_dedup.get(key)
        if prev is None or (x1 - x0) > (prev[2] - prev[0]):
            h_dedup[key] = (x0, y, x1, sw, dashed)
    h_sorted = sorted(h_dedup.values(), key=lambda t: (t[1], t[0]))
    h_rules = tuple(
        VectorRule(
            page=page,
            bbox=BBox(x0, y, x1, y, CoordinateSpace.PAGE_NORMALIZED),
            orientation="h",
            stroke_width=sw,
            is_dashed=dashed,
        )
        for x0, y, x1, sw, dashed in h_sorted
    )

    v_dedup: dict[tuple[int, int, int], tuple[float, float, float, float, bool]] = {}
    for x, y0, y1, sw, dashed in raw_v:
        key = (round(x * 250), round(y0 * 40), round(y1 * 40))
        prev = v_dedup.get(key)
        if prev is None or (y1 - y0) > (prev[2] - prev[1]):
            v_dedup[key] = (x, y0, y1, sw, dashed)
    v_sorted = sorted(v_dedup.values(), key=lambda t: (t[0], t[1]))
    v_rules = tuple(
        VectorRule(
            page=page,
            bbox=BBox(x, y0, x, y1, CoordinateSpace.PAGE_NORMALIZED),
            orientation="v",
            stroke_width=sw,
            is_dashed=dashed,
        )
        for x, y0, y1, sw, dashed in v_sorted
    )

    header_candidates: list[VectorRule] = []
    footer_candidates: list[VectorRule] = []
    for hr in h_rules:
        span_w = hr.bbox.x1 - hr.bbox.x0
        y = hr.bbox.y0
        if span_w >= 0.55:
            if 0.03 <= y <= 0.13:
                header_candidates.append(hr)
            elif 0.87 <= y <= 0.97:
                footer_candidates.append(hr)

    header_rules: list[VectorRule] = []
    if header_candidates:
        header_rules.append(max(header_candidates, key=lambda r: r.bbox.y0))
    if footer_candidates:
        header_rules.append(min(footer_candidates, key=lambda r: r.bbox.y0))

    # Three-line academic table bands
    body_h = [(r.bbox.x0, r.bbox.y0, r.bbox.x1) for r in h_rules if (r.bbox.x1 - r.bbox.x0) >= 0.28 and 0.08 <= r.bbox.y0 <= 0.92]
    bands: list[BBox] = []
    used_idx: set[int] = set()
    for i, (x0, y0, x1) in enumerate(body_h):
        if i in used_idx:
            continue
        group_idxs = [i]
        gx0, gy0, gx1, gy1 = x0, y0, x1, y0
        for j in range(i + 1, len(body_h)):
            if j in used_idx:
                continue
            bx0, by, bx1 = body_h[j]
            if by - gy1 > 0.45:
                break
            ov_x = max(0.0, min(gx1, bx1) - max(gx0, bx0))
            min_w = max(1e-4, min(gx1 - gx0, bx1 - bx0))
            if ov_x / min_w >= 0.72:
                group_idxs.append(j)
                gx0, gx1 = min(gx0, bx0), max(gx1, bx1)
                gy1 = by
        if len(group_idxs) >= 2 and 0.04 <= (gy1 - gy0) <= 0.80:
            used_idx.update(group_idxs)
            bands.append(BBox(gx0, gy0, gx1, gy1, CoordinateSpace.PAGE_NORMALIZED))

    frame_dedup: dict[tuple[int, int, int, int], BBox] = {}
    for vr in raw_rects:
        bb = vr.bbox
        if 0.22 <= bb.width <= 0.96 and 0.035 <= bb.height <= 0.85:
            key = (round(bb.x0 * 30), round(bb.y0 * 30), round(bb.x1 * 30), round(bb.y1 * 30))
            frame_dedup.setdefault(key, bb)

    return PageVectorLayout(
        page=page,
        h_rules=h_rules,
        v_rules=v_rules,
        rects=tuple(raw_rects),
        table_bands=tuple(bands),
        header_rules=tuple(header_rules),
        figure_frames=tuple(frame_dedup.values()),
    )


@runtime_checkable
class PdfDocumentHandle(Protocol):
    """Single-open PDF document handle reused across evidence & raster stages."""

    @property
    def page_count(self) -> int: ...

    def page_size(self, page_index: int) -> tuple[float, float]:
        """Return (width_pt, height_pt) for 0-based page_index."""
        ...

    def page_rotation(self, page_index: int) -> int:
        """Return page rotation in degrees (0, 90, 180, 270)."""
        ...

    def page_cropbox(self, page_index: int) -> BBox:
        """Return page cropbox in PDF_USER space."""
        ...

    def extract_page_spans(self, page_index: int) -> tuple[PdfCharSpan, ...]:
        """Extract character/span typography evidence with BBox in PDF_USER top-left space."""
        ...

    def extract_page_lines(self, page_index: int) -> tuple[PdfLineEvidence, ...]:
        """Extract PDF-native text lines in PAGE_NORMALIZED space."""
        ...

    def extract_page_words(
        self, page_index: int, clip: BBox | None = None
    ) -> tuple[tuple[BBox, str], ...]:
        """Extract word bounding boxes (PDF_USER top-left) and text, optionally clipped."""
        ...

    def extract_page_text_blocks(self, page_index: int) -> tuple[tuple[BBox, str], ...]:
        """Extract coarse text block bounding boxes (PDF_USER top-left) and text."""
        ...

    def extract_page_vectors(self, page_index: int) -> PageVectorLayout:
        """Extract normalized vector rules, rects, and table bands for 0-based page_index."""
        ...

    def extract_page_images(self, page_index: int) -> tuple[PdfImageObj, ...]:
        """Extract native PDF image placements in PAGE_NORMALIZED space (additive VOE evidence)."""
        return ()

    def extract_page_vectors_and_images(
        self, page_index: int
    ) -> tuple[PageVectorLayout, tuple[PdfImageObj, ...]]:
        """Single-pass combined vector+image extraction (additive; default = two calls)."""
        return (self.extract_page_vectors(page_index), self.extract_page_images(page_index))

    def extract_native_hints(self) -> PdfNativeHints:
        """Extract sanitized TOC, named destinations, and repeating margin icon hints."""
        ...

    def render_page_rgb(
        self,
        page_index: int,
        *,
        dpi: float = 150.0,
        target_size: tuple[int, int] | None = None,
    ) -> Image.Image:
        """Rasterize full page to RGB PIL Image."""
        ...

    def crop_region_rgb(
        self,
        page_index: int,
        bbox: BBox,
        *,
        dpi: float = 200.0,
    ) -> Image.Image:
        """Rasterize a clipped region (PAGE_NORMALIZED or PDF_USER) to RGB PIL Image."""
        ...

    def close(self) -> None: ...

    def __enter__(self) -> PdfDocumentHandle: ...

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None: ...


@runtime_checkable
class PdfBackend(Protocol):
    """Factory protocol for opening PDF documents."""

    @property
    def name(self) -> str: ...

    def open(self, pdf_path: str | Path) -> PdfDocumentHandle: ...
