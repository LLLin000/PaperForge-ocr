"""Pure pypdfium2 + pypdfium2.raw PDF backend (Apache-2.0 / BSD-3-Clause).

Implements all 3 empirical optimizations from v2 §4.7:
1. TeX font-size matrix scaling: FPDFText_GetFontSize * hypot(mat.c, mat.d).
2. FPDFText_GetTextObject pointer caching for (font_name, flags, weight, fill_color).
3. Recursive FPDF_PAGEOBJ_FORM walk with CTM composition for vector rules/rects
   and repeating image hashes, plus FPDFBitmap_BGR + rev_byteorder=True rasterization.
"""

from __future__ import annotations

import ctypes
import hashlib
import math
from collections import OrderedDict, defaultdict
from pathlib import Path
from typing import Any

import pypdfium2 as pdfium
import pypdfium2.raw as pdfium_c
from PIL import Image

from paperforge_ocr.ir.geometry import BBox, CoordinateSpace
from paperforge_ocr.ir.layers import (
    PageVectorLayout,
    PdfCharSpan,
    PdfLineEvidence,
    PdfNativeHints,
)
from paperforge_ocr.pdf.backend import (
    PdfBackend,
    PdfDocumentHandle,
    distill_page_vector_layout,
    sanitize_native_hints,
    strip_font_subset_prefix,
)
from paperforge_ocr.voe.schema import PdfImageObj

_CROP_ROUND_EPS = 1e-6
_DEFAULT_CHAR_DIR: tuple[float, float] = (1.0, -0.0)
_MAX_PAGE_CACHE = 128
_MAX_RAW_CHAR_CACHE = 4


def _compose_ctm(
    parent: tuple[float, float, float, float, float, float],
    child: tuple[float, float, float, float, float, float],
) -> tuple[float, float, float, float, float, float]:
    pa, pb, pc, pd, pe, pf = parent
    ca, cb, cc, cd, ce, cf = child
    return (
        pa * ca + pc * cb,
        pb * ca + pd * cb,
        pa * cc + pc * cd,
        pb * cc + pd * cd,
        pa * ce + pc * cf + pe,
        pb * ce + pd * cf + pf,
    )


def _transform_bounds_to_top_left(
    l_val: float,
    b_val: float,
    r_val: float,
    t_val: float,
    ctm: tuple[float, float, float, float, float, float],
    crop_x0: float,
    crop_y0: float,
    unrot_w: float,
    unrot_h: float,
    rotation: int,
) -> tuple[float, float, float, float]:
    a, b, c, d, e, f = ctm
    if a == 1.0 and b == 0.0 and c == 0.0 and d == 1.0 and e == 0.0 and f == 0.0:
        lx, rx = (l_val, r_val) if l_val <= r_val else (r_val, l_val)
        by, ty = (b_val, t_val) if b_val <= t_val else (t_val, b_val)
        x0 = lx - crop_x0
        x1 = rx - crop_x0
        y0_top = unrot_h - (ty - crop_y0)
        y1_top = unrot_h - (by - crop_y0)
    else:
        ux_lb = a * l_val + c * b_val + e - crop_x0
        uy_lb = b * l_val + d * b_val + f - crop_y0
        ux_rb = a * r_val + c * b_val + e - crop_x0
        uy_rb = b * r_val + d * b_val + f - crop_y0
        ux_rt = a * r_val + c * t_val + e - crop_x0
        uy_rt = b * r_val + d * t_val + f - crop_y0
        ux_lt = a * l_val + c * t_val + e - crop_x0
        uy_lt = b * l_val + d * t_val + f - crop_y0
        x0 = min(ux_lb, ux_rb, ux_rt, ux_lt)
        x1 = max(ux_lb, ux_rb, ux_rt, ux_lt)
        y0_bot = min(uy_lb, uy_rb, uy_rt, uy_lt)
        y1_bot = max(uy_lb, uy_rb, uy_rt, uy_lt)
        y0_top = unrot_h - y1_bot
        y1_top = unrot_h - y0_bot

    rot_mod = rotation % 360
    if rot_mod == 0:
        return (x0, y0_top, x1, y1_top)
    if rot_mod == 90:
        return (unrot_h - y1_top, x0, unrot_h - y0_top, x1)
    if rot_mod == 180:
        return (unrot_w - x1, unrot_h - y1_top, unrot_w - x0, unrot_h - y0_top)
    return (y0_top, unrot_w - x1, y1_top, unrot_w - x0)


class PdfiumDocumentHandle:
    """Single-open pypdfium2 document handle implementing PdfDocumentHandle."""

    def __init__(self, pdf_path: str | Path) -> None:
        self._path = Path(pdf_path)
        self._doc = pdfium.PdfDocument(str(self._path))
        self._closed = False
        self._size_cache: dict[int, tuple[float, float]] = {}
        self._rot_cache: dict[int, int] = {}
        self._crop_cache: dict[int, tuple[float, float, float, float]] = {}
        self._raw_chars_cache: OrderedDict[
            int,
            tuple[
                list[
                    tuple[
                        str,
                        float,
                        float,
                        float,
                        float,
                        float,
                        tuple[str, int, bool, bool, int],
                        tuple[float, float],
                    ]
                ],
                float,
                float,
            ],
        ] = OrderedDict()
        self._spans_cache: OrderedDict[int, tuple[PdfCharSpan, ...]] = OrderedDict()
        self._lines_cache: OrderedDict[int, tuple[PdfLineEvidence, ...]] = OrderedDict()
        self._words_cache: OrderedDict[int, tuple[tuple[BBox, str], ...]] = OrderedDict()
        self._vectors_cache: OrderedDict[int, PageVectorLayout] = OrderedDict()
        self._images_cache: OrderedDict[int, tuple[PdfImageObj, ...]] = OrderedDict()
        self._native_hints_cache: PdfNativeHints | None = None
        self._native_hints_loaded = False

    @property
    def page_count(self) -> int:
        return len(self._doc)

    def _check_page_index(self, page_index: int) -> None:
        if self._closed:
            raise RuntimeError("PdfiumDocumentHandle is already closed")
        if page_index < 0 or page_index >= len(self._doc):
            raise IndexError(f"page_index {page_index} out of range [0, {len(self._doc)})")

    def _page_geom(self, page_index: int) -> tuple[float, float, int, tuple[float, float, float, float]]:
        self._check_page_index(page_index)
        if page_index not in self._size_cache:
            page = self._doc[page_index]
            try:
                disp_w, disp_h = page.get_size()
                rot = int(page.get_rotation()) % 360
                try:
                    cb = page.get_cropbox(fallback_to_mediabox=True)
                    crop = (float(cb[0]), float(cb[1]), float(cb[2]), float(cb[3]))
                except Exception:
                    crop = (0.0, 0.0, float(disp_w), float(disp_h))
                self._size_cache[page_index] = (float(disp_w), float(disp_h))
                self._rot_cache[page_index] = rot
                self._crop_cache[page_index] = crop
            finally:
                page.close()
        return (
            *self._size_cache[page_index],
            self._rot_cache[page_index],
            self._crop_cache[page_index],
        )

    def page_size(self, page_index: int) -> tuple[float, float]:
        w, h, _, _ = self._page_geom(page_index)
        return (w, h)

    def page_rotation(self, page_index: int) -> int:
        _, _, rot, _ = self._page_geom(page_index)
        return rot

    def page_cropbox(self, page_index: int) -> BBox:
        disp_w, disp_h, _, _ = self._page_geom(page_index)
        return BBox(0.0, 0.0, disp_w, disp_h, CoordinateSpace.PDF_USER)

    def _extract_raw_chars(
        self, page_index: int
    ) -> tuple[
        list[
            tuple[
                str,
                float,
                float,
                float,
                float,
                float,
                tuple[str, int, bool, bool, int],
                tuple[float, float],
            ]
        ],
        float,
        float,
    ]:
        cached_chars = self._raw_chars_cache.get(page_index)
        if cached_chars is not None:
            self._raw_chars_cache.move_to_end(page_index)
            return cached_chars

        disp_w, disp_h, rot, crop = self._page_geom(page_index)
        crop_x0, crop_y0, crop_x1, crop_y1 = crop
        unrot_w = max(1.0, crop_x1 - crop_x0)
        unrot_h = max(1.0, crop_y1 - crop_y0)
        rot_mod = rot % 360

        page = self._doc[page_index]
        tp = page.get_textpage()
        try:
            nchars = int(pdfium_c.FPDFText_CountChars(tp))
            mat = pdfium_c.FS_MATRIX()
            c_left = ctypes.c_double()
            c_right = ctypes.c_double()
            c_bottom = ctypes.c_double()
            c_top = ctypes.c_double()
            ia = ctypes.c_int()
            cr = ctypes.c_uint()
            cg = ctypes.c_uint()
            cb_col = ctypes.c_uint()
            ca = ctypes.c_uint()
            font_buf = ctypes.create_string_buffer(256)

            byref_left = ctypes.byref(c_left)
            byref_right = ctypes.byref(c_right)
            byref_bottom = ctypes.byref(c_bottom)
            byref_top = ctypes.byref(c_top)
            byref_ia = ctypes.byref(ia)
            byref_cr = ctypes.byref(cr)
            byref_cg = ctypes.byref(cg)
            byref_cb = ctypes.byref(cb_col)
            byref_ca = ctypes.byref(ca)

            get_unicode = pdfium_c.FPDFText_GetUnicode
            get_charbox = pdfium_c.FPDFText_GetCharBox
            get_fontsize = pdfium_c.FPDFText_GetFontSize
            get_matrix = pdfium_c.FPDFText_GetMatrix
            get_textobj = pdfium_c.FPDFText_GetTextObject
            get_font = pdfium_c.FPDFTextObj_GetFont
            get_basefont = pdfium_c.FPDFFont_GetBaseFontName
            get_fflags = pdfium_c.FPDFFont_GetFlags
            get_fweight = pdfium_c.FPDFFont_GetWeight
            get_italic_angle = pdfium_c.FPDFFont_GetItalicAngle
            get_fill_color = pdfium_c.FPDFPageObj_GetFillColor
            addressof = ctypes.addressof
            _hypot = math.hypot

            # Optimization 2: FPDFText_GetTextObject pointer cache
            obj_cache: dict[int, tuple[str, int, bool, bool, int]] = {}
            out: list[
                tuple[
                    str,
                    float,
                    float,
                    float,
                    float,
                    float,
                    tuple[str, int, bool, bool, int],
                    tuple[float, float],
                ]
            ] = []

            for i in range(nchars):
                ucode = int(get_unicode(tp, i))
                if ucode <= 0 or 0xD800 <= ucode <= 0xDFFF or ucode > 0x10FFFF:
                    continue
                ch = chr(ucode)
                if ch == "\r" or ch == "\n" or ch == "\x00":
                    continue

                if not get_charbox(tp, i, byref_left, byref_right, byref_bottom, byref_top):
                    continue

                lv = c_left.value
                rv = c_right.value
                bv = c_bottom.value
                tv = c_top.value
                lx, rx = (lv, rv) if lv <= rv else (rv, lv)
                by, ty = (bv, tv) if bv <= tv else (tv, bv)
                ux0 = lx - crop_x0
                ux1 = rx - crop_x0
                uy0_top = unrot_h - (ty - crop_y0)
                uy1_top = unrot_h - (by - crop_y0)
                if rot_mod == 0:
                    x0, y0, x1, y1 = ux0, uy0_top, ux1, uy1_top
                elif rot_mod == 90:
                    x0, y0, x1, y1 = unrot_h - uy1_top, ux0, unrot_h - uy0_top, ux1
                elif rot_mod == 180:
                    x0, y0, x1, y1 = unrot_w - ux1, unrot_h - uy1_top, unrot_w - ux0, unrot_h - uy0_top
                else:
                    x0, y0, x1, y1 = uy0_top, unrot_w - ux1, uy1_top, unrot_w - ux0

                # Optimization 1: TeX font-size matrix scaling
                fs = float(get_fontsize(tp, i))
                direction = _DEFAULT_CHAR_DIR
                if get_matrix(tp, i, mat):
                    ma = mat.a
                    mb = mat.b
                    mc = mat.c
                    md = mat.d
                    if mb == 0.0 and mc == 0.0 and ma > 0.0 and md > 0.0:
                        fs *= md
                    else:
                        scale = _hypot(mc, md)
                        if scale <= 0.0:
                            scale = _hypot(ma, mb)
                        if scale > 0.0:
                            fs *= scale
                        d_len = _hypot(ma, mb)
                        if d_len > 1e-6:
                            direction = (round(ma / d_len, 4), round(-mb / d_len, 4))

                tobj = get_textobj(tp, i)
                ptr = addressof(tobj.contents) if tobj else 0
                cached = obj_cache.get(ptr)
                if cached is None:
                    fname = ""
                    fflags = 0
                    fweight = 0
                    italic_angle = 0
                    color = 0
                    if tobj:
                        font = get_font(tobj)
                        if font:
                            blen = int(get_basefont(font, font_buf, 256))
                            if blen > 0:
                                raw_name = font_buf.value.decode("utf-8", errors="replace")
                                fname = strip_font_subset_prefix(raw_name)
                            fflags = int(get_fflags(font))
                            fweight = int(get_fweight(font))
                            ia.value = 0
                            if get_italic_angle(font, byref_ia):
                                italic_angle = int(ia.value)
                        if get_fill_color(tobj, byref_cr, byref_cg, byref_cb, byref_ca):
                            color = (int(cr.value) << 16) | (int(cg.value) << 8) | int(cb_col.value)

                    is_italic = bool(fflags & (1 << 6)) or (italic_angle != 0)
                    is_bold = (
                        bool(fflags & (1 << 18))
                        or (fweight >= 600)
                        or (fweight <= 0 and "bold" in fname.lower())
                    )
                    pymupdf_flags = 0
                    if is_italic:
                        pymupdf_flags |= 1 << 1
                    if fflags & 0x02:
                        pymupdf_flags |= 1 << 2
                    if fflags & 0x01:
                        pymupdf_flags |= 1 << 3
                    if is_bold:
                        pymupdf_flags |= 1 << 4
                    cached = (fname, pymupdf_flags, is_bold, is_italic, color)
                    obj_cache[ptr] = cached

                out.append((ch, x0, y0, x1, y1, fs, cached, direction))

            res = (out, disp_w, disp_h)
            self._raw_chars_cache[page_index] = res
            while len(self._raw_chars_cache) > _MAX_RAW_CHAR_CACHE:
                self._raw_chars_cache.popitem(last=False)
            return res
        finally:
            tp.close()
            page.close()

    def _extract_chars_and_spans(
        self, page_index: int
    ) -> tuple[list[tuple[str, float, float, float, float, PdfCharSpan, tuple[float, float]]], float, float]:
        raw_chars, disp_w, disp_h = self._extract_raw_chars(page_index)
        out = [
            (
                ch,
                x0,
                y0,
                x1,
                y1,
                PdfCharSpan(
                    text=ch,
                    size=fs,
                    font=meta[0],
                    flags=meta[1],
                    color=meta[4],
                    bbox=BBox(x0, y0, x1, y1, CoordinateSpace.PDF_USER),
                    direction=direction,
                    wmode=0,
                    is_bold=meta[2],
                    is_italic=meta[3],
                ),
                direction,
            )
            for ch, x0, y0, x1, y1, fs, meta, direction in raw_chars
        ]
        return out, disp_w, disp_h

    @staticmethod
    def _spans_from_raw_chars(
        chars: list[
            tuple[
                str,
                float,
                float,
                float,
                float,
                float,
                tuple[str, int, bool, bool, int],
                tuple[float, float],
            ]
        ],
    ) -> tuple[PdfCharSpan, ...]:
        if not chars:
            return ()
        # Coalesce adjacent characters with identical styling on the same line into spans
        merged: list[PdfCharSpan] = []
        cur_text: list[str] = []
        cur_meta: tuple[str, int, bool, bool, int] | None = None
        cur_fs = 0.0
        cur_dir = _DEFAULT_CHAR_DIR
        cur_x0 = cur_y0 = cur_x1 = cur_y1 = 0.0

        for ch, x0, y0, x1, y1, fs, meta, direction in chars:
            if ch.isspace():
                if cur_meta is not None:
                    is_synthetic_space = x1 <= x0 and y1 <= y0
                    tol_y = 4.0 if cur_fs * 0.6 < 4.0 else cur_fs * 0.6
                    same_line = (
                        abs(y1 - cur_y1) <= tol_y
                        or abs(y0 - cur_y0) <= tol_y
                        or (y0 <= cur_y1 + 1.0 and y1 >= cur_y0 - 1.0)
                    )
                    max_gap = 6.0 if cur_fs * 1.5 < 6.0 else cur_fs * 1.5
                    close_x = (x0 - cur_x1) <= max_gap and x0 >= cur_x0 - 2.0
                    if is_synthetic_space or (same_line and close_x):
                        cur_text.append(ch)
                        if x1 > cur_x1:
                            cur_x1 = x1
                        continue
                    txt = "".join(cur_text)
                    if txt.strip():
                        merged.append(
                            PdfCharSpan(
                                text=txt,
                                size=cur_fs,
                                font=cur_meta[0],
                                flags=cur_meta[1],
                                color=cur_meta[4],
                                bbox=BBox(cur_x0, cur_y0, cur_x1, cur_y1, CoordinateSpace.PDF_USER),
                                direction=cur_dir,
                                wmode=0,
                                is_bold=cur_meta[2],
                                is_italic=cur_meta[3],
                            )
                        )
                    cur_meta = None
                    cur_text = []
                continue
            if cur_meta is None:
                cur_text = [ch]
                cur_meta = meta
                cur_fs = fs
                cur_dir = direction
                cur_x0, cur_y0, cur_x1, cur_y1 = x0, y0, x1, y1
                continue

            same_style = (
                cur_meta is meta
                or (cur_meta[0] == meta[0] and cur_meta[1] == meta[1] and cur_meta[4] == meta[4])
            ) and abs(cur_fs - fs) <= 0.05
            tol_y = 3.0 if cur_fs * 0.5 < 3.0 else cur_fs * 0.5
            same_line = (
                abs(y1 - cur_y1) <= tol_y
                or abs(y0 - cur_y0) <= tol_y
                or (y0 <= cur_y1 + 1.0 and y1 >= cur_y0 - 1.0)
            )
            max_gap = 4.0 if cur_fs * 1.2 < 4.0 else cur_fs * 1.2
            close_x = (x0 - cur_x1) <= max_gap and x0 >= cur_x0 - 2.0
            if same_style and same_line and close_x:
                cur_text.append(ch)
                if x0 < cur_x0:
                    cur_x0 = x0
                if y0 < cur_y0:
                    cur_y0 = y0
                if x1 > cur_x1:
                    cur_x1 = x1
                if y1 > cur_y1:
                    cur_y1 = y1
            else:
                txt = "".join(cur_text)
                if txt.strip():
                    merged.append(
                        PdfCharSpan(
                            text=txt,
                            size=cur_fs,
                            font=cur_meta[0],
                            flags=cur_meta[1],
                            color=cur_meta[4],
                            bbox=BBox(cur_x0, cur_y0, cur_x1, cur_y1, CoordinateSpace.PDF_USER),
                            direction=cur_dir,
                            wmode=0,
                            is_bold=cur_meta[2],
                            is_italic=cur_meta[3],
                        )
                    )
                cur_text = [ch]
                cur_meta = meta
                cur_fs = fs
                cur_dir = direction
                cur_x0, cur_y0, cur_x1, cur_y1 = x0, y0, x1, y1

        if cur_meta is not None:
            txt = "".join(cur_text)
            if txt.strip():
                merged.append(
                    PdfCharSpan(
                        text=txt,
                        size=cur_fs,
                        font=cur_meta[0],
                        flags=cur_meta[1],
                        color=cur_meta[4],
                        bbox=BBox(cur_x0, cur_y0, cur_x1, cur_y1, CoordinateSpace.PDF_USER),
                        direction=cur_dir,
                        wmode=0,
                        is_bold=cur_meta[2],
                        is_italic=cur_meta[3],
                    )
                )
        return tuple(merged)

    @staticmethod
    def _lines_from_raw_chars(
        chars: list[
            tuple[
                str,
                float,
                float,
                float,
                float,
                float,
                tuple[str, int, bool, bool, int],
                tuple[float, float],
            ]
        ],
        page_index: int,
        disp_w: float,
        disp_h: float,
    ) -> tuple[PdfLineEvidence, ...]:
        if not chars:
            return ()
        pw = max(1.0, disp_w)
        ph = max(1.0, disp_h)
        col_thresh = max(40.0, pw * 0.08)

        # Group chars into horizontal lines by y-center proximity and x continuity
        line_groups: list[list[Any]] = []
        for item in chars:
            ch, x0, y0, x1, y1, _fs, _meta, _dir = item
            if not line_groups:
                if not ch.strip():
                    continue
                line_groups.append([item])
                continue
            prev_group = line_groups[-1]
            _, px0, py0, px1, py1, pfs, _, _ = prev_group[-1]
            py_mid = 0.5 * (py0 + py1)
            cy_mid = 0.5 * (y0 + y1)
            tol_y = 3.0 if pfs * 0.5 < 3.0 else pfs * 0.5
            col_jump = abs(x0 - px1) > col_thresh and x0 < px0
            if abs(cy_mid - py_mid) <= tol_y and not col_jump:
                prev_group.append(item)
            else:
                line_groups.append([item])

        lines: list[PdfLineEvidence] = []
        pg1 = page_index + 1
        for grp in line_groups:
            parts: list[str] = []
            first = grp[0]
            gx0, gy0, gx1, gy1 = first[1], first[2], first[3], first[4]
            for t in grp:
                parts.append(t[0])
                tx0, ty0, tx1, ty1 = t[1], t[2], t[3], t[4]
                if tx0 < gx0:
                    gx0 = tx0
                if ty0 < gy0:
                    gy0 = ty0
                if tx1 > gx1:
                    gx1 = tx1
                if ty1 > gy1:
                    gy1 = ty1
            text = "".join(parts).strip()
            if not text or gx1 <= gx0 or gy1 <= gy0:
                continue
            pdf_box = BBox(gx0, gy0, gx1, gy1, CoordinateSpace.PDF_USER)
            norm_box = pdf_box.normalize(pw, ph)
            lines.append(
                PdfLineEvidence(
                    page=pg1,
                    text=text,
                    bbox=norm_box,
                    source_bbox_pdf=pdf_box,
                    direction=first[7],
                    source="pdf_span_line",
                )
            )
        return tuple(lines)

    def _cache_put(self, cache: OrderedDict[int, Any], key: int, value: Any) -> None:
        cache[key] = value
        cache.move_to_end(key)
        while len(cache) > _MAX_PAGE_CACHE:
            cache.popitem(last=False)

    def extract_page_spans(self, page_index: int) -> tuple[PdfCharSpan, ...]:
        self._check_page_index(page_index)
        cached = self._spans_cache.get(page_index)
        if cached is not None:
            self._spans_cache.move_to_end(page_index)
            return cached
        chars, disp_w, disp_h = self._extract_raw_chars(page_index)
        spans = self._spans_from_raw_chars(chars)
        self._cache_put(self._spans_cache, page_index, spans)
        if page_index not in self._lines_cache:
            lines = self._lines_from_raw_chars(chars, page_index, disp_w, disp_h)
            self._cache_put(self._lines_cache, page_index, lines)
        return spans

    def extract_page_lines(self, page_index: int) -> tuple[PdfLineEvidence, ...]:
        self._check_page_index(page_index)
        cached = self._lines_cache.get(page_index)
        if cached is not None:
            self._lines_cache.move_to_end(page_index)
            return cached
        chars, disp_w, disp_h = self._extract_raw_chars(page_index)
        lines = self._lines_from_raw_chars(chars, page_index, disp_w, disp_h)
        self._cache_put(self._lines_cache, page_index, lines)
        if page_index not in self._spans_cache:
            spans = self._spans_from_raw_chars(chars)
            self._cache_put(self._spans_cache, page_index, spans)
        return lines

    def extract_page_words(
        self, page_index: int, clip: BBox | None = None
    ) -> tuple[tuple[BBox, str], ...]:
        self._check_page_index(page_index)
        cached = self._words_cache.get(page_index)
        if cached is not None:
            self._words_cache.move_to_end(page_index)
            all_words = cached
            disp_w, disp_h = self.page_size(page_index)
        else:
            chars, disp_w, disp_h = self._extract_raw_chars(page_index)
            if not chars:
                all_words = ()
            else:
                words: list[tuple[BBox, str]] = []
                cur_chars: list[str] = []
                wx0 = wy0 = wx1 = wy1 = 0.0

                def _flush() -> None:
                    nonlocal cur_chars
                    if cur_chars:
                        txt = "".join(cur_chars).strip()
                        if txt and wx1 > wx0 and wy1 > wy0:
                            words.append((BBox(wx0, wy0, wx1, wy1, CoordinateSpace.PDF_USER), txt))
                        cur_chars = []

                for ch, x0, y0, x1, y1, fs, _, _ in chars:
                    if ch.isspace():
                        _flush()
                        continue
                    if not cur_chars:
                        cur_chars = [ch]
                        wx0, wy0, wx1, wy1 = x0, y0, x1, y1
                        continue
                    tol_y = 3.0 if fs * 0.5 < 3.0 else fs * 0.5
                    same_line = abs(y0 - wy0) <= tol_y
                    gap_x = x0 - wx1
                    max_gap = 2.2 if fs * 0.25 < 2.2 else fs * 0.25
                    if same_line and -2.0 <= gap_x <= max_gap:
                        cur_chars.append(ch)
                        if x0 < wx0:
                            wx0 = x0
                        if y0 < wy0:
                            wy0 = y0
                        if x1 > wx1:
                            wx1 = x1
                        if y1 > wy1:
                            wy1 = y1
                    else:
                        _flush()
                        cur_chars = [ch]
                        wx0, wy0, wx1, wy1 = x0, y0, x1, y1

                _flush()
                all_words = tuple(words)
            self._cache_put(self._words_cache, page_index, all_words)

        if clip is None or not all_words:
            return all_words

        if clip.space == CoordinateSpace.PAGE_NORMALIZED:
            clip_pdf = clip.denormalize(CoordinateSpace.PDF_USER, disp_w, disp_h)
        elif clip.space == CoordinateSpace.PDF_USER:
            clip_pdf = clip
        else:
            raise ValueError(f"Unsupported clip CoordinateSpace: {clip.space.value!r}")
        cx0, cy0, cx1, cy1 = clip_pdf.x0, clip_pdf.y0, clip_pdf.x1, clip_pdf.y1
        if cx1 <= cx0 or cy1 <= cy0:
            return ()
        return tuple(
            (wb, txt)
            for wb, txt in all_words
            if wb.x0 < cx1 and wb.x1 > cx0 and wb.y0 < cy1 and wb.y1 > cy0
        )

    def extract_page_text_blocks(self, page_index: int) -> tuple[tuple[BBox, str], ...]:
        lines = self.extract_page_lines(page_index)
        if not lines:
            return ()
        blocks: list[tuple[BBox, str]] = []
        cur_lines: list[str] = []
        cur_box: BBox | None = None
        for ln in lines:
            sb = ln.source_bbox_pdf
            if sb is None:
                continue
            if cur_box is None:
                cur_box = sb
                cur_lines = [ln.text]
                continue
            v_gap = sb.y0 - cur_box.y1
            x_overlap = min(sb.x1, cur_box.x1) - max(sb.x0, cur_box.x0)
            if -4.0 <= v_gap <= 14.0 and x_overlap > 0.0:
                cur_box = cur_box.union(sb)
                cur_lines.append(ln.text)
            else:
                blocks.append((cur_box, "\n".join(cur_lines)))
                cur_box = sb
                cur_lines = [ln.text]
        if cur_box is not None:
            blocks.append((cur_box, "\n".join(cur_lines)))
        return tuple(blocks)

    def extract_page_vectors(self, page_index: int) -> PageVectorLayout:
        cached = self._vectors_cache.get(page_index)
        if cached is not None:
            self._vectors_cache.move_to_end(page_index)
            return cached
        layout, _ = self._walk_page_objects(page_index, collect_vectors=True, collect_images=False)
        assert layout is not None
        self._cache_put(self._vectors_cache, page_index, layout)
        return layout

    def extract_page_images(self, page_index: int) -> tuple[PdfImageObj, ...]:
        """Extract native PDF image placements via recursive Form walk (VOE P0-B, additive-only).

        Never rasterizes or decodes pixels: bounds come from FPDFPageObj_GetBounds
        composed with ancestor Form CTMs, then mapped through the exact CropBox
        and page rotation into PAGE_NORMALIZED (same convention as extract_page_vectors).
        Delegates to _walk_page_objects so dense pages can be walked once.
        """
        cached = self._images_cache.get(page_index)
        if cached is not None:
            self._images_cache.move_to_end(page_index)
            return cached
        _, images = self._walk_page_objects(page_index, collect_vectors=False, collect_images=True)
        assert images is not None
        self._cache_put(self._images_cache, page_index, images)
        return images

    def extract_page_vectors_and_images(
        self, page_index: int
    ) -> tuple[PageVectorLayout, tuple[PdfImageObj, ...]]:
        """Single-pass combined walk; outputs identical to the separate calls."""
        layout_cached = self._vectors_cache.get(page_index)
        images_cached = self._images_cache.get(page_index)
        if layout_cached is not None and images_cached is not None:
            self._vectors_cache.move_to_end(page_index)
            self._images_cache.move_to_end(page_index)
            return (layout_cached, images_cached)
        layout, images = self._walk_page_objects(
            page_index,
            collect_vectors=layout_cached is None,
            collect_images=images_cached is None,
        )
        if layout is not None:
            self._cache_put(self._vectors_cache, page_index, layout)
        else:
            layout = layout_cached
        if images is not None:
            self._cache_put(self._images_cache, page_index, images)
        else:
            images = images_cached
        assert layout is not None and images is not None
        return (layout, images)

    def _walk_page_objects(
        self, page_index: int, *, collect_vectors: bool, collect_images: bool
    ) -> tuple[PageVectorLayout | None, tuple[PdfImageObj, ...] | None]:
        # One recursive walk; vectors use _page_geom CropBox, images use live
        # get_cropbox() (legacy semantics preserved exactly in both modes).
        disp_w, disp_h, rot, crop = self._page_geom(page_index)
        crop_x0, crop_y0, crop_x1, crop_y1 = crop
        unrot_w = max(1.0, crop_x1 - crop_x0)
        unrot_h = max(1.0, crop_y1 - crop_y0)

        page = self._doc[page_index]
        # Live CropBox for images only (legacy extract_page_images semantics).
        img_crop_x0 = img_crop_y0 = 0.0
        img_crop_x1, img_crop_y1 = crop_x1, crop_y1
        if collect_images:
            try:
                _cb = page.get_cropbox()
                img_crop_x0, img_crop_y0 = float(_cb[0]), float(_cb[1])
                img_crop_x1, img_crop_y1 = float(_cb[2]), float(_cb[3])
            except Exception:
                _unrot_w0, _unrot_h0 = (disp_h, disp_w) if rot in (90, 270) else (disp_w, disp_h)
                img_crop_x0, img_crop_y0, img_crop_x1, img_crop_y1 = 0.0, 0.0, _unrot_w0, _unrot_h0
        img_unrot_w = max(1.0, img_crop_x1 - img_crop_x0)
        img_unrot_h = max(1.0, img_crop_y1 - img_crop_y0)
        raw_items: list[dict[str, Any]] = []
        image_results: list[PdfImageObj] = []
        l_val = ctypes.c_float()
        b_val = ctypes.c_float()
        r_val = ctypes.c_float()
        t_val = ctypes.c_float()
        sw = ctypes.c_float()
        fill_mode = ctypes.c_int()
        stroke_flag = ctypes.c_int()
        cr = ctypes.c_uint()
        cg = ctypes.c_uint()
        cb_col = ctypes.c_uint()
        ca = ctypes.c_uint()
        px_w = ctypes.c_uint()
        px_h = ctypes.c_uint()
        fmat = pdfium_c.FS_MATRIX()

        byref_l = ctypes.byref(l_val)
        byref_b = ctypes.byref(b_val)
        byref_r = ctypes.byref(r_val)
        byref_t = ctypes.byref(t_val)
        byref_sw = ctypes.byref(sw)
        byref_fm = ctypes.byref(fill_mode)
        byref_sf = ctypes.byref(stroke_flag)
        byref_cr = ctypes.byref(cr)
        byref_cg = ctypes.byref(cg)
        byref_cb = ctypes.byref(cb_col)
        byref_ca = ctypes.byref(ca)
        byref_pw = ctypes.byref(px_w)
        byref_ph = ctypes.byref(px_h)

        get_type = pdfium_c.FPDFPageObj_GetType
        get_mat = pdfium_c.FPDFPageObj_GetMatrix
        count_form = pdfium_c.FPDFFormObj_CountObjects
        get_form_obj = pdfium_c.FPDFFormObj_GetObject
        get_draw_mode = pdfium_c.FPDFPath_GetDrawMode
        get_bounds = pdfium_c.FPDFPageObj_GetBounds
        get_sw = pdfium_c.FPDFPageObj_GetStrokeWidth
        get_fill_color = pdfium_c.FPDFPageObj_GetFillColor
        get_stroke_color = pdfium_c.FPDFPageObj_GetStrokeColor
        get_dash_cnt = pdfium_c.FPDFPageObj_GetDashCount
        get_pixel_size = getattr(pdfium_c, "FPDFImageObj_GetImagePixelSize", None)
        form_type = pdfium_c.FPDF_PAGEOBJ_FORM
        path_type = pdfium_c.FPDF_PAGEOBJ_PATH
        image_type = pdfium_c.FPDF_PAGEOBJ_IMAGE

        def _collect_image(
            obj: Any,
            ctm: tuple[float, float, float, float, float, float],
            depth: int,
            path_sig: str,
        ) -> None:
            if not get_bounds(obj, byref_l, byref_b, byref_r, byref_t):
                return
            x0, y0, x1, y1 = _transform_bounds_to_top_left(
                l_val.value,
                b_val.value,
                r_val.value,
                t_val.value,
                ctm,
                img_crop_x0,
                img_crop_y0,
                img_unrot_w,
                img_unrot_h,
                rot,
            )
            raw = BBox(
                x0 / max(1.0, disp_w),
                y0 / max(1.0, disp_h),
                x1 / max(1.0, disp_w),
                y1 / max(1.0, disp_h),
                CoordinateSpace.PAGE_NORMALIZED,
            )
            # ponytail: visible_bbox clamps to CropBox-normalized [0, 1]; clip-path bounds skipped
            # (FPDFClipPath has no bounds API; add segment walk only if a clipped case needs it).
            visible = raw.clamped()
            if visible.is_empty:
                return
            if get_mat(obj, fmat):
                own = (fmat.a, fmat.b, fmat.c, fmat.d, fmat.e, fmat.f)
            else:
                own = (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)
            width_px = 0
            height_px = 0
            if get_pixel_size is not None:
                px_w.value = 0
                px_h.value = 0
                get_pixel_size(obj, byref_pw, byref_ph)
                width_px = int(px_w.value)
                height_px = int(px_h.value)
            image_results.append(
                PdfImageObj(
                    source_obj_id=f"p{page_index + 1}_img_{path_sig}",
                    page=page_index,
                    raw_bbox=raw,
                    visible_bbox=visible,
                    ctm=_compose_ctm(ctm, own),
                    width_px=width_px,
                    height_px=height_px,
                    form_depth=depth,
                    is_clipped=visible != raw,
                    digest=None,
                )
            )

        def _walk_obj(
            obj: Any,
            ctm: tuple[float, float, float, float, float, float],
            depth: int,
            path_sig: str,
        ) -> None:
            if not obj or depth > 8:
                return
            otype = int(get_type(obj))
            if otype == form_type:
                if get_mat(obj, fmat):
                    nctm = _compose_ctm(
                        ctm,
                        (fmat.a, fmat.b, fmat.c, fmat.d, fmat.e, fmat.f),
                    )
                else:
                    nctm = ctm
                cnt = int(count_form(obj))
                for j in range(cnt):
                    _walk_obj(get_form_obj(obj, j), nctm, depth + 1, f"{path_sig}.{j}")
                return
            if otype == image_type and collect_images:
                _collect_image(obj, ctm, depth, path_sig)
                return
            if otype != path_type or not collect_vectors:
                return
            fill_mode.value = 0
            stroke_flag.value = 0
            get_draw_mode(obj, byref_fm, byref_sf)
            is_filled = fill_mode.value != 0
            is_stroked = stroke_flag.value != 0
            if not is_filled and not is_stroked:
                return
            if not get_bounds(obj, byref_l, byref_b, byref_r, byref_t):
                return
            rect = _transform_bounds_to_top_left(
                l_val.value,
                b_val.value,
                r_val.value,
                t_val.value,
                ctm,
                crop_x0,
                crop_y0,
                unrot_w,
                unrot_h,
                rot,
            )
            sw.value = 0.0
            if is_stroked:
                get_sw(obj, byref_sw)
            stroke_w = float(sw.value) if is_stroked else 0.0
            fill_color: int | None = None
            if is_filled and get_fill_color(obj, byref_cr, byref_cg, byref_cb, byref_ca):
                if ca.value == 0:
                    is_filled = False
                elif cr.value >= 248 and cg.value >= 248 and cb_col.value >= 248 and not is_stroked:
                    # Near-white background fill with no stroke
                    is_filled = False
                else:
                    fill_color = (int(cr.value) << 16) | (int(cg.value) << 8) | int(cb_col.value)
            stroke_color: int | None = None
            if is_stroked and get_stroke_color(obj, byref_cr, byref_cg, byref_cb, byref_ca):
                if ca.value == 0:
                    is_stroked = False
                else:
                    stroke_color = (int(cr.value) << 16) | (int(cg.value) << 8) | int(cb_col.value)
            if not is_filled and not is_stroked:
                return
            dash_cnt = int(get_dash_cnt(obj))
            raw_items.append(
                {
                    "rect": rect,
                    "stroke_width": stroke_w,
                    "is_dashed": dash_cnt > 0,
                    "is_filled": is_filled,
                    "is_stroked": is_stroked,
                    "fill_color": fill_color,
                    "stroke_color": stroke_color,
                }
            )

        try:
            nobj = int(pdfium_c.FPDFPage_CountObjects(page))
            identity = (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)
            for idx in range(nobj):
                _walk_obj(pdfium_c.FPDFPage_GetObject(page, idx), identity, 0, str(idx))
        finally:
            page.close()

        layout = (
            distill_page_vector_layout(page_index + 1, raw_items, disp_w, disp_h)
            if collect_vectors
            else None
        )
        return (layout, tuple(image_results) if collect_images else None)

    def extract_native_hints(self) -> PdfNativeHints:
        if self._closed:
            raise RuntimeError("PdfiumDocumentHandle is already closed")
        if self._native_hints_loaded and self._native_hints_cache is not None:
            return self._native_hints_cache
        n_pgs = len(self._doc)
        if n_pgs <= 0:
            self._native_hints_cache = PdfNativeHints()
            self._native_hints_loaded = True
            return self._native_hints_cache

        # 1. TOC via FPDFBookmark (pypdfium2 get_toc)
        toc: list[tuple[int, str, int]] = []
        try:
            for item in self._doc.get_toc():
                dest = item.get_dest()
                pg_idx = dest.get_index() if dest is not None else None
                if pg_idx is None or pg_idx < 0:
                    continue
                toc.append((int(item.level) + 1, str(item.get_title() or ""), int(pg_idx) + 1))
        except Exception:
            toc = []

        # 2. Named Destinations via FPDF_CountNamedDests / FPDF_GetNamedDest
        named_dests: dict[str, dict[str, int]] = {}
        try:
            nd_cnt = int(pdfium_c.FPDF_CountNamedDests(self._doc))
            buflen = ctypes.c_long(0)
            for idx in range(nd_cnt):
                buflen.value = 0
                pdfium_c.FPDF_GetNamedDest(self._doc, idx, None, ctypes.byref(buflen))
                if buflen.value <= 0:
                    continue
                buf = ctypes.create_string_buffer(buflen.value)
                dest = pdfium_c.FPDF_GetNamedDest(self._doc, idx, buf, ctypes.byref(buflen))
                if not dest:
                    continue
                name = buf.raw[: buflen.value].decode("utf-16-le", errors="ignore").rstrip("\x00")
                pg_idx = int(pdfium_c.FPDFDest_GetDestPageIndex(self._doc, dest))
                if name and pg_idx >= 0:
                    named_dests[name] = {"page": pg_idx}
        except Exception:
            named_dests = {}

        # 3. Repeating small image placements (recursive Form + Image walk with content digest)
        img_placements: dict[int, list[tuple[int, tuple[float, float, float, float], float]]] = defaultdict(list)
        l_val = ctypes.c_float()
        b_val = ctypes.c_float()
        r_val = ctypes.c_float()
        t_val = ctypes.c_float()
        px_w = ctypes.c_uint()
        px_h = ctypes.c_uint()
        fmat = pdfium_c.FS_MATRIX()

        def _walk_images(
            obj: Any,
            ctm: tuple[float, float, float, float, float, float],
            depth: int,
            *,
            pno: int,
            disp_w: float,
            disp_h: float,
            rot: int,
            crop_x0: float,
            crop_y0: float,
            unrot_w: float,
            unrot_h: float,
        ) -> None:
            if not obj or depth > 6:
                return
            otype = int(pdfium_c.FPDFPageObj_GetType(obj))
            if otype == pdfium_c.FPDF_PAGEOBJ_FORM:
                if pdfium_c.FPDFPageObj_GetMatrix(obj, fmat):
                    nctm = _compose_ctm(
                        ctm, (fmat.a, fmat.b, fmat.c, fmat.d, fmat.e, fmat.f)
                    )
                else:
                    nctm = ctm
                for j in range(int(pdfium_c.FPDFFormObj_CountObjects(obj))):
                    _walk_images(
                        pdfium_c.FPDFFormObj_GetObject(obj, j),
                        nctm,
                        depth + 1,
                        pno=pno,
                        disp_w=disp_w,
                        disp_h=disp_h,
                        rot=rot,
                        crop_x0=crop_x0,
                        crop_y0=crop_y0,
                        unrot_w=unrot_w,
                        unrot_h=unrot_h,
                    )
                return
            if otype != pdfium_c.FPDF_PAGEOBJ_IMAGE:
                return
            if not pdfium_c.FPDFPageObj_GetBounds(
                obj, ctypes.byref(l_val), ctypes.byref(b_val), ctypes.byref(r_val), ctypes.byref(t_val)
            ):
                return
            x0, y0, x1, y1 = _transform_bounds_to_top_left(
                l_val.value,
                b_val.value,
                r_val.value,
                t_val.value,
                ctm,
                crop_x0,
                crop_y0,
                unrot_w,
                unrot_h,
                rot,
            )
            nx0 = max(0.0, min(1.0, x0 / max(1.0, disp_w)))
            ny0 = max(0.0, min(1.0, y0 / max(1.0, disp_h)))
            nx1 = max(nx0, min(1.0, x1 / max(1.0, disp_w)))
            ny1 = max(ny0, min(1.0, y1 / max(1.0, disp_h)))
            area = (nx1 - nx0) * (ny1 - ny0)
            if area <= 0.0 or area >= 0.06:
                return
            px_w.value = 0
            px_h.value = 0
            pdfium_c.FPDFImageObj_GetImagePixelSize(obj, ctypes.byref(px_w), ctypes.byref(px_h))
            raw_len = int(pdfium_c.FPDFImageObj_GetImageDataRaw(obj, None, 0))
            h = hashlib.sha1()
            h.update(f"{px_w.value}x{px_h.value}:{raw_len}".encode("ascii"))
            if 0 < raw_len <= 131072:
                ibuf = ctypes.create_string_buffer(raw_len)
                got = int(pdfium_c.FPDFImageObj_GetImageDataRaw(obj, ibuf, raw_len))
                if got > 0:
                    h.update(ibuf.raw[:got])
            img_key = int.from_bytes(h.digest()[:8], "big")
            img_placements[img_key].append((pno + 1, (nx0, ny0, nx1, ny1), area))

        for pno in range(n_pgs):
            disp_w, disp_h, rot, crop = self._page_geom(pno)
            crop_x0, crop_y0, crop_x1, crop_y1 = crop
            unrot_w = max(1.0, crop_x1 - crop_x0)
            unrot_h = max(1.0, crop_y1 - crop_y0)
            page = self._doc[pno]

            try:
                for idx in range(int(pdfium_c.FPDFPage_CountObjects(page))):
                    _walk_images(
                        pdfium_c.FPDFPage_GetObject(page, idx),
                        (1.0, 0.0, 0.0, 1.0, 0.0, 0.0),
                        0,
                        pno=pno,
                        disp_w=disp_w,
                        disp_h=disp_h,
                        rot=rot,
                        crop_x0=crop_x0,
                        crop_y0=crop_y0,
                        unrot_w=unrot_w,
                        unrot_h=unrot_h,
                    )
            finally:
                page.close()

        hints = sanitize_native_hints(toc, named_dests, img_placements, total_pages=n_pgs)
        self._native_hints_cache = hints
        self._native_hints_loaded = True
        return hints

    def render_page_rgb(
        self,
        page_index: int,
        *,
        dpi: float = 150.0,
        target_size: tuple[int, int] | None = None,
    ) -> Image.Image:
        disp_w, disp_h, rot, _ = self._page_geom(page_index)
        page = self._doc[page_index]
        try:
            if target_size is not None:
                tw, th = max(1, int(target_size[0])), max(1, int(target_size[1]))
                sx = tw / max(1.0, disp_w)
                sy = th / max(1.0, disp_h)
                bm = page.render(
                    scale=min(sx, sy),
                    rev_byteorder=True,
                    force_bitmap_format=pdfium_c.FPDFBitmap_BGR,
                )
                img = bm.to_pil()
                if img.mode != "RGB":
                    img = img.convert("RGB")
                if img.size != (tw, th):
                    img = img.resize((tw, th), Image.Resampling.BILINEAR)
                return img

            scale = float(dpi) / 72.0
            px_w = max(1, math.ceil(disp_w * scale - _CROP_ROUND_EPS))
            px_h = max(1, math.ceil(disp_h * scale - _CROP_ROUND_EPS))
            bitmap = pdfium.PdfBitmap.new_native(
                px_w,
                px_h,
                format=pdfium_c.FPDFBitmap_BGR,
                rev_byteorder=True,
            )
            bitmap.fill_rect((255, 255, 255, 255), 0, 0, px_w, px_h)
            flags = pdfium_c.FPDF_ANNOT
            pdfium_c.FPDF_RenderPageBitmap(bitmap, page, 0, 0, px_w, px_h, 0, flags)
            img = bitmap.to_pil()
            return img if img.mode == "RGB" else img.convert("RGB")
        finally:
            page.close()

    def crop_region_rgb(
        self,
        page_index: int,
        bbox: BBox,
        *,
        dpi: float = 200.0,
    ) -> Image.Image:
        disp_w, disp_h, _, _ = self._page_geom(page_index)
        if bbox.space == CoordinateSpace.PAGE_NORMALIZED:
            pdf_box = bbox.denormalize(CoordinateSpace.PDF_USER, disp_w, disp_h)
        elif bbox.space == CoordinateSpace.PDF_USER:
            pdf_box = bbox
        else:
            raise ValueError(f"Unsupported crop CoordinateSpace: {bbox.space.value!r}")

        clamped = pdf_box.clamped(0.0, 0.0, disp_w, disp_h)
        if clamped.is_empty:
            return Image.new("RGB", (1, 1), (255, 255, 255))

        scale = float(dpi) / 72.0
        full_w = max(1, math.ceil(disp_w * scale - _CROP_ROUND_EPS))
        full_h = max(1, math.ceil(disp_h * scale - _CROP_ROUND_EPS))
        px_x0 = math.floor(clamped.x0 * scale + _CROP_ROUND_EPS)
        px_y0 = math.floor(clamped.y0 * scale + _CROP_ROUND_EPS)
        px_x1 = math.ceil(clamped.x1 * scale - _CROP_ROUND_EPS)
        px_y1 = math.ceil(clamped.y1 * scale - _CROP_ROUND_EPS)
        crop_w = max(1, px_x1 - px_x0)
        crop_h = max(1, px_y1 - px_y0)

        page = self._doc[page_index]
        try:
            bitmap = pdfium.PdfBitmap.new_native(
                crop_w,
                crop_h,
                format=pdfium_c.FPDFBitmap_BGR,
                rev_byteorder=True,
            )
            bitmap.fill_rect((255, 255, 255, 255), 0, 0, crop_w, crop_h)
            pdfium_c.FPDF_RenderPageBitmap(
                bitmap,
                page,
                -px_x0,
                -px_y0,
                full_w,
                full_h,
                0,
                pdfium_c.FPDF_ANNOT,
            )
            img = bitmap.to_pil()
            return img if img.mode == "RGB" else img.convert("RGB")
        finally:
            page.close()

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._raw_chars_cache.clear()
            self._spans_cache.clear()
            self._lines_cache.clear()
            self._words_cache.clear()
            self._vectors_cache.clear()
            self._native_hints_cache = None
            self._native_hints_loaded = False
            self._doc.close()

    def __enter__(self) -> PdfiumDocumentHandle:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


class PdfiumBackend:
    """Default Apache-2.0 PDF backend backed by pypdfium2 + pypdfium2.raw."""

    @property
    def name(self) -> str:
        return "pdfium"

    def open(self, pdf_path: str | Path) -> PdfDocumentHandle:
        return PdfiumDocumentHandle(pdf_path)


assert isinstance(PdfiumBackend(), PdfBackend)
