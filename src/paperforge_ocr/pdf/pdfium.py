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
from collections import defaultdict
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

_CROP_ROUND_EPS = 1e-6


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
    corners = (
        (l_val, b_val),
        (r_val, b_val),
        (r_val, t_val),
        (l_val, t_val),
    )
    a, b, c, d, e, f = ctm
    txs: list[float] = []
    tys: list[float] = []
    for x, y in corners:
        ux = a * x + c * y + e - crop_x0
        uy = b * x + d * y + f - crop_y0
        txs.append(ux)
        tys.append(uy)
    x0 = min(txs)
    x1 = max(txs)
    y0_bot = min(tys)
    y1_bot = max(tys)
    # Flip PDF bottom-left Y to top-left Y
    box = BBox(x0, unrot_h - y1_bot, x1, unrot_h - y0_bot, CoordinateSpace.PDF_USER)
    if rotation % 360 != 0:
        box = box.rotate_cw(rotation, unrot_w, unrot_h)
    return box.to_tuple()


class PdfiumDocumentHandle:
    """Single-open pypdfium2 document handle implementing PdfDocumentHandle."""

    def __init__(self, pdf_path: str | Path) -> None:
        self._path = Path(pdf_path)
        self._doc = pdfium.PdfDocument(str(self._path))
        self._closed = False
        self._size_cache: dict[int, tuple[float, float]] = {}
        self._rot_cache: dict[int, int] = {}
        self._crop_cache: dict[int, tuple[float, float, float, float]] = {}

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

    def _extract_chars_and_spans(
        self, page_index: int
    ) -> tuple[list[tuple[str, float, float, float, float, PdfCharSpan, tuple[float, float]]], float, float]:
        disp_w, disp_h, rot, crop = self._page_geom(page_index)
        crop_x0, crop_y0, crop_x1, crop_y1 = crop
        unrot_w = max(1.0, crop_x1 - crop_x0)
        unrot_h = max(1.0, crop_y1 - crop_y0)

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

            # Optimization 2: FPDFText_GetTextObject pointer cache
            obj_cache: dict[int, tuple[str, int, bool, bool, int]] = {}
            out: list[tuple[str, float, float, float, float, PdfCharSpan, tuple[float, float]]] = []

            for i in range(nchars):
                ucode = int(pdfium_c.FPDFText_GetUnicode(tp, i))
                if ucode <= 0 or 0xD800 <= ucode <= 0xDFFF or ucode > 0x10FFFF:
                    continue
                ch = chr(ucode)
                if ch in ("\r", "\n", "\x00"):
                    continue

                if not pdfium_c.FPDFText_GetCharBox(
                    tp,
                    i,
                    ctypes.byref(c_left),
                    ctypes.byref(c_right),
                    ctypes.byref(c_bottom),
                    ctypes.byref(c_top),
                ):
                    continue

                x0, y0, x1, y1 = _transform_bounds_to_top_left(
                    c_left.value,
                    c_bottom.value,
                    c_right.value,
                    c_top.value,
                    (1.0, 0.0, 0.0, 1.0, 0.0, 0.0),
                    crop_x0,
                    crop_y0,
                    unrot_w,
                    unrot_h,
                    rot,
                )

                # Optimization 1: TeX font-size matrix scaling
                fs = float(pdfium_c.FPDFText_GetFontSize(tp, i))
                direction = (1.0, 0.0)
                if pdfium_c.FPDFText_GetMatrix(tp, i, mat):
                    scale = math.hypot(mat.c, mat.d)
                    if scale <= 0.0:
                        scale = math.hypot(mat.a, mat.b)
                    if scale > 0.0:
                        fs *= scale
                    d_len = math.hypot(mat.a, mat.b)
                    if d_len > 1e-6:
                        direction = (round(mat.a / d_len, 4), round(-mat.b / d_len, 4))

                tobj = pdfium_c.FPDFText_GetTextObject(tp, i)
                ptr = ctypes.cast(tobj, ctypes.c_void_p).value or 0
                cached = obj_cache.get(ptr)
                if cached is None:
                    fname = ""
                    fflags = 0
                    fweight = 0
                    italic_angle = 0
                    color = 0
                    if tobj:
                        font = pdfium_c.FPDFTextObj_GetFont(tobj)
                        if font:
                            blen = int(pdfium_c.FPDFFont_GetBaseFontName(font, font_buf, 256))
                            if blen > 0:
                                raw_name = font_buf.value.decode("utf-8", errors="replace")
                                fname = strip_font_subset_prefix(raw_name)
                            fflags = int(pdfium_c.FPDFFont_GetFlags(font))
                            fweight = int(pdfium_c.FPDFFont_GetWeight(font))
                            ia.value = 0
                            if pdfium_c.FPDFFont_GetItalicAngle(font, ctypes.byref(ia)):
                                italic_angle = int(ia.value)
                        if pdfium_c.FPDFPageObj_GetFillColor(
                            tobj,
                            ctypes.byref(cr),
                            ctypes.byref(cg),
                            ctypes.byref(cb_col),
                            ctypes.byref(ca),
                        ):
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

                fname, pymupdf_flags, is_bold, is_italic, color = cached
                span = PdfCharSpan(
                    text=ch,
                    size=fs,
                    font=fname,
                    flags=pymupdf_flags,
                    color=color,
                    bbox=BBox(x0, y0, x1, y1, CoordinateSpace.PDF_USER),
                    direction=direction,
                    wmode=0,
                    is_bold=is_bold,
                    is_italic=is_italic,
                )
                out.append((ch, x0, y0, x1, y1, span, direction))
            return out, disp_w, disp_h
        finally:
            tp.close()
            page.close()

    def extract_page_spans(self, page_index: int) -> tuple[PdfCharSpan, ...]:
        chars, _, _ = self._extract_chars_and_spans(page_index)
        if not chars:
            return ()
        # Coalesce adjacent characters with identical styling on the same line into spans
        merged: list[PdfCharSpan] = []
        cur_text: list[str] = []
        cur_span: PdfCharSpan | None = None
        cur_x0 = cur_y0 = cur_x1 = cur_y1 = 0.0

        for ch, x0, y0, x1, y1, sp, _dir in chars:
            if ch.isspace():
                if cur_span is not None:
                    is_synthetic_space = (x1 <= x0 and y1 <= y0)
                    tol_y = max(4.0, cur_span.size * 0.6)
                    same_line = (
                        abs(y1 - cur_y1) <= tol_y
                        or abs(y0 - cur_y0) <= tol_y
                        or (y0 <= cur_y1 + 1.0 and y1 >= cur_y0 - 1.0)
                    )
                    close_x = (x0 - cur_x1) <= max(6.0, cur_span.size * 1.5) and x0 >= cur_x0 - 2.0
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
                                size=cur_span.size,
                                font=cur_span.font,
                                flags=cur_span.flags,
                                color=cur_span.color,
                                bbox=BBox(cur_x0, cur_y0, cur_x1, cur_y1, CoordinateSpace.PDF_USER),
                                direction=cur_span.direction,
                                wmode=0,
                                is_bold=cur_span.is_bold,
                                is_italic=cur_span.is_italic,
                            )
                        )
                    cur_span = None
                    cur_text = []
                continue
            if cur_span is None:
                cur_text = [ch]
                cur_span = sp
                cur_x0, cur_y0, cur_x1, cur_y1 = x0, y0, x1, y1
                continue

            same_style = (
                cur_span.font == sp.font
                and cur_span.flags == sp.flags
                and cur_span.color == sp.color
                and abs(cur_span.size - sp.size) <= 0.05
            )
            tol_y = max(3.0, cur_span.size * 0.5)
            same_line = (
                abs(y1 - cur_y1) <= tol_y
                or abs(y0 - cur_y0) <= tol_y
                or (y0 <= cur_y1 + 1.0 and y1 >= cur_y0 - 1.0)
            )
            close_x = (x0 - cur_x1) <= max(4.0, cur_span.size * 1.2) and x0 >= cur_x0 - 2.0
            if same_style and same_line and close_x:
                cur_text.append(ch)
                cur_x0 = min(cur_x0, x0)
                cur_y0 = min(cur_y0, y0)
                cur_x1 = max(cur_x1, x1)
                cur_y1 = max(cur_y1, y1)
            else:
                txt = "".join(cur_text)
                if txt.strip():
                    merged.append(
                        PdfCharSpan(
                            text=txt,
                            size=cur_span.size,
                            font=cur_span.font,
                            flags=cur_span.flags,
                            color=cur_span.color,
                            bbox=BBox(cur_x0, cur_y0, cur_x1, cur_y1, CoordinateSpace.PDF_USER),
                            direction=cur_span.direction,
                            wmode=0,
                            is_bold=cur_span.is_bold,
                            is_italic=cur_span.is_italic,
                        )
                    )
                cur_text = [ch]
                cur_span = sp
                cur_x0, cur_y0, cur_x1, cur_y1 = x0, y0, x1, y1

        if cur_span is not None:
            txt = "".join(cur_text)
            if txt.strip():
                merged.append(
                    PdfCharSpan(
                        text=txt,
                        size=cur_span.size,
                        font=cur_span.font,
                        flags=cur_span.flags,
                        color=cur_span.color,
                        bbox=BBox(cur_x0, cur_y0, cur_x1, cur_y1, CoordinateSpace.PDF_USER),
                        direction=cur_span.direction,
                        wmode=0,
                        is_bold=cur_span.is_bold,
                        is_italic=cur_span.is_italic,
                    )
                )
        return tuple(merged)

    def extract_page_lines(self, page_index: int) -> tuple[PdfLineEvidence, ...]:
        chars, disp_w, disp_h = self._extract_chars_and_spans(page_index)
        if not chars:
            return ()
        pw = max(1.0, disp_w)
        ph = max(1.0, disp_h)

        # Group chars into horizontal lines by y-center proximity and x continuity
        line_groups: list[list[tuple[str, float, float, float, float, PdfCharSpan, tuple[float, float]]]] = []
        for item in chars:
            ch, x0, y0, x1, y1, sp, _dir = item
            if not ch.strip() and not line_groups:
                continue
            if not line_groups:
                line_groups.append([item])
                continue
            prev_group = line_groups[-1]
            _, px0, py0, px1, py1, psp, _ = prev_group[-1]
            py_mid = 0.5 * (py0 + py1)
            cy_mid = 0.5 * (y0 + y1)
            tol_y = max(3.0, psp.size * 0.5)
            # Split columns on large horizontal jump even at same y
            col_jump = abs(x0 - px1) > max(40.0, pw * 0.08) and x0 < px0
            if abs(cy_mid - py_mid) <= tol_y and not col_jump:
                prev_group.append(item)
            else:
                line_groups.append([item])

        lines: list[PdfLineEvidence] = []
        for grp in line_groups:
            text = "".join(t[0] for t in grp).strip()
            if not text:
                continue
            gx0 = min(t[1] for t in grp)
            gy0 = min(t[2] for t in grp)
            gx1 = max(t[3] for t in grp)
            gy1 = max(t[4] for t in grp)
            if gx1 <= gx0 or gy1 <= gy0:
                continue
            pdf_box = BBox(gx0, gy0, gx1, gy1, CoordinateSpace.PDF_USER)
            norm_box = pdf_box.normalize(pw, ph)
            lines.append(
                PdfLineEvidence(
                    page=page_index + 1,
                    text=text,
                    bbox=norm_box,
                    source_bbox_pdf=pdf_box,
                    direction=grp[0][6],
                    source="pdf_span_line",
                )
            )
        return tuple(lines)

    def extract_page_words(
        self, page_index: int, clip: BBox | None = None
    ) -> tuple[tuple[BBox, str], ...]:
        chars, disp_w, disp_h = self._extract_chars_and_spans(page_index)
        if not chars:
            return ()

        clip_pdf: BBox | None = None
        if clip is not None:
            if clip.space == CoordinateSpace.PAGE_NORMALIZED:
                clip_pdf = clip.denormalize(CoordinateSpace.PDF_USER, disp_w, disp_h)
            elif clip.space == CoordinateSpace.PDF_USER:
                clip_pdf = clip
            else:
                raise ValueError(f"Unsupported clip CoordinateSpace: {clip.space.value!r}")

        words: list[tuple[BBox, str]] = []
        cur_chars: list[str] = []
        wx0 = wy0 = wx1 = wy1 = 0.0

        def _flush() -> None:
            nonlocal cur_chars
            if cur_chars:
                txt = "".join(cur_chars).strip()
                if txt and wx1 > wx0 and wy1 > wy0:
                    wb = BBox(wx0, wy0, wx1, wy1, CoordinateSpace.PDF_USER)
                    if clip_pdf is None or wb.overlaps(clip_pdf):
                        words.append((wb, txt))
                cur_chars = []

        for ch, x0, y0, x1, y1, sp, _ in chars:
            if ch.isspace():
                _flush()
                continue
            if not cur_chars:
                cur_chars = [ch]
                wx0, wy0, wx1, wy1 = x0, y0, x1, y1
                continue
            same_line = abs(y0 - wy0) <= max(3.0, sp.size * 0.5)
            gap_x = x0 - wx1
            if same_line and -2.0 <= gap_x <= max(2.2, sp.size * 0.25):
                cur_chars.append(ch)
                wx0 = min(wx0, x0)
                wy0 = min(wy0, y0)
                wx1 = max(wx1, x1)
                wy1 = max(wy1, y1)
            else:
                _flush()
                cur_chars = [ch]
                wx0, wy0, wx1, wy1 = x0, y0, x1, y1

        _flush()
        return tuple(words)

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
        disp_w, disp_h, rot, crop = self._page_geom(page_index)
        crop_x0, crop_y0, crop_x1, crop_y1 = crop
        unrot_w = max(1.0, crop_x1 - crop_x0)
        unrot_h = max(1.0, crop_y1 - crop_y0)

        page = self._doc[page_index]
        raw_items: list[dict[str, Any]] = []
        l_val = ctypes.c_float()
        b_val = ctypes.c_float()
        r_val = ctypes.c_float()
        t_val = ctypes.c_float()
        sw = ctypes.c_float()
        fill_mode = ctypes.c_long()
        stroke_flag = ctypes.c_long()
        cr = ctypes.c_uint()
        cg = ctypes.c_uint()
        cb_col = ctypes.c_uint()
        ca = ctypes.c_uint()
        fmat = pdfium_c.FS_MATRIX()

        def _walk_obj(
            obj: Any,
            ctm: tuple[float, float, float, float, float, float],
            depth: int,
        ) -> None:
            if not obj or depth > 8:
                return
            otype = int(pdfium_c.FPDFPageObj_GetType(obj))
            if otype == pdfium_c.FPDF_PAGEOBJ_FORM:
                if pdfium_c.FPDFPageObj_GetMatrix(obj, fmat):
                    nctm = _compose_ctm(
                        ctm,
                        (fmat.a, fmat.b, fmat.c, fmat.d, fmat.e, fmat.f),
                    )
                else:
                    nctm = ctm
                cnt = int(pdfium_c.FPDFFormObj_CountObjects(obj))
                for j in range(cnt):
                    sub = pdfium_c.FPDFFormObj_GetObject(obj, j)
                    _walk_obj(sub, nctm, depth + 1)
                return

            if otype != pdfium_c.FPDF_PAGEOBJ_PATH:
                return

            fill_mode.value = 0
            stroke_flag.value = 0
            pdfium_c.FPDFPath_GetDrawMode(obj, ctypes.byref(fill_mode), ctypes.byref(stroke_flag))
            is_filled = fill_mode.value != 0
            is_stroked = stroke_flag.value != 0
            if not is_filled and not is_stroked:
                return

            if not pdfium_c.FPDFPageObj_GetBounds(
                obj,
                ctypes.byref(l_val),
                ctypes.byref(b_val),
                ctypes.byref(r_val),
                ctypes.byref(t_val),
            ):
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
                pdfium_c.FPDFPageObj_GetStrokeWidth(obj, ctypes.byref(sw))
            stroke_w = float(sw.value) if is_stroked else 0.0

            fill_color: int | None = None
            if is_filled and pdfium_c.FPDFPageObj_GetFillColor(
                obj, ctypes.byref(cr), ctypes.byref(cg), ctypes.byref(cb_col), ctypes.byref(ca)
            ):
                if ca.value == 0:
                    is_filled = False
                elif cr.value >= 248 and cg.value >= 248 and cb_col.value >= 248 and not is_stroked:
                    # Near-white background fill with no stroke
                    is_filled = False
                else:
                    fill_color = (int(cr.value) << 16) | (int(cg.value) << 8) | int(cb_col.value)

            stroke_color: int | None = None
            if is_stroked and pdfium_c.FPDFPageObj_GetStrokeColor(
                obj, ctypes.byref(cr), ctypes.byref(cg), ctypes.byref(cb_col), ctypes.byref(ca)
            ):
                if ca.value == 0:
                    is_stroked = False
                else:
                    stroke_color = (int(cr.value) << 16) | (int(cg.value) << 8) | int(cb_col.value)

            if not is_filled and not is_stroked:
                return

            dash_cnt = int(pdfium_c.FPDFPageObj_GetDashCount(obj))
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
                _walk_obj(pdfium_c.FPDFPage_GetObject(page, idx), identity, 0)
        finally:
            page.close()

        return distill_page_vector_layout(page_index + 1, raw_items, disp_w, disp_h)

    def extract_native_hints(self) -> PdfNativeHints:
        if self._closed:
            raise RuntimeError("PdfiumDocumentHandle is already closed")
        n_pgs = len(self._doc)
        if n_pgs <= 0:
            return PdfNativeHints()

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
        px_w = ctypes.c_ulong()
        px_h = ctypes.c_ulong()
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

        return sanitize_native_hints(toc, named_dests, img_placements, total_pages=n_pgs)

    def render_page_rgb(
        self,
        page_index: int,
        *,
        dpi: float = 150.0,
        target_size: tuple[int, int] | None = None,
    ) -> Image.Image:
        disp_w, disp_h, _, _ = self._page_geom(page_index)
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
                img = bm.to_pil().convert("RGB")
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
            return bitmap.to_pil().convert("RGB")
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
            return bitmap.to_pil().convert("RGB")
        finally:
            page.close()

    def close(self) -> None:
        if not self._closed:
            self._closed = True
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
