"""Optional PyMuPDF PDF backend adapter (lazy import; requires [pymupdf] extra)."""

from __future__ import annotations

import os
from collections import defaultdict
from contextlib import redirect_stderr
from pathlib import Path
from typing import TYPE_CHECKING, Any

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

if TYPE_CHECKING:
    from paperforge_ocr.voe.schema import PdfImageObj


class PyMuPDFDocumentHandle:
    """Optional PyMuPDF handle matching PdfDocumentHandle protocol."""

    def __init__(self, pdf_path: str | Path) -> None:
        import pymupdf

        self._pymupdf = pymupdf
        self._path = Path(pdf_path)
        with redirect_stderr(open(os.devnull, "w", encoding="utf-8")):
            self._doc = pymupdf.open(str(self._path))
        self._closed = False

    @property
    def page_count(self) -> int:
        return len(self._doc)

    def page_size(self, page_index: int) -> tuple[float, float]:
        rect = self._doc[page_index].rect
        return (float(rect.width), float(rect.height))

    def page_rotation(self, page_index: int) -> int:
        return int(self._doc[page_index].rotation) % 360

    def page_cropbox(self, page_index: int) -> BBox:
        rect = self._doc[page_index].rect
        return BBox(0.0, 0.0, float(rect.width), float(rect.height), CoordinateSpace.PDF_USER)

    def extract_page_spans(self, page_index: int) -> tuple[PdfCharSpan, ...]:
        page = self._doc[page_index]
        rawdict = page.get_text("rawdict")
        spans: list[PdfCharSpan] = []
        for block in rawdict.get("blocks", []):
            if block.get("type") != 0:
                continue
            for line in block.get("lines", []):
                ldir = line.get("dir")
                direction = (
                    (float(ldir[0]), float(ldir[1]))
                    if isinstance(ldir, (list, tuple)) and len(ldir) == 2
                    else None
                )
                wmode = int(line.get("wmode", 0) or 0)
                for sp in line.get("spans", []):
                    size = sp.get("size")
                    if size is None:
                        continue
                    flags = int(sp.get("flags", 0) or 0)
                    bb = sp.get("bbox")
                    box = BBox.from_xyxy(bb, CoordinateSpace.PDF_USER) if bb and len(bb) >= 4 else None
                    txt = str(sp.get("text", "") or "")
                    if not txt and sp.get("chars"):
                        txt = "".join(str(c.get("c", "")) for c in sp["chars"])
                    spans.append(
                        PdfCharSpan(
                            text=txt,
                            size=float(size),
                            font=strip_font_subset_prefix(str(sp.get("font", ""))),
                            flags=flags,
                            color=int(sp.get("color", 0) or 0),
                            bbox=box,
                            direction=direction,
                            wmode=wmode,
                            is_bold=bool(flags & 16),
                            is_italic=bool(flags & 2),
                        )
                    )
        return tuple(spans)

    def extract_page_lines(self, page_index: int) -> tuple[PdfLineEvidence, ...]:
        page = self._doc[page_index]
        rect = page.rect
        pw = max(1.0, float(rect.width))
        ph = max(1.0, float(rect.height))
        raw_dict = page.get_text("dict")
        lines: list[PdfLineEvidence] = []
        for block in raw_dict.get("blocks", []):
            if block.get("type") != 0:
                continue
            for line in block.get("lines", []):
                bb = line.get("bbox", [0, 0, 0, 0])
                if len(bb) < 4:
                    continue
                text = "".join(str(s.get("text", "")) for s in line.get("spans", [])).strip()
                if not text:
                    continue
                pdf_box = BBox.from_xyxy(bb, CoordinateSpace.PDF_USER)
                ldir = line.get("dir", (1.0, 0.0))
                lines.append(
                    PdfLineEvidence(
                        page=page_index + 1,
                        text=text,
                        bbox=pdf_box.normalize(pw, ph),
                        source_bbox_pdf=pdf_box,
                        direction=(float(ldir[0]), float(ldir[1])),
                        source="pdf_span_line",
                    )
                )
        return tuple(lines)

    def extract_page_words(
        self, page_index: int, clip: BBox | None = None
    ) -> tuple[tuple[BBox, str], ...]:
        page = self._doc[page_index]
        rect = page.rect
        clip_rect = None
        if clip is not None:
            if clip.space == CoordinateSpace.PAGE_NORMALIZED:
                cb = clip.denormalize(CoordinateSpace.PDF_USER, float(rect.width), float(rect.height))
            elif clip.space == CoordinateSpace.PDF_USER:
                cb = clip
            else:
                raise ValueError(f"Unsupported clip CoordinateSpace: {clip.space.value!r}")
            clip_rect = self._pymupdf.Rect(cb.x0, cb.y0, cb.x1, cb.y1)
        words = page.get_text("words", clip=clip_rect) if clip_rect else page.get_text("words")
        out: list[tuple[BBox, str]] = []
        for w in words:
            if len(w) >= 5 and str(w[4]).strip():
                out.append((BBox(float(w[0]), float(w[1]), float(w[2]), float(w[3]), CoordinateSpace.PDF_USER), str(w[4])))
        return tuple(out)

    def extract_page_text_blocks(self, page_index: int) -> tuple[tuple[BBox, str], ...]:
        page = self._doc[page_index]
        out: list[tuple[BBox, str]] = []
        for b in page.get_text("blocks"):
            if len(b) >= 5:
                out.append((BBox(float(b[0]), float(b[1]), float(b[2]), float(b[3]), CoordinateSpace.PDF_USER), str(b[4] or "")))
        return tuple(out)

    def extract_page_vectors(self, page_index: int) -> PageVectorLayout:
        page = self._doc[page_index]
        rect = page.rect
        raw_items: list[dict[str, Any]] = []
        for d in page.get_drawings():
            raw_items.append(
                {
                    "rect": d.get("rect"),
                    "stroke_width": d.get("width", 0.5) or 0.5,
                    "is_dashed": bool(d.get("dashes")),
                    "is_filled": d.get("fill") is not None,
                    "is_stroked": d.get("color") is not None,
                    "fill": d.get("fill"),
                    "color": d.get("color"),
                }
            )
        return distill_page_vector_layout(page_index + 1, raw_items, float(rect.width), float(rect.height))

    def extract_page_images(self, page_index: int) -> tuple[PdfImageObj, ...]:
        # ponytail: PyMuPDF backend intentionally returns no VOE image evidence in Phase 1 (pdfium is primary).
        return ()

    def extract_page_vectors_and_images(
        self, page_index: int
    ) -> tuple[PageVectorLayout, tuple[PdfImageObj, ...]]:
        return (self.extract_page_vectors(page_index), self.extract_page_images(page_index))

    def extract_native_hints(self) -> PdfNativeHints:
        n_pgs = len(self._doc)
        if n_pgs <= 0:
            return PdfNativeHints()
        toc = self._doc.get_toc()
        try:
            names = self._doc.resolve_names()
        except Exception:
            names = {}
        xref_pages: dict[int, set[int]] = defaultdict(set)
        for pno in range(n_pgs):
            for im in self._doc[pno].get_images(full=False):
                xr = int(im[0] or 0)
                if xr:
                    xref_pages[xr].add(pno)
        rep_xrefs = [xr for xr, pnos in xref_pages.items() if len(pnos) >= 2][:12]
        xref_placements: dict[int, list[tuple[int, tuple[float, float, float, float], float]]] = defaultdict(list)
        for xr in rep_xrefs:
            for pno in sorted(xref_pages[xr]):
                pg = self._doc[pno]
                pw, ph = max(1.0, float(pg.rect.width)), max(1.0, float(pg.rect.height))
                for r in pg.get_image_rects(xr):
                    x0 = max(0.0, min(1.0, float(r.x0) / pw))
                    y0 = max(0.0, min(1.0, float(r.y0) / ph))
                    x1 = max(x0, min(1.0, float(r.x1) / pw))
                    y1 = max(y0, min(1.0, float(r.y1) / ph))
                    xref_placements[xr].append((pno + 1, (x0, y0, x1, y1), (x1 - x0) * (y1 - y0)))
        return sanitize_native_hints(toc, names, xref_placements, total_pages=n_pgs)

    def render_page_rgb(
        self,
        page_index: int,
        *,
        dpi: float = 150.0,
        target_size: tuple[int, int] | None = None,
    ) -> Image.Image:
        page = self._doc[page_index]
        if abs(float(dpi) - round(float(dpi))) < 1e-6:
            pm = page.get_pixmap(dpi=int(round(float(dpi))), alpha=False)
        else:
            scale = float(dpi) / 72.0
            pm = page.get_pixmap(matrix=self._pymupdf.Matrix(scale, scale), alpha=False)
        img = Image.frombytes("RGB", (pm.width, pm.height), pm.samples)
        if target_size is not None and img.size != target_size:
            img = img.resize((int(target_size[0]), int(target_size[1])), Image.Resampling.BILINEAR)
        return img

    def crop_region_rgb(
        self,
        page_index: int,
        bbox: BBox,
        *,
        dpi: float = 200.0,
    ) -> Image.Image:
        page = self._doc[page_index]
        rect = page.rect
        if bbox.space == CoordinateSpace.PAGE_NORMALIZED:
            cb = bbox.denormalize(CoordinateSpace.PDF_USER, float(rect.width), float(rect.height))
        elif bbox.space == CoordinateSpace.PDF_USER:
            cb = bbox
        else:
            raise ValueError(f"Unsupported crop CoordinateSpace: {bbox.space.value!r}")
        clip = self._pymupdf.Rect(cb.x0, cb.y0, cb.x1, cb.y1) & rect
        if clip.is_empty:
            return Image.new("RGB", (1, 1), (255, 255, 255))
        if abs(float(dpi) - round(float(dpi))) < 1e-6:
            pm = page.get_pixmap(dpi=int(round(float(dpi))), clip=clip, alpha=False)
        else:
            scale = float(dpi) / 72.0
            pm = page.get_pixmap(
                matrix=self._pymupdf.Matrix(scale, scale), clip=clip, alpha=False
            )
        return Image.frombytes("RGB", (pm.width, pm.height), pm.samples)

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._doc.close()

    def __enter__(self) -> PyMuPDFDocumentHandle:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


class PyMuPDFBackend:
    """Optional PyMuPDF backend adapter (only imports pymupdf lazily on open)."""

    @property
    def name(self) -> str:
        return "pymupdf"

    def open(self, pdf_path: str | Path) -> PdfDocumentHandle:
        return PyMuPDFDocumentHandle(pdf_path)


assert isinstance(PyMuPDFBackend(), PdfBackend)
