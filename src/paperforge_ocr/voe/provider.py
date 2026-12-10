"""Pipeline-backed VOE EvidenceProvider (Phase 2A, additive/shadow-only).

Builds immutable ``PageEvidenceBundle`` snapshots from normalized pipeline
inputs without mutating ``structured_blocks``. Page arguments use the
pipeline's 1-based page numbering (matching ``structured_blocks[*]["page"]``
and the arbiter); dict inputs (``vector_layouts_by_page``,
``pdf_images_by_page``, ``page_dims_by_page``) are keyed by that same
1-based page and fall back to 0-based keys when only those are present.
When a ``doc_handle`` is given, page_index = page - 1 is passed to its
``extract_page_vectors_and_images`` (single-pass) method.
"""

from __future__ import annotations

import statistics
from collections.abc import Mapping, Sequence
from typing import Any

from paperforge_ocr.ir.geometry import BBox, CoordinateSpace
from paperforge_ocr.ir.layers import PageVectorLayout
from paperforge_ocr.pdf.backend import PdfDocumentHandle
from paperforge_ocr.voe.schema import (
    EvidenceBlock,
    EvidenceBundle,
    EvidenceProvider,
    PageEvidenceBundle,
    PageGeometry,
    PdfImageObj,
    PdfPathObj,
)

_VISUAL_RAW_LABELS = frozenset({"image", "chart", "figure", "table", "table_image"})
_VISUAL_ROLES = frozenset({"media_asset", "figure_asset", "table_html", "table_asset"})


def _lookup(mapping: Mapping[int, Any] | None, page: int) -> Any:
    """Exact 1-based key first; fall back to 0-based key (page - 1) only if genuinely 0-based."""
    if not mapping:
        return None
    if page in mapping:
        return mapping[page]
    if 0 in mapping:
        return mapping.get(page - 1)
    return None


def _seq_bbox(block: Mapping[str, Any]) -> BBox | None:
    bb = block.get("bbox") or block.get("block_bbox")
    if isinstance(bb, BBox):
        return bb
    if isinstance(bb, (list, tuple)) and len(bb) >= 4:
        try:
            return BBox(float(bb[0]), float(bb[1]), float(bb[2]), float(bb[3]), CoordinateSpace.PROVIDER)
        except (TypeError, ValueError):
            return None
    return None


def _style(block: Mapping[str, Any]) -> tuple[float | None, bool, bool]:
    """(font_size, is_bold, is_italic) from span_metadata / span_signature / direct keys."""
    font_size: float | None = None
    is_bold = False
    is_italic = False
    direct = block.get("font_size")
    if direct is not None:
        try:
            font_size = float(direct)
        except (TypeError, ValueError):
            font_size = None
    is_bold = bool(block.get("is_bold"))
    is_italic = bool(block.get("is_italic"))
    sig = block.get("span_signature")
    if isinstance(sig, Mapping):
        if font_size is None and sig.get("font_size_median") is not None:
            try:
                font_size = float(sig["font_size_median"])
            except (TypeError, ValueError):
                pass
        is_bold = is_bold or bool(sig.get("bold"))
        is_italic = is_italic or bool(sig.get("italic"))
    meta = block.get("span_metadata")
    spans: list[Any] = []
    if isinstance(meta, Mapping):
        spans = [meta]
    elif isinstance(meta, (list, tuple)):
        spans = list(meta)
    sizes: list[float] = []
    for sp in spans:
        if isinstance(sp, Mapping):
            if sp.get("size") is not None:
                try:
                    sizes.append(float(sp["size"]))
                except (TypeError, ValueError):
                    pass
            is_bold = is_bold or bool(sp.get("is_bold") or sp.get("bold"))
            is_italic = is_italic or bool(sp.get("is_italic") or sp.get("italic"))
        else:
            size = getattr(sp, "size", None)
            if size:
                try:
                    sizes.append(float(size))
                except (TypeError, ValueError):
                    pass
            is_bold = is_bold or bool(getattr(sp, "is_bold", False))
            is_italic = is_italic or bool(getattr(sp, "is_italic", False))
    if font_size is None and sizes:
        font_size = float(statistics.median(sizes))
    return (font_size if font_size and font_size > 0 else None), is_bold, is_italic


def _is_visual(block: Mapping[str, Any], raw_label: str, seed_role: str, current_role: str) -> bool:
    if block.get("is_visual"):
        return True
    return (
        raw_label.strip().lower() in _VISUAL_RAW_LABELS
        or seed_role.strip().lower() in _VISUAL_ROLES
        or current_role.strip().lower() in _VISUAL_ROLES
    )


class PipelineEvidenceProvider:
    """EvidenceProvider over pipeline structured_blocks + optional PDF handle.

    Construction only indexes blocks by page (no mutation, no PDF I/O);
    per-page ``PageEvidenceBundle`` snapshots are built lazily and cached.
    """

    def __init__(
        self,
        doc_id: str,
        structured_blocks: Sequence[Mapping[str, Any]] | None = None,
        *,
        doc_handle: PdfDocumentHandle | None = None,
        vector_layouts_by_page: Mapping[int, PageVectorLayout] | None = None,
        pdf_images_by_page: Mapping[int, Sequence[PdfImageObj]] | None = None,
        arbiter: Any = None,
        page_dims_by_page: Mapping[int, tuple[float, float]] | None = None,
    ) -> None:
        self.doc_id = str(doc_id)
        self._doc_handle = doc_handle
        self._arbiter = arbiter
        self._vector_layouts = dict(vector_layouts_by_page or {})
        self._pdf_images = {int(k): tuple(v) for k, v in (pdf_images_by_page or {}).items()}
        self._page_dims = {int(k): (float(v[0]), float(v[1])) for k, v in (page_dims_by_page or {}).items() if v and len(v) >= 2}
        self._blocks_by_page: dict[int, list[tuple[int, Mapping[str, Any]]]] = {}
        for idx, block in enumerate(structured_blocks or ()):
            if not isinstance(block, Mapping):
                continue
            page = block.get("page") or block.get("page_num") or 1
            try:
                page_int = int(page)
            except (TypeError, ValueError):
                page_int = 1
            self._blocks_by_page.setdefault(page_int, []).append((idx, block))
        self._bundle_cache: dict[int, PageEvidenceBundle] = {}
        self._fetched: dict[int, tuple[PageVectorLayout | None, tuple[PdfImageObj, ...]]] = {}

    # -- internal helpers ---------------------------------------------------
    def _pdf_dims_for(self, page: int) -> tuple[float, float]:
        explicit = _lookup(self._page_dims, page)
        if explicit and explicit[0] > 0 and explicit[1] > 0:
            return (float(explicit[0]), float(explicit[1]))
        if self._doc_handle is not None:
            try:
                w, h = self._doc_handle.page_size(page - 1)
                if w > 0 and h > 0:
                    return (float(w), float(h))
            except Exception:
                pass
        return self._block_dims_for(page)

    def _block_dims_for(self, page: int) -> tuple[float, float]:
        """Resolve the OCR/provider coordinate frame for blocks on ``page``.

        OCR block bboxes live in provider pixel space (e.g. 1200x1600), which
        differs from PDF point dimensions (e.g. 612x792). Always prefer each
        block's own ``page_width`` / ``page_height`` (or page max extent) over
        PDF points so pixel coordinates are never clipped against point dims.
        """
        blocks = [b for _, b in self._blocks_by_page.get(page, ())]
        for b in blocks:
            pw, ph = b.get("page_width"), b.get("page_height")
            if pw and ph:
                try:
                    fw, fh = float(pw), float(ph)
                    if fw > 1.0 and fh > 1.0:
                        return (fw, fh)
                except (TypeError, ValueError):
                    pass
        max_x = max_y = 0.0
        for b in blocks:
            bb = _seq_bbox(b)
            if bb is not None:
                max_x, max_y = max(max_x, bb.x1), max(max_y, bb.y1)
        if 0.0 < max_x <= 1.0 and 0.0 < max_y <= 1.0:
            return (1.0, 1.0)
        explicit = _lookup(self._page_dims, page)
        if explicit and explicit[0] > 0 and explicit[1] > 0:
            ew, eh = float(explicit[0]), float(explicit[1])
            if max_x <= ew * 1.05 and max_y <= eh * 1.05:
                return (ew, eh)
        if max_x > 1.0 or max_y > 1.0:
            return (max(1.0, max_x), max(1.0, max_y))
        return (612.0, 792.0)

    def _normalized_bbox(self, block: Mapping[str, Any], page: int) -> BBox:
        bb = _seq_bbox(block)
        if bb is None:
            return BBox(0.0, 0.0, 0.0, 0.0, CoordinateSpace.PAGE_NORMALIZED)
        if bb.space == CoordinateSpace.PAGE_NORMALIZED:
            return bb.clamped()
        if 0.0 <= bb.x0 <= 1.0 and 0.0 <= bb.y0 <= 1.0 and bb.x1 <= 1.0 and bb.y1 <= 1.0 and bb.x1 > 0 and bb.y1 > 0:
            return bb.clamped()
        pw, ph = block.get("page_width"), block.get("page_height")
        if pw and ph:
            try:
                fw, fh = float(pw), float(ph)
                if fw > 1.0 and fh > 1.0:
                    return BBox(bb.x0, bb.y0, bb.x1, bb.y1, CoordinateSpace.PROVIDER).ensure_normalized(fw, fh)
            except (TypeError, ValueError):
                pass
        w, h = self._block_dims_for(page)
        return BBox(bb.x0, bb.y0, bb.x1, bb.y1, CoordinateSpace.PROVIDER).ensure_normalized(w, h)

    def _geometry(self, page: int) -> PageGeometry:
        width_pt, height_pt = self._pdf_dims_for(page)
        rotation = 0
        crop_box_pt: tuple[float, float, float, float] | None = None
        if self._doc_handle is not None:
            try:
                rotation = int(self._doc_handle.page_rotation(page - 1)) % 360
            except Exception:
                rotation = 0
            try:
                cb = self._doc_handle.page_cropbox(page - 1)
                crop_box_pt = (float(cb.x0), float(cb.y0), float(cb.x1), float(cb.y1))
            except Exception:
                crop_box_pt = None
        return PageGeometry(
            page=page,
            width_pt=width_pt,
            height_pt=height_pt,
            rotation_deg=rotation,
            crop_box_pt=crop_box_pt,
        )

    def _handle_evidence(self, page: int) -> tuple[PageVectorLayout | None, tuple[PdfImageObj, ...]]:
        if page in self._fetched:
            return self._fetched[page]
        layout: PageVectorLayout | None = _lookup(self._vector_layouts, page)
        images = _lookup(self._pdf_images, page)
        if self._doc_handle is not None and (layout is None or images is None):
            combined = getattr(self._doc_handle, "extract_page_vectors_and_images", None)
            try:
                if callable(combined):
                    h_layout, h_images = combined(page - 1)
                else:
                    h_layout, h_images = (
                        self._doc_handle.extract_page_vectors(page - 1),
                        self._doc_handle.extract_page_images(page - 1),
                    )
            except Exception:
                h_layout, h_images = None, ()
            if layout is None:
                layout = h_layout
            if images is None:
                images = tuple(h_images or ())
        result = (layout, tuple(images or ()))
        self._fetched[page] = result
        return result

    def _evidence_block(
        self, idx: int, block: Mapping[str, Any], page: int, dims: tuple[float, float]
    ) -> EvidenceBlock:
        raw_label = str(block.get("raw_label") or block.get("block_label") or "")
        seed_role = str(block.get("seed_role") or "")
        current_role = str(block.get("role") or block.get("role_candidate") or block.get("current_role") or seed_role or "")
        font_size, is_bold, is_italic = _style(block)
        reading_order = block.get("reading_order", block.get("raw_order", idx))
        try:
            reading_order_int = int(reading_order)
        except (TypeError, ValueError):
            reading_order_int = idx
        return EvidenceBlock(
            block_id=str(block.get("block_id") or f"p{page}_b{idx}"),
            page=page,
            bbox=self._normalized_bbox(block, page),
            text=str(block.get("text") or ""),
            raw_label=raw_label,
            seed_role=seed_role,
            current_role=current_role,
            reading_order=reading_order_int,
            is_visual=_is_visual(block, raw_label, seed_role, current_role),
            has_table_html=bool(block.get("has_table_html") or block.get("table_html") or current_role == "table_html"),
            font_size=font_size,
            is_bold=is_bold,
            is_italic=is_italic,
            metadata=dict(block),
        )

    @staticmethod
    def _pdf_paths(page: int, layout: PageVectorLayout | None, dims: tuple[float, float]) -> tuple[PdfPathObj, ...]:
        if layout is None:
            return ()
        paths: list[PdfPathObj] = []

        def _norm(bb: BBox) -> BBox | None:
            if bb.space == CoordinateSpace.PAGE_NORMALIZED:
                return bb.clamped()
            return bb.ensure_normalized(dims[0], dims[1])

        for i, rule in enumerate(layout.h_rules or ()):
            bb = _norm(rule.bbox)
            if bb is not None:
                paths.append(PdfPathObj(source_obj_id=f"p{page}_h_rule_{i}", page=page, bbox=bb, kind="h_rule", is_filled=False, is_stroked=True))
        for i, rule in enumerate(layout.v_rules or ()):
            bb = _norm(rule.bbox)
            if bb is not None:
                paths.append(PdfPathObj(source_obj_id=f"p{page}_v_rule_{i}", page=page, bbox=bb, kind="v_rule", is_filled=False, is_stroked=True))
        for i, rect in enumerate(layout.rects or ()):
            bb = _norm(rect.bbox)
            if bb is not None:
                paths.append(
                    PdfPathObj(
                        source_obj_id=f"p{page}_rect_{i}",
                        page=page,
                        bbox=bb,
                        kind="rect",
                        is_filled=bool(rect.is_filled),
                        is_stroked=bool(rect.is_stroked),
                    )
                )
        return tuple(paths)

    # -- EvidenceProvider protocol -----------------------------------------
    def get_page_evidence_bundle(self, page: int) -> PageEvidenceBundle:
        page_int = int(page)
        cached = self._bundle_cache.get(page_int)
        if cached is not None:
            return cached
        block_dims = self._block_dims_for(page_int)
        pdf_dims = self._pdf_dims_for(page_int)
        entries = self._blocks_by_page.get(page_int, ())
        evidence = [self._evidence_block(idx, block, page_int, block_dims) for idx, block in entries]
        layout, images = self._handle_evidence(page_int)
        bundle = PageEvidenceBundle(
            page=page_int,
            geometry=self._geometry(page_int),
            text_blocks=tuple(b for b in evidence if not b.is_visual),
            visual_blocks=tuple(b for b in evidence if b.is_visual),
            pdf_images=tuple(images),
            pdf_paths=self._pdf_paths(page_int, layout, pdf_dims),
            vector_layout=layout,
        )
        self._bundle_cache[page_int] = bundle
        return bundle

    def get_text_blocks(self, page: int) -> Sequence[EvidenceBlock]:
        return self.get_page_evidence_bundle(page).text_blocks

    def get_visual_blocks(self, page: int) -> Sequence[EvidenceBlock]:
        return self.get_page_evidence_bundle(page).visual_blocks

    def get_pdf_images(self, page: int) -> Sequence[PdfImageObj]:
        return self.get_page_evidence_bundle(page).pdf_images

    def get_pdf_paths(self, page: int) -> Sequence[PdfPathObj]:
        return self.get_page_evidence_bundle(page).pdf_paths

    def get_page_vector_layout(self, page: int) -> PageVectorLayout | None:
        return self.get_page_evidence_bundle(page).vector_layout

    def get_page_geometry(self, page: int) -> PageGeometry:
        return self.get_page_evidence_bundle(page).geometry

    def get_visual_feature_map(self, page: int) -> Any:
        if self._arbiter is None:
            return None
        for name in ("get_visual_feature_map", "_get_page_feature_map", "get_page_feature_map"):
            fn = getattr(self._arbiter, name, None)
            if callable(fn):
                try:
                    return fn(int(page))
                except Exception:
                    return None
        return None

    def build_bundle(self) -> EvidenceBundle:
        pages = set(self._blocks_by_page)
        pages.update(int(k) for k in self._vector_layouts)
        pages.update(int(k) for k in self._pdf_images)
        pages.update(int(k) for k in self._page_dims)
        pages.discard(0)
        if self._doc_handle is not None:
            try:
                pages.update(range(1, int(self._doc_handle.page_count) + 1))
            except Exception:
                pass
        return EvidenceBundle(
            doc_id=self.doc_id,
            pages={p: self.get_page_evidence_bundle(p) for p in sorted(pages)},
        )


def build_evidence_bundle(
    doc_id: str,
    structured_blocks: Sequence[Mapping[str, Any]] | None = None,
    *,
    doc_handle: PdfDocumentHandle | None = None,
    vector_layouts_by_page: Mapping[int, PageVectorLayout] | None = None,
    pdf_images_by_page: Mapping[int, Sequence[PdfImageObj]] | None = None,
    arbiter: Any = None,
    page_dims_by_page: Mapping[int, tuple[float, float]] | None = None,
) -> EvidenceBundle:
    """Convenience builder: construct a PipelineEvidenceProvider and materialize its bundle."""
    return PipelineEvidenceProvider(
        doc_id,
        structured_blocks,
        doc_handle=doc_handle,
        vector_layouts_by_page=vector_layouts_by_page,
        pdf_images_by_page=pdf_images_by_page,
        arbiter=arbiter,
        page_dims_by_page=page_dims_by_page,
    ).build_bundle()


assert isinstance(PipelineEvidenceProvider("x", []), EvidenceProvider)
