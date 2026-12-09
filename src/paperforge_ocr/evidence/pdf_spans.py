"""PDF font-span, text-backfill, and visual-container evidence extraction.

All PDF access routes exclusively through PdfBackend (default PdfiumBackend)
with single-open PdfDocumentHandle reuse per paper and zero fitz/pymupdf imports.
"""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from paperforge_ocr.ir.geometry import BBox, CoordinateSpace
from paperforge_ocr.ir.layers import (
    PageEvidence,
    PageVectorLayout,
    PdfCharSpan,
    RawDocument,
    RawPage,
    VectorRect,
)
from paperforge_ocr.pdf import PdfBackend, PdfDocumentHandle, PdfiumBackend

TEXT_LIKE_RAW_LABELS = frozenset({"text"})

_LIGATURE_MAP = {
    "\ufb01": "fi",
    "\ufb02": "fl",
    "\ufb00": "ff",
    "\ufb03": "ffi",
    "\ufb04": "ffl",
    "\u2013": "-",
    "\u2014": "-",
    "\u2015": "-",
}

_BACKFILL_OVERLAP_REJECT_THRESHOLD = 0.8


def _open_handle(
    pdf_path: str | Path,
    backend: PdfBackend | None = None,
) -> PdfDocumentHandle:
    chosen = backend or PdfiumBackend()
    return chosen.open(pdf_path)


def _map_ocr_bbox_to_pdf_bbox(
    bbox: Sequence[float],
    page_width: float | None,
    page_height: float | None,
    pdf_w: float,
    pdf_h: float,
) -> BBox | None:
    if len(bbox) < 4:
        return None
    x0, y0, x1, y1 = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
    if page_width and page_height and page_width > 0.0 and page_height > 0.0:
        # Handle already-normalized [0, 1] coords if page_width/page_height == 1.0
        sx = pdf_w / float(page_width)
        sy = pdf_h / float(page_height)
        box = BBox(x0 * sx, y0 * sy, x1 * sx, y1 * sy, CoordinateSpace.PDF_USER)
    else:
        box = BBox(x0, y0, x1, y1, CoordinateSpace.PDF_USER)
    return None if box.is_empty else box


def _span_hits_bbox(span: PdfCharSpan, rect: BBox, tol: float = 0.75) -> bool:
    sb = span.bbox
    if sb is None or sb.x1 <= sb.x0 or sb.y1 <= sb.y0:
        return False
    sx0, sy0, sx1, sy1 = sb.x0, sb.y0, sb.x1, sb.y1
    rx0, ry0, rx1, ry1 = rect.x0, rect.y0, rect.x1, rect.y1
    cx = (sx0 + sx1) * 0.5
    cy = (sy0 + sy1) * 0.5
    if rx0 - tol <= cx <= rx1 + tol and ry0 - tol <= cy <= ry1 + tol:
        return True
    if sb.space != rect.space:
        sb.require_same_space(rect)
    if rx1 <= rx0 or ry1 <= ry0:
        return False
    return sx0 < rx1 and sx1 > rx0 and sy0 < ry1 and sy1 > ry0


def _index_page_spans(
    page_spans: Sequence[PdfCharSpan],
) -> list[tuple[float, float, float, float, float, float, PdfCharSpan]]:
    indexed: list[tuple[float, float, float, float, float, float, PdfCharSpan]] = []
    for sp in page_spans:
        sb = sp.bbox
        if sb is None or sb.x1 <= sb.x0 or sb.y1 <= sb.y0:
            continue
        sx0, sy0, sx1, sy1 = sb.x0, sb.y0, sb.x1, sb.y1
        indexed.append((sx0, sy0, sx1, sy1, (sx0 + sx1) * 0.5, (sy0 + sy1) * 0.5, sp))
    return indexed


def _span_to_dict(span: PdfCharSpan) -> dict[str, Any]:
    return {
        "size": span.size,
        "font": span.font,
        "flags": span.flags,
        "color": span.color,
        "dir": span.direction,
        "wmode": span.wmode,
        "is_bold": span.is_bold,
        "is_italic": span.is_italic,
    }


def extract_pdf_spans_for_block(
    pdf_source: str | Path | PdfDocumentHandle,
    page_num: int,
    bbox: Sequence[float],
    page_width: float | None = None,
    page_height: float | None = None,
    *,
    backend: PdfBackend | None = None,
) -> list[dict[str, Any]] | None:
    """Extract per-span typography dicts from a PDF at a given bbox (0-indexed page_num)."""
    if not bbox or len(bbox) < 4:
        return None

    owns_handle = not hasattr(pdf_source, "extract_page_spans")
    handle: PdfDocumentHandle | None = None
    try:
        if owns_handle:
            path = Path(str(pdf_source))
            if not path.exists():
                return None
            handle = _open_handle(path, backend=backend)
        else:
            handle = pdf_source  # type: ignore[assignment]

        if page_num < 0 or page_num >= handle.page_count:
            return None
        pdf_w, pdf_h = handle.page_size(page_num)
        rect = _map_ocr_bbox_to_pdf_bbox(bbox, page_width, page_height, pdf_w, pdf_h)
        if rect is None:
            return None
        spans = handle.extract_page_spans(page_num)
        matched = [_span_to_dict(sp) for sp in spans if _span_hits_bbox(sp, rect)]
        return matched if matched else None
    except Exception:
        return None
    finally:
        if owns_handle and handle is not None:
            handle.close()


def _color_int_to_rgb(color: int | None) -> tuple[float, float, float] | None:
    if color is None:
        return None
    r = ((color >> 16) & 0xFF) / 255.0
    g = ((color >> 8) & 0xFF) / 255.0
    b = (color & 0xFF) / 255.0
    return (r, g, b)


def _is_gray(rgb: tuple[float, float, float], threshold: float = 0.05) -> bool:
    return max(rgb) - min(rgb) < threshold


def _brightness(rgb: tuple[float, float, float]) -> float:
    return (rgb[0] + rgb[1] + rgb[2]) / 3.0


def _rect_features_from_vector_rect(
    vrect: VectorRect,
    pw: float,
    ph: float,
    margin_norm_x: float,
    margin_norm_y: float,
) -> dict[str, Any]:
    bb = vrect.bbox.denormalize(CoordinateSpace.PDF_USER, pw, ph)
    w = bb.width
    h = bb.height
    area = bb.area
    page_area = max(1.0, pw * ph)
    fill_rgb = _color_int_to_rgb(vrect.fill_color) if vrect.is_filled else None
    stroke_rgb = _color_int_to_rgb(vrect.stroke_color) if vrect.is_stroked else None
    is_filled = vrect.is_filled and (fill_rgb is None or _brightness(fill_rgb) < 0.95)
    has_border = vrect.is_stroked
    is_low_contrast_gray = (
        not is_filled
        and has_border
        and stroke_rgb is not None
        and _is_gray(stroke_rgb)
        and 0.02 < _brightness(stroke_rgb) < 0.85
    )
    line_like = h <= 3.0 or w <= 3.0
    near_edges = (
        vrect.bbox.x0 <= margin_norm_x
        and vrect.bbox.y0 <= margin_norm_y
        and vrect.bbox.x1 >= 1.0 - margin_norm_x
        and vrect.bbox.y1 >= 1.0 - margin_norm_y
    )
    return {
        "rect": bb,
        "width": w,
        "height": h,
        "area": area,
        "page_area_ratio": area / page_area,
        "is_filled": is_filled,
        "has_border": has_border,
        "is_low_contrast_gray_border": is_low_contrast_gray,
        "line_like": line_like,
        "near_page_edges": near_edges,
    }


def _merge_vertical_components(features: list[dict[str, Any]], pw: float, ph: float) -> list[dict[str, Any]]:
    if not features:
        return []
    sorted_feats = sorted(features, key=lambda f: (f["rect"].x0, f["rect"].y0))
    merged: list[dict[str, Any]] = []
    used = [False] * len(sorted_feats)

    for i, a in enumerate(sorted_feats):
        if used[i]:
            continue
        union_rect: BBox = a["rect"]
        for j in range(i + 1, len(sorted_feats)):
            if used[j]:
                continue
            b = sorted_feats[j]
            rb: BBox = b["rect"]
            x_overlap = min(union_rect.x1, rb.x1) - max(union_rect.x0, rb.x0)
            min_w = min(union_rect.width, rb.width)
            if x_overlap <= 0.0 or min_w <= 0.0 or (x_overlap / min_w) < 0.8:
                continue
            gap = rb.y0 - union_rect.y1
            if gap < -2.0 or gap > 5.0:
                continue
            compat = (a["is_filled"] and (b["is_filled"] or b["has_border"])) or (
                b["is_filled"] and (a["is_filled"] or a["has_border"])
            )
            if not compat:
                continue
            union_rect = union_rect.union(rb)
            used[j] = True
        used[i] = True
        merged.append(
            {
                "rect": union_rect,
                "is_filled": a["is_filled"],
                "has_border": a["has_border"],
                "is_low_contrast_gray_border": a["is_low_contrast_gray_border"],
                "component_grouped": True,
                "page_area_ratio": union_rect.area / max(1.0, pw * ph),
            }
        )
    return merged


def _bbox_overlap_ratio(container_rect: BBox, block_rect: BBox) -> float:
    bw = block_rect.x1 - block_rect.x0
    bh = block_rect.y1 - block_rect.y0
    if bw <= 0.0 or bh <= 0.0:
        return 0.0
    if container_rect.x1 <= container_rect.x0 or container_rect.y1 <= container_rect.y0:
        return 0.0
    if container_rect.space != block_rect.space:
        container_rect.require_same_space(block_rect)
    ix = min(container_rect.x1, block_rect.x1) - max(container_rect.x0, block_rect.x0)
    if ix <= 0.0:
        return 0.0
    iy = min(container_rect.y1, block_rect.y1) - max(container_rect.y0, block_rect.y0)
    if iy <= 0.0:
        return 0.0
    return (ix * iy) / (bw * bh)


def _has_container_text(
    rect: BBox,
    *,
    pdf_w: float,
    pdf_h: float,
    pdf_blocks: Sequence[tuple[BBox, str]] | None = None,
    raw_blocks_for_page: Sequence[dict[str, Any]] | None = None,
) -> bool:
    char_count = 0
    if pdf_blocks:
        for b_box, b_txt in pdf_blocks:
            if _bbox_overlap_ratio(rect, b_box) >= 0.30:
                char_count += len(b_txt or "")
    if raw_blocks_for_page:
        for block in raw_blocks_for_page:
            bb = block.get("bbox") or [0, 0, 0, 0]
            pw = float(block.get("page_width") or block.get("ocr_width") or pdf_w)
            ph = float(block.get("page_height") or block.get("ocr_height") or pdf_h)
            mapped = _map_ocr_bbox_to_pdf_bbox(bb, pw, ph, pdf_w, pdf_h)
            if mapped is not None and _bbox_overlap_ratio(rect, mapped) >= 0.30:
                char_count += len(str(block.get("text", "")))
    return char_count >= 10


def _extract_visual_container_rects(
    vector_layout: PageVectorLayout,
    pdf_w: float,
    pdf_h: float,
    *,
    raw_blocks_for_page: Sequence[dict[str, Any]] | None = None,
    pdf_blocks: Sequence[tuple[BBox, str]] | None = None,
) -> list[BBox]:
    if not vector_layout.rects:
        return []
    margin_nx = 10.0 / max(1.0, pdf_w)
    margin_ny = 10.0 / max(1.0, pdf_h)

    grouping_pool: list[dict[str, Any]] = []
    candidates: list[dict[str, Any]] = []
    for vr in vector_layout.rects:
        feat = _rect_features_from_vector_rect(vr, pdf_w, pdf_h, margin_nx, margin_ny)
        if feat["page_area_ratio"] >= 0.60 and feat["near_page_edges"]:
            continue
        if feat["width"] >= 0.90 * pdf_w and feat["height"] >= 0.90 * pdf_h:
            continue
        grouping_pool.append(feat)
        if not feat["line_like"]:
            candidates.append(feat)

    merged = _merge_vertical_components(grouping_pool, pdf_w, pdf_h)
    overlapping_merged = [
        m for m in merged if any(m["rect"].overlaps(c["rect"]) for c in candidates)
    ]

    child_ids: set[int] = set()
    for m in overlapping_merged:
        for c in candidates:
            cid = id(c["rect"])
            if cid in child_ids:
                continue
            inter = m["rect"].intersection(c["rect"])
            if not inter.is_empty and c["rect"].area > 0.0 and inter.area >= c["rect"].area * 0.5:
                child_ids.add(cid)

    candidates = [c for c in candidates if id(c["rect"]) not in child_ids]
    candidates.extend(overlapping_merged)

    accepted: list[BBox] = []
    for feat in candidates:
        visible = feat["is_filled"] or (feat["has_border"] and not feat["is_low_contrast_gray_border"])
        if not visible:
            continue
        if not _has_container_text(
            feat["rect"],
            pdf_w=pdf_w,
            pdf_h=pdf_h,
            pdf_blocks=pdf_blocks,
            raw_blocks_for_page=raw_blocks_for_page,
        ):
            continue
        accepted.append(feat["rect"])

    accepted.sort(key=lambda r: r.area, reverse=True)
    return accepted


def extract_page_evidence(
    doc_handle: PdfDocumentHandle,
    page_index: int,
    raw_page: RawPage | None = None,
) -> PageEvidence:
    """Extract L2 PageEvidence (spans per RawBlock, lines, vector layout) using an open handle."""
    pdf_w, pdf_h = doc_handle.page_size(page_index)
    rot = doc_handle.page_rotation(page_index)
    page_spans = doc_handle.extract_page_spans(page_index)
    page_lines = doc_handle.extract_page_lines(page_index)
    vector_layout = doc_handle.extract_page_vectors(page_index)

    spans_by_block: dict[str, tuple[PdfCharSpan, ...]] = {}
    if raw_page is not None and page_spans:
        indexed_spans = _index_page_spans(page_spans)
        tol = 0.75
        for rb in raw_page.blocks:
            pdf_box = rb.bbox.denormalize(CoordinateSpace.PDF_USER, pdf_w, pdf_h)
            rx0, ry0, rx1, ry1 = pdf_box.x0, pdf_box.y0, pdf_box.x1, pdf_box.y1
            rx0_t, ry0_t, rx1_t, ry1_t = rx0 - tol, ry0 - tol, rx1 + tol, ry1 + tol
            non_empty = rx1 > rx0 and ry1 > ry0
            matched = tuple(
                sp
                for sx0, sy0, sx1, sy1, cx, cy, sp in indexed_spans
                if (rx0_t <= cx <= rx1_t and ry0_t <= cy <= ry1_t)
                or (non_empty and sx0 < rx1 and sx1 > rx0 and sy0 < ry1 and sy1 > ry0)
            )
            if matched:
                spans_by_block[rb.block_id] = matched

    return PageEvidence(
        page=page_index + 1,
        page_width_pt=pdf_w,
        page_height_pt=pdf_h,
        rotation=rot,
        spans_by_block=spans_by_block,
        lines=page_lines,
        vector_layout=vector_layout,
    )


def extract_document_evidence(
    raw_doc: RawDocument,
    pdf_path: str | Path | None = None,
    *,
    backend: PdfBackend | None = None,
    doc_handle: PdfDocumentHandle | None = None,
    prewarm_words_pages: set[int] | frozenset[int] | None = None,
) -> tuple[PageEvidence, ...]:
    """Extract L2 PageEvidence for all pages of a RawDocument with single-open PDF reuse."""
    owns_handle = doc_handle is None
    if doc_handle is None:
        if not pdf_path or not Path(pdf_path).exists():
            return ()
        doc_handle = _open_handle(pdf_path, backend=backend)

    try:
        raw_by_page = {rp.page: rp for rp in raw_doc.pages}
        pages_out: list[PageEvidence] = []
        for pno in range(doc_handle.page_count):
            rp = raw_by_page.get(pno + 1)
            pages_out.append(extract_page_evidence(doc_handle, pno, raw_page=rp))
            if prewarm_words_pages and pno in prewarm_words_pages:
                doc_handle.extract_page_words(pno)
        return tuple(pages_out)
    finally:
        if owns_handle:
            doc_handle.close()


def backfill_span_metadata_from_pdf(
    raw_blocks: list[dict[str, Any]],
    pdf_path: str | Path | None,
    *,
    backend: PdfBackend | None = None,
    doc_handle: PdfDocumentHandle | None = None,
    page_evidences: Sequence[PageEvidence] | None = None,
) -> list[dict[str, Any]]:
    """Backfill span_metadata and visual container marks via PdfBackend (single-open reuse)."""
    owns_handle = doc_handle is None
    if doc_handle is None:
        if not pdf_path:
            return raw_blocks
        path = Path(pdf_path)
        if not path.exists():
            return raw_blocks
        try:
            doc_handle = _open_handle(path, backend=backend)
        except Exception:
            return raw_blocks

    try:
        raw_blocks_by_page: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for block in raw_blocks:
            try:
                pageno = int(block.get("page", 1)) - 1
            except Exception:
                pageno = 0
            raw_blocks_by_page[pageno].append(block)

        n_pages = doc_handle.page_count
        ev_by_pno: dict[int, PageEvidence] = (
            {ev.page - 1: ev for ev in page_evidences} if page_evidences else {}
        )

        # Phase 0: span_metadata backfill
        tol = 0.75
        for pageno, page_blocks in raw_blocks_by_page.items():
            if pageno < 0 or pageno >= n_pages:
                continue
            need = [b for b in page_blocks if not b.get("span_metadata")]
            if not need:
                continue
            try:
                pdf_w, pdf_h = doc_handle.page_size(pageno)
                page_spans = doc_handle.extract_page_spans(pageno)
            except Exception:
                continue
            if not page_spans:
                continue
            indexed_spans = _index_page_spans(page_spans)
            span_dict_cache: dict[int, dict[str, Any]] = {}
            for block in need:
                bb = block.get("bbox", [])
                if not bb or len(bb) < 4:
                    continue
                rect = _map_ocr_bbox_to_pdf_bbox(
                    bb,
                    block.get("page_width"),
                    block.get("page_height"),
                    pdf_w,
                    pdf_h,
                )
                if rect is None:
                    continue
                rx0, ry0, rx1, ry1 = rect.x0, rect.y0, rect.x1, rect.y1
                rx0_t, ry0_t, rx1_t, ry1_t = rx0 - tol, ry0 - tol, rx1 + tol, ry1 + tol
                spans: list[dict[str, Any]] = []
                for idx_sp, (sx0, sy0, sx1, sy1, cx, cy, sp) in enumerate(indexed_spans):
                    if (rx0_t <= cx <= rx1_t and ry0_t <= cy <= ry1_t) or (
                        sx0 < rx1 and sx1 > rx0 and sy0 < ry1 and sy1 > ry0
                    ):
                        sd = span_dict_cache.get(idx_sp)
                        if sd is None:
                            sd = _span_to_dict(sp)
                            span_dict_cache[idx_sp] = sd
                        spans.append(sd)
                if spans:
                    block["span_metadata"] = spans

        # Phase A+B+C: visual container detection
        for pageno, page_blocks in raw_blocks_by_page.items():
            for block in page_blocks:
                block.pop("_in_visual_container", None)
                block.pop("_container_bbox", None)
                block.pop("_container_text", None)
            if pageno < 0 or pageno >= n_pages:
                continue
            try:
                ev = ev_by_pno.get(pageno)
                if ev is not None and ev.vector_layout is not None:
                    pdf_w, pdf_h = ev.page_width_pt, ev.page_height_pt
                    vlayout = ev.vector_layout
                else:
                    pdf_w, pdf_h = doc_handle.page_size(pageno)
                    vlayout = doc_handle.extract_page_vectors(pageno)
                if not vlayout.rects:
                    continue
                pdf_blocks = doc_handle.extract_page_text_blocks(pageno)
                containers = _extract_visual_container_rects(
                    vlayout,
                    pdf_w,
                    pdf_h,
                    raw_blocks_for_page=page_blocks,
                    pdf_blocks=pdf_blocks,
                )
            except Exception:
                continue
            if not containers:
                continue

            for block in page_blocks:
                bb = block.get("bbox", [])
                if not bb or len(bb) < 4:
                    continue
                pw = float(block.get("page_width") or block.get("ocr_width") or 0.0)
                ph = float(block.get("page_height") or block.get("ocr_height") or 0.0)
                if pw <= 0.0 or ph <= 0.0:
                    pw = int(pdf_w * 2) if pdf_w > 0 else 1200
                    ph = int(pdf_h * 2) if pdf_h > 0 else 1700
                block_rect = _map_ocr_bbox_to_pdf_bbox(bb, pw, ph, pdf_w, pdf_h)
                if block_rect is None:
                    continue
                for container_rect in containers:
                    if _bbox_overlap_ratio(container_rect, block_rect) >= 0.30:
                        block["_in_visual_container"] = True
                        sx = pw / pdf_w if pdf_w > 0 else 1.0
                        sy = ph / pdf_h if pdf_h > 0 else 1.0
                        block["_container_bbox"] = [
                            container_rect.x0 * sx,
                            container_rect.y0 * sy,
                            container_rect.x1 * sx,
                            container_rect.y1 * sy,
                        ]
                        break
    finally:
        if owns_handle:
            doc_handle.close()

    return raw_blocks


def _words_to_text(words: Sequence[tuple[BBox, str]]) -> str:
    if not words:
        return ""
    cleaned: list[tuple[BBox, str]] = [
        (wb, str(txt).strip()) for wb, txt in words if str(txt).strip()
    ]
    if not cleaned:
        return ""
    # Sort by vertical midpoint (then x0) so ascenders/punctuation don't fragment lines
    cleaned.sort(key=lambda w: ((w[0].y0 + w[0].y1) * 0.5, w[0].x0))

    # Each cluster: [line_y0, line_y1, list[(x0, text)]]
    clusters: list[list[Any]] = []
    for wb, t in cleaned:
        wy0, wy1 = wb.y0, wb.y1
        wh = max(1e-6, wy1 - wy0)
        best_idx = -1
        best_score = -1.0
        for idx, cl in enumerate(clusters):
            ly0, ly1, _ = cl
            lh = max(1e-6, ly1 - ly0)
            ov = min(wy1, ly1) - max(wy0, ly0)
            ov_ratio = ov / min(wh, lh)
            same_baseline = ov >= 0.0 and abs(wy1 - ly1) <= max(2.5, 0.35 * lh)
            if ov_ratio >= 0.30 or same_baseline:
                score = ov_ratio if ov_ratio >= 0.30 else (0.15 - abs(wy1 - ly1) * 0.01)
                if score > best_score:
                    best_score = score
                    best_idx = idx
        if best_idx >= 0:
            cl = clusters[best_idx]
            cl[2].append((wb.x0, t))
            lh = cl[1] - cl[0]
            # Keep tall/regular glyphs defining the line band without letting tiny punctuation widen it
            if wh >= 0.5 * lh:
                cl[0] = min(cl[0], wy0)
                cl[1] = max(cl[1], wy1)
        else:
            clusters.append([wy0, wy1, [(wb.x0, t)]])

    clusters.sort(key=lambda cl: (cl[0] + cl[1]) * 0.5)
    lines = [
        " ".join(w for _, w in sorted(cl[2], key=lambda item: item[0])).strip()
        for cl in clusters
    ]
    return "\n".join(line for line in lines if line).strip()


def _word_belongs_to_block(word_box: BBox, block_rect: BBox) -> bool:
    cx, cy = word_box.center
    if block_rect.x0 <= cx <= block_rect.x1 and block_rect.y0 <= cy <= block_rect.y1:
        return True
    return _bbox_overlap_ratio(word_box, block_rect) >= 0.30


def _strip_for_comparison(s: str) -> str:
    for src, dst in _LIGATURE_MAP.items():
        s = s.replace(src, dst)
    s = re.sub(r"\$\$?[^$]+\$\$?", "", s)
    s = re.sub(r"\$?\^?\{?\[?\d+[\d,\-]*\]?\}?\$?", "", s)
    s = re.sub(r"[\s\W_]+", "", s)
    return s.lower()


def _backfill_coverage_in_existing(backfill_text: str, existing_text: str) -> float:
    a = _strip_for_comparison(backfill_text)
    b = _strip_for_comparison(existing_text)
    if len(a) < 40 or len(a) < 5 or len(b) < 5:
        return 0.0
    n = 5
    a_grams = {a[i : i + n] for i in range(len(a) - n + 1)}
    b_grams = {b[i : i + n] for i in range(len(b) - n + 1)}
    return (len(a_grams & b_grams) / len(a_grams)) if a_grams else 0.0


def backfill_missing_text_from_pdf(
    raw_blocks: list[dict[str, Any]],
    pdf_path: str | Path | None,
    *,
    backend: PdfBackend | None = None,
    doc_handle: PdfDocumentHandle | None = None,
) -> list[dict[str, Any]]:
    """Fill empty-text blocks from PDF embedded text layer with 5-gram overlap rejection."""
    owns_handle = doc_handle is None
    if doc_handle is None:
        if not pdf_path:
            return raw_blocks
        path = Path(pdf_path)
        if not path.exists():
            return raw_blocks
        try:
            doc_handle = _open_handle(path, backend=backend)
        except Exception:
            return raw_blocks

    try:
        n_pages = doc_handle.page_count
        page_words_cache: dict[int, tuple[tuple[BBox, str], ...]] = {}

        for block in raw_blocks:
            if str(block.get("raw_label") or "") not in TEXT_LIKE_RAW_LABELS:
                continue
            current_text = str(block.get("text") or block.get("block_content") or "").strip()
            if current_text and current_text not in ("[]", "[ ]"):
                continue
            spans = block.get("span_metadata")
            if not spans or not isinstance(spans, list):
                continue

            page_index = int(block.get("page", 1)) - 1
            if page_index < 0 or page_index >= n_pages:
                block["_ocr_raw_status"] = "missing_text_unrecovered"
                block["_ocr_raw_error_type"] = "invalid_page_index"
                continue

            bb = block.get("bbox") or block.get("block_bbox")
            if not bb or len(bb) < 4:
                block["_ocr_raw_status"] = "missing_text_unrecovered"
                block["_ocr_raw_error_type"] = "missing_bbox"
                continue

            pw = float(block.get("page_width") or 0.0)
            ph = float(block.get("page_height") or 0.0)
            if pw <= 0.0 or ph <= 0.0:
                block["_ocr_raw_status"] = "missing_text_unrecovered"
                block["_ocr_raw_error_type"] = "missing_page_dimensions"
                continue

            pdf_w, pdf_h = doc_handle.page_size(page_index)
            rect = _map_ocr_bbox_to_pdf_bbox(bb, pw, ph, pdf_w, pdf_h)
            if rect is None:
                block["_ocr_raw_status"] = "missing_text_unrecovered"
                block["_ocr_raw_error_type"] = "empty_rect"
                continue

            pad_x = max(1.0, rect.width * 0.01)
            pad_y = max(1.0, rect.height * 0.05)
            expanded = BBox(
                max(0.0, rect.x0 - pad_x),
                max(0.0, rect.y0 - pad_y),
                min(pdf_w, rect.x1 + pad_x),
                min(pdf_h, rect.y1 + pad_y),
                CoordinateSpace.PDF_USER,
            )

            if page_index not in page_words_cache:
                try:
                    page_words_cache[page_index] = doc_handle.extract_page_words(page_index)
                except Exception:
                    page_words_cache[page_index] = ()

            all_words = page_words_cache[page_index]
            clipped = [
                (wb, wt)
                for wb, wt in all_words
                if wb.overlaps(expanded) and _word_belongs_to_block(wb, rect)
            ]
            text = _words_to_text(clipped)
            if text:
                same_page_existing = [
                    other
                    for other in raw_blocks
                    if other is not block
                    and other.get("page") == block.get("page")
                    and str(other.get("text") or other.get("block_content") or "").strip()
                ]
                overlaps = any(
                    _backfill_coverage_in_existing(
                        text, str(other.get("text") or other.get("block_content") or "")
                    )
                    >= _BACKFILL_OVERLAP_REJECT_THRESHOLD
                    for other in same_page_existing
                )
                if overlaps:
                    block["_ocr_raw_status"] = "missing_text_rejected"
                    block["_ocr_raw_error_type"] = "backfill_overlaps_existing_text_block"
                    block["_text_source"] = "pdf_text_layer_fallback_rejected"
                else:
                    block["_original_ocr_text"] = ""
                    block["text"] = text
                    block["block_content"] = text
                    block["_text_source"] = "pdf_text_layer_fallback"
                    block["_ocr_raw_status"] = "missing_text_recovered"
                    block["_ocr_raw_error_type"] = "empty_text_with_pdf_evidence"
            else:
                block["_ocr_raw_status"] = "missing_text_unrecovered"
                if not all_words:
                    block["_ocr_raw_error_type"] = "no_pdf_text_layer"
                else:
                    block["_ocr_raw_error_type"] = "empty_text_with_pdf_evidence"
                    block["_text_error"] = "pdf_words_empty"
    finally:
        if owns_handle:
            doc_handle.close()

    return raw_blocks


def pdf_lines_from_evidences(
    page_evidences: Sequence[PageEvidence],
) -> dict[int, list[dict[str, Any]]]:
    """Build normalized PDF line dicts directly from cached/extracted PageEvidence objects."""
    result: dict[int, list[dict[str, Any]]] = {}
    for ev in page_evidences:
        pdf_w = ev.page_width_pt
        pdf_h = ev.page_height_pt
        ocr_w = int(pdf_w * 2) if pdf_w > 0 else 1200
        ocr_h = int(pdf_h * 2) if pdf_h > 0 else 1700
        page_lines: list[dict[str, Any]] = []
        for ln in ev.lines:
            bb_ocr = ln.bbox.denormalize(CoordinateSpace.RASTER, ocr_w, ocr_h)
            page_lines.append(
                {
                    "page": ln.page,
                    "text": ln.text,
                    "bbox": bb_ocr.to_list(),
                    "normalized_bbox": ln.bbox.to_list(),
                    "source_bbox_pdf": (
                        ln.source_bbox_pdf.to_list() if ln.source_bbox_pdf else [0, 0, 0, 0]
                    ),
                    "dir": ln.direction,
                    "source": ln.source,
                }
            )
        result[ev.page] = page_lines
    return result


def extract_pdf_lines_normalized(
    pdf_path: str | Path,
    *,
    backend: PdfBackend | None = None,
    doc_handle: PdfDocumentHandle | None = None,
) -> dict[int, list[dict[str, Any]]]:
    """Single canonical extractor for PDF-native lines normalized to OCR/pixel coordinates."""
    owns_handle = doc_handle is None
    if doc_handle is None:
        if not pdf_path:
            return {}
        path = Path(pdf_path)
        if not path.exists():
            return {}
        try:
            doc_handle = _open_handle(path, backend=backend)
        except Exception:
            return {}

    try:
        result: dict[int, list[dict[str, Any]]] = {}
        for pno in range(doc_handle.page_count):
            try:
                pdf_w, pdf_h = doc_handle.page_size(pno)
                ocr_w = int(pdf_w * 2) if pdf_w > 0 else 1200
                ocr_h = int(pdf_h * 2) if pdf_h > 0 else 1700
                page_lines: list[dict[str, Any]] = []
                for ln in doc_handle.extract_page_lines(pno):
                    bb_ocr = ln.bbox.denormalize(CoordinateSpace.RASTER, ocr_w, ocr_h)
                    page_lines.append(
                        {
                            "page": ln.page,
                            "text": ln.text,
                            "bbox": bb_ocr.to_list(),
                            "normalized_bbox": ln.bbox.to_list(),
                            "source_bbox_pdf": (
                                ln.source_bbox_pdf.to_list() if ln.source_bbox_pdf else [0, 0, 0, 0]
                            ),
                            "dir": ln.direction,
                            "source": ln.source,
                        }
                    )
                result[pno + 1] = page_lines
            except Exception:
                continue
        return result
    finally:
        if owns_handle:
            doc_handle.close()
