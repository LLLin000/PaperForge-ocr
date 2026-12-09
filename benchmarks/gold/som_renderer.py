"""Unbiased Raw-Only Set-of-Mark (SoM) Page Renderer & Duplicate Ghost Detector.

Reads ``canonical/blocks.raw.jsonl`` (never ``blocks.structured.jsonl``) and emits:
  1. Clean rendered PDF page JPEG (unobstructed typography/borders/captions),
  2. Numbered Set-of-Mark JPEG with raw block boxes (#id),
  3. Block manifest metadata in normalized coordinates,
  4. Deterministic ``ghost_map`` for empty raw boxes that duplicate an already-
     recognized filled text block on the same page.
"""

from __future__ import annotations

import base64
import io
import json
import sys
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"

VISUAL_RAW_LABELS = frozenset({"image", "figure", "chart", "table"})
CHROME_IMAGE_RAW_LABELS = frozenset({"header_image", "footer_image"})


@dataclass(frozen=True, slots=True)
class RenderedSomPage:
    page: int
    clean_jpeg_b64: str
    som_jpeg_b64: str
    width: int
    height: int
    manifest: list[dict[str, Any]]
    ghost_map: dict[str, dict[str, Any]] = field(default_factory=dict)


def render_pdf_page_rgb(pdf_path: Path, page_num: int, *, dpi: float = 140.0) -> Any:
    """Render 1-indexed PDF page to RGB uint8 ndarray via Apache-2.0 ``pypdfium2``."""
    import numpy as np
    import pypdfium2 as pdfium

    doc = pdfium.PdfDocument(str(pdf_path))
    try:
        if page_num < 1 or page_num > len(doc):
            raise IndexError(f"Page {page_num} out of bounds for {pdf_path} (pages={len(doc)})")
        page = doc[page_num - 1]
        pil = page.render(scale=dpi / 72.0).to_pil().convert("RGB")
        return np.asarray(pil, dtype=np.uint8)
    finally:
        doc.close()


def load_raw_page_blocks(raw_jsonl_path: Path, page_num: int) -> list[dict[str, Any]]:
    """Load ALL raw blocks for ``page_num`` from ``canonical/blocks.raw.jsonl``."""
    if not raw_jsonl_path.is_file():
        return []
    out: list[dict[str, Any]] = []
    for line in raw_jsonl_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        if isinstance(row, dict) and int(row.get("page") or 0) == page_num:
            out.append(row)
    return out


def _norm_block_bbox(b: dict[str, Any]) -> tuple[float, float, float, float] | None:
    bb = b.get("bbox")
    if not (isinstance(bb, list) and len(bb) >= 4):
        return None
    pw = float(b.get("page_width") or 0.0)
    ph = float(b.get("page_height") or 0.0)
    if pw > 0.0 and ph > 0.0 and max(float(bb[2]), float(bb[3])) > 1.0:
        nx0, ny0, nx1, ny1 = float(bb[0]) / pw, float(bb[1]) / ph, float(bb[2]) / pw, float(bb[3]) / ph
    elif max(float(bb[2]), float(bb[3])) <= 1.0:
        nx0, ny0, nx1, ny1 = float(bb[0]), float(bb[1]), float(bb[2]), float(bb[3])
    else:
        return None
    nx0, nx1 = max(0.0, min(1.0, nx0)), max(0.0, min(1.0, nx1))
    ny0, ny1 = max(0.0, min(1.0, ny0)), max(0.0, min(1.0, ny1))
    if nx1 <= nx0 or ny1 <= ny0:
        return None
    return (nx0, ny0, nx1, ny1)


def _box_intersection(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    return (ix1 - ix0) * (iy1 - iy0)


def detect_duplicate_ghost_blocks(
    raw_blocks: Sequence[dict[str, Any]],
    page_num: int,
    *,
    pdf_path: Path | None = None,
) -> dict[str, dict[str, Any]]:
    """Deterministically detect empty non-visual blocks duplicating a filled text block."""
    page_rows = [dict(b) for b in raw_blocks if int(b.get("page") or page_num) == page_num]
    filled: list[tuple[str, tuple[float, float, float, float]]] = []
    empty_candidates: list[tuple[str, dict[str, Any], tuple[float, float, float, float]]] = []

    for b in page_rows:
        bid = b.get("block_id")
        if bid is None:
            continue
        bid_s = str(bid)
        rl = str(b.get("raw_label") or "").lower()
        if rl in VISUAL_RAW_LABELS or rl in CHROME_IMAGE_RAW_LABELS:
            continue
        nb = _norm_block_bbox(b)
        if nb is None:
            continue
        txt = str(b.get("text") or "").strip()
        if txt and txt not in ("[]", "[ ]"):
            filled.append((bid_s, nb))
        else:
            empty_candidates.append((bid_s, b, nb))

    ghost_map: dict[str, dict[str, Any]] = {}
    if not empty_candidates:
        return ghost_map

    # 1. Geometric containment check against filled text blocks on the same page
    remaining_for_pdf: list[dict[str, Any]] = []
    for bid_s, blk, nb in empty_candidates:
        area = max(1e-9, (nb[2] - nb[0]) * (nb[3] - nb[1]))
        matched_parent: str | None = None
        best_cov = 0.0
        for p_id, p_nb in filled:
            inter = _box_intersection(nb, p_nb)
            cov = inter / area
            if cov >= 0.70 and cov > best_cov:
                best_cov = cov
                matched_parent = p_id
        if matched_parent is not None:
            ghost_map[bid_s] = {
                "reason": "geometric_overlap_with_filled_text",
                "overlaps_block_id": matched_parent,
                "overlap_ratio": round(best_cov, 4),
            }
        else:
            remaining_for_pdf.append(blk)

    # 2. PDF text-layer 5-gram overlap check via PaperForge-ocr's exact backfill gate
    if remaining_for_pdf and pdf_path is not None and pdf_path.is_file():
        if str(SRC_ROOT) not in sys.path:
            sys.path.insert(0, str(SRC_ROOT))
        from paperforge_ocr.evidence.pdf_spans import (
            backfill_missing_text_from_pdf,
            backfill_span_metadata_from_pdf,
        )

        probe_rows = [dict(b) for b in page_rows]
        try:
            backfill_span_metadata_from_pdf(probe_rows, pdf_path)
            backfill_missing_text_from_pdf(probe_rows, pdf_path)
            for pb in probe_rows:
                bid_s = str(pb.get("block_id") or "")
                if bid_s not in ghost_map and pb.get("_ocr_raw_error_type") == "backfill_overlaps_existing_text_block":
                    ghost_map[bid_s] = {
                        "reason": "pdf_text_5gram_overlap_with_existing_block",
                        "overlaps_block_id": None,
                        "overlap_ratio": 1.0,
                    }
        except Exception:
            pass

    return ghost_map


def _encode_jpeg_b64(img: Any, *, quality: int = 84) -> str:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def render_raw_som_pair(
    *,
    pdf_path: Path,
    page_num: int,
    raw_blocks: Sequence[dict[str, Any]],
    dpi: float = 140.0,
    quality: int = 84,
    exclude_duplicate_ghosts: bool = True,
) -> RenderedSomPage | None:
    """Render clean page JPEG and unbiased raw-only SoM JPEG for ``page_num``."""
    from PIL import Image, ImageDraw, ImageFont

    try:
        arr = render_pdf_page_rgb(pdf_path, page_num, dpi=dpi)
    except Exception:
        return None

    ghost_map = (
        detect_duplicate_ghost_blocks(raw_blocks, page_num, pdf_path=pdf_path)
        if exclude_duplicate_ghosts
        else {}
    )

    clean_img = Image.fromarray(arr)
    som_img = clean_img.copy()
    draw = ImageDraw.Draw(som_img)
    try:
        font = ImageFont.truetype("arial.ttf", 13)
    except Exception:
        font = ImageFont.load_default()

    w_img, h_img = som_img.width, som_img.height
    manifest: list[dict[str, Any]] = []

    for b in raw_blocks:
        if int(b.get("page") or page_num) != page_num:
            continue
        bid = b.get("block_id")
        if bid is None:
            continue
        bid_s = str(bid)
        if bid_s in ghost_map:
            continue
        nb = _norm_block_bbox(b)
        if nb is None:
            continue
        nx0, ny0, nx1, ny1 = nb
        x0, y0 = int(nx0 * w_img), int(ny0 * h_img)
        x1, y1 = int(nx1 * w_img), int(ny1 * h_img)
        if x1 <= x0 + 2 or y1 <= y0 + 2:
            continue

        rl = str(b.get("raw_label") or "")
        col = (220, 38, 38) if rl.lower() in VISUAL_RAW_LABELS else (37, 99, 235)
        draw.rectangle([x0, y0, x1, y1], outline=col, width=2)
        tag = f"#{bid_s}"
        tag_top = max(0, y0 - 15)
        draw.rectangle([x0, tag_top, min(w_img, x0 + len(tag) * 8 + 6), max(15, y0)], fill=col)
        draw.text((x0 + 3, max(0, y0 - 14)), tag, fill=(255, 255, 255), font=font)

        text = str(b.get("text") or "")
        manifest.append(
            {
                "id": bid_s,
                "raw_label": rl,
                "raw_order": b.get("raw_order"),
                "bbox_norm": [round(nx0, 4), round(ny0, 4), round(nx1, 4), round(ny1, 4)],
                "text_len": len(text.strip()),
                "text": text[:200],
            }
        )

    return RenderedSomPage(
        page=page_num,
        clean_jpeg_b64=_encode_jpeg_b64(clean_img, quality=quality),
        som_jpeg_b64=_encode_jpeg_b64(som_img, quality=quality),
        width=w_img,
        height=h_img,
        manifest=manifest,
        ghost_map=ghost_map,
    )
