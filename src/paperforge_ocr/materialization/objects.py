"""Transactional figure/table/orphan object cropping and markdown materialization.

All PDF rendering and clip-cropping routes through ``paperforge_ocr.pdf.PdfBackend``
(``PdfiumBackend`` by default). Zero ``fitz``/``pymupdf``/``pdfplumber`` or host imports,
and zero Obsidian wikilinks or hardcoded ``../../`` relative paths.
"""

from __future__ import annotations

import contextlib
import json
import multiprocessing
import os
import re
import shutil
import sys
import tempfile
import threading
import time
import uuid
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image

from paperforge_ocr.ir.geometry import BBox, CoordinateSpace
from paperforge_ocr.materialization.math_text import normalize_ocr_math_text
from paperforge_ocr.materialization.table_format import table_html_to_lines
from paperforge_ocr.pdf import PdfBackend, PdfDocumentHandle, get_pdf_backend

_RENDER_LOCKS: dict[tuple[str, int], threading.Lock] = {}
_RENDER_LOCKS_LOCK = threading.Lock()

_BYTES_PER_PIXEL = 3
_MAX_PAGE_PIXELS = 100_000_000
_DEFAULT_MAX_BYTES = 64 * 1024 * 1024
_DEFAULT_CLIP_DPI = 288.0  # 4x 72pt zoom equivalence

_MANAGED_ASSET_DIRS = ("figures", "tables", "orphans")
_MANAGED_RENDER_DIRS = ("figures", "tables")
_MANAGED_ASSET_EXTS = frozenset({".jpg", ".jpeg", ".png", ".webp"})
_MANAGED_RENDER_EXTS = frozenset({".md"})


def _get_render_lock(page_cache_dir: Path, page_num: int) -> threading.Lock:
    key = (str(page_cache_dir), page_num)
    with _RENDER_LOCKS_LOCK:
        if key not in _RENDER_LOCKS:
            _RENDER_LOCKS[key] = threading.Lock()
        return _RENDER_LOCKS[key]


def render_figure_object_markdown(figure: dict[str, Any]) -> str:
    caption = figure.get("caption", "")
    image_relpath = str(figure.get("image_relpath", "") or "")
    image_ref = str(figure.get("image_ref") or image_relpath)
    label = figure.get("display_label")
    if not label:
        figure_id = str(figure.get("figure_id", "") or "")
        if figure_id.startswith("unresolved_cluster_") or figure_id.startswith("cluster_"):
            label = "Unresolved Figure Candidate"
        elif figure_id and not figure_id.startswith("orphan_"):
            m = re.search(r"\d+", figure_id)
            num = str(int(m.group())) if m else figure_id
            label = f"Figure {num}"
        else:
            label = "Orphan Media"

    was_cropped = figure.get("was_cropped", True)
    parts = [f"# {label}", ""]
    if was_cropped and image_ref:
        parts.append(f"![]({image_ref})")
    parts.append("")
    if caption:
        parts.append("## Legend")
        parts.append(normalize_ocr_math_text(str(caption)))
    if figure.get("page"):
        parts.append("")
        parts.append(f"*Page {figure['page']}*")
    parts.append("")
    parts.append("---")
    return "\n".join(parts)


def render_table_object_markdown(table: dict[str, Any]) -> str:
    caption = table.get("caption", "")
    image_relpath = str(table.get("image_relpath", "") or "")
    image_ref = str(table.get("image_ref") or image_relpath)

    formal_num = table.get("formal_table_number")
    if formal_num is not None:
        label = f"Table {formal_num}"
    else:
        table_id_raw = str(table.get("table_id", "unknown") or "unknown")
        m = re.search(r"\d+", table_id_raw)
        table_id = str(int(m.group())) if m else table_id_raw
        label = f"Table {table_id}"

    cropped = bool(table.get("was_cropped", False))
    parts = [f"# {label}", ""]
    if cropped and image_ref:
        parts.append(f"![]({image_ref})")
        parts.append("")
    if caption:
        parts.append("## Caption")
        parts.append(normalize_ocr_math_text(str(caption)))
    note_texts = [normalize_ocr_math_text(str(t)) for t in table.get("note_texts", []) if t]
    if note_texts:
        parts.append("")
        parts.append("## Notes")
        parts.extend(note_texts)
    assistive = str(table.get("assistive_text", "") or "").strip()
    if assistive and not cropped:
        parts.append("")
        parts.append("> Table image unavailable: source asset geometry missing; showing extracted content below.")
        parts.append("")
        parts.append("## Extracted content")
        if assistive.lower().startswith("<table"):
            for line in table_html_to_lines(assistive):
                if line.strip():
                    parts.append(normalize_ocr_math_text(line))
        else:
            parts.append(normalize_ocr_math_text(assistive))
    if table.get("page"):
        parts.append("")
        parts.append(f"*Page {table['page']}*")
    parts.append("")
    parts.append("---")
    return "\n".join(parts)


def _write_object_markdown(md: str, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(md.strip() + "\n", encoding="utf-8")


def _find_cached_page_image(page_cache_dir: Path | None, page_num: int) -> Path | None:
    if page_cache_dir is None:
        return None
    for suffix in (".png", ".jpg"):
        candidate = page_cache_dir / f"page_{page_num:03d}{suffix}"
        if candidate.exists():
            return candidate
    return None


def crop_block_asset(page_image_path: Path, bbox: list[int], destination: Path) -> bool:
    """Crop ``bbox`` from a cached raster page image onto ``destination``."""
    if destination.exists():
        return True
    try:
        with Image.open(page_image_path) as img:
            x1, y1, x2, y2 = (max(0, int(v)) for v in bbox[:4])
            if x2 <= x1 or y2 <= y1:
                return False
            crop = img.crop((x1, y1, x2, y2))
            destination.parent.mkdir(parents=True, exist_ok=True)
            crop.save(destination)
            return True
    except Exception:
        return False


def render_pdf_page_cached(
    pdf_doc: PdfDocumentHandle,
    page_index: int,
    target_width: int,
    target_height: int,
    destination: Path,
) -> Path | None:
    """Render 1-based ``page_index`` via ``PdfDocumentHandle`` into ``destination``."""
    if destination.exists():
        return destination
    page_count = getattr(pdf_doc, "page_count", 0)
    if not pdf_doc or page_index < 1 or page_index > page_count:
        return None
    try:
        target_size = (
            (int(target_width), int(target_height))
            if target_width > 0 and target_height > 0
            else None
        )
        img = pdf_doc.render_page_rgb(page_index - 1, dpi=144.0, target_size=target_size)
        destination.parent.mkdir(parents=True, exist_ok=True)
        img.save(str(destination))
        return destination
    except Exception:
        return None


def render_workers_default() -> int:
    """Parallel render workers; ``PAPERFORGE_RENDER_WORKERS`` overrides (0/1 = off)."""
    raw = os.environ.get("PAPERFORGE_RENDER_WORKERS", "").strip()
    if raw:
        try:
            return max(0, int(raw))
        except ValueError:
            return 0
    if os.environ.get("PAPERFORGE_IN_REBUILD_WORKER") == "1":
        return 1
    try:
        if multiprocessing.current_process().name != "MainProcess":
            return 1
    except Exception:
        pass
    if sys.platform == "win32":
        return 1
    return max(1, min(4, (os.cpu_count() or 2) // 2))


_WORKER_HANDLES: dict[tuple[str, str], PdfDocumentHandle] = {}


def _render_page_worker(
    pdf_path: str, backend_name: str, page_num: int, width: int, height: int
) -> tuple[int, int, int, int, int, bytes]:
    """Process-pool worker: render one page via PdfBackend to raw RGB bytes."""
    key = (pdf_path, backend_name)
    handle = _WORKER_HANDLES.get(key)
    if handle is None:
        handle = _WORKER_HANDLES[key] = get_pdf_backend(backend_name).open(pdf_path)
    img = handle.render_page_rgb(page_num - 1, target_size=(width, height))
    return page_num, width, height, img.width, img.height, img.tobytes()


class PageRenderContext:
    """Byte-bounded in-memory LRU page image cache backed by ``PdfDocumentHandle``."""

    def __init__(
        self,
        pdf_doc: PdfDocumentHandle | Any | None = None,
        max_entries: int = 4,
        max_bytes: int = _DEFAULT_MAX_BYTES,
        *,
        pdf_path: str | Path | None = None,
        pdf_backend: PdfBackend | str | None = None,
    ) -> None:
        self._owns_doc = False
        self._backend_name = (
            pdf_backend.name
            if isinstance(pdf_backend, PdfBackend)
            else str(pdf_backend or "pdfium")
        )
        if pdf_doc is None and pdf_path is not None:
            backend = (
                pdf_backend
                if isinstance(pdf_backend, PdfBackend)
                else get_pdf_backend(self._backend_name)
            )
            pdf_doc = backend.open(pdf_path)
            self._owns_doc = True
        self._doc = pdf_doc
        self._pdf_path = str(pdf_path) if pdf_path is not None else getattr(pdf_doc, "_path", None)
        if isinstance(self._pdf_path, Path):
            self._pdf_path = str(self._pdf_path)
        self._images: dict[tuple[int, int, int], Image.Image] = {}
        self._entry_bytes: dict[tuple[int, int, int], int] = {}
        self._bytes = 0
        self._lock = threading.Lock()
        self._pool: ProcessPoolExecutor | None = None
        try:
            self._max_entries = max(1, int(max_entries))
        except (TypeError, ValueError):
            self._max_entries = 4
        try:
            self._max_bytes = max(1, int(max_bytes))
        except (TypeError, ValueError):
            self._max_bytes = _DEFAULT_MAX_BYTES

    @property
    def max_bytes(self) -> int:
        return self._max_bytes

    @property
    def max_entries(self) -> int:
        return self._max_entries

    @property
    def cache_bytes(self) -> int:
        with self._lock:
            return self._bytes

    def _doc_page_count(self) -> int:
        if self._doc is None:
            return 0
        if hasattr(self._doc, "page_count"):
            return int(self._doc.page_count)
        try:
            return len(self._doc)
        except TypeError:
            return 0

    def _store(self, key: tuple[int, int, int], img: Image.Image) -> None:
        entry_bytes = img.width * img.height * _BYTES_PER_PIXEL
        if entry_bytes <= self._max_bytes:
            self._images.pop(key, None)
            self._images[key] = img
            self._entry_bytes[key] = entry_bytes
            self._bytes += entry_bytes
            while len(self._images) > self._max_entries or self._bytes > self._max_bytes:
                oldest = next(iter(self._images))
                self._images.pop(oldest)
                self._bytes -= self._entry_bytes.pop(oldest, 0)

    def prefetch(self, requests: Any, workers: int | None = None) -> int:
        """Render missing ``(page, width, height)`` requests in parallel."""
        n_workers = render_workers_default() if workers is None else int(workers)
        path = self._pdf_path or getattr(self._doc, "name", None)
        if n_workers <= 1 or self._doc is None or not path:
            return 0
        n_pages = self._doc_page_count()
        todo: list[tuple[int, int, int]] = []
        with self._lock:
            for page_num, w, h in requests:
                try:
                    page_num, w, h = int(page_num), int(w), int(h)
                except (TypeError, ValueError):
                    continue
                key = (page_num, w, h)
                if (
                    w <= 0
                    or h <= 0
                    or key in todo
                    or key in self._images
                    or w * h > _MAX_PAGE_PIXELS
                    or w * h * _BYTES_PER_PIXEL > self._max_bytes
                    or not 1 <= page_num <= n_pages
                ):
                    continue
                todo.append(key)
        if len(todo) < 2:
            return 0
        window = max(
            1,
            min(
                self._max_entries,
                self._max_bytes // max(1, max(w * h for _p, w, h in todo) * _BYTES_PER_PIXEL),
            ),
        )
        todo = todo[:window]
        if len(todo) < 2:
            return 0
        try:
            if self._pool is None:
                self._pool = ProcessPoolExecutor(max_workers=min(n_workers, window))
            futures = [
                self._pool.submit(_render_page_worker, str(path), self._backend_name, p, w, h)
                for p, w, h in todo
            ]
            done = 0
            for fut in futures:
                p, w, h, pw, ph, data = fut.result()
                img = Image.frombytes("RGB", (pw, ph), data)
                with self._lock:
                    if (p, w, h) not in self._images:
                        self._store((p, w, h), img)
                        done += 1
            return done
        except Exception:
            self.close()
            return 0

    def close(self) -> None:
        pool, self._pool = self._pool, None
        if pool is not None:
            with contextlib.suppress(Exception):
                pool.shutdown(wait=False, cancel_futures=True)
        if self._owns_doc and self._doc is not None:
            self._owns_doc = False
            with contextlib.suppress(Exception):
                self._doc.close()

    def get_page_image(
        self, page_num: int, page_width: int, page_height: int
    ) -> Image.Image | None:
        """Return a cached or freshly rasterized RGB PIL Image for 1-based ``page_num``."""
        try:
            width, height = int(page_width), int(page_height)
        except (TypeError, ValueError):
            return None
        if width <= 0 or height <= 0:
            return None
        if width * height > _MAX_PAGE_PIXELS or width * height * _BYTES_PER_PIXEL > self._max_bytes:
            return None

        key = (page_num, width, height)
        with self._lock:
            if (cached := self._images.pop(key, None)) is not None:
                self._images[key] = cached
                return cached
            if self._doc is None or page_num < 1 or page_num > self._doc_page_count():
                return None
            try:
                img = self._doc.render_page_rgb(page_num - 1, target_size=(width, height))
                self._store(key, img)
                return img
            except Exception:
                return None

    def crop_region(
        self,
        page_num: int,
        bbox: tuple[float, float, float, float],
        *,
        page_width: int = 0,
        page_height: int = 0,
        dpi: float = _DEFAULT_CLIP_DPI,
    ) -> Image.Image | None:
        """Thread-safe region clip via the underlying ``PdfDocumentHandle``."""
        with self._lock:
            if self._doc is None or page_num < 1 or page_num > self._doc_page_count():
                return None
            crop_box = _to_pdf_crop_bbox(bbox, page_width=page_width, page_height=page_height)
            return self._doc.crop_region_rgb(page_num - 1, crop_box, dpi=dpi)


def _to_pdf_crop_bbox(
    bbox: tuple[float, float, float, float],
    *,
    page_width: int = 0,
    page_height: int = 0,
) -> BBox:
    x0, y0, x1, y1 = (float(v) for v in bbox[:4])
    if page_width > 0 and page_height > 0:
        if x1 <= 1.0 and y1 <= 1.0 and page_width <= 1 and page_height <= 1:
            return BBox(x0, y0, x1, y1, CoordinateSpace.PAGE_NORMALIZED).clamped()
        return BBox(
            x0 / float(page_width),
            y0 / float(page_height),
            x1 / float(page_width),
            y1 / float(page_height),
            CoordinateSpace.PAGE_NORMALIZED,
        ).clamped()
    # Fallback when pixel dims unknown: assume 2x (144 DPI) OCR space
    return BBox(x0 / 2.0, y0 / 2.0, x1 / 2.0, y1 / 2.0, CoordinateSpace.PDF_USER)


@dataclass(frozen=True)
class CropResult:
    """Structured crop outcome; bool callers retain the boolean success contract."""

    success: bool
    stage: str
    reason: str

    def __bool__(self) -> bool:
        return self.success

    def to_dict(self) -> dict[str, Any]:
        return {"success": self.success, "stage": self.stage, "reason": self.reason}


def _crop_asset_from_pdf(
    pdf_path: Path | None,
    page_num: int,
    bbox: list[float],
    dst: Path,
    *,
    page_width: int = 0,
    page_height: int = 0,
    page_cache_dir: Path | None = None,
    pdf_doc: PdfDocumentHandle | Any | None = None,
    pdf_doc_provider: Callable[[], Any | None] | None = None,
    rotation_deg: int = 0,
    page_render_context: PageRenderContext | None = None,
    use_disk_page_cache: bool = True,
    prefer_crop_region: bool = False,
    clip_dpi: float = _DEFAULT_CLIP_DPI,
    return_result: bool = False,
    page_image_provider: Callable[[int], Path | None] | None = None,
    pdf_backend: PdfBackend | str | None = None,
) -> bool | CropResult:
    """3-tier PDF cropping routed through ``PdfBackend`` (``PdfiumBackend`` default)."""

    def finish(result: CropResult) -> bool | CropResult:
        return result if return_result else result.success

    try:
        numeric_bbox = tuple(int(value) for value in bbox[:4])
    except (TypeError, ValueError):
        return finish(CropResult(False, "input", "bbox_invalid"))
    if len(numeric_bbox) != 4 or numeric_bbox[2] <= numeric_bbox[0] or numeric_bbox[3] <= numeric_bbox[1]:
        return finish(CropResult(False, "input", "bbox_invalid"))

    if dst.exists():
        with contextlib.suppress(Exception):
            dst.unlink()

    def _provider_image_result() -> CropResult | None:
        if rotation_deg or page_image_provider is None:
            return None
        try:
            fallback_path = page_image_provider(page_num)
        except Exception:
            return None
        if fallback_path is None:
            return None
        ok = crop_block_asset(fallback_path, list(numeric_bbox), dst)
        return CropResult(bool(ok), "materialize" if ok else "crop", "success" if ok else "crop_failed")

    # Tier 1: In-memory PageRenderContext cache (skip full-page rasterization for single-crop pages)
    if (
        not prefer_crop_region
        and page_render_context is not None
        and page_width > 0
        and page_height > 0
        and not rotation_deg
    ):
        img = page_render_context.get_page_image(page_num, page_width, page_height)
        if img is not None:
            try:
                crop = img.crop(numeric_bbox)
                dst.parent.mkdir(parents=True, exist_ok=True)
                crop.save(dst)
                return finish(CropResult(True, "materialize", "success"))
            except Exception:
                return finish(CropResult(False, "crop", "crop_write_failed"))

    # Tier 2: Historical disk page raster cache
    if page_cache_dir is not None and not rotation_deg:
        cached_page_image = _find_cached_page_image(page_cache_dir, page_num)
        if cached_page_image is not None:
            ok = crop_block_asset(cached_page_image, list(numeric_bbox), dst)
            return finish(
                CropResult(bool(ok), "materialize" if ok else "crop", "success" if ok else "crop_failed")
            )

    # Tier 3: Direct PDF clip + render via PdfBackend
    if (
        pdf_doc is None
        and pdf_doc_provider is None
        and page_render_context is not None
        and getattr(page_render_context, "_doc", None) is not None
        and not (use_disk_page_cache and page_width > 0 and page_height > 0 and page_cache_dir is not None and not rotation_deg)
    ):
        try:
            n_pages = page_render_context._doc_page_count()
            if page_num < 1 or page_num > n_pages:
                fb = _provider_image_result()
                return finish(fb if fb is not None else CropResult(False, "crop", "page_out_of_range"))
            img = page_render_context.crop_region(
                page_num,
                numeric_bbox,
                page_width=page_width,
                page_height=page_height,
                dpi=clip_dpi,
            )
            if img is None:
                fb = _provider_image_result()
                return finish(fb if fb is not None else CropResult(False, "crop", "crop_failed"))
            dst.parent.mkdir(parents=True, exist_ok=True)
            if rotation_deg:
                img = img.rotate(rotation_deg, expand=True, resample=Image.Resampling.LANCZOS)
            img.save(str(dst))
            return finish(CropResult(True, "materialize", "success"))
        except Exception:
            fb = _provider_image_result()
            return finish(fb if fb is not None else CropResult(False, "crop", "crop_failed"))

    created_doc: PdfDocumentHandle | None = None
    doc: PdfDocumentHandle | Any | None = pdf_doc
    if doc is None and pdf_doc_provider is not None:
        try:
            doc = pdf_doc_provider()
        except Exception:
            fb = _provider_image_result()
            return finish(fb if fb is not None else CropResult(False, "pdf_open", "pdf_provider_failed"))
        if doc is None:
            fb = _provider_image_result()
            return finish(fb if fb is not None else CropResult(False, "pdf_open", "pdf_not_available"))

    if doc is None:
        if pdf_path is None:
            fb = _provider_image_result()
            return finish(fb if fb is not None else CropResult(False, "pdf_open", "pdf_not_available"))
        if not pdf_path.exists():
            fb = _provider_image_result()
            return finish(fb if fb is not None else CropResult(False, "pdf_open", "pdf_not_found"))
        try:
            backend = (
                pdf_backend
                if isinstance(pdf_backend, PdfBackend)
                else get_pdf_backend(str(pdf_backend or "pdfium"))
            )
            created_doc = backend.open(pdf_path)
        except Exception:
            fb = _provider_image_result()
            return finish(fb if fb is not None else CropResult(False, "pdf_open", "pdf_open_failed"))
        doc = created_doc

    try:
        if (
            use_disk_page_cache
            and page_width > 0
            and page_height > 0
            and page_cache_dir is not None
            and not rotation_deg
        ):
            lock = _get_render_lock(page_cache_dir, page_num)
            with lock:
                cached_page_image = _find_cached_page_image(page_cache_dir, page_num)
                if cached_page_image is not None:
                    ok = crop_block_asset(cached_page_image, list(numeric_bbox), dst)
                    return finish(
                        CropResult(
                            bool(ok),
                            "materialize" if ok else "crop",
                            "success" if ok else "crop_failed",
                        )
                    )
                page_image_path = page_cache_dir / f"page_{page_num:03d}.png"
                rendered = render_pdf_page_cached(
                    doc,
                    page_num,
                    target_width=page_width,
                    target_height=page_height,
                    destination=page_image_path,
                )
                if not rendered:
                    return finish(CropResult(False, "page_render", "page_render_failed"))
                ok = crop_block_asset(rendered, list(numeric_bbox), dst)
                return finish(
                    CropResult(
                        bool(ok), "materialize" if ok else "crop", "success" if ok else "crop_failed"
                    )
                )

        n_pages = int(getattr(doc, "page_count", 0) or (len(doc) if hasattr(doc, "__len__") else 0))
        if page_num < 1 or page_num > n_pages:
            fb = _provider_image_result()
            return finish(fb if fb is not None else CropResult(False, "crop", "page_out_of_range"))

        crop_ir = _to_pdf_crop_bbox(numeric_bbox, page_width=page_width, page_height=page_height)
        try:
            img = doc.crop_region_rgb(page_num - 1, crop_ir, dpi=_DEFAULT_CLIP_DPI)
        except Exception:
            return finish(_provider_image_result() or CropResult(False, "crop", "crop_failed"))

        dst.parent.mkdir(parents=True, exist_ok=True)
        if rotation_deg:
            img = img.rotate(rotation_deg, expand=True, resample=Image.Resampling.LANCZOS)
        img.save(str(dst))
        return finish(CropResult(True, "materialize", "success"))
    except Exception:
        return finish(CropResult(False, "crop", "crop_failed"))
    finally:
        if created_doc is not None:
            with contextlib.suppress(Exception):
                created_doc.close()


def _coerce_crop_result(value: bool | CropResult) -> CropResult:
    if isinstance(value, CropResult):
        return value
    return CropResult(bool(value), "materialize" if value else "crop", "success" if value else "unknown")


def _materialization_record(
    *,
    kind: str,
    object_id: str,
    asset_path: str,
    render_path: str,
    pdf_path: Path | None,
    attempts: list[CropResult],
    no_attempt_reason: str,
) -> dict[str, Any]:
    result = attempts[-1] if attempts else CropResult(False, "input", no_attempt_reason)
    return {
        "object_id": object_id,
        "kind": kind,
        "status": "materialized" if result.success else "failed",
        "stage": result.stage,
        "reason": result.reason,
        "pdf_input": "available" if pdf_path is not None and pdf_path.is_file() else "missing",
        "asset_path": asset_path,
        "render_path": render_path,
        "attempts": [attempt.to_dict() for attempt in attempts],
    }


def _is_valid_bbox(bbox: list[float] | tuple[float, ...] | None) -> bool:
    return (
        bool(bbox)
        and len(bbox) >= 4
        and bbox[0] >= 0
        and bbox[1] >= 0
        and bbox[2] > bbox[0]
        and bbox[3] > bbox[1]
    )


def _write_figure_object_task(
    data: dict[str, Any],
    *,
    pdf_path: Path | None,
    page_cache_dir: Path | None,
    page_render_context: PageRenderContext | None = None,
    use_disk_page_cache: bool = False,
    prefer_crop_region: bool = False,
    clip_dpi: float = _DEFAULT_CLIP_DPI,
    asset_dir: Path,
    render_dir: Path,
    page_image_provider: Callable[[int], Path | None] | None = None,
    pdf_backend: PdfBackend | str | None = None,
) -> dict[str, Any]:
    fig_id = data["fig_id"]
    page = data["page"]
    page_width = data["page_width"]
    page_height = data["page_height"]
    crop_bbox = data["crop_bbox"]
    rotation_deg = data.get("rotation_deg", 0)
    caption = data.get("caption", "")
    asset_path_rel = data["asset_path_rel"]
    asset_path_abs = asset_dir / f"{fig_id}.jpg"
    attempts: list[CropResult] = []
    was_cropped = False

    def attempt(bbox: list[float]) -> bool:
        nonlocal was_cropped
        if not _is_valid_bbox(bbox):
            return False
        result = _coerce_crop_result(
            _crop_asset_from_pdf(
                pdf_path,
                page,
                bbox,
                asset_path_abs,
                page_width=page_width,
                page_height=page_height,
                page_cache_dir=page_cache_dir,
                rotation_deg=rotation_deg,
                page_render_context=page_render_context,
                use_disk_page_cache=use_disk_page_cache,
                prefer_crop_region=prefer_crop_region,
                clip_dpi=clip_dpi,
                return_result=True,
                page_image_provider=page_image_provider,
                pdf_backend=pdf_backend,
            )
        )
        attempts.append(result)
        was_cropped = result.success
        return was_cropped

    if not attempt(crop_bbox):
        for asset_info in data.get("matched_assets", []):
            if attempt(asset_info.get("bbox", [0, 0, 0, 0])):
                break

    md = render_figure_object_markdown(
        {
            "figure_id": fig_id,
            "display_label": data.get("display_label"),
            "page": page,
            "caption": caption,
            "image_relpath": asset_path_rel,
            "confidence": data.get("confidence", 0.5),
            "was_cropped": was_cropped,
        }
    )
    _write_object_markdown(md, render_dir / f"{fig_id}.md")
    return _materialization_record(
        kind="figure",
        object_id=fig_id,
        asset_path=asset_path_rel,
        render_path=f"render/figures/{fig_id}.md",
        pdf_path=pdf_path,
        attempts=attempts,
        no_attempt_reason="bbox_missing",
    )


def _write_table_object_task(
    data: dict[str, Any],
    *,
    pdf_path: Path | None,
    page_cache_dir: Path | None,
    page_render_context: PageRenderContext | None = None,
    use_disk_page_cache: bool = False,
    prefer_crop_region: bool = False,
    clip_dpi: float = _DEFAULT_CLIP_DPI,
    asset_dir: Path,
    render_dir: Path,
    page_image_provider: Callable[[int], Path | None] | None = None,
    pdf_backend: PdfBackend | str | None = None,
) -> dict[str, Any]:
    tbl_id = data["tbl_id"]
    page = data["page"]
    page_width = data["page_width"]
    page_height = data["page_height"]
    crop_bbox = data["crop_bbox"]
    rotation_deg = data.get("rotation_deg", 0)
    caption = data.get("caption", "")
    asset_path_rel = data["asset_path_rel"]
    asset_path_abs = asset_dir / f"{tbl_id}.jpg"
    attempts: list[CropResult] = []
    was_cropped = False

    if data.get("has_asset") and _is_valid_bbox(crop_bbox):
        result = _coerce_crop_result(
            _crop_asset_from_pdf(
                pdf_path,
                page,
                crop_bbox,
                asset_path_abs,
                page_width=page_width,
                page_height=page_height,
                page_cache_dir=page_cache_dir,
                rotation_deg=rotation_deg,
                page_render_context=page_render_context,
                use_disk_page_cache=use_disk_page_cache,
                prefer_crop_region=prefer_crop_region,
                clip_dpi=clip_dpi,
                return_result=True,
                page_image_provider=page_image_provider,
                pdf_backend=pdf_backend,
            )
        )
        attempts.append(result)
        was_cropped = result.success

    assistive = str(data.get("assistive_text", "") or "").strip()
    if not was_cropped and not assistive:
        rec = _materialization_record(
            kind="table",
            object_id=tbl_id,
            asset_path=asset_path_rel,
            render_path="",
            pdf_path=pdf_path,
            attempts=attempts,
            no_attempt_reason="source_asset_unavailable",
        )
        rec["status"] = "skipped"
        return rec

    md = render_table_object_markdown(
        {
            "table_id": tbl_id,
            "page": page,
            "caption": caption,
            "image_relpath": asset_path_rel,
            "was_cropped": was_cropped,
            "confidence": 0.85 if was_cropped else 0.4,
            "formal_table_number": data.get("formal_table_number"),
            "note_texts": data.get("note_texts", []),
            "note_match_reason": data.get("note_match_reason", ""),
            "assistive_text": assistive,
        }
    )
    _write_object_markdown(md, render_dir / f"{tbl_id}.md")
    return _materialization_record(
        kind="table",
        object_id=tbl_id,
        asset_path=asset_path_rel,
        render_path=f"render/tables/{tbl_id}.md",
        pdf_path=pdf_path,
        attempts=attempts,
        no_attempt_reason="source_asset_unavailable",
    )


def _write_orphan_object_task(
    data: dict[str, Any],
    *,
    pdf_path: Path | None,
    page_cache_dir: Path | None,
    page_render_context: PageRenderContext | None = None,
    use_disk_page_cache: bool = False,
    prefer_crop_region: bool = False,
    clip_dpi: float = _DEFAULT_CLIP_DPI,
    asset_dir: Path,
    render_dir: Path,
    page_image_provider: Callable[[int], Path | None] | None = None,
    pdf_backend: PdfBackend | str | None = None,
) -> dict[str, Any]:
    orphan_id = data["orphan_id"]
    page = data["page"]
    page_width = data["page_width"]
    page_height = data["page_height"]
    bbox = data["bbox"]
    asset_path_rel = data["asset_path_rel"]
    asset_path_abs = asset_dir / f"{orphan_id}.jpg"
    attempts: list[CropResult] = []
    was_cropped = False

    if _is_valid_bbox(bbox):
        result = _coerce_crop_result(
            _crop_asset_from_pdf(
                pdf_path,
                page,
                bbox,
                asset_path_abs,
                page_width=page_width,
                page_height=page_height,
                page_cache_dir=page_cache_dir,
                page_render_context=page_render_context,
                use_disk_page_cache=use_disk_page_cache,
                prefer_crop_region=prefer_crop_region,
                clip_dpi=clip_dpi,
                return_result=True,
                page_image_provider=page_image_provider,
                pdf_backend=pdf_backend,
            )
        )
        attempts.append(result)
        was_cropped = result.success

    md = render_figure_object_markdown(
        {
            "figure_id": orphan_id,
            "page": page,
            "caption": "",
            "image_relpath": asset_path_rel,
            "confidence": 0.3,
            "was_cropped": was_cropped,
        }
    )
    _write_object_markdown(md, render_dir / f"{orphan_id}.md")
    return _materialization_record(
        kind="orphan",
        object_id=orphan_id,
        asset_path=asset_path_rel,
        render_path=f"render/figures/{orphan_id}.md",
        pdf_path=pdf_path,
        attempts=attempts,
        no_attempt_reason="bbox_missing",
    )


def _write_materialization_provenance(render_root: Path, records: list[dict[str, Any]]) -> None:
    status_counts: dict[str, int] = {}
    stage_counts: dict[str, int] = {}
    reason_counts: dict[str, int] = {}
    for record in records:
        for fld, counts in (
            ("status", status_counts),
            ("stage", stage_counts),
            ("reason", reason_counts),
        ):
            value = str(record.get(fld) or "unknown")
            counts[value] = counts.get(value, 0) + 1
    payload = {
        "schema_version": 1,
        "objects": sorted(records, key=lambda item: (item.get("kind", ""), item.get("object_id", ""))),
        "summary": {
            "objects": len(records),
            "status": status_counts,
            "stage": stage_counts,
            "reason": reason_counts,
        },
    }
    with contextlib.suppress(OSError):
        (render_root / "materialization.provenance.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )


class MaterializationError(RuntimeError):
    """Materialization failed; the existing object artifacts are unchanged."""


class MaterializationCollisionError(MaterializationError):
    """Two objects would write the same path; nothing is written or removed."""


class MaterializationCommitError(MaterializationError):
    """The staged commit failed and the previous artifacts were restored."""


def _managed_extensions_for_target(target: Path) -> frozenset[str]:
    parts = {p.lower() for p in target.parts}
    if "assets" in parts:
        return _MANAGED_ASSET_EXTS
    if "render" in parts:
        return _MANAGED_RENDER_EXTS
    return frozenset()


def _preserve_unmanaged(target: Path, staged: Path, managed_exts: frozenset[str] | None) -> None:
    if managed_exts is None or not target.exists():
        return
    if not target.is_dir():
        raise MaterializationCommitError(f"materialization target is not a directory: {target}")
    for path in sorted(target.rglob("*")):
        if path.is_symlink():
            raise MaterializationCommitError(f"unsafe unmanaged path (symlink): {path}")
        if not path.is_file() or path.suffix.lower() in managed_exts:
            continue
        relative = path.relative_to(target)
        destination = staged / relative
        if destination.exists():
            raise MaterializationCommitError(
                f"unmanaged path collides with staged artifact: {destination}"
            )
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, destination)


def _journal_path(paper_root: Path) -> Path:
    return paper_root / ".materialization-journal.json"


def _remove_path(path: Path) -> None:
    if path.is_dir() and not path.is_symlink():
        with contextlib.suppress(OSError):
            shutil.rmtree(path)
    else:
        with contextlib.suppress(OSError):
            path.unlink()


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def _recover_materialization_journal(paper_root: Path) -> None:
    """Restore previous artifacts if a staged commit was interrupted."""
    journal_path = _journal_path(paper_root)
    if not journal_path.is_file():
        return
    try:
        journal = json.loads(journal_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        with contextlib.suppress(OSError):
            journal_path.unlink()
        return
    status = str(journal.get("status") or "")
    stage_root = Path(str(journal.get("stage_root") or ""))
    backup_root = Path(str(journal.get("backup_root") or ""))
    if status == "committing":
        for entry in reversed(journal.get("targets") or []):
            target = Path(str(entry.get("target") or ""))
            backup = Path(str(entry.get("backup") or ""))
            if backup.exists():
                _remove_path(target)
                target.parent.mkdir(parents=True, exist_ok=True)
                with contextlib.suppress(OSError):
                    _rename_with_retry(backup, target)
    with contextlib.suppress(OSError):
        journal_path.unlink()
    _remove_path(stage_root)
    _remove_path(backup_root)


def _rename_with_retry(src: Path, dst: Path, *, attempts: int = 10, base_delay: float = 0.02) -> None:
    """Rename ``src`` to ``dst`` with bounded backoff for transient Windows AV/indexer locks."""
    for attempt in range(attempts):
        try:
            src.rename(dst)
            return
        except PermissionError:
            if attempt + 1 >= attempts:
                raise
            time.sleep(min(0.2, base_delay * (1 << attempt)))
        except OSError as exc:
            if getattr(exc, "winerror", None) in (5, 32) and attempt + 1 < attempts:
                time.sleep(min(0.2, base_delay * (1 << attempt)))
                continue
            raise


def _commit_staged_objects(
    *,
    paper_root: Path,
    stage_root: Path,
    staged_targets: list[tuple[Path, Path]],
    provenance: tuple[Path, Path] | None,
) -> None:
    token = uuid.uuid4().hex[:12]
    backup_root = paper_root / f".materialization-backup-{token}"
    targets = [
        {"target": str(target), "backup": str(backup_root / str(index))}
        for index, (target, _staged) in enumerate(staged_targets)
    ]
    if provenance is not None:
        targets.append({"target": str(provenance[0]), "backup": str(backup_root / "provenance")})
    journal = _journal_path(paper_root)
    payload = {
        "schema_version": 1,
        "token": token,
        "status": "committing",
        "stage_root": str(stage_root),
        "backup_root": str(backup_root),
        "targets": targets,
    }
    paper_root.mkdir(parents=True, exist_ok=True)
    backup_root.mkdir()
    _write_json_atomic(journal, payload)
    moved: list[tuple[Path, Path]] = []
    try:
        pairs: list[tuple[Any, ...]] = list(staged_targets)
        if provenance is not None:
            pairs.append((provenance[0], provenance[1], None))
        for index, item in enumerate(pairs):
            if len(item) == 3:
                target, staged, managed_exts = item
            else:
                target, staged = item
                managed_exts = _managed_extensions_for_target(target)
            backup = backup_root / (str(index) if index < len(staged_targets) else "provenance")
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists() and target.is_dir() and managed_exts is not None:
                _preserve_unmanaged(target, staged, managed_exts)
            if target.exists():
                _rename_with_retry(target, backup)
            moved.append((target, backup))
            if not staged.exists():
                raise FileNotFoundError(f"staged artifact missing: {staged}")
            _rename_with_retry(staged, target)
        payload["status"] = "committed"
        _write_json_atomic(journal, payload)
    except Exception as exc:
        for target, backup in reversed(moved):
            with contextlib.suppress(OSError):
                if target.exists():
                    _remove_path(target)
                if backup.exists():
                    _rename_with_retry(backup, target)
        with contextlib.suppress(OSError):
            journal.unlink()
        _remove_path(stage_root)
        _remove_path(backup_root)
        raise MaterializationCommitError(f"materialization commit rolled back: {exc}") from exc
    with contextlib.suppress(OSError):
        journal.unlink()
    _remove_path(backup_root)
    _remove_path(stage_root)


def _build_object_tasks(
    figure_inventory: dict[str, Any],
    table_inventory: dict[str, Any],
    page_dimensions_by_page: dict[int, tuple[int, int]] | None = None,
    structured_blocks: list[dict[str, Any]] | None = None,
) -> tuple[list[tuple[str, dict[str, Any]]], list[dict[str, Any]]]:
    """Build materialization tasks deterministically, expanding figure crops to owned inner_text."""
    structured_blocks = structured_blocks or []
    dims_by_page = page_dimensions_by_page or {}
    collisions: list[dict[str, Any]] = []
    tasks: list[tuple[str, dict[str, Any]]] = []
    scheduled_ids: set[str] = set()

    def _claim(object_id: str, paths: list[str], legend: Any) -> bool:
        if object_id in scheduled_ids:
            collisions.append(
                {
                    "type": "identity_collision",
                    "status": "HARD_FAILURE",
                    "figure_id": object_id,
                    "artifact_paths": paths,
                    "legend_block_id": legend,
                }
            )
            return False
        scheduled_ids.add(object_id)
        return True

    def _page_dims(page_num: int) -> tuple[int, int]:
        return dims_by_page.get(page_num, (0, 0))

    for i, match in enumerate(figure_inventory.get("matched_figures", [])):
        if match.get("association_status") in {"RESERVED", "HOLD"}:
            continue
        if match.get("settlement_type") == "cross_page_reservation" and not match.get("matched_assets"):
            continue
        fig_id = str(match.get("figure_id") or f"figure_{i + 1:03d}")
        if not _claim(
            fig_id,
            [f"assets/figures/{fig_id}.jpg", f"render/figures/{fig_id}.md"],
            match.get("legend_block_id"),
        ):
            continue
        caption_text = match.get("text", "")
        page = match.get("page", 0)
        page_width, page_height = _page_dims(page)
        rotation_deg = int(match.get("rotation_correction_deg", 0) or 0)
        crop_bbox = match.get("cluster_bbox") or [0, 0, 0, 0]
        if not _is_valid_bbox(crop_bbox):
            asset_bboxes = [
                a.get("bbox", [0, 0, 0, 0])
                for a in match.get("matched_assets", [])
                if _is_valid_bbox(a.get("bbox"))
            ]
            if asset_bboxes:
                crop_bbox = [
                    min(b[0] for b in asset_bboxes),
                    min(b[1] for b in asset_bboxes),
                    max(b[2] for b in asset_bboxes),
                    max(b[3] for b in asset_bboxes),
                ]
        owned_text_bboxes = [
            bbox
            for block in structured_blocks
            if str(block.get("_object_owner_id") or "") == fig_id
            and block.get("_object_owner_family") == "figure"
            and block.get("_object_owner_role") == "inner_text"
            and int(block.get("page", 0) or 0) == int(page or 0)
            and _is_valid_bbox(bbox := block.get("bbox"))
        ]
        if owned_text_bboxes and _is_valid_bbox(crop_bbox):
            bboxes = [crop_bbox, *owned_text_bboxes]
            crop_bbox = [
                min(b[0] for b in bboxes),
                min(b[1] for b in bboxes),
                max(b[2] for b in bboxes),
                max(b[3] for b in bboxes),
            ]
        tasks.append(
            (
                "figure",
                {
                    "fig_id": fig_id,
                    "page": page,
                    "page_width": page_width,
                    "page_height": page_height,
                    "crop_bbox": crop_bbox,
                    "rotation_deg": rotation_deg,
                    "matched_assets": match.get("matched_assets", []),
                    "display_label": match.get("display_label"),
                    "caption": caption_text,
                    "asset_path_rel": f"assets/figures/{fig_id}.jpg",
                    "confidence": match.get("confidence", 0.5),
                },
            )
        )

    for i, cluster in enumerate(figure_inventory.get("unresolved_clusters", [])):
        cluster_id = str(cluster.get("cluster_id") or f"unresolved_cluster_{i + 1:03d}")
        if not _claim(
            cluster_id,
            [f"assets/figures/{cluster_id}.jpg", f"render/figures/{cluster_id}.md"],
            None,
        ):
            continue
        page = cluster.get("page", 0)
        page_width, page_height = _page_dims(page)
        tasks.append(
            (
                "figure",
                {
                    "fig_id": cluster_id,
                    "page": page,
                    "page_width": page_width,
                    "page_height": page_height,
                    "crop_bbox": cluster.get("cluster_bbox", [0, 0, 0, 0]),
                    "rotation_deg": 0,
                    "matched_assets": [],
                    "caption": "",
                    "asset_path_rel": f"assets/figures/{cluster_id}.jpg",
                    "confidence": 0.45,
                },
            )
        )

    orphan_index = 0

    def _add_orphan(asset: dict[str, Any]) -> None:
        nonlocal orphan_index
        orphan_index += 1
        orphan_id = f"orphan_{orphan_index:03d}"
        page = asset.get("page", 0)
        page_width, page_height = _page_dims(page)
        tasks.append(
            (
                "orphan",
                {
                    "orphan_id": orphan_id,
                    "page": page,
                    "page_width": page_width,
                    "page_height": page_height,
                    "bbox": asset.get("bbox", [0, 0, 0, 0]),
                    "asset_path_rel": f"assets/orphans/{orphan_id}.jpg",
                },
            )
        )

    for asset in figure_inventory.get("unmatched_assets", []):
        _add_orphan(asset)

    for i, table in enumerate(table_inventory.get("tables", [])):
        tbl_id = str(table.get("table_id") or f"table_{i + 1:03d}")
        page = table.get("page", 0)
        page_width, page_height = _page_dims(page)
        crop_bbox = table.get("render_bbox") or table.get("asset_bbox", [0, 0, 0, 0])
        tasks.append(
            (
                "table",
                {
                    "tbl_id": tbl_id,
                    "page": page,
                    "page_width": page_width,
                    "page_height": page_height,
                    "crop_bbox": crop_bbox,
                    "rotation_deg": table.get("render_rotation_deg", 0) or 0,
                    "caption": table.get("caption_text", ""),
                    "has_asset": table.get("has_asset", False),
                    "asset_path_rel": f"assets/tables/{tbl_id}.jpg",
                    "formal_table_number": table.get("formal_table_number") or table.get("table_number"),
                    "note_texts": table.get("note_texts", []),
                    "note_match_reason": table.get("note_match_reason", ""),
                    "assistive_text": table.get("assistive_text", ""),
                },
            )
        )

    for asset in table_inventory.get("unmatched_assets", []):
        _add_orphan(asset)

    return tasks, collisions


def _finalize_cross_page_delivery(
    figure_inventory: dict[str, Any],
    records: list[dict[str, Any]] | None = None,
    *,
    asset_root: Path,
    render_root: Path,
    fulltext_markdown: str | None = None,
) -> bool:
    """Verify materialized asset + markdown (and standard markdown ref if provided)."""
    demoted = False
    reservations = figure_inventory.get("association_reservations", [])
    if not reservations:
        return demoted

    materialized = {
        str(record.get("object_id")): record
        for record in (records or [])
        if record.get("kind") == "figure"
    }
    matches = figure_inventory.setdefault("matched_figures", [])
    held_figures = figure_inventory.setdefault("held_figures", [])
    unmatched = figure_inventory.setdefault("unmatched_legends", [])

    def hold_reservation(reservation: dict[str, Any], match: dict[str, Any] | None, reason: str) -> None:
        nonlocal demoted
        demoted = True
        caption = reservation.get("resolved_caption") or reservation.get("diagnostics", {})
        diagnostics = reservation.get("diagnostics") or {}
        candidate_group = diagnostics.get("candidate_group")
        candidate_groups = [candidate_group] if candidate_group else []
        candidate_assets = list((candidate_group or {}).get("assets", []))
        candidate_assets.extend(reservation.get("resolved_assets", []))
        figure_id = reservation.get("resolved_figure_id")
        hold = dict(match or {})
        hold.update(
            {
                "association_status": "HOLD",
                "delivery_status": "FAILED",
                "page": caption.get("page", reservation.get("legends", [{}])[0].get("page")),
                "legend_page": caption.get("page", reservation.get("legends", [{}])[0].get("page")),
                "legend_block_id": caption.get("block_id", reservation.get("legends", [{}])[0].get("block_id")),
                "text": caption.get("text", diagnostics.get("caption_text", "")),
                "legend_bbox": caption.get("bbox", diagnostics.get("legend_bbox", [])),
                "hold_reason": reason,
                "candidate_groups": candidate_groups,
                "candidate_assets": candidate_assets,
                "candidate_asset_ids": list(
                    dict.fromkeys(
                        str(asset.get("block_id"))
                        for asset in candidate_assets
                        if asset.get("block_id") is not None
                    )
                ),
                "evidence": list(diagnostics.get("evidence") or []),
            }
        )
        if figure_id:
            hold["figure_id"] = figure_id
        reservation.update(
            {
                "status": "HOLD",
                "association_status": "HOLD",
                "delivery_allowed": False,
                "delivery_status": "FAILED",
                "hold_reason": reason,
            }
        )
        if match is not None:
            matches.remove(match)
        page = hold.get("legend_page")
        block_id = hold.get("legend_block_id")
        existing = next(
            (
                item
                for item in held_figures
                if item.get("page", item.get("legend_page")) == page
                and str(item.get("legend_block_id", item.get("block_id", ""))) == str(block_id)
            ),
            None,
        )
        if existing is None:
            held_figures.append(hold)
        else:
            existing.update(hold)
        if not any(
            item.get("page") == page and str(item.get("block_id", "")) == str(block_id)
            for item in unmatched
        ):
            unmatched.append({"block_id": block_id, "page": page, "text": hold.get("text", "")})
        for detail in figure_inventory.get("completeness", {}).get("details", []):
            if detail.get("page") == page and str(detail.get("legend_block_id", "")) == str(block_id):
                detail["status"] = "unmatched"

    for reservation in reservations:
        if reservation.get("status") != "RESERVED" or reservation.get("association_status") != "RESOLVED":
            continue
        figure_id = str(reservation.get("resolved_figure_id") or "")
        match = next(
            (item for item in matches if str(item.get("figure_id", "")) == figure_id),
            None,
        )
        if fulltext_markdown is not None:
            if reservation.get("delivery_status") != "MATERIALIZED":
                continue
            std_asset_ref = f"assets/figures/{figure_id}.jpg"
            std_render_ref = f"render/figures/{figure_id}.md"
            matched_ref = (
                std_asset_ref if std_asset_ref in fulltext_markdown else std_render_ref
            )
            if match is not None and figure_id and (
                std_asset_ref in fulltext_markdown or std_render_ref in fulltext_markdown
            ):
                reservation["status"] = "RESOLVED"
                reservation["delivery_status"] = "DELIVERED"
                reservation.setdefault("delivery_evidence", {})["fulltext_embed"] = matched_ref
                match["delivery_status"] = "DELIVERED"
            else:
                hold_reservation(reservation, match, "fulltext_embed_missing")
            continue

        record = materialized.get(figure_id)
        asset_path = asset_root / "figures" / f"{figure_id}.jpg"
        render_path = render_root / "figures" / f"{figure_id}.md"
        image_ref = f"![](assets/figures/{figure_id}.jpg)"
        materialized_ok = bool(
            match is not None
            and record
            and record.get("status") == "materialized"
            and asset_path.is_file()
            and asset_path.stat().st_size > 0
            and render_path.is_file()
            and render_path.stat().st_size > 0
            and image_ref in render_path.read_text(encoding="utf-8")
        )
        if materialized_ok:
            reservation["delivery_status"] = "MATERIALIZED"
            reservation["delivery_evidence"] = {
                "asset_path": str(asset_path),
                "render_path": str(render_path),
                "materialization_record": record,
            }
            if match is not None:
                match["delivery_status"] = "MATERIALIZED"
        else:
            reason = str((record or {}).get("reason") or "materialization_record_missing")
            hold_reservation(reservation, match, reason)
    return demoted


def extract_and_write_objects(
    pdf_path: Path | None,
    figure_inventory: dict[str, Any],
    table_inventory: dict[str, Any],
    asset_root: Path,
    render_root: Path,
    *,
    page_dimensions_by_page: dict[int, tuple[int, int]] | None = None,
    structured_blocks: list[dict[str, Any]] | None = None,
    use_disk_page_cache: bool = True,
    dry_run: bool = False,
    page_image_provider: Callable[[int], Path | None] | None = None,
    pdf_backend: PdfBackend | str | None = None,
) -> dict[str, Any] | None:
    """Materialize figure/table/orphan objects transactionally via ``PdfBackend``."""
    figure_inventory = figure_inventory if isinstance(figure_inventory, dict) else {}
    table_inventory = table_inventory if isinstance(table_inventory, dict) else {}
    paper_root = asset_root.parent
    if not dry_run:
        _recover_materialization_journal(paper_root)

    page_dimensions_by_page = page_dimensions_by_page or {}
    tasks, collisions = _build_object_tasks(
        figure_inventory, table_inventory, page_dimensions_by_page, structured_blocks
    )
    if collisions:
        figure_inventory.setdefault("identity_collisions", []).extend(collisions)
        details = collisions[0]
        raise MaterializationCollisionError(
            f"duplicate object artifact path for {details['figure_id']}: {details['artifact_paths']}"
        )

    figure_ids = {str(data["fig_id"]) for task_type, data in tasks if task_type == "figure"}
    table_ids = {str(data["tbl_id"]) for task_type, data in tasks if task_type == "table"}
    table_render_ids = {
        str(data["tbl_id"])
        for task_type, data in tasks
        if task_type == "table"
        and (
            (data.get("has_asset") and _is_valid_bbox(data.get("crop_bbox")) and pdf_path is not None and pdf_path.exists())
            or bool(str(data.get("assistive_text") or "").strip())
        )
    }
    orphan_ids = {str(data["orphan_id"]) for task_type, data in tasks if task_type == "orphan"}

    def _has_asset(data: dict[str, Any]) -> bool:
        return _is_valid_bbox(data.get("crop_bbox") or data.get("bbox"))

    figure_asset_ids = {
        str(data["fig_id"])
        for task_type, data in tasks
        if task_type == "figure" and _has_asset(data)
    }
    table_asset_ids = {
        str(data["tbl_id"])
        for task_type, data in tasks
        if task_type == "table" and data.get("has_asset") and _has_asset(data)
    }
    manifest = {
        "figures": sorted(figure_ids),
        "tables": sorted(table_ids),
        "orphans": sorted(orphan_ids),
        "assets": [str(asset_root / "figures" / f"{oid}.jpg") for oid in sorted(figure_asset_ids)]
        + [str(asset_root / "tables" / f"{oid}.jpg") for oid in sorted(table_asset_ids)]
        + [str(asset_root / "orphans" / f"{oid}.jpg") for oid in sorted(orphan_ids)],
        "render": [str(render_root / "figures" / f"{oid}.md") for oid in sorted(figure_ids | orphan_ids)]
        + [str(render_root / "tables" / f"{oid}.md") for oid in sorted(table_render_ids)],
    }
    all_targets = manifest["assets"] + manifest["render"]
    if len(set(all_targets)) != len(all_targets):
        raise MaterializationCollisionError("manifest contains duplicate target paths")
    if dry_run:
        return manifest

    paper_root.mkdir(parents=True, exist_ok=True)
    stage_root = Path(tempfile.mkdtemp(prefix=".materialization-stage-", dir=paper_root))
    try:
        stage_assets = stage_root / "assets"
        stage_render = stage_root / "render"
        for name in _MANAGED_ASSET_DIRS:
            (stage_assets / name).mkdir(parents=True, exist_ok=True)
        for name in _MANAGED_RENDER_DIRS:
            (stage_render / name).mkdir(parents=True, exist_ok=True)
        page_cache_dir = paper_root / "pages"
        if use_disk_page_cache:
            page_cache_dir.mkdir(parents=True, exist_ok=True)

        doc: PdfDocumentHandle | None = None
        page_render_ctx: PageRenderContext | None = None
        if pdf_path and pdf_path.exists():
            try:
                backend = (
                    pdf_backend
                    if isinstance(pdf_backend, PdfBackend)
                    else get_pdf_backend(str(pdf_backend or "pdfium"))
                )
                doc = backend.open(pdf_path)
                page_render_ctx = PageRenderContext(
                    doc, pdf_path=pdf_path, pdf_backend=backend
                )
            except Exception:
                doc = None
                page_render_ctx = None

        page_crop_counts: dict[int, int] = {}
        for task_type, data in tasks:
            if task_type == "table" and not data.get("has_asset"):
                continue
            if _has_asset(data):
                try:
                    pg = int(data.get("page") or 0)
                except (TypeError, ValueError):
                    pg = 0
                if pg > 0:
                    page_crop_counts[pg] = page_crop_counts.get(pg, 0) + 1

        max_workers = min(2, os.cpu_count() or 4)
        records: list[dict[str, Any]] = []
        try:
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                def _submit(task_type: str, data: dict[str, Any]) -> Any:
                    try:
                        pg = int(data.get("page") or 0)
                    except (TypeError, ValueError):
                        pg = 0
                    single_crop = (not use_disk_page_cache) and page_crop_counts.get(pg, 0) <= 1
                    c_dpi = 144.0 if (single_crop and int(data.get("page_width") or 0) > 0) else _DEFAULT_CLIP_DPI
                    if task_type == "figure":
                        return executor.submit(
                            _write_figure_object_task,
                            data,
                            pdf_path=pdf_path,
                            page_cache_dir=page_cache_dir,
                            page_render_context=page_render_ctx,
                            use_disk_page_cache=use_disk_page_cache,
                            prefer_crop_region=single_crop,
                            clip_dpi=c_dpi,
                            asset_dir=stage_assets / "figures",
                            render_dir=stage_render / "figures",
                            page_image_provider=page_image_provider,
                            pdf_backend=pdf_backend,
                        )
                    if task_type == "table":
                        return executor.submit(
                            _write_table_object_task,
                            data,
                            pdf_path=pdf_path,
                            page_cache_dir=page_cache_dir,
                            page_render_context=page_render_ctx,
                            use_disk_page_cache=use_disk_page_cache,
                            prefer_crop_region=single_crop,
                            clip_dpi=c_dpi,
                            asset_dir=stage_assets / "tables",
                            render_dir=stage_render / "tables",
                            page_image_provider=page_image_provider,
                            pdf_backend=pdf_backend,
                        )
                    if task_type == "orphan":
                        return executor.submit(
                            _write_orphan_object_task,
                            data,
                            pdf_path=pdf_path,
                            page_cache_dir=page_cache_dir,
                            page_render_context=page_render_ctx,
                            use_disk_page_cache=use_disk_page_cache,
                            prefer_crop_region=single_crop,
                            clip_dpi=c_dpi,
                            asset_dir=stage_assets / "orphans",
                            render_dir=stage_render / "figures",
                            page_image_provider=page_image_provider,
                            pdf_backend=pdf_backend,
                        )
                    return None

                def _page_key(data: dict[str, Any]) -> tuple[int, int, int]:
                    try:
                        return int(data["page"]), int(data["page_width"]), int(data["page_height"])
                    except (KeyError, TypeError, ValueError):
                        return (0, 0, 0)

                windows: list[list[tuple[str, dict[str, Any]]]] = [list(tasks)]
                if page_render_ctx is not None and render_workers_default() > 1 and len(tasks) > 1:
                    ordered = sorted(tasks, key=lambda td: _page_key(td[1]))
                    windows = []
                    cur: list[tuple[str, dict[str, Any]]] = []
                    cur_pages: set[tuple[int, int, int]] = set()
                    for item in ordered:
                        k = _page_key(item[1])
                        if k not in cur_pages and len(cur_pages) >= page_render_ctx.max_entries:
                            windows.append(cur)
                            cur, cur_pages = [], set()
                        cur.append(item)
                        cur_pages.add(k)
                    if cur:
                        windows.append(cur)

                for window in windows:
                    if page_render_ctx is not None and len(windows) > 1:
                        page_render_ctx.prefetch([_page_key(d) for _t, d in window])
                    futures = [f for f in (_submit(tt, dd) for tt, dd in window) if f is not None]
                    for future in as_completed(futures):
                        record = future.result()
                        if isinstance(record, dict):
                            records.append(record)
        finally:
            if page_render_ctx is not None:
                page_render_ctx.close()
            if doc is not None:
                with contextlib.suppress(Exception):
                    doc.close()

        for staged in (stage_assets, stage_render):
            for path in staged.rglob("*"):
                if path.is_file() and path.stat().st_size == 0:
                    raise MaterializationError(f"staged artifact is empty: {path}")
        staged_render_ids = {path.stem for path in (stage_render / "figures").glob("*.md")} | {
            path.stem for path in (stage_render / "tables").glob("*.md")
        }
        missing_render = (figure_ids | table_render_ids | orphan_ids) - staged_render_ids
        if missing_render:
            raise MaterializationError(f"staged markdown missing for: {sorted(missing_render)}")

        _write_materialization_provenance(stage_render, records)
        provenance_stage = stage_render / "materialization.provenance.json"
        provenance_target = render_root / "materialization.provenance.json"

        staged_targets: list[tuple[Path, Path]] = [
            (asset_root / "figures", stage_assets / "figures"),
            (asset_root / "tables", stage_assets / "tables"),
            (asset_root / "orphans", stage_assets / "orphans"),
            (render_root / "figures", stage_render / "figures"),
            (render_root / "tables", stage_render / "tables"),
        ]
        _commit_staged_objects(
            paper_root=paper_root,
            stage_root=stage_root,
            staged_targets=staged_targets,
            provenance=(provenance_target, provenance_stage) if provenance_stage.is_file() else None,
        )
        _finalize_cross_page_delivery(
            figure_inventory,
            records,
            asset_root=asset_root,
            render_root=render_root,
        )
    except MaterializationError:
        _remove_path(stage_root)
        raise
    except Exception as exc:
        _remove_path(stage_root)
        raise MaterializationError(f"object materialization failed: {exc}") from exc
    return None
