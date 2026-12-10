"""VOE P0-B: native PDF image extraction geometry, clipping, and determinism.

Synthetic PDFs are built from raw bytes (zero PyMuPDF) with a 2x2 DeviceRGB
image XObject on a 600x800 page. Expected PAGE_NORMALIZED boxes below were
cross-validated against actual page renders for every rotation/CropBox case.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from paperforge_ocr.ir.geometry import BBox, CoordinateSpace
from paperforge_ocr.pdf.backend import PdfDocumentHandle
from paperforge_ocr.pdf.pdfium import PdfiumDocumentHandle
from paperforge_ocr.pdf.pymupdf import PyMuPDFDocumentHandle
from paperforge_ocr.voe.schema import PdfImageObj

_DIRECT = b"q 200 0 0 100 100 600 cm /Im1 Do Q"  # page bounds x100-300, y600-700 (bottom-left)
# 1/6, 0.125, 0.5, 0.25 etc. are derived from the direct placement per rotation.
_ROTATION_EXPECTED = {
    0: (100 / 600, 100 / 800, 300 / 600, 200 / 800),
    90: (600 / 800, 100 / 600, 700 / 800, 300 / 600),
    180: (300 / 600, 600 / 800, 500 / 600, 700 / 800),
    270: (100 / 800, 300 / 600, 200 / 800, 500 / 600),
}


def _build_pdf(
    tmp_path: Path,
    content: bytes,
    *,
    name: str = "img.pdf",
    crop: str | None = None,
    rotate: int = 0,
    form_matrix: str = "[1 0 0 1 200 300]",
    form_content: bytes = b"q 100 0 0 50 0 0 cm /Im1 Do Q",
) -> Path:
    page = b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 600 800] "
    if crop is not None:
        page += f"/CropBox [{crop}] ".encode()
    if rotate:
        page += f"/Rotate {rotate} ".encode()
    page += b"/Contents 4 0 R /Resources << /XObject << /Im1 5 0 R /Fm1 6 0 R >> >> >>"
    objs = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        page,
        b"<< /Length " + str(len(content)).encode() + b" >>\nstream\n" + content + b"\nendstream",
        b"<< /Type /XObject /Subtype /Image /Width 2 /Height 2 /ColorSpace /DeviceRGB "
        b"/BitsPerComponent 8 /Length 12 >>\nstream\n" + b"\xff\x00\x00" * 4 + b"\nendstream",
        f"<< /Type /XObject /Subtype /Form /BBox [0 0 100 50] /Matrix {form_matrix} "
        f"/Resources << /XObject << /Im1 5 0 R >> >> /Length {len(form_content)} >>\nstream\n".encode()
        + form_content
        + b"\nendstream",
    ]
    out = b"%PDF-1.4\n"
    offsets = []
    for i, obj in enumerate(objs, 1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n".encode() + obj + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode()
    for off in offsets:
        out += f"{off:010d} 00000 n \n".encode()
    out += f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    path = tmp_path / name
    path.write_bytes(out)
    return path


def _open(path: Path) -> PdfiumDocumentHandle:
    return PdfiumDocumentHandle(path)


def _assert_bbox(bbox: BBox, expected: tuple[float, float, float, float]) -> None:
    assert bbox.space == CoordinateSpace.PAGE_NORMALIZED
    assert (bbox.x0, bbox.y0, bbox.x1, bbox.y1) == pytest.approx(expected, abs=1e-9)


@pytest.mark.parametrize("rotation", [0, 90, 180, 270])
def test_rotation_invariance(tmp_path: Path, rotation: int) -> None:
    handle = _open(_build_pdf(tmp_path, _DIRECT, rotate=rotation))
    try:
        images = handle.extract_page_images(0)
    finally:
        handle.close()
    assert len(images) == 1
    img = images[0]
    expected = _ROTATION_EXPECTED[rotation]
    _assert_bbox(img.visible_bbox, expected)
    _assert_bbox(img.raw_bbox, expected)
    assert img.is_clipped is False
    assert img.page == 0
    assert img.form_depth == 0
    assert img.width_px == 2
    assert img.height_px == 2
    assert img.ctm == pytest.approx((200.0, 0.0, 0.0, 100.0, 100.0, 600.0), abs=1e-6)
    assert img.source_obj_id == "p1_img_0"


def test_nonzero_cropbox(tmp_path: Path) -> None:
    handle = _open(_build_pdf(tmp_path, _DIRECT, crop="100 100 500 700"))
    try:
        (img,) = handle.extract_page_images(0)
    finally:
        handle.close()
    _assert_bbox(img.visible_bbox, (0.0, 0.0, 200 / 400, 100 / 600))
    _assert_bbox(img.raw_bbox, (0.0, 0.0, 200 / 400, 100 / 600))
    assert img.is_clipped is False


def test_nonzero_cropbox_rotated_90(tmp_path: Path) -> None:
    handle = _open(_build_pdf(tmp_path, _DIRECT, crop="100 100 500 700", rotate=90))
    try:
        (img,) = handle.extract_page_images(0)
    finally:
        handle.close()
    _assert_bbox(img.visible_bbox, (500 / 600, 0.0, 1.0, 200 / 400))
    _assert_bbox(img.raw_bbox, (500 / 600, 0.0, 1.0, 200 / 400))
    assert img.is_clipped is False


def test_nested_form_translation(tmp_path: Path) -> None:
    handle = _open(_build_pdf(tmp_path, b"/Fm1 Do"))
    try:
        (img,) = handle.extract_page_images(0)
    finally:
        handle.close()
    # Form /Matrix translates by (200, 300); inner image is 100x50 at the origin.
    _assert_bbox(img.visible_bbox, (200 / 600, 450 / 800, 300 / 600, 500 / 800))
    _assert_bbox(img.raw_bbox, (200 / 600, 450 / 800, 300 / 600, 500 / 800))
    assert img.form_depth == 1
    assert img.ctm == pytest.approx((100.0, 0.0, 0.0, 50.0, 200.0, 300.0), abs=1e-6)
    assert img.source_obj_id == "p1_img_0.0"


def test_nested_form_scaling(tmp_path: Path) -> None:
    handle = _open(_build_pdf(tmp_path, b"/Fm1 Do", form_matrix="[2 0 0 2 200 300]"))
    try:
        (img,) = handle.extract_page_images(0)
    finally:
        handle.close()
    _assert_bbox(img.visible_bbox, (200 / 600, 400 / 800, 400 / 600, 500 / 800))
    assert img.ctm == pytest.approx((200.0, 0.0, 0.0, 100.0, 200.0, 300.0), abs=1e-6)


def test_page_cm_wrapping_form_composes(tmp_path: Path) -> None:
    handle = _open(_build_pdf(tmp_path, b"q 2 0 0 2 10 20 cm /Fm1 Do Q"))
    try:
        (img,) = handle.extract_page_images(0)
    finally:
        handle.close()
    # Absolute page bounds: x410-610, y620-720 (bottom-left) -> sticks out on the right.
    _assert_bbox(img.raw_bbox, (410 / 600, 80 / 800, 610 / 600, 180 / 800))
    _assert_bbox(img.visible_bbox, (410 / 600, 80 / 800, 1.0, 180 / 800))
    assert img.is_clipped is True
    assert img.ctm == pytest.approx((200.0, 0.0, 0.0, 100.0, 410.0, 620.0), abs=1e-6)


def test_clipping_outside_cropbox(tmp_path: Path) -> None:
    handle = _open(_build_pdf(tmp_path, b"q 700 0 0 300 100 600 cm /Im1 Do Q"))
    try:
        (img,) = handle.extract_page_images(0)
    finally:
        handle.close()
    _assert_bbox(img.raw_bbox, (100 / 600, -100 / 800, 800 / 600, 200 / 800))
    _assert_bbox(img.visible_bbox, (100 / 600, 0.0, 1.0, 200 / 800))
    assert img.raw_bbox != img.visible_bbox
    assert img.is_clipped is True


def test_off_page_image_skipped(tmp_path: Path) -> None:
    handle = _open(_build_pdf(tmp_path, b"q 100 0 0 100 1000 1000 cm /Im1 Do Q"))
    try:
        assert handle.extract_page_images(0) == ()
    finally:
        handle.close()


def test_extraction_determinism(tmp_path: Path) -> None:
    handle = _open(_build_pdf(tmp_path, b"/Fm1 Do"))
    try:
        first = handle.extract_page_images(0)
        second = handle.extract_page_images(0)
        assert isinstance(handle, PdfDocumentHandle)
    finally:
        handle.close()
    assert len(first) == 1
    assert first == second
    for a, b in zip(first, second, strict=True):
        assert a.source_obj_id == b.source_obj_id
        assert a.ctm == b.ctm
        assert a.raw_bbox == b.raw_bbox
        assert a.visible_bbox == b.visible_bbox


def test_lazy_digest_no_rasterization(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def _boom(*args: object, **kwargs: object) -> None:
        raise AssertionError("rasterization must not be invoked during image extraction")

    monkeypatch.setattr(PdfiumDocumentHandle, "render_page_rgb", _boom)
    monkeypatch.setattr(PdfiumDocumentHandle, "crop_region_rgb", _boom)
    handle = _open(_build_pdf(tmp_path, _DIRECT))
    try:
        images = handle.extract_page_images(0)
    finally:
        handle.close()
    assert images
    assert all(img.digest is None for img in images)
    assert all(isinstance(img, PdfImageObj) for img in images)


def test_pymupdf_handle_stub_returns_empty() -> None:
    handle = object.__new__(PyMuPDFDocumentHandle)
    assert handle.extract_page_images(0) == ()
