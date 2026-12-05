"""PDF backend parity gate: PdfiumBackend (Apache-2.0) vs optional PyMuPDFBackend."""

from __future__ import annotations

import statistics
from pathlib import Path

import pytest

from fixture_paths import get_real_academic_pdfs, get_reference_fixtures_dir
from paperforge_ocr.ir.geometry import BBox, CoordinateSpace
from paperforge_ocr.pdf import (
    PdfBackend,
    PdfDocumentHandle,
    PdfiumBackend,
    PyMuPDFBackend,
    get_pdf_backend,
)


def _has_pymupdf() -> bool:
    try:
        import pymupdf  # noqa: F401

        return True
    except ImportError:
        return False


def _fixture_paper_pdfs() -> list[Path]:
    fixtures = get_reference_fixtures_dir()
    if fixtures is None:
        return []
    pdir = fixtures / "papers"
    return sorted(pdir.glob("paper_*.pdf")) if pdir.is_dir() else []


def _char_weighted_sizes(spans: tuple[object, ...]) -> list[float]:
    out: list[float] = []
    for sp in spans:
        txt = getattr(sp, "text", "")
        sz = float(getattr(sp, "size", 0.0))
        for ch in txt:
            if not ch.isspace():
                out.append(round(sz, 3))
    return out


def test_pdf_backend_factory_and_handle_lifecycle() -> None:
    p2 = get_pdf_backend("pdfium")
    assert isinstance(p2, PdfBackend)
    assert p2.name == "pdfium"

    fz = get_pdf_backend("pymupdf")
    assert isinstance(fz, PdfBackend)
    assert fz.name == "pymupdf"

    with pytest.raises(ValueError, match="Unknown PDF backend"):
        get_pdf_backend("nonexistent")

    pdfs = _fixture_paper_pdfs()
    if not pdfs:
        pytest.skip("paper_{a,b,c}.pdf fixtures not available")

    with p2.open(pdfs[0]) as handle:
        assert isinstance(handle, PdfDocumentHandle)
        assert handle.page_count >= 1
        with pytest.raises(IndexError):
            handle.page_size(handle.page_count + 5)
    with pytest.raises(RuntimeError, match="closed"):
        handle.page_size(0)


@pytest.mark.skipif(not _has_pymupdf(), reason="pymupdf optional extra not installed")
@pytest.mark.parametrize("pdf_name", ["paper_a.pdf", "paper_b.pdf", "paper_c.pdf"])
def test_pdfium_vs_pymupdf_parity_on_fixture_papers(pdf_name: str) -> None:
    fixtures = get_reference_fixtures_dir()
    if fixtures is None:
        pytest.skip("reference fixtures directory not available")
    pdf_path = fixtures / "papers" / pdf_name
    if not pdf_path.is_file():
        pytest.skip(f"{pdf_name} not available")

    _assert_full_backend_parity(pdf_path)


@pytest.mark.skipif(not _has_pymupdf(), reason="pymupdf optional extra not installed")
def test_pdfium_vs_pymupdf_parity_on_real_academic_pdf() -> None:
    real_pdfs = get_real_academic_pdfs()
    if not real_pdfs:
        pytest.skip("real multi-page academic PDFs not accessible in this environment")

    for pdf_path in real_pdfs:
        _assert_full_backend_parity(pdf_path)


def _assert_full_backend_parity(pdf_path: Path) -> None:
    p2 = PdfiumBackend()
    fz = PyMuPDFBackend()

    with p2.open(pdf_path) as hp, fz.open(pdf_path) as hf:
        assert hp.page_count == hf.page_count

        hints_p = hp.extract_native_hints()
        hints_f = hf.extract_native_hints()
        assert len(hints_p.toc_entries) == len(hints_f.toc_entries)
        assert hints_p.fig_dest_pages == hints_f.fig_dest_pages
        assert hints_p.table_dest_pages == hints_f.table_dest_pages
        assert hints_p.ref_anchor_page == hints_f.ref_anchor_page

        total_hrule_delta = 0
        for pno in range(hp.page_count):
            wp, hp_pt = hp.page_size(pno)
            wf, hf_pt = hf.page_size(pno)
            assert wp == pytest.approx(wf, abs=0.1)
            assert hp_pt == pytest.approx(hf_pt, abs=0.1)
            assert hp.page_rotation(pno) == hf.page_rotation(pno)

            sp_p = hp.extract_page_spans(pno)
            sp_f = hf.extract_page_spans(pno)
            sizes_p = _char_weighted_sizes(sp_p)
            sizes_f = _char_weighted_sizes(sp_f)
            if sizes_p and sizes_f:
                med_delta = abs(statistics.median(sizes_p) - statistics.median(sizes_f))
                assert med_delta <= 0.05, (
                    f"{pdf_path.name} p{pno}: median font-size delta {med_delta:.4f} pt > 0.05 pt"
                )
                assert any(s.is_italic for s in sp_p if s.text.strip()) == any(
                    s.is_italic for s in sp_f if s.text.strip()
                )
                assert any(s.is_bold for s in sp_p if s.text.strip()) == any(
                    s.is_bold for s in sp_f if s.text.strip()
                )

            vp = hp.extract_page_vectors(pno)
            vf = hf.extract_page_vectors(pno)
            assert len(vp.table_bands) == len(vf.table_bands)
            assert len(vp.header_rules) == len(vf.header_rules)
            total_hrule_delta += abs(len(vp.h_rules) - len(vf.h_rules))

            # Pixel-dimension-exact RGB rasterization (default dpi=150.0 and MobileNetV3 384x512)
            img_p = hp.render_page_rgb(pno)
            img_f = hf.render_page_rgb(pno)
            assert img_p.mode == "RGB"
            assert img_f.mode == "RGB"
            assert img_p.size == img_f.size

        assert total_hrule_delta <= 1, f"{pdf_path.name}: total h_rules delta={total_hrule_delta}"

        # 384x512 resize & 200 DPI clip crop (PAGE_NORMALIZED and PDF_USER)
        mn_p = hp.render_page_rgb(0, target_size=(384, 512))
        mn_f = hf.render_page_rgb(0, target_size=(384, 512))
        assert mn_p.size == (384, 512)
        assert mn_f.size == (384, 512)

        crop_norm = BBox(0.1, 0.1, 0.5, 0.5, CoordinateSpace.PAGE_NORMALIZED)
        cp = hp.crop_region_rgb(0, crop_norm)
        cf = hf.crop_region_rgb(0, crop_norm)
        assert cp.mode == "RGB"
        assert cp.size == cf.size

        pw, ph = hp.page_size(0)
        crop_pdf = crop_norm.denormalize(CoordinateSpace.PDF_USER, pw, ph)
        cp_u = hp.crop_region_rgb(0, crop_pdf, dpi=200.0)
        cf_u = hf.crop_region_rgb(0, crop_pdf, dpi=200.0)
        assert cp_u.size == cf_u.size


def test_pdfium_lp64_ctypes_vectors_and_images(tmp_path: Path) -> None:
    """Exercise FPDFPath_GetDrawMode & FPDFImageObj_GetImagePixelSize without LP64 ctypes errors."""
    import pypdfium2 as pdfium
    from PIL import Image

    from paperforge_ocr.pdf.pdfium import PdfiumDocumentHandle

    # Build a synthetic PDF with an embedded raster image (via Pillow) and a vector path (via pypdfium2).
    img_pdf = tmp_path / "img_only.pdf"
    Image.new("RGB", (64, 64), color=(20, 40, 60)).save(img_pdf, "PDF", resolution=72.0)

    doc = pdfium.PdfDocument(str(img_pdf))
    page = doc[0]
    path_obj = pdfium.raw.FPDFPageObj_CreateNewPath(10.0, 10.0)
    pdfium.raw.FPDFPath_LineTo(path_obj, 200.0, 10.0)
    pdfium.raw.FPDFPageObj_SetStrokeColor(path_obj, 0, 0, 0, 255)
    pdfium.raw.FPDFPageObj_SetStrokeWidth(path_obj, 1.5)
    pdfium.raw.FPDFPath_SetDrawMode(path_obj, 0, 1)
    pdfium.raw.FPDFPage_InsertObject(page.raw, path_obj)
    pdfium.raw.FPDFPage_GenerateContent(page.raw)
    out_pdf = tmp_path / "vector_and_image.pdf"
    doc.save(str(out_pdf))
    doc.close()

    with PdfiumDocumentHandle(out_pdf) as handle:
        vectors = handle.extract_page_vectors(0)
        assert (len(vectors.h_rules) + len(vectors.rects)) >= 1
        hints = handle.extract_native_hints()
        assert hints is not None
