"""VOE Phase 2A: single-pass PDF walk + PipelineEvidenceProvider contract."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import pytest

from paperforge_ocr.ir.geometry import BBox, CoordinateSpace
from paperforge_ocr.ir.layers import PageVectorLayout, VectorRect, VectorRule
from paperforge_ocr.pdf.pdfium import PdfiumDocumentHandle
from paperforge_ocr.voe.provider import PipelineEvidenceProvider, build_evidence_bundle
from paperforge_ocr.voe.schema import EvidenceProvider, PdfImageObj, PdfPathObj

# Page content: horizontal rule + filled rect (vectors), direct + Form image.
_CONTENT = (
    b"2 w 0 0 0 RG 100 700 m 400 700 l S "
    b"0 0 1 rg 100 500 200 50 re B "
    b"q 200 0 0 100 100 600 cm /Im1 Do Q /Fm1 Do"
)
_FORM_CONTENT = b"q 100 0 0 50 0 0 cm /Im1 Do Q 1 w 10 40 m 90 40 l S"


def _build_pdf(
    tmp_path: Path,
    *,
    name: str = "mixed.pdf",
    crop: str | None = None,
    rotate: int = 0,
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
        b"<< /Length " + str(len(_CONTENT)).encode() + b" >>\nstream\n" + _CONTENT + b"\nendstream",
        b"<< /Type /XObject /Subtype /Image /Width 2 /Height 2 /ColorSpace /DeviceRGB "
        b"/BitsPerComponent 8 /Length 12 >>\nstream\n" + b"\xff\x00\x00" * 4 + b"\nendstream",
        b"<< /Type /XObject /Subtype /Form /BBox [0 0 100 50] /Matrix [1 0 0 1 200 300] "
        b"/Resources << /XObject << /Im1 5 0 R >> >> /Length "
        + str(len(_FORM_CONTENT)).encode()
        + b" >>\nstream\n"
        + _FORM_CONTENT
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


@pytest.mark.parametrize(
    ("kwargs", "name"),
    [
        ({}, "plain.pdf"),
        ({"rotate": 90}, "rot90.pdf"),
        ({"rotate": 270}, "rot270.pdf"),
        ({"crop": "100 100 500 700"}, "crop.pdf"),
        ({"crop": "100 100 500 700", "rotate": 90}, "crop_rot90.pdf"),
    ],
)
def test_single_pass_matches_separate_calls_on_fresh_handles(
    tmp_path: Path, kwargs: dict[str, Any], name: str
) -> None:
    path = _build_pdf(tmp_path, name=name, **kwargs)
    combined_handle = PdfiumDocumentHandle(path)
    try:
        combined = combined_handle.extract_page_vectors_and_images(0)
    finally:
        combined_handle.close()
    separate_handle = PdfiumDocumentHandle(path)
    try:
        separate = (
            separate_handle.extract_page_vectors(0),
            separate_handle.extract_page_images(0),
        )
    finally:
        separate_handle.close()
    assert combined == separate
    layout, images = combined
    assert images, "expected direct + Form image evidence"
    assert all(isinstance(img, PdfImageObj) for img in images)
    assert layout.h_rules or layout.rects, "expected vector evidence"


def test_single_pass_walks_page_objects_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import pypdfium2.raw as pdfium_c

    path = _build_pdf(tmp_path)
    original = pdfium_c.FPDFPage_CountObjects
    calls = {"n": 0}

    def counting(page_obj: Any) -> Any:
        calls["n"] += 1
        return original(page_obj)

    monkeypatch.setattr(pdfium_c, "FPDFPage_CountObjects", counting)
    handle = PdfiumDocumentHandle(path)
    try:
        layout, images = handle.extract_page_vectors_and_images(0)
        assert calls["n"] == 1
        assert images
        # Cached: a second combined call must not re-walk.
        assert handle.extract_page_vectors_and_images(0) == (layout, images)
        assert calls["n"] == 1
    finally:
        handle.close()


def _blocks() -> list[dict[str, Any]]:
    return [
        {
            "block_id": "b1",
            "page": 1,
            "page_width": 1000,
            "page_height": 2000,
            "bbox": [100, 200, 500, 280],
            "text": "Body paragraph text.",
            "raw_label": "text",
            "role": "body_paragraph",
            "raw_order": 0,
            "span_metadata": [{"size": 10.0, "is_bold": False, "is_italic": False, "font": "Times"}],
        },
        {
            "block_id": "b2",
            "page": 1,
            "page_width": 1000,
            "page_height": 2000,
            "bbox": [100, 400, 500, 900],
            "text": "",
            "raw_label": "image",
            "role": "media_asset",
            "raw_order": 1,
            "span_metadata": [{"size": 12.0, "is_bold": True, "is_italic": True, "font": "Helvetica-BoldOblique"}],
        },
        {
            "block_id": "b3",
            "page": 2,
            "bbox": BBox(0.1, 0.1, 0.4, 0.2, CoordinateSpace.PAGE_NORMALIZED),
            "text": "Page two note.",
            "raw_label": "text",
            "role": "footnote",
            "raw_order": 0,
        },
    ]


def _layout() -> PageVectorLayout:
    return PageVectorLayout(
        page=1,
        h_rules=(
            VectorRule(
                page=1,
                bbox=BBox(0.1, 0.3, 0.9, 0.3, CoordinateSpace.PAGE_NORMALIZED),
                orientation="h",
                stroke_width=1.0,
            ),
        ),
        v_rules=(
            VectorRule(
                page=1,
                bbox=BBox(0.5, 0.2, 0.5, 0.8, CoordinateSpace.PAGE_NORMALIZED),
                orientation="v",
                stroke_width=1.0,
            ),
        ),
        rects=(
            VectorRect(
                page=1,
                bbox=BBox(0.2, 0.4, 0.6, 0.6, CoordinateSpace.PAGE_NORMALIZED),
                is_filled=True,
                is_stroked=False,
            ),
        ),
    )


def _image() -> PdfImageObj:
    bb = BBox(0.1, 0.1, 0.5, 0.25, CoordinateSpace.PAGE_NORMALIZED)
    return PdfImageObj(source_obj_id="p1_img_0", page=0, raw_bbox=bb, visible_bbox=bb, width_px=2, height_px=2)


def _provider(blocks: list[dict[str, Any]], **kw: Any) -> PipelineEvidenceProvider:
    kw.setdefault("vector_layouts_by_page", {1: _layout()})
    kw.setdefault("pdf_images_by_page", {1: (_image(),)})
    kw.setdefault("page_dims_by_page", {1: (1000.0, 2000.0), 2: (612.0, 792.0)})
    return PipelineEvidenceProvider("doc1", blocks, **kw)


def test_provider_satisfies_protocol_and_does_not_mutate() -> None:
    blocks = _blocks()
    snapshot = copy.deepcopy(blocks)
    provider = _provider(blocks)
    assert isinstance(provider, EvidenceProvider)
    # Exercise every accessor; input must be untouched.
    provider.get_text_blocks(1)
    provider.get_visual_blocks(1)
    provider.get_pdf_images(1)
    provider.get_pdf_paths(1)
    provider.get_page_vector_layout(1)
    provider.get_page_geometry(1)
    provider.get_text_blocks(2)
    provider.build_bundle()
    assert blocks == snapshot
    # Deep-frozen metadata must not alias the input dicts.
    block = provider.get_text_blocks(1)[0]
    assert block.metadata["span_metadata"][0]["size"] == 10.0


def test_provider_converts_coordinates_and_splits_blocks() -> None:
    provider = _provider(_blocks())
    text_blocks = provider.get_text_blocks(1)
    visual_blocks = provider.get_visual_blocks(1)
    assert [b.block_id for b in text_blocks] == ["b1"]
    assert [b.block_id for b in visual_blocks] == ["b2"]
    for block in [*text_blocks, *visual_blocks]:
        assert block.bbox.space == CoordinateSpace.PAGE_NORMALIZED
    assert (text_blocks[0].bbox.x0, text_blocks[0].bbox.y0) == pytest.approx((0.1, 0.1))
    assert text_blocks[0].font_size == 10.0
    assert text_blocks[0].is_bold is False
    assert visual_blocks[0].is_visual is True
    assert visual_blocks[0].font_size == 12.0
    assert visual_blocks[0].is_bold is True
    assert visual_blocks[0].is_italic is True
    # Already-normalized BBox input passes through (clamped).
    page2 = provider.get_text_blocks(2)
    assert page2[0].bbox == BBox(0.1, 0.1, 0.4, 0.2, CoordinateSpace.PAGE_NORMALIZED)
    geometry = provider.get_page_geometry(1)
    assert (geometry.width_pt, geometry.height_pt) == (1000.0, 2000.0)


def test_provider_exposes_pdf_paths_and_images() -> None:
    provider = _provider(_blocks())
    images = provider.get_pdf_images(1)
    assert [img.source_obj_id for img in images] == ["p1_img_0"]
    paths = provider.get_pdf_paths(1)
    assert all(isinstance(p, PdfPathObj) for p in paths)
    assert [p.kind for p in paths] == ["h_rule", "v_rule", "rect"]
    assert paths[2].is_filled is True and paths[2].is_stroked is False
    assert provider.get_page_vector_layout(1) == _layout()


def test_provider_deterministic_and_cached() -> None:
    blocks = _blocks()
    p1 = _provider(blocks)
    p2 = _provider(_blocks())
    assert p1.get_page_evidence_bundle(1) is p1.get_page_evidence_bundle(1)
    assert p1.build_bundle() == p2.build_bundle()
    assert p1.get_text_blocks(1) == p2.get_text_blocks(1)


class _FakeArbiter:
    def _get_page_feature_map(self, page: int) -> str:
        return f"feat-{page}"


def test_provider_visual_feature_map_via_arbiter() -> None:
    provider = _provider(_blocks(), arbiter=_FakeArbiter())
    assert provider.get_visual_feature_map(3) == "feat-3"
    assert _provider(_blocks()).get_visual_feature_map(1) is None


class _CountingHandle:
    """Fake handle: combined call succeeds, legacy pair must not be used."""

    page_count = 1

    def __init__(self) -> None:
        self.combined_calls = 0

    def page_size(self, page_index: int) -> tuple[float, float]:
        return (612.0, 792.0)

    def page_rotation(self, page_index: int) -> int:
        return 0

    def page_cropbox(self, page_index: int) -> BBox:
        return BBox(0.0, 0.0, 612.0, 792.0, CoordinateSpace.PDF_USER)

    def extract_page_vectors_and_images(self, page_index: int) -> Any:
        self.combined_calls += 1
        assert page_index == 0
        return (_layout(), (_image(),))

    def extract_page_vectors(self, page_index: int) -> Any:
        raise AssertionError("provider must use the single-pass method")

    def extract_page_images(self, page_index: int) -> Any:
        raise AssertionError("provider must use the single-pass method")


def test_provider_uses_single_pass_handle_once_per_page() -> None:
    handle = _CountingHandle()
    provider = PipelineEvidenceProvider("doc1", _blocks(), doc_handle=handle)  # type: ignore[arg-type]
    assert provider.get_pdf_images(1)[0].source_obj_id == "p1_img_0"
    assert provider.get_pdf_paths(1)
    assert provider.get_page_vector_layout(1) == _layout()
    assert handle.combined_calls == 1


def test_build_evidence_bundle_convenience() -> None:
    bundle = build_evidence_bundle(
        "doc1",
        _blocks(),
        vector_layouts_by_page={1: _layout()},
        pdf_images_by_page={1: (_image(),)},
        page_dims_by_page={1: (1000.0, 2000.0)},
    )
    assert bundle.doc_id == "doc1"
    assert set(bundle.pages) == {1, 2}
    assert bundle.pages[1].pdf_images[0].source_obj_id == "p1_img_0"
    assert bundle.pages[1].pdf_paths[0].kind == "h_rule"
