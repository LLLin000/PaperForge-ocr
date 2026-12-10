"""Tests for VOE P0-C soft float-region proposals."""

from __future__ import annotations

from paperforge_ocr.evidence.float_regions import compute_pair_float_features, propose_float_regions
from paperforge_ocr.ir.geometry import BBox
from paperforge_ocr.ir.layers import PageVectorLayout
from paperforge_ocr.voe.schema import (
    EvidenceBlock,
    PageEvidenceBundle,
    PageGeometry,
    PdfImageObj,
    PdfPathObj,
)

LONG_PROSE = (
    "This body paragraph contains a sustained discussion of the experimental "
    "findings and their interpretation in the context of prior work reported "
    "in the literature for this particular study area and its methods section."
)


def _bbox(x0: float, y0: float, x1: float, y1: float) -> BBox:
    return BBox(x0, y0, x1, y1)


def _geom(page: int = 1, cols: int = 2) -> PageGeometry:
    return PageGeometry(page=page, width_pt=612.0, height_pt=792.0, column_count_est=cols)


def _text(bid: str, box: BBox, text: str = LONG_PROSE, role: str = "body_paragraph") -> EvidenceBlock:
    return EvidenceBlock(block_id=bid, page=1, bbox=box, text=text, seed_role=role, current_role=role)


def _image(oid: str, box: BBox) -> PdfImageObj:
    return PdfImageObj(source_obj_id=oid, page=1, raw_bbox=box, visible_bbox=box)


def _visual(bid: str, box: BBox) -> EvidenceBlock:
    return EvidenceBlock(block_id=bid, page=1, bbox=box, text="", is_visual=True, seed_role="image")

def test_evidence_immutability() -> None:
    bundle = PageEvidenceBundle(
        page=1,
        geometry=_geom(),
        text_blocks=(_text("t1", _bbox(0.08, 0.08, 0.44, 0.2)),),
        visual_blocks=(_visual("v1", _bbox(0.52, 0.08, 0.92, 0.3)),),
        pdf_images=(_image("im1", _bbox(0.52, 0.08, 0.92, 0.3)),),
        pdf_paths=(PdfPathObj(source_obj_id="p1", page=1, bbox=_bbox(0.52, 0.08, 0.92, 0.3), kind="rect"),),
    )
    before_repr = repr(bundle)
    before_fields = (bundle.text_blocks, bundle.visual_blocks, bundle.pdf_images, bundle.pdf_paths, bundle.geometry, bundle.page)
    regions = propose_float_regions(bundle)
    assert regions  # sanity: proposal produced
    assert repr(bundle) == before_repr
    assert (bundle.text_blocks, bundle.visual_blocks, bundle.pdf_images, bundle.pdf_paths, bundle.geometry, bundle.page) == before_fields


def test_no_bogus_whitespace_proposals() -> None:
    texts = (
        _text("left1", _bbox(0.08, 0.1, 0.44, 0.4)),
        _text("left2", _bbox(0.08, 0.45, 0.44, 0.75)),
        _text("right1", _bbox(0.56, 0.1, 0.92, 0.4)),
        _text("right2", _bbox(0.56, 0.45, 0.92, 0.75)),
    )
    bundle = PageEvidenceBundle(page=1, geometry=_geom(cols=2), text_blocks=texts)
    assert propose_float_regions(bundle) == ()


def test_multi_panel_2x2_grid_coalesces() -> None:
    panels = (
        _image("im_tl", _bbox(0.1, 0.1, 0.46, 0.3)),
        _image("im_tr", _bbox(0.52, 0.1, 0.88, 0.3)),
        _image("im_bl", _bbox(0.1, 0.34, 0.46, 0.54)),
        _image("im_br", _bbox(0.52, 0.34, 0.88, 0.54)),
    )
    labels = (
        _text("lab_a", _bbox(0.12, 0.24, 0.16, 0.27), text="A", role="label"),
        _text("lab_b", _bbox(0.54, 0.24, 0.58, 0.27), text="B", role="label"),
    )
    caption = _text(
        "cap",
        _bbox(0.1, 0.56, 0.88, 0.6),
        text="Figure 1. Panels A-D show the combined results of the experiment.",
        role="figure_caption",
    )
    bundle = PageEvidenceBundle(
        page=1,
        geometry=_geom(),
        text_blocks=(*labels, caption),
        pdf_images=panels,
    )
    regions = propose_float_regions(bundle)
    assert len(regions) == 1
    region = regions[0]
    assert region.image_coverage > 0.5
    feats = compute_pair_float_features(panels[0].visible_bbox, panels[3].visible_bbox, regions)
    assert feats["same_float_region_score"] > 0.7
    assert feats["max_shared_region_iou"] == 1.0
    assert set(region.supporting_image_ids) == {"im_tl", "im_tr", "im_bl", "im_br"}


def test_prose_wall_separates_figures() -> None:
    bundle = PageEvidenceBundle(
        page=1,
        geometry=_geom(cols=1),
        text_blocks=(_text("mid", _bbox(0.1, 0.38, 0.9, 0.52)),),
        pdf_images=(
            _image("top", _bbox(0.2, 0.1, 0.8, 0.3)),
            _image("bottom", _bbox(0.2, 0.6, 0.8, 0.85)),
        ),
    )
    regions = propose_float_regions(bundle)
    assert len(regions) == 2
    ids = {r.supporting_image_ids for r in regions}
    assert ("top",) in ids and ("bottom",) in ids


def test_composite_forest_plot_coalesces() -> None:
    table_band = _bbox(0.08, 0.15, 0.4, 0.55)
    chart = _bbox(0.44, 0.15, 0.92, 0.55)
    bundle = PageEvidenceBundle(
        page=1,
        geometry=_geom(cols=1),
        visual_blocks=(_visual("tbl_vis", table_band),),
        pdf_images=(_image("chart_im", chart),),
        pdf_paths=(PdfPathObj(source_obj_id="tbl_rect", page=1, bbox=table_band, kind="rect"),),
        vector_layout=PageVectorLayout(page=1, table_bands=(table_band,)),
    )
    regions = propose_float_regions(bundle)
    assert len(regions) == 1
    region = regions[0]
    assert region.image_coverage > 0
    assert region.vector_coverage > 0
    assert "chart_im" in region.supporting_image_ids
    assert "tbl_vis" in region.supporting_block_ids


def test_determinism_shuffled_input() -> None:
    def make(reverse: bool) -> PageEvidenceBundle:
        images = [
            _image("im1", _bbox(0.1, 0.1, 0.4, 0.3)),
            _image("im2", _bbox(0.5, 0.1, 0.9, 0.3)),
            _image("im3", _bbox(0.2, 0.62, 0.8, 0.85)),
        ]
        texts = [
            _text("mid", _bbox(0.1, 0.4, 0.9, 0.52)),
            _text("cap", _bbox(0.1, 0.32, 0.9, 0.35), text="Figure 2. Results.", role="figure_caption"),
        ]
        paths = [
            PdfPathObj(source_obj_id="r1", page=1, bbox=_bbox(0.1, 0.1, 0.4, 0.3), kind="rect"),
            PdfPathObj(source_obj_id="sep", page=1, bbox=_bbox(0.05, 0.56, 0.95, 0.565), kind="h_rule"),
        ]
        return PageEvidenceBundle(
            page=7,
            geometry=PageGeometry(page=7, width_pt=612.0, height_pt=792.0, column_count_est=1),
            text_blocks=tuple(reversed(texts)) if reverse else tuple(texts),
            pdf_images=tuple(reversed(images)) if reverse else tuple(images),
            pdf_paths=tuple(reversed(paths)) if reverse else tuple(paths),
        )

    forward = propose_float_regions(make(False))
    shuffled = propose_float_regions(make(True))
    assert forward == shuffled
    assert [r.region_id for r in forward] == [f"fr_p7_{i}" for i in range(len(forward))]
    assert [r.bbox for r in forward] == [r.bbox for r in shuffled]
