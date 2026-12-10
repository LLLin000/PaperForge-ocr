"""Tests for VOE Phase 2B unified non-siloed proposals."""

from __future__ import annotations

from paperforge_ocr.ir.geometry import BBox
from paperforge_ocr.ir.layers import PageVectorLayout, VectorRule
from paperforge_ocr.voe.proposals import build_asset_proposals, build_text_candidates
from paperforge_ocr.voe.schema import (
    EvidenceBlock,
    FloatRegionProposal,
    PageEvidenceBundle,
    PageGeometry,
    PdfImageObj,
    PdfPathObj,
)

LONG_BODY = (
    "This body paragraph contains a sustained discussion of the experimental "
    "findings and their interpretation in the context of prior work reported "
    "in the literature for this particular study area and its methods section. "
    "It continues for some length so that it clearly exceeds one hundred "
    "and forty characters in total length."
)


def _bbox(x0: float, y0: float, x1: float, y1: float) -> BBox:
    return BBox(x0, y0, x1, y1)


def _geom() -> PageGeometry:
    return PageGeometry(page=1, width_pt=612.0, height_pt=792.0, column_count_est=1)


def _visual(bid: str, box: BBox, raw: str = "image", role: str = "") -> EvidenceBlock:
    return EvidenceBlock(
        block_id=bid, page=1, bbox=box, text="", raw_label=raw,
        current_role=role, seed_role=raw, is_visual=True,
    )


def _text(
    bid: str, box: BBox, text: str = "label", role: str = "figure_inner_text",
    *, raw: str = "", font_size: float | None = None, has_table_html: bool = False,
) -> EvidenceBlock:
    return EvidenceBlock(
        block_id=bid, page=1, bbox=box, text=text, raw_label=raw,
        current_role=role, seed_role=role, font_size=font_size,
        has_table_html=has_table_html,
    )


def _image(oid: str, box: BBox) -> PdfImageObj:
    return PdfImageObj(source_obj_id=oid, page=1, raw_bbox=box, visible_bbox=box)


def _bundle(**kw) -> PageEvidenceBundle:
    return PageEvidenceBundle(page=1, geometry=_geom(), **kw)


def test_unified_pool_zero_siloing_and_pdf_native_recovery() -> None:
    img_box = _bbox(0.08, 0.10, 0.40, 0.30)
    chart_box = _bbox(0.08, 0.35, 0.40, 0.55)
    tbl_box = _bbox(0.50, 0.10, 0.92, 0.30)
    native_box = _bbox(0.50, 0.60, 0.85, 0.85)
    bundle = _bundle(
        visual_blocks=(
            _visual("v_img", img_box, raw="image"),
            _visual("v_chart", chart_box, raw="chart"),
            _visual("v_tblimg", tbl_box, raw="table_image"),
        ),
        text_blocks=(
            # table_html asset living in text_blocks: must join the same pool.
            _text("t_html", _bbox(0.50, 0.35, 0.92, 0.55), text="<table><tr><td>x</td></tr></table>",
                  role="table_html", has_table_html=True),
            _text("t_body", _bbox(0.08, 0.88, 0.92, 0.95), text=LONG_BODY,
                  role="body_paragraph", font_size=10.0),
        ),
        pdf_images=(
            _image("im_covered", img_box),  # IoU 1.0 with v_img -> no duplicate
            _image("im_native", native_box),  # uncovered -> recovered
            _image("im_icon", _bbox(0.40, 0.01, 0.60, 0.05)),  # tiny header icon -> excluded
        ),
    )
    props = build_asset_proposals(bundle)
    by_block = {p.source_block_ids[0]: p for p in props if p.source_block_ids}
    assert {"v_img", "v_chart", "v_tblimg", "t_html"} <= set(by_block)
    assert by_block["v_chart"].raw_label == "chart"
    assert by_block["v_chart"].features["raw_is_chart"] == 1.0
    assert by_block["v_tblimg"].features["raw_is_table"] == 1.0
    assert by_block["v_img"].features["raw_is_image"] == 1.0
    assert by_block["t_html"].has_table_html is True
    assert by_block["t_html"].features["has_table_html"] == 1.0
    assert by_block["t_html"].features["recovered_from_text_block"] == 1.0

    natives = [p for p in props if p.raw_label == "pdf_native_image"]
    assert len(natives) == 1
    assert natives[0].source_block_ids == ()
    assert natives[0].pdf_image_ids == ("im_native",)
    assert natives[0].features["pdf_image_coverage"] == 1.0
    # Covered image is linked to its OCR asset, not emitted separately.
    assert by_block["v_img"].pdf_image_ids == ("im_covered",)
    assert all("im_icon" not in p.pdf_image_ids for p in natives)
    # Deterministic reading-order-ish sort.
    keys = [(round(p.bbox.y0, 4), round(p.bbox.x0, 4), p.proposal_id) for p in props]
    assert keys == sorted(keys)


def test_recovered_subpanel_and_table_html_text_blocks() -> None:
    panel_box = _bbox(0.10, 0.15, 0.45, 0.40)
    bundle = _bundle(
        text_blocks=(
            _text("panel_a", panel_box, text="A", role="figure_title"),
            _text("tbl_cells", _bbox(0.55, 0.15, 0.90, 0.40),
                  text="<table><tr><td>1</td></tr></table>", role="body_paragraph"),
            _text("formal_cap", panel_box, text="Figure 9. A formal caption block.",
                  role="figure_caption"),
        ),
        pdf_images=(_image("im_panel", panel_box),),
    )
    props = build_asset_proposals(bundle)
    by_block = {p.source_block_ids[0]: p for p in props if p.source_block_ids}
    assert "panel_a" in by_block  # IoU >= 0.45, short, not formal caption
    assert by_block["panel_a"].features["recovered_from_text_block"] == 1.0
    assert by_block["panel_a"].pdf_image_ids == ("im_panel",)
    assert "tbl_cells" in by_block
    assert by_block["tbl_cells"].features["recovered_from_text_block"] == 1.0
    assert "formal_cap" not in by_block
    # The panel PDF image is covered by the recovered asset.
    assert all(p.raw_label != "pdf_native_image" for p in props)


def test_float_region_and_rule_features_are_soft() -> None:
    chart_box = _bbox(0.10, 0.15, 0.50, 0.45)
    tbl_box = _bbox(0.55, 0.15, 0.90, 0.45)
    region = FloatRegionProposal(
        region_id="fr1", page=1, bbox=_bbox(0.08, 0.13, 0.92, 0.47),
        image_coverage=0.8, supporting_block_ids=("v_chart",),
    )
    layout = PageVectorLayout(
        page=1,
        h_rules=(VectorRule(page=1, bbox=_bbox(0.55, 0.20, 0.90, 0.201), orientation="h"),
                 VectorRule(page=1, bbox=_bbox(0.55, 0.30, 0.90, 0.301), orientation="h")),
        v_rules=(VectorRule(page=1, bbox=_bbox(0.72, 0.15, 0.721, 0.45), orientation="v"),),
        table_bands=(tbl_box,),
    )
    bundle = _bundle(
        visual_blocks=(_visual("v_chart", chart_box, raw="chart"),
                       _visual("v_tbl", tbl_box, raw="table_image")),
        pdf_paths=(PdfPathObj(source_obj_id="pr1", page=1, bbox=_bbox(0.10, 0.15, 0.50, 0.16), kind="rect"),),
        vector_layout=layout,
    )
    props = build_asset_proposals(bundle, float_regions=(region,))
    by_block = {p.source_block_ids[0]: p for p in props if p.source_block_ids}
    chart = by_block["v_chart"]
    assert chart.float_region_ids == ("fr1",)
    assert chart.features["overlapping_float_region_count"] == 1.0
    assert 0.0 < chart.features["max_float_region_iou"] < 1.0
    tbl = by_block["v_tbl"]
    assert tbl.features["in_table_band"] == 1.0
    assert tbl.features["h_rule_count"] == 2.0
    assert tbl.features["v_rule_count"] == 1.0
    assert "pr1" in chart.pdf_path_ids
    # Without float regions the same assets still exist (never a veto).
    plain = build_asset_proposals(bundle)
    assert {p.proposal_id for p in plain} == {p.proposal_id for p in props}
    assert all(p.features["overlapping_float_region_count"] == 0.0 for p in plain)


def test_text_candidates_halo_inclusions_and_body_exclusion() -> None:
    asset_box = _bbox(0.10, 0.20, 0.50, 0.40)
    bundle = _bundle(
        visual_blocks=(_visual("v_fig", asset_box, raw="figure"),),
        text_blocks=(
            _text("legend", _bbox(0.54, 0.24, 0.70, 0.27), text="◇ Other interventions",
                  role="figure_inner_text"),
            _text("abbrev", _bbox(0.10, 0.42, 0.50, 0.46),
                  text="GAG = glycosaminoglycan; MMP = matrix metalloproteinase.", role="vision_footnote"),
            _text("inner", _bbox(0.15, 0.25, 0.25, 0.28), text="Treatment", role="figure_inner_text"),
            _text("cap", _bbox(0.10, 0.47, 0.50, 0.50), text="Figure 1. Study schema.",
                  role="figure_caption"),
            _text("noise_blk", _bbox(0.30, 0.30, 0.35, 0.32), text="x", role="noise"),
            _text("empty_noise", _bbox(0.30, 0.33, 0.35, 0.35), text="  ", role="noise"),
            _text("foot", _bbox(0.10, 0.44, 0.30, 0.46), text="* p < 0.05", role="footnote"),
            _text("front", _bbox(0.52, 0.42, 0.70, 0.45), text="Group A", role="frontmatter_support"),
            _text("subhead", _bbox(0.15, 0.22, 0.30, 0.24), text="Overview", role="subsection_heading"),
            _text("embedded_small", _bbox(0.15, 0.30, 0.45, 0.38),
                  text="Embedded explanatory text describing the panel in some detail here.",
                  role="body_paragraph", font_size=8.0),
            _text("body_near", _bbox(0.10, 0.44, 0.50, 0.49), text=LONG_BODY,
                  role="body_paragraph", font_size=10.0),
            _text("body_far", _bbox(0.10, 0.80, 0.90, 0.92), text=LONG_BODY,
                  role="body_paragraph", font_size=10.0),
        ),
    )
    props = build_asset_proposals(bundle)
    cands = build_text_candidates(bundle, props)
    ids = {c.block_id for c in cands}
    assert {"legend", "abbrev", "inner", "cap", "noise_blk", "foot", "front"} <= ids
    assert "subhead" not in ids  # Anti-Swallow invariant: headings never swallowed as child inner_text
    assert "body_far" not in ids  # distant long prose
    assert "body_near" not in ids  # in halo but long body prose, no asset overlap
    assert "empty_noise" not in ids
    assert "v_fig" not in ids
    by_id = {c.block_id: c for c in cands}
    assert by_id["legend"].style_deviates_from_body is True
    assert by_id["embedded_small"].style_deviates_from_body is True  # 8pt vs 10pt median

    # Halo of a float region alone (no assets) still collects candidates.
    region = FloatRegionProposal(region_id="fr", page=1, bbox=_bbox(0.08, 0.60, 0.60, 0.75))
    near_region = _text("near_region", _bbox(0.10, 0.77, 0.30, 0.79), text="notes",
                        role="figure_caption_candidate")
    bundle2 = _bundle(text_blocks=(near_region, _text("far", _bbox(0.10, 0.05, 0.40, 0.08),
                                                      text="notes", role="footnote")))
    got = {c.block_id for c in build_text_candidates(bundle2, (), (region,))}
    assert got == {"near_region"}


def test_immutability_and_determinism() -> None:
    region = FloatRegionProposal(region_id="fr1", page=1, bbox=_bbox(0.08, 0.13, 0.60, 0.47))
    bundle = _bundle(
        visual_blocks=(_visual("v_fig", _bbox(0.10, 0.20, 0.50, 0.40), raw="image"),),
        text_blocks=(
            _text("inner", _bbox(0.15, 0.25, 0.25, 0.28), text="A", role="figure_inner_text"),
            _text("body", _bbox(0.10, 0.80, 0.90, 0.92), text=LONG_BODY,
                  role="body_paragraph", font_size=10.0),
        ),
        pdf_images=(_image("im1", _bbox(0.60, 0.60, 0.85, 0.80)),),
    )
    before = repr(bundle)
    fields_before = (bundle.text_blocks, bundle.visual_blocks, bundle.pdf_images, bundle.pdf_paths)
    p1 = build_asset_proposals(bundle, (region,))
    c1 = build_text_candidates(bundle, p1, (region,))
    p2 = build_asset_proposals(bundle, (region,))
    c2 = build_text_candidates(bundle, p2, (region,))
    assert p1 == p2 and c1 == c2
    assert repr(bundle) == before
    assert (bundle.text_blocks, bundle.visual_blocks, bundle.pdf_images, bundle.pdf_paths) == fields_before
    assert c1 and c1[0].block_id == "inner"
