"""Unit tests verifying frozen VOE Phase 1 / P0-A schema contracts."""

from __future__ import annotations

from dataclasses import FrozenInstanceError

import pytest

from paperforge_ocr.ir.geometry import BBox, CoordinateSpace
from paperforge_ocr.voe import (
    AssetRef,
    BlockOwnershipEntry,
    CaptionRef,
    CaptionUnit,
    EvidenceBlock,
    FloatRegionProposal,
    ObjectProfile,
    ObjectProvenance,
    PageEvidenceBundle,
    PageGeometry,
    PdfImageObj,
    PdfPathObj,
    UnmatchedTerminalRecord,
    VisualObject,
    VisualObjectGraph,
)


def _nb(x0: float = 0.1, y0: float = 0.1, x1: float = 0.5, y1: float = 0.4) -> BBox:
    return BBox(x0, y0, x1, y1, space=CoordinateSpace.PAGE_NORMALIZED)


def test_evidence_types_are_immutable_and_require_normalized_space() -> None:
    raw_box = BBox(10, 20, 100, 200, space=CoordinateSpace.PDF_USER)
    with pytest.raises(ValueError, match="PAGE_NORMALIZED"):
        EvidenceBlock(block_id="b1", page=1, bbox=raw_box)
    with pytest.raises(ValueError, match="PAGE_NORMALIZED"):
        PdfImageObj(source_obj_id="img_1", page=1, raw_bbox=raw_box, visible_bbox=_nb())

    img = PdfImageObj(
        source_obj_id="p1_img_0",
        page=1,
        raw_bbox=_nb(-0.05, 0.1, 0.5, 0.4),
        visible_bbox=_nb(0.0, 0.1, 0.5, 0.4),
        ctm=(200.0, 0.0, 0.0, 150.0, 10.0, 20.0),
        width_px=400,
        height_px=300,
        form_depth=1,
        is_clipped=True,
    )
    assert img.digest is None
    assert img.bbox == img.visible_bbox
    with pytest.raises(FrozenInstanceError):
        img.is_clipped = False  # type: ignore[misc]

    bundle = PageEvidenceBundle(
        page=1,
        geometry=PageGeometry(page=1, width_pt=612.0, height_pt=792.0, rotation_deg=90),
        pdf_images=(img,),
        pdf_paths=(PdfPathObj(source_obj_id="p1_path_0", page=1, bbox=_nb()),),
    )
    assert bundle.geometry.rotation_deg == 90
    with pytest.raises(FrozenInstanceError):
        bundle.pdf_images = ()  # type: ignore[misc]


def test_float_region_and_object_profile_validation() -> None:
    fr = FloatRegionProposal(
        region_id="fr_p1_0",
        page=1,
        bbox=_nb(),
        image_coverage=0.72,
        vector_coverage=0.15,
        text_density=0.05,
        whitespace_score=0.80,
        column_context="spanning",
        supporting_image_ids=("p1_img_0",),
    )
    assert fr.column_context == "spanning"
    with pytest.raises(ValueError, match="image_coverage"):
        FloatRegionProposal(region_id="bad", page=1, bbox=_nb(), image_coverage=1.5)

    prof = ObjectProfile(
        semantic_kind="unknown",
        representation="mixed",
        composition="embedded_table",
        role="scientific",
    )
    assert prof.semantic_kind == "unknown"


def test_visual_object_unknown_and_unmatched_and_ownership_separation() -> None:
    cap = CaptionUnit(
        caption_id="cap_1",
        page=1,
        bbox=_nb(0.1, 0.42, 0.9, 0.48),
        source_block_ids=("p1_b5",),
        text="Figure 10: Forest plot",
        caption_ref=CaptionRef(kind="figure", number=10, raw_label_token="Figure 10"),
        is_formal=True,
        style_consistency=0.95,
    )
    vo = VisualObject(
        object_id="fig_010",
        semantic_kind="unknown",
        representation="mixed",
        composition="embedded_table",
        role="scientific",
        page_span=(1, 1),
        status="matched",
        confidence=0.94,
        number_ref=cap.caption_ref,
        primary_assets=(
            AssetRef(
                proposal_id="prop_1",
                page=1,
                bbox=_nb(),
                ocr_block_ids=("p1_b2", "p1_b3"),
                pdf_evidence_ids=("p1_img_0", "p1_path_3"),
            ),
        ),
        captions=(cap,),
        provenance=ObjectProvenance(supporting_pdf_image_ids=("p1_img_0",)),
    )
    unmatched = UnmatchedTerminalRecord(
        record_id="unm_1",
        page=1,
        record_kind="unmatched_caption",
        ocr_block_ids=("p1_b9",),
        preserve_in_render=True,
        reason="no_compatible_asset",
    )
    graph = VisualObjectGraph(
        doc_id="DOC1",
        objects=(vo,),
        unmatched_records=(unmatched,),
        block_ownership={
            (1, "p1_b2"): BlockOwnershipEntry(
                page=1,
                block_id="p1_b2",
                terminal_state="owned_by_visual_object",
                owner_object_id="fig_010",
                owner_slot="primary_asset",
            ),
            (1, "p1_b9"): BlockOwnershipEntry(
                page=1,
                block_id="p1_b9",
                terminal_state="unmatched_caption_preserved",
            ),
        },
    )
    assert graph.objects[0].semantic_kind == "unknown"
    assert graph.unmatched_records[0].preserve_in_render is True

    with pytest.raises(ValueError, match="non-empty owner_object_id"):
        BlockOwnershipEntry(page=1, block_id="p1_b1", terminal_state="owned_by_visual_object")
    with pytest.raises(ValueError, match="must not carry owner_object_id"):
        BlockOwnershipEntry(
            page=1,
            block_id="p1_b1",
            terminal_state="body_prose",
            owner_object_id="fig_010",
        )


def test_evidence_block_metadata_deep_frozen() -> None:
    nested = {"tags": ["panel_a"], "inner": {"score": 1}}
    blk = EvidenceBlock(block_id="b1", page=1, bbox=_nb(), metadata=nested)
    nested["tags"].append("mutated")
    nested["inner"]["score"] = 99
    assert blk.metadata["tags"] == ("panel_a",)
    assert blk.metadata["inner"]["score"] == 1
