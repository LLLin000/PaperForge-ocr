"""Contract tests for the 5-layer frozen IR, JSON roundtrips, and Schema export."""

from __future__ import annotations

import json
from dataclasses import FrozenInstanceError
from types import MappingProxyType

import pytest

from paperforge_ocr.ir import (
    BBox,
    BlockRole,
    ClaimProposal,
    ConsistencyReport,
    CoordinateSpace,
    DecisionRecord,
    DocumentBlueprint,
    DocumentEvidence,
    HealthSummary,
    LayoutOrderCandidate,
    MacroZone,
    MarkdownExport,
    OwnershipLedgerSnapshot,
    PageEvidence,
    PageVectorLayout,
    PdfCharSpan,
    PdfLineEvidence,
    PdfNativeHints,
    RawBlock,
    RawDocument,
    RawPage,
    ReaderFigureProjection,
    ResolvedBlock,
    ResolvedDocument,
    ResolvedFigure,
    ResolvedTable,
    RoleCandidate,
    RoleScore,
    VectorRect,
    VectorRule,
    export_ir_schemas,
    from_dict,
    to_dict,
)


def _norm_box(x0: float = 0.1, y0: float = 0.1, x1: float = 0.5, y1: float = 0.3) -> BBox:
    return BBox(x0, y0, x1, y1, CoordinateSpace.PAGE_NORMALIZED)


def _sample_instances() -> list[tuple[object, str]]:
    """Construct representative instances for all 26 IR layer classes + BBox."""
    norm = _norm_box()
    raw_b = RawBlock(
        block_id="p0_b0",
        page=0,
        text="Figure 1. Overview of workflow.",
        raw_label="figure_title",
        raw_order=0,
        bbox=norm,
        raw_bbox=BBox(120, 160, 600, 480, CoordinateSpace.PROVIDER),
        confidence=0.98,
        extra={"group_id": 1},
    )
    raw_p = RawPage(page=0, width=1200.0, height=1600.0, blocks=(raw_b,), rotation=0)
    raw_d = RawDocument(
        doc_id="doc-001",
        provider_name="paddleocr",
        provider_version="3.0",
        schema_version="2.0.0",
        raw_hash="abc123",
        pages=(raw_p,),
        metadata={"source": "test"},
    )

    span = PdfCharSpan(
        text="Figure 1.",
        size=10.5,
        font="Times-Bold",
        flags=16,
        color=0,
        bbox=BBox(72.0, 600.0, 120.0, 612.0, CoordinateSpace.PDF_USER),
        direction=(1.0, 0.0),
        wmode=0,
        is_bold=True,
        is_italic=False,
    )
    line = PdfLineEvidence(
        page=0,
        text="Figure 1.",
        bbox=norm,
        source_bbox_pdf=BBox(72.0, 600.0, 120.0, 612.0, CoordinateSpace.PDF_USER),
        direction=(1.0, 0.0),
        source="pdf_span_line",
    )
    vrule = VectorRule(page=0, bbox=norm, orientation="h", stroke_width=0.75, is_dashed=False)
    vrect = VectorRect(
        page=0,
        bbox=norm,
        is_filled=False,
        is_stroked=True,
        fill_color=None,
        stroke_color=0,
    )
    vlayout = PageVectorLayout(
        page=0,
        h_rules=(vrule,),
        v_rules=(),
        rects=(vrect,),
        table_bands=(norm,),
        header_rules=(vrule,),
        figure_frames=(norm,),
    )
    hints = PdfNativeHints(
        toc_entries=((1, "Introduction", 0), (1, "References", 5)),
        toc_is_flat=False,
        fig_anchor_pages={1: 0},
        table_anchor_pages={1: 2},
        fig_dest_pages=frozenset({0}),
        table_dest_pages=frozenset({2}),
        ref_anchor_page=5,
        repeating_small_xref_boxes={0: (norm,)},
    )
    blueprint = DocumentBlueprint(
        total_pages=6,
        body_font_size=10.0,
        body_font_family="Times",
        caption_font_size=9.0,
        caption_style_distinct=True,
        ref_start_page=5,
        running_header_keys=frozenset({(0, "p0_h0")}),
        running_footer_keys=frozenset({(0, "p0_f0")}),
        watermark_keys=frozenset(),
        formula_connector_keys=frozenset(),
        non_figure_icon_keys=frozenset(),
        cluster_role_priors={"c0": {"body_paragraph": 0.9}},
        page_zones={0: "frontmatter", 5: "references"},
        native_hints=hints,
    )
    pevid = PageEvidence(
        page=0,
        page_width_pt=612.0,
        page_height_pt=792.0,
        rotation=0,
        spans_by_block={"p0_b0": (span,)},
        lines=(line,),
        vector_layout=vlayout,
        visual_feature_ref="page_0.npy",
    )
    devid = DocumentEvidence(
        doc_id="doc-001",
        pages=(pevid,),
        blueprint=blueprint,
        native_hints=hints,
    )

    rscore = RoleScore(role="figure_caption", score=0.95, source="ml")
    rcand = RoleCandidate(
        block_id="p0_b0",
        page=0,
        seed_role="figure_caption",
        scores=(rscore,),
        top_role="figure_caption",
        confidence=0.95,
        guardrail_locked=True,
        reasons=("fig_prefix",),
    )
    claim = ClaimProposal(
        pass_name="ClassicSequentialPass",
        entity_family="figure",
        entity_no=1,
        claim_type="caption_asset",
        legend_block_ids=("p0_b0",),
        asset_block_ids=("p0_b1",),
        group_ids=("g1",),
        text_block_ids=("p0_b2",),
        confidence=0.91,
        evidence_rank=1,
        reason="adjacent",
        diagnostics={"score": 0.91},
    )
    lorder = LayoutOrderCandidate(
        page=0,
        ordered_block_ids=("p0_b0", "p0_b1"),
        column_count=2,
        region_boxes=(norm,),
        method="xy_cut_plus",
    )

    rblock = ResolvedBlock(
        block_id="p0_b0",
        page=0,
        text="Figure 1. Overview of workflow.",
        bbox=norm,
        role=BlockRole.FIGURE_CAPTION,
        zone=MacroZone.BODY,
        reading_order=0,
        owner_id="fig_1",
        owner_family="figure",
        association_reason="matched",
        consumed=False,
        heading_level=None,
        confidence=0.95,
    )
    rfig = ResolvedFigure(
        figure_id="fig_1",
        figure_number=1,
        page=0,
        legend_block_id="p0_b0",
        asset_block_ids=("p0_b1",),
        inner_text_block_ids=("p0_b2",),
        caption_text="Figure 1. Overview of workflow.",
        crop_bbox=norm,
        image_path="figures/fig_1.png",
        status="matched",
        confidence=0.95,
    )
    rtab = ResolvedTable(
        table_id="tab_1",
        table_number=1,
        page=2,
        caption_block_id="p2_b0",
        asset_block_ids=("p2_b1",),
        caption_text="Table 1. Baseline.",
        crop_bbox=norm,
        html_content="<table></table>",
        status="matched",
        confidence=0.92,
    )
    drec = DecisionRecord(
        block_id="p0_b0",
        page=0,
        bbox=norm,
        stage="seam1_role",
        old_role="unknown",
        new_role="figure_caption",
        reason="ml_arbiter",
        confidence=0.95,
        evidence=("fig_prefix",),
    )
    ledger = OwnershipLedgerSnapshot(
        asset_owners={"p0_b1": "fig_1"},
        reserved_groups=frozenset({"g1"}),
        text_attachments={"fig_1": ("p0_b2",)},
        conflict_count=0,
        journal=({"event": "claim", "owner": "fig_1"},),
    )
    rdoc = ResolvedDocument(
        doc_id="doc-001",
        schema_version="2.0.0",
        blocks=(rblock,),
        figures=(rfig,),
        tables=(rtab,),
        decisions=(drec,),
        ledger=ledger,
    )

    md = MarkdownExport(
        doc_id="doc-001",
        markdown="# Title\n\n![Figure 1](figures/fig_1.png)\n",
        asset_refs=("figures/fig_1.png",),
        block_count=1,
    )
    reader_fig = ReaderFigureProjection(
        figure_id="fig_1",
        figure_number=1,
        page=0,
        caption_text="Figure 1.",
        asset_block_ids=("p0_b1",),
        image_path="figures/fig_1.png",
        completeness_status="matched",
    )
    health = HealthSummary(
        doc_id="doc-001",
        overall_status="green",
        ml_mode="hybrid",
        degradations=(),
        figure_status="green",
        table_status="green",
        metrics={"pages": 6},
    )
    report = ConsistencyReport(
        doc_id="doc-001",
        passed=True,
        error_count=0,
        warning_count=0,
        errors=(),
        warnings=(),
    )

    return [
        # L1 Observation
        (raw_b, "block_id"),
        (raw_p, "page"),
        (raw_d, "doc_id"),
        # L2 Evidence
        (span, "text"),
        (line, "text"),
        (vrule, "orientation"),
        (vrect, "is_filled"),
        (vlayout, "page"),
        (hints, "toc_is_flat"),
        (blueprint, "total_pages"),
        (pevid, "page"),
        (devid, "doc_id"),
        # L3 Candidate
        (rscore, "score"),
        (rcand, "top_role"),
        (claim, "pass_name"),
        (lorder, "column_count"),
        # L4 Decision
        (rblock, "role"),
        (rfig, "figure_id"),
        (rtab, "table_id"),
        (drec, "stage"),
        (ledger, "conflict_count"),
        (rdoc, "doc_id"),
        # L5 Projection
        (md, "markdown"),
        (reader_fig, "figure_id"),
        (health, "overall_status"),
        (report, "passed"),
        # Geometry
        (norm, "x0"),
    ]


def test_all_5_ir_layers_are_frozen_immutable() -> None:
    samples = _sample_instances()
    assert len(samples) == 27
    for inst, attr in samples:
        with pytest.raises(FrozenInstanceError):
            setattr(inst, attr, "mutated")


def test_ir_nested_mappings_and_collections_are_read_only() -> None:
    samples = dict((type(inst).__name__, inst) for inst, _ in _sample_instances())

    raw_b: RawBlock = samples["RawBlock"]  # type: ignore[assignment]
    assert isinstance(raw_b.extra, MappingProxyType)
    with pytest.raises(TypeError):
        raw_b.extra["x"] = 1  # type: ignore[index]

    raw_d: RawDocument = samples["RawDocument"]  # type: ignore[assignment]
    assert isinstance(raw_d.metadata, MappingProxyType)
    assert isinstance(raw_d.pages, tuple)
    with pytest.raises(TypeError):
        raw_d.metadata["k"] = "v"  # type: ignore[index]

    blueprint: DocumentBlueprint = samples["DocumentBlueprint"]  # type: ignore[assignment]
    assert isinstance(blueprint.running_header_keys, frozenset)
    assert isinstance(blueprint.page_zones, MappingProxyType)
    assert isinstance(blueprint.cluster_role_priors, MappingProxyType)
    assert isinstance(blueprint.cluster_role_priors["c0"], MappingProxyType)
    with pytest.raises(TypeError):
        blueprint.cluster_role_priors["c0"]["body_paragraph"] = 0.0  # type: ignore[index]

    ledger: OwnershipLedgerSnapshot = samples["OwnershipLedgerSnapshot"]  # type: ignore[assignment]
    assert isinstance(ledger.asset_owners, MappingProxyType)
    assert isinstance(ledger.reserved_groups, frozenset)
    assert isinstance(ledger.journal[0], MappingProxyType)
    with pytest.raises(TypeError):
        ledger.journal[0]["event"] = "hack"  # type: ignore[index]


def test_raw_block_rejects_non_normalized_bbox() -> None:
    for space in (CoordinateSpace.PROVIDER, CoordinateSpace.PDF_USER, CoordinateSpace.RASTER):
        with pytest.raises(ValueError, match="PAGE_NORMALIZED"):
            RawBlock(
                block_id="b0",
                page=0,
                text="hello",
                raw_label="text",
                raw_order=0,
                bbox=BBox(0, 0, 10, 10, space=space),
            )


def test_json_roundtrip_for_all_ir_classes() -> None:
    for inst, _ in _sample_instances():
        cls = type(inst)
        encoded = to_dict(inst)
        json_text = json.dumps(encoded)
        decoded = json.loads(json_text)
        reconstructed = from_dict(cls, decoded)
        assert reconstructed == inst, f"JSON roundtrip mismatch for {cls.__name__}"


def test_export_ir_schemas_validity() -> None:
    schemas = export_ir_schemas()
    expected_names = {type(inst).__name__ for inst, _ in _sample_instances()}
    assert set(schemas.keys()) == expected_names

    # Ensure everything is strictly JSON-serializable and structurally valid Draft 2020-12
    serialized = json.dumps(schemas)
    assert len(serialized) > 1000

    for name, schema in schemas.items():
        assert schema["$schema"] == "https://json-schema.org/draft/2020-12/schema"
        assert schema["$ref"] == f"#/$defs/{name}"
        defs = schema["$defs"]
        assert name in defs
        model_def = defs[name]
        assert model_def["type"] == "object"
        assert model_def["title"] == name
        assert model_def["additionalProperties"] is False
        assert isinstance(model_def["properties"], dict)

    # Verify enum values match StrEnum definitions
    resolved_block_def = schemas["ResolvedBlock"]["$defs"]["ResolvedBlock"]
    assert resolved_block_def["properties"]["role"]["enum"] == [r.value for r in BlockRole]
    assert resolved_block_def["properties"]["zone"]["enum"] == [z.value for z in MacroZone]
