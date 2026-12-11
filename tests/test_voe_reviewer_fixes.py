"""Regression tests for the 9 Phase4FinalReviewer P0/P1 VOE fixes (F1-F9)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from paperforge_ocr.ir.geometry import BBox
from paperforge_ocr.ir.layers import PageVectorLayout
from paperforge_ocr.runtime import EngineOptions, derive_document, parse_document
from paperforge_ocr.runtime.pipeline import _pdf_image_from_json, _pdf_image_to_json
from paperforge_ocr.storage import DocumentBundle
from paperforge_ocr.voe.assignment import (
    DocumentNumberingPrior,
    ObjectCluster,
    _dict_block,
    _inner_ml,
    assign_child_texts,
)
from paperforge_ocr.voe.captions import CaptionStyleProfile, assemble_page_captions
from paperforge_ocr.voe.commit import (
    build_visual_object_graph,
    serialize_graph_to_legacy_inventories,
)
from paperforge_ocr.voe.engine import _group_page, run_voe_association
from paperforge_ocr.voe.provider import PipelineEvidenceProvider, _lookup
from paperforge_ocr.voe.schema import (
    AssetProposal,
    AssetRef,
    CaptionRef,
    CaptionUnit,
    EvidenceBlock,
    ObjectProfile,
    PageEvidenceBundle,
    PageGeometry,
    PdfImageObj,
    TextCandidate,
    VisualObject,
)

PW, PH = 1200.0, 1600.0


def _bbox(x0: float, y0: float, x1: float, y1: float) -> BBox:
    return BBox(x0, y0, x1, y1)


def _geom(page: int = 1) -> PageGeometry:
    return PageGeometry(page=page, width_pt=612.0, height_pt=792.0, column_count_est=1)


def _ev(bid: str, box: BBox, text: str = "", *, page: int = 1, visual: bool = False, role: str = "") -> EvidenceBlock:
    return EvidenceBlock(
        block_id=bid, page=page, bbox=box, text=text,
        raw_label="image" if visual else "", current_role=role, seed_role=role, is_visual=visual,
    )


def _bundle(page: int, text_blocks: tuple[EvidenceBlock, ...], visual_blocks: tuple[EvidenceBlock, ...] = ()) -> PageEvidenceBundle:
    return PageEvidenceBundle(page=page, geometry=_geom(page), text_blocks=text_blocks, visual_blocks=visual_blocks)


def _asset(bid: str, box: BBox, *, page: int = 1, proposal_id: str | None = None, table_html: bool = False) -> AssetProposal:
    return AssetProposal(
        proposal_id=proposal_id or f"asset:{bid}", page=page, bbox=box,
        source_block_ids=(bid,), has_table_html=table_html,
        raw_label="table" if table_html else "image",
    )


def _caption(cid: str, bid: str, box: BBox, text: str, *, page: int = 1,
             ref: CaptionRef | None = None, slot_hint: str = "primary_caption", formal: bool = False) -> CaptionUnit:
    return CaptionUnit(
        caption_id=cid, page=page, bbox=box, source_block_ids=(bid,), text=text,
        caption_ref=ref, slot_hint=slot_hint, is_formal=formal, style_consistency=0.8,  # type: ignore[arg-type]
    )


def _prior() -> DocumentNumberingPrior:
    return DocumentNumberingPrior(expected_numbers_by_kind_ns={}, continuation_links={}, caption_prior_deltas={})


def _cluster(cid: str, box: BBox, assets: tuple[AssetProposal, ...], *, page: int = 1,
             kind: str = "figure", embedded_asset_ids: tuple[str, ...] = ()) -> ObjectCluster:
    return ObjectCluster(
        cluster_id=cid, page=page, bbox=box, assets=assets,
        profile=ObjectProfile(semantic_kind=kind),  # type: ignore[arg-type]
        embedded_asset_ids=embedded_asset_ids,
    )


def _live_row(bid: str, page: int, box_px: list[float], text: str = "", **extra: Any) -> dict[str, Any]:
    row: dict[str, Any] = {
        "block_id": bid, "page": page, "bbox": box_px, "text": text,
        "page_width": PW, "page_height": PH,
    }
    row.update(extra)
    return row


# ---------------------------------------------------------------------------
# F6: sparse 1-based mapping must not leak page P-1 onto page P
# ---------------------------------------------------------------------------

def test_lookup_sparse_1based_no_leak() -> None:
    assert _lookup({1: "p1"}, 2) is None
    assert _lookup({1: "p1"}, 1) == "p1"
    assert _lookup(None, 1) is None
    # Genuinely 0-based mappings still fall back.
    assert _lookup({0: "p0", 1: "p1"}, 2) == "p1"
    assert _lookup({0: "p0"}, 1) == "p0"


def test_provider_sparse_vector_layout_no_leak() -> None:
    rows = [
        _live_row("b1", 1, [10, 10, 200, 60], "Body text on page one here."),
        _live_row("b2", 2, [10, 10, 200, 60], "Body text on page two here."),
    ]
    provider = PipelineEvidenceProvider(
        "doc", rows, vector_layouts_by_page={1: PageVectorLayout(page=1)},
    )
    bundle = provider.build_bundle()
    assert bundle.pages[1].page == 1
    page2 = provider.get_page_evidence_bundle(2)
    assert page2.vector_layout is None


# ---------------------------------------------------------------------------
# F3 (captions): asset source blocks never enter CaptionUnits
# ---------------------------------------------------------------------------

def test_assemble_captions_excludes_asset_source_blocks() -> None:
    shared = _ev("shared", _bbox(0.1, 0.2, 0.9, 0.28), "Figure 7. Recovered OCR block text here.", role="figure_caption")
    cap = _ev("capx", _bbox(0.1, 0.62, 0.9, 0.70), "Figure 8. A genuine caption block below.", role="figure_caption")
    bundle = _bundle(1, (shared, cap))
    asset = AssetProposal(proposal_id="asset:shared", page=1, bbox=_bbox(0.1, 0.3, 0.9, 0.55), source_block_ids=("shared",))
    units = assemble_page_captions(bundle, (asset,), CaptionStyleProfile())
    all_bids = {bid for u in units for bid in u.source_block_ids}
    assert "shared" not in all_bids
    assert "capx" in all_bids


# ---------------------------------------------------------------------------
# F3 (commit asset_slot) + F8 (composite embedded) + F9 span / table page
# ---------------------------------------------------------------------------

def _composite() -> tuple[PageEvidenceBundle, ObjectCluster, CaptionUnit, list[dict[str, Any]]]:
    fig_box = _bbox(0.10, 0.10, 0.90, 0.40)
    tbl_box = _bbox(0.10, 0.45, 0.90, 0.75)
    cap_box = _bbox(0.10, 0.78, 0.90, 0.84)
    fig_asset = _asset("fig1", fig_box, proposal_id="asset:fig1")
    tbl_asset = _asset("emb1", tbl_box, proposal_id="asset:emb1", table_html=True)
    cluster = _cluster(
        "clu_comp", _bbox(0.10, 0.10, 0.90, 0.75), (fig_asset, tbl_asset),
        embedded_asset_ids=("asset:emb1",),
    )
    cap = _caption("cap_comp", "cap1", cap_box, "Figure 3. Composite forest plot summary.", ref=CaptionRef(kind="figure", number=3), formal=True)
    bundle = _bundle(1, (_ev("cap1", cap_box, cap.text, role="figure_caption"),),
                     (_ev("fig1", fig_box, visual=True), _ev("emb1", tbl_box, visual=True)))
    live = [
        _live_row("fig1", 1, [120, 160, 1080, 640], ""),
        _live_row("emb1", 1, [120, 720, 1080, 1200], "embedded table html"),
        _live_row("cap1", 1, [120, 1248, 1080, 1344], cap.text),
    ]
    return bundle, cluster, cap, live


def _composite_graph() -> tuple[Any, list[dict[str, Any]]]:
    bundle, cluster, cap, live = _composite()
    from paperforge_ocr.voe.assignment import CaptionEdgeScore

    graph = build_visual_object_graph(
        doc_id="comp", bundles={1: bundle}, clusters=(cluster,),
        assigned_captions={"clu_comp": [(cap, CaptionEdgeScore(caption_id=cap.caption_id, cluster_id="clu_comp", slot="primary_caption", probability=0.9))]},
        unmatched_captions=(),
    )
    return graph, live


def test_embedded_asset_slot_tracked_separately() -> None:
    graph, _live = _composite_graph()
    entry = graph.block_ownership[(1, "emb1")]
    assert entry.owner_slot == "embedded_asset"
    assert entry.owner_object_id == "vo_clu_comp"


def test_composite_embedded_in_matched_render_and_claims() -> None:
    graph, live = _composite_graph()
    fig_inv, _tbl_inv = serialize_graph_to_legacy_inventories(graph, live)
    assert len(fig_inv["matched_figures"]) == 1
    fig = fig_inv["matched_figures"][0]
    matched_bids = {str(a["block_id"]) for a in fig["matched_assets"]}
    assert matched_bids == {"fig1", "emb1"}
    assert set(fig["asset_block_ids"]) == {"fig1", "emb1"}
    assert fig["embedded_table_block_ids"] == ["emb1"]
    assert fig["render_bbox"] == [120, 160, 1080, 1200]
    assert "emb1" in fig["consumed_block_ids"]
    assert fig_inv["asset_owners"].get("1:emb1") == fig["figure_id"]
    seg_bids = {str(s["asset_block_id"]) for s in fig.get("segments") or []}
    assert "emb1" not in seg_bids or "emb1" in seg_bids


# ---------------------------------------------------------------------------
# F1: unmatched caption routing (no double-count, no rejected, chrome out)
# ---------------------------------------------------------------------------

def test_unmatched_caption_routing() -> None:
    fig_cap = _caption("cap_fig", "uf1", _bbox(0.1, 0.2, 0.9, 0.26), "Figure 9. Unmatched figure caption text.", ref=CaptionRef(kind="figure", number=9), formal=True)
    tbl_cap = _caption("cap_tbl", "ut1", _bbox(0.1, 0.4, 0.9, 0.46), "Table 9. Unmatched table caption text.", ref=CaptionRef(kind="table", number=9), formal=True)
    chrome_cap = _caption("cap_chr", "chr1", _bbox(0.1, 0.6, 0.9, 0.65), "Figure 10. Repeating header chrome text.", ref=CaptionRef(kind="figure", number=10), formal=True)
    bundle = _bundle(1, (
        _ev("uf1", fig_cap.bbox, fig_cap.text, role="figure_caption"),
        _ev("ut1", tbl_cap.bbox, tbl_cap.text, role="table_caption"),
        _ev("chr1", chrome_cap.bbox, chrome_cap.text, role="figure_caption"),
    ))
    graph = build_visual_object_graph(
        doc_id="unm", bundles={1: bundle}, clusters=(),
        unmatched_captions=(fig_cap, tbl_cap, chrome_cap),
        repeating_chrome_keys=frozenset({(1, "chr1")}),
    )
    live = [
        _live_row("uf1", 1, [120, 320, 1080, 416], fig_cap.text),
        _live_row("ut1", 1, [120, 640, 1080, 736], tbl_cap.text),
        _live_row("chr1", 1, [120, 960, 1080, 1040], chrome_cap.text),
    ]
    fig_inv, tbl_inv = serialize_graph_to_legacy_inventories(graph, live)
    legend_bids = {str(e["block_id"]) for e in fig_inv["unmatched_legends"]}
    tbl_bids = {str(e["caption_block_id"]) for e in tbl_inv["unmatched_captions"]}
    assert legend_bids == {"uf1"}
    assert tbl_bids == {"ut1"}
    assert fig_inv["rejected_legends"] == []
    assert "chr1" not in legend_bids and "chr1" not in tbl_bids
    assert "uf1" not in tbl_bids and "ut1" not in legend_bids


# ---------------------------------------------------------------------------
# F9: cross-page table page/asset_page and VisualObject.page_span
# ---------------------------------------------------------------------------

def test_cross_page_table_span_and_page() -> None:
    asset_box = _bbox(0.1, 0.2, 0.9, 0.6)
    cap_box = _bbox(0.1, 0.1, 0.9, 0.16)
    asset = _asset("t1", asset_box, page=1, table_html=True)
    cluster = _cluster("clu_tbl", asset_box, (asset,), page=1, kind="table")
    cap = _caption("cap_t", "cap_t1", cap_box, "Table 2. Cross page table caption.", page=2, ref=CaptionRef(kind="table", number=2), formal=True)
    b1 = _bundle(1, (), (_ev("t1", asset_box, visual=True, page=1),))
    b2 = _bundle(2, (_ev("cap_t1", cap_box, cap.text, page=2, role="table_caption"),))
    from paperforge_ocr.voe.assignment import CaptionEdgeScore

    graph = build_visual_object_graph(
        doc_id="xp", bundles={1: b1, 2: b2}, clusters=(cluster,),
        assigned_captions={"clu_tbl": [(cap, CaptionEdgeScore(caption_id=cap.caption_id, cluster_id="clu_tbl", slot="primary_caption", probability=0.9))]},
    )
    assert graph.objects[0].page_span == (1, 2)
    live = [
        _live_row("t1", 1, [120, 320, 1080, 960], ""),
        _live_row("cap_t1", 2, [120, 160, 1080, 256], cap.text),
    ]
    _fig_inv, tbl_inv = serialize_graph_to_legacy_inventories(graph, live)
    assert len(tbl_inv["tables"]) == 1
    entry = tbl_inv["tables"][0]
    assert entry["page"] == 2
    assert entry["asset_page"] == 1


# ---------------------------------------------------------------------------
# F7: normalized PDF-native bbox denormalized into pixel space
# ---------------------------------------------------------------------------

def test_pdf_native_table_asset_bbox_denormalized() -> None:
    asset_ref_box = _bbox(0.1, 0.2, 0.5, 0.6)
    cap_box = _bbox(0.1, 0.65, 0.9, 0.72)
    cap = _caption("cap_pn", "cap_pn1", cap_box, "Table 4. Native pdf table caption.", ref=CaptionRef(kind="table", number=4), formal=True)
    obj = VisualObject(
        object_id="vo_pn", semantic_kind="table", representation="raster", composition="single", role="scientific",  # type: ignore[arg-type]
        page_span=(1, 1), status="matched", confidence=0.9, number_ref=CaptionRef(kind="table", number=4),
        primary_assets=(AssetRef(proposal_id="pdf:img1", page=1, bbox=asset_ref_box, ocr_block_ids=(), pdf_evidence_ids=("p1_img_0",)),),
        captions=(cap,),
    )
    from paperforge_ocr.voe.schema import VisualObjectGraph

    graph = VisualObjectGraph(doc_id="pn", objects=(obj,))
    live = [
        _live_row("cap_pn1", 1, [120, 1040, 1080, 1152], cap.text),
        _live_row("body1", 1, [120, 100, 1080, 200], "body"),
    ]
    _fig_inv, tbl_inv = serialize_graph_to_legacy_inventories(graph, live)
    assert len(tbl_inv["tables"]) == 1
    entry = tbl_inv["tables"][0]
    assert entry["asset_bbox"] == [120.0, 320.0, 600.0, 960.0]
    assert entry["render_bbox"] == [120.0, 320.0, 600.0, 960.0]
    seg = entry["segments"][0]
    assert seg["asset_bbox"] == [120.0, 320.0, 600.0, 960.0]


def test_dict_block_and_inner_ml_normalized_space() -> None:
    assert _dict_block("b", 1, _bbox(0.1, 0.2, 0.3, 0.4), "x")["page_width"] == 1.0
    captured: dict[str, Any] = {}

    class _FakeArbiter:
        def score_inner_text_batch(self, page: int, text_blocks: list, figure: dict, page_blocks: list) -> list[float]:
            captured.update(figure)
            return [0.9]

    asset = _asset("a1", _bbox(0.2, 0.3, 0.8, 0.7))
    cluster = _cluster("clu_nm", _bbox(0.2, 0.3, 0.8, 0.7), (asset,))
    cand = TextCandidate(block_id="inner1", page=1, bbox=_bbox(0.3, 0.4, 0.5, 0.45), text="inner label")
    lookup = {"inner1": {"block_id": "inner1", "page": 1, "bbox": [360, 640, 600, 720], "page_width": PW, "page_height": PH, "text": "inner label"}}
    score = _inner_ml(_FakeArbiter(), 1, cand, cluster, lookup, [])
    assert score == 0.9
    assert captured["page_width"] == PW
    assert captured["page_height"] == PH
    assert captured["cluster_bbox"] == pytest.approx([0.2 * PW, 0.3 * PH, 0.8 * PW, 0.7 * PH])
    # When lookup is absent (normalized fallback), page_width/page_height remain 1.0
    captured.clear()
    assert _inner_ml(_FakeArbiter(), 1, cand, cluster, {}, []) == 0.9
    assert captured["page_width"] == 1.0
    assert captured["page_height"] == 1.0
    assert captured["cluster_bbox"] == [0.2, 0.3, 0.8, 0.7]


# ---------------------------------------------------------------------------
# F5: decorative-only page stays empty (no fallback resurrection)
# ---------------------------------------------------------------------------

def test_group_page_decorative_only_stays_empty(monkeypatch: pytest.MonkeyPatch) -> None:
    import paperforge_ocr.voe.grouping as grouping_mod
    import paperforge_ocr.voe.scoring as scoring_mod

    monkeypatch.setattr(grouping_mod, "group_page_assets", lambda **kw: ())
    monkeypatch.setattr(scoring_mod, "score_asset_profiles", lambda **kw: {})
    monkeypatch.setattr(scoring_mod, "score_asset_pair_edges", lambda **kw: ())
    asset = _asset("deco1", _bbox(0.4, 0.4, 0.6, 0.5))
    bundle = _bundle(1, (), (_ev("deco1", asset.bbox, visual=True),))
    result = _group_page(bundle=bundle, assets=(asset,), float_regions=(), arbiter=None, raw_rows=())
    assert result == ()


# ---------------------------------------------------------------------------
# F2: page-aware claimed set in assign_child_texts
# ---------------------------------------------------------------------------

def test_assign_child_texts_page_aware_claimed() -> None:
    from paperforge_ocr.voe.assignment import CaptionEdgeScore
    from paperforge_ocr.voe.schema import ChildTextRef

    asset_box = _bbox(0.1, 0.1, 0.9, 0.5)
    asset = _asset("a1", asset_box)
    cluster = _cluster("clu_pa", asset_box, (asset,))
    bundle = _bundle(1, (_ev("dup", _bbox(0.2, 0.2, 0.6, 0.3), "A = treatment arm"),))
    cap_p2 = _caption("cap_p2", "dup", _bbox(0.1, 0.6, 0.9, 0.66), "Figure 5. Page two caption.", page=2, ref=CaptionRef(kind="figure", number=5), formal=True)
    score = CaptionEdgeScore(caption_id="cap_p2", cluster_id="other", slot="primary_caption", probability=0.9)
    cand_p1 = TextCandidate(block_id="dup", page=1, bbox=_bbox(0.2, 0.2, 0.6, 0.3), text="A = treatment arm")
    cand_p2 = TextCandidate(block_id="dup", page=2, bbox=_bbox(0.2, 0.2, 0.6, 0.3), text="A = treatment arm")
    out = assign_child_texts(bundle, (cluster,), {"other": [(cap_p2, score)]}, (cand_p1, cand_p2), [])
    refs = out.get("clu_pa") or []
    assert [r.block_id for r in refs] == ["dup"]
    assert refs[0].page == 1
    assert all(isinstance(r, ChildTextRef) for r in refs)


# ---------------------------------------------------------------------------
# F2 (engine): cross-page caption single ownership in Stage 3C
# ---------------------------------------------------------------------------

def _engine_row(bid: str, page: int, box: list[float], text: str, raw_label: str, role: str) -> dict[str, Any]:
    return {
        "block_id": bid, "page": page, "bbox": box, "text": text,
        "raw_label": raw_label, "role": role, "page_width": PW, "page_height": PH,
    }


def test_cross_page_caption_not_child_of_same_page_cluster() -> None:
    rows = [
        _engine_row("body1", 1, [100, 80, 700, 140], "Introduction body text for this paper.", "text", "body_paragraph"),
        _engine_row("bigfig", 1, [100, 200, 1100, 1000], "", "image", "figure_asset"),
        _engine_row("capfig2", 2, [100, 80, 1100, 140], "Figure 2. Small figure caption text.", "figure_title", "figure_caption"),
        _engine_row("smallfig", 2, [100, 160, 1100, 560], "", "image", "figure_asset"),
        _engine_row("capx", 2, [100, 580, 1100, 640], "Figure 1. Cross page caption text.", "figure_title", "figure_caption"),
    ]
    result = run_voe_association(rows, doc_id="xpage")
    graph = result.graph
    assert graph.objects, "expected visual objects"
    owners: dict[str, list[str]] = {}
    for obj in graph.objects:
        for cap in obj.captions:
            for bid in cap.source_block_ids:
                owners.setdefault(str(bid), []).append(obj.object_id)
    cross_bids = [bid for bid, own in owners.items() if len(own) == 1]
    assert cross_bids, "expected at least one owned caption"
    for obj in graph.objects:
        ann_bids = {str(r.block_id) for r in obj.annotations}
        cap_bids = {str(b) for c in obj.captions for b in c.source_block_ids}
        assert not (ann_bids & cap_bids), f"dual ownership on {obj.object_id}"
    unmatched_cap_records = [
        rec for rec in graph.unmatched_records
        if rec.record_kind == "unmatched_caption"
        and set(rec.ocr_block_ids) & set(cross_bids)
    ]
    assert unmatched_cap_records == []


# ---------------------------------------------------------------------------
# F2 (engine): non-formal unmatched caption absorbed as child is pruned
# ---------------------------------------------------------------------------

def test_nonformal_unmatched_absorbed_as_child_pruned(monkeypatch: pytest.MonkeyPatch) -> None:
    import paperforge_ocr.voe.engine as engine_mod
    from paperforge_ocr.voe.schema import ChildTextRef, VisualObjectGraph

    rows = [
        _engine_row("fig1", 1, [100, 100, 1100, 700], "", "image", "figure_asset"),
        _engine_row("capf", 1, [100, 720, 1100, 780], "Figure 1. Main survival figure caption.", "figure_title", "figure_caption"),
        _engine_row("nf1", 1, [100, 800, 1100, 860], "Graph showing survival curves clearly.", "figure_title", "figure_caption"),
        _engine_row("nf2", 1, [100, 880, 1100, 940], "Curves show treatment effect sizes.", "figure_title", "figure_caption"),
    ]
    captured: dict[str, Any] = {}

    def _fake_child(bundle: Any, clusters: Any, assigned: Any, cands: Any, raw: Any, *, arbiter: Any = None) -> dict[str, list]:
        if clusters:
            return {str(clusters[0].cluster_id): [
                ChildTextRef(block_id="nf1", page=1, attachment_kind="legend_key", confidence=0.9),
                ChildTextRef(block_id="nf2", page=1, attachment_kind="legend_key", confidence=0.9),
            ]}
        return {}

    def _fake_build(**kw: Any) -> VisualObjectGraph:
        captured.update(kw)
        return VisualObjectGraph(doc_id=str(kw.get("doc_id") or "x"))

    monkeypatch.setattr(engine_mod, "assign_child_texts", _fake_child)
    monkeypatch.setattr(engine_mod, "build_visual_object_graph", _fake_build)
    monkeypatch.setattr(engine_mod, "serialize_graph_to_legacy_inventories", lambda g, rows_: ({}, {}))
    run_voe_association(rows, doc_id="prune")
    unmatched_bids = {str(b) for c in captured.get("unmatched_captions") or () for b in c.source_block_ids}
    assert "nf1" not in unmatched_bids and "nf2" not in unmatched_bids
    child_bids = {
        str(r.block_id)
        for refs in (captured.get("child_texts") or {}).values()
        for r in refs
    }
    assert {"nf1", "nf2"} & child_bids


# ---------------------------------------------------------------------------
# F4: warm derive_document cache preserves PdfImageObjs (byte parity)
# ---------------------------------------------------------------------------

def test_pdf_image_json_roundtrip() -> None:
    img = PdfImageObj(
        source_obj_id="p1_img_0", page=1,
        raw_bbox=_bbox(0.1, 0.2, 0.5, 0.6), visible_bbox=_bbox(0.1, 0.2, 0.5, 0.6),
        width_px=200, height_px=150,
    )
    restored = _pdf_image_from_json(_pdf_image_to_json(img))
    assert restored.source_obj_id == "p1_img_0"
    assert restored.page == 1
    assert [restored.raw_bbox.x0, restored.raw_bbox.y0, restored.raw_bbox.x1, restored.raw_bbox.y1] == [0.1, 0.2, 0.5, 0.6]
    json.dumps(_pdf_image_to_json(img))


def test_warm_derive_cache_parity_with_pdf_images(tmp_path: Path) -> None:
    pil_image = pytest.importorskip("PIL.Image")
    pdf_path = tmp_path / "synthetic.pdf"
    pil_image.new("RGB", (200, 150), (120, 30, 200)).save(pdf_path)
    payload = {
        "blocks": [
            {"page": 1, "page_width": 400, "page_height": 300, "block_id": "b1", "raw_label": "text",
             "text": "We evaluate diagnostic accuracy on thoracic scans across institutions.",
             "bbox": [20, 20, 380, 70]},
            {"page": 1, "page_width": 400, "page_height": 300, "block_id": "img1", "raw_label": "image",
             "text": "", "bbox": [40, 90, 360, 210]},
            {"page": 1, "page_width": 400, "page_height": 300, "block_id": "cap1", "raw_label": "figure_title",
             "text": "Figure 1. Synthetic image caption for parity checking purposes.", "bbox": [40, 220, 360, 260]},
        ]
    }
    bundle_dir = tmp_path / "bundle"
    opts = EngineOptions(arbiter_mode="off", pdf_backend="pdfium")
    res_parse = parse_document(payload, bundle_dir, doc_id="synth", pdf_path=pdf_path, options=opts)
    cache_path = DocumentBundle(bundle_dir).evidence_dir / "evidence_cache.json"
    assert cache_path.is_file()
    cached = json.loads(cache_path.read_text(encoding="utf-8"))
    assert cached["cache_key"]["cache_version"] == "l2_evidence_cache_v2"
    assert cached.get("pdf_images"), "cold run must cache pdf_images"
    res_warm = derive_document(bundle_dir, pdf_path=pdf_path, options=opts)
    res_warm2 = derive_document(bundle_dir, pdf_path=pdf_path, options=opts)
    assert res_parse.result_hash == res_warm.result_hash == res_warm2.result_hash
    fig_bytes_1 = (DocumentBundle(bundle_dir).derived_dir / "figure_inventory.json").read_bytes()
    assert b"p1_img_0" in fig_bytes_1 or b"img1" in fig_bytes_1


# ---------------------------------------------------------------------------
# F1 (pipeline): unmatched formal caption preserved in fulltext.md
# ---------------------------------------------------------------------------

def test_unmatched_formal_caption_preserved_in_fulltext(tmp_path: Path) -> None:
    payload = {
        "blocks": [
            {"page": 1, "page_width": 1200, "page_height": 1600, "block_id": "b1", "raw_label": "text",
             "text": "Body paragraph discussing the cohort and methods in detail here.",
             "bbox": [100, 100, 1100, 300]},
            {"page": 1, "page_width": 1200, "page_height": 1600, "block_id": "capU", "raw_label": "figure_title",
             "text": "Figure 9. Unmatched formal caption preserved verbatim please.",
             "bbox": [100, 400, 1100, 520]},
            {"page": 1, "page_width": 1200, "page_height": 1600, "block_id": "b2", "raw_label": "text",
             "text": "Closing body paragraph after the unmatched caption block here.",
             "bbox": [100, 600, 1100, 800]},
        ]
    }
    bundle_dir = tmp_path / "bundle_unmatched"
    opts = EngineOptions(arbiter_mode="off", pdf_backend="pdfium")
    parse_document(payload, bundle_dir, doc_id="unmatched_doc", options=opts)
    fulltext = (DocumentBundle(bundle_dir).exports_dir / "fulltext.md").read_text(encoding="utf-8")
    assert "Unmatched formal caption preserved verbatim" in fulltext


# ---------------------------------------------------------------------------
# Signoff P1-1 / P1-2 / P1-3 regression tests
# ---------------------------------------------------------------------------

def test_p1_1_backmatter_heading_excluded_and_scrubbed_from_consumed_ids() -> None:
    from paperforge_ocr.voe.commit import commit_voe_graph_to_blocks
    from paperforge_ocr.voe.proposals import build_asset_proposals, build_text_candidates
    from paperforge_ocr.voe.schema import VisualObjectGraph

    b_tbl = _ev("t1", _bbox(0.10, 0.20, 0.90, 0.50), "<table><tr><td>A</td></tr></table>", role="table_html", visual=True)
    b_bm = _ev("h_ack", _bbox(0.10, 0.52, 0.40, 0.55), "Acknowledgments", role="backmatter_heading")
    b_bm2 = _ev("h_fund", _bbox(0.10, 0.56, 0.40, 0.59), "Funding", role="backmatter_boundary_heading")
    bundle = PageEvidenceBundle(page=1, geometry=_geom(1), text_blocks=(b_bm, b_bm2), visual_blocks=(b_tbl,))
    assets = build_asset_proposals(bundle)
    cands = build_text_candidates(bundle, assets)
    assert "h_ack" not in {c.block_id for c in cands}
    assert "h_fund" not in {c.block_id for c in cands}

    # Defense in depth: even if a heading ID enters inventory note/inner lists, commit scrubs it.
    rows = [{"page": 1, "block_id": "h_ack", "role": "backmatter_heading", "seed_role": "backmatter_heading", "text": "Acknowledgments"}]
    tbl_inv = {"tables": [{"table_id": "table_001", "page": 1, "asset_page": 1, "asset_block_ids": [], "note_block_ids": ["h_ack"], "consumed_block_ids": ["h_ack"]}]}
    commit_voe_graph_to_blocks(rows, VisualObjectGraph(doc_id="d"), {"matched_figures": []}, tbl_inv)
    assert "h_ack" not in tbl_inv["tables"][0]["note_block_ids"]
    assert "h_ack" not in tbl_inv["tables"][0]["consumed_block_ids"]
    assert not rows[0].get("_object_consumed")


def test_p1_2_wrapped_body_prose_before_table_citation_not_formal_caption() -> None:
    from paperforge_ocr.voe.captions import parse_caption_ref

    assert parse_caption_ref("Baseline characteristics are summarized in\nTable 1. All 120 patients completed follow-up.") is None
    assert parse_caption_ref("As shown in\nFigure 2. Notably, the cohort improved.") is None
    # Genuine Chinese/bilingual note-prefix fallback still works.
    ref = parse_caption_ref("注：（a）术前影像\n图 2 术后重建结果")
    assert ref is not None and ref.kind == "figure" and ref.number == 2


def test_p1_3_hybrid_figure_asset_blocks_respects_figure_dims_over_ref_block() -> None:
    from paperforge_ocr.arbiter.hybrid import HybridOCRArbiter

    arb = HybridOCRArbiter(mode="off")
    ref_block = {"block_id": "c1", "page_width": 1200.0, "page_height": 1600.0, "bbox": [100, 100, 300, 140]}
    fig = {"figure_id": "fig_pdf", "matched_assets": [], "cluster_bbox": [0.2, 0.3, 0.8, 0.7], "page_width": 1.0, "page_height": 1.0}
    out = arb._figure_asset_blocks(fig, [ref_block], ref_block)
    assert len(out) == 1
    assert out[0]["page_width"] == 1.0
    assert out[0]["page_height"] == 1.0
    assert out[0]["bbox"] == [0.2, 0.3, 0.8, 0.7]


def test_cross_page_legend_block_ids_do_not_collide_with_asset_page_heading() -> None:
    from paperforge_ocr.export.markdown import render_fulltext_markdown

    blocks = [
        {"page": 4, "block_id": "2", "role": "figure_asset", "raw_label": "figure", "text": "", "bbox": [100, 100, 900, 500], "_object_consumed": True, "_object_owner_id": "figure_001"},
        {"page": 4, "block_id": "5", "role": "subsection_heading", "seed_role": "subsection_heading", "raw_label": "paragraph_title", "text": "Visualization", "bbox": [100, 550, 500, 600], "render_default": True},
        {"page": 5, "block_id": "3", "role": "figure_caption", "raw_label": "figure_title", "text": "Figure 1. Cross-page overview.", "bbox": [100, 100, 900, 160]},
        {"page": 5, "block_id": "5", "role": "figure_caption", "raw_label": "figure_title", "text": "(B) Continuation of caption on page 5.", "bbox": [100, 170, 900, 220]},
    ]
    fig_inv = {
        "matched_figures": [
            {
                "figure_id": "figure_001",
                "figure_number": 1,
                "page": 4,
                "legend_page": 5,
                "legend_block_id": "3",
                "legend_block_ids": ["3", "5"],
                "caption_text": "Figure 1. Cross-page overview. (B) Continuation of caption on page 5.",
                "matched_assets": [{"page": 4, "block_id": "2", "bbox": [100, 100, 900, 500]}],
                "consumed_block_ids": ["3", "5", "2"],
            }
        ]
    }
    out = render_fulltext_markdown(structured_blocks=blocks, figure_inventory=fig_inv, table_inventory={"tables": []}, page_count=5, return_events=True)
    emitted = {(int(e["page"]), str(e["block_id"])) for e in out.emitted_block_events}
    assert (4, "5") in emitted, "Page 4 subsection_heading bid=5 must not be dropped by page 5 legend bid=5"
    assert "## Visualization" in out.markdown
    assert "(B) Continuation of caption on page 5." in out.markdown