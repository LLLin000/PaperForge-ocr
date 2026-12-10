"""Tests for VOE Phase 3B/3C assignment, Stage 4 commit, and legacy serializer."""

from __future__ import annotations

from paperforge_ocr.ir.geometry import BBox
from paperforge_ocr.voe.assignment import (
    DocumentNumberingPrior,
    ObjectCluster,
    _solve_min_cost_flow,
    assign_child_texts,
    assign_page_captions,
)
from paperforge_ocr.voe.commit import (
    build_visual_object_graph,
    serialize_graph_to_legacy_inventories,
)
from paperforge_ocr.voe.engine import run_voe_association
from paperforge_ocr.voe.schema import (
    AssetProposal,
    CaptionRef,
    CaptionUnit,
    EvidenceBlock,
    ObjectProfile,
    PageEvidenceBundle,
    PageGeometry,
    TextCandidate,
)


def _bbox(x0: float, y0: float, x1: float, y1: float) -> BBox:
    return BBox(x0, y0, x1, y1)


def _geom() -> PageGeometry:
    return PageGeometry(page=1, width_pt=612.0, height_pt=792.0, column_count_est=1)


def _ev(bid: str, box: BBox, text: str = "", *, visual: bool = False, role: str = "") -> EvidenceBlock:
    return EvidenceBlock(
        block_id=bid, page=1, bbox=box, text=text, raw_label="image" if visual else "",
        current_role=role, seed_role=role, is_visual=visual,
    )


def _bundle(text_blocks: tuple[EvidenceBlock, ...], visual_blocks: tuple[EvidenceBlock, ...]) -> PageEvidenceBundle:
    return PageEvidenceBundle(page=1, geometry=_geom(), text_blocks=text_blocks, visual_blocks=visual_blocks)


def _rows(*blocks: EvidenceBlock) -> list[dict[str, object]]:
    return [
        {
            "block_id": b.block_id,
            "page": 1,
            "bbox": [b.bbox.x0, b.bbox.y0, b.bbox.x1, b.bbox.y1],
            "text": b.text,
            "role": b.current_role,
        }
        for b in blocks
    ]


def _asset(bid: str, box: BBox, *, table_html: bool = False) -> AssetProposal:
    return AssetProposal(
        proposal_id=f"asset:{bid}", page=1, bbox=box, source_block_ids=(bid,),
        has_table_html=table_html,
        raw_label="table" if table_html else "image",
    )


def _cluster(cid: str, box: BBox, asset: AssetProposal, *, kind: str = "figure") -> ObjectCluster:
    profile = ObjectProfile(
        semantic_kind=kind,  # type: ignore[arg-type]
        representation="html_table" if asset.has_table_html else "raster",
    )
    return ObjectCluster(
        cluster_id=cid, page=1, bbox=box, assets=(asset,), profile=profile,
        float_region_ids=("fr1",), grouping_reasons=("test_group",),
    )


def _caption(
    cid: str, bid: str, box: BBox, text: str, *,
    ref: CaptionRef | None = None, slot_hint: str = "primary_caption", formal: bool = False,
) -> CaptionUnit:
    return CaptionUnit(
        caption_id=cid, page=1, bbox=box, source_block_ids=(bid,), text=text,
        caption_ref=ref, slot_hint=slot_hint, is_formal=formal, style_consistency=0.8,  # type: ignore[arg-type]
    )


def _prior() -> DocumentNumberingPrior:
    return DocumentNumberingPrior(
        expected_numbers_by_kind_ns={}, continuation_links={}, caption_prior_deltas={}
    )


def test_min_cost_flow_exact_optimum() -> None:
    edges = [(0, 2, 1, -5.0), (0, 3, 1, -1.0), (2, 1, 1, 0.0), (3, 1, 1, 0.0)]
    used1 = _solve_min_cost_flow(4, edges, 0, 1, 1)
    assert (0, 2, 1, -5.0) in used1
    used2 = _solve_min_cost_flow(4, edges, 0, 1, 2)
    assert (0, 2, 1, -5.0) in used2 and (0, 3, 1, -1.0) in used2


def test_typed_slots_top_and_bottom_captions_same_figure() -> None:
    # SP8GYE3L pattern: "Figure 5" above, "Graph showing..." below.
    fig_box = _bbox(0.10, 0.30, 0.90, 0.60)
    cap_top = _ev("cap_top", _bbox(0.10, 0.24, 0.90, 0.28), "Figure 5. Survival curves.", role="figure_caption")
    cap_bot = _ev("cap_bot", _bbox(0.10, 0.62, 0.90, 0.70), "Graph showing survival by treatment group.", role="figure_caption")
    bundle = _bundle((cap_top, cap_bot), (_ev("v1", fig_box, visual=True),))
    cluster = _cluster("clu_fig", fig_box, _asset("v1", fig_box))
    captions = (
        _caption("cap_top", "cap_top", cap_top.bbox, cap_top.text,
                 ref=CaptionRef(kind="figure", number=5), formal=True),
        _caption("cap_bot", "cap_bot", cap_bot.bbox, cap_bot.text,
                 slot_hint="secondary_description"),
    )
    assigned, unmatched = assign_page_captions(
        bundle, (cluster,), captions, _prior(), _rows(cap_top, cap_bot)
    )
    assert unmatched == []
    pairs = assigned["clu_fig"]
    assert {cap.caption_id for cap, _ in pairs} == {"cap_top", "cap_bot"}
    slots = {cap.caption_id: score.slot for cap, score in pairs}
    assert slots["cap_top"] == "primary_caption"
    assert slots["cap_bot"] == "secondary_description"
    assert all(score.probability > 0.35 for _, score in pairs)


def test_single_table_figure_matches_when_uncontested() -> None:
    # BVMXNWF6 pattern: FIGURE 3 on a table_html cluster, no Table caption.
    tbl_box = _bbox(0.10, 0.30, 0.90, 0.60)
    cap_ev = _ev("cap_f3", _bbox(0.10, 0.24, 0.90, 0.28), "FIGURE 3. Forest plot.", role="figure_caption")
    bundle = _bundle((cap_ev,), (_ev("t1", tbl_box, visual=True),))
    cluster = _cluster("clu_tbl", tbl_box, _asset("t1", tbl_box, table_html=True), kind="table")
    caption = _caption(
        "cap_f3", "cap_f3", cap_ev.bbox, cap_ev.text,
        ref=CaptionRef(kind="figure", number=3), formal=True,
    )
    assigned, unmatched = assign_page_captions(bundle, (cluster,), (caption,), _prior(), _rows(cap_ev))
    assert unmatched == []
    assert assigned["clu_tbl"][0][0].caption_id == "cap_f3"
    assert assigned["clu_tbl"][0][1].factors["semantic_adj"] == -0.12


def test_table_caption_wins_over_figure_on_table_cluster() -> None:
    tbl_box = _bbox(0.10, 0.30, 0.90, 0.60)
    cap_t = _ev("cap_t2", _bbox(0.10, 0.24, 0.90, 0.28), "Table 2. Baseline characteristics.", role="table_caption")
    cap_f = _ev("cap_f2", _bbox(0.10, 0.62, 0.90, 0.66), "Figure 2. Forest plot.", role="figure_caption")
    bundle = _bundle((cap_t, cap_f), (_ev("t1", tbl_box, visual=True),))
    cluster = _cluster("clu_tbl", tbl_box, _asset("t1", tbl_box, table_html=True), kind="table")
    captions = (
        _caption("cap_t2", "cap_t2", cap_t.bbox, cap_t.text,
                 ref=CaptionRef(kind="table", number=2), formal=True),
        _caption("cap_f2", "cap_f2", cap_f.bbox, cap_f.text,
                 ref=CaptionRef(kind="figure", number=2), formal=True),
    )
    assigned, unmatched = assign_page_captions(
        bundle, (cluster,), captions, _prior(), _rows(cap_t, cap_f)
    )
    assert [cap.caption_id for cap, _ in assigned["clu_tbl"]] == ["cap_t2"]
    assert [c.caption_id for c in unmatched] == ["cap_f2"]


def _child_setup():
    fig_box = _bbox(0.08, 0.15, 0.48, 0.45)
    tbl_box = _bbox(0.55, 0.15, 0.95, 0.45)
    legend = _ev("legend1", _bbox(0.08, 0.46, 0.40, 0.49), "◇ Other interventions", role="figure_title")
    inner = _ev("inner1", _bbox(0.15, 0.25, 0.30, 0.29), "Group A", role="figure_inner_text")
    abbrev = _ev("abbr1", _bbox(0.55, 0.46, 0.90, 0.49), "GAG = glycosaminoglycan", role="footnote")
    note = _ev("note1", _bbox(0.55, 0.50, 0.80, 0.53), "*p < 0.05", role="footnote")
    cap_ev = _ev("cap1", _bbox(0.08, 0.10, 0.48, 0.14), "Figure 1. Trial flow.", role="figure_caption")
    bundle = _bundle(
        (legend, inner, abbrev, note, cap_ev),
        (_ev("v_fig", fig_box, visual=True), _ev("v_tbl", tbl_box, visual=True)),
    )
    fig_cluster = _cluster("clu_fig", fig_box, _asset("v_fig", fig_box))
    tbl_cluster = _cluster("clu_tbl", tbl_box, _asset("v_tbl", tbl_box, table_html=True), kind="table")
    candidates = (
        TextCandidate(block_id="legend1", page=1, bbox=legend.bbox, text=legend.text, candidate_role="figure_title"),
        TextCandidate(block_id="inner1", page=1, bbox=inner.bbox, text=inner.text, candidate_role="figure_inner_text"),
        TextCandidate(block_id="abbr1", page=1, bbox=abbrev.bbox, text=abbrev.text, candidate_role="footnote"),
        TextCandidate(block_id="note1", page=1, bbox=note.bbox, text=note.text, candidate_role="footnote"),
        # Same block as an assigned caption: must be excluded from child text.
        TextCandidate(block_id="cap1", page=1, bbox=cap_ev.bbox, text=cap_ev.text, candidate_role="figure_caption"),
    )
    caption = _caption(
        "cap1", "cap1", cap_ev.bbox, cap_ev.text,
        ref=CaptionRef(kind="figure", number=1), formal=True,
    )
    assigned = {"clu_fig": [(caption, _score("cap1", "clu_fig"))]}
    return bundle, (fig_cluster, tbl_cluster), candidates, assigned, _rows(legend, inner, abbrev, note, cap_ev)


def _score(caption_id: str, cluster_id: str):  # helper for synthetic assigned pairs
    from paperforge_ocr.voe.schema import CaptionEdgeScore

    return CaptionEdgeScore(caption_id=caption_id, cluster_id=cluster_id, slot="primary_caption", probability=0.9)


def test_child_text_assignment_kinds_and_single_owner() -> None:
    bundle, clusters, candidates, assigned, rows = _child_setup()
    out = assign_child_texts(bundle, clusters, assigned, candidates, rows)
    by_block = {
        ref.block_id: (cid, ref.attachment_kind)
        for cid, refs in out.items()
        for ref in refs
    }
    assert by_block["inner1"] == ("clu_fig", "inner_text")
    assert by_block["legend1"] == ("clu_fig", "legend_key")
    assert by_block["abbr1"] == ("clu_tbl", "abbreviation")
    assert by_block["note1"] == ("clu_tbl", "table_note")
    assert "cap1" not in by_block  # already an assigned caption: excluded
    all_ids = [ref.block_id for refs in out.values() for ref in refs]
    assert len(all_ids) == len(set(all_ids))  # <= 1 owner per OCR block


def test_unmatched_caption_preserved_and_owned_as_such() -> None:
    fig_box = _bbox(0.55, 0.60, 0.95, 0.90)
    far = _ev("cap_far", _bbox(0.05, 0.05, 0.20, 0.10), "Figure 99. Distant heading.", role="figure_caption")
    bundle = _bundle((far,), (_ev("v1", fig_box, visual=True),))
    cluster = _cluster("clu_fig", fig_box, _asset("v1", fig_box))
    caption = _caption(
        "cap_far", "cap_far", far.bbox, far.text,
        ref=CaptionRef(kind="figure", number=99), formal=True,
    )
    assigned, unmatched = assign_page_captions(bundle, (cluster,), (caption,), _prior(), _rows(far))
    assert assigned == {}
    assert [c.caption_id for c in unmatched] == ["cap_far"]
    graph = build_visual_object_graph(
        doc_id="doc1", bundles={1: bundle}, clusters=(cluster,),
        assigned_captions=assigned, unmatched_captions=tuple(unmatched),
    )
    records = [r for r in graph.unmatched_records if r.record_kind == "unmatched_caption"]
    assert len(records) == 1
    assert records[0].preserve_in_render is True
    assert records[0].ocr_block_ids == ("cap_far",)
    entry = graph.block_ownership[(1, "cap_far")]
    assert entry.terminal_state == "unmatched_caption_preserved"
    assert entry.owner_object_id is None


def test_commit_and_legacy_serializer_deterministic() -> None:
    bundle, clusters, candidates, assigned, rows = _child_setup()
    fig_cluster, tbl_cluster = clusters
    # Give the table a winning Table 1 caption as well.
    tbl_cap_box = _bbox(0.55, 0.48, 0.95, 0.52)
    tbl_cap_ev = _ev("tblcap1", tbl_cap_box, "Table 1. Baseline.", role="table_caption")
    tbl_caption = _caption(
        "tblcap1", "tblcap1", tbl_cap_box, "Table 1. Baseline.",
        ref=CaptionRef(kind="table", number=1), formal=True,
    )
    assigned = {
        "clu_fig": list(assigned["clu_fig"]),
        "clu_tbl": [(tbl_caption, _score("tblcap1", "clu_tbl"))],
    }
    child = assign_child_texts(bundle, clusters, assigned, candidates, rows)
    bundle2 = _bundle(
        (*bundle.text_blocks, tbl_cap_ev), bundle.visual_blocks
    )
    rows2 = [*rows, *_rows(tbl_cap_ev)]
    graph = build_visual_object_graph(
        doc_id="doc1", bundles={1: bundle2}, clusters=clusters,
        assigned_captions=assigned, unmatched_captions=(),
        child_texts=child, text_candidates=candidates,
    )
    # Single-truth ownership: keys are (page, OCR block_id) only, never PDF ids.
    assert graph.block_ownership[(1, "v_fig")].owner_object_id == "vo_clu_fig"
    assert graph.block_ownership[(1, "cap1")].owner_slot == "primary_caption"
    assert graph.block_ownership[(1, "abbr1")].owner_object_id == "vo_clu_tbl"
    assert all(bid not in ("fr1",) for _p, bid in graph.block_ownership)
    for obj in graph.objects:
        assert obj.provenance.float_region_ids == ("fr1",)

    fig_inv, tbl_inv = serialize_graph_to_legacy_inventories(graph, rows2)
    assert fig_inv["ownership_conflicts_count"] == 0
    assert tbl_inv["ownership_conflicts_count"] == 0
    assert len(fig_inv["matched_figures"]) == 1
    fig = fig_inv["matched_figures"][0]
    assert fig["figure_number"] == 1
    assert fig["figure_namespace"] == "main"
    assert fig["legend_block_id"] == "cap1"
    assert fig["legend_block_ids"] == ["cap1"]
    assert fig["asset_block_ids"] == ["v_fig"]
    assert fig["matched_assets"][0]["block_id"] == "v_fig"
    assert "inner1" in fig["associated_text_block_ids"]
    assert fig["text"]
    assert len(tbl_inv["tables"]) == 1
    tbl = tbl_inv["tables"][0]
    assert tbl["status"] == "matched"
    assert tbl["table_id"] == "table_001"
    assert tbl["table_number"] == 1
    assert tbl["caption_block_id"] == "tblcap1"
    assert tbl["asset_block_id"] == "v_tbl"
    assert tbl["asset_block_ids"] == ["v_tbl"]
    assert tbl["segments"] and tbl["segments"][0]["asset_block_id"] == "v_tbl"
    assert "abbr1" in tbl["note_block_ids"]

    # Deterministic replay: rebuilding + reserializing yields identical dicts.
    graph2 = build_visual_object_graph(
        doc_id="doc1", bundles={1: bundle2}, clusters=clusters,
        assigned_captions=assigned, unmatched_captions=(),
        child_texts=child, text_candidates=candidates,
    )
    fig_inv2, tbl_inv2 = serialize_graph_to_legacy_inventories(graph2, rows2)
    assert fig_inv2 == fig_inv
    assert tbl_inv2 == tbl_inv
    assert [o.object_id for o in graph2.objects] == [o.object_id for o in graph.objects]


def test_engine_empty_document_smoke() -> None:
    result = run_voe_association([], doc_id="empty")
    assert result.figure_inventory["matched_figures"] == []
    assert result.table_inventory["tables"] == []
    assert result.ownership_conflicts_count == 0
