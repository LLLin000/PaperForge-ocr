from __future__ import annotations

from typing import Any

from paperforge_ocr.association.pairing.state import OwnershipLedger, PairingState
from paperforge_ocr.association.stage import run_association_stage
from paperforge_ocr.association.tables.domain import TableCandidateIndex, TableCorpus
from paperforge_ocr.association.tables.inventory import build_table_inventory
from paperforge_ocr.association.tables.passes import TableWeakCaptionRecoveryPass


def _blk(
    block_id: str,
    page: int,
    *,
    role: str,
    raw_label: str,
    bbox: list[float],
    text: str = "",
    **extra: Any,
) -> dict[str, Any]:
    return {
        "block_id": block_id,
        "page": page,
        "page_width": 1200.0,
        "page_height": 1600.0,
        "role": role,
        "raw_label": raw_label,
        "bbox": bbox,
        "text": text,
        **extra,
    }


def _table_asset(block_id: str, bbox: list[float]) -> dict[str, Any]:
    return _blk(
        block_id,
        1,
        role="table_html",
        raw_label="table",
        bbox=bbox,
        text="<table><tr><td>x</td></tr></table>",
    )


def _fig_owned_ids(figures: dict[str, Any]) -> set[str]:
    owned: set[str] = set()
    for fig in figures.get("matched_figures", []):
        owned.update(str(a.get("block_id", "")) for a in (fig.get("matched_assets") or []))
        owned.update(str(b) for b in (fig.get("asset_block_ids") or []))
    return owned


def _table_owned_ids(tables: dict[str, Any]) -> set[str]:
    owned: set[str] = set()
    for tbl in tables.get("tables", []):
        if not tbl.get("has_asset"):
            continue
        if tbl.get("asset_block_id"):
            owned.add(str(tbl["asset_block_id"]))
        owned.update(
            str(seg.get("asset_block_id", ""))
            for seg in (tbl.get("segments") or [])
            if isinstance(seg, dict) and seg.get("asset_block_id")
        )
    return owned


def test_a_split_table_caption_sub_block_merged_into_parent() -> None:
    def blocks() -> list[dict[str, Any]]:
        return [
            _blk(
                "5",
                1,
                role="table_caption",
                raw_label="figure_title",
                bbox=[100.0, 100.0, 1100.0, 130.0],
                text="Table 3",
            ),
            _blk(
                "6",
                1,
                role="table_caption_candidate",
                raw_label="figure_title",
                bbox=[100.0, 135.0, 1100.0, 175.0],
                text="The electrical properties of the samples under illumination.",
            ),
            _table_asset("7", [100.0, 190.0, 1100.0, 500.0]),
        ]

    direct_blocks = blocks()
    corpus = TableCorpus.from_blocks(direct_blocks)
    index = TableCandidateIndex.from_corpus(corpus)
    state = PairingState(corpus=corpus, candidate_index=index, ledger=OwnershipLedger())
    TableWeakCaptionRecoveryPass().run(state)
    by_id = {r["caption_block_id"]: r for r in index.caption_records}
    assert by_id["6"]["status"] == "merged_into_parent"
    assert by_id["6"]["merged_into_caption_block_id"] == "5"
    assert "electrical properties" in by_id["5"]["caption_text"]

    inv = build_table_inventory(blocks())
    matched = [t for t in inv["tables"] if t.get("has_asset")]
    assert len(matched) == 1
    assert matched[0]["caption_block_id"] == "5"
    assert matched[0]["asset_block_id"] == "7"
    assert matched[0]["table_id"] == "table_003"
    assert not [t for t in inv["tables"] if str(t.get("caption_block_id")) == "6"]
    assert "6" not in {str(c.get("block_id", "")) for c in inv["unmatched_captions"]}


def test_b_figure_wrapping_table_forest_plot() -> None:
    blocks = [
        _blk(
            "4",
            1,
            role="table_caption_candidate",
            raw_label="figure_title",
            bbox=[100.0, 60.0, 550.0, 90.0],
            text="Subgroup",
        ),
        _table_asset("2", [100.0, 100.0, 550.0, 500.0]),
        _blk(
            "3",
            1,
            role="media_asset",
            raw_label="chart",
            bbox=[570.0, 100.0, 1100.0, 500.0],
        ),
        _blk(
            "1",
            1,
            role="figure_caption_candidate",
            raw_label="figure_title",
            bbox=[100.0, 520.0, 1100.0, 560.0],
            text="FIGURE 10: Forest plots of treatment effects.",
        ),
    ]
    res = run_association_stage(blocks)
    figs = [f for f in res.figures.get("matched_figures", []) if f.get("figure_id") == "figure_010"]
    assert len(figs) == 1
    fig = figs[0]
    assert fig.get("embedded_table_block_ids") == ["2"]
    assert "2" in {str(a.get("block_id")) for a in (fig.get("matched_assets") or [])}
    assert "2" in [str(b) for b in (fig.get("asset_block_ids") or [])]
    assert fig.get("cluster_bbox") == [100.0, 100.0, 1100.0, 500.0]

    spurious = [t for t in res.tables["tables"] if str(t.get("caption_block_id")) == "4"]
    assert len(spurious) == 1
    assert spurious[0].get("has_asset") is False
    assert spurious[0].get("match_status") == "absorbed_into_figure"
    assert spurious[0].get("absorbed_by_figure_id") == "figure_010"
    assert spurious[0].get("segments") == []
    assert not spurious[0].get("asset_block_id")
    assert not (_fig_owned_ids(res.figures) & _table_owned_ids(res.tables))
    assert not res.figures.get("ownership_conflicts")


def test_c_table_wrapping_figure() -> None:
    blocks = [
        _blk(
            "1",
            1,
            role="table_caption",
            raw_label="figure_title",
            bbox=[100.0, 100.0, 600.0, 130.0],
            text="Table 1. Results",
        ),
        _table_asset("2", [100.0, 150.0, 550.0, 500.0]),
        _blk(
            "3",
            1,
            role="media_asset",
            raw_label="chart",
            bbox=[570.0, 150.0, 1100.0, 500.0],
        ),
    ]
    res = run_association_stage(blocks)
    tables = [t for t in res.tables["tables"] if t.get("table_id") == "table_001"]
    assert len(tables) == 1
    tbl = tables[0]
    assert tbl.get("has_asset") is True
    segs = [s for s in (tbl.get("segments") or []) if str(s.get("asset_block_id")) == "3"]
    assert len(segs) == 1
    assert segs[0].get("segment_kind") == "embedded_visual"
    assert "3" in [str(c) for c in (tbl.get("consumed_block_ids") or [])]
    assert "3" not in {str(a.get("block_id", "")) for a in res.figures.get("unmatched_assets", [])}
    assert not (_fig_owned_ids(res.figures) & _table_owned_ids(res.tables))


def test_d_text_formula_framed_figure_recorded_without_suppression() -> None:
    container = [100.0, 100.0, 1100.0, 400.0]
    blocks = [
        _blk(
            "1",
            1,
            role="body_paragraph",
            raw_label="text",
            bbox=[120.0, 120.0, 1080.0, 200.0],
            text="Sample size text inside the framed panel.",
            _in_visual_container=True,
            _container_bbox=list(container),
            render_default=True,
        ),
        _blk(
            "2",
            1,
            role="display_formula",
            raw_label="formula",
            bbox=[120.0, 220.0, 1080.0, 300.0],
            text="n = 120 per group",
            _in_visual_container=True,
            _container_bbox=list(container),
            render_default=True,
        ),
        _blk(
            "3",
            1,
            role="body_paragraph",
            raw_label="text",
            bbox=[120.0, 320.0, 1080.0, 380.0],
            text="More framed explanatory text.",
            _in_visual_container=True,
            _container_bbox=list(container),
            render_default=True,
        ),
        _blk(
            "4",
            1,
            role="figure_caption_candidate",
            raw_label="figure_title",
            bbox=[100.0, 420.0, 1100.0, 460.0],
            text="Fig 1 Sample size flow diagram.",
        ),
    ]
    res = run_association_stage(blocks)
    entries = res.figures.get("text_box_figures") or []
    assert len(entries) == 1
    entry = entries[0]
    assert entry["figure_number"] == 1
    assert entry["page"] == 1
    assert entry["legend_block_id"] == "4"
    assert entry["container_bbox"] == container
    assert entry["member_block_ids"] == ["1", "2", "3"]
    by_id = {b["block_id"]: b for b in blocks}
    for bid in ("1", "2", "3"):
        assert by_id[bid].get("render_default") is True
