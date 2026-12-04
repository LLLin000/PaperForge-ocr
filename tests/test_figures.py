"""Phase 3 Figures Gate tests: Bug Fix #1, Bug Fix #2, and 6 ocr_vnext_real_papers snapshots."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from fixture_paths import get_reference_fixtures_dir
from paperforge_ocr.association import (
    OwnershipLedger,
    PairingState,
    ResourceRef,
    build_figure_inventory,
)
from paperforge_ocr.association.figures.domain import FigureCandidateIndex, FigureCorpus
from paperforge_ocr.association.figures.passes import (
    ClassicSequentialPass,
    GroupSequentialPass,
    LegendBundlePass,
)
from paperforge_ocr.association.stage import run_association_stage

VNEXT_PAPERS = ("24YKLTHQ", "28JLIHLS", "2HEUD5P9", "37LK5T97", "DWQQK2YB", "YGH7VEX6")


def test_bugfix1_completeness_runs_before_final_accounting_and_claims_ledger() -> None:
    """Bug Fix #1: CrossPageCompletenessPass + identity finalization run BEFORE FinalAccountingPass."""

    class _StubHybridArbiter:
        mode = "hybrid"

        def get_blueprint(self) -> None:
            return None

        def record_shadow_event(self, event: dict[str, Any]) -> None:
            pass

        def score_same_figure_batch(self, *_args: Any, **_kwargs: Any) -> None:
            return None

        def score_caption_match_batch(self, *_args: Any, **_kwargs: Any) -> None:
            return None

    # Fig 1 is matched on page 1; Fig 2 has an unmatched caption on page 1 and lone asset far on page 4
    blocks = [
        {
            "block_id": "p1_a1",
            "page": 1,
            "page_width": 1200.0,
            "page_height": 1600.0,
            "raw_label": "image",
            "role": "figure_asset",
            "bbox": [100.0, 100.0, 1100.0, 500.0],
            "text": "",
        },
        {
            "block_id": "p1_c1",
            "page": 1,
            "page_width": 1200.0,
            "page_height": 1600.0,
            "raw_label": "figure_title",
            "role": "figure_caption_candidate",
            "bbox": [100.0, 520.0, 1100.0, 580.0],
            "text": "Figure 1. Primary experimental setup.",
        },
        {
            "block_id": "p2_c2",
            "page": 2,
            "page_width": 1200.0,
            "page_height": 1600.0,
            "raw_label": "figure_title",
            "role": "figure_caption_candidate",
            "bbox": [100.0, 220.0, 1100.0, 280.0],
            "text": "Figure 2. Distant cross-page micrograph.",
        },
        {
            "block_id": "p2_txt",
            "page": 2,
            "page_width": 1200.0,
            "page_height": 1600.0,
            "raw_label": "text",
            "role": "body_paragraph",
            "bbox": [100.0, 320.0, 1100.0, 700.0],
            "text": "Intervening body prose describing Figure 2 on page 4.",
        },
        {
            "block_id": "p4_a2",
            "page": 4,
            "page_width": 1200.0,
            "page_height": 1600.0,
            "raw_label": "image",
            "role": "figure_asset",
            "bbox": [100.0, 120.0, 1100.0, 900.0],
            "text": "",
        },
    ]
    inv = build_figure_inventory(blocks, arbiter=_StubHybridArbiter())

    pass_names = [r["pass_name"] for r in inv["pass_reports"]]
    assert pass_names[-1] == "final_accounting"
    assert "cross_page_completeness" in pass_names
    assert pass_names.index("cross_page_completeness") < pass_names.index("final_accounting")

    # Both Fig 1 and Fig 2 are matched and claimed in OwnershipLedger with 0 conflicts
    assert inv["ledger_snapshot"]["conflict_count"] == 0
    assert "4:p4_a2" in inv["ledger_snapshot"]["asset_owners"]
    assert inv["completeness"]["total_numbered_legends"] == 2
    assert inv["completeness"]["accounted_for"] == 2
    assert inv["official_figure_count"] == 2


def test_bugfix2_group_reservations_honored_by_all_downstream_passes() -> None:
    """Bug Fix #2: LegendBundlePass, GroupSequentialPass, ClassicSequentialPass respect can_claim_group."""
    # Page 1: 3 orphan captions (bundle trigger); Page 2: candidate group reserved in ledger!
    blocks = [
        {
            "block_id": "c1",
            "page": 1,
            "page_width": 1200.0,
            "page_height": 1600.0,
            "raw_label": "figure_title",
            "role": "figure_caption_candidate",
            "bbox": [100.0, 200.0, 1100.0, 250.0],
            "text": "Figure 1. First orphan caption.",
        },
        {
            "block_id": "c2",
            "page": 1,
            "page_width": 1200.0,
            "page_height": 1600.0,
            "raw_label": "figure_title",
            "role": "figure_caption_candidate",
            "bbox": [100.0, 300.0, 1100.0, 350.0],
            "text": "Figure 2. Second orphan caption.",
        },
        {
            "block_id": "c3",
            "page": 1,
            "page_width": 1200.0,
            "page_height": 1600.0,
            "raw_label": "figure_title",
            "role": "figure_caption_candidate",
            "bbox": [100.0, 400.0, 1100.0, 450.0],
            "text": "Figure 3. Third orphan caption.",
        },
        {
            "block_id": "p2_img",
            "page": 2,
            "page_width": 1200.0,
            "page_height": 1600.0,
            "raw_label": "image",
            "role": "figure_asset",
            "bbox": [100.0, 120.0, 1100.0, 900.0],
            "text": "",
        },
    ]
    corpus = FigureCorpus.from_blocks(blocks, page_width=1200.0)
    cand_idx = FigureCandidateIndex.from_corpus(corpus)
    assert cand_idx.candidate_groups, "Expected candidate group on page 2"

    ledger = OwnershipLedger()
    for grp in cand_idx.candidate_groups:
        gp = int(grp["page"])
        gid = str(grp["group_id"])
        ledger.reserve_group(ResourceRef(kind="group", page=gp, block_id=None, group_id=gid), reason="test_reserve")

    state = PairingState(corpus=corpus, candidate_index=cand_idx, ledger=ledger)

    for pass_cls in (LegendBundlePass, GroupSequentialPass, ClassicSequentialPass):
        rep = pass_cls().run(state)
        assert not rep.accepted, f"{pass_cls.name} violated reserved group!"
    assert not state.matches
    assert ledger.owner_of_asset(page=2, block_id="p2_img") is None


@pytest.mark.parametrize("paper_key", VNEXT_PAPERS)
def test_association_stage_on_vnext_real_papers(paper_key: str) -> None:
    fixtures = get_reference_fixtures_dir()
    if fixtures is None:
        pytest.skip("reference fixtures directory not available")
    snap_path: Path = fixtures / "ocr_vnext_real_papers" / paper_key / "blocks.structured.jsonl"
    if not snap_path.is_file():
        pytest.skip(f"{paper_key} vnext snapshot not available")

    blocks = [
        json.loads(line)
        for line in snap_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    res = run_association_stage(blocks)
    # Zero double-ownership across final matched figures and cross-type table/figure inventories
    seen_assets: dict[tuple[int, str], str] = {}
    for fig in res.figures["matched_figures"]:
        for ast in fig.get("matched_assets") or []:
            key = (int(ast.get("page") or fig.get("page") or 0), str(ast.get("block_id", "")))
            assert key not in seen_assets or seen_assets[key] == fig.get("figure_id"), (
                f"{paper_key}: duplicate asset ownership on {key}"
            )
            seen_assets[key] = str(fig.get("figure_id", ""))
    assert res.tables["ledger_snapshot"]["conflict_count"] == 0
    assert not res.figures.get("ownership_conflicts"), (
        f"{paper_key} cross-type conflicts: {res.figures.get('ownership_conflicts')}"
    )
    assert res.figures["pass_reports"][-1]["pass_name"] == "final_accounting"
    assert isinstance(res.reader_payload.get("reader_figures"), list)
    assert res.reader_payload["reader_coverage"]["gap_count"] == 0
