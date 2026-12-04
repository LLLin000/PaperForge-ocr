"""Phase 3 Pairing Gate tests: OwnershipLedger, bipartite solver, clustering, completeness."""

from __future__ import annotations

from paperforge_ocr.association.pairing import (
    ClaimProposal,
    OwnershipLedger,
    PairingState,
    PassReport,
    ResourceRef,
    plan_cross_page_completeness_matches,
    run_pairing_passes,
    solve_correlation_clustering,
    solve_optimal_bipartite_assignment,
)
from paperforge_ocr.ir import OwnershipLedgerSnapshot


def test_ownership_ledger_claims_reservations_and_ir_snapshot() -> None:
    ledger = OwnershipLedger()
    fig1 = ResourceRef(kind="legend", page=1, block_id="cap1", figure_no=1)
    fig2 = ResourceRef(kind="legend", page=1, block_id="cap2", figure_no=2)
    a1 = ResourceRef(kind="asset", page=1, block_id="img1")
    a2 = ResourceRef(kind="asset", page=1, block_id="img2")
    t1 = ResourceRef(kind="text", page=1, block_id="lbl1")

    assert ledger.try_claim_assets([a1], owner=fig1, reason="same_page") is None
    assert ledger.owner_of_asset(page=1, block_id="img1") == fig1
    assert ledger.conflict_count == 0

    # Conflicting claim is rejected and logged
    conflict = ledger.try_claim_assets([a1, a2], owner=fig2, reason="overlap")
    assert conflict is not None
    assert conflict.resource == a1
    assert conflict.current_owner == fig1
    assert conflict.attempted_owner == fig2
    assert ledger.conflict_count == 1
    # Atomicity: a2 must NOT be claimed when a1 conflicted
    assert ledger.owner_of_asset(page=1, block_id="img2") is None

    # Group reservation lifecycle
    grp = ResourceRef(kind="group", page=2, block_id=None, group_id="g2_0")
    assert ledger.can_claim_group(grp)
    ledger.reserve_group(grp, reason="cross_page_reservation")
    assert not ledger.can_claim_group(grp)
    assert ledger.is_group_reserved(page=2, group_id="g2_0")
    ledger.release_group_reservation(grp, reason="settled")
    assert ledger.can_claim_group(grp)

    ledger.journal_text_attachment([t1], owner=fig1, reason="inner_text")
    assert ledger.text_attachments_for(fig1) == [t1]

    snap = ledger.to_ir_snapshot()
    assert isinstance(snap, OwnershipLedgerSnapshot)
    assert snap.conflict_count == 1
    assert snap.asset_owners["1:img1"] == "legend:1:cap1"
    assert snap.text_attachments["1:cap1"] == ("1:lbl1",)


def test_bipartite_solver_and_correlation_clustering() -> None:
    # Optimal assignment avoids greedy trap: (0,0)=0.9, (0,1)=0.8, (1,0)=0.85, (1,1)=0.1 -> (0->1, 1->0) = 1.65 > 0.9+0.1
    scores = {
        (0, 0): 0.90,
        (0, 1): 0.80,
        (1, 0): 0.85,
        (1, 1): 0.10,
    }
    res = solve_optimal_bipartite_assignment(2, 2, scores, min_weight=0.5)
    assert {(i, j) for i, j, _ in res} == {(0, 1), (1, 0)}
    assert sum(w for _, _, w in res) > 1.6

    # Low-weight edge below min_weight is excluded
    res_strict = solve_optimal_bipartite_assignment(2, 2, scores, min_weight=0.86)
    assert [(i, j) for i, j, _ in res_strict] == [(0, 0)]

    # Correlation clustering merges high-affinity items and respects hard_cuts
    clusters = solve_correlation_clustering(
        3,
        {(0, 1): 0.95, (1, 2): 0.90, (0, 2): 0.10},
        hard_cuts={(1, 2), (0, 2)},
    )
    assert clusters == [[0, 1], [2]]


def test_completeness_planner_and_pass_framework() -> None:
    matched = [{"figure_number": 1, "figure_namespace": "main"}]
    unmatched_legs = [{"block_id": "cap2", "page": 2, "text": "Figure 2. Cross-page figure."}]
    unmatched_asts = [{"block_id": "ast2", "page": 3, "raw_label": "image", "bbox": [100, 100, 900, 700]}]

    plans = plan_cross_page_completeness_matches(
        matched,
        unmatched_legs,
        unmatched_asts,
        extract_figure_number=lambda t: 2 if "2" in t else 1,
        extract_figure_key=lambda t: ("main", 2) if "2" in t else ("main", 1),
    )
    assert len(plans) == 1
    assert plans[0][0]["block_id"] == "cap2"
    assert [a["block_id"] for a in plans[0][1]] == ["ast2"]

    class _DummyPass:
        name = "dummy_pass"

        def run(self, state: PairingState) -> PassReport:
            rep = PassReport(pass_name=self.name)
            prop = ClaimProposal(
                pass_name=self.name,
                figure_no=1,
                claim_type="match",
                legends=[],
                assets=[],
                groups=[],
                confidence=0.9,
                evidence_rank=1,
                reason="dummy",
            )
            rep.accepted.append(prop)
            return rep

    state = PairingState(corpus=None, candidate_index=None, ledger=OwnershipLedger())
    reports = run_pairing_passes(state, [_DummyPass])
    assert len(reports) == 1
    assert reports[0].pass_name == "dummy_pass"
    assert len(reports[0].accepted) == 1
