"""Domain-neutral pairing state, ledger, optimization solvers, and pass runner."""

from paperforge_ocr.association.pairing.framework import run_pairing_passes
from paperforge_ocr.association.pairing.solver import (
    plan_cross_page_completeness_matches,
    solve_correlation_clustering,
    solve_optimal_bipartite_assignment,
)
from paperforge_ocr.association.pairing.state import (
    FigurePipelineState,
    OwnershipLedger,
    PairingState,
    PipelineState,
)
from paperforge_ocr.association.pairing.types import (
    ClaimProposal,
    OwnershipConflict,
    PassReport,
    ResourceRef,
)

__all__ = [
    "ClaimProposal",
    "FigurePipelineState",
    "OwnershipConflict",
    "OwnershipLedger",
    "PairingState",
    "PassReport",
    "PipelineState",
    "ResourceRef",
    "plan_cross_page_completeness_matches",
    "run_pairing_passes",
    "solve_correlation_clustering",
    "solve_optimal_bipartite_assignment",
]
