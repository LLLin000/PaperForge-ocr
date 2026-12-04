"""Active vnext figure association passes."""

from paperforge_ocr.association.figures.passes.accounting import (
    CrossPageCompletenessPass,
    FinalAccountingPass,
)
from paperforge_ocr.association.figures.passes.bundle import LegendBundlePass
from paperforge_ocr.association.figures.passes.classic_seq import (
    ClassicSequentialPass,
    UnresolvedClusterConsolidation,
)
from paperforge_ocr.association.figures.passes.composite import CompositeParentPass
from paperforge_ocr.association.figures.passes.group_seq import GroupSequentialPass
from paperforge_ocr.association.figures.passes.locator import LocatorBridgePass
from paperforge_ocr.association.figures.passes.primary import (
    ContinuationCaptionPass,
    CrossPageReservationPass,
    CrossPageSettlementPass,
    PrimarySamePagePass,
)
from paperforge_ocr.association.figures.passes.sidecar import SidecarPass

__all__ = [
    "ClassicSequentialPass",
    "CompositeParentPass",
    "ContinuationCaptionPass",
    "CrossPageCompletenessPass",
    "CrossPageReservationPass",
    "CrossPageSettlementPass",
    "FinalAccountingPass",
    "GroupSequentialPass",
    "LegendBundlePass",
    "LocatorBridgePass",
    "PrimarySamePagePass",
    "SidecarPass",
    "UnresolvedClusterConsolidation",
]
