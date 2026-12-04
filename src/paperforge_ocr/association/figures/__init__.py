"""Figure domain, reader projection, scoring, passes, and inventory assembly."""

from paperforge_ocr.association.figures.domain import FigureCandidateIndex, FigureCorpus
from paperforge_ocr.association.figures.inventory import (
    attach_ownership_conflicts,
    build_figure_inventory,
    resolve_media_asset_conflicts,
    tag_figure_contained_text,
    write_back_figure_roles,
    write_figure_inventory,
)
from paperforge_ocr.association.figures.passes import (
    ClassicSequentialPass,
    CompositeParentPass,
    ContinuationCaptionPass,
    CrossPageCompletenessPass,
    CrossPageReservationPass,
    CrossPageSettlementPass,
    FinalAccountingPass,
    GroupSequentialPass,
    LegendBundlePass,
    LocatorBridgePass,
    PrimarySamePagePass,
    SidecarPass,
    UnresolvedClusterConsolidation,
)
from paperforge_ocr.association.figures.reader import ReaderCoverage, synthesize_reader_figures
from paperforge_ocr.association.figures.scoring import (
    score_figure_caption,
    score_figure_match,
)

__all__ = [
    "ClassicSequentialPass",
    "CompositeParentPass",
    "ContinuationCaptionPass",
    "CrossPageCompletenessPass",
    "CrossPageReservationPass",
    "CrossPageSettlementPass",
    "FigureCandidateIndex",
    "FigureCorpus",
    "FinalAccountingPass",
    "GroupSequentialPass",
    "LegendBundlePass",
    "LocatorBridgePass",
    "PrimarySamePagePass",
    "ReaderCoverage",
    "SidecarPass",
    "UnresolvedClusterConsolidation",
    "attach_ownership_conflicts",
    "build_figure_inventory",
    "resolve_media_asset_conflicts",
    "score_figure_caption",
    "score_figure_match",
    "synthesize_reader_figures",
    "tag_figure_contained_text",
    "write_back_figure_roles",
    "write_figure_inventory",
]
