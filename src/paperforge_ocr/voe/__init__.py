"""Unified Visual Object Engine (VOE) — Frozen Data & Interface Contracts.

RFC reference: ``docs/VOE_ARCHITECTURE_RFC.md`` (Frozen v1.0).

This package defines the immutable four-layer contracts (Evidence -> Proposal ->
Association -> VisualObject Graph) and Phase 2 unified evidence/proposal/caption
engines without mutating legacy association pools or ownership ledgers.
"""

from paperforge_ocr.voe.captions import (
    CaptionStyleProfile,
    assemble_page_captions,
    build_caption_style_profile,
    parse_caption_ref,
    score_style_consistency,
)
from paperforge_ocr.voe.proposals import build_asset_proposals, build_text_candidates
from paperforge_ocr.voe.provider import PipelineEvidenceProvider, build_evidence_bundle
from paperforge_ocr.voe.schema import (
    AssetProposal,
    AssetRef,
    BlockOwnershipEntry,
    BlockTerminalState,
    CaptionEdgeScore,
    CaptionRef,
    CaptionSlotKind,
    CaptionUnit,
    ChildTextEdgeScore,
    ChildTextRef,
    ColumnContext,
    CompositionKind,
    EvidenceBlock,
    EvidenceBundle,
    EvidenceProvider,
    FloatRegionProposal,
    ObjectProfile,
    ObjectProvenance,
    ObjectRoleKind,
    ObjectStatus,
    PageEvidenceBundle,
    PageGeometry,
    PairEdgeScore,
    PdfImageObj,
    PdfPathObj,
    RepresentationKind,
    SemanticKind,
    TextCandidate,
    UnmatchedTerminalRecord,
    VisualObject,
    VisualObjectGraph,
)

__all__ = [
    "AssetProposal",
    "AssetRef",
    "BlockOwnershipEntry",
    "BlockTerminalState",
    "CaptionEdgeScore",
    "CaptionRef",
    "CaptionSlotKind",
    "CaptionUnit",
    "ChildTextEdgeScore",
    "ChildTextRef",
    "ColumnContext",
    "CompositionKind",
    "EvidenceBlock",
    "EvidenceBundle",
    "EvidenceProvider",
    "FloatRegionProposal",
    "ObjectProfile",
    "ObjectProvenance",
    "ObjectRoleKind",
    "ObjectStatus",
    "PageEvidenceBundle",
    "PageGeometry",
    "PairEdgeScore",
    "PdfImageObj",
    "PdfPathObj",
    "RepresentationKind",
    "SemanticKind",
    "TextCandidate",
    "UnmatchedTerminalRecord",
    "VisualObject",
    "VisualObjectGraph",
    "CaptionStyleProfile",
    "PipelineEvidenceProvider",
    "assemble_page_captions",
    "build_asset_proposals",
    "build_caption_style_profile",
    "build_evidence_bundle",
    "build_text_candidates",
    "parse_caption_ref",
    "score_style_consistency",
]
