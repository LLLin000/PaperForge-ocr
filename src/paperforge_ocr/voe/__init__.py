"""Unified Visual Object Engine (VOE) — Frozen Data & Interface Contracts.

RFC reference: ``docs/VOE_ARCHITECTURE_RFC.md`` (Frozen v1.0).

Exports immutable schema contracts eagerly (cycle-safe for ``pdf/pdfium.py``)
and resolves higher-level VOE modules lazily via ``__getattr__``.
"""

from __future__ import annotations

import importlib
from typing import Any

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

_LAZY_EXPORTS: dict[str, str] = {
    "CaptionStyleProfile": "paperforge_ocr.voe.captions",
    "DocumentNumberingPrior": "paperforge_ocr.voe.doc_prior",
    "ObjectCluster": "paperforge_ocr.voe.grouping",
    "PipelineEvidenceProvider": "paperforge_ocr.voe.provider",
    "VOEAssociationResult": "paperforge_ocr.voe.engine",
    "assemble_page_captions": "paperforge_ocr.voe.captions",
    "assign_child_texts": "paperforge_ocr.voe.assignment",
    "assign_cross_page_captions": "paperforge_ocr.voe.assignment",
    "assign_page_captions": "paperforge_ocr.voe.assignment",
    "build_asset_proposals": "paperforge_ocr.voe.proposals",
    "build_caption_style_profile": "paperforge_ocr.voe.captions",
    "build_evidence_bundle": "paperforge_ocr.voe.provider",
    "build_text_candidates": "paperforge_ocr.voe.proposals",
    "build_visual_object_graph": "paperforge_ocr.voe.commit",
    "compute_document_numbering_prior": "paperforge_ocr.voe.doc_prior",
    "group_page_assets": "paperforge_ocr.voe.grouping",
    "parse_caption_ref": "paperforge_ocr.voe.captions",
    "run_voe_association": "paperforge_ocr.voe.engine",
    "score_asset_pair_edges": "paperforge_ocr.voe.scoring",
    "score_asset_profiles": "paperforge_ocr.voe.scoring",
    "score_style_consistency": "paperforge_ocr.voe.captions",
    "serialize_graph_to_legacy_inventories": "paperforge_ocr.voe.commit",
}


def __getattr__(name: str) -> Any:
    mod_path = _LAZY_EXPORTS.get(name)
    if mod_path is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod = importlib.import_module(mod_path)
    return getattr(mod, name)


__all__ = [
    "AssetProposal",
    "AssetRef",
    "BlockOwnershipEntry",
    "BlockTerminalState",
    "CaptionEdgeScore",
    "CaptionRef",
    "CaptionSlotKind",
    "CaptionStyleProfile",
    "CaptionUnit",
    "ChildTextEdgeScore",
    "ChildTextRef",
    "ColumnContext",
    "CompositionKind",
    "DocumentNumberingPrior",
    "EvidenceBlock",
    "EvidenceBundle",
    "EvidenceProvider",
    "FloatRegionProposal",
    "ObjectCluster",
    "ObjectProfile",
    "ObjectProvenance",
    "ObjectRoleKind",
    "ObjectStatus",
    "PageEvidenceBundle",
    "PageGeometry",
    "PairEdgeScore",
    "PdfImageObj",
    "PdfPathObj",
    "PipelineEvidenceProvider",
    "RepresentationKind",
    "SemanticKind",
    "TextCandidate",
    "UnmatchedTerminalRecord",
    "VOEAssociationResult",
    "VisualObject",
    "VisualObjectGraph",
    "assemble_page_captions",
    "assign_child_texts",
    "assign_cross_page_captions",
    "assign_page_captions",
    "build_asset_proposals",
    "build_caption_style_profile",
    "build_evidence_bundle",
    "build_text_candidates",
    "build_visual_object_graph",
    "compute_document_numbering_prior",
    "group_page_assets",
    "parse_caption_ref",
    "run_voe_association",
    "score_asset_pair_edges",
    "score_asset_profiles",
    "score_style_consistency",
    "serialize_graph_to_legacy_inventories",
]
