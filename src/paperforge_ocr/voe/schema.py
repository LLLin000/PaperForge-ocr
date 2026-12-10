"""Frozen four-layer VOE contracts (Phase 1 / P0-A).

Strict architectural invariants enforced by this module:
1. All Evidence Layer types are immutable (``frozen=True, slots=True``) and use
   ``CoordinateSpace.PAGE_NORMALIZED`` for cross-provider/PDF geometry.
2. ``PdfImageObj`` preserves CropBox/rotation-normalized ``raw_bbox`` and
   ``visible_bbox``, full 6-tuple affine CTM, recursive Form XObject depth,
   deterministic ``source_obj_id``, and strictly lazy/optional ``digest``.
3. ``CaptionUnit`` is a reversible proposal candidate and NEVER holds final
   ownership of its source OCR blocks.
4. OCR source-block ownership (``BlockOwnershipEntry``: at most one primary owner
   or explicit terminal state) is strictly separated from PDF primitive evidence
   references (``PdfImageObj`` / ``PdfPathObj`` ``source_obj_id``s).
5. ``semantic_kind="unknown"`` is valid across Proposal, Association, and
   pending-review committed ``VisualObject`` records; unmatched captions/assets
   are explicitly recorded so content is never silently dropped.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Literal, Protocol, runtime_checkable

from paperforge_ocr.ir.geometry import BBox, CoordinateSpace
from paperforge_ocr.ir.layers import PageVectorLayout

# ---------------------------------------------------------------------------
# Enumerated domain literals (4 orthogonal ObjectProfile axes + states)
# ---------------------------------------------------------------------------

SemanticKind = Literal["figure", "table", "scheme", "chart", "plate", "unknown"]
RepresentationKind = Literal["raster", "vector", "text_native", "html_table", "mixed"]
CompositionKind = Literal["single", "multi_panel", "embedded_table", "embedded_figure"]
ObjectRoleKind = Literal["scientific", "decorative", "chrome_header", "watermark"]
ObjectStatus = Literal["matched", "unmatched_asset", "unmatched_caption", "held"]
ColumnContext = Literal["left", "right", "spanning", "full", "unknown"]
CaptionSlotKind = Literal["primary_caption", "secondary_description", "continuation"]
BlockTerminalState = Literal[
    "owned_by_visual_object",
    "body_prose",
    "verified_chrome",
    "unmatched_caption_preserved",
    "decorative_noise",
]

_EMPTY_MAPPING: Mapping[str, Any] = MappingProxyType({})


def _freeze_tuple(values: Sequence[Any] | None) -> tuple[Any, ...]:
    if not values:
        return ()
    return tuple(values)


def _deep_freeze(value: Any) -> Any:
    if isinstance(value, Mapping):
        return MappingProxyType({k: _deep_freeze(v) for k, v in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_deep_freeze(v) for v in value)
    if isinstance(value, (set, frozenset)):
        return frozenset(_deep_freeze(v) for v in value)
    return value


def _freeze_mapping(values: Mapping[str, Any] | None) -> Mapping[str, Any]:
    if not values:
        return _EMPTY_MAPPING
    return MappingProxyType({k: _deep_freeze(v) for k, v in values.items()})


def _require_normalized(bbox: BBox, label: str) -> BBox:
    if bbox.space != CoordinateSpace.PAGE_NORMALIZED:
        raise ValueError(
            f"{label} must be in CoordinateSpace.PAGE_NORMALIZED, got {bbox.space.value!r}"
        )
    return bbox


def _validate_prob(val: float, name: str) -> float:
    f = float(val)
    if not (0.0 <= f <= 1.0):
        raise ValueError(f"{name} must be in [0.0, 1.0], got {f!r}")
    return f


# ---------------------------------------------------------------------------
# Stage 0 — Immutable Evidence Layer (OCR-engine-agnostic)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class PageGeometry:
    """Normalized page metadata for coordinate mapping and layout context."""

    page: int
    width_pt: float
    height_pt: float
    rotation_deg: int = 0
    crop_box_pt: tuple[float, float, float, float] | None = None
    column_count_est: int = 1

    def __post_init__(self) -> None:
        object.__setattr__(self, "page", int(self.page))
        w = float(self.width_pt)
        h = float(self.height_pt)
        if w <= 0.0 or h <= 0.0:
            raise ValueError(f"PageGeometry dimensions must be positive, got ({w}, {h})")
        object.__setattr__(self, "width_pt", w)
        object.__setattr__(self, "height_pt", h)
        rot = int(self.rotation_deg) % 360
        if rot not in (0, 90, 180, 270):
            raise ValueError(f"PageGeometry rotation_deg must be multiple of 90, got {rot}")
        object.__setattr__(self, "rotation_deg", rot)
        if self.crop_box_pt is not None:
            cb = tuple(float(v) for v in self.crop_box_pt)
            if len(cb) != 4:
                raise ValueError("crop_box_pt must be a 4-tuple (x0, y0, x1, y1)")
            object.__setattr__(self, "crop_box_pt", cb)
        object.__setattr__(self, "column_count_est", max(1, int(self.column_count_est)))


@dataclass(frozen=True, slots=True)
class EvidenceBlock:
    """Immutable normalized OCR/native block entering Stage 0."""

    block_id: str
    page: int
    bbox: BBox
    text: str = ""
    raw_label: str = ""
    seed_role: str = ""
    current_role: str = ""
    reading_order: int = 0
    is_visual: bool = False
    has_table_html: bool = False
    font_size: float | None = None
    is_bold: bool = False
    is_italic: bool = False
    metadata: Mapping[str, Any] = field(default_factory=lambda: _EMPTY_MAPPING)

    def __post_init__(self) -> None:
        if not str(self.block_id).strip():
            raise ValueError("EvidenceBlock.block_id must be non-empty")
        object.__setattr__(self, "block_id", str(self.block_id))
        object.__setattr__(self, "page", int(self.page))
        _require_normalized(self.bbox, "EvidenceBlock.bbox")
        object.__setattr__(self, "text", str(self.text or ""))
        object.__setattr__(self, "raw_label", str(self.raw_label or ""))
        object.__setattr__(self, "seed_role", str(self.seed_role or ""))
        object.__setattr__(self, "current_role", str(self.current_role or ""))
        object.__setattr__(self, "reading_order", int(self.reading_order))
        object.__setattr__(self, "is_visual", bool(self.is_visual))
        object.__setattr__(self, "has_table_html", bool(self.has_table_html))
        if self.font_size is not None:
            object.__setattr__(self, "font_size", float(self.font_size))
        object.__setattr__(self, "is_bold", bool(self.is_bold))
        object.__setattr__(self, "is_italic", bool(self.is_italic))
        object.__setattr__(self, "metadata", _freeze_mapping(self.metadata))


@dataclass(frozen=True, slots=True)
class PdfImageObj:
    """Native PDF image placement extracted without full-page rasterization.

    Coordinates are strictly ``CoordinateSpace.PAGE_NORMALIZED`` after applying
    effective CTM (including nested Form XObjects), page CropBox, and page
    rotation. ``visible_bbox`` reflects clipping/CropBox clamping; ``raw_bbox``
    preserves the unclipped transformed bounds (may extend outside [0, 1]).
    ``digest`` is strictly optional/lazy so Phase 1 never decodes pixel buffers.
    """

    source_obj_id: str
    page: int
    raw_bbox: BBox
    visible_bbox: BBox
    ctm: tuple[float, float, float, float, float, float] = (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)
    width_px: int = 0
    height_px: int = 0
    form_depth: int = 0
    is_clipped: bool = False
    digest: str | None = None

    def __post_init__(self) -> None:
        if not str(self.source_obj_id).strip():
            raise ValueError("PdfImageObj.source_obj_id must be non-empty")
        object.__setattr__(self, "source_obj_id", str(self.source_obj_id))
        object.__setattr__(self, "page", int(self.page))
        _require_normalized(self.raw_bbox, "PdfImageObj.raw_bbox")
        _require_normalized(self.visible_bbox, "PdfImageObj.visible_bbox")
        ctm_t = tuple(float(v) for v in self.ctm)
        if len(ctm_t) != 6:
            raise ValueError(f"PdfImageObj.ctm must have 6 floats, got {len(ctm_t)}")
        object.__setattr__(self, "ctm", ctm_t)
        object.__setattr__(self, "width_px", max(0, int(self.width_px)))
        object.__setattr__(self, "height_px", max(0, int(self.height_px)))
        object.__setattr__(self, "form_depth", max(0, int(self.form_depth)))
        object.__setattr__(self, "is_clipped", bool(self.is_clipped))
        if self.digest is not None:
            object.__setattr__(self, "digest", str(self.digest))

    @property
    def bbox(self) -> BBox:
        """Primary geometry accessor: visible (clipped/CropBox-clamped) bbox."""
        return self.visible_bbox


@dataclass(frozen=True, slots=True)
class PdfPathObj:
    """Native PDF vector path/frame primitive in PAGE_NORMALIZED space."""

    source_obj_id: str
    page: int
    bbox: BBox
    kind: Literal["h_rule", "v_rule", "rect", "path"] = "path"
    is_filled: bool = False
    is_stroked: bool = True
    form_depth: int = 0

    def __post_init__(self) -> None:
        if not str(self.source_obj_id).strip():
            raise ValueError("PdfPathObj.source_obj_id must be non-empty")
        object.__setattr__(self, "source_obj_id", str(self.source_obj_id))
        object.__setattr__(self, "page", int(self.page))
        _require_normalized(self.bbox, "PdfPathObj.bbox")
        object.__setattr__(self, "is_filled", bool(self.is_filled))
        object.__setattr__(self, "is_stroked", bool(self.is_stroked))
        object.__setattr__(self, "form_depth", max(0, int(self.form_depth)))


@dataclass(frozen=True, slots=True)
class PageEvidenceBundle:
    """Immutable per-page snapshot of all normalized OCR + PDF native evidence."""

    page: int
    geometry: PageGeometry
    text_blocks: tuple[EvidenceBlock, ...] = ()
    visual_blocks: tuple[EvidenceBlock, ...] = ()
    pdf_images: tuple[PdfImageObj, ...] = ()
    pdf_paths: tuple[PdfPathObj, ...] = ()
    vector_layout: PageVectorLayout | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "page", int(self.page))
        object.__setattr__(self, "text_blocks", _freeze_tuple(self.text_blocks))
        object.__setattr__(self, "visual_blocks", _freeze_tuple(self.visual_blocks))
        object.__setattr__(self, "pdf_images", _freeze_tuple(self.pdf_images))
        object.__setattr__(self, "pdf_paths", _freeze_tuple(self.pdf_paths))


@dataclass(frozen=True, slots=True)
class EvidenceBundle:
    """Immutable document-level evidence container."""
    doc_id: str
    pages: Mapping[int, PageEvidenceBundle] = field(
        default_factory=lambda: MappingProxyType({})
    )
    def __post_init__(self) -> None:
        object.__setattr__(self, "doc_id", str(self.doc_id))
        object.__setattr__(
            self,
            "pages",
            MappingProxyType({int(k): v for k, v in (self.pages or {}).items()}),
        )


@runtime_checkable
class EvidenceProvider(Protocol):
    """OCR-engine-agnostic page evidence contract for VOE."""

    def get_text_blocks(self, page: int) -> Sequence[EvidenceBlock]: ...

    def get_visual_blocks(self, page: int) -> Sequence[EvidenceBlock]: ...

    def get_pdf_images(self, page: int) -> Sequence[PdfImageObj]: ...

    def get_pdf_paths(self, page: int) -> Sequence[PdfPathObj]: ...

    def get_page_vector_layout(self, page: int) -> PageVectorLayout | None: ...

    def get_page_geometry(self, page: int) -> PageGeometry: ...

    def get_visual_feature_map(self, page: int) -> Any: ...


# ---------------------------------------------------------------------------
# Stage 1 — Reversible Proposal Layer (Never Mutates Evidence, Never Owns)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class FloatRegionProposal:
    """Soft spatial float-region evidence fusing PDF images/paths, text, and whitespace.

    Contract: used strictly as soft scoring/boosting features; ``same_float_region == False``
    MUST NEVER hard-veto asset grouping or caption assignment.
    """

    region_id: str
    page: int
    bbox: BBox
    image_coverage: float = 0.0
    vector_coverage: float = 0.0
    text_density: float = 0.0
    whitespace_score: float = 0.0
    column_context: ColumnContext = "unknown"
    supporting_image_ids: tuple[str, ...] = ()
    supporting_path_ids: tuple[str, ...] = ()
    supporting_block_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not str(self.region_id).strip():
            raise ValueError("FloatRegionProposal.region_id must be non-empty")
        object.__setattr__(self, "region_id", str(self.region_id))
        object.__setattr__(self, "page", int(self.page))
        _require_normalized(self.bbox, "FloatRegionProposal.bbox")
        object.__setattr__(self, "image_coverage", _validate_prob(self.image_coverage, "image_coverage"))
        object.__setattr__(self, "vector_coverage", _validate_prob(self.vector_coverage, "vector_coverage"))
        object.__setattr__(self, "text_density", _validate_prob(self.text_density, "text_density"))
        object.__setattr__(self, "whitespace_score", _validate_prob(self.whitespace_score, "whitespace_score"))
        object.__setattr__(self, "supporting_image_ids", _freeze_tuple(self.supporting_image_ids))
        object.__setattr__(self, "supporting_path_ids", _freeze_tuple(self.supporting_path_ids))
        object.__setattr__(self, "supporting_block_ids", _freeze_tuple(self.supporting_block_ids))


@dataclass(frozen=True, slots=True)
class AssetProposal:
    """Unified visual asset candidate (figures, tables, schemes, PDF-native graphics)."""

    proposal_id: str
    page: int
    bbox: BBox
    source_block_ids: tuple[str, ...] = ()
    pdf_image_ids: tuple[str, ...] = ()
    pdf_path_ids: tuple[str, ...] = ()
    raw_label: str = ""
    has_table_html: bool = False
    float_region_ids: tuple[str, ...] = ()
    features: Mapping[str, float] = field(default_factory=lambda: _EMPTY_MAPPING)

    def __post_init__(self) -> None:
        if not str(self.proposal_id).strip():
            raise ValueError("AssetProposal.proposal_id must be non-empty")
        object.__setattr__(self, "proposal_id", str(self.proposal_id))
        object.__setattr__(self, "page", int(self.page))
        _require_normalized(self.bbox, "AssetProposal.bbox")
        object.__setattr__(self, "source_block_ids", _freeze_tuple(self.source_block_ids))
        object.__setattr__(self, "pdf_image_ids", _freeze_tuple(self.pdf_image_ids))
        object.__setattr__(self, "pdf_path_ids", _freeze_tuple(self.pdf_path_ids))
        object.__setattr__(self, "float_region_ids", _freeze_tuple(self.float_region_ids))
        object.__setattr__(self, "features", _freeze_mapping(self.features))


@dataclass(frozen=True, slots=True)
class CaptionRef:
    """Parsed structured object reference (e.g., Figure 3, Table S2, Scheme 1, Plate II)."""

    kind: SemanticKind
    namespace: str = "main"  # "main" | "supplementary" | "extended_data" | "appendix"
    number: int | None = None
    raw_label_token: str = ""
    is_continuation: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "namespace", str(self.namespace or "main"))
        if self.number is not None:
            object.__setattr__(self, "number", int(self.number))
        object.__setattr__(self, "raw_label_token", str(self.raw_label_token or ""))
        object.__setattr__(self, "is_continuation", bool(self.is_continuation))


@dataclass(frozen=True, slots=True)
class CaptionUnit:
    """Reversible multi-segment caption candidate.

    Contract: ``CaptionUnit`` is strictly a Stage 1 proposal candidate and NEVER
    acquires final ownership of ``source_block_ids`` until Stage 4 atomic commit.
    """

    caption_id: str
    page: int
    bbox: BBox
    source_block_ids: tuple[str, ...]
    text: str
    caption_ref: CaptionRef | None = None
    slot_hint: CaptionSlotKind = "primary_caption"
    is_formal: bool = False
    style_consistency: float = 0.0

    def __post_init__(self) -> None:
        if not str(self.caption_id).strip():
            raise ValueError("CaptionUnit.caption_id must be non-empty")
        object.__setattr__(self, "caption_id", str(self.caption_id))
        object.__setattr__(self, "page", int(self.page))
        _require_normalized(self.bbox, "CaptionUnit.bbox")
        sids = _freeze_tuple(self.source_block_ids)
        if not sids:
            raise ValueError("CaptionUnit must reference at least one source_block_id")
        object.__setattr__(self, "source_block_ids", sids)
        object.__setattr__(self, "text", str(self.text or ""))
        object.__setattr__(self, "is_formal", bool(self.is_formal))
        object.__setattr__(
            self, "style_consistency", _validate_prob(self.style_consistency, "style_consistency")
        )


@dataclass(frozen=True, slots=True)
class TextCandidate:
    """Candidate child text block (inner text, legend key, table note, abbreviation)."""

    block_id: str
    page: int
    bbox: BBox
    text: str
    candidate_role: str = ""
    style_deviates_from_body: bool = False

    def __post_init__(self) -> None:
        if not str(self.block_id).strip():
            raise ValueError("TextCandidate.block_id must be non-empty")
        object.__setattr__(self, "block_id", str(self.block_id))
        object.__setattr__(self, "page", int(self.page))
        _require_normalized(self.bbox, "TextCandidate.bbox")
        object.__setattr__(self, "text", str(self.text or ""))
        object.__setattr__(self, "candidate_role", str(self.candidate_role or ""))
        object.__setattr__(self, "style_deviates_from_body", bool(self.style_deviates_from_body))


# ---------------------------------------------------------------------------
# Stage 2 — Factorized ML Scoring Layer
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ObjectProfile:
    """Four orthogonal semantic/structural dimensions for a visual asset or object."""

    semantic_kind: SemanticKind = "unknown"
    representation: RepresentationKind = "raster"
    composition: CompositionKind = "single"
    role: ObjectRoleKind = "scientific"
    kind_probs: Mapping[str, float] = field(default_factory=lambda: _EMPTY_MAPPING)
    role_probs: Mapping[str, float] = field(default_factory=lambda: _EMPTY_MAPPING)

    def __post_init__(self) -> None:
        object.__setattr__(self, "kind_probs", _freeze_mapping(self.kind_probs))
        object.__setattr__(self, "role_probs", _freeze_mapping(self.role_probs))


@dataclass(frozen=True, slots=True)
class PairEdgeScore:
    """Scored affinity between two AssetProposals on the same page."""

    src_id: str
    dst_id: str
    probability: float
    hard_barrier: str | None = None
    factors: Mapping[str, float] = field(default_factory=lambda: _EMPTY_MAPPING)

    def __post_init__(self) -> None:
        object.__setattr__(self, "src_id", str(self.src_id))
        object.__setattr__(self, "dst_id", str(self.dst_id))
        object.__setattr__(self, "probability", _validate_prob(self.probability, "probability"))
        object.__setattr__(self, "factors", _freeze_mapping(self.factors))


@dataclass(frozen=True, slots=True)
class CaptionEdgeScore:
    """Scored affinity between a CaptionUnit and an ObjectCluster slot."""

    caption_id: str
    cluster_id: str
    slot: CaptionSlotKind
    probability: float
    doc_prior_delta: float = 0.0
    factors: Mapping[str, float] = field(default_factory=lambda: _EMPTY_MAPPING)

    def __post_init__(self) -> None:
        object.__setattr__(self, "caption_id", str(self.caption_id))
        object.__setattr__(self, "cluster_id", str(self.cluster_id))
        object.__setattr__(self, "probability", _validate_prob(self.probability, "probability"))
        object.__setattr__(self, "doc_prior_delta", float(self.doc_prior_delta))
        object.__setattr__(self, "factors", _freeze_mapping(self.factors))


@dataclass(frozen=True, slots=True)
class ChildTextEdgeScore:
    """Scored affinity between a TextCandidate and a parent VisualObject."""

    block_id: str
    object_id: str
    attachment_kind: Literal["inner_text", "legend_key", "table_note", "abbreviation"]
    probability: float
    factors: Mapping[str, float] = field(default_factory=lambda: _EMPTY_MAPPING)

    def __post_init__(self) -> None:
        object.__setattr__(self, "block_id", str(self.block_id))
        object.__setattr__(self, "object_id", str(self.object_id))
        object.__setattr__(self, "probability", _validate_prob(self.probability, "probability"))
        object.__setattr__(self, "factors", _freeze_mapping(self.factors))


# ---------------------------------------------------------------------------
# Stage 4 — VisualObject Graph, Provenance & Atomic Single-Truth Ownership
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class AssetRef:
    """Reference to an owned visual asset (separates OCR blocks from PDF evidence)."""

    proposal_id: str
    page: int
    bbox: BBox
    ocr_block_ids: tuple[str, ...] = ()
    pdf_evidence_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "proposal_id", str(self.proposal_id))
        object.__setattr__(self, "page", int(self.page))
        _require_normalized(self.bbox, "AssetRef.bbox")
        object.__setattr__(self, "ocr_block_ids", _freeze_tuple(self.ocr_block_ids))
        object.__setattr__(self, "pdf_evidence_ids", _freeze_tuple(self.pdf_evidence_ids))


@dataclass(frozen=True, slots=True)
class ChildTextRef:
    """Reference to a committed child annotation block owned by a VisualObject."""

    block_id: str
    page: int
    attachment_kind: Literal["inner_text", "legend_key", "table_note", "abbreviation"]
    confidence: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "block_id", str(self.block_id))
        object.__setattr__(self, "page", int(self.page))
        object.__setattr__(self, "confidence", _validate_prob(self.confidence, "confidence"))


@dataclass(frozen=True, slots=True)
class ObjectProvenance:
    """Auditable decision & evidence lineage for a committed VisualObject."""

    supporting_pdf_image_ids: tuple[str, ...] = ()
    supporting_pdf_path_ids: tuple[str, ...] = ()
    float_region_ids: tuple[str, ...] = ()
    winning_caption_scores: Mapping[str, float] = field(default_factory=lambda: _EMPTY_MAPPING)
    rejected_caption_reasons: Mapping[str, str] = field(default_factory=lambda: _EMPTY_MAPPING)
    grouping_reasons: tuple[str, ...] = ()
    recognizer_tags: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "supporting_pdf_image_ids", _freeze_tuple(self.supporting_pdf_image_ids))
        object.__setattr__(self, "supporting_pdf_path_ids", _freeze_tuple(self.supporting_pdf_path_ids))
        object.__setattr__(self, "float_region_ids", _freeze_tuple(self.float_region_ids))
        object.__setattr__(self, "winning_caption_scores", _freeze_mapping(self.winning_caption_scores))
        object.__setattr__(self, "rejected_caption_reasons", _freeze_mapping(self.rejected_caption_reasons))
        object.__setattr__(self, "grouping_reasons", _freeze_tuple(self.grouping_reasons))
        object.__setattr__(self, "recognizer_tags", _freeze_tuple(self.recognizer_tags))


@dataclass(frozen=True, slots=True)
class VisualObject:
    """Committed hierarchical semantic visual object with full evidence provenance."""

    object_id: str
    semantic_kind: SemanticKind
    representation: RepresentationKind
    composition: CompositionKind
    role: ObjectRoleKind
    page_span: tuple[int, int]
    status: ObjectStatus
    confidence: float
    number_ref: CaptionRef | None = None
    primary_assets: tuple[AssetRef, ...] = ()
    embedded_objects: tuple[VisualObject, ...] = ()
    captions: tuple[CaptionUnit, ...] = ()
    annotations: tuple[ChildTextRef, ...] = ()
    provenance: ObjectProvenance = field(default_factory=ObjectProvenance)

    def __post_init__(self) -> None:
        if not str(self.object_id).strip():
            raise ValueError("VisualObject.object_id must be non-empty")
        object.__setattr__(self, "object_id", str(self.object_id))
        p0, p1 = int(self.page_span[0]), int(self.page_span[1])
        if p0 > p1:
            raise ValueError(f"VisualObject.page_span must satisfy start <= end, got {(p0, p1)}")
        object.__setattr__(self, "page_span", (p0, p1))
        object.__setattr__(self, "confidence", _validate_prob(self.confidence, "confidence"))
        object.__setattr__(self, "primary_assets", _freeze_tuple(self.primary_assets))
        object.__setattr__(self, "embedded_objects", _freeze_tuple(self.embedded_objects))
        object.__setattr__(self, "captions", _freeze_tuple(self.captions))
        object.__setattr__(self, "annotations", _freeze_tuple(self.annotations))


@dataclass(frozen=True, slots=True)
class UnmatchedTerminalRecord:
    """Explicit terminal record for an unmatched caption or asset (zero silent drops)."""

    record_id: str
    page: int
    record_kind: Literal["unmatched_caption", "unmatched_asset"]
    ocr_block_ids: tuple[str, ...]
    preserve_in_render: bool
    reason: str
    pdf_evidence_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not str(self.record_id).strip():
            raise ValueError("UnmatchedTerminalRecord.record_id must be non-empty")
        object.__setattr__(self, "record_id", str(self.record_id))
        object.__setattr__(self, "page", int(self.page))
        object.__setattr__(self, "ocr_block_ids", _freeze_tuple(self.ocr_block_ids))
        object.__setattr__(self, "preserve_in_render", bool(self.preserve_in_render))
        object.__setattr__(self, "reason", str(self.reason or ""))
        object.__setattr__(self, "pdf_evidence_ids", _freeze_tuple(self.pdf_evidence_ids))


@dataclass(frozen=True, slots=True)
class BlockOwnershipEntry:
    """Single-truth terminal ownership record for an OCR source block.

    PDF native primitives (``PdfImageObj`` / ``PdfPathObj``) are NEVER entered here;
    they live strictly in ``VisualObject.provenance`` and ``AssetRef.pdf_evidence_ids``.
    """

    page: int
    block_id: str
    terminal_state: BlockTerminalState
    owner_object_id: str | None = None
    owner_slot: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "page", int(self.page))
        object.__setattr__(self, "block_id", str(self.block_id))
        if self.terminal_state == "owned_by_visual_object" and not self.owner_object_id:
            raise ValueError("owned_by_visual_object requires a non-empty owner_object_id")
        if self.terminal_state != "owned_by_visual_object" and self.owner_object_id is not None:
            raise ValueError(
                f"terminal_state={self.terminal_state!r} must not carry owner_object_id"
            )


@dataclass(frozen=True, slots=True)
class VisualObjectGraph:
    """Complete Stage 4 commit output: object trees + unmatched records + single block ledger."""

    doc_id: str
    objects: tuple[VisualObject, ...] = ()
    unmatched_records: tuple[UnmatchedTerminalRecord, ...] = ()
    block_ownership: Mapping[tuple[int, str], BlockOwnershipEntry] = field(
        default_factory=lambda: MappingProxyType({})
    )

    def __post_init__(self) -> None:
        object.__setattr__(self, "doc_id", str(self.doc_id))
        object.__setattr__(self, "objects", _freeze_tuple(self.objects))
        object.__setattr__(self, "unmatched_records", _freeze_tuple(self.unmatched_records))
        # Validate single primary ownership invariant across all committed OCR blocks
        entries: dict[tuple[int, str], BlockOwnershipEntry] = {}
        for k, entry in (self.block_ownership or {}).items():
            key = (int(k[0]), str(k[1]))
            if key in entries:
                raise ValueError(f"Duplicate BlockOwnershipEntry for block {key}")
            if (entry.page, entry.block_id) != key:
                raise ValueError(
                    f"Ownership key {key} mismatches entry {(entry.page, entry.block_id)}"
                )
            entries[key] = entry
        object.__setattr__(self, "block_ownership", MappingProxyType(entries))
