"""5-Layer Frozen Intermediate Representation (IR) for PaperForge-ocr.

Layers:
    L1 Observation : RawBlock, RawPage, RawDocument (immutable provider output)
    L2 Evidence    : PdfCharSpan, PdfLineEvidence, VectorRule, VectorRect,
                     PageVectorLayout, PdfNativeHints, DocumentBlueprint,
                     PageEvidence, DocumentEvidence
    L3 Candidate   : RoleScore, RoleCandidate, ClaimProposal, LayoutOrderCandidate
    L4 Decision    : BlockRole, MacroZone, ResolvedBlock, ResolvedFigure,
                     ResolvedTable, DecisionRecord, OwnershipLedgerSnapshot,
                     ResolvedDocument
    L5 Projection  : MarkdownExport, ReaderFigureProjection, HealthSummary,
                     ConsistencyReport
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from types import MappingProxyType
from typing import Any

from paperforge_ocr.ir.geometry import BBox, CoordinateSpace


def _empty_proxy() -> Mapping[str, Any]:
    return MappingProxyType({})


def _freeze_mapping(value: Mapping[Any, Any] | None) -> Mapping[Any, Any]:
    if value is None:
        return MappingProxyType({})
    if isinstance(value, MappingProxyType):
        return value
    return MappingProxyType(dict(value))


def _freeze_nested_mapping(value: Mapping[Any, Mapping[Any, Any]] | None) -> Mapping[Any, Mapping[Any, Any]]:
    if value is None:
        return MappingProxyType({})
    return MappingProxyType({k: _freeze_mapping(v) for k, v in value.items()})


def _freeze_tuple(value: Any) -> tuple[Any, ...]:
    if value is None:
        return ()
    if isinstance(value, tuple):
        return value
    return tuple(value)


def _freeze_frozenset(value: Any) -> frozenset[Any]:
    if value is None:
        return frozenset()
    if isinstance(value, frozenset):
        return value
    return frozenset(value)


# ─────────────────────────────────────────────────────────────────────────────
# L1 Observation (Immutable)
# ─────────────────────────────────────────────────────────────────────────────


@dataclass(frozen=True, slots=True)
class RawBlock:
    """Single immutable OCR observation block normalized to PAGE_NORMALIZED space."""

    block_id: str
    page: int
    text: str
    raw_label: str
    raw_order: int
    bbox: BBox
    raw_bbox: BBox | None = None
    confidence: float | None = None
    extra: Mapping[str, Any] = field(default_factory=_empty_proxy)

    def __post_init__(self) -> None:
        object.__setattr__(self, "block_id", str(self.block_id))
        object.__setattr__(self, "page", int(self.page))
        object.__setattr__(self, "text", str(self.text))
        object.__setattr__(self, "raw_label", str(self.raw_label))
        object.__setattr__(self, "raw_order", int(self.raw_order))
        if self.bbox.space != CoordinateSpace.PAGE_NORMALIZED:
            raise ValueError(
                f"RawBlock.bbox must be in PAGE_NORMALIZED space, got {self.bbox.space.value!r}"
            )
        object.__setattr__(self, "extra", _freeze_mapping(self.extra))


@dataclass(frozen=True, slots=True)
class RawPage:
    """Immutable page-level observation container."""

    page: int
    width: float
    height: float
    blocks: tuple[RawBlock, ...] = ()
    rotation: int = 0

    def __post_init__(self) -> None:
        object.__setattr__(self, "page", int(self.page))
        object.__setattr__(self, "width", float(self.width))
        object.__setattr__(self, "height", float(self.height))
        object.__setattr__(self, "blocks", _freeze_tuple(self.blocks))
        object.__setattr__(self, "rotation", int(self.rotation))


@dataclass(frozen=True, slots=True)
class RawDocument:
    """Immutable document-level L1 Observation emitted by an OCRProvider."""

    doc_id: str
    provider_name: str
    provider_version: str
    schema_version: str = "2.0.0"
    raw_hash: str = ""
    pages: tuple[RawPage, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=_empty_proxy)

    def __post_init__(self) -> None:
        object.__setattr__(self, "doc_id", str(self.doc_id))
        object.__setattr__(self, "provider_name", str(self.provider_name))
        object.__setattr__(self, "provider_version", str(self.provider_version))
        object.__setattr__(self, "schema_version", str(self.schema_version))
        object.__setattr__(self, "raw_hash", str(self.raw_hash))
        object.__setattr__(self, "pages", _freeze_tuple(self.pages))
        object.__setattr__(self, "metadata", _freeze_mapping(self.metadata))

    @property
    def all_blocks(self) -> tuple[RawBlock, ...]:
        return tuple(block for page in self.pages for block in page.blocks)


# ─────────────────────────────────────────────────────────────────────────────
# L2 Evidence
# ─────────────────────────────────────────────────────────────────────────────


@dataclass(frozen=True, slots=True)
class PdfCharSpan:
    """PDF native character/span typography evidence."""

    text: str = ""
    size: float = 0.0
    font: str = ""
    flags: int = 0
    color: int = 0
    bbox: BBox | None = None
    direction: tuple[float, float] | None = None
    wmode: int = 0
    is_bold: bool = False
    is_italic: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "text", str(self.text))
        object.__setattr__(self, "size", float(self.size))
        object.__setattr__(self, "font", str(self.font))
        object.__setattr__(self, "flags", int(self.flags))
        object.__setattr__(self, "color", int(self.color))
        object.__setattr__(self, "wmode", int(self.wmode))
        object.__setattr__(self, "is_bold", bool(self.is_bold))
        object.__setattr__(self, "is_italic", bool(self.is_italic))
        if self.direction is not None:
            object.__setattr__(self, "direction", (float(self.direction[0]), float(self.direction[1])))


@dataclass(frozen=True, slots=True)
class PdfLineEvidence:
    """PDF-native text line aligned in PAGE_NORMALIZED space."""

    page: int
    text: str
    bbox: BBox
    source_bbox_pdf: BBox | None = None
    direction: tuple[float, float] = (1.0, 0.0)
    source: str = "pdf_span_line"

    def __post_init__(self) -> None:
        object.__setattr__(self, "page", int(self.page))
        object.__setattr__(self, "text", str(self.text))
        object.__setattr__(self, "direction", (float(self.direction[0]), float(self.direction[1])))
        object.__setattr__(self, "source", str(self.source))


@dataclass(frozen=True, slots=True)
class VectorRule:
    """Horizontal or vertical vector rule in PAGE_NORMALIZED space."""

    page: int
    bbox: BBox
    orientation: str = "h"
    stroke_width: float = 0.5
    is_dashed: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "page", int(self.page))
        object.__setattr__(self, "orientation", str(self.orientation))
        object.__setattr__(self, "stroke_width", float(self.stroke_width))
        object.__setattr__(self, "is_dashed", bool(self.is_dashed))


@dataclass(frozen=True, slots=True)
class VectorRect:
    """Vector rectangle or frame in PAGE_NORMALIZED space."""

    page: int
    bbox: BBox
    is_filled: bool = False
    is_stroked: bool = True
    fill_color: int | None = None
    stroke_color: int | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "page", int(self.page))
        object.__setattr__(self, "is_filled", bool(self.is_filled))
        object.__setattr__(self, "is_stroked", bool(self.is_stroked))


@dataclass(frozen=True, slots=True)
class PageVectorLayout:
    """Normalized per-page PDF vector geometry (table rules, bands, frames)."""

    page: int
    h_rules: tuple[VectorRule, ...] = ()
    v_rules: tuple[VectorRule, ...] = ()
    rects: tuple[VectorRect, ...] = ()
    table_bands: tuple[BBox, ...] = ()
    header_rules: tuple[VectorRule, ...] = ()
    figure_frames: tuple[BBox, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "page", int(self.page))
        object.__setattr__(self, "h_rules", _freeze_tuple(self.h_rules))
        object.__setattr__(self, "v_rules", _freeze_tuple(self.v_rules))
        object.__setattr__(self, "rects", _freeze_tuple(self.rects))
        object.__setattr__(self, "table_bands", _freeze_tuple(self.table_bands))
        object.__setattr__(self, "header_rules", _freeze_tuple(self.header_rules))
        object.__setattr__(self, "figure_frames", _freeze_tuple(self.figure_frames))


@dataclass(frozen=True, slots=True)
class PdfNativeHints:
    """Sanitized native structural hints extracted from PDF TOC, named dests, and image placements."""

    toc_entries: tuple[tuple[int, str, int], ...] = ()
    toc_is_flat: bool = False
    fig_anchor_pages: Mapping[int, int] = field(default_factory=_empty_proxy)
    table_anchor_pages: Mapping[int, int] = field(default_factory=_empty_proxy)
    fig_dest_pages: frozenset[int] = frozenset()
    table_dest_pages: frozenset[int] = frozenset()
    ref_anchor_page: int | None = None
    repeating_small_xref_boxes: Mapping[int, tuple[BBox, ...]] = field(default_factory=_empty_proxy)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "toc_entries",
            tuple((int(lvl), str(title), int(pg)) for lvl, title, pg in (self.toc_entries or ())),
        )
        object.__setattr__(self, "toc_is_flat", bool(self.toc_is_flat))
        object.__setattr__(
            self,
            "fig_anchor_pages",
            _freeze_mapping({int(k): int(v) for k, v in (self.fig_anchor_pages or {}).items()}),
        )
        object.__setattr__(
            self,
            "table_anchor_pages",
            _freeze_mapping({int(k): int(v) for k, v in (self.table_anchor_pages or {}).items()}),
        )
        object.__setattr__(self, "fig_dest_pages", frozenset(int(p) for p in (self.fig_dest_pages or ())))
        object.__setattr__(
            self, "table_dest_pages", frozenset(int(p) for p in (self.table_dest_pages or ()))
        )
        if self.ref_anchor_page is not None:
            object.__setattr__(self, "ref_anchor_page", int(self.ref_anchor_page))
        object.__setattr__(
            self,
            "repeating_small_xref_boxes",
            _freeze_mapping(
                {
                    int(pg): tuple(boxes)
                    for pg, boxes in (self.repeating_small_xref_boxes or {}).items()
                }
            ),
        )


@dataclass(frozen=True, slots=True)
class DocumentBlueprint:
    """Layer-0 document-wide deterministic typography & chrome blueprint."""

    total_pages: int = 0
    body_font_size: float = 0.0
    body_font_family: str = ""
    caption_font_size: float = 0.0
    caption_style_distinct: bool = False
    ref_start_page: int | None = None
    running_header_keys: frozenset[tuple[int, str]] = frozenset()
    running_footer_keys: frozenset[tuple[int, str]] = frozenset()
    watermark_keys: frozenset[tuple[int, str]] = frozenset()
    formula_connector_keys: frozenset[tuple[int, str]] = frozenset()
    non_figure_icon_keys: frozenset[tuple[int, str]] = frozenset()
    cluster_role_priors: Mapping[str, Mapping[str, float]] = field(default_factory=_empty_proxy)
    page_zones: Mapping[int, str] = field(default_factory=_empty_proxy)
    native_hints: PdfNativeHints = field(default_factory=PdfNativeHints)

    def __post_init__(self) -> None:
        object.__setattr__(self, "total_pages", int(self.total_pages))
        object.__setattr__(self, "body_font_size", float(self.body_font_size))
        object.__setattr__(self, "body_font_family", str(self.body_font_family))
        object.__setattr__(self, "caption_font_size", float(self.caption_font_size))
        object.__setattr__(self, "caption_style_distinct", bool(self.caption_style_distinct))
        if self.ref_start_page is not None:
            object.__setattr__(self, "ref_start_page", int(self.ref_start_page))
        for attr in (
            "running_header_keys",
            "running_footer_keys",
            "watermark_keys",
            "formula_connector_keys",
            "non_figure_icon_keys",
        ):
            object.__setattr__(
                self,
                attr,
                frozenset((int(p), str(bid)) for p, bid in (getattr(self, attr) or ())),
            )
        object.__setattr__(self, "cluster_role_priors", _freeze_nested_mapping(self.cluster_role_priors))
        object.__setattr__(
            self,
            "page_zones",
            _freeze_mapping({int(k): str(v) for k, v in (self.page_zones or {}).items()}),
        )


@dataclass(frozen=True, slots=True)
class PageEvidence:
    """Aggregated L2 evidence for one page."""

    page: int
    page_width_pt: float
    page_height_pt: float
    rotation: int = 0
    spans_by_block: Mapping[str, tuple[PdfCharSpan, ...]] = field(default_factory=_empty_proxy)
    lines: tuple[PdfLineEvidence, ...] = ()
    vector_layout: PageVectorLayout | None = None
    visual_feature_ref: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "page", int(self.page))
        object.__setattr__(self, "page_width_pt", float(self.page_width_pt))
        object.__setattr__(self, "page_height_pt", float(self.page_height_pt))
        object.__setattr__(self, "rotation", int(self.rotation))
        object.__setattr__(
            self,
            "spans_by_block",
            _freeze_mapping({str(k): _freeze_tuple(v) for k, v in (self.spans_by_block or {}).items()}),
        )
        object.__setattr__(self, "lines", _freeze_tuple(self.lines))


@dataclass(frozen=True, slots=True)
class DocumentEvidence:
    """Document-wide L2 Evidence container."""

    doc_id: str
    pages: tuple[PageEvidence, ...] = ()
    blueprint: DocumentBlueprint = field(default_factory=DocumentBlueprint)
    native_hints: PdfNativeHints = field(default_factory=PdfNativeHints)

    def __post_init__(self) -> None:
        object.__setattr__(self, "doc_id", str(self.doc_id))
        object.__setattr__(self, "pages", _freeze_tuple(self.pages))


# ─────────────────────────────────────────────────────────────────────────────
# L3 Candidate
# ─────────────────────────────────────────────────────────────────────────────


@dataclass(frozen=True, slots=True)
class RoleScore:
    """Single scored role hypothesis from ML or deterministic guardrail."""

    role: str
    score: float
    source: str = "ml"

    def __post_init__(self) -> None:
        object.__setattr__(self, "role", str(self.role))
        object.__setattr__(self, "score", float(self.score))
        object.__setattr__(self, "source", str(self.source))


@dataclass(frozen=True, slots=True)
class RoleCandidate:
    """L3 role candidate distribution prior to L4 decision commitment."""

    block_id: str
    page: int
    seed_role: str
    scores: tuple[RoleScore, ...] = ()
    top_role: str = ""
    confidence: float = 0.0
    guardrail_locked: bool = False
    reasons: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "block_id", str(self.block_id))
        object.__setattr__(self, "page", int(self.page))
        object.__setattr__(self, "seed_role", str(self.seed_role))
        object.__setattr__(self, "scores", _freeze_tuple(self.scores))
        object.__setattr__(self, "top_role", str(self.top_role))
        object.__setattr__(self, "confidence", float(self.confidence))
        object.__setattr__(self, "guardrail_locked", bool(self.guardrail_locked))
        object.__setattr__(self, "reasons", tuple(str(r) for r in (self.reasons or ())))


@dataclass(frozen=True, slots=True)
class ClaimProposal:
    """L3 object-association proposal prior to OwnershipLedger settlement."""

    pass_name: str
    entity_family: str
    entity_no: int | None
    claim_type: str
    legend_block_ids: tuple[str, ...] = ()
    asset_block_ids: tuple[str, ...] = ()
    group_ids: tuple[str, ...] = ()
    text_block_ids: tuple[str, ...] = ()
    confidence: float = 0.0
    evidence_rank: int = 0
    reason: str = ""
    diagnostics: Mapping[str, Any] = field(default_factory=_empty_proxy)

    def __post_init__(self) -> None:
        object.__setattr__(self, "pass_name", str(self.pass_name))
        object.__setattr__(self, "entity_family", str(self.entity_family))
        if self.entity_no is not None:
            object.__setattr__(self, "entity_no", int(self.entity_no))
        object.__setattr__(self, "claim_type", str(self.claim_type))
        for attr in ("legend_block_ids", "asset_block_ids", "group_ids", "text_block_ids"):
            object.__setattr__(self, attr, tuple(str(x) for x in (getattr(self, attr) or ())))
        object.__setattr__(self, "confidence", float(self.confidence))
        object.__setattr__(self, "evidence_rank", int(self.evidence_rank))
        object.__setattr__(self, "reason", str(self.reason))
        object.__setattr__(self, "diagnostics", _freeze_mapping(self.diagnostics))


@dataclass(frozen=True, slots=True)
class LayoutOrderCandidate:
    """L3 page layout ordering & column region candidate."""

    page: int
    ordered_block_ids: tuple[str, ...] = ()
    column_count: int = 1
    region_boxes: tuple[BBox, ...] = ()
    method: str = "xy_cut_plus"

    def __post_init__(self) -> None:
        object.__setattr__(self, "page", int(self.page))
        object.__setattr__(self, "ordered_block_ids", tuple(str(b) for b in (self.ordered_block_ids or ())))
        object.__setattr__(self, "column_count", int(self.column_count))
        object.__setattr__(self, "region_boxes", _freeze_tuple(self.region_boxes))
        object.__setattr__(self, "method", str(self.method))


# ─────────────────────────────────────────────────────────────────────────────
# L4 Decision (Final Committed State)
# ─────────────────────────────────────────────────────────────────────────────


class BlockRole(StrEnum):
    """Canonical committed semantic block roles."""

    BODY_PARAGRAPH = "body_paragraph"
    ABSTRACT_HEADING = "abstract_heading"
    ABSTRACT_BODY = "abstract_body"
    SECTION_HEADING = "section_heading"
    SUBSECTION_HEADING = "subsection_heading"
    SUB_SUBSECTION_HEADING = "sub_subsection_heading"
    FIGURE_CAPTION = "figure_caption"
    TABLE_CAPTION = "table_caption"
    FIGURE_ASSET = "figure_asset"
    TABLE_ASSET = "table_asset"
    FIGURE_INNER_TEXT = "figure_inner_text"
    FORMULA = "formula"
    REFERENCE_HEADING = "reference_heading"
    REFERENCE_ITEM = "reference_item"
    BACKMATTER_HEADING = "backmatter_heading"
    BACKMATTER_BODY = "backmatter_body"
    FRONTMATTER_NOISE = "frontmatter_noise"
    FRONTMATTER_HEADING = "frontmatter_heading"
    CALLOUT_BOX = "callout_box"
    PAGE_HEADER = "page_header"
    PAGE_FOOTER = "page_footer"
    WATERMARK = "watermark"
    FOOTNOTE = "footnote"
    UNKNOWN = "unknown"


class MacroZone(StrEnum):
    """Document macro structural zones."""

    FRONTMATTER = "frontmatter"
    ABSTRACT = "abstract"
    BODY = "body"
    REFERENCES = "references"
    BACKMATTER = "backmatter"
    APPENDIX = "appendix"
    UNKNOWN = "unknown"


@dataclass(frozen=True, slots=True)
class ResolvedBlock:
    """Final immutable block state consumed by materialization and L5 export."""

    block_id: str
    page: int
    text: str
    bbox: BBox
    role: BlockRole
    zone: MacroZone = MacroZone.BODY
    reading_order: int = 0
    owner_id: str | None = None
    owner_family: str | None = None
    association_reason: str | None = None
    consumed: bool = False
    heading_level: int | None = None
    confidence: float = 1.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "block_id", str(self.block_id))
        object.__setattr__(self, "page", int(self.page))
        object.__setattr__(self, "text", str(self.text))
        role = self.role if isinstance(self.role, BlockRole) else BlockRole(str(self.role))
        zone = self.zone if isinstance(self.zone, MacroZone) else MacroZone(str(self.zone))
        object.__setattr__(self, "role", role)
        object.__setattr__(self, "zone", zone)
        object.__setattr__(self, "reading_order", int(self.reading_order))
        object.__setattr__(self, "consumed", bool(self.consumed))
        if self.heading_level is not None:
            object.__setattr__(self, "heading_level", int(self.heading_level))
        object.__setattr__(self, "confidence", float(self.confidence))


@dataclass(frozen=True, slots=True)
class ResolvedFigure:
    """Committed figure entity after pairing and writeback."""

    figure_id: str
    figure_number: int | None
    page: int
    legend_block_id: str | None
    asset_block_ids: tuple[str, ...] = ()
    inner_text_block_ids: tuple[str, ...] = ()
    caption_text: str = ""
    crop_bbox: BBox | None = None
    image_path: str | None = None
    status: str = "matched"
    confidence: float = 1.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "figure_id", str(self.figure_id))
        if self.figure_number is not None:
            object.__setattr__(self, "figure_number", int(self.figure_number))
        object.__setattr__(self, "page", int(self.page))
        object.__setattr__(self, "asset_block_ids", tuple(str(x) for x in (self.asset_block_ids or ())))
        object.__setattr__(
            self, "inner_text_block_ids", tuple(str(x) for x in (self.inner_text_block_ids or ()))
        )
        object.__setattr__(self, "caption_text", str(self.caption_text))
        object.__setattr__(self, "status", str(self.status))
        object.__setattr__(self, "confidence", float(self.confidence))


@dataclass(frozen=True, slots=True)
class ResolvedTable:
    """Committed table entity after pairing and writeback."""

    table_id: str
    table_number: int | None
    page: int
    caption_block_id: str | None
    asset_block_ids: tuple[str, ...] = ()
    caption_text: str = ""
    crop_bbox: BBox | None = None
    html_content: str | None = None
    status: str = "matched"
    confidence: float = 1.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "table_id", str(self.table_id))
        if self.table_number is not None:
            object.__setattr__(self, "table_number", int(self.table_number))
        object.__setattr__(self, "page", int(self.page))
        object.__setattr__(self, "asset_block_ids", tuple(str(x) for x in (self.asset_block_ids or ())))
        object.__setattr__(self, "caption_text", str(self.caption_text))
        object.__setattr__(self, "status", str(self.status))
        object.__setattr__(self, "confidence", float(self.confidence))


@dataclass(frozen=True, slots=True)
class DecisionRecord:
    """Audit trail record for a role or ownership decision (decisions.jsonl)."""

    block_id: str
    page: int
    bbox: BBox
    stage: str
    old_role: str | None
    new_role: str | None
    reason: str
    confidence: float | None = None
    evidence: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "block_id", str(self.block_id))
        object.__setattr__(self, "page", int(self.page))
        object.__setattr__(self, "stage", str(self.stage))
        object.__setattr__(self, "reason", str(self.reason))
        if self.confidence is not None:
            object.__setattr__(self, "confidence", float(self.confidence))
        object.__setattr__(self, "evidence", tuple(str(e) for e in (self.evidence or ())))


@dataclass(frozen=True, slots=True)
class OwnershipLedgerSnapshot:
    """Immutable snapshot of asset/group ownership claims and zero-conflict audit state."""

    asset_owners: Mapping[str, str] = field(default_factory=_empty_proxy)
    reserved_groups: frozenset[str] = frozenset()
    text_attachments: Mapping[str, tuple[str, ...]] = field(default_factory=_empty_proxy)
    conflict_count: int = 0
    journal: tuple[Mapping[str, Any], ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "asset_owners",
            _freeze_mapping({str(k): str(v) for k, v in (self.asset_owners or {}).items()}),
        )
        object.__setattr__(
            self, "reserved_groups", frozenset(str(g) for g in (self.reserved_groups or ()))
        )
        object.__setattr__(
            self,
            "text_attachments",
            _freeze_mapping(
                {str(k): tuple(str(x) for x in v) for k, v in (self.text_attachments or {}).items()}
            ),
        )
        object.__setattr__(self, "conflict_count", int(self.conflict_count))
        object.__setattr__(
            self,
            "journal",
            tuple(_freeze_mapping(item) for item in (self.journal or ())),
        )


@dataclass(frozen=True, slots=True)
class ResolvedDocument:
    """Final committed L4 Document IR."""

    doc_id: str
    schema_version: str = "2.0.0"
    blocks: tuple[ResolvedBlock, ...] = ()
    figures: tuple[ResolvedFigure, ...] = ()
    tables: tuple[ResolvedTable, ...] = ()
    decisions: tuple[DecisionRecord, ...] = ()
    ledger: OwnershipLedgerSnapshot = field(default_factory=OwnershipLedgerSnapshot)

    def __post_init__(self) -> None:
        object.__setattr__(self, "doc_id", str(self.doc_id))
        object.__setattr__(self, "schema_version", str(self.schema_version))
        object.__setattr__(self, "blocks", _freeze_tuple(self.blocks))
        object.__setattr__(self, "figures", _freeze_tuple(self.figures))
        object.__setattr__(self, "tables", _freeze_tuple(self.tables))
        object.__setattr__(self, "decisions", _freeze_tuple(self.decisions))


# ─────────────────────────────────────────────────────────────────────────────
# L5 Projection (Pure Export & Quality Surfaces)
# ─────────────────────────────────────────────────────────────────────────────


@dataclass(frozen=True, slots=True)
class MarkdownExport:
    """Pure Markdown export projection from L4 ResolvedDocument."""

    doc_id: str
    markdown: str
    asset_refs: tuple[str, ...] = ()
    block_count: int = 0

    def __post_init__(self) -> None:
        object.__setattr__(self, "doc_id", str(self.doc_id))
        object.__setattr__(self, "markdown", str(self.markdown))
        object.__setattr__(self, "asset_refs", tuple(str(r) for r in (self.asset_refs or ())))
        object.__setattr__(self, "block_count", int(self.block_count))


@dataclass(frozen=True, slots=True)
class ReaderFigureProjection:
    """Reader-facing figure summary projection."""

    figure_id: str
    figure_number: int | None
    page: int
    caption_text: str
    asset_block_ids: tuple[str, ...] = ()
    image_path: str | None = None
    completeness_status: str = "matched"

    def __post_init__(self) -> None:
        object.__setattr__(self, "figure_id", str(self.figure_id))
        if self.figure_number is not None:
            object.__setattr__(self, "figure_number", int(self.figure_number))
        object.__setattr__(self, "page", int(self.page))
        object.__setattr__(self, "caption_text", str(self.caption_text))
        object.__setattr__(self, "asset_block_ids", tuple(str(x) for x in (self.asset_block_ids or ())))
        object.__setattr__(self, "completeness_status", str(self.completeness_status))


@dataclass(frozen=True, slots=True)
class HealthSummary:
    """Explicit ML degradation and pipeline health projection (Principle A6)."""

    doc_id: str
    overall_status: str
    ml_mode: str = "hybrid"
    degradations: tuple[str, ...] = ()
    figure_status: str = "green"
    table_status: str = "green"
    metrics: Mapping[str, Any] = field(default_factory=_empty_proxy)

    def __post_init__(self) -> None:
        object.__setattr__(self, "doc_id", str(self.doc_id))
        object.__setattr__(self, "overall_status", str(self.overall_status))
        object.__setattr__(self, "ml_mode", str(self.ml_mode))
        object.__setattr__(self, "degradations", tuple(str(d) for d in (self.degradations or ())))
        object.__setattr__(self, "figure_status", str(self.figure_status))
        object.__setattr__(self, "table_status", str(self.table_status))
        object.__setattr__(self, "metrics", _freeze_mapping(self.metrics))


@dataclass(frozen=True, slots=True)
class ConsistencyReport:
    """IR-level invariant & export consistency audit projection."""

    doc_id: str
    passed: bool
    error_count: int = 0
    warning_count: int = 0
    errors: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "doc_id", str(self.doc_id))
        object.__setattr__(self, "passed", bool(self.passed))
        object.__setattr__(self, "error_count", int(self.error_count))
        object.__setattr__(self, "warning_count", int(self.warning_count))
        object.__setattr__(self, "errors", tuple(str(e) for e in (self.errors or ())))
        object.__setattr__(self, "warnings", tuple(str(w) for w in (self.warnings or ())))
