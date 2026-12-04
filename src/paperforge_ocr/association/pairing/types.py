"""Domain-neutral resource references, conflicts, proposals, and pass reports."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

from paperforge_ocr.ir.layers import ClaimProposal as IRClaimProposal


@dataclass(frozen=True)
class ResourceRef:
    """Page-scoped identity for an object-association resource (legend, asset, group, or text)."""

    kind: Literal["legend", "asset", "group", "text"]
    page: int | None
    block_id: str | None
    group_id: str | None = None
    figure_no: int | None = field(default=None, compare=False)
    origin: str | None = field(default=None, compare=False)
    role: str | None = field(default=None, compare=False)

    @property
    def entity_no(self) -> int | None:
        return self.figure_no

    def __post_init__(self) -> None:
        if self.page is not None:
            object.__setattr__(self, "page", int(self.page))
        if self.block_id is not None:
            object.__setattr__(self, "block_id", str(self.block_id))
        if self.group_id is not None:
            object.__setattr__(self, "group_id", str(self.group_id))

        if self.kind == "asset" and (self.page is None or self.block_id is None):
            raise ValueError("asset ResourceRef requires page + block_id")
        if self.kind == "legend" and (self.page is None or self.block_id is None):
            raise ValueError("legend ResourceRef requires page + block_id")
        if self.kind == "group" and (self.page is None or self.group_id is None):
            raise ValueError("group ResourceRef requires page + group_id")
        if self.kind == "text" and (self.page is None or self.block_id is None):
            raise ValueError("text ResourceRef requires page + block_id")


@dataclass(frozen=True)
class OwnershipConflict:
    """Recorded conflict when an asset already owned by another owner is claimed."""

    resource: ResourceRef
    current_owner: ResourceRef | None
    attempted_owner: ResourceRef | None
    reason: str


@dataclass
class ClaimProposal:
    """Candidate association proposal emitted by a pairing pass."""

    pass_name: str
    figure_no: int | None
    claim_type: Literal[
        "match",
        "reserve",
        "block",
        "unresolved_cluster",
        "composite_parent",
        "attach_text",
    ]
    legends: list[ResourceRef]
    assets: list[ResourceRef]
    groups: list[ResourceRef]
    confidence: float
    evidence_rank: int
    reason: str
    diagnostics: dict[str, Any] = field(default_factory=dict)
    texts: list[ResourceRef] = field(default_factory=list)
    entity_family: str = "figure"

    @property
    def entity_no(self) -> int | None:
        return self.figure_no

    def to_ir_proposal(self) -> IRClaimProposal:
        """Project to immutable L3 IR ClaimProposal."""
        return IRClaimProposal(
            pass_name=self.pass_name,
            entity_family=self.entity_family,
            entity_no=self.figure_no,
            claim_type=self.claim_type,
            legend_block_ids=tuple(str(r.block_id) for r in self.legends if r.block_id is not None),
            asset_block_ids=tuple(str(r.block_id) for r in self.assets if r.block_id is not None),
            group_ids=tuple(str(r.group_id) for r in self.groups if r.group_id is not None),
            text_block_ids=tuple(str(r.block_id) for r in self.texts if r.block_id is not None),
            confidence=float(self.confidence),
            evidence_rank=int(self.evidence_rank),
            reason=self.reason,
            diagnostics=dict(self.diagnostics),
        )


@dataclass
class PassReport:
    """Execution summary for one pairing pass."""

    pass_name: str
    proposals: list[ClaimProposal] = field(default_factory=list)
    accepted: list[ClaimProposal] = field(default_factory=list)
    rejected: list[ClaimProposal] = field(default_factory=list)
    conflicts: list[OwnershipConflict] = field(default_factory=list)
    invariant_errors: list[str] = field(default_factory=list)
