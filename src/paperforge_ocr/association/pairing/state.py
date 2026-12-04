"""OwnershipLedger and generalized PairingState for figure/table association passes."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from paperforge_ocr.association.pairing.types import ClaimProposal, OwnershipConflict, ResourceRef
from paperforge_ocr.ir.layers import OwnershipLedgerSnapshot


class OwnershipLedger:
    """Single source of truth for asset ownership and group reservations during pairing."""

    def __init__(self) -> None:
        self._reserved_groups: set[ResourceRef] = set()
        self._owners: dict[ResourceRef, ResourceRef] = {}
        self._journal: list[dict[str, object]] = []

    def claim_assets(self, assets: list[ResourceRef], *, owner: ResourceRef, reason: str) -> None:
        conflict = self.try_claim_assets(assets, owner=owner, reason=reason)
        if conflict is not None:
            raise ValueError(f"asset already owned: {conflict.resource}")

    def try_claim_assets(
        self, assets: list[ResourceRef], *, owner: ResourceRef, reason: str
    ) -> OwnershipConflict | None:
        for asset in assets:
            current = self._owners.get(asset)
            if current is not None and current != owner:
                conflict = OwnershipConflict(
                    resource=asset,
                    current_owner=current,
                    attempted_owner=owner,
                    reason=reason,
                )
                self._journal.append(
                    {
                        "action": "conflict",
                        "resource": asset,
                        "current_owner": current,
                        "attempted_owner": owner,
                        "reason": reason,
                    }
                )
                return conflict
        for asset in assets:
            self._owners[asset] = owner
            self._journal.append({"action": "claim", "resource": asset, "owner": owner, "reason": reason})
        return None

    def owner_of(self, resource: ResourceRef) -> ResourceRef | None:
        return self._owners.get(resource)

    def owner_of_asset(self, *, page: int, block_id: int | str) -> ResourceRef | None:
        return self.owner_of(ResourceRef(kind="asset", page=page, block_id=str(block_id)))

    def reserve_group(self, group: ResourceRef, *, reason: str) -> None:
        self._reserved_groups.add(group)
        self._journal.append({"action": "reserve_group", "resource": group, "reason": reason})

    def can_claim_group(self, group: ResourceRef) -> bool:
        return group not in self._reserved_groups

    def is_group_reserved(self, *, page: int, group_id: str | None) -> bool:
        if not group_id:
            return False
        ref = ResourceRef(kind="group", page=page, block_id=None, group_id=str(group_id))
        return not self.can_claim_group(ref)

    def release_group_reservation(self, group: ResourceRef, *, reason: str) -> None:
        if group not in self._reserved_groups:
            return
        self._reserved_groups.remove(group)
        self._journal.append(
            {"action": "release_group_reservation", "resource": group, "reason": reason}
        )

    def snapshot(self) -> list[dict[str, object]]:
        return list(self._journal)

    @property
    def conflict_count(self) -> int:
        return sum(1 for entry in self._journal if entry.get("action") == "conflict")

    def journal_text_attachment(self, texts: list[ResourceRef], *, owner: ResourceRef, reason: str) -> None:
        for text in texts:
            self._journal.append(
                {
                    "action": "attach_text",
                    "resource": text,
                    "owner": owner,
                    "reason": reason,
                }
            )

    def text_attachments_for(self, owner: ResourceRef) -> list[ResourceRef]:
        return [
            entry["resource"]  # type: ignore[misc]
            for entry in self._journal
            if entry.get("action") == "attach_text" and entry.get("owner") == owner
        ]

    def to_ir_snapshot(self) -> OwnershipLedgerSnapshot:
        """Project current ledger state to immutable L4 OwnershipLedgerSnapshot."""
        asset_owners = {
            f"{res.page}:{res.block_id}": f"{own.kind}:{own.page}:{own.block_id or own.group_id}"
            for res, own in self._owners.items()
        }
        reserved_groups = frozenset(
            f"{grp.page}:{grp.group_id}" for grp in self._reserved_groups
        )
        attachments: dict[str, list[str]] = {}
        serialized_journal: list[dict[str, Any]] = []
        for entry in self._journal:
            res = entry.get("resource")
            own = entry.get("owner")
            if entry.get("action") == "attach_text" and isinstance(res, ResourceRef) and isinstance(own, ResourceRef):
                okey = f"{own.page}:{own.block_id or own.group_id}"
                attachments.setdefault(okey, []).append(f"{res.page}:{res.block_id}")
            row: dict[str, Any] = {"action": str(entry.get("action", "")), "reason": str(entry.get("reason", ""))}
            if isinstance(res, ResourceRef):
                row["resource"] = f"{res.kind}:{res.page}:{res.block_id or res.group_id}"
            if isinstance(own, ResourceRef):
                row["owner"] = f"{own.kind}:{own.page}:{own.block_id or own.group_id}"
            serialized_journal.append(row)

        return OwnershipLedgerSnapshot(
            asset_owners=asset_owners,
            reserved_groups=reserved_groups,
            text_attachments={k: tuple(v) for k, v in attachments.items()},
            conflict_count=self.conflict_count,
            journal=tuple(serialized_journal),
        )


@dataclass
class PairingState:
    """Mutable session state shared across sequential object-association passes."""

    corpus: object | None
    candidate_index: object | None
    ledger: OwnershipLedger
    matches: list[dict[str, Any]] = field(default_factory=list)
    unresolved: list[dict[str, Any]] = field(default_factory=list)
    hypotheses: list[dict[str, Any]] = field(default_factory=list)
    diagnostics: list[dict[str, Any]] = field(default_factory=list)
    reservations: list[dict[str, Any]] = field(default_factory=list)
    holds: list[dict[str, Any]] = field(default_factory=list)
    completeness: dict[str, Any] = field(default_factory=dict)
    _match_pre_enricher: Callable[..., Any] | None = None
    arbiter: object | None = None

    def accept_match(self, proposal: ClaimProposal, match_record: dict[str, Any]) -> None:
        if self._match_pre_enricher is not None:
            self._match_pre_enricher(proposal, match_record, self)
        self.matches.append(match_record)
        self.diagnostics.append(
            {
                "event": "match_accepted",
                "pass_name": proposal.pass_name,
                "figure_no": proposal.figure_no,
                "reason": proposal.reason,
                "resources": {
                    "legends": proposal.legends,
                    "assets": proposal.assets,
                    "groups": proposal.groups,
                },
            }
        )

    def accept_reservation(self, proposal: ClaimProposal) -> None:
        self.reservations.append(
            {
                "pass_name": proposal.pass_name,
                "figure_no": proposal.figure_no,
                "reason": proposal.reason,
                "status": "RESERVED",
                "legends": [
                    {"page": legend.page, "block_id": legend.block_id}
                    for legend in proposal.legends
                ],
                "groups": [
                    {"page": group.page, "group_id": group.group_id}
                    for group in proposal.groups
                ],
                "diagnostics": dict(proposal.diagnostics),
            }
        )
        self.diagnostics.append(
            {
                "event": "reservation_accepted",
                "pass_name": proposal.pass_name,
                "figure_no": proposal.figure_no,
                "reason": proposal.reason,
                "resources": {"groups": proposal.groups},
            }
        )

    def hold_legend(self, hold: dict[str, Any]) -> None:
        page = hold.get("page", hold.get("legend_page"))
        legend_id = str(hold.get("legend_block_id", hold.get("block_id", "")))
        existing = next(
            (
                item
                for item in self.holds
                if item.get("page", item.get("legend_page")) == page
                and str(item.get("legend_block_id", item.get("block_id", ""))) == legend_id
            ),
            None,
        )
        if existing is None:
            recorded = dict(hold)
            recorded["association_status"] = "HOLD"
            reason = str(recorded.get("hold_reason") or "unresolved_association")
            recorded["hold_reason"] = reason
            recorded["hold_reasons"] = list(dict.fromkeys([*recorded.get("hold_reasons", []), reason]))
            self.holds.append(recorded)
            return

        existing["association_status"] = "HOLD"
        reasons = [*existing.get("hold_reasons", []), existing.get("hold_reason"), hold.get("hold_reason")]
        existing["hold_reasons"] = list(dict.fromkeys(str(reason) for reason in reasons if reason))
        existing.setdefault("hold_reason", hold.get("hold_reason") or "unresolved_association")
        if not existing.get("text") and hold.get("text"):
            existing["text"] = hold["text"]
        groups = {
            (group.get("page"), str(group.get("group_id", ""))): group
            for group in [*existing.get("candidate_groups", []), *hold.get("candidate_groups", [])]
        }
        existing["candidate_groups"] = list(groups.values())
        assets = {
            (asset.get("page"), str(asset.get("block_id", ""))): asset
            for group in existing["candidate_groups"]
            for asset in group.get("assets", [])
        }
        existing["candidate_assets"] = list(assets.values())
        existing["candidate_asset_ids"] = list(
            dict.fromkeys(
                asset.get("block_id") for asset in assets.values() if asset.get("block_id") is not None
            )
        )


FigurePipelineState = PairingState
PipelineState = PairingState
