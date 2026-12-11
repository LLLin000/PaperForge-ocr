"""Stage 4 commit: VisualObjectGraph + atomic ownership + legacy serializer."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from typing import Any

from paperforge_ocr.ir.geometry import BBox
from paperforge_ocr.voe.assignment import ObjectCluster
from paperforge_ocr.voe.schema import (
    AssetRef,
    BlockOwnershipEntry,
    CaptionEdgeScore,
    CaptionUnit,
    ChildTextRef,
    ObjectProfile,
    ObjectProvenance,
    PageEvidenceBundle,
    TextCandidate,
    UnmatchedTerminalRecord,
    VisualObject,
    VisualObjectGraph,
)

__all__ = ["build_visual_object_graph", "serialize_graph_to_legacy_inventories"]

_FIGURE_KINDS = frozenset({"figure", "scheme", "chart", "plate"})
_SLOT_ORDER = {"primary_caption": 0, "secondary_description": 1, "continuation": 2}


def _profile(cluster: Any) -> ObjectProfile:
    prof = getattr(cluster, "profile", None)
    return prof if isinstance(prof, ObjectProfile) else ObjectProfile()


def _bbox_list(box: BBox) -> list[float]:
    return [float(box.x0), float(box.y0), float(box.x1), float(box.y1)]


def _gap(a: BBox, b: BBox) -> float:
    dx = max(0.0, max(a.x0 - b.x1, b.x0 - a.x1))
    dy = max(0.0, max(a.y0 - b.y1, b.y0 - a.y1))
    return math.hypot(dx, dy)


def _kind_of(cluster: Any, captions: Sequence[CaptionUnit]) -> str:
    # Formal caption ref (Figure / Table / Scheme / Chart / Plate) is authoritative
    # over raw visual modality (e.g. a single-table FIGURE 3 is a figure, not a table).
    for cap in captions:
        if cap.caption_ref is not None and cap.caption_ref.kind != "unknown":
            return cap.caption_ref.kind
    prof = _profile(cluster)
    if prof.semantic_kind != "unknown":
        return prof.semantic_kind
    if prof.representation == "html_table" or any(
        bool(getattr(a, "has_table_html", False)) for a in cluster.assets
    ):
        return "table"
    labels = {str(getattr(a, "raw_label", "")).strip().lower() for a in cluster.assets}
    if "chart" in labels:
        return "chart"
    if labels & {"table", "table_image"}:
        return "table"
    return "unknown"

def _asset_ref(asset: Any) -> AssetRef:
    pdf_ids = tuple(sorted({*asset.pdf_image_ids, *asset.pdf_path_ids}))
    return AssetRef(
        proposal_id=str(asset.proposal_id),
        page=int(asset.page),
        bbox=asset.bbox,
        ocr_block_ids=tuple(asset.source_block_ids),
        pdf_evidence_ids=pdf_ids,
    )


def build_visual_object_graph(
    *,
    doc_id: str,
    bundles: Mapping[int, PageEvidenceBundle] | Sequence[PageEvidenceBundle],
    clusters: Sequence[ObjectCluster] = (),
    assigned_captions: Mapping[str, Sequence[tuple[CaptionUnit, CaptionEdgeScore]]] | None = None,
    unmatched_captions: Sequence[CaptionUnit] = (),
    child_texts: Mapping[str, Sequence[ChildTextRef]] | None = None,
    text_candidates: Sequence[TextCandidate] = (),
    repeating_chrome_keys: frozenset[tuple[int, str]] | Any = frozenset(),
    rejected_caption_reasons: Mapping[str, Mapping[str, str]] | None = None,
) -> VisualObjectGraph:
    if isinstance(bundles, Mapping):
        bundle_list = [bundles[k] for k in sorted(bundles)]
    else:
        bundle_list = sorted(bundles, key=lambda b: b.page)
    assigned_captions = assigned_captions or {}
    child_texts = child_texts or {}
    rejected_caption_reasons = rejected_caption_reasons or {}
    clusters = tuple(sorted(clusters, key=lambda c: (c.page, c.cluster_id)))
    chrome = {(int(p), str(b)) for p, b in repeating_chrome_keys}

    caption_by_cluster: dict[str, list[tuple[CaptionUnit, CaptionEdgeScore]]] = {}
    for cid, pairs in assigned_captions.items():
        caption_by_cluster.setdefault(str(cid), []).extend(pairs)
    for lst in caption_by_cluster.values():
        lst.sort(key=lambda it: (_SLOT_ORDER.get(it[1].slot, 9), it[0].bbox.y0, it[0].caption_id))

    unmatched_captions = tuple(unmatched_captions)
    # Derived rejected reasons: nearest cluster per unmatched caption.
    derived_rejected: dict[str, dict[str, str]] = {}
    for cap in unmatched_captions:
        if not clusters:
            break
        nearest = min(clusters, key=lambda c: (_gap(cap.bbox, c.bbox), c.cluster_id))
        derived_rejected.setdefault(str(nearest.cluster_id), {})[cap.caption_id] = (
            "unmatched_below_threshold_or_slot_unavailable"
        )

    objects: list[VisualObject] = []
    asset_owner: dict[tuple[int, str], str] = {}
    caption_owner: dict[tuple[int, str], tuple[str, str]] = {}
    asset_slot: dict[tuple[int, str], str] = {}
    child_owner: dict[tuple[int, str], tuple[str, str]] = {}
    for cluster in clusters:
        cid = str(cluster.cluster_id)
        pairs = caption_by_cluster.get(cid, [])
        captions = tuple(cap for cap, _ in pairs)
        object_id = f"vo_{cid}"
        embedded_ids = set(getattr(cluster, "embedded_asset_ids", ()) or ())
        primary_assets = tuple(
            _asset_ref(a) for a in cluster.assets if a.proposal_id not in embedded_ids
        )
        embedded_assets = [a for a in cluster.assets if a.proposal_id in embedded_ids]
        prof = _profile(cluster)
        kind = _kind_of(cluster, captions)
        number_ref = None
        for cap, score in pairs:
            if score.slot == "primary_caption" and cap.caption_ref is not None:
                number_ref = cap.caption_ref
                break
        if number_ref is None:
            for cap in captions:
                if cap.caption_ref is not None:
                    number_ref = cap.caption_ref
                    break
        confidence = (
            sum(s.probability for _, s in pairs) / len(pairs) if pairs else 0.5
        )
        status = "matched" if captions else "unmatched_asset"
        winning = {cap.caption_id: s.probability for cap, s in pairs}
        rejected = {
            **dict(rejected_caption_reasons.get(cid, {}) or {}),
            **derived_rejected.get(cid, {}),
        }
        pdf_images = sorted({pid for a in cluster.assets for pid in a.pdf_image_ids})
        pdf_paths = sorted({pid for a in cluster.assets for pid in a.pdf_path_ids})
        float_ids = sorted(
            {
                *getattr(cluster, "float_region_ids", ()),
                *(fid for a in cluster.assets for fid in a.float_region_ids),
            }
        )
        annotations = tuple(
            sorted(child_texts.get(cid, ()), key=lambda r: (r.page, r.block_id))
        )
        embedded_objects: list[VisualObject] = []
        for idx, asset in enumerate(embedded_assets):
            embedded_objects.append(
                VisualObject(
                    object_id=f"{object_id}:embedded:{idx}",
                    semantic_kind=kind,  # type: ignore[arg-type]
                    representation=prof.representation,
                    composition=prof.composition,
                    role=prof.role,
                    page_span=(int(asset.page), int(asset.page)),
                    status="matched" if captions else "unmatched_asset",
                    confidence=confidence,
                    primary_assets=(_asset_ref(asset),),
                    provenance=ObjectProvenance(
                        supporting_pdf_image_ids=tuple(asset.pdf_image_ids),
                        supporting_pdf_path_ids=tuple(asset.pdf_path_ids),
                        float_region_ids=tuple(asset.float_region_ids),
                    ),
                )
            )
        _span_pages = [int(a.page) for a in cluster.assets] + [int(c.page) for c in captions]
        _page_span = (min(_span_pages), max(_span_pages)) if _span_pages else (int(cluster.page), int(cluster.page))
        objects.append(
            VisualObject(
                object_id=object_id,
                semantic_kind=kind,  # type: ignore[arg-type]
                representation=prof.representation,
                composition=prof.composition,
                role=prof.role,
                page_span=_page_span,
                status=status,
                confidence=max(0.0, min(1.0, confidence)),
                number_ref=number_ref,
                primary_assets=primary_assets,
                embedded_objects=tuple(embedded_objects),
                captions=captions,
                annotations=annotations,
                provenance=ObjectProvenance(
                    supporting_pdf_image_ids=tuple(pdf_images),
                    supporting_pdf_path_ids=tuple(pdf_paths),
                    float_region_ids=tuple(float_ids),
                    winning_caption_scores=winning,
                    rejected_caption_reasons=rejected,
                    grouping_reasons=tuple(getattr(cluster, "grouping_reasons", ()) or ()),
                    recognizer_tags=tuple(getattr(cluster, "recognizer_tags", ()) or ()),
                ),
            )
        )
        for asset in cluster.assets:
            owner = object_id
            slot = "embedded_asset" if asset.proposal_id in embedded_ids else "primary_asset"
            for bid in asset.source_block_ids:
                asset_owner.setdefault((int(asset.page), str(bid)), owner)
                if asset.proposal_id in embedded_ids:
                    asset_slot.setdefault((int(asset.page), str(bid)), slot)
        for cap, score in pairs:
            for bid in cap.source_block_ids:
                caption_owner.setdefault((int(cap.page), str(bid)), (object_id, score.slot))
        for ref in annotations:
            child_owner.setdefault(
                (int(ref.page), str(ref.block_id)), (object_id, f"child:{ref.attachment_kind}")
            )

    # Unmatched terminal records (zero silent drops).
    records: list[UnmatchedTerminalRecord] = []
    for cap in sorted(unmatched_captions, key=lambda c: (c.page, c.bbox.y0, c.caption_id)):
        is_chrome = bool(cap.source_block_ids) and all(
            (int(cap.page), str(b)) in chrome for b in cap.source_block_ids
        )
        records.append(
            UnmatchedTerminalRecord(
                record_id=f"unmatched-caption:{cap.page}:{cap.caption_id}",
                page=int(cap.page),
                record_kind="unmatched_caption",
                ocr_block_ids=tuple(cap.source_block_ids),
                preserve_in_render=not is_chrome,
                reason="no_cluster_above_match_threshold",
            )
        )
    for cluster in clusters:
        if caption_by_cluster.get(str(cluster.cluster_id)):
            continue
        for asset in cluster.assets:
            records.append(
                UnmatchedTerminalRecord(
                    record_id=f"unmatched-asset:{asset.proposal_id}",
                    page=int(asset.page),
                    record_kind="unmatched_asset",
                    ocr_block_ids=tuple(asset.source_block_ids),
                    preserve_in_render=bool(asset.source_block_ids),
                    reason="asset_without_assigned_caption",
                    pdf_evidence_ids=tuple(
                        sorted({*asset.pdf_image_ids, *asset.pdf_path_ids})
                    ),
                )
            )

    # Single-truth ownership over OCR blocks only (never PDF primitives).
    ownership: dict[tuple[int, str], BlockOwnershipEntry] = {}
    unmatched_cap_blocks = {
        (int(c.page), str(b)) for c in unmatched_captions for b in c.source_block_ids
    }
    text_candidate_ids = {(int(t.page), str(t.block_id)) for t in text_candidates}
    for bundle in bundle_list:
        seen: dict[str, Any] = {}
        for blk in (*bundle.text_blocks, *bundle.visual_blocks):
            seen.setdefault(blk.block_id, blk)
        for bid in sorted(seen):
            blk = seen[bid]
            key = (int(bundle.page), str(bid))
            if key in asset_owner:
                slot = asset_slot.get(key) or (caption_owner.get(key) or (asset_owner[key], "primary_asset"))[1]
                entry = BlockOwnershipEntry(
                    page=key[0], block_id=key[1],
                    terminal_state="owned_by_visual_object",
                    owner_object_id=asset_owner[key], owner_slot=slot,
                )
            elif key in caption_owner:
                owner, slot = caption_owner[key]
                entry = BlockOwnershipEntry(
                    page=key[0], block_id=key[1],
                    terminal_state="owned_by_visual_object",
                    owner_object_id=owner, owner_slot=slot,
                )
            elif key in child_owner:
                owner, slot = child_owner[key]
                entry = BlockOwnershipEntry(
                    page=key[0], block_id=key[1],
                    terminal_state="owned_by_visual_object",
                    owner_object_id=owner, owner_slot=slot,
                )
            elif key in chrome:
                entry = BlockOwnershipEntry(
                    page=key[0], block_id=key[1], terminal_state="verified_chrome"
                )
            elif key in unmatched_cap_blocks:
                entry = BlockOwnershipEntry(
                    page=key[0], block_id=key[1],
                    terminal_state="unmatched_caption_preserved",
                )
            elif (blk.current_role or blk.seed_role or "").strip().lower() in (
                "noise", "decorative", "decorative_noise",
            ) and len(blk.text or "") < 80:
                entry = BlockOwnershipEntry(
                    page=key[0], block_id=key[1], terminal_state="decorative_noise"
                )
            else:
                entry = BlockOwnershipEntry(
                    page=key[0], block_id=key[1], terminal_state="body_prose"
                )
            ownership[key] = entry
    _ = text_candidate_ids
    objects.sort(key=lambda o: (o.page_span[0], _object_sort_key(o), o.object_id))
    records.sort(key=lambda r: (r.page, r.record_id))
    return VisualObjectGraph(
        doc_id=str(doc_id),
        objects=tuple(objects),
        unmatched_records=tuple(records),
        block_ownership=ownership,
    )


def _object_sort_key(obj: VisualObject) -> tuple[float, float]:
    if obj.primary_assets:
        b = obj.primary_assets[0].bbox
        return (float(b.y0), float(b.x0))
    if obj.captions:
        b = obj.captions[0].bbox
        return (float(b.y0), float(b.x0))
    return (0.0, 0.0)


# ---------------------------------------------------------------------------
# Legacy inventory serializer
# ---------------------------------------------------------------------------


def _live_lookup(live_rows: Sequence[Mapping[str, Any]]) -> dict[tuple[int, str], Mapping[str, Any]]:
    out: dict[tuple[int, str], Mapping[str, Any]] = {}
    for row in live_rows:
        bid = row.get("block_id")
        if bid is None:
            continue
        try:
            page = int(row.get("page") or row.get("page_num") or 1)
        except (TypeError, ValueError):
            page = 1
        out.setdefault((page, str(bid)), row)
    return out


def _live_bbox(
    lookup: Mapping[tuple[int, str], Mapping[str, Any]], page: int, bid: str, fallback: BBox
) -> list[float]:
    row = lookup.get((int(page), str(bid)))
    if row is not None:
        raw = row.get("bbox") or row.get("block_bbox")
        if isinstance(raw, Sequence) and len(raw) >= 4:
            try:
                return [float(raw[0]), float(raw[1]), float(raw[2]), float(raw[3])]
            except (TypeError, ValueError):
                pass
    return _bbox_list(fallback)


def _live_text(lookup: Mapping[tuple[int, str], Mapping[str, Any]], page: int, bid: str) -> str:
    row = lookup.get((int(page), str(bid)))
    return str(row.get("text") or "") if row is not None else ""


def _page_pixel_dims(live_rows: Sequence[Mapping[str, Any]]) -> dict[int, tuple[float, float]]:
    out: dict[int, tuple[float, float]] = {}
    for row in live_rows:
        try:
            page = int(row.get("page") or row.get("page_num") or 1)
            pw = float(row.get("page_width") or 0.0)
            ph = float(row.get("page_height") or 0.0)
        except (TypeError, ValueError):
            continue
        if pw > 0 and ph > 0:
            prev = out.get(page, (0.0, 0.0))
            out[page] = (max(prev[0], pw), max(prev[1], ph))
    return out


def _all_assets(obj: VisualObject) -> tuple[Any, ...]:
    return (*obj.primary_assets, *[a for emb in obj.embedded_objects for a in emb.primary_assets])


def _asset_pixel_bbox(asset: Any, lookup: Mapping[tuple[int, str], Mapping[str, Any]], dims: Mapping[int, tuple[float, float]]) -> list[float]:
    for bid in asset.ocr_block_ids:
        row = lookup.get((int(asset.page), str(bid)))
        if row is not None:
            raw = row.get("bbox") or row.get("block_bbox")
            if isinstance(raw, Sequence) and len(raw) >= 4:
                try:
                    return [float(raw[0]), float(raw[1]), float(raw[2]), float(raw[3])]
                except (TypeError, ValueError):
                    pass
    pwph = dims.get(int(asset.page)) if dims else None
    if pwph and pwph[0] > 0 and pwph[1] > 0:
        b = asset.bbox
        return [float(b.x0) * pwph[0], float(b.y0) * pwph[1], float(b.x1) * pwph[0], float(b.y1) * pwph[1]]
    return _bbox_list(asset.bbox)


def _union_bbox(boxes: Sequence[BBox]) -> list[float] | None:
    if not boxes:
        return None
    return [
        min(b.x0 for b in boxes),
        min(b.y0 for b in boxes),
        max(b.x1 for b in boxes),
        max(b.y1 for b in boxes),
    ]


def _caption_order(obj: VisualObject) -> list[CaptionUnit]:
    # Captions are already slot-ordered at commit; primary ref first.
    caps = list(obj.captions)
    caps.sort(
        key=lambda c: (
            0 if (c.caption_ref is not None and not c.caption_ref.is_continuation) else 1,
            _SLOT_ORDER.get(c.slot_hint, 9),
            c.bbox.y0,
            c.caption_id,
        )
    )
    return caps


def _asset_entries(
    obj: VisualObject,
    lookup: Mapping[tuple[int, str], Mapping[str, Any]],
    dims: Mapping[int, tuple[float, float]] | None = None,
) -> tuple[list[dict[str, Any]], list[str], list[dict[str, Any]]]:
    _dims = dims or {}
    entries: list[dict[str, Any]] = []
    ocr_ids: list[str] = []
    for asset in _all_assets(obj):
        for bid in asset.ocr_block_ids:
            ocr_ids.append(str(bid))
            entries.append(
                {
                    "block_id": str(bid),
                    "page": int(asset.page),
                    "bbox": _asset_pixel_bbox(asset, lookup, _dims),
                    "proposal_id": asset.proposal_id,
                    "pdf_evidence_ids": list(asset.pdf_evidence_ids),
                }
            )
    segments: list[dict[str, Any]] = []
    for asset in _all_assets(obj):
        bids = [str(b) for b in asset.ocr_block_ids] or [""]
        for bid in bids:
            segments.append(
                {
                    "page": int(asset.page),
                    "asset_block_id": bid,
                    "asset_bbox": _asset_pixel_bbox(asset, lookup, _dims),
                    "proposal_id": asset.proposal_id,
                    "is_continuation": False,
                }
            )
    return entries, ocr_ids, segments


def serialize_graph_to_legacy_inventories(
    graph: VisualObjectGraph, live_rows: Sequence[Mapping[str, Any]]
) -> tuple[dict[str, Any], dict[str, Any]]:
    lookup = _live_lookup(live_rows)
    _dims = _page_pixel_dims(live_rows)
    objects = sorted(graph.objects, key=lambda o: (o.page_span[0], _object_sort_key(o), o.object_id))
    matched_figures: list[dict[str, Any]] = []
    held_figures: list[dict[str, Any]] = []
    unmatched_legends: list[dict[str, Any]] = []
    unmatched_assets_fig: list[dict[str, Any]] = []
    tables: list[dict[str, Any]] = []
    held_tables: list[dict[str, Any]] = []
    unmatched_table_captions: list[dict[str, Any]] = []
    unmatched_assets_tbl: list[dict[str, Any]] = []
    all_segments: list[dict[str, Any]] = []
    used_fig_ids: set[str] = set()
    used_tbl_ids: set[str] = set()
    used_fig_num_keys: set[tuple[str, int]] = set()
    claimed_asset_keys: set[tuple[int, str]] = set()

    def _canonical_obj_id(prefix: str, ref_obj: Any, fallback_id: str, used: set[str]) -> str:
        if ref_obj is not None and ref_obj.number is not None:
            ns = str(ref_obj.namespace or "main")
            ns_tag = "S" if ns == "supplementary" else ("ED" if ns == "extended_data" else "")
            base = f"{prefix}_{ns_tag}{int(ref_obj.number):03d}"
            cand = base
            suffix = 2
            while cand in used:
                cand = f"{base}_p{suffix}"
                suffix += 1
            used.add(cand)
            return cand
        cand = re.sub(r"[^A-Za-z0-9._-]+", "_", str(fallback_id))
        while cand in used:
            cand = f"{cand}_dup"
        used.add(cand)
        return cand

    for obj in objects:
        caps = _caption_order(obj)
        primary_cap = caps[0] if caps else None
        ref = obj.number_ref
        asset_entries, asset_ids, segments = _asset_entries(obj, lookup, _dims)
        filtered_entries = []
        filtered_ids = []
        for ae in asset_entries:
            akey = (int(ae["page"]), str(ae["block_id"]))
            if akey in claimed_asset_keys:
                continue
            claimed_asset_keys.add(akey)
            filtered_entries.append(ae)
            if ae["block_id"]:
                filtered_ids.append(str(ae["block_id"]))
        asset_entries = filtered_entries
        asset_ids = filtered_ids
        segments = [
            s for s in segments
            if not s.get("asset_block_id") or str(s["asset_block_id"]) in set(asset_ids)
        ]
        child_ids = [str(r.block_id) for r in obj.annotations]
        note_ids = [
            str(r.block_id)
            for r in obj.annotations
            if r.attachment_kind in ("abbreviation", "table_note")
        ]
        caption_block_ids = [str(b) for c in caps for b in c.source_block_ids]
        caption_text = " ".join(c.text for c in caps if c.text)
        primary_text = primary_cap.text if primary_cap is not None else ""
        asset_page = int(obj.primary_assets[0].page) if obj.primary_assets else int(obj.page_span[0])
        legend_page = int(primary_cap.page) if primary_cap is not None else asset_page
        page = asset_page
        live_boxes = [e["bbox"] for e in asset_entries if isinstance(e.get("bbox"), list) and len(e["bbox"]) >= 4]
        if live_boxes:
            render_bbox = [
                min(b[0] for b in live_boxes),
                min(b[1] for b in live_boxes),
                max(b[2] for b in live_boxes),
                max(b[3] for b in live_boxes),
            ]
        else:
            _pix = [_asset_pixel_bbox(a, lookup, _dims) for a in _all_assets(obj)]
            if _pix:
                render_bbox = [min(b[0] for b in _pix), min(b[1] for b in _pix), max(b[2] for b in _pix), max(b[3] for b in _pix)]
            else:
                render_bbox = _union_bbox([c.bbox for c in caps])
        embedded_ids = [
            str(b)
            for emb in obj.embedded_objects
            for a in emb.primary_assets
            for b in a.ocr_block_ids
        ]
        is_table = obj.semantic_kind == "table" or (
            obj.semantic_kind == "unknown" and obj.representation == "html_table"
        )
        if obj.status == "unmatched_asset":
            entry = {
                "block_id": asset_ids[0] if asset_ids else "",
                "asset_block_ids": list(asset_ids),
                "page": int(obj.page_span[0]),
                "object_id": obj.object_id,
                "semantic_kind": obj.semantic_kind,
                "proposal_ids": [a.proposal_id for a in obj.primary_assets],
                "pdf_evidence_ids": list(obj.provenance.supporting_pdf_image_ids),
            }
            (unmatched_assets_tbl if is_table else unmatched_assets_fig).append(entry)
            continue
        if is_table:
            first_asset = asset_ids[0] if asset_ids else ""
            first_asset_page = int(obj.primary_assets[0].page) if obj.primary_assets else page
            html_text = ""
            for aid in asset_ids:
                txt = _live_text(lookup, first_asset_page, aid)
                if "<table" in txt.lower():
                    html_text = txt
                    break
            tbl_id = _canonical_obj_id("table", ref, obj.object_id, used_tbl_ids)
            seg_with_table = []
            for seg in segments:
                seg2 = dict(seg)
                seg2["table_id"] = tbl_id
                seg_with_table.append(seg2)
                all_segments.append(seg2)
            entry = {
                "table_id": tbl_id,
                "table_number": ref.number if ref else None,
                "formal_table_number": ref.number if ref else None,
                "table_namespace": ref.namespace if ref else "main",
                "status": "matched",
                "match_status": "matched",
                "page": legend_page,
                "caption_block_id": caption_block_ids[0] if caption_block_ids else "",
                "caption_block_ids": list(caption_block_ids),
                "caption": primary_text,
                "caption_text": caption_text,
                "text": caption_text,
                "asset_block_id": first_asset,
                "asset_page": first_asset_page,
                "asset_block_ids": list(asset_ids),
                "asset_bbox": _asset_pixel_bbox(obj.primary_assets[0], lookup, _dims)
                if obj.primary_assets
                else [],
                "has_asset": bool(asset_ids or segments),
                "html_content": html_text,
                "assistive_text": html_text,
                "segments": seg_with_table,
                "note_block_ids": list(note_ids),
                "note_texts": [
                    _live_text(lookup, page, nid) for nid in note_ids
                ],
                "consumed_block_ids": list(
                    dict.fromkeys([*(caption_block_ids if legend_page == first_asset_page else ()), *asset_ids, *note_ids])
                ),
                "is_continuation": bool(ref.is_continuation) if ref else False,
                "render_bbox": render_bbox,
                "render_rotation_deg": 0,
                "confidence": obj.confidence,
                "semantic_kind": obj.semantic_kind,
            }
            (held_tables if obj.status == "held" else tables).append(entry)
        else:
            # figure / scheme / chart / plate / matched-unknown -> figure inventory
            fig_prefix = obj.semantic_kind if obj.semantic_kind in ("scheme", "chart", "plate") else "figure"
            fig_id = _canonical_obj_id(fig_prefix, ref, obj.object_id, used_fig_ids)
            fig_ns = ref.namespace if ref else "main"
            fig_num = ref.number if ref else None
            if fig_num is not None:
                fnum_key = (str(fig_ns), int(fig_num))
                if fnum_key in used_fig_num_keys:
                    fig_num = None
                else:
                    used_fig_num_keys.add(fnum_key)
            for aid in asset_ids:
                if aid not in embedded_ids and "<table" in _live_text(lookup, page, aid).lower():
                    embedded_ids.append(aid)
            for eid in embedded_ids:
                claimed_asset_keys.add((page, str(eid)))
            if not asset_entries and not embedded_ids:
                # Zero silent drop: PDF-only-asset objects with no OCR asset blocks
                # must preserve their formal captions as unmatched_legends.
                for _cap in caps:
                    if _cap.is_formal and _cap.source_block_ids:
                        _ctext = " ".join(
                            _live_text(lookup, int(_cap.page), str(b)) for b in _cap.source_block_ids
                        ).strip() or _cap.text
                        unmatched_legends.append(
                            {
                                "block_id": str(_cap.source_block_ids[0]),
                                "legend_block_id": str(_cap.source_block_ids[0]),
                                "caption_block_id": str(_cap.source_block_ids[0]),
                                "block_ids": [str(b) for b in _cap.source_block_ids],
                                "page": int(_cap.page),
                                "preserve_in_render": True,
                                "reason": "pdf_only_asset_without_ocr_block",
                                "record_id": f"pdf-only-fallback:{_cap.page}:{_cap.caption_id}",
                                "text": _ctext,
                                "caption_text": _ctext,
                            }
                        )
                continue
            entry = {
                "figure_id": fig_id,
                "figure_number": fig_num,
                "figure_namespace": fig_ns,
                "semantic_kind": obj.semantic_kind,
                "kind": obj.semantic_kind,
                "status": obj.status,
                "page": page,
                "legend_page": legend_page,
                "legend_block_id": caption_block_ids[0] if caption_block_ids else "",
                "legend_block_ids": list(caption_block_ids),
                "caption_block_ids": list(caption_block_ids),
                "caption": primary_text,
                "caption_text": caption_text,
                "text": caption_text,
                "display_label": (
                    f"{obj.semantic_kind.capitalize()} {ref.number}"
                    if ref is not None and ref.number is not None
                    else None
                ),
                "matched_assets": asset_entries,
                "asset_block_ids": list(asset_ids),
                "embedded_table_block_ids": list(embedded_ids),
                "inner_text_block_ids": [
                    str(r.block_id)
                    for r in obj.annotations
                    if r.attachment_kind in ("inner_text", "legend_key")
                ],
                "associated_text_block_ids": list(child_ids),
                "consumed_block_ids": list(
                    dict.fromkeys([*(caption_block_ids if legend_page == page else ()), *asset_ids, *child_ids])
                ),
                "render_bbox": render_bbox,
                "confidence": obj.confidence,
            }
            (held_figures if obj.status == "held" else matched_figures).append(entry)

    for rec in graph.unmatched_records:
        if rec.record_kind == "unmatched_caption":
            if not rec.preserve_in_render:
                continue
            _text = " ".join(
                _live_text(lookup, rec.page, str(b)) for b in rec.ocr_block_ids
            )
            _is_table_cap = bool(re.match(r"\s*(table|tab\.?)\b", _text or "", re.I))
            if _is_table_cap:
                unmatched_table_captions.append(
                    {
                        "caption_block_id": rec.ocr_block_ids[0] if rec.ocr_block_ids else "",
                        "block_id": rec.ocr_block_ids[0] if rec.ocr_block_ids else "",
                        "block_ids": list(rec.ocr_block_ids),
                        "page": int(rec.page),
                        "caption_text": _text,
                        "text": _text,
                        "table_number": None,
                        "asset_block_id": None,
                        "asset_bbox": [],
                        "has_asset": False,
                        "segments": [],
                        "note_block_ids": [],
                        "match_status": "unmatched_caption",
                        "preserve_in_render": True,
                        "record_id": rec.record_id,
                        "reason": rec.reason,
                    }
                )
            else:
                unmatched_legends.append(
                    {
                        "block_id": rec.ocr_block_ids[0] if rec.ocr_block_ids else "",
                        "legend_block_id": rec.ocr_block_ids[0] if rec.ocr_block_ids else "",
                        "caption_block_id": rec.ocr_block_ids[0] if rec.ocr_block_ids else "",
                        "block_ids": list(rec.ocr_block_ids),
                        "page": int(rec.page),
                        "preserve_in_render": True,
                        "reason": rec.reason,
                        "record_id": rec.record_id,
                        "text": _text,
                        "caption_text": _text,
                    }
                )

    # Honest conflict accounting over serialized asset claims.
    claims: dict[str, list[str]] = {}
    for fig in matched_figures:
        for aid in fig["asset_block_ids"]:
            claims.setdefault(f"{fig['page']}:{aid}", []).append(str(fig["figure_id"]))
    for tbl in tables:
        for aid in tbl["asset_block_ids"]:
            claims.setdefault(f"{tbl.get('asset_page', tbl['page'])}:{aid}", []).append(str(tbl["table_id"]))
    conflicts = [
        {"asset": key, "owners": sorted(set(owners))}
        for key, owners in sorted(claims.items())
        if len(set(owners)) > 1
    ]
    asset_owners = {
        key: sorted(set(owners))[0] for key, owners in sorted(claims.items())
    }

    figure_inventory: dict[str, Any] = {
        "matched_figures": matched_figures,
        "held_figures": held_figures,
        "ambiguous_figures": [],
        "unmatched_legends": unmatched_legends,
        "rejected_legends": [],
        "unmatched_assets": unmatched_assets_fig,
        "ownership_conflicts": conflicts,
        "ownership_conflicts_count": len(conflicts),
        "asset_owners": asset_owners,
    }
    table_inventory: dict[str, Any] = {
        "tables": tables,
        "segments": all_segments,
        "held_tables": held_tables,
        "unmatched_captions": unmatched_table_captions,
        "unmatched_assets": unmatched_assets_tbl,
        "ownership_conflicts": conflicts,
        "ownership_conflicts_count": len(conflicts),
        "asset_owners": asset_owners,
        "official_table_count": len(
            [t for t in tables if t.get("has_asset") and not t.get("is_continuation")]
        ),
    }
    return figure_inventory, table_inventory

_PROTECTED_HEADING_ROLES = frozenset(
    {
        "section_heading",
        "subsection_heading",
        "sub_subsection_heading",
        "abstract_heading",
        "paper_title",
        "title",
        "backmatter_heading",
        "backmatter_boundary_heading",
        "reference_heading",
    }
)


def commit_voe_graph_to_blocks(
    structured_blocks: list[dict[str, Any]],
    graph: VisualObjectGraph,
    figure_inventory: Mapping[str, Any],
    table_inventory: Mapping[str, Any],
) -> None:
    """Stage 4 single-truth atomic block writeback from VOE VisualObjectGraph.

    Writes ownership strictly from VOE inventories without running legacy
    bbox-union swallowing, preserving Anti-Swallow heading/body invariants
    and eliminating unowned ``figure_inner_text`` leaks.
    """
    by_key: dict[tuple[int, str], dict[str, Any]] = {}
    for blk in structured_blocks:
        bid = blk.get("block_id")
        if bid is None:
            continue
        try:
            pg = int(blk.get("page") or blk.get("page_num") or 1)
        except (TypeError, ValueError):
            pg = 1
        by_key[(pg, str(bid))] = blk

    def _is_heading(blk: Mapping[str, Any]) -> bool:
        r = str(blk.get("role") or "").strip().lower()
        sr = str(blk.get("seed_role") or "").strip().lower()
        return r in _PROTECTED_HEADING_ROLES or sr in _PROTECTED_HEADING_ROLES

    owned_keys: set[tuple[int, str]] = set()

    def _claim(
        pg: int,
        bid: str,
        *,
        family: str,
        owner_id: str,
        owner_role: str,
        new_role: str | None,
        consumed: bool,
    ) -> bool:
        key = (int(pg), str(bid))
        blk = by_key.get(key)
        if blk is None:
            return False
        if owner_role in ("inner_text", "note") and _is_heading(blk):
            return False
        if key in owned_keys and owner_role in ("inner_text", "note"):
            return False
        owned_keys.add(key)
        if new_role and not _is_heading(blk):
            blk["role"] = new_role
        blk["_object_owner_family"] = family
        blk["_object_owner_id"] = owner_id
        blk["_object_owner_role"] = owner_role
        blk["_object_writeback_phase"] = "voe_atomic_commit"
        if consumed:
            blk["_object_consumed"] = True
        elif owner_role == "caption":
            blk.pop("_object_consumed", None)
        return True

    # 1. Commit matched/held figures (assets, captions, inner_text)
    for fig in (
        *(figure_inventory.get("matched_figures") or ()),
        *(figure_inventory.get("held_figures") or ()),
    ):
        if not isinstance(fig, Mapping):
            continue
        fid = str(fig.get("figure_id") or "")
        fpg = int(fig.get("page") or 1)
        lpg = int(fig.get("legend_page") or fpg)
        for ma in fig.get("matched_assets") or ():
            if isinstance(ma, Mapping) and ma.get("block_id") is not None:
                apg = int(ma.get("page") or fpg)
                abid = str(ma["block_id"])
                blk = by_key.get((apg, abid))
                is_html = bool(blk and "<table" in str(blk.get("text") or "").lower())
                _claim(
                    apg,
                    abid,
                    family="figure",
                    owner_id=fid,
                    owner_role="asset",
                    new_role="table_html" if is_html else "figure_asset",
                    consumed=True,
                )
        for ebid in fig.get("embedded_table_block_ids") or ():
            blk = by_key.get((fpg, str(ebid)))
            is_html = bool(blk and "<table" in str(blk.get("text") or "").lower())
            _claim(
                fpg,
                str(ebid),
                family="figure",
                owner_id=fid,
                owner_role="asset",
                new_role="table_html" if is_html else "figure_asset",
                consumed=True,
            )
        cap_ids = list(fig.get("legend_block_ids") or ())
        if not cap_ids and fig.get("legend_block_id"):
            cap_ids = [str(fig["legend_block_id"])]
        for cbid in cap_ids:
            _claim(
                lpg,
                str(cbid),
                family="figure",
                owner_id=fid,
                owner_role="caption",
                new_role="figure_caption",
                consumed=False,
            )
        _rejected_fig_kids: set[str] = set()
        for tbid in (
            *(fig.get("inner_text_block_ids") or ()),
            *(fig.get("associated_text_block_ids") or ()),
        ):
            tbid_s = str(tbid)
            if not _claim(
                fpg,
                tbid_s,
                family="figure",
                owner_id=fid,
                owner_role="inner_text",
                new_role="figure_inner_text",
                consumed=True,
            ):
                blk_t = by_key.get((fpg, tbid_s))
                if blk_t is not None and _is_heading(blk_t):
                    _rejected_fig_kids.add(tbid_s)
        if _rejected_fig_kids and isinstance(fig, dict):
            for _lk in ("inner_text_block_ids", "associated_text_block_ids", "consumed_block_ids"):
                if isinstance(fig.get(_lk), list):
                    fig[_lk] = [x for x in fig[_lk] if str(x) not in _rejected_fig_kids]

    # 2. Commit matched/held tables (assets, captions, notes)
    for tbl in (
        *(table_inventory.get("tables") or ()),
        *(table_inventory.get("held_tables") or ()),
    ):
        if not isinstance(tbl, Mapping):
            continue
        tid = str(tbl.get("table_id") or "")
        tpg = int(tbl.get("page") or 1)
        apg = int(tbl.get("asset_page") or tpg)
        for abid in tbl.get("asset_block_ids") or ():
            blk = by_key.get((apg, str(abid)))
            is_html = bool(blk and "<table" in str(blk.get("text") or "").lower())
            _claim(
                apg,
                str(abid),
                family="table",
                owner_id=tid,
                owner_role="asset",
                new_role="table_html" if is_html else "table_asset",
                consumed=True,
            )
        cap_ids = list(tbl.get("caption_block_ids") or ())
        if not cap_ids and tbl.get("caption_block_id"):
            cap_ids = [str(tbl["caption_block_id"])]
        for cbid in cap_ids:
            _claim(
                tpg,
                str(cbid),
                family="table",
                owner_id=tid,
                owner_role="caption",
                new_role="table_caption",
                consumed=False,
            )
        _rejected_tbl_notes: set[str] = set()
        for nbid in tbl.get("note_block_ids") or ():
            nbid_s = str(nbid)
            if not _claim(
                apg,
                nbid_s,
                family="table",
                owner_id=tid,
                owner_role="note",
                new_role="table_note",
                consumed=True,
            ):
                blk_n = by_key.get((apg, nbid_s))
                if blk_n is not None and _is_heading(blk_n):
                    _rejected_tbl_notes.add(nbid_s)
        if _rejected_tbl_notes and isinstance(tbl, dict):
            for _lk in ("note_block_ids", "consumed_block_ids"):
                if isinstance(tbl.get(_lk), list):
                    tbl[_lk] = [x for x in tbl[_lk] if str(x) not in _rejected_tbl_notes]

    # 2.5 Claim remaining unowned pre-tagged figure_inner_text panel/axis labels
    # sitting inside or tightly adjacent to matched figure assets on the same page
    # (never touching headings or long prose).
    fig_assets_by_page: dict[int, list[tuple[dict[str, Any], list[list[float]]]]] = {}
    for fig in figure_inventory.get("matched_figures") or ():
        if not isinstance(fig, Mapping):
            continue
        by_pg: dict[int, list[list[float]]] = {}
        for ma in fig.get("matched_assets") or ():
            if isinstance(ma, Mapping):
                bb = ma.get("bbox")
                if isinstance(bb, Sequence) and len(bb) >= 4:
                    apg = int(ma.get("page") or fig.get("page") or 1)
                    by_pg.setdefault(apg, []).append([float(bb[0]), float(bb[1]), float(bb[2]), float(bb[3])])
        for apg, bbs in by_pg.items():
            fig_assets_by_page.setdefault(apg, []).append((fig, bbs))  # type: ignore[arg-type]

    def _px_contain_and_gap(
        bb: Sequence[float], ab: Sequence[float], pw: float, ph: float
    ) -> tuple[float, float]:
        ix0, iy0 = max(bb[0], ab[0]), max(bb[1], ab[1])
        ix1, iy1 = min(bb[2], ab[2]), min(bb[3], ab[3])
        inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
        area = max(1e-6, (bb[2] - bb[0]) * (bb[3] - bb[1]))
        dx = max(0.0, max(bb[0] - ab[2], ab[0] - bb[2])) / max(pw, 1.0)
        dy = max(0.0, max(bb[1] - ab[3], ab[1] - bb[3])) / max(ph, 1.0)
        gap = (dx * dx + dy * dy) ** 0.5 if dx and dy else max(dx, dy)
        return inter / area, gap

    for key, blk in by_key.items():
        if key in owned_keys or str(blk.get("role") or "") != "figure_inner_text":
            continue
        if _is_heading(blk):
            continue
        txt = str(blk.get("text") or "").strip()
        bb = blk.get("bbox") or blk.get("block_bbox")
        if len(txt) >= 120 or not isinstance(bb, Sequence) or len(bb) < 4:
            continue
        bf = [float(bb[0]), float(bb[1]), float(bb[2]), float(bb[3])]
        pw = float(blk.get("page_width") or 1000.0)
        ph = float(blk.get("page_height") or 1000.0)
        best_fig: dict[str, Any] | None = None
        best_key: tuple[float, float] | None = None
        for fig, abbs in fig_assets_by_page.get(key[0], ()):
            for ab in abbs:
                cov, gap = _px_contain_and_gap(bf, ab, pw, ph)
                if cov >= 0.20 or gap <= 0.035:
                    cand_k = (-cov, gap)
                    if best_key is None or cand_k < best_key:
                        best_key = cand_k
                        best_fig = fig
        if best_fig is not None:
            fid = str(best_fig.get("figure_id") or "")
            _claim(
                key[0],
                key[1],
                family="figure",
                owner_id=fid,
                owner_role="inner_text",
                new_role="figure_inner_text",
                consumed=True,
            )
            for lst_key in ("inner_text_block_ids", "associated_text_block_ids", "consumed_block_ids"):
                lst = best_fig.setdefault(lst_key, [])
                if isinstance(lst, list) and key[1] not in lst:
                    lst.append(key[1])

    # 3. Clean up any unowned figure_inner_text from pre-match seeding (zero_unowned_inner_text_leak)
    for key, blk in by_key.items():
        if str(blk.get("role") or "") == "figure_inner_text" and key not in owned_keys:
            seed = str(blk.get("seed_role") or "").strip()
            txt = str(blk.get("text") or "").strip()
            if seed and seed != "figure_inner_text" and seed != "unknown_structural":
                blk["role"] = seed
            elif len(txt) >= 35:
                blk["role"] = "body_paragraph"
            else:
                blk["role"] = "noise"
    _ = graph
