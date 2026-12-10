"""5-pass table association pipeline with bipartite matching, vector/ML rescue, and normalized note attachment."""

from __future__ import annotations

import re
from typing import Any

from paperforge_ocr.association._helpers import (
    bp_table_anchor_pages,
    infer_page_dims,
    resolve_arbiter_method,
    resource_page,
    vec_count_h_rules_in_box,
    vec_overlaps_table_band,
)
from paperforge_ocr.association.pairing.solver import solve_optimal_bipartite_assignment
from paperforge_ocr.association.pairing.types import ClaimProposal, PassReport, ResourceRef
from paperforge_ocr.association.tables.scoring import (
    _TABLE_PREFIX_PATTERN,
    assign_deterministic_table_ids,
    score_table_match,
    table_has_rotated_content,
)
from paperforge_ocr.evidence.blueprint import norm_box

_RE_TABLE_NOTE_PREFIX = re.compile(
    r"^\s*(?:notes?\b[:.\s]|abbreviations?\b[:.\s]|sources?\b[:.\s]|"
    r"[*†‡§¶]|\$?\^\{?[*†‡§a-zA-Z0-9]+\}?\$?|[a-z]\s+[A-Z])",
    re.I,
)

_NOTE_EXCLUDED_ROLES = frozenset(
    {
        "noise",
        "page_footer",
        "page_header",
        "frontmatter_noise",
        "table_caption",
        "table_caption_candidate",
        "table_asset",
        "table_html",
        "media_asset",
        "figure_asset",
        "figure_caption",
        "figure_caption_candidate",
        "section_heading",
        "subsection_heading",
        "sub_subsection_heading",
        "reference_heading",
        "reference_item",
        "backmatter_heading",
        "display_formula",
    }
)


def _find_table_caption_continuation(
    caption: dict[str, Any], structured_blocks: list[dict[str, Any]]
) -> dict[str, Any] | None:
    caption_bbox = caption.get("bbox") or [0, 0, 0, 0]
    caption_page = resource_page(caption)
    next_idx = None
    for i, block in enumerate(structured_blocks):
        if resource_page(block) == caption_page and block.get("block_id") == caption.get("block_id"):
            next_idx = i + 1
            break
    if next_idx is None or next_idx >= len(structured_blocks):
        return None

    next_block = structured_blocks[next_idx]
    if resource_page(next_block) != caption_page:
        return None
    bbox = next_block.get("bbox") or [0, 0, 0, 0]
    if len(caption_bbox) < 4 or len(bbox) < 4:
        return None

    ph = float(caption.get("page_height") or next_block.get("page_height") or 1600.0)
    pw = float(caption.get("page_width") or next_block.get("page_width") or 1200.0)
    max_v_gap = max(25.0, ph * 0.016) if ph > 10.0 else 0.016
    if bbox[1] - caption_bbox[3] > max_v_gap:
        return None

    next_text = str(next_block.get("text", "") or "")
    if next_text.lower().startswith(("fig", "figure", "scheme", "plate")):
        return None
    if next_text.strip().lower().startswith("<table"):
        return None

    x_overlap = max(0.0, min(caption_bbox[2], bbox[2]) - max(caption_bbox[0], bbox[0]))
    min_w = max(1e-6, min(caption_bbox[2] - caption_bbox[0], bbox[2] - bbox[0]))
    if x_overlap < min_w * 0.5:
        left_delta_tol = max(40.0, pw * 0.034) if pw > 10.0 else 0.034
        if abs(caption_bbox[0] - bbox[0]) >= left_delta_tol:
            return None
    return next_block


def _materialize_table_caption(
    caption: dict[str, Any], continuation: dict[str, Any] | None
) -> tuple[dict[str, Any], list[str]]:
    consumed_ids = [str(caption.get("block_id", ""))]
    if continuation is None:
        return caption, consumed_ids
    merged = dict(caption)
    cont_text = str(continuation.get("text", "") or "").strip()
    marker_match = _TABLE_PREFIX_PATTERN.match(cont_text)
    if marker_match is not None:
        cont_text = cont_text[marker_match.end() :].lstrip(" .:-\n\t")
    merged["text"] = ((merged.get("text", "") or "").strip() + " " + cont_text).strip()
    consumed_ids.append(str(continuation.get("block_id", "")))
    return merged, consumed_ids


def _bare_table_tie_break(
    score: dict[str, Any], caption: dict[str, Any], asset: dict[str, Any]
) -> tuple[float, float, float]:
    cb = caption.get("bbox") or [0, 0, 0, 0]
    ab = asset.get("bbox") or [0, 0, 0, 0]
    x_overlap = min(cb[2], ab[2]) - max(cb[0], ab[0]) if len(cb) >= 4 and len(ab) >= 4 else 0.0
    below_gap = max(0.0, ab[1] - cb[3]) if len(cb) >= 4 and len(ab) >= 4 else 9999.0
    return (float(score.get("score", 0.0)), float(x_overlap), -float(below_gap))


def _score_candidate_assets(
    page_assets: list[tuple[int, dict[str, Any]]],
    caption: dict[str, Any],
    *,
    is_continuation: bool,
) -> list[tuple[int, dict[str, Any], dict[str, Any]]]:
    scored = [
        (i, asset, score_table_match(caption, asset, is_continuation=is_continuation))
        for i, asset in page_assets
    ]
    scored.sort(key=lambda item: item[2].get("score", 0.0), reverse=True)
    return scored


def _looks_like_body_text_below_table(block: dict[str, Any], table_bbox: list[float]) -> bool:
    """Exclude full-width multi-sentence prose blocks below a table unless explicitly marked as a note."""
    bbox = block.get("bbox") or [0, 0, 0, 0]
    if len(bbox) < 4 or len(table_bbox) < 4:
        return False
    text = str(block.get("text", "") or "").strip()
    if _RE_TABLE_NOTE_PREFIX.match(text):
        return False
    block_width = float(bbox[2] - bbox[0])
    table_width = max(1e-6, float(table_bbox[2] - table_bbox[0]))
    words = text.split()
    sentence_like = text.count(". ") >= 2 or (len(words) >= 18 and text.endswith("."))
    if block_width >= table_width * 0.9 and len(words) >= 12:
        return True
    return sentence_like and str(block.get("role", "") or "") == "body_paragraph"


def _table_note_falls_into_page_footnote_prior(
    note_bbox: list[float], page: int, prior_by_page: dict[int, float]
) -> bool:
    if page not in prior_by_page or len(note_bbox) < 4:
        return False
    return float(note_bbox[1]) >= float(prior_by_page[page])


def _is_table_note_candidate(
    block: dict[str, Any],
    asset_bbox: list[float],
    *,
    page_width: float,
    page_height: float,
) -> tuple[bool, str]:
    """Page-normalized table-note geometry & role classifier (replaces <120 char / 100px heuristic)."""
    brole = str(block.get("role", "") or "")
    braw_label = str(block.get("raw_label", "") or "").strip()
    btext = str(block.get("text", "") or "").strip()
    if not btext:
        return False, ""

    bbbox = block.get("bbox") or [0, 0, 0, 0]
    if len(bbbox) < 4 or len(asset_bbox) < 4:
        return False, "invalid_bbox"

    asset_bottom = float(asset_bbox[3])
    ph = max(1e-6, float(page_height))
    pw = max(1e-6, float(page_width))
    # Normalized vertical window: up to 8% of page height below table bottom (with tiny 0.5% overlap tol)
    min_y = asset_bottom - ph * 0.005
    max_y = asset_bottom + ph * 0.08
    if float(bbbox[1]) < min_y or float(bbbox[1]) > max_y:
        return False, "outside_vertical_range"

    if brole == "footnote" or braw_label == "vision_footnote":
        return True, ""

    if brole in _NOTE_EXCLUDED_ROLES:
        return False, ""

    # Require horizontal alignment with the table band
    x_ov = max(0.0, min(float(bbbox[2]), float(asset_bbox[2])) - max(float(bbbox[0]), float(asset_bbox[0])))
    min_w = max(1e-6, min(float(bbbox[2]) - float(bbbox[0]), float(asset_bbox[2]) - float(asset_bbox[0])))
    left_aligned = abs(float(bbbox[0]) - float(asset_bbox[0])) <= pw * 0.05
    if (x_ov / min_w) < 0.4 and not left_aligned:
        return False, "outside_horizontal_alignment"

    if _RE_TABLE_NOTE_PREFIX.match(btext) and len(btext) <= 600:
        return True, ""

    # Compact non-prose note (normalized width/length without brittle 120-char cutoff)
    if len(btext) <= 220 and brole != "body_paragraph":
        return True, ""

    if len(btext) <= 180 and not _looks_like_body_text_below_table(block, asset_bbox):
        return True, ""

    return False, ""


class TableWeakCaptionRecoveryPass:
    """Merge split/truncated table captions and hold unbacked validation-first candidates."""

    name = "table_weak_caption_recovery"

    def run(self, state: Any) -> PassReport:
        report = PassReport(pass_name=self.name)
        for record in state.candidate_index.caption_records:
            if not record["is_weak_truncated"]:
                continue
            caption = record["caption"]
            continuation = _find_table_caption_continuation(caption, state.corpus.blocks)
            materialized, continuation_ids = _materialize_table_caption(caption, continuation)
            record["caption"] = materialized
            record["caption_text"] = str(materialized.get("text", "") or "")
            record["continuation_ids"] = continuation_ids
            if continuation_ids:
                parent_page = resource_page(caption)
                for other_record in state.candidate_index.caption_records:
                    if other_record is record:
                        continue
                    if str(other_record.get("caption_block_id", "")) not in continuation_ids:
                        continue
                    if resource_page(other_record["caption"]) != parent_page:
                        continue
                    other_record["status"] = "merged_into_parent"
                    other_record["merged_into_caption_block_id"] = record["caption_block_id"]
            if record["is_validation_first_candidate"]:
                cp = resource_page(caption) or 0
                same_page_assets = state.candidate_index.assets_by_page.get(cp, [])
                if not same_page_assets:
                    record["status"] = "held"
                    held_count = len([r for r in state.candidate_index.caption_records if r.get("status") == "held"])
                    record["held_table"] = {
                        "table_id": f"held_table_{held_count + 1:03d}",
                        "caption_block_id": record["caption_block_id"],
                        "page": cp,
                        "caption_text": record["caption_text"],
                        "table_number": record["table_number"],
                        "formal_table_number": record["formal_table_number"],
                        "hold_reason": "insufficient_caption_evidence",
                        "zone": caption.get("zone", ""),
                        "style_family": caption.get("style_family", ""),
                        "marker_signature": caption.get("marker_signature", {}),
                    }
        return report


_INTERVENING_ROLES = frozenset(
    {
        "body_paragraph",
        "table_caption",
        "table_caption_candidate",
        "figure_caption",
        "figure_caption_candidate",
        "section_heading",
        "subsection_heading",
        "sub_subsection_heading",
    }
)


def _table_family_key(asset: dict[str, Any]) -> str:
    hint = str(asset.get("asset_family_hint") or "")
    raw = str(asset.get("raw_label", "") or "").strip().lower()
    role = str(asset.get("role") or "").strip()
    if hint == "table_like" or raw in {"table", "table_image"} or role in {"table_html", "table_asset"}:
        return "table"
    if hint == "ambiguous" or role == "media_asset" or raw == "image":
        return "media"
    return hint or raw or role


def _x_overlap_ratio(a: list[float], b: list[float]) -> float:
    if len(a) < 4 or len(b) < 4:
        return 0.0
    overlap = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    return overlap / max(1e-6, min(a[2] - a[0], b[2] - b[0]))

def _is_native_table_like(asset: dict[str, Any]) -> bool:
    raw = str(asset.get("raw_label", "") or "").strip().lower()
    role = str(asset.get("role", "") or "").strip()
    return (
        raw in {"table", "table_image"}
        or role in {"table_html", "table_asset"}
        or asset.get("asset_family_hint") == "table_like"
    )


def _passes_hybrid_precision_gate(asset: dict[str, Any], arb_hybrid: bool) -> bool:
    if not arb_hybrid:
        return True
    if _is_native_table_like(asset):
        return True
    raw_p = asset.get("asset_is_table")
    p_tbl = float(raw_p) if isinstance(raw_p, (int, float)) and not isinstance(raw_p, bool) else 0.0
    if p_tbl >= 0.72:
        return True
    return bool(asset.get("_has_vector_table") and p_tbl >= 0.45)


def _attach_continuation_segments(state: Any, match: dict[str, Any], primary_asset: dict[str, Any]) -> int:
    """Attach directly-below same-page continuation table segments; claim each in ledger."""
    attached = 0
    _arb = getattr(state, "arbiter", None)
    _arb_hybrid = _arb is not None and getattr(_arb, "mode", "off") == "hybrid"
    asset_page = resource_page(primary_asset) or 0
    caption_page = int(match.get("page") or resource_page(match) or 0)
    owner = ResourceRef(
        kind="legend",
        page=caption_page,
        block_id=str(match.get("caption_block_id", "")),
        figure_no=match.get("formal_table_number"),
    )
    current_bbox = list(primary_asset.get("bbox") or [])
    current_asset = primary_asset
    ph = float(primary_asset.get("page_height") or 1600.0)
    while len(current_bbox) >= 4:
        best: dict[str, Any] | None = None
        best_key: tuple[float, str] | None = None
        for _, cand in state.candidate_index.assets_by_page.get(asset_page, []):
            if str(cand.get("block_id", "")) == str(current_asset.get("block_id", "")):
                continue
            if state.ledger.owner_of_asset(page=asset_page, block_id=str(cand.get("block_id", ""))) is not None:
                continue
            cb = cand.get("bbox") or []
            if len(cb) < 4:
                continue
            gap = float(cb[1]) - float(current_bbox[3])
            max_gap = ph * 0.06 if ph > 10.0 else 0.06
            if gap < -0.01 * (ph if ph > 10.0 else 1.0) or gap > max_gap:
                continue
            if _x_overlap_ratio(current_bbox, cb) < 0.60:
                continue
            if _table_family_key(cand) != _table_family_key(current_asset):
                continue
            if _arb_hybrid and not _passes_hybrid_precision_gate(cand, True):
                continue
            intervening = False
            for blk in state.corpus.blocks:
                if (resource_page(blk) or 0) != asset_page:
                    continue
                if str(blk.get("block_id", "")) in {
                    str(current_asset.get("block_id", "")),
                    str(cand.get("block_id", "")),
                }:
                    continue
                if str(blk.get("role") or "") not in _INTERVENING_ROLES and str(blk.get("role_candidate") or "") not in _INTERVENING_ROLES:
                    continue
                bb = blk.get("bbox") or []
                if len(bb) < 4:
                    continue
                if float(bb[3]) > float(current_bbox[3]) and float(bb[1]) < float(cb[1]) and _x_overlap_ratio(current_bbox, bb) > 0:
                    intervening = True
                    break
            if intervening:
                continue
            key = (gap, str(cand.get("block_id", "")))
            if best_key is None or key < best_key:
                best_key = key
                best = cand
        if best is None:
            break
        asset_ref = ResourceRef(kind="asset", page=asset_page, block_id=str(best.get("block_id", "")))
        if state.ledger.try_claim_assets([asset_ref], owner=owner, reason="table_multi_segment") is not None:
            break
        match.setdefault("segments", []).append(
            {
                "page": asset_page,
                "asset_block_id": best.get("block_id", ""),
                "asset_bbox": best.get("bbox", [0, 0, 0, 0]),
                "is_continuation": bool(match.get("is_continuation")),
            }
        )
        consumed = match.setdefault("consumed_block_ids", [])
        if str(best.get("block_id", "")) not in {str(c) for c in consumed}:
            consumed.append(best.get("block_id", ""))
        attached += 1
        current_asset = best
        current_bbox = list(best.get("bbox") or [])
    return attached


def _persist_rescued_assets(state: Any, page: int, rescued: list[dict[str, Any]]) -> None:
    """Persist ML/vector-rescued image assets into candidate_index for later passes."""
    existing = state.candidate_index.assets_by_page.setdefault(page, [])
    known = {str(a.get("block_id", "")) for _, a in existing}
    next_idx = max((idx for idx, _ in existing), default=-1) + 1
    for asset in rescued:
        bid = str(asset.get("block_id", ""))
        if bid in known:
            continue
        existing.append((next_idx, asset))
        known.add(bid)
        next_idx += 1

def _score_hybrid_table_assets(state: Any, arbiter: Any) -> None:
    score_tbl_fn = resolve_arbiter_method(arbiter, "score_assets_is_table_batch")
    if score_tbl_fn is None:
        return
    get_vl = resolve_arbiter_method(arbiter, "get_page_vector_layout")
    get_bp = resolve_arbiter_method(arbiter, "get_blueprint")
    anchors = bp_table_anchor_pages(get_bp()) if get_bp is not None else {}
    candidate_pages: set[int] = set()
    for record in state.candidate_index.caption_records:
        if record.get("status") != "pending":
            continue
        cp = resource_page(record["caption"]) or 0
        candidate_pages.update({cp - 1, cp, cp + 1})
        ftn = record.get("formal_table_number")
        anchor_pg = anchors.get(int(ftn)) if (anchors and ftn is not None) else None
        if anchor_pg is not None and anchor_pg >= 1:
            candidate_pages.add(int(anchor_pg))
    for pg in sorted(p for p in candidate_pages if p >= 1):
        pg_all = [b for b in state.corpus.blocks if resource_page(b) == pg]
        if not pg_all:
            continue
        cand_imgs = [
            b
            for b in pg_all
            if str(b.get("raw_label", "") or "").lower() in {"image", "figure", "chart"}
            and str(b.get("role", "") or "") in {"media_asset", "figure_asset"}
            and not b.get("_non_body_media")
            and b.get("asset_family_hint") != "table_like"
            and not b.get("_asset_is_table_scored")
            and state.ledger.owner_of_asset(page=pg, block_id=str(b.get("block_id", ""))) is None
        ]
        if not cand_imgs:
            continue
        vl = get_vl(pg) if get_vl is not None else None
        tbl_probs = score_tbl_fn(pg, cand_imgs, pg_all, vlayout=vl)
        if tbl_probs is None:
            continue
        fpw, fph = infer_page_dims(pg_all)
        rescued: list[dict[str, Any]] = []
        for ci, img_blk in enumerate(cand_imgs):
            p_tbl = float(tbl_probs[ci]) if len(tbl_probs) > ci else 0.0
            nb = norm_box(img_blk, fpw, fph)
            has_vec_tbl = bool(vl is not None and (vec_overlaps_table_band(vl, nb) or vec_count_h_rules_in_box(vl, nb) >= 2))
            img_blk["_asset_is_table_scored"] = True
            img_blk["asset_is_table"] = p_tbl
            img_blk["_has_vector_table"] = has_vec_tbl
            if p_tbl >= 0.72 or (has_vec_tbl and p_tbl >= 0.45):
                img_blk["asset_family_hint"] = "table_like"
                img_blk["asset_family_confidence"] = round(max(p_tbl, 0.75 if has_vec_tbl else p_tbl), 4)
                img_blk["asset_family_evidence"] = ["arbiter_image_table"] + (["pdf_vector_table_band"] if has_vec_tbl else [])
                rescued.append(img_blk)
        if rescued:
            _persist_rescued_assets(state, pg, rescued)


class TableSamePagePass:
    """Match table captions to same-page HTML or ML/vector-rescued image tables."""

    name = "table_same_page"

    def _emit_match(
        self, state: Any, report: PassReport, record: dict[str, Any], top_asset: dict[str, Any], top_score: dict[str, Any]
    ) -> bool:
        caption_page = resource_page(record["caption"]) or 0
        asset_page = resource_page(top_asset) or 0
        owner = ResourceRef(
            kind="legend",
            page=caption_page,
            block_id=record["caption_block_id"],
            figure_no=record["formal_table_number"],
        )
        asset_ref = ResourceRef(
            kind="asset", page=asset_page, block_id=str(top_asset.get("block_id", ""))
        )
        conflict = state.ledger.try_claim_assets([asset_ref], owner=owner, reason=self.name)
        if conflict is not None:
            report.conflicts.append(conflict)
            return False
        match_status = "matched" if top_score.get("score", 0.0) >= 0.6 else "matched_low_confidence"
        state.accept_match(
            ClaimProposal(
                pass_name=self.name,
                figure_no=record["formal_table_number"],
                claim_type="match",
                legends=[owner],
                assets=[asset_ref],
                groups=[],
                texts=[],
                confidence=float(top_score.get("score", 0.0)),
                evidence_rank=0,
                reason=self.name,
                entity_family="table",
            ),
            {
                "caption_block_id": record["caption_block_id"],
                "page": caption_page,
                "caption_text": record["caption_text"],
                "table_number": record["table_number"],
                "formal_table_number": record["formal_table_number"],
                "table_namespace": record.get("table_namespace") or "main",
                "asset_block_id": top_asset.get("block_id", ""),
                "asset_bbox": top_asset.get("bbox", [0, 0, 0, 0]),
                "assistive_text": str(top_asset.get("text", "") or ""),
                "truth_source": "image",
                "has_asset": True,
                "segments": [
                    {
                        "page": asset_page,
                        "asset_block_id": top_asset.get("block_id", ""),
                        "asset_bbox": top_asset.get("bbox", [0, 0, 0, 0]),
                        "is_continuation": record["is_continuation"],
                    }
                ],
                "note_block_ids": [],
                "note_texts": [],
                "note_bboxes": [],
                "note_band_bbox": [],
                "note_match_reason": "",
                "note_confidence": 0.0,
                "bridge_block_ids": [],
                "consumed_block_ids": [
                    record["caption_block_id"],
                    top_asset.get("block_id", ""),
                    *record.get("continuation_ids", []),
                ],
                "is_continuation": record["is_continuation"],
                "continuation_of": None,
                "match_status": match_status,
                "candidate_assets": record["candidate_assets"],
                "match_score": top_score,
                "render_bbox": None,
                "render_rotation_deg": 0,
                "asset_family_hint": top_asset.get("asset_family_hint"),
                "asset_family_confidence": top_asset.get("asset_family_confidence"),
                "asset_family_evidence": top_asset.get("asset_family_evidence"),
            },
        )
        record["status"] = "matched"
        return True

    def run(self, state: Any) -> PassReport:
        report = PassReport(pass_name=self.name)
        arbiter = getattr(state, "arbiter", None)
        arb_hybrid = arbiter is not None and getattr(arbiter, "mode", "off") == "hybrid"

        # Persist ML/vector-rescued image tables first so bipartite + adjacent passes see them.
        if arb_hybrid:
            _score_hybrid_table_assets(state, arbiter)

        # Global bipartite per page for ALL configurations (1xN, Nx1, NxM), hybrid or not.
        pending_by_page: dict[int, list[dict[str, Any]]] = {}
        for record in state.candidate_index.caption_records:
            if record.get("status") == "pending":
                pending_by_page.setdefault(resource_page(record["caption"]) or 0, []).append(record)

        for pg, pg_records in pending_by_page.items():
            avail_assets = [
                (idx, asset)
                for idx, asset in state.candidate_index.assets_by_page.get(pg, [])
                if state.ledger.owner_of_asset(page=pg, block_id=str(asset.get("block_id", ""))) is None
                and _passes_hybrid_precision_gate(asset, arb_hybrid)
            ]
            if not pg_records or not avail_assets:
                continue
            pg_records_sorted = sorted(
                pg_records, key=lambda r: float((r["caption"].get("bbox") or [0, 0, 0, 0])[1])
            )
            weights: dict[tuple[int, int], float] = {}
            score_lookup: dict[tuple[int, int], dict[str, Any]] = {}
            ml_pairs: list[tuple[int, int, float, dict[str, Any], dict[str, Any]]] = []
            for ci, rec in enumerate(pg_records_sorted):
                cap = rec["caption"]
                cbb = cap.get("bbox") or [0, 0, 0, 0]
                cap_y1 = float(cbb[3]) if len(cbb) >= 4 else 0.0
                next_cap_y0 = (
                    float((pg_records_sorted[ci + 1]["caption"].get("bbox") or [0, 0, 0, 0])[1])
                    if ci + 1 < len(pg_records_sorted)
                    else 1e9
                )
                scored = _score_candidate_assets(avail_assets, cap, is_continuation=rec["is_continuation"])
                scored_by_bid = {str(a.get("block_id", "")): sc for _, a, sc in scored}
                rec["candidate_assets"] = [
                    {"asset_block_id": asset.get("block_id", ""), "match_score": sc} for _, asset, sc in scored[:3]
                ]
                ph = float(cap.get("page_height") or 1600.0)
                band_pad_top = max(15.0, ph * 0.01) if ph > 10.0 else 0.01
                band_pad_bot = max(10.0, ph * 0.006) if ph > 10.0 else 0.006
                for ai, (_orig_idx, asset) in enumerate(avail_assets):
                    sc = scored_by_bid.get(str(asset.get("block_id", "")))
                    if not sc:
                        continue
                    base = float(sc.get("score", 0.0))
                    if base < 0.40:
                        continue
                    abb = asset.get("bbox") or [0, 0, 0, 0]
                    ay0 = float(abb[1]) if len(abb) >= 4 else 0.0
                    in_own_band = (cap_y1 - band_pad_top) <= ay0 < (next_cap_y0 + band_pad_bot)
                    tie_adj = 0.0
                    if rec.get("is_weak_explicit_caption"):
                        tie_adj = 0.001 * float(_bare_table_tie_break(sc, cap, asset)[1])
                    weights[(ci, ai)] = base + (0.12 if in_own_band else 0.0) + tie_adj
                    score_lookup[(ci, ai)] = sc
                    ml_pairs.append((ci, ai, base, cap, asset))
            if arb_hybrid and ml_pairs:
                ml_fn = resolve_arbiter_method(arbiter, "score_table_caption_match_batch")
                if ml_fn is not None:
                    pg_blocks = [b for b in state.corpus.blocks if resource_page(b) == pg]
                    ml_probs = ml_fn(pg, [(cap0, [asset0]) for _, _, _, cap0, asset0 in ml_pairs], pg_blocks)
                    if ml_probs is not None:
                        for (ci, ai, base, _cap0, _asset0), p_ml in zip(ml_pairs, ml_probs, strict=False):
                            if not isinstance(p_ml, (int, float)) or isinstance(p_ml, bool):
                                continue
                            fused = 0.45 * base + 0.55 * float(p_ml)
                            weights[(ci, ai)] += fused - base
                            sc = score_lookup[(ci, ai)]
                            sc["score"] = fused
                            ev = sc.setdefault("evidence", [])
                            if isinstance(ev, list):
                                ev.append("arbiter_table_caption_match")
            assignment = solve_optimal_bipartite_assignment(
                len(pg_records_sorted), len(avail_assets), weights, min_weight=0.40
            )
            emitted_pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
            for ci, ai, _w in assignment:
                rec = pg_records_sorted[ci]
                _, asset = avail_assets[ai]
                if self._emit_match(state, report, rec, asset, score_lookup[(ci, ai)]) and state.matches:
                    emitted_pairs.append((state.matches[-1], asset))
            for match_entry, primary_asset in emitted_pairs:
                _attach_continuation_segments(state, match_entry, primary_asset)
        # Continuation captions with no same-page asset attach to same-page parent (not terminal).
        for record in state.candidate_index.caption_records:
            if record.get("status") != "pending":
                continue
            caption_page = resource_page(record["caption"]) or 0
            page_assets = [
                a
                for _, a in state.candidate_index.assets_by_page.get(caption_page, [])
                if state.ledger.owner_of_asset(page=caption_page, block_id=str(a.get("block_id", ""))) is None
            ]
            if arb_hybrid and not page_assets and record["is_continuation"] and record["formal_table_number"] is not None:
                same_pg_parent = next(
                    (
                        m
                        for m in state.matches
                        if resource_page(m) == caption_page
                        and m.get("formal_table_number") == record["formal_table_number"]
                        and m.get("has_asset")
                    ),
                    None,
                )
                if same_pg_parent is not None:
                    same_pg_parent.setdefault("consumed_block_ids", []).append(record["caption_block_id"])
                    record["status"] = "matched"
            # ponytail: unresolved records stay pending for TableAdjacentPagePass; never terminal ambiguous here.

        assign_deterministic_table_ids(state.matches, sort_tables=True)
        return report


class TableAdjacentPagePass:
    """Match remaining table captions against adjacent pages and PDF named destinations."""

    name = "table_adjacent_page"

    def run(self, state: Any) -> PassReport:
        report = PassReport(pass_name=self.name)
        arbiter = getattr(state, "arbiter", None)
        arb_hybrid = arbiter is not None and getattr(arbiter, "mode", "off") == "hybrid"
        get_bp = resolve_arbiter_method(arbiter, "get_blueprint")
        bp_obj = get_bp() if (arb_hybrid and get_bp is not None) else None
        pdf_tbl_anchors = bp_table_anchor_pages(bp_obj)

        pending = [r for r in state.candidate_index.caption_records if r.get("status") == "pending"]
        if not pending:
            assign_deterministic_table_ids(state.matches, sort_tables=True)
            return report
        if arb_hybrid:
            _score_hybrid_table_assets(state, arbiter)
        # Global left order: table number (monotonic preference), then page/y.
        pending_sorted = sorted(
            pending,
            key=lambda r: (
                r.get("formal_table_number") if r.get("formal_table_number") is not None else 10**9,
                resource_page(r["caption"]) or 0,
                float((r["caption"].get("bbox") or [0, 0, 0, 0])[1] if len(r["caption"].get("bbox") or []) >= 4 else 0.0),
                str(r.get("caption_block_id", "")),
            ),
        )
        # Global right pool: unclaimed assets on any relevant adjacent/anchor page.
        relevant_pages: set[int] = set()
        anchor_by_key: dict[tuple[int, str], int | None] = {}
        for rec in pending_sorted:
            cp = resource_page(rec["caption"]) or 0
            relevant_pages.update({cp - 1, cp, cp + 1})
            ftn = rec.get("formal_table_number")
            anchor_pg = pdf_tbl_anchors.get(int(ftn)) if (ftn is not None and pdf_tbl_anchors) else None
            anchor_by_key[(cp, str(rec.get("caption_block_id", "")))] = anchor_pg
            if anchor_pg is not None and anchor_pg >= 1:
                relevant_pages.add(int(anchor_pg))
        right_assets: list[tuple[int, dict[str, Any]]] = []
        seen_right: set[tuple[int, str]] = set()
        for pg in sorted(p for p in relevant_pages if p >= 1):
            for idx, asset in state.candidate_index.assets_by_page.get(pg, []):
                key = (pg, str(asset.get("block_id", "")))
                if key in seen_right:
                    continue
                if state.ledger.owner_of_asset(page=pg, block_id=key[1]) is not None:
                    continue
                if not _passes_hybrid_precision_gate(asset, arb_hybrid):
                    continue
                seen_right.add(key)
                right_assets.append((idx, asset))
        right_assets_sorted = sorted(
            right_assets,
            key=lambda ia: (
                resource_page(ia[1]) or 0,
                float((ia[1].get("bbox") or [0, 0, 0, 0])[1] if len(ia[1].get("bbox") or []) >= 4 else 0.0),
                float((ia[1].get("bbox") or [0, 0, 0, 0])[0] if len(ia[1].get("bbox") or []) >= 4 else 0.0),
                str(ia[1].get("block_id", "")),
            ),
        )
        weights: dict[tuple[int, int], float] = {}
        score_lookup: dict[tuple[int, int], dict[str, Any]] = {}
        n_left, n_right = len(pending_sorted), len(right_assets_sorted)
        for ci, record in enumerate(pending_sorted):
            caption = record["caption"]
            caption_page = resource_page(caption) or 0
            anchor_pg = anchor_by_key.get((caption_page, str(record.get("caption_block_id", ""))))
            cand_pages = {caption_page - 1, caption_page, caption_page + 1}
            if anchor_pg is not None:
                cand_pages.add(int(anchor_pg))
            scored_all: list[dict[str, Any]] = []
            for ai, (_idx, asset) in enumerate(right_assets_sorted):
                a_page = resource_page(asset) or 0
                if a_page not in cand_pages:
                    continue
                sc = score_table_match(caption, asset, is_continuation=record["is_continuation"])
                if anchor_pg is not None and a_page == anchor_pg:
                    sc["score"] = min(float(sc.get("score", 0.0)) + 0.12, 1.0)
                    sc.setdefault("evidence", []).append("pdf_named_dest_table_anchor")
                if a_page == caption_page - 1:
                    ab = asset.get("bbox") or [0, 0, 0, 0]
                    cb = caption.get("bbox") or [0, 0, 0, 0]
                    if len(ab) >= 4 and len(cb) >= 4:
                        x_ratio = _x_overlap_ratio(cb, ab)
                        page_h = max(state.corpus.page_max_y.values()) if state.corpus.page_max_y else 1.0
                        if x_ratio >= 0.5 and float(ab[3]) >= page_h * 0.85 and float(cb[1]) <= page_h * 0.15:
                            sc["score"] = min(float(sc.get("score", 0.0)) + 0.15, 1.0)
                            sc.setdefault("evidence", []).append("continuation_geometry_elevation")
                scored_all.append({"asset_block_id": asset.get("block_id", ""), "match_score": sc})
                base = float(sc.get("score", 0.0))
                if base < 0.35:
                    continue
                # Monotonic ordering preference (soft): normalized ranks should roughly agree.
                order_adj = 0.0
                if n_left > 1 and n_right > 1:
                    order_adj = -0.05 * abs(ci / (n_left - 1) - ai / (n_right - 1))
                weights[(ci, ai)] = base + order_adj
                score_lookup[(ci, ai)] = sc
            scored_all.sort(key=lambda d: float((d["match_score"] or {}).get("score", 0.0)), reverse=True)
            record["candidate_assets"] = scored_all[:3]

        assignment = solve_optimal_bipartite_assignment(n_left, n_right, weights, min_weight=0.40)
        assigned_left: set[int] = set()
        emitted_adj_pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
        for ci, ai, _w in assignment:
            _, top_asset = right_assets_sorted[ai]
            top_score = score_lookup[(ci, ai)]
            caption_page = resource_page(record["caption"]) or 0
            asset_page = resource_page(top_asset) or 0
            owner = ResourceRef(
                kind="legend", page=caption_page, block_id=record["caption_block_id"], figure_no=record["formal_table_number"]
            )
            asset_ref = ResourceRef(kind="asset", page=asset_page, block_id=str(top_asset.get("block_id", "")))
            conflict = state.ledger.try_claim_assets([asset_ref], owner=owner, reason=self.name)
            if conflict is not None:
                report.conflicts.append(conflict)
                continue
            match_status = "matched" if top_score.get("score", 0.0) >= 0.6 else "matched_low_confidence"
            continuation_of = None
            if record["is_continuation"] and record["formal_table_number"] is not None:
                for existing in state.matches:
                    if existing.get("formal_table_number") == record["formal_table_number"] and not existing.get(
                        "is_continuation"
                    ):
                        continuation_of = record["formal_table_number"]
                        break
            state.accept_match(
                ClaimProposal(
                    pass_name=self.name,
                    figure_no=record["formal_table_number"],
                    claim_type="match",
                    legends=[owner],
                    assets=[asset_ref],
                    groups=[],
                    texts=[],
                    confidence=float(top_score.get("score", 0.0)),
                    evidence_rank=1,
                    reason=self.name,
                    entity_family="table",
                ),
                {
                    "caption_block_id": record["caption_block_id"],
                    "page": caption_page,
                    "caption_text": record["caption_text"],
                    "table_number": record["table_number"],
                    "formal_table_number": record["formal_table_number"],
                    "table_namespace": record.get("table_namespace") or "main",
                    "asset_block_id": top_asset.get("block_id", ""),
                    "asset_page": asset_page,
                    "asset_bbox": top_asset.get("bbox", [0, 0, 0, 0]),
                    "assistive_text": str(top_asset.get("text", "") or ""),
                    "truth_source": "image",
                    "has_asset": True,
                    "segments": [
                        {
                            "page": asset_page,
                            "asset_block_id": top_asset.get("block_id", ""),
                            "asset_bbox": top_asset.get("bbox", [0, 0, 0, 0]),
                            "is_continuation": record["is_continuation"],
                        }
                    ],
                    "note_block_ids": [],
                    "note_texts": [],
                    "note_bboxes": [],
                    "note_band_bbox": [],
                    "note_match_reason": "",
                    "note_confidence": 0.0,
                    "bridge_block_ids": [],
                    "consumed_block_ids": [
                        record["caption_block_id"],
                        top_asset.get("block_id", ""),
                        *record.get("continuation_ids", []),
                    ],
                    "is_continuation": record["is_continuation"],
                    "continuation_of": continuation_of,
                    "match_status": match_status,
                    "candidate_assets": record["candidate_assets"],
                    "match_score": top_score,
                    "render_bbox": None,
                    "render_rotation_deg": 0,
                    "asset_family_hint": top_asset.get("asset_family_hint"),
                    "asset_family_confidence": top_asset.get("asset_family_confidence"),
                    "asset_family_evidence": top_asset.get("asset_family_evidence"),
                },
            )
            record["status"] = "matched"
            assigned_left.add(ci)
            if state.matches:
                emitted_adj_pairs.append((state.matches[-1], top_asset))
        for match_entry, primary_asset in emitted_adj_pairs:
            _attach_continuation_segments(state, match_entry, primary_asset)
        for ci, record in enumerate(pending_sorted):
            if ci not in assigned_left and record.get("status") == "pending":
                record["status"] = "unmatched_caption"
        assign_deterministic_table_ids(state.matches, sort_tables=True)
        return report


class TableNotesAttachmentPass:
    """Attach table notes/footnotes below matched tables using page-normalized geometry."""

    name = "table_notes_attachment"

    def run(self, state: Any) -> PassReport:
        report = PassReport(pass_name=self.name)
        for table in state.matches:
            if not table.get("has_asset"):
                table.setdefault("note_block_ids", [])
                table.setdefault("note_texts", [])
                table.setdefault("note_bboxes", [])
                table.setdefault("note_band_bbox", [])
                table.setdefault("note_match_reason", "")
                table.setdefault("note_confidence", 0.0)
                table.setdefault("bridge_block_ids", [])
                continue

            asset_page = resource_page(table) or 0
            asset_bbox = table.get("asset_bbox", [0, 0, 0, 0])
            page_blocks = [b for b in state.corpus.blocks if resource_page(b) == asset_page]
            pw, ph = infer_page_dims(
                page_blocks,
                default_width=1200.0,
                default_height=float(state.corpus.page_max_y.get(asset_page) or 1600.0),
            )

            candidates: list[dict[str, Any]] = []
            note_match_reason = ""
            for block in page_blocks:
                bbbox = block.get("bbox") or [0, 0, 0, 0]
                is_cand, reason = _is_table_note_candidate(
                    block, asset_bbox, page_width=pw, page_height=ph
                )
                if not is_cand:
                    if reason:
                        note_match_reason = reason
                    continue
                if _table_note_falls_into_page_footnote_prior(
                    bbbox, asset_page, state.corpus.page_footnote_prior
                ):
                    note_match_reason = "page_footnote_prior_rejected"
                    continue
                if _looks_like_body_text_below_table(block, asset_bbox):
                    note_match_reason = "body_text_like_excluded"
                    continue
                candidates.append(block)

            if candidates:
                candidates.sort(key=lambda b: (b.get("bbox") or [0, 0, 0, 0])[1])
                table["note_block_ids"] = [str(b.get("block_id", "")) for b in candidates if b.get("block_id")]
                table["note_texts"] = [
                    str(b.get("text", "") or "").strip()
                    for b in candidates
                    if str(b.get("text", "") or "").strip()
                ]
                table["note_bboxes"] = [b.get("bbox", [0, 0, 0, 0]) for b in candidates]
                table["note_band_bbox"] = [
                    min(bb[0] for bb in table["note_bboxes"]),
                    min(bb[1] for bb in table["note_bboxes"]),
                    max(bb[2] for bb in table["note_bboxes"]),
                    max(bb[3] for bb in table["note_bboxes"]),
                ]
                table["note_match_reason"] = "note_band_geometry_match"
                table["note_confidence"] = 0.85
            else:
                table.setdefault("note_block_ids", [])
                table.setdefault("note_texts", [])
                table.setdefault("note_bboxes", [])
                table.setdefault("note_band_bbox", [])
                table["note_match_reason"] = note_match_reason or "no_footnote_role"
                table.setdefault("note_confidence", 0.0)

            asset_block = next(
                (
                    a
                    for a in state.corpus.raw_assets
                    if str(a.get("block_id", "")) == str(table.get("asset_block_id", ""))
                    and (resource_page(a) or 0) == asset_page
                ),
                None,
            )
            if asset_block is not None:
                rot = table_has_rotated_content(asset_block)
                if rot:
                    ab = table.get("asset_bbox", [])
                    caption = next(
                        (
                            r["caption"]
                            for r in state.candidate_index.caption_records
                            if r["caption_block_id"] == table.get("caption_block_id")
                            and (resource_page(r["caption"]) or 0) == (resource_page(table) or 0)
                        ),
                        None,
                    )
                    cb = (caption.get("bbox") or caption.get("block_bbox") or []) if caption else []
                    if len(ab) >= 4 and len(cb) >= 4:
                        table["render_bbox"] = [
                            min(cb[0], ab[0]),
                            min(cb[1], ab[1]),
                            max(cb[2], ab[2]),
                            max(cb[3], ab[3]),
                        ]
                        table["render_rotation_deg"] = rot

            table["bridge_block_ids"] = [
                str(block.get("block_id") or "")
                for block in page_blocks
                if block.get("bridge_eligible")
                and str(block.get("layout_region") or "") == "display_zone"
                and block.get("block_id")
            ]

            existing_ids = set(table.get("consumed_block_ids") or [])
            for bid in table.get("note_block_ids", []):
                if bid not in existing_ids:
                    table.setdefault("consumed_block_ids", []).append(bid)
        return report


class TableFinalAccountingPass:
    """Compute table completeness summary across all numbered table captions."""

    name = "table_final_accounting"

    def run(self, state: Any) -> PassReport:
        report = PassReport(pass_name=self.name)
        state.completeness = {
            "total_numbered_tables": len(
                [r for r in state.candidate_index.caption_records if r.get("formal_table_number") is not None]
            ),
            "accounted_for": len(
                [r for r in state.candidate_index.caption_records if r.get("status") in {"matched", "held"}]
            ),
            "details": [
                {"caption_block_id": r["caption_block_id"], "status": r.get("status", "pending")}
                for r in state.candidate_index.caption_records
            ],
        }
        return report
