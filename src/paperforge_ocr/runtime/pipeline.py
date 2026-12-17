"""Single unified document derivation runtime (Principles A1, A2, A3, A6)."""

from __future__ import annotations

import contextlib
import copy
import json
import shutil
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from paperforge_ocr.arbiter import create_ocr_arbiter
from paperforge_ocr.association import (
    ObjectStageResult,
    commit_object_roles,
    run_association_stage,
    synthesize_reader_figures,
)
from paperforge_ocr.evidence import (
    backfill_missing_text_from_pdf,
    backfill_span_metadata_from_pdf,
    extract_document_evidence,
    pdf_lines_from_evidences,
)
from paperforge_ocr.evidence.pdf_spans import TEXT_LIKE_RAW_LABELS, compute_pdf_native_text_coverage
from paperforge_ocr.export import (
    RenderOutput,
    build_render_map,
    build_role_index,
    build_structure_tree,
    extract_frontmatter_candidates,
    render_fulltext_markdown,
)
from paperforge_ocr.ir.geometry import BBox, CoordinateSpace
from paperforge_ocr.ir.layers import (
    BlockRole,
    ConsistencyReport,
    DocumentEvidence,
    HealthSummary,
    MacroZone,
    MarkdownExport,
    OwnershipLedgerSnapshot,
    PageVectorLayout,
    PdfNativeHints,
    RawDocument,
    ResolvedBlock,
    ResolvedDocument,
    ResolvedFigure,
    ResolvedTable,
)
from paperforge_ocr.ir.schema import from_dict, to_dict
from paperforge_ocr.layout import merge_box_content, order_document_blocks
from paperforge_ocr.materialization import extract_and_write_objects
from paperforge_ocr.pdf import PdfDocumentHandle, get_pdf_backend
from paperforge_ocr.providers import resolve_provider
from paperforge_ocr.quality import (
    audit_bundle_consistency,
    build_ocr_health,
    build_ocr_raw_integrity_health,
    build_quality_indicators,
    consistency_report_to_dict,
    evaluate_readiness,
    to_health_summary,
)
from paperforge_ocr.semantics import (
    assign_seed_roles,
    build_document_abstract_span,
    collect_decisions,
    evaluate_structural_gate,
    post_match_normalize,
    pre_match_normalize,
    to_decision_records,
)
from paperforge_ocr.semantics.normalize import _sync_render_index_defaults
from paperforge_ocr.storage import (
    DocumentBundle,
    compute_engine_config_hash,
    compute_pdf_fingerprint,
    compute_stage_fingerprints,
    dump_canonical_json,
    dump_canonical_jsonl,
    dump_compact_json,
    write_text_atomic,
)
from paperforge_ocr.voe.commit import commit_voe_graph_to_blocks
from paperforge_ocr.voe.engine import run_voe_association
from paperforge_ocr.voe.schema import PdfImageObj

_EVIDENCE_CACHE_VERSION = "l2_evidence_cache_v2"
_PDF_DELTA_KEYS: tuple[str, ...] = (
    "span_metadata",
    "_in_visual_container",
    "_container_bbox",
    "_container_text",
    "_ocr_raw_status",
    "_ocr_raw_error_type",
    "_text_source",
    "_text_error",
    "_original_ocr_text",
    "text",
    "block_content",
)


def _get_pdf_backend_version(backend_name: str) -> str:
    if backend_name == "pdfium":
        try:
            import pypdfium2.version as pv

            return f"pypdfium2:{pv.PYPDFIUM_INFO}/pdfium:{pv.PDFIUM_INFO}"
        except Exception:
            return "pypdfium2:unknown"
    if backend_name == "pymupdf":
        try:
            import importlib.metadata

            return f"pymupdf:{importlib.metadata.version('PyMuPDF')}"
        except Exception:
            return "pymupdf:unknown"
    return f"{backend_name}:unknown"


def _pdf_image_to_json(img: PdfImageObj) -> dict[str, Any]:
    def _bb(b: Any) -> list[float]:
        return [float(b.x0), float(b.y0), float(b.x1), float(b.y1)]
    return {
        "source_obj_id": str(img.source_obj_id),
        "page": int(img.page),
        "raw_bbox": _bb(img.raw_bbox),
        "visible_bbox": _bb(img.visible_bbox),
        "ctm": [float(v) for v in img.ctm],
        "width_px": int(img.width_px),
        "height_px": int(img.height_px),
        "form_depth": int(img.form_depth),
        "is_clipped": bool(img.is_clipped),
        "digest": img.digest,
    }


def _pdf_image_from_json(data: Mapping[str, Any]) -> PdfImageObj:
    def _bb(raw: Any) -> BBox:
        vals = [float(v) for v in raw]
        return BBox(vals[0], vals[1], vals[2], vals[3], space=CoordinateSpace.PAGE_NORMALIZED)
    return PdfImageObj(
        source_obj_id=str(data.get("source_obj_id") or ""),
        page=int(data.get("page") or 1),
        raw_bbox=_bb(data.get("raw_bbox") or [0, 0, 0, 0]),
        visible_bbox=_bb(data.get("visible_bbox") or data.get("raw_bbox") or [0, 0, 0, 0]),
        ctm=tuple(float(v) for v in (data.get("ctm") or (1.0, 0.0, 0.0, 1.0, 0.0, 0.0))),
        width_px=int(data.get("width_px") or 0),
        height_px=int(data.get("height_px") or 0),
        form_depth=int(data.get("form_depth") or 0),
        is_clipped=bool(data.get("is_clipped") or False),
        digest=data.get("digest"),
    )


_ROLE_TO_IR_ENUM: dict[str, BlockRole] = {
    **{r.value: r for r in BlockRole},
    "table_html": BlockRole.TABLE_ASSET,
    "display_formula": BlockRole.FORMULA,
    "backmatter_boundary_heading": BlockRole.BACKMATTER_HEADING,
    "tail_candidate_body": BlockRole.BODY_PARAGRAPH,
    "structured_insert": BlockRole.BODY_PARAGRAPH,
    "non_body_insert": BlockRole.BODY_PARAGRAPH,
    "structured_insert_candidate": BlockRole.BODY_PARAGRAPH,
    "figure_caption_candidate": BlockRole.FIGURE_CAPTION,
    "table_caption_candidate": BlockRole.TABLE_CAPTION,
    "backmatter_heading_candidate": BlockRole.BACKMATTER_HEADING,
    "paper_title": BlockRole.FRONTMATTER_NOISE,
    "authors": BlockRole.FRONTMATTER_NOISE,
    "affiliation": BlockRole.FRONTMATTER_NOISE,
    "email": BlockRole.FRONTMATTER_NOISE,
    "correspondence": BlockRole.FRONTMATTER_NOISE,
    "doi": BlockRole.FRONTMATTER_NOISE,
    "keywords": BlockRole.FRONTMATTER_NOISE,
    "noise": BlockRole.UNKNOWN,
    "media_asset": BlockRole.UNKNOWN,
    "author_bio_asset": BlockRole.UNKNOWN,
    "formula_number": BlockRole.UNKNOWN,
    "ocr_raw_error": BlockRole.UNKNOWN,
    "ocr_text_missing": BlockRole.UNKNOWN,
    "unknown_structural": BlockRole.UNKNOWN,
}


@dataclass(frozen=True, slots=True)
class EngineOptions:
    """Configuration options controlling ``derive_document`` execution."""

    arbiter_mode: Literal["hybrid", "geom_only", "off"] = "hybrid"
    uncaged_seam1: bool = True
    pdf_backend: Literal["pdfium", "pymupdf"] = "pdfium"
    materialize_assets: bool = True
    export_markdown: bool = True
    association_engine: Literal["legacy", "voe_v2"] = "voe_v2"
@dataclass(frozen=True, slots=True)
class BundleResult:
    """Complete result returned by ``parse_document`` and ``derive_document``."""

    doc_id: str
    bundle_dir: Path
    raw_document: RawDocument
    resolved_document: ResolvedDocument
    health: HealthSummary
    consistency: ConsistencyReport
    result_hash: str
    manifest: Mapping[str, Any]
    markdown_export: MarkdownExport | None = None
    readiness: Mapping[str, Any] = field(default_factory=dict)
    degradations: tuple[str, ...] = ()


class _CagedArbiterProxy:
    """Thin proxy forcing ``uncaged=False`` when ``EngineOptions.uncaged_seam1`` is False."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def arbitrate_roles(
        self,
        structured_blocks: list[dict[str, Any]],
        *,
        uncaged: bool = True,
        candidate_only: bool = False,
    ) -> list[dict[str, Any]]:
        _ = uncaged
        return self._inner.arbitrate_roles(
            structured_blocks,
            uncaged=False,
            candidate_only=candidate_only,
        )


def _map_role(role: str) -> BlockRole:
    return _ROLE_TO_IR_ENUM.get(role, BlockRole.UNKNOWN)


def _map_zone(zone: str) -> MacroZone:
    key = (zone or "").strip().lower()
    try:
        return MacroZone(key)
    except ValueError:
        return MacroZone.UNKNOWN


def _to_ir_bbox(raw_bb: Any) -> BBox | None:
    if isinstance(raw_bb, BBox):
        return raw_bb
    if isinstance(raw_bb, (list, tuple)) and len(raw_bb) >= 4:
        x0, y0, x1, y1 = float(raw_bb[0]), float(raw_bb[1]), float(raw_bb[2]), float(raw_bb[3])
        if x1 < x0:
            x0, x1 = x1, x0
        if y1 < y0:
            y0, y1 = y1, y0
        space = (
            CoordinateSpace.PAGE_NORMALIZED
            if (0.0 <= x0 <= x1 <= 1.0 and 0.0 <= y0 <= y1 <= 1.0 and max(x1, y1) <= 1.0)
            else CoordinateSpace.PROVIDER
        )
        return BBox(x0, y0, x1, y1, space)
    return None


def _raw_document_to_working_blocks(
    raw_doc: RawDocument,
    *,
    pdf_page_dims: Mapping[int, tuple[float, float]] | None = None,
) -> tuple[list[dict[str, Any]], dict[int, tuple[int, int]]]:
    rows: list[dict[str, Any]] = []
    dims_by_page: dict[int, tuple[int, int]] = {}

    for rp in sorted(raw_doc.pages, key=lambda p: p.page):
        if rp.width > 1.0 and rp.height > 1.0:
            pw, ph = float(rp.width), float(rp.height)
        elif pdf_page_dims and rp.page in pdf_page_dims:
            pdf_w, pdf_h = pdf_page_dims[rp.page]
            pw, ph = max(1.0, pdf_w * 2.0), max(1.0, pdf_h * 2.0)
        else:
            pw, ph = 1200.0, 1600.0

        dims_by_page[rp.page] = (int(round(pw)), int(round(ph)))

        for rb in rp.blocks:
            if rb.raw_bbox is not None and rp.width > 1.0 and rp.height > 1.0:
                bb = rb.raw_bbox.to_list()
            else:
                bb = rb.bbox.denormalize(CoordinateSpace.PROVIDER, pw, ph).to_list()
            row: dict[str, Any] = {
                "doc_id": raw_doc.doc_id,
                "block_id": rb.block_id,
                "page": rb.page,
                "page_width": pw,
                "page_height": ph,
                "raw_label": rb.raw_label,
                "block_label": rb.raw_label,
                "raw_order": rb.raw_order,
                "bbox": bb,
                "text": rb.text,
            }
            if rb.confidence is not None:
                row["confidence"] = rb.confidence
            for k, v in rb.extra.items():
                if k not in row:
                    row[k] = copy.deepcopy(v)
            rows.append(row)

    return rows, dims_by_page


def _sanitize_inventory_paths(figure_inventory: dict[str, Any], stage_dir: Path) -> None:
    """Ensure no temporary staging directory paths leak into persisted inventory JSON."""
    stage_prefix = str(stage_dir)
    for res in figure_inventory.get("association_reservations") or ():
        if not isinstance(res, dict):
            continue
        ev = res.get("delivery_evidence")
        if not isinstance(ev, dict):
            continue
        for key in ("asset_path", "render_path"):
            val = ev.get(key)
            if isinstance(val, str) and stage_prefix in val:
                with contextlib.suppress(ValueError):
                    ev[key] = Path(val).relative_to(stage_dir).as_posix()


def _build_resolved_document(
    *,
    doc_id: str,
    final_rows: Sequence[Mapping[str, Any]],
    figure_inventory: Mapping[str, Any],
    table_inventory: Mapping[str, Any],
) -> ResolvedDocument:
    ir_blocks: list[ResolvedBlock] = []
    for idx, row in enumerate(final_rows):
        bb = _to_ir_bbox(row.get("bbox")) or BBox(0.0, 0.0, 0.0, 0.0, CoordinateSpace.PROVIDER)
        role_str = str(row.get("role") or "unknown")
        h_level: int | None = None
        if role_str == "section_heading":
            h_level = 1
        elif role_str == "subsection_heading":
            h_level = 2
        elif role_str == "sub_subsection_heading":
            h_level = 3
        ir_blocks.append(
            ResolvedBlock(
                block_id=str(row.get("block_id") or f"b_{idx}"),
                page=int(row.get("page") or 1),
                text=str(row.get("text") or ""),
                bbox=bb,
                role=_map_role(role_str),
                zone=_map_zone(str(row.get("zone") or "body")),
                reading_order=idx,
                owner_id=str(row["_object_owner_id"]) if row.get("_object_owner_id") else None,
                owner_family=str(row["_object_owner_family"]) if row.get("_object_owner_family") else None,
                association_reason=(
                    str(row["_object_association_reason"]) if row.get("_object_association_reason") else None
                ),
                consumed=bool(row.get("_object_consumed", False)),
                heading_level=h_level,
                confidence=float(row.get("role_confidence") or 1.0),
            )
        )

    ir_figures: list[ResolvedFigure] = []
    for idx, fig in enumerate(figure_inventory.get("matched_figures") or ()):
        if not isinstance(fig, Mapping):
            continue
        fid = str(fig.get("figure_id") or f"figure_{idx + 1:03d}")
        fnum = fig.get("figure_number")
        try:
            fnum_int = int(fnum) if fnum is not None else None
        except (TypeError, ValueError):
            fnum_int = None
        asset_ids = tuple(
            str(a["block_id"])
            for a in (fig.get("matched_assets") or ())
            if isinstance(a, Mapping) and a.get("block_id") is not None
        ) or tuple(str(x) for x in (fig.get("asset_block_ids") or ()))
        ir_figures.append(
            ResolvedFigure(
                figure_id=fid,
                figure_number=fnum_int,
                page=int(fig.get("page") or 1),
                legend_block_id=str(fig["legend_block_id"]) if fig.get("legend_block_id") is not None else None,
                asset_block_ids=asset_ids,
                inner_text_block_ids=tuple(str(x) for x in (fig.get("associated_text_block_ids") or ())),
                caption_text=str(fig.get("text") or fig.get("caption_text") or ""),
                crop_bbox=_to_ir_bbox(fig.get("cluster_bbox")),
                image_path=f"assets/figures/{fid}.jpg" if asset_ids else None,
                status=str(fig.get("association_status") or "matched"),
                confidence=float(fig.get("confidence") or 1.0),
            )
        )

    ir_tables: list[ResolvedTable] = []
    for idx, tbl in enumerate(table_inventory.get("tables") or ()):
        if not isinstance(tbl, Mapping):
            continue
        tid = str(tbl.get("table_id") or f"table_{idx + 1:03d}")
        tnum = tbl.get("formal_table_number") or tbl.get("table_number")
        try:
            tnum_int = int(tnum) if tnum is not None else None
        except (TypeError, ValueError):
            tnum_int = None
        abid = tbl.get("asset_block_id")
        asset_ids = (str(abid),) if abid is not None and abid != "" else ()
        ir_tables.append(
            ResolvedTable(
                table_id=tid,
                table_number=tnum_int,
                page=int(tbl.get("page") or 1),
                caption_block_id=str(tbl["caption_block_id"]) if tbl.get("caption_block_id") is not None else None,
                asset_block_ids=asset_ids,
                caption_text=str(tbl.get("caption_text") or ""),
                crop_bbox=_to_ir_bbox(tbl.get("render_bbox") or tbl.get("asset_bbox")),
                html_content=str(tbl["assistive_text"]) if tbl.get("assistive_text") else None,
                status=str(tbl.get("match_status") or "matched"),
                confidence=float((tbl.get("match_score") or {}).get("score", 1.0))
                if isinstance(tbl.get("match_score"), Mapping)
                else 1.0,
            )
        )

    fig_snap = figure_inventory.get("ledger_snapshot") or {}
    tbl_snap = table_inventory.get("ledger_snapshot") or {}
    merged_owners: dict[str, str] = {}
    if isinstance(fig_snap, Mapping):
        merged_owners.update({str(k): str(v) for k, v in (fig_snap.get("asset_owners") or {}).items()})
    if isinstance(tbl_snap, Mapping):
        merged_owners.update({str(k): str(v) for k, v in (tbl_snap.get("asset_owners") or {}).items()})

    merged_groups: set[str] = set()
    if isinstance(fig_snap, Mapping):
        merged_groups.update(str(g) for g in (fig_snap.get("reserved_groups") or ()))
    if isinstance(tbl_snap, Mapping):
        merged_groups.update(str(g) for g in (tbl_snap.get("reserved_groups") or ()))

    total_conflicts = int((fig_snap.get("conflict_count") or 0) if isinstance(fig_snap, Mapping) else 0) + int(
        (tbl_snap.get("conflict_count") or 0) if isinstance(tbl_snap, Mapping) else 0
    )

    ledger = OwnershipLedgerSnapshot(
        asset_owners=merged_owners,
        reserved_groups=frozenset(merged_groups),
        conflict_count=total_conflicts,
    )

    decisions = to_decision_records([dict(r) for r in final_rows])
    return ResolvedDocument(
        doc_id=doc_id,
        schema_version="2.0.0",
        blocks=tuple(ir_blocks),
        figures=tuple(ir_figures),
        tables=tuple(ir_tables),
        decisions=decisions,
        ledger=ledger,
    )


def _strip_transient_block_keys(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Produce deterministic JSON-safe block dicts for ``blocks.structured.jsonl``."""
    out: list[dict[str, Any]] = []
    for row in rows:
        clean = {
            k: v
            for k, v in row.items()
            if k not in {"_layout_source_index", "_ordered_original_index"}
        }
        out.append(clean)
    return out


def parse_document(
    source: str | Path | Mapping[str, Any] | Sequence[Mapping[str, Any]],
    bundle_dir: str | Path,
    *,
    doc_id: str | None = None,
    pdf_path: str | Path | None = None,
    provider: str = "preparsed",
    provider_config: Mapping[str, Any] | None = None,
    options: EngineOptions | None = None,
    progress: Callable[[str, dict[str, object]], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> BundleResult:
    """Acquire immutable L1 RawDocument from provider, persist raw/, and run ``derive_document()``.

    When provided, ``progress`` receives provider events as ``(event, payload)``.
    """
    if cancel_event is not None and cancel_event.is_set():
        from paperforge_ocr.providers.base import ProviderCancelled

        raise ProviderCancelled("OCR cancelled")
    bundle = DocumentBundle(bundle_dir)
    resolved_doc_id = doc_id or Path(bundle_dir).name
    provider_obj = resolve_provider(provider, **dict(provider_config or {}))
    provider_kwargs = {"doc_id": resolved_doc_id}
    if progress is not None:
        provider_kwargs["progress"] = progress
    if cancel_event is not None:
        provider_kwargs["cancel_event"] = cancel_event
    raw_doc = provider_obj.parse_document(source, **provider_kwargs)

    source_meta: dict[str, Any] = {"provider": provider_obj.capabilities.provider_name}
    if isinstance(source, (str, Path)):
        source_meta["source_name"] = Path(source).name
    bundle.write_raw_once(raw_doc, source_meta=source_meta)

    return derive_document(bundle_dir, pdf_path=pdf_path, options=options, _raw_doc=raw_doc)


def derive_document(
    bundle_dir: str | Path,
    *,
    pdf_path: str | Path | None = None,
    options: EngineOptions | None = None,
    _raw_doc: RawDocument | None = None,
) -> BundleResult:
    """Single unified derivation pipeline from immutable ``raw/`` to transactional ``DocumentBundle``."""
    opts = options or EngineOptions()
    bundle = DocumentBundle(bundle_dir)

    # 1. Load immutable RawDocument (NEVER modifies raw/)
    raw_doc = _raw_doc if _raw_doc is not None else bundle.load_raw()

    pdf_file = Path(pdf_path) if pdf_path is not None else None
    has_pdf = bool(pdf_file is not None and pdf_file.is_file())
    backend = get_pdf_backend(opts.pdf_backend)
    pdf_fingerprint = compute_pdf_fingerprint(pdf_file if has_pdf else None)
    evidence_cache_key = {
        "cache_version": _EVIDENCE_CACHE_VERSION,
        "raw_hash": raw_doc.raw_hash,
        "pdf_fingerprint": pdf_fingerprint,
        "pdf_backend": backend.name,
        "pdf_backend_version": _get_pdf_backend_version(backend.name),
    }

    doc_handle: PdfDocumentHandle | None = None
    arbiter: Any = None
    stage_dir: Path | None = None

    try:
        # 2. Check immutable L2 Evidence cache or open single PdfDocumentHandle
        pdf_page_dims: dict[int, tuple[float, float]] = {}
        page_evidences: tuple[Any, ...] = ()
        native_hints = PdfNativeHints()
        page_pdf_lines: dict[int, list[dict[str, Any]]] = {}
        vector_layouts_by_page: dict[int, PageVectorLayout] = {}
        pdf_images_by_page: dict[int, tuple[PdfImageObj, ...]] = {}
        evidence_cache_hit = False
        existing_doc_ev_path = bundle.evidence_dir / "document_evidence.json"
        existing_cache_path = bundle.evidence_dir / "evidence_cache.json"
        evidence_cache_payload: dict[str, Any] | None = None

        if has_pdf and existing_doc_ev_path.is_file() and existing_cache_path.is_file():
            try:
                cached = json.loads(existing_cache_path.read_text(encoding="utf-8"))
                if (
                    isinstance(cached, dict)
                    and cached.get("cache_key") == evidence_cache_key
                ):
                    pdf_page_dims = {
                        int(pg): (float(wh[0]), float(wh[1]))
                        for pg, wh in (cached.get("pdf_page_dims") or {}).items()
                    }
                    page_pdf_lines = {
                        int(pg): lines
                        for pg, lines in (cached.get("page_pdf_lines") or {}).items()
                    }
                    native_hints = from_dict(PdfNativeHints, cached.get("native_hints") or {})
                    vector_layouts_by_page = {
                        int(pg): from_dict(PageVectorLayout, vl_dict)
                        for pg, vl_dict in (cached.get("vector_layouts") or {}).items()
                    }
                    pdf_images_by_page = {
                        int(pg): tuple(_pdf_image_from_json(d) for d in (imgs or []))
                        for pg, imgs in (cached.get("pdf_images") or {}).items()
                    }
                    evidence_cache_payload = cached
                    evidence_cache_hit = True
            except Exception:
                evidence_cache_hit = False
                evidence_cache_payload = None
                pdf_page_dims = {}
                page_pdf_lines = {}
                native_hints = PdfNativeHints()
                vector_layouts_by_page = {}
                pdf_images_by_page = {}

        if evidence_cache_hit and evidence_cache_payload is not None:
            working_blocks, page_dims_by_page = _raw_document_to_working_blocks(
                raw_doc,
                pdf_page_dims=pdf_page_dims,
            )
            if len(working_blocks) == int(evidence_cache_payload.get("working_block_count", -1)):
                for idx_str, rem_keys in (evidence_cache_payload.get("removed_keys") or {}).items():
                    row = working_blocks[int(idx_str)]
                    for k in rem_keys:
                        row.pop(k, None)
                for idx_str, delta in (evidence_cache_payload.get("block_deltas") or {}).items():
                    row = working_blocks[int(idx_str)]
                    for k, v in delta.items():
                        row[k] = v
            else:
                evidence_cache_hit = False
                evidence_cache_payload = None
                pdf_page_dims = {}
                page_pdf_lines = {}
                native_hints = PdfNativeHints()
                vector_layouts_by_page = {}
                pdf_images_by_page = {}

        if not evidence_cache_hit:
            if has_pdf and pdf_file is not None:
                doc_handle = backend.open(pdf_file)
                for pno in range(doc_handle.page_count):
                    pdf_page_dims[pno + 1] = doc_handle.page_size(pno)
                prewarm_words_pages = {
                    rp.page - 1
                    for rp in raw_doc.pages
                    if any(
                        rb.raw_label in TEXT_LIKE_RAW_LABELS
                        and rb.text.strip() in ("", "[]", "[ ]")
                        for rb in rp.blocks
                    )
                }
                page_evidences = extract_document_evidence(
                    raw_doc,
                    doc_handle=doc_handle,
                    prewarm_words_pages=prewarm_words_pages or None,
                )
                native_hints = doc_handle.extract_native_hints()
                page_pdf_lines = pdf_lines_from_evidences(page_evidences)
                for ev in page_evidences:
                    if ev.vector_layout is not None:
                        vector_layouts_by_page[ev.page] = ev.vector_layout
                for _pno in range(doc_handle.page_count):
                    try:
                        _imgs = doc_handle.extract_page_images(_pno)
                    except Exception:
                        _imgs = ()
                    if _imgs:
                        pdf_images_by_page[_pno + 1] = tuple(_imgs)

            working_blocks, page_dims_by_page = _raw_document_to_working_blocks(
                raw_doc,
                pdf_page_dims=pdf_page_dims,
            )

            if has_pdf and pdf_file is not None and doc_handle is not None:
                pre_snapshots = [
                    {k: row[k] for k in _PDF_DELTA_KEYS if k in row}
                    for row in working_blocks
                ]
                backfill_span_metadata_from_pdf(
                    working_blocks,
                    pdf_file,
                    doc_handle=doc_handle,
                    page_evidences=page_evidences,
                )
                backfill_missing_text_from_pdf(working_blocks, pdf_file, doc_handle=doc_handle)
                block_deltas: dict[str, dict[str, Any]] = {}
                removed_keys: dict[str, list[str]] = {}
                for idx, row in enumerate(working_blocks):
                    pre = pre_snapshots[idx]
                    delta: dict[str, Any] = {}
                    for k in _PDF_DELTA_KEYS:
                        if k in row and (k not in pre or row[k] != pre[k]):
                            delta[k] = row[k]
                    rem = [k for k in pre if k not in row]
                    if delta:
                        block_deltas[str(idx)] = delta
                    if rem:
                        removed_keys[str(idx)] = rem
                evidence_cache_payload = {
                    "cache_key": evidence_cache_key,
                    "working_block_count": len(working_blocks),
                    "pdf_page_dims": {str(pg): [wh[0], wh[1]] for pg, wh in pdf_page_dims.items()},
                    "page_pdf_lines": {str(pg): lines for pg, lines in page_pdf_lines.items()},
                    "native_hints": to_dict(native_hints),
                    "vector_layouts": {
                        str(pg): to_dict(vl) for pg, vl in vector_layouts_by_page.items()
                    },
                    "pdf_images": {
                        str(pg): [_pdf_image_to_json(im) for im in imgs]
                        for pg, imgs in pdf_images_by_page.items()
                    },
                    "block_deltas": block_deltas,
                    "removed_keys": removed_keys,
                }

        # 3. Deterministic seed roles + container tagging + fast XY-Cut++ layout ordering
        seeded = assign_seed_roles(working_blocks)
        merge_box_content(seeded)
        ordered, _layout_candidates = order_document_blocks(seeded)

        # 4. Arbiter initialization & pre_match_normalize
        if opts.arbiter_mode == "off":
            arbiter = create_ocr_arbiter(mode="off")
        elif opts.arbiter_mode == "geom_only":
            arbiter = create_ocr_arbiter(
                mode="hybrid",
                pdf_path=pdf_file if has_pdf else None,
                pdf_backend=backend,
                allow_onnx=False,
            )
        else:
            arbiter = create_ocr_arbiter(
                mode="hybrid",
                pdf_path=pdf_file if has_pdf else None,
                pdf_backend=backend,
                allow_onnx=True,
            )

        if doc_handle is not None and hasattr(arbiter, "_pdf_doc"):
            arbiter._pdf_doc = doc_handle
        if hasattr(arbiter, "set_preloaded_evidence"):
            arbiter.set_preloaded_evidence(
                pdf_hints=native_hints if has_pdf else None,
                vector_layouts=vector_layouts_by_page or None,
            )

        arbiter_for_seam1 = arbiter if opts.uncaged_seam1 else _CagedArbiterProxy(arbiter)
        arbiter_identity = (
            arbiter.runtime_identity()
            if hasattr(arbiter, "runtime_identity")
            else {"arbiter_mode": opts.arbiter_mode, "arbiter_bundle_version": "unknown", "arbiter_backend": "noop"}
        )

        live_rows, doc_struct = pre_match_normalize(ordered, arbiter=arbiter_for_seam1)

        # 5. Object association (legacy 18-pass OR unified VOE v2 engine)
        if opts.association_engine == "voe_v2":
            bp = getattr(arbiter, "_blueprint", None)
            chrome_keys = (
                getattr(bp, "repeating_chrome_keys", frozenset()) if bp is not None else frozenset()
            )
            voe_res = run_voe_association(
                live_rows,
                doc_id=raw_doc.doc_id,
                doc_handle=doc_handle if has_pdf else None,
                vector_layouts_by_page=vector_layouts_by_page or None,
                pdf_images_by_page=pdf_images_by_page or None,
                page_dims_by_page=pdf_page_dims or None,
                arbiter=arbiter,
                repeating_chrome_keys=chrome_keys,
            )
            reader_payload = synthesize_reader_figures(voe_res.figure_inventory, live_rows)
            _preserve_keys: set[tuple[int, str]] = set()
            _heading_roles = {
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
            for _row in live_rows:
                _r = str(_row.get("role") or "").strip().lower()
                _sr = str(_row.get("seed_role") or "").strip().lower()
                if (_r in _heading_roles or _sr in _heading_roles) and _r not in ("figure_caption", "table_caption"):
                    _pg = _row.get("page")
                    _bid = _row.get("block_id")
                    if _pg is not None and _bid is not None:
                        _preserve_keys.add((int(_pg), str(_bid)))
            for _rec in getattr(voe_res.graph, "unmatched_records", ()) or ():
                if getattr(_rec, "record_kind", "") == "unmatched_caption" and getattr(_rec, "preserve_in_render", False):
                    for _bid in getattr(_rec, "ocr_block_ids", ()) or ():
                        _preserve_keys.add((int(_rec.page), str(_bid)))
            for _ent in voe_res.figure_inventory.get("unmatched_legends") or []:
                _pg = _ent.get("page")
                for _bid in _ent.get("block_ids") or ([_ent.get("block_id")] if _ent.get("block_id") else []):
                    if _pg is not None and _bid:
                        _preserve_keys.add((int(_pg), str(_bid)))
            if _preserve_keys and isinstance(reader_payload, dict):
                _kept = []
                for _item in reader_payload.get("consumed_caption_block_ids") or []:
                    if isinstance(_item, Mapping):
                        _pg = _item.get("page")
                        _bid = _item.get("block_id")
                        if _bid is not None and _pg is not None and (int(_pg), str(_bid)) in _preserve_keys:
                            continue
                        if _bid is not None and _pg is None and any(str(_bid) == _b for _p, _b in _preserve_keys):
                            continue
                    elif isinstance(_item, (list, tuple)) and len(_item) >= 2:
                        if (int(_item[0]), str(_item[1])) in _preserve_keys:
                            continue
                    elif _item is not None and any(str(_item) == _b for _p, _b in _preserve_keys):
                        continue
                    _kept.append(_item)
                reader_payload["consumed_caption_block_ids"] = _kept
            stage_res = ObjectStageResult(
                figures=voe_res.figure_inventory,
                tables=voe_res.table_inventory,
                reader_payload=reader_payload,
            )
        else:
            stage_res = run_association_stage(
                live_rows,
                page_pdf_lines_by_page=page_pdf_lines or None,
                arbiter=arbiter,
            )
        # 6. Post-match claim reassertion + object role commit + Seam 4 inner_text writeback
        final_rows, doc_struct = post_match_normalize(
            live_rows,
            stage_res.figures,
            stage_res.tables,
            document_structure=doc_struct,
            arbiter=arbiter_for_seam1,
        )
        if opts.association_engine == "voe_v2":
            commit_voe_graph_to_blocks(final_rows, voe_res.graph, stage_res.figures, stage_res.tables)
        else:
            commit_object_roles(final_rows, stage_res.figures, stage_res.tables, arbiter=arbiter)
        _sync_render_index_defaults(final_rows)

        doc_struct.abstract_span = build_document_abstract_span(final_rows)
        doc_struct.gate = evaluate_structural_gate(final_rows, abstract_span=doc_struct.abstract_span)

        # Pixel-visible coverage needs the live handle: compute BEFORE close.
        pdf_native_coverage: dict[str, Any] | None = None
        if has_pdf and page_evidences:
            visual_by_page: dict[int, list[Any]] = {}
            for row in final_rows:
                label = str(row.get("raw_label") or row.get("block_label") or "")
                role = str(row.get("role") or "")
                if row.get("_in_visual_container") or label in {"figure", "table", "image"} or role in {
                    "figure_caption",
                    "table_caption",
                    "figure_image",
                    "table_image",
                }:
                    rect = row.get("_container_bbox") or row.get("bbox") or row.get("block_bbox")
                    if rect:
                        pw = float(row.get("page_width") or 0.0)
                        ph = float(row.get("page_height") or 0.0)
                        if pw > 0 and ph > 0 and not isinstance(rect, BBox) and len(rect) >= 4:
                            rect = BBox(
                                float(rect[0]) / pw,
                                float(rect[1]) / ph,
                                float(rect[2]) / pw,
                                float(rect[3]) / ph,
                                CoordinateSpace.PAGE_NORMALIZED,
                            )
                        visual_by_page.setdefault(int(row.get("page") or 1), []).append(rect)
            pdf_native_coverage = compute_pdf_native_text_coverage(
                working_blocks,
                page_evidences,  # type: ignore[arg-type]
                visual_bboxes_by_page=visual_by_page or None,
                doc_handle=doc_handle,
            )

        # Close PDF handle & arbiter cleanly before staging materialization
        if hasattr(arbiter, "_pdf_doc") and arbiter._pdf_doc is doc_handle:
            arbiter._pdf_doc = None
        if hasattr(arbiter, "close"):
            arbiter.close()
        arbiter = None
        if doc_handle is not None:
            doc_handle.close()
            doc_handle = None

        # 7. Stage directory + Materialization
        stage_dir = bundle.create_stage_dir()
        provenance_data: dict[str, Any] | None = None
        if opts.materialize_assets:
            extract_and_write_objects(
                pdf_file if has_pdf else None,
                stage_res.figures,
                stage_res.tables,
                stage_dir / "assets",
                stage_dir / "exports",
                page_dimensions_by_page=page_dims_by_page,
                structured_blocks=final_rows,
                use_disk_page_cache=False,
                pdf_backend=backend,
            )
            _sanitize_inventory_paths(stage_res.figures, stage_dir)
            prov_path = stage_dir / "exports" / "materialization.provenance.json"
            if prov_path.is_file():
                provenance_data = json.loads(prov_path.read_text(encoding="utf-8"))

        # 8. Pure L5 Exports
        frontmatter = extract_frontmatter_candidates(final_rows)
        if opts.export_markdown:
            render_out = render_fulltext_markdown(
                structured_blocks=final_rows,
                figure_inventory=stage_res.figures,
                table_inventory=stage_res.tables,
                page_count=len(raw_doc.pages),
                document_structure=doc_struct,
                reader_payload=stage_res.reader_payload,
                frontmatter=frontmatter,
                return_events=True,
            )
            assert isinstance(render_out, RenderOutput)
            markdown_export: MarkdownExport | None = render_out.to_markdown_export(raw_doc.doc_id)
        else:
            render_out = RenderOutput(markdown="")
            markdown_export = None

        render_map = build_render_map(render_out)
        role_index = build_role_index(final_rows, frontmatter, doc_id=raw_doc.doc_id)
        structure_tree = build_structure_tree(
            render_out.heading_events,
            render_out.emitted_block_events,
            final_rows,
            doc_id=raw_doc.doc_id,
        )

        # 9. Quality (health, 6-indicator readiness, IR-native consistency audit)

        health_dict = build_ocr_health(
            page_count=len(raw_doc.pages),
            raw_blocks_count=len(raw_doc.all_blocks),
            structured_blocks=final_rows,
            figure_inventory=stage_res.figures,
            table_inventory=stage_res.tables,
            doc_structure=doc_struct,
            reader_payload=stage_res.reader_payload,
            rendered_markdown=render_out.markdown,
            arbiter_identity=arbiter_identity,
            requested_arbiter_mode=opts.arbiter_mode,
            has_pdf=has_pdf,
            pdf_native_coverage=pdf_native_coverage,
            doc_id=raw_doc.doc_id,
        )
        health_dict["ocr_raw_integrity"] = build_ocr_raw_integrity_health(working_blocks)
        health_summary = to_health_summary(health_dict, doc_id=raw_doc.doc_id)

        indicators = build_quality_indicators(
            health=health_dict,
            figure_inventory=stage_res.figures,
            table_inventory=stage_res.tables,
            structured_blocks=final_rows,
            resolved_metadata=frontmatter,
            reader_payload=stage_res.reader_payload,
            run_integrity={"output_fulltext_chars": len(render_out.markdown)},
        )
        readiness_eval = evaluate_readiness(indicators)
        readiness_payload = {**indicators, **readiness_eval}

        # Write staged artifacts
        resolved_doc = _build_resolved_document(
            doc_id=raw_doc.doc_id,
            final_rows=final_rows,
            figure_inventory=stage_res.figures,
            table_inventory=stage_res.tables,
        )

        if evidence_cache_hit and existing_doc_ev_path.is_file() and existing_cache_path.is_file():
            shutil.copyfile(existing_doc_ev_path, stage_dir / "evidence" / "document_evidence.json")
            shutil.copyfile(existing_cache_path, stage_dir / "evidence" / "evidence_cache.json")
        else:
            doc_evidence = DocumentEvidence(
                doc_id=raw_doc.doc_id,
                pages=page_evidences,
                native_hints=native_hints,
            )
            write_text_atomic(
                stage_dir / "evidence" / "document_evidence.json",
                dump_compact_json(to_dict(doc_evidence)),
            )
            if evidence_cache_payload is not None:
                write_text_atomic(
                    stage_dir / "evidence" / "evidence_cache.json",
                    dump_compact_json(evidence_cache_payload),
                )

        clean_rows = _strip_transient_block_keys(final_rows)
        write_text_atomic(
            stage_dir / "derived" / "resolved_document.json",
            dump_canonical_json(to_dict(resolved_doc)),
        )
        write_text_atomic(
            stage_dir / "derived" / "blocks.structured.jsonl",
            dump_canonical_jsonl(clean_rows),
        )
        write_text_atomic(
            stage_dir / "derived" / "figure_inventory.json",
            dump_canonical_json(stage_res.figures),
        )
        write_text_atomic(
            stage_dir / "derived" / "table_inventory.json",
            dump_canonical_json(stage_res.tables),
        )
        write_text_atomic(
            stage_dir / "derived" / "reader_figures.json",
            dump_canonical_json(stage_res.reader_payload),
        )
        write_text_atomic(
            stage_dir / "derived" / "decisions.jsonl",
            dump_canonical_jsonl(collect_decisions(final_rows)),
        )

        write_text_atomic(stage_dir / "exports" / "fulltext.md", render_out.markdown)
        write_text_atomic(stage_dir / "exports" / "render-map.json", dump_canonical_json(render_map))
        write_text_atomic(stage_dir / "exports" / "role-index.json", dump_canonical_json(role_index))
        write_text_atomic(stage_dir / "exports" / "structure-tree.json", dump_canonical_json(structure_tree))
        write_text_atomic(stage_dir / "exports" / "frontmatter.json", dump_canonical_json(frontmatter))

        consistency = audit_bundle_consistency(
            stage_dir,
            doc_id=raw_doc.doc_id,
            structured_blocks=final_rows,
            figure_inventory=stage_res.figures,
            table_inventory=stage_res.tables,
            render_map=render_map,
            provenance=provenance_data,
        )

        write_text_atomic(stage_dir / "quality" / "health.json", dump_canonical_json(health_dict))
        write_text_atomic(stage_dir / "quality" / "readiness.json", dump_canonical_json(readiness_payload))
        write_text_atomic(
            stage_dir / "quality" / "consistency.json",
            dump_canonical_json(consistency_report_to_dict(consistency)),
        )

        # 10. Stage fingerprints & atomic DocumentBundle commit
        fingerprints = compute_stage_fingerprints(
            raw_hash=raw_doc.raw_hash,
            pdf_fingerprint=pdf_fingerprint,
            engine_config_hash=compute_engine_config_hash(opts),
            model_version=str(arbiter_identity.get("arbiter_bundle_version") or "none"),
        )
        manifest_extra = {
            "doc_id": raw_doc.doc_id,
            "provider_name": raw_doc.provider_name,
            "provider_version": raw_doc.provider_version,
            "page_count": len(raw_doc.pages),
            "block_count": len(final_rows),
            "arbiter_identity": arbiter_identity,
            "fingerprints": fingerprints,
            "degradations": list(health_summary.degradations),
            "consistency_passed": consistency.passed,
            "ocr_engine_version": str(health_dict.get("ocr_engine_version") or ""),
            "stage_versions": dict(health_dict.get("stage_versions") or {}),
            "signal_flags": int(health_dict.get("signal_flags") or 0),
        }
        result_hash, manifest = bundle.write_derived_atomic(stage_dir, manifest_extra=manifest_extra)
        stage_dir = None

        return BundleResult(
            doc_id=raw_doc.doc_id,
            bundle_dir=bundle.root,
            raw_document=raw_doc,
            resolved_document=resolved_doc,
            health=health_summary,
            consistency=consistency,
            result_hash=result_hash,
            manifest=manifest,
            markdown_export=markdown_export,
            readiness=readiness_payload,
            degradations=health_summary.degradations,
        )
    finally:
        if arbiter is not None:
            with contextlib.suppress(Exception):
                if hasattr(arbiter, "_pdf_doc") and arbiter._pdf_doc is doc_handle:
                    arbiter._pdf_doc = None
                if hasattr(arbiter, "close"):
                    arbiter.close()
        if doc_handle is not None:
            with contextlib.suppress(Exception):
                doc_handle.close()
        if stage_dir is not None and stage_dir.exists():
            with contextlib.suppress(OSError):
                shutil.rmtree(stage_dir)
