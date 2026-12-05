"""IR-native consistency audit across inventories, render-map, ledger, and materialization.

Zero Obsidian Markdown regex scraping: verifies structural invariants directly
on L4 IR / JSON artifacts.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from paperforge_ocr.ir.layers import ConsistencyReport


def _read_json_if_exists(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _read_jsonl_if_exists(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        obj = json.loads(line)
        if isinstance(obj, dict):
            rows.append(obj)
    return rows


def _is_valid_bbox(bb: Any) -> bool:
    return (
        isinstance(bb, (list, tuple))
        and len(bb) >= 4
        and float(bb[2]) > float(bb[0])
        and float(bb[3]) > float(bb[1])
    )


def _figure_crop_bbox(fig: Mapping[str, Any]) -> list[float] | None:
    cb = fig.get("cluster_bbox")
    if _is_valid_bbox(cb):
        return [float(v) for v in cb[:4]]
    asset_bbs = [a.get("bbox") for a in (fig.get("matched_assets") or ()) if isinstance(a, Mapping) and _is_valid_bbox(a.get("bbox"))]
    if asset_bbs:
        return [
            min(float(b[0]) for b in asset_bbs),
            min(float(b[1]) for b in asset_bbs),
            max(float(b[2]) for b in asset_bbs),
            max(float(b[3]) for b in asset_bbs),
        ]
    return None


def _bbox_contains(outer: Sequence[float], inner: Sequence[float], tol: float = 2.0) -> bool:
    return (
        outer[0] - tol <= inner[0]
        and outer[1] - tol <= inner[1]
        and outer[2] + tol >= inner[2]
        and outer[3] + tol >= inner[3]
    )


def consistency_report_to_dict(report: ConsistencyReport) -> dict[str, Any]:
    """Serialize frozen ``ConsistencyReport`` IR to a JSON-friendly dictionary."""
    return {
        "schema_version": "1.0.0",
        "doc_id": report.doc_id,
        "passed": report.passed,
        "error_count": report.error_count,
        "warning_count": report.warning_count,
        "errors": list(report.errors),
        "warnings": list(report.warnings),
    }


def audit_bundle_consistency(
    bundle_dir: Path | None = None,
    *,
    doc_id: str = "",
    structured_blocks: Sequence[Mapping[str, Any]] | None = None,
    figure_inventory: Mapping[str, Any] | None = None,
    table_inventory: Mapping[str, Any] | None = None,
    render_map: Mapping[str, Any] | None = None,
    provenance: Mapping[str, Any] | None = None,
) -> ConsistencyReport:
    """Audit IR-level consistency across inventories, ledger, render-map, and provenance."""
    if bundle_dir is not None:
        if structured_blocks is None:
            structured_blocks = _read_jsonl_if_exists(bundle_dir / "derived" / "blocks.structured.jsonl")
        if figure_inventory is None:
            figure_inventory = _read_json_if_exists(bundle_dir / "derived" / "figure_inventory.json") or {}
        if table_inventory is None:
            table_inventory = _read_json_if_exists(bundle_dir / "derived" / "table_inventory.json") or {}
        if render_map is None:
            render_map = _read_json_if_exists(bundle_dir / "exports" / "render-map.json") or {}
        if provenance is None:
            for candidate in (
                bundle_dir / "exports" / "materialization.provenance.json",
                bundle_dir / "derived" / "materialization.provenance.json",
                bundle_dir / "assets" / "materialization.provenance.json",
                bundle_dir / "render" / "materialization.provenance.json",
            ):
                provenance = _read_json_if_exists(candidate)
                if provenance is not None:
                    break
        if not doc_id:
            manifest = _read_json_if_exists(bundle_dir / "bundle.manifest.json") or {}
            doc_id = str(manifest.get("doc_id") or bundle_dir.name)

    blocks = list(structured_blocks or ())
    fig_inv = dict(figure_inventory or {})
    tbl_inv = dict(table_inventory or {})
    rmap = dict(render_map or {})
    prov = dict(provenance) if provenance is not None else None

    errors: list[str] = []
    warnings: list[str] = []

    # 1. OwnershipLedger conflict & duplicate identity checks
    for label, inv in (("figure", fig_inv), ("table", tbl_inv)):
        snapshot = inv.get("ledger_snapshot") or {}
        if isinstance(snapshot, Mapping):
            conflicts = int(snapshot.get("conflict_count") or 0)
            if conflicts > 0:
                journal = snapshot.get("journal") or ()
                owners_map = snapshot.get("asset_owners") or {}
                blocked_all = bool(journal) and all(
                    isinstance(e, Mapping)
                    and (
                        e.get("action") != "conflict"
                        or str(e.get("resource") or "").removeprefix("asset:") in owners_map
                    )
                    for e in journal
                )
                if blocked_all:
                    warnings.append(f"ownership_ledger_blocked_claims:{label}:count={conflicts}")
                else:
                    errors.append(f"ownership_ledger_conflict:{label}:conflict_count={conflicts}")
        raw_conflicts = inv.get("ownership_conflicts") or ()
        if raw_conflicts:
            errors.append(f"ownership_conflicts_present:{label}:count={len(raw_conflicts)}")

    matched_figures = [
        f
        for f in (fig_inv.get("matched_figures") or ())
        if isinstance(f, Mapping)
        and f.get("association_status") not in {"RESERVED", "HOLD"}
        and not (f.get("settlement_type") == "cross_page_reservation" and not f.get("matched_assets"))
    ]
    tables = [t for t in (tbl_inv.get("tables") or ()) if isinstance(t, Mapping)]

    seen_fig_ids: set[str] = set()
    fig_by_id: dict[str, Mapping[str, Any]] = {}
    matched_figure_pages: set[int] = set()
    asset_owners: dict[tuple[int | None, str], set[str]] = {}
    for idx, fig in enumerate(matched_figures):
        fid = str(fig.get("figure_id") or f"figure_{idx + 1:03d}")
        if fid in seen_fig_ids:
            errors.append(f"duplicate_figure_id:{fid}")
        seen_fig_ids.add(fid)
        fig_by_id[fid] = fig
        if fig.get("page") is not None:
            matched_figure_pages.add(int(fig["page"]))
        for asset in fig.get("matched_assets") or ():
            if not isinstance(asset, Mapping):
                continue
            bid = str(asset.get("block_id") or "")
            if bid:
                pg = asset.get("page")
                pg_int = int(pg) if pg is not None else None
                if pg_int is not None:
                    matched_figure_pages.add(pg_int)
                asset_owners.setdefault((pg_int, bid), set()).add(fid)

    seen_tbl_ids: set[str] = set()
    tbl_by_id: dict[str, Mapping[str, Any]] = {}
    for idx, tbl in enumerate(tables):
        tid = str(tbl.get("table_id") or f"table_{idx + 1:03d}")
        if tid in seen_tbl_ids:
            errors.append(f"duplicate_table_id:{tid}")
        seen_tbl_ids.add(tid)
        tbl_by_id[tid] = tbl
        abid = tbl.get("asset_block_id")
        if abid:
            pg = tbl.get("asset_page") if tbl.get("asset_page") is not None else tbl.get("page")
            key = (int(pg) if pg is not None else None, str(abid))
            asset_owners.setdefault(key, set()).add(tid)

    for (pg, bid), owners in sorted(asset_owners.items(), key=lambda kv: (kv[0][0] or 0, kv[0][1])):
        if len(owners) > 1:
            errors.append(f"multi_owner_asset_conflict:p{pg}:{bid}:owners={','.join(sorted(owners))}")

    # 2. Check blocks & render-map vs unexpanded inner_text leaks
    emitted_blocks = list(rmap.get("emitted_blocks") or ())
    emitted_keys: set[tuple[int | None, str]] = set()
    block_by_key: dict[tuple[int | None, str], Mapping[str, Any]] = {}
    for b in blocks:
        bid = b.get("block_id")
        if bid is not None and bid != "":
            pg = int(b["page"]) if b.get("page") is not None else None
            block_by_key[(pg, str(bid))] = b

    for eb in emitted_blocks:
        if not isinstance(eb, Mapping):
            continue
        bid = eb.get("block_id")
        pg = int(eb["page"]) if eb.get("page") is not None else None
        if bid is not None and bid != "":
            key = (pg, str(bid))
            emitted_keys.add(key)
            if block_by_key and key not in block_by_key:
                errors.append(f"render_map_unknown_emitted_block:p{pg}:{bid}")

    for b in blocks:
        role = str(b.get("role") or "")
        owner_role = str(b.get("_object_owner_role") or "")
        owner_id = b.get("_object_owner_id")
        consumed = bool(b.get("_object_consumed"))
        pg = int(b["page"]) if b.get("page") is not None else None
        bid = b.get("block_id")
        bkey = (pg, str(bid)) if bid is not None and bid != "" else None

        is_inner_text = role == "figure_inner_text" or owner_role == "inner_text"
        if is_inner_text:
            if not owner_id or not consumed:
                # Seed-tagged panel labels on pages with NO matched figure cannot be attached
                # to a matched figure; warn rather than failing the bundle unless partial ownership exists.
                if (
                    role == "figure_inner_text"
                    and not owner_id
                    and not owner_role
                    and not consumed
                    and pg not in matched_figure_pages
                ):
                    warnings.append(f"unmatched_page_panel_label:p{pg}:{bid}")
                else:
                    errors.append(f"unowned_inner_text:p{pg}:{bid}")
            if bkey is not None and bkey in emitted_keys:
                errors.append(f"inner_text_leaked_to_export:p{pg}:{bid}")
            if owner_id and str(owner_id) in fig_by_id:
                fig = fig_by_id[str(owner_id)]
                if fig.get("crop_bbox") is not None and _is_valid_bbox(fig.get("crop_bbox")) and _is_valid_bbox(b.get("bbox")):
                    if int(fig.get("page") or 0) == int(pg or 0):
                        if not _bbox_contains([float(x) for x in fig["crop_bbox"][:4]], [float(x) for x in b["bbox"][:4]]):
                            errors.append(f"unexpanded_inner_text_crop:p{pg}:{bid}:owner={owner_id}")
        elif consumed and bkey is not None and bkey in emitted_keys:
            errors.append(f"consumed_block_leaked_to_export:p{pg}:{bid}")

    # 3. Inventory vs render-map.json figure/table refs (when render-map carries object lists)
    if "figures" in rmap:
        rm_fig_ids = {str(item.get("figure_id") or "") for item in (rmap.get("figures") or ()) if isinstance(item, Mapping)}
        missing_in_render = sorted(seen_fig_ids - rm_fig_ids)
        extra_in_render = sorted(fid for fid in (rm_fig_ids - seen_fig_ids) if fid and not fid.startswith("unresolved_cluster_"))
        for fid in missing_in_render:
            errors.append(f"figure_missing_from_render_map:{fid}")
        for fid in extra_in_render:
            errors.append(f"dangling_render_map_figure:{fid}")

    if "tables" in rmap:
        rm_tbl_ids = {str(item.get("table_id") or "") for item in (rmap.get("tables") or ()) if isinstance(item, Mapping)}
        for tid in sorted(seen_tbl_ids - rm_tbl_ids):
            errors.append(f"table_missing_from_render_map:{tid}")
        for tid in sorted(rm_tbl_ids - seen_tbl_ids):
            if tid:
                errors.append(f"dangling_render_map_table:{tid}")

    # 4. Inventory vs materialization.provenance.json
    if prov is not None:
        prov_objects = [o for o in (prov.get("objects") or ()) if isinstance(o, Mapping)]
        prov_figs: dict[str, Mapping[str, Any]] = {}
        prov_tbls: dict[str, Mapping[str, Any]] = {}
        for rec in prov_objects:
            kind = str(rec.get("kind") or "")
            oid = str(rec.get("object_id") or "")
            if kind == "figure":
                prov_figs[oid] = rec
            elif kind == "table":
                prov_tbls[oid] = rec

        for fid in sorted(seen_fig_ids):
            rec = prov_figs.get(fid)
            if rec is None:
                errors.append(f"figure_missing_from_provenance:{fid}")
            else:
                if rec.get("status") != "materialized":
                    if rec.get("pdf_input") == "available":
                        errors.append(f"figure_materialization_failed:{fid}:{rec.get('reason')}")
                    else:
                        warnings.append(f"figure_not_materialized_no_pdf:{fid}")
                elif bundle_dir is not None and rec.get("asset_path"):
                    asset_file = bundle_dir / str(rec["asset_path"])
                    if not asset_file.is_file() or asset_file.stat().st_size == 0:
                        errors.append(f"materialized_asset_missing_on_disk:{fid}:{rec['asset_path']}")

        for fid in sorted(prov_figs):
            if fid not in seen_fig_ids and not fid.startswith("unresolved_cluster_"):
                errors.append(f"dangling_provenance_figure:{fid}")

        for tid, tbl in sorted(tbl_by_id.items()):
            rec = prov_tbls.get(tid)
            if rec is None:
                if tbl.get("has_asset") or str(tbl.get("assistive_text") or "").strip():
                    errors.append(f"table_missing_from_provenance:{tid}")
            elif tbl.get("has_asset") and rec.get("status") != "materialized":
                if rec.get("pdf_input") == "available":
                    errors.append(f"table_materialization_failed:{tid}:{rec.get('reason')}")
                else:
                    warnings.append(f"table_not_materialized_no_pdf:{tid}")

        for tid in sorted(prov_tbls):
            if tid not in tbl_by_id:
                errors.append(f"dangling_provenance_table:{tid}")

    # 5. Soft completeness / reservation warnings
    for held in fig_inv.get("held_figures") or ():
        if isinstance(held, Mapping):
            warnings.append(f"held_figure:{held.get('figure_id') or held.get('legend_block_id')}")
    for res in fig_inv.get("association_reservations") or ():
        if isinstance(res, Mapping) and res.get("delivery_status") == "FAILED":
            warnings.append(f"reservation_delivery_failed:{res.get('resolved_figure_id')}")
    comp = fig_inv.get("figure_legend_completeness") or fig_inv.get("completeness") or {}
    if isinstance(comp, Mapping) and int(comp.get("gap_count") or 0) > 0:
        warnings.append(f"figure_legend_completeness_gap:{int(comp['gap_count'])}")

    return ConsistencyReport(
        doc_id=doc_id,
        passed=len(errors) == 0,
        error_count=len(errors),
        warning_count=len(warnings),
        errors=tuple(errors),
        warnings=tuple(warnings),
    )


def write_consistency_report(path: Path, report: ConsistencyReport) -> None:
    """Write ``ConsistencyReport`` deterministically to JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = consistency_report_to_dict(report)
    tmp = path.with_suffix(f"{path.suffix}.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)
