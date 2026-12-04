"""Opt-in PaperForge V2 compatibility exporter (Phase 5 Track B).

Reads ONLY from an existing finished ``DocumentBundle`` without mutating the
bundle or re-running derivation, and projects to the legacy PaperForge V2
directory layout (`canonical/`, `structure/`, `render/`, `assets/`, `health/`,
`index/`, `meta.json`).

Obsidian ``![[render/...]]`` wikilink conversion lives strictly here and never
inside core ``export/`` or ``materialization/``.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from paperforge_ocr.ir.geometry import CoordinateSpace
from paperforge_ocr.materialization.objects import (
    render_figure_object_markdown,
    render_table_object_markdown,
)
from paperforge_ocr.runtime.errors import BundleCorruptionError
from paperforge_ocr.storage.bundle import (
    DocumentBundle,
    dump_canonical_json,
    dump_canonical_jsonl,
    write_text_atomic,
)

V2_RESULT_HASH_ARTIFACTS: tuple[str, ...] = (
    "structure/blocks.structured.jsonl",
    "index/structure-tree.json",
    "index/role-index.json",
)

_RE_GFM_FIG_IMG = re.compile(r"!\[[^\]]*\]\(assets/figures/([^)/]+)\.[^)]+\)")
_RE_GFM_TBL_IMG = re.compile(r"!\[[^\]]*\]\(assets/tables/([^)/]+)\.[^)]+\)")
_RE_OBJ_MD_IMG = re.compile(r"!\[\]\((assets/[^)]+)\)")


@dataclass(frozen=True, slots=True)
class V2ExportResult:
    """Result metadata emitted by ``export_paperforge_v2``."""

    doc_id: str
    bundle_dir: Path
    target_dir: Path
    bundle_result_hash: str
    v2_result_hash: str
    figure_count: int
    table_count: int
    asset_count: int
    paths: Mapping[str, str] = field(default_factory=dict)


def _compute_v2_result_hash(target_dir: Path) -> str:
    """Compute V2-compatible concatenated SHA-256 over the 3 canonical V2 artifacts."""
    digest = hashlib.sha256()
    for rel in V2_RESULT_HASH_ARTIFACTS:
        p = target_dir / rel
        if not p.is_file():
            raise BundleCorruptionError(f"Missing V2 artifact for result hash: {p}")
        with p.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()


def _convert_gfm_to_v2_embeds(markdown: str) -> str:
    """Convert GFM figure/table asset image links into Obsidian V2 embeds."""
    converted = _RE_GFM_FIG_IMG.sub(r"![[render/figures/\1.md]]", markdown)
    converted = _RE_GFM_TBL_IMG.sub(r"![[render/tables/\1.md]]", converted)
    return converted


def _convert_object_md_to_v2(markdown: str) -> str:
    """Rewrite bundle-relative ``assets/...`` image links to V2 ``../../assets/...``."""
    return _RE_OBJ_MD_IMG.sub(r"![](../../\1)", markdown)


def _read_json(path: Path, default: Any = None) -> Any:
    if not path.is_file():
        return {} if default is None else default
    return json.loads(path.read_text(encoding="utf-8"))


def export_paperforge_v2(
    bundle_dir: Path | str,
    target_dir: Path | str,
) -> V2ExportResult:
    """Project a finished ``DocumentBundle`` into the PaperForge V2 directory layout."""
    from paperforge_ocr import __version__

    bundle = DocumentBundle(bundle_dir)
    if not bundle.raw_document_path.is_file():
        raise BundleCorruptionError(f"Bundle missing raw/raw_document.json: {bundle.root}")
    if not bundle.manifest_path.is_file() or not bundle.result_hash_path.is_file():
        raise BundleCorruptionError(f"Bundle missing committed manifest/result-hash: {bundle.root}")

    raw_doc = bundle.load_raw()
    manifest = _read_json(bundle.manifest_path, {})
    bundle_result_hash = bundle.result_hash_path.read_text(encoding="utf-8").strip()

    fig_inv = _read_json(bundle.derived_dir / "figure_inventory.json", {})
    tbl_inv = _read_json(bundle.derived_dir / "table_inventory.json", {})
    reader_figs = _read_json(bundle.derived_dir / "reader_figures.json", {})
    render_map = _read_json(bundle.exports_dir / "render-map.json", {})
    role_index = _read_json(bundle.exports_dir / "role-index.json", {})
    structure_tree = _read_json(bundle.exports_dir / "structure-tree.json", {})
    health = _read_json(bundle.quality_dir / "health.json", {})

    structured_path = bundle.derived_dir / "blocks.structured.jsonl"
    if not structured_path.is_file():
        raise BundleCorruptionError(f"Bundle missing derived/blocks.structured.jsonl: {bundle.root}")
    structured_text = structured_path.read_text(encoding="utf-8")

    decisions_path = bundle.derived_dir / "decisions.jsonl"
    decisions_text = decisions_path.read_text(encoding="utf-8") if decisions_path.is_file() else ""

    fulltext_path = bundle.exports_dir / "fulltext.md"
    fulltext_gfm = fulltext_path.read_text(encoding="utf-8") if fulltext_path.is_file() else ""

    out = Path(target_dir)
    out.mkdir(parents=True, exist_ok=True)

    # 1. canonical/blocks.raw.jsonl (projected from immutable L1 RawDocument)
    raw_rows: list[dict[str, Any]] = []
    for rp in sorted(raw_doc.pages, key=lambda p: p.page):
        pw = float(rp.width) if rp.width > 1.0 else 1200.0
        ph = float(rp.height) if rp.height > 1.0 else 1600.0
        for rb in rp.blocks:
            bb = (
                rb.raw_bbox.to_list()
                if rb.raw_bbox is not None and rp.width > 1.0
                else rb.bbox.denormalize(CoordinateSpace.PROVIDER, pw, ph).to_list()
            )
            row: dict[str, Any] = {
                "doc_id": raw_doc.doc_id,
                "paper_id": raw_doc.doc_id,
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
            raw_rows.append(row)
    write_text_atomic(out / "canonical" / "blocks.raw.jsonl", dump_canonical_jsonl(raw_rows))

    # 2. structure/
    write_text_atomic(out / "structure" / "blocks.structured.jsonl", structured_text)
    write_text_atomic(out / "structure" / "figure_inventory.json", dump_canonical_json(fig_inv))
    write_text_atomic(out / "structure" / "table_inventory.json", dump_canonical_json(tbl_inv))
    write_text_atomic(out / "structure" / "reader_figures.json", dump_canonical_json(reader_figs))

    # 3. assets/
    dst_assets = out / "assets"
    if dst_assets.exists():
        shutil.rmtree(dst_assets)
    for sub in ("figures", "tables", "orphans"):
        (dst_assets / sub).mkdir(parents=True, exist_ok=True)
    asset_count = 0
    if bundle.assets_dir.is_dir():
        for src_file in sorted(bundle.assets_dir.rglob("*")):
            if not src_file.is_file():
                continue
            rel = src_file.relative_to(bundle.assets_dir)
            dst_file = dst_assets / rel
            dst_file.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_file, dst_file)
            asset_count += 1

    # 4. render/ (fulltext.md with V2 Obsidian embeds + figures/*.md + tables/*.md)
    render_fig_dir = out / "render" / "figures"
    render_tbl_dir = out / "render" / "tables"
    render_fig_dir.mkdir(parents=True, exist_ok=True)
    render_tbl_dir.mkdir(parents=True, exist_ok=True)

    exported_figs_dir = bundle.exports_dir / "figures"
    written_fig_ids: set[str] = set()
    if exported_figs_dir.is_dir():
        for md_file in sorted(exported_figs_dir.glob("*.md")):
            v2_obj_md = _convert_object_md_to_v2(md_file.read_text(encoding="utf-8"))
            write_text_atomic(render_fig_dir / md_file.name, v2_obj_md)
            written_fig_ids.add(md_file.stem)

    for idx, fig in enumerate(fig_inv.get("matched_figures") or ()):
        if not isinstance(fig, Mapping):
            continue
        if fig.get("association_status") in {"RESERVED", "HOLD"}:
            continue
        fid = str(fig.get("figure_id") or f"figure_{idx + 1:03d}")
        if fid in written_fig_ids:
            continue
        has_img = (dst_assets / "figures" / f"{fid}.jpg").is_file()
        obj_md = render_figure_object_markdown(
            {
                "figure_id": fid,
                "display_label": fig.get("display_label"),
                "page": fig.get("page"),
                "caption": fig.get("text") or fig.get("caption_text") or "",
                "image_relpath": f"assets/figures/{fid}.jpg",
                "was_cropped": has_img,
            }
        )
        write_text_atomic(render_fig_dir / f"{fid}.md", _convert_object_md_to_v2(obj_md).strip() + "\n")
        written_fig_ids.add(fid)

    exported_tbls_dir = bundle.exports_dir / "tables"
    written_tbl_ids: set[str] = set()
    if exported_tbls_dir.is_dir():
        for md_file in sorted(exported_tbls_dir.glob("*.md")):
            v2_obj_md = _convert_object_md_to_v2(md_file.read_text(encoding="utf-8"))
            write_text_atomic(render_tbl_dir / md_file.name, v2_obj_md)
            written_tbl_ids.add(md_file.stem)

    for idx, tbl in enumerate(tbl_inv.get("tables") or ()):
        if not isinstance(tbl, Mapping):
            continue
        tid = str(tbl.get("table_id") or f"table_{idx + 1:03d}")
        if tid in written_tbl_ids:
            continue
        has_img = (dst_assets / "tables" / f"{tid}.jpg").is_file()
        obj_md = render_table_object_markdown(
            {
                "table_id": tid,
                "page": tbl.get("page"),
                "caption": tbl.get("caption_text") or "",
                "image_relpath": f"assets/tables/{tid}.jpg",
                "was_cropped": has_img,
                "formal_table_number": tbl.get("formal_table_number") or tbl.get("table_number"),
                "note_texts": tbl.get("note_texts") or [],
                "assistive_text": tbl.get("assistive_text") or "",
            }
        )
        write_text_atomic(render_tbl_dir / f"{tid}.md", _convert_object_md_to_v2(obj_md).strip() + "\n")
        written_tbl_ids.add(tid)

    prov_src = bundle.exports_dir / "materialization.provenance.json"
    if prov_src.is_file():
        write_text_atomic(out / "render" / "materialization.provenance.json", prov_src.read_text(encoding="utf-8"))

    v2_fulltext = _convert_gfm_to_v2_embeds(fulltext_gfm)
    write_text_atomic(out / "render" / "fulltext.md", v2_fulltext)
    write_text_atomic(out / "render" / "render-map.json", dump_canonical_json(render_map))

    # 5. health/
    write_text_atomic(out / "health" / "ocr_health.json", dump_canonical_json(health))
    write_text_atomic(out / "health" / "decision_log.jsonl", decisions_text)

    # 6. index/
    write_text_atomic(out / "index" / "role-index.json", dump_canonical_json(role_index))
    write_text_atomic(out / "index" / "structure-tree.json", dump_canonical_json(structure_tree))
    v2_result_hash = _compute_v2_result_hash(out)
    write_text_atomic(out / "index" / "result-hash.txt", v2_result_hash)

    # 7. meta.json
    meta_payload: dict[str, Any] = {
        "doc_id": raw_doc.doc_id,
        "engine": "paperforge-ocr",
        "engine_version": __version__,
        "ocr_provider": raw_doc.provider_name,
        "provider_version": raw_doc.provider_version,
        "raw_version": "2.0.0",
        "raw_hash": raw_doc.raw_hash,
        "bundle_result_hash": bundle_result_hash,
        "v2_result_hash": v2_result_hash,
        "ocr_health_overall": health.get("overall", "unknown"),
        "page_count": len(raw_doc.pages),
        "block_count": manifest.get("block_count", len(raw_doc.all_blocks)),
        "path_map": {
            "structured_truth": "assets/",
            "compat_version": "paperforge_v2",
        },
    }
    write_text_atomic(out / "meta.json", dump_canonical_json(meta_payload))

    return V2ExportResult(
        doc_id=raw_doc.doc_id,
        bundle_dir=bundle.root,
        target_dir=out,
        bundle_result_hash=bundle_result_hash,
        v2_result_hash=v2_result_hash,
        figure_count=len(fig_inv.get("matched_figures") or ()),
        table_count=len(tbl_inv.get("tables") or ()),
        asset_count=asset_count,
        paths={
            "canonical_raw": "canonical/blocks.raw.jsonl",
            "structured_blocks": "structure/blocks.structured.jsonl",
            "fulltext": "render/fulltext.md",
            "health": "health/ocr_health.json",
            "result_hash": "index/result-hash.txt",
            "meta": "meta.json",
        },
    )
