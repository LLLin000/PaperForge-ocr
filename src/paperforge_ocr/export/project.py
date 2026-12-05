"""Generic, host-agnostic downstream bundle projection (GFM or Obsidian Markdown).

Reads ONLY from an existing committed ``DocumentBundle`` without mutating it
or re-running derivation, and projects clean standalone deliverables into a
target output directory.
"""

from __future__ import annotations

import json
import re
import shutil
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from paperforge_ocr.materialization.objects import (
    render_figure_object_markdown,
    render_table_object_markdown,
)
from paperforge_ocr.runtime.errors import BundleCorruptionError
from paperforge_ocr.storage.bundle import (
    DocumentBundle,
    dump_canonical_json,
    write_text_atomic,
)

_RE_GFM_FIG_IMG = re.compile(r"!\[[^\]]*\]\(assets/figures/([^)/]+)\.[^)]+\)")
_RE_GFM_TBL_IMG = re.compile(r"!\[[^\]]*\]\(assets/tables/([^)/]+)\.[^)]+\)")
_RE_GFM_ASSET_LINK = re.compile(r"(!\[[^\]]*\]\()assets/([^)]+)\)")
_RE_OBJ_MD_IMG = re.compile(r"!\[\]\((assets/[^)]+)\)")


@dataclass(frozen=True, slots=True)
class ProjectionResult:
    """Result metadata emitted by ``project_bundle``."""

    doc_id: str
    bundle_dir: Path
    output_dir: Path
    format: Literal["gfm", "obsidian"]
    bundle_result_hash: str
    figure_count: int
    table_count: int
    asset_count: int
    files_written: tuple[str, ...] = ()
    paths: Mapping[str, str] = field(default_factory=dict)


def _read_json(path: Path, default: Any = None) -> Any:
    if not path.is_file():
        return {} if default is None else default
    return json.loads(path.read_text(encoding="utf-8"))


def _rewrite_gfm_asset_prefix(markdown: str, asset_prefix: str) -> str:
    clean_prefix = (asset_prefix or "assets").rstrip("/") or "assets"
    if clean_prefix == "assets":
        return markdown
    return _RE_GFM_ASSET_LINK.sub(rf"\1{clean_prefix}/\2)", markdown)


def _convert_gfm_to_obsidian_embeds(markdown: str) -> str:
    converted = _RE_GFM_FIG_IMG.sub(r"![[render/figures/\1.md]]", markdown)
    converted = _RE_GFM_TBL_IMG.sub(r"![[render/tables/\1.md]]", converted)
    return converted


def _rewrite_object_md_image_links(markdown: str, asset_prefix: str) -> str:
    clean_prefix = (asset_prefix or "assets").rstrip("/") or "assets"
    if clean_prefix.startswith(("/", "http://", "https://", "..")):
        target_prefix = clean_prefix
    else:
        target_prefix = f"../../{clean_prefix}"

    def _repl(match: re.Match[str]) -> str:
        rel_after_assets = match.group(1)[len("assets/") :]
        return f"![]({target_prefix}/{rel_after_assets})"

    return _RE_OBJ_MD_IMG.sub(_repl, markdown)


def project_bundle(
    bundle_dir: Path | str,
    output_dir: Path | str,
    *,
    format: Literal["gfm", "obsidian"] = "gfm",
    mirror_root_markdown: bool = False,
    asset_prefix: str = "assets",
) -> ProjectionResult:
    """Project a finalized ``DocumentBundle`` to a clean standalone directory layout."""
    from paperforge_ocr import __version__

    if format not in ("gfm", "obsidian"):
        raise ValueError(f"Unsupported projection format: {format!r} (expected 'gfm' or 'obsidian')")

    bundle = DocumentBundle(bundle_dir)
    if not bundle.raw_document_path.is_file():
        raise BundleCorruptionError(f"Bundle missing raw/raw_document.json: {bundle.root}")
    if not bundle.manifest_path.is_file() or not bundle.result_hash_path.is_file():
        raise BundleCorruptionError(f"Bundle missing committed manifest/result-hash: {bundle.root}")

    structured_path = bundle.derived_dir / "blocks.structured.jsonl"
    if not structured_path.is_file():
        raise BundleCorruptionError(f"Bundle missing derived/blocks.structured.jsonl: {bundle.root}")

    raw_doc = bundle.load_raw()
    manifest = _read_json(bundle.manifest_path, {})
    bundle_result_hash = bundle.result_hash_path.read_text(encoding="utf-8").strip()

    fig_inv = _read_json(bundle.derived_dir / "figure_inventory.json", {})
    tbl_inv = _read_json(bundle.derived_dir / "table_inventory.json", {})
    reader_figs = _read_json(bundle.derived_dir / "reader_figures.json", {})
    render_map = _read_json(bundle.exports_dir / "render-map.json", {})
    role_index = _read_json(bundle.exports_dir / "role-index.json", {})
    structure_tree = _read_json(bundle.exports_dir / "structure-tree.json", {})
    frontmatter = _read_json(bundle.exports_dir / "frontmatter.json", {})
    health = _read_json(bundle.quality_dir / "health.json", {})
    readiness = _read_json(bundle.quality_dir / "readiness.json", {})
    consistency = _read_json(bundle.quality_dir / "consistency.json", {})

    structured_text = structured_path.read_text(encoding="utf-8")
    decisions_path = bundle.derived_dir / "decisions.jsonl"
    decisions_text = decisions_path.read_text(encoding="utf-8") if decisions_path.is_file() else ""
    fulltext_path = bundle.exports_dir / "fulltext.md"
    fulltext_gfm = fulltext_path.read_text(encoding="utf-8") if fulltext_path.is_file() else ""

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    written: list[str] = []

    def _write(rel: str, text: str) -> None:
        write_text_atomic(out / rel, text)
        written.append(rel)

    # 1. Copy assets/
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
            written.append(f"assets/{rel.as_posix()}")
            asset_count += 1

    # 2. Render per-object markdown (figures/*.md and tables/*.md)
    render_fig_dir = out / "render" / "figures"
    render_tbl_dir = out / "render" / "tables"
    render_fig_dir.mkdir(parents=True, exist_ok=True)
    render_tbl_dir.mkdir(parents=True, exist_ok=True)

    exported_figs_dir = bundle.exports_dir / "figures"
    written_fig_ids: set[str] = set()
    if exported_figs_dir.is_dir():
        for md_file in sorted(exported_figs_dir.glob("*.md")):
            obj_md = _rewrite_object_md_image_links(md_file.read_text(encoding="utf-8"), asset_prefix)
            _write(f"render/figures/{md_file.name}", obj_md)
            written_fig_ids.add(md_file.stem)

    for idx, fig in enumerate(fig_inv.get("matched_figures") or ()):
        if not isinstance(fig, Mapping):
            continue
        if fig.get("association_status") in {"RESERVED", "HOLD"}:
            continue
        if fig.get("settlement_type") == "cross_page_reservation" and not fig.get("matched_assets"):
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
        _write(f"render/figures/{fid}.md", _rewrite_object_md_image_links(obj_md, asset_prefix).strip() + "\n")
        written_fig_ids.add(fid)

    exported_tbls_dir = bundle.exports_dir / "tables"
    written_tbl_ids: set[str] = set()
    if exported_tbls_dir.is_dir():
        for md_file in sorted(exported_tbls_dir.glob("*.md")):
            obj_md = _rewrite_object_md_image_links(md_file.read_text(encoding="utf-8"), asset_prefix)
            _write(f"render/tables/{md_file.name}", obj_md)
            written_tbl_ids.add(md_file.stem)

    for idx, tbl in enumerate(tbl_inv.get("tables") or ()):
        if not isinstance(tbl, Mapping):
            continue
        tid = str(tbl.get("table_id") or f"table_{idx + 1:03d}")
        if tid in written_tbl_ids:
            continue
        has_img = (dst_assets / "tables" / f"{tid}.jpg").is_file()
        assistive = str(tbl.get("assistive_text") or tbl.get("html_content") or "").strip()
        if not has_img and not tbl.get("has_asset") and not assistive:
            continue
        obj_md = render_table_object_markdown(
            {
                "table_id": tid,
                "page": tbl.get("page"),
                "caption": tbl.get("caption_text") or "",
                "image_relpath": f"assets/tables/{tid}.jpg",
                "was_cropped": has_img,
                "formal_table_number": tbl.get("formal_table_number") or tbl.get("table_number"),
                "note_texts": tbl.get("note_texts") or [],
                "assistive_text": assistive,
            }
        )
        _write(f"render/tables/{tid}.md", _rewrite_object_md_image_links(obj_md, asset_prefix).strip() + "\n")
        written_tbl_ids.add(tid)

    prov_src = next(
        (
            p
            for p in (
                bundle.exports_dir / "materialization.provenance.json",
                bundle.derived_dir / "materialization.provenance.json",
                bundle.assets_dir / "materialization.provenance.json",
            )
            if p.is_file()
        ),
        None,
    )
    if prov_src is not None:
        _write("render/materialization.provenance.json", prov_src.read_text(encoding="utf-8"))

    # 3. Render fulltext.md (GFM or Obsidian)
    if format == "obsidian":
        projected_fulltext = _convert_gfm_to_obsidian_embeds(fulltext_gfm)
    else:
        projected_fulltext = _rewrite_gfm_asset_prefix(fulltext_gfm, asset_prefix)

    _write("render/fulltext.md", projected_fulltext)
    if mirror_root_markdown:
        _write("fulltext.md", projected_fulltext)
    _write("render/render-map.json", dump_canonical_json(render_map))

    # 4. Derived IR & Indexes & Quality
    _write("derived/blocks.structured.jsonl", structured_text)
    _write("derived/figure_inventory.json", dump_canonical_json(fig_inv))
    _write("derived/table_inventory.json", dump_canonical_json(tbl_inv))
    _write("derived/reader_figures.json", dump_canonical_json(reader_figs))
    if decisions_text:
        _write("derived/decisions.jsonl", decisions_text)

    _write("indexes/role-index.json", dump_canonical_json(role_index))
    _write("indexes/structure-tree.json", dump_canonical_json(structure_tree))
    _write("indexes/frontmatter.json", dump_canonical_json(frontmatter))

    _write("quality/health.json", dump_canonical_json(health))
    _write("quality/readiness.json", dump_canonical_json(readiness))
    _write("quality/consistency.json", dump_canonical_json(consistency))

    # 5. Generic export manifest (zero host-specific identifiers)
    fig_count = len(fig_inv.get("matched_figures") or ())
    tbl_count = len(tbl_inv.get("tables") or ())
    export_manifest: dict[str, Any] = {
        "schema_version": "1.0.0",
        "doc_id": raw_doc.doc_id,
        "engine": "paperforge-ocr",
        "engine_version": __version__,
        "provider_name": raw_doc.provider_name,
        "provider_version": raw_doc.provider_version,
        "format": format,
        "asset_prefix": (asset_prefix or "assets").rstrip("/") or "assets",
        "mirror_root_markdown": bool(mirror_root_markdown),
        "raw_hash": raw_doc.raw_hash,
        "bundle_result_hash": bundle_result_hash,
        "page_count": len(raw_doc.pages),
        "block_count": manifest.get("block_count", len(raw_doc.all_blocks)),
        "figure_count": fig_count,
        "table_count": tbl_count,
        "asset_count": asset_count,
    }
    _write("export.manifest.json", dump_canonical_json(export_manifest))

    paths: dict[str, str] = {
        "fulltext": "render/fulltext.md",
        "render_map": "render/render-map.json",
        "structured_blocks": "derived/blocks.structured.jsonl",
        "figure_inventory": "derived/figure_inventory.json",
        "table_inventory": "derived/table_inventory.json",
        "role_index": "indexes/role-index.json",
        "structure_tree": "indexes/structure-tree.json",
        "frontmatter": "indexes/frontmatter.json",
        "health": "quality/health.json",
        "readiness": "quality/readiness.json",
        "consistency": "quality/consistency.json",
        "manifest": "export.manifest.json",
    }
    if mirror_root_markdown:
        paths["root_fulltext"] = "fulltext.md"

    return ProjectionResult(
        doc_id=raw_doc.doc_id,
        bundle_dir=bundle.root,
        output_dir=out,
        format=format,
        bundle_result_hash=bundle_result_hash,
        figure_count=fig_count,
        table_count=tbl_count,
        asset_count=asset_count,
        files_written=tuple(sorted(written)),
        paths=paths,
    )
