"""PaperForge-ocr command-line interface (``paperforge-ocr``)."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from paperforge_ocr import __version__
from paperforge_ocr.arbiter import DEFAULT_MODELS_DIR
from paperforge_ocr.export import project_bundle
from paperforge_ocr.ir import export_ir_schemas
from paperforge_ocr.providers import list_providers, resolve_provider
from paperforge_ocr.runtime import EngineOptions, derive_document, parse_document
from paperforge_ocr.storage import DocumentBundle


def _print_json(data: Any) -> None:
    print(json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True))
def _provider_config(value: str) -> dict[str, Any]:
    try:
        config = json.loads(value)
    except json.JSONDecodeError as exc:
        raise argparse.ArgumentTypeError(f"invalid JSON: {exc}") from exc
    if not isinstance(config, dict):
        raise argparse.ArgumentTypeError("provider config must be a JSON object")
    return config




def _check_models_bundle() -> dict[str, Any]:
    manifest_path = DEFAULT_MODELS_DIR / "manifest.json"
    if not manifest_path.is_file():
        return {"ok": False, "reason": "manifest_missing", "models_dir": str(DEFAULT_MODELS_DIR)}
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        files = manifest.get("files") or {}
        verified: dict[str, bool] = {}
        for fname, meta in files.items():
            fpath = DEFAULT_MODELS_DIR / fname
            if not fpath.is_file():
                verified[fname] = False
                continue
            data = fpath.read_bytes()
            verified[fname] = (
                len(data) == meta.get("size_bytes")
                and hashlib.sha256(data).hexdigest() == meta.get("sha256")
            )
        return {
            "ok": bool(verified) and all(verified.values()),
            "bundle_version": manifest.get("bundle_version", "unknown"),
            "files": verified,
        }
    except Exception as exc:
        return {"ok": False, "reason": str(exc)}


def _cmd_doctor(args: argparse.Namespace) -> int:
    deps = {
        pkg: importlib.util.find_spec(mod) is not None
        for pkg, mod in (
            ("pypdfium2", "pypdfium2"),
            ("numpy", "numpy"),
            ("onnxruntime", "onnxruntime"),
            ("pillow", "PIL"),
            ("pymupdf", "fitz"),
        )
    }
    models = _check_models_bundle()
    required_ok = all(deps[k] for k in ("pypdfium2", "numpy", "onnxruntime", "pillow")) and bool(models.get("ok"))
    report = {
        "version": __version__,
        "python": sys.version.split()[0],
        "status": "ok" if required_ok else "degraded",
        "dependencies": deps,
        "models": models,
        "providers": list(list_providers()),
    }
    if args.json:
        _print_json(report)
    else:
        print(f"paperforge-ocr {__version__} (python {report['python']}) -> {report['status']}")
        for name, ok in deps.items():
            tag = "OK" if ok else "MISSING"
            print(f"  dep {name}: {tag}")
        print(f"  models ({models.get('bundle_version', '?')}): {'OK' if models.get('ok') else 'FAIL'}")
        print(f"  providers: {', '.join(report['providers'])}")
    return 0 if required_ok else 1


def _cmd_providers(args: argparse.Namespace) -> int:
    items: list[dict[str, Any]] = []
    for name in list_providers():
        prov = resolve_provider(name)
        caps = prov.capabilities
        items.append(
            {
                "name": name,
                "provider_name": caps.provider_name,
                "provider_version": caps.provider_version,
                "execution_mode": caps.execution_mode.value,
                "coordinate_space": caps.coordinate_space.value,
                "supports_tables": caps.supports_tables,
                "supports_formulas": caps.supports_formulas,
                "supports_reading_order": caps.supports_reading_order,
                "max_batch_pages": caps.max_batch_pages,
            }
        )
    if args.json:
        _print_json({"providers": items})
    else:
        for item in items:
            print(
                f"{item['name']} ({item['provider_version']}, mode={item['execution_mode']}, "
                f"tables={item['supports_tables']}, formulas={item['supports_formulas']})"
            )
    return 0


def _cmd_schema(args: argparse.Namespace) -> int:
    schemas = export_ir_schemas()
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(schemas, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"Wrote IR schemas to {out_path}")
    else:
        _print_json(schemas)
    return 0


def _result_summary(res: Any) -> dict[str, Any]:
    return {
        "doc_id": res.doc_id,
        "bundle_dir": str(res.bundle_dir),
        "result_hash": res.result_hash,
        "raw_hash": res.raw_document.raw_hash,
        "overall_health": res.health.overall_status,
        "figure_status": res.health.figure_status,
        "table_status": res.health.table_status,
        "degradations": list(res.degradations),
        "consistency_passed": res.consistency.passed,
        "consistency_errors": list(res.consistency.errors),
        "page_count": len(res.raw_document.pages),
        "block_count": len(res.resolved_document.blocks),
        "figure_count": len(res.resolved_document.figures),
        "table_count": len(res.resolved_document.tables),
    }


def _options_from_args(args: argparse.Namespace) -> EngineOptions:
    return EngineOptions(
        arbiter_mode=args.arbiter,
        uncaged_seam1=not args.caged_seam1,
        pdf_backend=args.pdf_backend,
        materialize_assets=not args.no_materialize,
        export_markdown=not args.no_markdown,
    )


def _cmd_parse(args: argparse.Namespace) -> int:
    progress = None
    if args.progress:
        def progress(event: str, payload: dict[str, object]) -> None:
            print(json.dumps({"event": event, **payload}, ensure_ascii=False))

    res = parse_document(
        args.source,
        args.bundle,
        doc_id=args.doc_id,
        pdf_path=args.pdf,
        provider=args.provider,
        provider_config=args.provider_config,
        options=_options_from_args(args),
        progress=progress,
    )
    summary = _result_summary(res)
    if args.json:
        _print_json(summary)
    else:
        print(
            f"Parsed {summary['doc_id']} -> {summary['bundle_dir']} "
            f"(hash={summary['result_hash'][:12]}, health={summary['overall_health']}, "
            f"consistency={'PASS' if summary['consistency_passed'] else 'FAIL'})"
        )
    return 0 if res.consistency.passed else 2


def _cmd_rebuild(args: argparse.Namespace) -> int:
    res = derive_document(
        args.bundle,
        pdf_path=args.pdf,
        options=_options_from_args(args),
    )
    summary = _result_summary(res)
    if args.json:
        _print_json(summary)
    else:
        print(
            f"Rebuilt {summary['doc_id']} -> {summary['bundle_dir']} "
            f"(hash={summary['result_hash'][:12]}, health={summary['overall_health']}, "
            f"consistency={'PASS' if summary['consistency_passed'] else 'FAIL'})"
        )
    return 0 if res.consistency.passed else 2


def _cmd_inspect(args: argparse.Namespace) -> int:
    bundle = DocumentBundle(args.bundle)
    info = bundle.inspect()
    if args.json:
        _print_json(info)
    else:
        print(
            f"Bundle {info['doc_id']} ({info['bundle_dir']}): "
            f"hash_valid={info['hash_valid']}, result_hash={info['result_hash']}, "
            f"health={info['health'].get('overall', 'unknown')}"
        )
    return 0 if info.get("raw_exists") else 1


def _cmd_export(args: argparse.Namespace) -> int:
    res = project_bundle(
        args.bundle,
        args.output,
        format=args.format,
        mirror_root_markdown=args.mirror_root_markdown,
        asset_prefix=args.asset_prefix,
    )
    payload = {
        "doc_id": res.doc_id,
        "bundle_dir": str(res.bundle_dir),
        "output_dir": str(res.output_dir),
        "format": res.format,
        "bundle_result_hash": res.bundle_result_hash,
        "figure_count": res.figure_count,
        "table_count": res.table_count,
        "asset_count": res.asset_count,
        "files_written": list(res.files_written),
        "paths": dict(res.paths),
    }
    if args.json:
        _print_json(payload)
    else:
        print(
            f"Exported ({res.format}) {res.doc_id} -> {res.output_dir} "
            f"(hash={res.bundle_result_hash[:12]}, figures={res.figure_count}, "
            f"tables={res.table_count}, assets={res.asset_count})"
        )
    return 0


def _add_engine_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--pdf", default=None, help="Optional source PDF path for spans/vectors/cropping.")
    parser.add_argument(
        "--arbiter",
        choices=("hybrid", "geom_only", "off"),
        default="hybrid",
        help="Layer 2 ML arbiter mode (default: hybrid).",
    )
    parser.add_argument(
        "--caged-seam1",
        action="store_true",
        help="Restrict Seam 1 arbitration to legacy narrow slices instead of uncaged ML-First.",
    )
    parser.add_argument(
        "--pdf-backend",
        choices=("pdfium", "pymupdf"),
        default="pdfium",
        help="PDF backend (default: pdfium).",
    )
    parser.add_argument("--no-materialize", action="store_true", help="Skip figure/table image cropping.")
    parser.add_argument("--no-markdown", action="store_true", help="Skip GFM fulltext.md generation.")
    parser.add_argument("--json", action="store_true", help="Emit machine-readable JSON output.")


def build_parser() -> argparse.ArgumentParser:
    """Construct the ``paperforge-ocr`` argument parser."""
    parser = argparse.ArgumentParser(
        prog="paperforge-ocr",
        description="Standalone academic document parsing, layout, ML arbitration, and object association engine.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_parse = sub.add_parser("parse", help="Parse a source payload/PDF into a DocumentBundle.")
    p_parse.add_argument("source", help="Input payload path (ocr_payload.json / blocks.raw.jsonl / raw_document.json) or PDF.")
    p_parse.add_argument(
        "--bundle",
        "-b",
        "--output",
        "-o",
        dest="bundle",
        required=True,
        help="Output DocumentBundle directory.",
    )
    p_parse.add_argument("--doc-id", default=None, help="Override document identifier.")
    p_parse.add_argument("--provider", default="preparsed", help="OCR provider name (default: preparsed).")
    p_parse.add_argument(
        "--provider-config",
        type=_provider_config,
        default=None,
        help="Provider configuration as a JSON object.",
    )
    p_parse.add_argument(
        "--progress",
        action="store_true",
        help="Print provider progress events as JSONL before the summary.",
    )
    _add_engine_flags(p_parse)
    p_parse.set_defaults(func=_cmd_parse)

    p_rebuild = sub.add_parser("rebuild", help="Re-derive a DocumentBundle from immutable raw/ via derive_document().")
    p_rebuild.add_argument("bundle", help="Existing DocumentBundle directory containing raw/.")
    _add_engine_flags(p_rebuild)
    p_rebuild.set_defaults(func=_cmd_rebuild)

    p_inspect = sub.add_parser("inspect", help="Inspect a DocumentBundle's manifest, hashes, health, and consistency.")
    p_inspect.add_argument("bundle", help="DocumentBundle directory to inspect.")
    p_inspect.add_argument("--json", action="store_true", help="Emit machine-readable JSON output.")
    p_inspect.set_defaults(func=_cmd_inspect)

    p_doctor = sub.add_parser("doctor", help="Check runtime dependencies, model bundle SHA-256, and providers.")
    p_doctor.add_argument("--json", action="store_true", help="Emit machine-readable JSON output.")
    p_doctor.set_defaults(func=_cmd_doctor)

    p_providers = sub.add_parser("providers", help="List registered OCR providers and capabilities.")
    p_providers.add_argument("--json", action="store_true", help="Emit machine-readable JSON output.")
    p_providers.set_defaults(func=_cmd_providers)

    p_schema = sub.add_parser("schema", help="Export 5-Layer IR JSON Schema.")
    p_schema.add_argument(
        "--output",
        "-o",
        "--out",
        dest="out",
        default=None,
        help="Optional output file path (stdout if omitted).",
    )
    p_schema.set_defaults(func=_cmd_schema)

    p_export = sub.add_parser("export", help="Project a DocumentBundle to a standalone GFM or Obsidian layout.")
    p_export.add_argument("bundle", help="Source DocumentBundle directory.")
    p_export.add_argument("--output", "-o", required=True, help="Target output directory.")
    p_export.add_argument(
        "--format",
        choices=("gfm", "obsidian"),
        default="gfm",
        help="Markdown link format (default: gfm).",
    )
    p_export.add_argument(
        "--mirror-root-markdown",
        action="store_true",
        help="Also write fulltext.md at the root of the output directory.",
    )
    p_export.add_argument(
        "--asset-prefix",
        default="assets",
        help="Asset path prefix used in GFM image links (default: assets).",
    )
    p_export.add_argument("--json", action="store_true", help="Emit machine-readable JSON output.")
    p_export.set_defaults(func=_cmd_export)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for ``paperforge-ocr``."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
