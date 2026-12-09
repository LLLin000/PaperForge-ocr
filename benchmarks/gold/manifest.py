"""Reproducible Run Manifest builder for PaperForge-ocr benchmarks.

Captures git commit/dirty state, package/stage versions, arbiter bundle hashes,
EngineOptions config hash, dataset file hashes, environment metadata, and
execution status counts without ever writing API keys or personal paths.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"

_HYGIENE_RE = re.compile(
    r"(?:[A-Za-z]:[/\\]+Users[/\\]+|[A-Za-z]:[/\\]+(?:L|Zotero|programs)[/\\-]+|sk-[A-Za-z0-9]{16,}|AIza[0-9A-Za-z\-_]{20,}|AQ\.[A-Za-z0-9\-_]{20,})",
    re.IGNORECASE,
)


def file_sha256(path: Path | None) -> str | None:
    if path is None or not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return "sha256:" + h.hexdigest()


def _pkg_version(mod_name: str, dist_name: str | None = None) -> str:
    try:
        mod = __import__(mod_name)
        ver = getattr(mod, "__version__", None)
        if ver:
            return str(ver)
    except Exception:
        return "not_installed"
    try:
        from importlib.metadata import version

        return str(version(dist_name or mod_name))
    except Exception:
        return "unknown"


def _git_info(repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    def _run(args: list[str]) -> str:
        try:
            proc = subprocess.run(
                ["git", *args],
                cwd=str(repo_root),
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            if proc.returncode == 0:
                return proc.stdout.strip()
        except Exception:
            pass
        return ""

    commit = _run(["rev-parse", "HEAD"]) or "unknown"
    short_commit = _run(["rev-parse", "--short", "HEAD"]) or "unknown"
    dirty_out = _run(["status", "--porcelain"])
    return {
        "git_commit": commit,
        "git_short_commit": short_commit,
        "git_dirty": bool(dirty_out),
    }


def _safe_load_engine_info() -> dict[str, Any]:
    if str(SRC_ROOT) not in sys.path:
        sys.path.insert(0, str(SRC_ROOT))
    engine_manifest_path = SRC_ROOT / "paperforge_ocr" / "engine_manifest.json"
    arbiter_manifest_path = SRC_ROOT / "paperforge_ocr" / "arbiter" / "models" / "manifest.json"

    engine_manifest: dict[str, Any] = {}
    if engine_manifest_path.is_file():
        engine_manifest = json.loads(engine_manifest_path.read_text(encoding="utf-8"))

    arbiter_manifest: dict[str, Any] = {}
    if arbiter_manifest_path.is_file():
        arbiter_manifest = json.loads(arbiter_manifest_path.read_text(encoding="utf-8"))

    return {
        "package_version": str(engine_manifest.get("engine_version") or "unknown"),
        "stage_versions": dict(engine_manifest.get("stage_versions") or {}),
        "engine_manifest_sha256": file_sha256(engine_manifest_path),
        "arbiter_bundle_version": str(
            arbiter_manifest.get("bundle_version") or arbiter_manifest.get("version") or "unknown"
        ),
        "arbiter_manifest_sha256": file_sha256(arbiter_manifest_path),
        "arbiter_artifact_sha256s": {
            fname: str(meta.get("sha256") or "")
            for fname, meta in (arbiter_manifest.get("files") or {}).items()
            if isinstance(meta, Mapping)
        },
    }


def assert_manifest_hygiene(payload: Any, label: str = "run_manifest") -> None:
    text = json.dumps(payload, ensure_ascii=False)
    m = _HYGIENE_RE.search(text)
    if m:
        raise ValueError(f"Hygiene violation in {label}: matched forbidden pattern")


def build_run_manifest(
    *,
    run_kind: str,
    seed: int | None = None,
    options_summary: Mapping[str, Any] | None = None,
    dataset_files: Mapping[str, Path | None] | None = None,
    dataset_meta: Mapping[str, Any] | None = None,
    providers: Sequence[Mapping[str, Any]] | None = None,
    execution_counts: Mapping[str, Any] | None = None,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a sanitized, reproducible benchmark Run Manifest."""
    now = dt.datetime.now(dt.UTC)
    git = _git_info()
    engine = _safe_load_engine_info()

    opts_hash = None
    if options_summary is not None:
        raw_opts = json.dumps(dict(options_summary), ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        opts_hash = "sha256:" + hashlib.sha256(raw_opts.encode("utf-8")).hexdigest()

    ram_gb = 0.0
    try:
        import psutil

        ram_gb = round(psutil.virtual_memory().total / 1e9, 1)
    except Exception:
        pass

    ds_hashes: dict[str, str] = {}
    for label, fpath in (dataset_files or {}).items():
        digest = file_sha256(fpath)
        if digest:
            ds_hashes[str(label)] = digest

    # Strip any accidental sensitive keys from providers metadata
    sanitized_providers: list[dict[str, Any]] = []
    for p in providers or ():
        clean_p = {
            str(k): v
            for k, v in p.items()
            if not any(tok in str(k).lower() for tok in ("key", "secret", "token", "password", "path"))
        }
        sanitized_providers.append(clean_p)

    manifest = {
        "schema_version": "1.0",
        "run_id": f"{now.strftime('%Y%m%d-%H%M%S')}-{git['git_short_commit']}",
        "recorded_at_utc": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "run_kind": run_kind,
        "seed": seed,
        "engine": {
            **git,
            **engine,
            "options_hash": opts_hash,
            "options": dict(options_summary) if options_summary is not None else None,
        },
        "datasets": {
            **(dict(dataset_meta) if dataset_meta else {}),
            "artifact_sha256s": ds_hashes,
        },
        "providers": sanitized_providers,
        "environment": {
            "os": f"{platform.system()} {platform.release()}",
            "python_version": platform.python_version(),
            "cpu_count": os.cpu_count() or 1,
            "ram_gb": ram_gb,
            "pdf_backend": "pdfium",
            "packages": {
                "pypdfium2": _pkg_version("pypdfium2", "pypdfium2"),
                "numpy": _pkg_version("numpy", "numpy"),
                "onnxruntime": _pkg_version("onnxruntime", "onnxruntime"),
                "pillow": _pkg_version("PIL", "pillow"),
                "scikit_learn": _pkg_version("sklearn", "scikit-learn"),
            },
        },
        "execution": dict(execution_counts) if execution_counts else {},
        "extra": dict(extra) if extra else {},
    }
    assert_manifest_hygiene(manifest, label=f"run_manifest({run_kind})")
    return manifest
