"""Transactional DocumentBundle storage with immutable raw/ and atomic commits."""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import shutil
import tempfile
import time
import uuid
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from paperforge_ocr.ir.layers import RawDocument
from paperforge_ocr.ir.schema import from_dict, to_dict
from paperforge_ocr.runtime.errors import BundleCorruptionError

BUNDLE_SCHEMA_VERSION = "2.0.0"

RESULT_HASH_ARTIFACTS: tuple[str, ...] = (
    "derived/blocks.structured.jsonl",
    "derived/figure_inventory.json",
    "derived/table_inventory.json",
    "exports/fulltext.md",
    "exports/render-map.json",
    "exports/role-index.json",
    "exports/structure-tree.json",
)

_DERIVED_DIR_TARGETS: tuple[str, ...] = (
    "evidence",
    "derived",
    "assets",
    "exports",
    "quality",
)

_DERIVED_FILE_TARGETS: tuple[str, ...] = (
    "bundle.manifest.json",
    "result-hash.txt",
)


def _json_default(obj: Any) -> Any:
    if isinstance(obj, (set, frozenset)):
        return sorted(obj, key=lambda x: str(x))
    if isinstance(obj, Path):
        return obj.as_posix()
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def dump_canonical_json(data: Any) -> str:
    """Serialize data deterministically to UTF-8 JSON with sorted keys."""
    return json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True, default=_json_default) + "\n"


def dump_compact_json(data: Any) -> str:
    """Serialize data deterministically to compact UTF-8 JSON with sorted keys."""
    return (
        json.dumps(
            data,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
            default=_json_default,
        )
        + "\n"
    )


def dump_canonical_jsonl(rows: Sequence[Mapping[str, Any]]) -> str:
    """Serialize row sequence deterministically to JSONL."""
    return "".join(
        json.dumps(dict(row), ensure_ascii=False, sort_keys=True, default=_json_default) + "\n"
        for row in rows
    )


def write_text_atomic(path: Path, text: str) -> None:
    """Atomically write UTF-8 text via sibling temp file and ``os.replace``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            with contextlib.suppress(OSError):
                tmp_path.unlink()


def compute_pdf_fingerprint(pdf_path: Path | str | None) -> str:
    """Compute SHA-256 fingerprint of the source PDF, or ``'none'`` when absent."""
    if not pdf_path:
        return "none"
    p = Path(pdf_path)
    if not p.is_file():
        return "none"
    digest = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return "sha256:" + digest.hexdigest()


def compute_engine_config_hash(options: Any) -> str:
    """Compute deterministic SHA-256 digest of ``EngineOptions`` / config mapping."""
    if hasattr(options, "__dataclass_fields__"):
        payload = {f: getattr(options, f) for f in options.__dataclass_fields__}
    elif isinstance(options, Mapping):
        payload = dict(options)
    else:
        payload = {"options": repr(options)}
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return "sha256:" + hashlib.sha256(raw.encode("utf-8")).hexdigest()


def compute_stage_fingerprints(
    *,
    raw_hash: str,
    pdf_fingerprint: str,
    engine_config_hash: str,
    model_version: str,
) -> dict[str, str]:
    """Compute per-stage provenance fingerprints and combined derivation fingerprint."""
    components = {
        "raw_hash": raw_hash,
        "pdf_fingerprint": pdf_fingerprint,
        "engine_config_hash": engine_config_hash,
        "model_version": model_version,
    }
    combined_raw = json.dumps(components, sort_keys=True, separators=(",", ":"))
    return {
        **components,
        "stage_fingerprint": "sha256:" + hashlib.sha256(combined_raw.encode("utf-8")).hexdigest(),
    }


def compute_result_hash(
    bundle_dir: Path,
    *,
    artifacts: Sequence[str] = RESULT_HASH_ARTIFACTS,
) -> str | None:
    """Compute deterministic SHA-256 over canonical derived & exported artifacts.

    Returns ``None`` if any required artifact is missing.
    """
    digest = hashlib.sha256()
    for rel in artifacts:
        target = bundle_dir / rel
        if not target.is_file():
            return None
        digest.update(rel.encode("utf-8"))
        digest.update(b"\x00")
        digest.update(target.read_bytes())
        digest.update(b"\x00")
    return digest.hexdigest()


def _replace_with_retry(src: Path, dst: Path, *, attempts: int = 10) -> None:
    """Invoke ``os.replace`` with brief backoff for transient Windows AV/indexer locks."""
    for idx in range(attempts):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if idx == attempts - 1:
                raise
            time.sleep(min(0.2, 0.01 * (1.5**idx)))
        except OSError as exc:
            if getattr(exc, "winerror", None) in (5, 32) and idx < attempts - 1:
                time.sleep(min(0.2, 0.01 * (1.5**idx)))
            else:
                raise


def _remove_path(path: Path) -> None:
    if path.is_dir() and not path.is_symlink():
        with contextlib.suppress(OSError):
            shutil.rmtree(path)
    else:
        with contextlib.suppress(OSError):
            path.unlink()


def recover_bundle_journal(bundle_dir: Path) -> None:
    """Restore previous derived artifacts if a prior ``write_derived_atomic`` crashed."""
    journal_path = bundle_dir / ".bundle-journal.json"
    if not journal_path.is_file():
        return
    try:
        journal = json.loads(journal_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        with contextlib.suppress(OSError):
            journal_path.unlink()
        return

    status = str(journal.get("status") or "")
    stage_root = Path(str(journal.get("stage_root") or ""))
    backup_root = Path(str(journal.get("backup_root") or ""))
    if status == "committing":
        for entry in reversed(journal.get("targets") or ()):
            target = Path(str(entry.get("target") or ""))
            backup = Path(str(entry.get("backup") or ""))
            if backup.exists():
                _remove_path(target)
                target.parent.mkdir(parents=True, exist_ok=True)
                with contextlib.suppress(OSError):
                    _replace_with_retry(backup, target)
    with contextlib.suppress(OSError):
        journal_path.unlink()
    if stage_root.name:
        _remove_path(stage_root)
    if backup_root.name:
        _remove_path(backup_root)


class DocumentBundle:
    """Transactional filesystem layout for a single parsed document."""

    def __init__(self, bundle_dir: Path | str) -> None:
        self.root = Path(bundle_dir)

    @property
    def raw_dir(self) -> Path:
        return self.root / "raw"

    @property
    def raw_document_path(self) -> Path:
        return self.raw_dir / "raw_document.json"

    @property
    def raw_meta_path(self) -> Path:
        return self.raw_dir / "raw_meta.json"

    @property
    def evidence_dir(self) -> Path:
        return self.root / "evidence"

    @property
    def derived_dir(self) -> Path:
        return self.root / "derived"

    @property
    def assets_dir(self) -> Path:
        return self.root / "assets"

    @property
    def exports_dir(self) -> Path:
        return self.root / "exports"

    @property
    def quality_dir(self) -> Path:
        return self.root / "quality"

    @property
    def manifest_path(self) -> Path:
        return self.root / "bundle.manifest.json"

    @property
    def result_hash_path(self) -> Path:
        return self.root / "result-hash.txt"

    def exists(self) -> bool:
        return self.raw_document_path.is_file()

    def write_raw_once(
        self,
        raw_doc: RawDocument,
        *,
        source_meta: Mapping[str, Any] | None = None,
    ) -> Path:
        """Persist immutable L1 ``RawDocument`` into ``raw/`` exactly once (Principle A2).

        If ``raw/raw_document.json`` already exists with the same ``raw_hash``, this
        method is a strict no-op (never rewrites ``raw/``). If an existing ``raw/``
        carries a different ``raw_hash``, raises ``BundleCorruptionError``.
        """
        if self.raw_document_path.is_file():
            existing = self.load_raw()
            if existing.raw_hash and raw_doc.raw_hash and existing.raw_hash != raw_doc.raw_hash:
                raise BundleCorruptionError(
                    f"Refusing to overwrite immutable raw/ in {self.root}: "
                    f"existing raw_hash={existing.raw_hash} != incoming={raw_doc.raw_hash}"
                )
            return self.raw_document_path

        self.raw_dir.mkdir(parents=True, exist_ok=True)
        raw_payload = to_dict(raw_doc)
        meta_payload = {
            "schema_version": raw_doc.schema_version,
            "doc_id": raw_doc.doc_id,
            "provider_name": raw_doc.provider_name,
            "provider_version": raw_doc.provider_version,
            "raw_hash": raw_doc.raw_hash,
            "page_count": len(raw_doc.pages),
            "block_count": len(raw_doc.all_blocks),
            "source_meta": dict(source_meta or {}),
        }
        write_text_atomic(self.raw_document_path, dump_canonical_json(raw_payload))
        write_text_atomic(self.raw_meta_path, dump_canonical_json(meta_payload))
        return self.raw_document_path

    def load_raw(self) -> RawDocument:
        """Load immutable L1 ``RawDocument`` from ``raw/raw_document.json``."""
        if not self.raw_document_path.is_file():
            raise BundleCorruptionError(f"Missing immutable raw_document.json in {self.root}")
        try:
            data = json.loads(self.raw_document_path.read_text(encoding="utf-8"))
            return from_dict(RawDocument, data)
        except Exception as exc:
            raise BundleCorruptionError(f"Corrupt raw_document.json in {self.root}: {exc}") from exc

    def create_stage_dir(self) -> Path:
        """Create a fresh temporary staging directory inside ``bundle_dir``."""
        self.root.mkdir(parents=True, exist_ok=True)
        recover_bundle_journal(self.root)
        stage_dir = Path(tempfile.mkdtemp(prefix=".bundle-stage-", dir=self.root))
        for sub in _DERIVED_DIR_TARGETS:
            (stage_dir / sub).mkdir(parents=True, exist_ok=True)
        return stage_dir

    def write_derived_atomic(
        self,
        stage_dir: Path,
        *,
        manifest_extra: Mapping[str, Any] | None = None,
    ) -> tuple[str, dict[str, Any]]:
        """Finalize hashes & manifest inside ``stage_dir``, then commit atomically."""
        # Preserve existing user feedback sidecar across rebuilds
        existing_feedback = self.quality_dir / "feedback.json"
        staged_feedback = stage_dir / "quality" / "feedback.json"
        if existing_feedback.is_file() and not staged_feedback.exists():
            staged_feedback.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(existing_feedback, staged_feedback)

        result_hash = compute_result_hash(stage_dir)
        if result_hash is None:
            missing = [rel for rel in RESULT_HASH_ARTIFACTS if not (stage_dir / rel).is_file()]
            raise BundleCorruptionError(f"Staged bundle incomplete; missing artifacts: {missing}")

        manifest: dict[str, Any] = {
            "schema_version": BUNDLE_SCHEMA_VERSION,
            "result_hash": result_hash,
            "hashed_artifacts": list(RESULT_HASH_ARTIFACTS),
            **dict(manifest_extra or {}),
        }
        write_text_atomic(stage_dir / "bundle.manifest.json", dump_canonical_json(manifest))
        write_text_atomic(stage_dir / "result-hash.txt", result_hash + "\n")

        token = uuid.uuid4().hex[:12]
        backup_root = self.root / f".bundle-backup-{token}"
        backup_root.mkdir(parents=True, exist_ok=True)
        journal_path = self.root / ".bundle-journal.json"

        target_names = [*_DERIVED_DIR_TARGETS, *_DERIVED_FILE_TARGETS]
        journal_targets = [
            {"target": str(self.root / name), "backup": str(backup_root / name)}
            for name in target_names
        ]
        journal_payload: dict[str, Any] = {
            "schema_version": 1,
            "token": token,
            "status": "committing",
            "stage_root": str(stage_dir),
            "backup_root": str(backup_root),
            "targets": journal_targets,
        }
        write_text_atomic(journal_path, dump_canonical_json(journal_payload))

        moved: list[tuple[Path, Path]] = []
        try:
            for name in target_names:
                target = self.root / name
                staged = stage_dir / name
                backup = backup_root / name
                if target.exists():
                    _replace_with_retry(target, backup)
                    moved.append((target, backup))
                if staged.exists():
                    _replace_with_retry(staged, target)
            journal_payload["status"] = "committed"
            write_text_atomic(journal_path, dump_canonical_json(journal_payload))
        except Exception as exc:
            for target, backup in reversed(moved):
                with contextlib.suppress(OSError):
                    if target.exists():
                        _remove_path(target)
                    if backup.exists():
                        _replace_with_retry(backup, target)
            with contextlib.suppress(OSError):
                journal_path.unlink()
            _remove_path(stage_dir)
            _remove_path(backup_root)
            raise BundleCorruptionError(f"Atomic bundle commit failed and rolled back: {exc}") from exc

        with contextlib.suppress(OSError):
            journal_path.unlink()
        _remove_path(backup_root)
        _remove_path(stage_dir)
        return result_hash, manifest

    def inspect(self) -> dict[str, Any]:
        """Read non-mutating inspection summary from committed bundle artifacts."""
        manifest = (
            json.loads(self.manifest_path.read_text(encoding="utf-8"))
            if self.manifest_path.is_file()
            else {}
        )
        raw_meta = (
            json.loads(self.raw_meta_path.read_text(encoding="utf-8"))
            if self.raw_meta_path.is_file()
            else {}
        )
        health = (
            json.loads((self.quality_dir / "health.json").read_text(encoding="utf-8"))
            if (self.quality_dir / "health.json").is_file()
            else {}
        )
        consistency = (
            json.loads((self.quality_dir / "consistency.json").read_text(encoding="utf-8"))
            if (self.quality_dir / "consistency.json").is_file()
            else {}
        )
        readiness = (
            json.loads((self.quality_dir / "readiness.json").read_text(encoding="utf-8"))
            if (self.quality_dir / "readiness.json").is_file()
            else {}
        )
        disk_hash = self.result_hash_path.read_text(encoding="utf-8").strip() if self.result_hash_path.is_file() else None
        computed_hash = compute_result_hash(self.root)
        return {
            "bundle_dir": str(self.root),
            "doc_id": manifest.get("doc_id") or raw_meta.get("doc_id") or self.root.name,
            "raw_exists": self.raw_document_path.is_file(),
            "raw_hash": raw_meta.get("raw_hash"),
            "result_hash": disk_hash,
            "computed_result_hash": computed_hash,
            "hash_valid": bool(disk_hash and computed_hash and disk_hash == computed_hash),
            "manifest": manifest,
            "raw_meta": raw_meta,
            "health": health,
            "consistency": consistency,
            "readiness": readiness.get("user_readiness", {}),
        }
