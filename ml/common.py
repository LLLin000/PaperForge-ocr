"""Shared configuration, path resolution, and PDF rendering helpers for PaperForge-ocr ML scripts.

All paths are resolved from CLI arguments or environment variables (`PFOCR_*`),
with relative defaults inside `ml/data/` and `ml/outputs/` and zero hardcoded
personal paths.
"""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import numpy as np

ML_DIR = Path(__file__).resolve().parent
REPO_ROOT = ML_DIR.parent
DEFAULT_DATA_DIR = ML_DIR / "data"
DEFAULT_OUTPUT_DIR = ML_DIR / "outputs"
DEFAULT_MODELS_DIR = REPO_ROOT / "src" / "paperforge_ocr" / "arbiter" / "models"


def _env_path(name: str, default: Path | None = None) -> Path | None:
    raw = os.environ.get(name, "").strip()
    if raw:
        return Path(raw).expanduser()
    return default


def resolve_default_paths() -> dict[str, Path | None]:
    """Resolve standard directory paths from `PFOCR_*` environment variables."""
    vault_dir = _env_path("PFOCR_VAULT_DIR")
    default_ocr = (vault_dir / ".paperforge" / "ocr") if vault_dir else None
    default_db = (vault_dir / ".paperforge" / "indexes" / "paperforge.db") if vault_dir else None

    ocr_dir = _env_path("PFOCR_VAULT_OCR_DIR", default_ocr)
    if ocr_dir is None and vault_dir is None:
        # Fallback placeholder inside ml/data/vault/.paperforge/ocr when running offline
        ocr_dir = DEFAULT_DATA_DIR / "vault" / ".paperforge" / "ocr"

    db_path = _env_path("PFOCR_DB_PATH", default_db)
    if db_path is None:
        db_path = DEFAULT_DATA_DIR / "vault" / ".paperforge" / "indexes" / "paperforge.db"

    return {
        "vault_dir": vault_dir,
        "ocr_dir": ocr_dir,
        "pdf_root": _env_path("PFOCR_PDF_ROOT", DEFAULT_DATA_DIR / "pdfs"),
        "db_path": db_path,
        "data_dir": _env_path("PFOCR_DATA_DIR", DEFAULT_DATA_DIR),
        "output_dir": _env_path("PFOCR_OUTPUT_DIR", DEFAULT_OUTPUT_DIR),
        "models_dir": _env_path("PFOCR_MODELS_DIR", DEFAULT_MODELS_DIR),
        "repo_root": _env_path("PFOCR_REPO_ROOT", REPO_ROOT),
    }


def add_common_data_args(
    parser: argparse.ArgumentParser,
    *,
    include_pdf_root: bool = False,
    include_db: bool = False,
    include_models: bool = False,
    include_host_repo: bool = False,
) -> None:
    """Attach standard `PFOCR_*`-backed CLI path flags to an ArgumentParser."""
    defaults = resolve_default_paths()
    parser.add_argument(
        "--vault-ocr-dir",
        type=Path,
        default=defaults["ocr_dir"],
        help="Path to `.paperforge/ocr` directory (env: PFOCR_VAULT_OCR_DIR).",
    )
    parser.add_argument(
        "--vault-dir",
        type=Path,
        default=defaults["vault_dir"],
        help="Optional vault root for resolving relative PDF paths (env: PFOCR_VAULT_DIR).",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=defaults["data_dir"],
        help="Directory for private split manifests and teacher labels (env: PFOCR_DATA_DIR).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=defaults["output_dir"],
        help="Directory for benchmark, audit, and preview outputs (env: PFOCR_OUTPUT_DIR).",
    )
    if include_pdf_root:
        parser.add_argument(
            "--pdf-root",
            type=Path,
            default=defaults["pdf_root"],
            help="Root directory of PDF storage (env: PFOCR_PDF_ROOT).",
        )
    if include_db:
        parser.add_argument(
            "--db-path",
            type=Path,
            default=defaults["db_path"],
            help="Path to SQLite metadata index `paperforge.db` (env: PFOCR_DB_PATH).",
        )
    if include_models:
        parser.add_argument(
            "--models-dir",
            type=Path,
            default=defaults["models_dir"],
            help="Target model bundle directory (env: PFOCR_MODELS_DIR).",
        )
    if include_host_repo:
        parser.add_argument(
            "--host-repo",
            type=Path,
            default=_env_path("PFOCR_HOST_REPO"),
            help="Optional path to a runtime repo containing `paperforge` or `paperforge_ocr` (env: PFOCR_HOST_REPO).",
        )


def require_dir(path: Path | None, label: str) -> Path:
    """Ensure a configured input directory exists before scanning."""
    if path is None or not path.is_dir():
        raise FileNotFoundError(
            f"{label} directory not found: {path}. "
            f"Pass the corresponding CLI flag or set the PFOCR_* environment variable."
        )
    return path


def build_pdf_map(db_path: Path | None) -> dict[str, str]:
    """Read `{paper_key: pdf_path}` from a read-only SQLite index if present."""
    if db_path is None or not db_path.is_file():
        return {}
    conn = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True)
    try:
        return {r[0]: (r[1] or "") for r in conn.execute("SELECT zotero_key, pdf_path FROM papers").fetchall()}
    finally:
        conn.close()


def resolve_pdf_path(
    key: str,
    ocr_root: Path,
    *,
    pdf_root: Path | None = None,
    vault_dir: Path | None = None,
    db_map: dict[str, str] | None = None,
    meta_pdf: str | None = None,
) -> Path | None:
    """Resolve a paper's source PDF using explicit path, SQLite index, or OCR metadata."""

    def _try_raw(raw: str) -> Path | None:
        s = (raw or "").strip().strip("[]")
        if not s:
            return None
        cand_direct = Path(s)
        if cand_direct.is_absolute():
            if cand_direct.is_file():
                return cand_direct
        elif vault_dir is not None:
            rel = vault_dir / s
            if rel.is_file():
                return rel

        if pdf_root is not None:
            norm = s.replace("\\", "/")
            low = norm.lower()
            if "storage/" in low:
                idx = low.index("storage/") + len("storage/")
                cand = pdf_root / norm[idx:]
                if cand.is_file():
                    return cand
            if low.startswith("storage:"):
                cand = pdf_root / norm[len("storage:") :]
                if cand.is_file():
                    return cand
            by_name = pdf_root / Path(norm).name
            if by_name.is_file():
                return by_name
        return None

    for candidate in (meta_pdf or "", (db_map or {}).get(key, "")):
        found = _try_raw(candidate)
        if found is not None:
            return found

    for rel_path, fields in (
        (ocr_root / key / "raw" / "source_metadata.json", ("pdf_path", "source_pdf", "resolved_pdf_path")),
        (ocr_root / key / "meta.json", ("source_pdf", "pdf_path")),
    ):
        if rel_path.is_file():
            try:
                data = json.loads(rel_path.read_text(encoding="utf-8"))
                for field in fields:
                    found = _try_raw(str(data.get(field) or ""))
                    if found is not None:
                        return found
            except Exception:
                pass

    if pdf_root is not None:
        key_dir = pdf_root / key
        if key_dir.is_dir():
            pdfs = sorted(key_dir.glob("*.pdf"))
            if pdfs:
                return pdfs[0]
    return None


def render_page_rgb(
    pdf_path: Path,
    page_num: int,
    *,
    target_w: int | None = None,
    target_h: int | None = None,
    dpi: float = 150.0,
) -> "np.ndarray":
    """Render a 1-indexed PDF page to an RGB uint8 NumPy array via Apache-2.0/BSD `pypdfium2`."""
    import numpy as np
    import pypdfium2 as pdfium
    from PIL import Image

    doc = pdfium.PdfDocument(str(pdf_path))
    try:
        if page_num < 1 or page_num > len(doc):
            raise IndexError(f"Page {page_num} out of bounds for {pdf_path} (pages={len(doc)})")
        page = doc[page_num - 1]
        if target_w is not None and target_h is not None:
            w_pt, h_pt = page.get_size()
            scale = max(float(target_w) / max(1.0, float(w_pt)), float(target_h) / max(1.0, float(h_pt)))
            pil = page.render(scale=scale).to_pil().convert("RGB")
            pil = pil.resize((target_w, target_h), Image.BILINEAR)
        else:
            pil = page.render(scale=dpi / 72.0).to_pil().convert("RGB")
        return np.asarray(pil, dtype=np.uint8)
    finally:
        doc.close()


def extract_page_drawings_pdfium(pdf_path: Path, page_num: int) -> tuple[list[dict[str, Any]], float, float]:
    """Extract vector line/rect drawings and page dimensions via `pypdfium2`."""
    from paperforge_ocr.pdf.pdfium import PdfiumBackend

    backend = PdfiumBackend()
    doc = backend.open(pdf_path)
    try:
        w_pt, h_pt = doc.page_size(page_num)
        vlayout = doc.extract_page_vectors(page_num)
        drawings: list[dict[str, Any]] = []
        for rule in vlayout.rules:
            drawings.append({"rect": rule.bbox.as_tuple(), "type": "rule"})
        for rect in vlayout.rects:
            drawings.append({"rect": rect.bbox.as_tuple(), "type": "rect"})
        return drawings, float(w_pt), float(h_pt)
    finally:
        doc.close()


def load_excluded_keys(
    *,
    phase_e1_split: Path | None = None,
    som_labels_jsonl: Path | None = None,
    holdout_audit_json: Path | None = None,
    extra_keys: list[str] | None = None,
) -> set[str]:
    """Collect paper keys used in prior splits/audits to guarantee strict holdout isolation."""
    excluded: set[str] = set(extra_keys or [])
    env_extra = os.environ.get("PFOCR_EXCLUDE_KEYS", "").strip()
    if env_extra:
        excluded.update(k.strip() for k in env_extra.split(",") if k.strip())

    if phase_e1_split and phase_e1_split.is_file():
        d = json.loads(phase_e1_split.read_text(encoding="utf-8"))
        for k in ("train", "eval", "val", "test", "train_keys", "eval_keys", "papers"):
            v = d.get(k)
            if isinstance(v, list):
                for item in v:
                    excluded.add(item["key"] if isinstance(item, dict) else str(item))

    if som_labels_jsonl and som_labels_jsonl.is_file():
        for ln in som_labels_jsonl.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                key = json.loads(ln).get("key")
                if key:
                    excluded.add(str(key))

    if holdout_audit_json and holdout_audit_json.is_file():
        d3 = json.loads(holdout_audit_json.read_text(encoding="utf-8"))
        for rec in d3.get("records") or []:
            if isinstance(rec, dict) and rec.get("key"):
                excluded.add(str(rec["key"]))

    return excluded


def parse_spotlight_keys(cli_keys: str | None) -> list[str]:
    """Parse comma-separated spotlight paper keys from CLI or `PFOCR_SPOTLIGHT_KEYS`."""
    raw = cli_keys if cli_keys is not None else os.environ.get("PFOCR_SPOTLIGHT_KEYS", "")
    return [k.strip() for k in raw.split(",") if k.strip()]


def ensure_repo_on_syspath(host_repo: Path | None = None) -> None:
    """Add `src/` and an optional host runtime repo to `sys.path` for pipeline imports."""
    src_dir = str(REPO_ROOT / "src")
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)
    if host_repo is not None:
        hr = str(host_repo.resolve())
        if hr not in sys.path:
            sys.path.insert(0, hr)


def load_seed_blocks(ocr_root: Path, key: str) -> list[dict[str, Any]]:
    """Load `blocks.structured.jsonl` stripped of post-inventory writeback flags."""
    p = ocr_root / key / "structure" / "blocks.structured.jsonl"
    rows: list[dict[str, Any]] = []
    for ln in p.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        b = json.loads(ln)
        for k in list(b.keys()):
            if k.startswith("_object_") or k in (
                "_figure_contained",
                "_post_match_role_override",
                "_post_match_role_ambiguous",
                "_container_of",
                "_container_text",
                "_non_body_media",
                "_continues_prev_paragraph",
            ):
                b.pop(k, None)
        if b.get("seed_role"):
            b["role"] = b["seed_role"]
        rows.append(b)
    return rows


def load_pipeline_runtime(host_repo: Path | None = None) -> dict[str, Any]:
    """Import OCR pipeline stage functions from `paperforge_ocr` or `--host-repo`."""
    ensure_repo_on_syspath(host_repo)
    try:
        from paperforge_ocr.arbiter import create_ocr_arbiter  # type: ignore[import-not-found]
        from paperforge_ocr.export import render_fulltext_markdown  # type: ignore[import-not-found]
        from paperforge_ocr.layout import (  # type: ignore[import-not-found]
            DocumentStructure,
            post_match_normalize,
            pre_match_normalize,
        )
        from paperforge_ocr.association import (  # type: ignore[import-not-found]
            commit_object_roles,
            run_association_stage,
        )

        return {
            "create_ocr_arbiter": create_ocr_arbiter,
            "DocumentStructure": DocumentStructure,
            "pre_match_normalize": pre_match_normalize,
            "run_association_stage": run_association_stage,
            "post_match_normalize": post_match_normalize,
            "commit_object_roles": commit_object_roles,
            "render_fulltext_markdown": render_fulltext_markdown,
            "build_structure_tree": None,
        }
    except ImportError:
        if host_repo is None:
            raise ImportError(
                "Standalone `paperforge_ocr` pipeline stages (arbiter/layout/association/export) "
                "are not yet installed, and `--host-repo` was not provided."
            )
        from paperforge.retrieval.structure_tree import build_structure_tree
        from paperforge.worker.ocr_arbiter import create_ocr_arbiter
        from paperforge.worker.ocr_document import DocumentStructure
        from paperforge.worker.ocr_object_stage import commit_object_roles, run_association_stage
        from paperforge.worker.ocr_post_match_normalize import post_match_normalize
        from paperforge.worker.ocr_pre_match_normalize import pre_match_normalize
        from paperforge.worker.ocr_render import render_fulltext_markdown

        return {
            "create_ocr_arbiter": create_ocr_arbiter,
            "DocumentStructure": DocumentStructure,
            "pre_match_normalize": pre_match_normalize,
            "run_association_stage": run_association_stage,
            "post_match_normalize": post_match_normalize,
            "commit_object_roles": commit_object_roles,
            "render_fulltext_markdown": render_fulltext_markdown,
            "build_structure_tree": build_structure_tree,
        }
