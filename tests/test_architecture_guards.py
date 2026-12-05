"""Architecture red-line guards (Principle A7 host isolation, ADR-04 Apache-2.0 PDF hygiene, and model integrity)."""

from __future__ import annotations

import ast
import hashlib
import json
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_PKG = REPO_ROOT / "src" / "paperforge_ocr"

_PERSONAL_PATH_RE = re.compile(
    r"([A-Za-z]:[\\/]+Users[\\/]+[^\\/\s\"']+|/Users/[^/\s\"']+|/home/[^/\s\"']+|[A-Za-z]:[\\/]+L[\\/]+|Zotero-Vault)",
    re.IGNORECASE,
)
_SECRET_RE = re.compile(r"(sk-[A-Za-z0-9]{20,}|AIza[0-9A-Za-z\-_]{35})")


def _iter_src_py_files() -> list[Path]:
    return sorted(
        p for p in SRC_PKG.rglob("*.py") if "__pycache__" not in p.parts
    )


def _iter_import_nodes(tree: ast.AST) -> list[tuple[str, int, bool]]:
    """Return (module_root, lineno, is_top_level) for every import in AST."""
    results: list[tuple[str, int, bool]] = []
    top_nodes = set(getattr(tree, "body", []))

    for node in ast.walk(tree):
        is_top = node in top_nodes
        if isinstance(node, ast.Import):
            for alias in node.names:
                results.append((alias.name.split(".")[0], node.lineno, is_top))
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0 and node.module:
                results.append((node.module.split(".")[0], node.lineno, is_top))
    return results


def test_zero_host_paperforge_imports_in_src() -> None:
    violations: list[str] = []
    for py_file in _iter_src_py_files():
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for mod, lineno, _ in _iter_import_nodes(tree):
            if mod == "paperforge":
                rel = py_file.relative_to(REPO_ROOT).as_posix()
                violations.append(f"{rel}:{lineno}: forbidden host import 'paperforge'")
    assert not violations, "\n".join(violations)


def test_zero_fitz_or_pdfplumber_imports_outside_optional_pymupdf() -> None:
    violations: list[str] = []
    for py_file in _iter_src_py_files():
        rel = py_file.relative_to(SRC_PKG).as_posix()
        is_optional_pymupdf = rel == "pdf/pymupdf.py"
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for mod, lineno, is_top in _iter_import_nodes(tree):
            if mod in {"pdfplumber", "pdfminer"}:
                violations.append(f"{rel}:{lineno}: forbidden PDF dependency {mod!r}")
            elif mod in {"fitz", "pymupdf"}:
                if not is_optional_pymupdf:
                    violations.append(
                        f"{rel}:{lineno}: forbidden AGPL import {mod!r} outside pdf/pymupdf.py"
                    )
                elif is_top:
                    violations.append(
                        f"{rel}:{lineno}: {mod!r} must be lazily imported inside pdf/pymupdf.py, not top-level"
                    )
    assert not violations, "\n".join(violations)


def test_no_personal_paths_or_secrets_in_src_and_ml() -> None:
    violations: list[str] = []
    for base in (SRC_PKG, REPO_ROOT / "ml"):
        if not base.exists():
            continue
        for fpath in sorted(base.rglob("*")):
            if not fpath.is_file() or "__pycache__" in fpath.parts:
                continue
            if fpath.suffix in {".onnx", ".npz", ".pyc", ".png", ".jpg", ".pdf"}:
                continue
            text = fpath.read_text(encoding="utf-8", errors="replace")
            for idx, line in enumerate(text.splitlines(), 1):
                if _PERSONAL_PATH_RE.search(line) or _SECRET_RE.search(line):
                    rel = fpath.relative_to(REPO_ROOT).as_posix()
                    violations.append(f"{rel}:{idx}: hygiene violation: {line.strip()[:100]}")
    assert not violations, "\n".join(violations)


def _iter_non_docstring_string_literals(tree: ast.AST) -> list[str]:
    """Return string constants excluding module/class/function docstrings."""
    docstring_ids: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.body and isinstance(node.body[0], ast.Expr):
                val = node.body[0].value
                if isinstance(val, ast.Constant) and isinstance(val.value, str):
                    docstring_ids.add(id(val))
    literals: list[str] = []
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and id(node) not in docstring_ids
        ):
            literals.append(node.value)
    return literals


def test_no_obsidian_wikilinks_or_legacy_dropped_modules_in_src() -> None:
    violations: list[str] = []
    banned_tokens = (
        "residual_author_bio_pass",
        "prune_figure_inventory_after_bio",
        "build_figure_inventory_legacy",
        "build_table_inventory_legacy",
        "rescue_roles_with_document_context",
        "_RE_BIO",
        "near_bio",
    )
    obsidian_tokens = ("![[", "[!NOTE]", "[!info]")
    for py_file in _iter_src_py_files():
        rel = py_file.relative_to(SRC_PKG).as_posix()
        text = py_file.read_text(encoding="utf-8")
        if rel.startswith(("materialization/", "export/")) and rel != "export/project.py":
            tree = ast.parse(text, filename=str(py_file))
            for lit in _iter_non_docstring_string_literals(tree):
                for obs_tok in obsidian_tokens:
                    if obs_tok in lit:
                        violations.append(
                            f"{rel}: Obsidian syntax {obs_tok!r} forbidden in materialization/export/"
                        )
        elif rel == "export/project.py":
            tree = ast.parse(text, filename=str(py_file))
            for lit in _iter_non_docstring_string_literals(tree):
                for obs_tok in ("[!NOTE]", "[!info]"):
                    if obs_tok in lit:
                        violations.append(
                            f"{rel}: Obsidian callout {obs_tok!r} forbidden in export/project.py"
                        )
        for tok in banned_tokens:
            if tok in text:
                violations.append(f"{rel}: forbidden legacy token {tok!r}")
    assert not violations, "\n".join(violations)


def test_zero_host_coupled_tokens_in_src() -> None:
    """Enforce zero PaperForge/Zotero/V2 host-coupling tokens anywhere inside src/paperforge_ocr/."""
    violations: list[str] = []
    banned_exact_tokens = (
        "paperforge_v2",
        "zotero_key",
        "ocr_pipeline_version",
        "export-v2",
        "export_paperforge_v2",
        "paperforge.compat",
    )
    allowed_engine_tokens_re = re.compile(
        r"paperforge[_ -]?ocr|PAPERFORGE_(?:RENDER_WORKERS|IN_REBUILD_WORKER)",
        re.IGNORECASE,
    )
    assert not (SRC_PKG / "compat").exists(), "Legacy compat/ package must stay removed"

    for py_file in _iter_src_py_files():
        rel = py_file.relative_to(SRC_PKG).as_posix()
        text = py_file.read_text(encoding="utf-8")
        low = text.lower()
        for tok in banned_exact_tokens:
            if tok in low:
                violations.append(f"{rel}: forbidden host-coupled token {tok!r}")
        for idx, line in enumerate(text.splitlines(), 1):
            stripped = allowed_engine_tokens_re.sub("", line)
            if "paperforge" in stripped.lower():
                violations.append(f"{rel}:{idx}: forbidden standalone host token 'paperforge': {line.strip()[:100]}")
    assert not violations, "\n".join(violations)


def test_arbiter_model_bundle_checksums() -> None:
    models_dir = SRC_PKG / "arbiter" / "models"
    manifest_path = models_dir / "manifest.json"
    assert manifest_path.is_file()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest.get("feature_dims", {}).get("seam1_role_struct") == 51
    assert manifest.get("feature_dims", {}).get("asset_real_fig_geom") == 14
    files = manifest["files"]
    assert set(files.keys()) == {"mobilenetv3_small_s16.onnx", "ocr_arbiter_heads.npz"}
    for fname, meta in files.items():
        target = models_dir / fname
        assert target.is_file(), f"Missing model artifact {target}"
        data = target.read_bytes()
        assert len(data) == meta["size_bytes"]
        assert hashlib.sha256(data).hexdigest() == meta["sha256"]
