"""Deterministic release wheel builder and hygiene auditor for paperforge-ocr.

Usage:
    python scripts/build_release_wheel.py --outdir dist [--json]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import tomllib
import zipfile
from pathlib import Path, PurePosixPath
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = REPO_ROOT / "src" / "paperforge_ocr" / "arbiter" / "models"
REQUIRED_MODEL_FILES = (
    "manifest.json",
    "mobilenetv3_small_s16.onnx",
    "ocr_arbiter_heads.npz",
)
FORBIDDEN_PATH_PARTS = frozenset({"tests", "docs", "ml", "benchmarks", "compat", "__pycache__"})
FORBIDDEN_SUFFIXES = (".pyc", ".pyo")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _git_output(args: list[str]) -> str:
    res = subprocess.run(
        ["git", *args],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    return res.stdout.strip()


def _load_project_metadata() -> tuple[str, str]:
    pyproject_data = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    project = pyproject_data["project"]
    package_name = str(project["name"])
    version = str(project["version"])
    return package_name, version


def _load_expected_models() -> tuple[str, dict[str, tuple[int, str]]]:
    manifest_path = MODELS_DIR / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing model manifest: {manifest_path}")
    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes.decode("utf-8"))
    bundle_version = str(manifest["bundle_version"])
    files_meta = manifest.get("files") or {}

    expected: dict[str, tuple[int, str]] = {
        "manifest.json": (len(manifest_bytes), _sha256_bytes(manifest_bytes)),
    }
    for fname in REQUIRED_MODEL_FILES:
        if fname == "manifest.json":
            continue
        meta = files_meta.get(fname)
        if not isinstance(meta, dict):
            raise ValueError(f"Model file {fname!r} missing from manifest.json")
        disk_path = MODELS_DIR / fname
        if not disk_path.is_file():
            raise FileNotFoundError(f"Missing model artifact: {disk_path}")
        disk_bytes = disk_path.read_bytes()
        expected_size = int(meta["size_bytes"])
        expected_sha = str(meta["sha256"])
        if len(disk_bytes) != expected_size or _sha256_bytes(disk_bytes) != expected_sha:
            raise ValueError(
                f"Source model artifact {disk_path} does not match manifest.json "
                f"(expected size={expected_size}, sha256={expected_sha})"
            )
        expected[fname] = (expected_size, expected_sha)

    return bundle_version, expected


def audit_wheel_zip(wheel_path: Path, expected_models: dict[str, tuple[int, str]]) -> None:
    """Verify required model bundle integrity and zero leaked non-package artifacts."""
    with zipfile.ZipFile(wheel_path, "r") as zf:
        names = set(zf.namelist())
        leaks: list[str] = []

        for name in sorted(names):
            posix = PurePosixPath(name)
            parts = posix.parts
            if not parts:
                continue
            if name.endswith(FORBIDDEN_SUFFIXES):
                leaks.append(f"compiled bytecode leaked: {name}")
                continue
            is_dist_info = parts[0].endswith(".dist-info")
            if not is_dist_info and parts[0] != "paperforge_ocr":
                leaks.append(f"unexpected top-level entry: {name}")
                continue
            if not is_dist_info and any(part in FORBIDDEN_PATH_PARTS for part in parts):
                leaks.append(f"forbidden directory leaked: {name}")

        if leaks:
            raise RuntimeError("Wheel hygiene audit failed:\n  " + "\n  ".join(leaks))

        for fname, (expected_size, expected_sha) in expected_models.items():
            entry_name = f"paperforge_ocr/arbiter/models/{fname}"
            if entry_name not in names:
                raise RuntimeError(f"Required model file missing from wheel: {entry_name}")
            data = zf.read(entry_name)
            actual_sha = _sha256_bytes(data)
            if len(data) != expected_size or actual_sha != expected_sha:
                raise RuntimeError(
                    f"Model file SHA/size mismatch in wheel for {entry_name}: "
                    f"got size={len(data)} sha256={actual_sha}, "
                    f"expected size={expected_size} sha256={expected_sha}"
                )


def build_release_wheel(outdir: Path, *, quiet: bool = False) -> dict[str, Any]:
    package_name, version = _load_project_metadata()
    model_bundle_version, expected_models = _load_expected_models()
    commit_sha = _git_output(["rev-parse", "HEAD"])
    source_date_epoch = _git_output(["log", "-1", "--format=%ct"])

    outdir.mkdir(parents=True, exist_ok=True)
    build_dir = REPO_ROOT / "build"
    if build_dir.exists():
        shutil.rmtree(build_dir)

    env = os.environ.copy()
    env["SOURCE_DATE_EPOCH"] = source_date_epoch

    with tempfile.TemporaryDirectory(prefix="pfocr_wheel_stage_") as tmp_dir:
        stage_dir = Path(tmp_dir)
        cmd = [
            sys.executable,
            "-m",
            "build",
            "--wheel",
            "--no-isolation",
            "--outdir",
            str(stage_dir),
        ]
        try:
            res = subprocess.run(
                cmd,
                cwd=REPO_ROOT,
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
            )
            if res.returncode != 0:
                if res.stdout:
                    print(res.stdout, file=sys.stderr)
                if res.stderr:
                    print(res.stderr, file=sys.stderr)
                raise subprocess.CalledProcessError(res.returncode, cmd)
            if not quiet and res.stdout:
                print(res.stdout.rstrip())

            wheels = sorted(stage_dir.glob("*.whl"))
            if len(wheels) != 1:
                raise RuntimeError(
                    f"Expected exactly 1 built wheel in {stage_dir}, found {len(wheels)}"
                )
            staged_wheel = wheels[0]

            audit_wheel_zip(staged_wheel, expected_models)

            wheel_path = outdir / staged_wheel.name
            shutil.copy2(staged_wheel, wheel_path)
        finally:
            if build_dir.exists():
                shutil.rmtree(build_dir, ignore_errors=True)

    wheel_bytes = wheel_path.read_bytes()
    wheel_sha256 = _sha256_bytes(wheel_bytes)
    wheel_size_bytes = len(wheel_bytes)

    checksums_path = outdir / "checksums.txt"
    checksums_path.write_text(f"{wheel_sha256}  {wheel_path.name}\n", encoding="utf-8")

    return {
        "package": package_name,
        "version": version,
        "commit_sha": commit_sha,
        "wheel_filename": wheel_path.name,
        "wheel_sha256": wheel_sha256,
        "wheel_size_bytes": wheel_size_bytes,
        "model_bundle_version": model_bundle_version,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build a deterministic paperforge-ocr release wheel and verify zip hygiene.",
    )
    parser.add_argument(
        "--outdir",
        required=True,
        type=Path,
        help="Destination directory for the release wheel and checksums.txt.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print build metadata as clean JSON to stdout.",
    )
    args = parser.parse_args(argv)

    result = build_release_wheel(args.outdir.resolve(), quiet=args.json)
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print(f"Built {result['wheel_filename']} ({result['wheel_size_bytes']} bytes)")
        print(f"  commit_sha:           {result['commit_sha']}")
        print(f"  wheel_sha256:         {result['wheel_sha256']}")
        print(f"  model_bundle_version: {result['model_bundle_version']}")
        print(f"  checksums:            {(args.outdir / 'checksums.txt').resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
