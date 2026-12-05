# Packaging and Release Guide

`paperforge-ocr` is distributed as a self-contained pure-Python wheel (`py3-none-any`) that bundles the verified Layer 2 arbiter artifacts (`manifest.json`, `mobilenetv3_small_s16.onnx`, `ocr_arbiter_heads.npz`) while excluding repository development trees (`tests/`, `docs/`, `ml/`, `benchmarks/`, `compat/`, and compiled `.pyc` files).

## 1. Local Editable Development

```bash
python -m pip install -e ".[dev]"
```

Optional extras:

- `pip install -e ".[pymupdf]"` — optional PyMuPDF backend adapter
- `pip install -e ".[paddleocr]"` — `requests` transport for remote PaddleOCR calls (`urllib.request` fallback works without it)
- `pip install -e ".[yaml]"` — YAML readiness policy loading
- `pip install -e ".[ml]"` — training, distillation, and model bundle export dependencies

Pre-release verification checks:

```bash
ruff check src tests benchmarks ml scripts
pytest -v
paperforge-ocr doctor --json
paperforge-ocr providers --json
```

## 2. Deterministic Wheel Build

`scripts/build_release_wheel.py` builds a reproducible release wheel and validates archive hygiene:

```bash
python scripts/build_release_wheel.py --outdir dist --json
```

What the builder enforces:

1. **Deterministic timestamp**: Reads `SOURCE_DATE_EPOCH` from `git log -1 --format=%ct` and passes it to `python -m build --wheel --no-isolation`.
2. **Model integrity audit**: Inspects the built `.whl` zip archive to confirm `paperforge_ocr/arbiter/models/{manifest.json,mobilenetv3_small_s16.onnx,ocr_arbiter_heads.npz}` exist with exact byte size and SHA-256 matching `manifest.json`.
3. **Zip hygiene audit**: Fails if any `tests/`, `docs/`, `ml/`, `benchmarks/`, `compat/`, `__pycache__/`, or `.pyc`/`.pyo` entries leak into the wheel.
4. **Checksum & metadata output**: Writes `dist/checksums.txt` (`<sha256>  <wheel_filename>`) and prints clean JSON with `package`, `version`, `commit_sha`, `wheel_filename`, `wheel_sha256`, `wheel_size_bytes`, and `model_bundle_version`.

Isolated-venv smoke verification:

```bash
python -m venv /tmp/pfocr-smoke
/tmp/pfocr-smoke/bin/pip install dist/paperforge_ocr-*.whl
/tmp/pfocr-smoke/bin/paperforge-ocr doctor --json
/tmp/pfocr-smoke/bin/paperforge-ocr providers --json
```

## 3. Companion-Wheel Host Bundling

Host applications (such as PaperForge) should pin `paperforge-ocr` as an explicit companion wheel rather than embedding source trees or coupling host schemas:

1. **Pin the exact release lock** in the host adapter lockfile (`ocr-engine.lock.json`) using the JSON emitted by `scripts/build_release_wheel.py`:
   - `package` (`"paperforge-ocr"`)
   - `version`
   - `commit_sha`
   - `wheel_filename`
   - `wheel_sha256`
   - `model_bundle_version`
2. **Verify and install the wheel** from the GitHub Release asset (or local release mirror):
   - Verify SHA-256 against `checksums.txt` / `wheel_sha256` before installation (`pip install --no-deps` or standard wheel install in the host environment).
3. **Keep host logic on the host side**: As specified in [host-integration.md](host-integration.md), all host-specific adapters, legacy fallbacks, and directory projections remain outside `paperforge_ocr`.

## 4. Automated Release Workflow

[`.github/workflows/release.yml`](../.github/workflows/release.yml) automates verification and release publishing:

- **Triggers**:
  - `push` on `v*` tags (e.g., `v0.1.0`)
  - `workflow_dispatch` with optional `publish_pypi` boolean (`false` by default)
- **Pipeline stages**:
  1. `build-and-verify`: Runs `ruff check src tests benchmarks ml scripts`, `pytest -v`, `python scripts/build_release_wheel.py --outdir dist --json`, and isolated-venv smoke checks (`paperforge-ocr doctor --json`, `paperforge-ocr providers --json`), then uploads `dist/*.whl` and `dist/checksums.txt` as workflow artifacts.
  2. `github-release`: On `v*` tag pushes, verifies `checksums.txt` and creates/updates the GitHub Release with the wheel and `checksums.txt`.
  3. `publish-pypi`: Optional OIDC Trusted Publishing (`pypa/gh-action-pypi-publish@release/v1` using `id-token: write` and the `pypi` GitHub environment), enabled when `workflow_dispatch` passes `publish_pypi=true` or when repository variable `ENABLE_PYPI_PUBLISH` is `'true'` on a `v*` tag push.
