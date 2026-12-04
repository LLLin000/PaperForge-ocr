# PaperForge-ocr Progress Log

## 2026-12-04 — Phase 0: Repository Bootstrap (In Progress)
- Initialized standalone `D:\L\AI\PaperForge-ocr` repository with `Apache-2.0` license.
- Configured `pyproject.toml` (`pypdfium2>=5.0`, `numpy>=1.26`, `onnxruntime>=1.18`, `pillow>=10.0`; optional `[pymupdf]`, `[dev]`, `[ml]` extras).
- Added `.gitignore`, concise `README.md`, `.github/workflows/ci.yml`, `src/paperforge_ocr/__init__.py`, and frozen baseline metrics in `docs/baseline_metrics.json`.
- Next: W1-1 5-layer frozen IR & 4 coordinate spaces (`src/paperforge_ocr/ir/`).
