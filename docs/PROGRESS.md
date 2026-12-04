# PaperForge-ocr Progress Log

## 2026-12-04 — Phase 0: Repository Bootstrap (Verified & Complete)
- Initialized standalone `D:\L\AI\PaperForge-ocr` repository with `Apache-2.0` license.
- Configured `pyproject.toml` (`pypdfium2>=5.0`, `numpy>=1.26`, `onnxruntime>=1.18`, `pillow>=10.0`; optional `[pymupdf]`, `[dev]`, `[ml]` extras).
- Added `.gitignore`, concise `README.md`, `.github/workflows/ci.yml`, `src/paperforge_ocr/__init__.py`, and frozen baseline metrics in `docs/baseline_metrics.json`.
## 2026-12-04 — Phase 1 / W1-2: PdfiumBackend + Evidence + Providers (Verified & Complete)
- Implemented `src/paperforge_ocr/pdf/` (`PdfBackend`, `PdfDocumentHandle`, pure `PdfiumBackend` using `pypdfium2` + `pypdfium2.raw` with TeX matrix font scaling, `FPDFText_GetTextObject` pointer caching, recursive `FPDF_PAGEOBJ_FORM` CTM walk, `FPDFBitmap_BGR` raster/crop, and `FPDFBookmark`/`FPDF_GetNamedDest`; plus optional lazy `PyMuPDFBackend`).
- Implemented `src/paperforge_ocr/evidence/` (`pdf_spans.py` with single-open `PdfBackend` reuse and duplicate `extract_pdf_lines_normalized` removed; `blueprint.py` with `BlueprintAnalysis`, `DocumentBlueprint`, `decode_macro_zones`, `detect_split_paragraph_continuations`, `infer_authoritative_heading_level`, `xy_cut_plus_order`).
- Implemented `src/paperforge_ocr/providers/` (`ExecutionMode`, `ProviderCapabilities`, `OCRProvider`, registry, decoupled `PaddleOCRProvider`, and `PreParsedProvider` with deterministic `raw_hash`).
- Verified by `@verifier`: 47/47 pytest passed in 22.15s (`test_geometry.py`, `test_ir.py`, `test_pdf_backend.py`, `test_evidence.py`, `test_providers.py`, `test_architecture_guards.py`), `ruff check src tests` clean, 38/38 pages exact Pdfium vs PyMuPDF parity (0.0000 pt font-size delta).
- Ready for Phase 2 (`layout-ml`) and Phase 3 (`objects-mat`) parallel tracks.

## 2026-12-04 — Phase 1 / W1-1: 5-Layer Frozen IR & 4 Coordinate Spaces (Verified & Complete)
- Implemented `src/paperforge_ocr/ir/geometry.py` (`CoordinateSpace`, `CoordinateSpaceError`, immutable `BBox` with explicit space enforcement, normalize/denormalize, IoU/intersection/union, flip_y, and rotation helpers).
- Implemented `src/paperforge_ocr/ir/layers.py` (`@dataclass(frozen=True, slots=True)` across L1 Observation, L2 Evidence, L3 Candidate, L4 Decision, and L5 Projection with zero mutable dict/list passthrough).
- Implemented `src/paperforge_ocr/ir/schema.py` (`to_dict`, `from_dict`, `export_ir_schemas()` Draft 2020-12 schemas for 27 IR models).
