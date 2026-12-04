# PaperForge-ocr

Standalone academic document parsing, PDF evidence extraction, fast XY-Cut++ layout ordering, hybrid ML role/object arbitration, and figure/table association engine.

## Architecture Highlights

- **5-Layer Frozen IR (`paperforge_ocr.ir`)**: Strict immutable flow across `L1 Observation` → `L2 Evidence` → `L3 Candidate` → `L4 Decision` → `L5 Projection` with explicit typed coordinate spaces (`PROVIDER`, `PDF_USER`, `PAGE_NORMALIZED`, `RASTER`).
- **Apache-2.0 Default PDF Backend (`paperforge_ocr.pdf`)**: Pure `pypdfium2` + `pypdfium2.raw` C bindings (`PdfiumBackend`) with TeX font-size matrix scaling, `FPDF_PAGEOBJECT` attribute caching, and recursive Form XObject vector extraction. Optional `PyMuPDF` adapter lives behind `[pymupdf]` extra.
- **Pluggable Providers (`paperforge_ocr.providers`)**: Decoupled `ProviderCapabilities` + `normalize_to_raw_observation()` contract supporting PaddleOCR, PreParsed payload imports, and future backends without transport coupling.
- **Zero Host Dependencies**: No imports of PaperForge host, Zotero, or Obsidian vault logic.

## Installation

```bash
pip install -e ".[dev]"
```

Optional extras:
- `pip install -e ".[pymupdf]"` — optional PyMuPDF backend adapter
- `pip install -e ".[ml]"` — training, distillation, and bundle export dependencies

## License

Apache-2.0. See [LICENSE](LICENSE).
