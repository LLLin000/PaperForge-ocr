<div align="center">

# PaperForge-ocr

**A lightweight, CPU-only academic PDF layout & visual-object engine built on top of PaddleOCR / MinerU.**

[English](README.md) · [简体中文](README_CN.md) · [Architecture](docs/architecture.md) · [Visual Benchmark](docs/VISUAL_BENCHMARK_REPORT.md) · [Two-Track Benchmark](docs/BENCHMARK_REPORT.md)

[![License](https://img.shields.io/badge/License-Apache_2.0-2E7D32.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](pyproject.toml)
[![Arbiter Size](https://img.shields.io/badge/CPU_Arbiter-1.96_MB_ONNX-D97706.svg)](src/paperforge_ocr/arbiter/models/manifest.json)
[![PDF Backend](https://img.shields.io/badge/Default_PDF-pypdfium2_(Apache--2.0)-0F766E.svg)](docs/architecture.md)

</div>

---

> **What PaperForge-ocr is — and is not**
> PaperForge-ocr **does not replace** your OCR text recognizer (PaddleOCR / MinerU). It sits directly downstream as an **academic layout reconstruction & visual-object arbitration layer**: combining raw OCR blocks with native PDF geometry (`pypdfium2`) and a **1.96 MB CPU-only ONNX + GBDT arbiter** to merge multi-panel figures, pair captions/tables, strip running chrome, fix multi-column reading order, and protect body text from being swallowed — with **zero GPU and zero runtime VLM API cost**. The ONNX inference component is ~9.7 ms/page; full single-worker CPU pipeline is ~216–308 ms/page (see benchmark section).

## Real Paper Before / After

Unedited output from `paperforge-ocr v0.1.5` on an unseen open-access multi-panel page (*Ma et al., Nature Communications 15, 654, 2024, Fig. 3, CC-BY 4.0*):

![Real Paper Comparison: Raw PaddleOCR vs PaperForge-ocr v0.1.5](docs/assets/before_after_medsam_fig3.png)

## How It Works

![How PaperForge-ocr Works](docs/assets/architecture_simple.png)

Core engineering guarantees ([Architecture A1–A8](docs/architecture.md)):
- **5-Layer Frozen IR (`L1–L5`)**: Immutable `raw/raw_document.json` (never mutated across rebuilds) → native PDF `L2 Evidence` → reversible `L3` proposals → atomic `L4` ownership & decisions → read-only `L5` GFM Markdown / JSON export.
- **Unified Visual Object Engine (VOE v2)**: Resolves composite multi-panel figures, absorbs stray inner panel labels (`a`, `b`, axis text), stitches split two-column captions, and enforces a single atomic `OwnershipLedger`.
- **Apache-2.0 Default PDF Backend**: Pure `pypdfium2` + C bindings (`PdfiumBackend`) with TeX font-size matrix scaling and recursive Form XObject vector extraction. Optional `PyMuPDF` lives strictly behind `[pymupdf]`.
- **Zero Host Coupling**: Standalone Python package with zero dependencies on PaperForge host, Zotero, or Obsidian.

---

## Benchmark (Rebuilt, 2026-12-20)

**100 papers / 639 pages** — 13,506 manual block labels mapped to 13,065 PDF-native regions (PDF text lines/images/vectors, no OCR block-ID dependency). Split: **dev 50 papers / 321 pages**, **sealed_holdout 50 / 318 pages** (no known-journal overlap). 22.5% of pages (144) blind double-annotated across 3 audit rounds (κ 0.9893 / 0.9555 / 0.9662).

| Metric | v1.6 raw OCR | v1.8 raw OCR |
|---|---:|---:|
| **Role Macro-F1** (overall) | 0.7709 | **0.7963** |
| Role Macro-F1 (dev / sealed_holdout) | 0.7765 / 0.7640 | **0.8193 / 0.7721** |
| Heading survival recall | 98.20% | **98.77%** |
| Body survival recall | **85.34%** | 85.06% |
| Strict / broad body swallow | 0.28% / 15.41% | 0.34% / 15.85% |
| Independent chrome suppression | **99.32%** | 99.12% |
| Figure grouping / inner-text / caption pairing F1 | 0.8172 / 0.5306 / 0.8927 | **0.8182 / 0.7955 / 0.9005** |
| Table-caption pairing / complete figure F1 | 0.6600 / 0.8565 | **0.6877** / 0.8516 |
| Text coverage / CER / WER | 98.17% / 0.2508 / 0.3058 | **99.89% / 0.2461 / 0.2971** |
| Formula symbol proxy P / R / F1 | 0.2298 / 0.6144 / 0.3345 | **0.3244 / 0.7921 / 0.4603** |
| Reading-order mean τ / concordant rate | 0.9672 / 98.69% | 0.9619 / **98.84%** |

Full report and metric definitions: [`docs/VISUAL_BENCHMARK_REPORT.md`](docs/VISUAL_BENCHMARK_REPORT.md).
Engineering / raw-OCR lift benchmarks: [`docs/BENCHMARK_REPORT.md`](docs/BENCHMARK_REPORT.md).

---

## Installation

Requires Python **3.11+**.

```bash
git clone https://github.com/LLLin000/PaperForge-ocr.git
cd PaperForge-ocr
pip install -e .
```

Optional extras:
- `pip install -e ".[paddleocr]"` — `requests` transport for remote PaddleOCR calls (`urllib` works without it)
- `pip install -e ".[pymupdf]"` — optional PyMuPDF backend adapter
- `pip install -e ".[dev]"` — `pytest`, `ruff`, `mypy`
- `pip install -e ".[ml]"` — training & arbiter bundle export dependencies

Verify your installation and bundled 1.96 MB ONNX model checksums:

```bash
paperforge-ocr doctor --json
paperforge-ocr providers --json
```

---

## Quickstart

### CLI: Parse from Pre-Parsed OCR Payload + Source PDF

```bash
# Parse a PaddleOCR / MinerU payload alongside the source PDF
paperforge-ocr parse ocr_payload.json \
  --pdf paper.pdf \
  --provider paddleocr \
  --output ./out_bundle

# Rebuild deterministically from immutable raw/ without calling OCR again
paperforge-ocr rebuild ./out_bundle --pdf paper.pdf

# Export clean Markdown + cropped figure/table assets
paperforge-ocr export ./out_bundle ./exported_md
```

### Python API: End-to-End with PaddleOCR Remote API

```python
import os
from paperforge_ocr.runtime.pipeline import EngineOptions, parse_document

result = parse_document(
    "paper.pdf",
    "./out_bundle",
    pdf_path="paper.pdf",
    provider="paddleocr",
    provider_config={
        "token": os.environ["PADDLEOCR_API_TOKEN"],
        # Recommended for digital academic PDFs so OCR boxes align pixel-for-pixel with PDF pages:
        "optional_payload": {
            "useDocOrientationClassify": False,
            "useDocUnwarping": False,
            "useChartRecognition": False,
        },
    },
    options=EngineOptions(
        arbiter_mode="hybrid",
        pdf_backend="pdfium",
        materialize_assets=True,
        export_markdown=True,
    ),
)

print(result.health.overall_status, len(result.resolved_document.figures))
# Clean Markdown: ./out_bundle/exports/fulltext.md
# Cropped figures: ./out_bundle/assets/figures/figure_001.jpg ...
```

### Supported Upstream Providers

| Provider | Input Accepted | Notes |
|---|---|---|
| `paddleocr` | PaddleOCR JSON/JSONL or PDF (with API token) | Full layout + formula + table support |
| `mineru` | MinerU `content_list.json` / `middle.json` or PDF (local CLI) | Normalized to the same `L1 RawDocument` |
| `preparsed` | `raw_document.json` / `blocks.raw.jsonl` | Offline deterministic rebuilds |

---

## Output Bundle Structure

```text
out_bundle/
├── raw/raw_document.json            # Immutable L1 observation
├── derived/
│   ├── resolved_document.json       # Committed L4 blocks, figures, tables & ownership
│   ├── blocks.structured.jsonl      # Role-classified blocks in XY-Cut++ reading order
│   └── decisions.jsonl              # Full ML/guardrail decision provenance
├── assets/figures/                  # High-res merged multi-panel crops (figure_001.jpg ...)
└── exports/fulltext.md              # Clean GFM Markdown with paired figure/table embeds
```

## Documentation

- [Architecture & A1–A8 Invariants](docs/architecture.md)
- [IR Schema Reference](docs/ir-schema.md)
- [VOE Architecture RFC v1.0](docs/VOE_ARCHITECTURE_RFC.md)
- [Visual Conversion Benchmark Report](docs/VISUAL_BENCHMARK_REPORT.md)
- [Two-Track Benchmark Report](docs/BENCHMARK_REPORT.md)
- [Packaging & Release Guide](docs/PACKAGING-AND-RELEASE.md)

## License

[Apache-2.0](LICENSE). Example comparison paper: Ma et al., *Nature Communications* 15, 654 (2024), [DOI: 10.1038/s41467-024-44824-z](https://doi.org/10.1038/s41467-024-44824-z) (CC-BY 4.0).
