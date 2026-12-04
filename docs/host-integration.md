# Host Integration Contract

`PaperForge-ocr` is intentionally isolated from any host application (PaperForge, Zotero, Obsidian, or SQLite vault registries) under **Principle A7**.

## Boundary Contract

### Inputs (Host -> `PaperForge-ocr`)

- `source`: Path to a local PDF (for remote/local OCR providers) or a pre-parsed payload (`ocr_payload.json`, `blocks.raw.jsonl`, MinerU `content_list.json` / `middle.json`).
- `bundle_dir`: Target `DocumentBundle` directory owned by `PaperForge-ocr`.
- `pdf_path` (optional): Local PDF path for `L2` font-span/vector/hint evidence extraction and figure/table image materialization.
- `provider`: Registered provider name (`"preparsed"`, `"paddleocr"`, `"mineru"`).
- `options`: `EngineOptions(arbiter_mode, uncaged_seam1, pdf_backend, materialize_assets, export_markdown)`.

### Outputs (`PaperForge-ocr` -> Host `DocumentBundle`)

`parse_document()` and `derive_document()` commit an atomic, self-contained `DocumentBundle`:

```text
<bundle_dir>/
├── raw/
│   ├── raw_document.json        # Immutable L1 RawDocument (written once)
│   └── raw_meta.json
├── evidence/
│   └── blueprint.json           # L2 DocumentBlueprint & PdfNativeHints
├── derived/
│   ├── blocks.structured.jsonl  # Committed L4 block states
│   ├── figure_inventory.json    # Committed figure matches & ledger completeness
│   ├── table_inventory.json     # Committed table matches
│   ├── reader_figures.json      # ReaderFigureProjection summaries
│   ├── resolved_document.json   # Complete L4 ResolvedDocument IR
│   └── decision_log.jsonl       # DecisionRecord audit trail
├── assets/
│   └── figures/                 # Cropped figure images & materialization.provenance.json
├── exports/
│   ├── fulltext.md              # Pure GFM Markdown (no Obsidian wikilinks/callouts)
│   ├── render-map.json
│   ├── role-index.json
│   ├── structure-tree.json
│   └── frontmatter.json         # Lightweight title/authors/DOI projection
├── quality/
│   ├── health.json              # HealthSummary (with explicit ML/PDF degradations)
│   ├── readiness.json           # 6-indicator readiness evaluation
│   ├── consistency.json         # IR-native ConsistencyReport
│   └── feedback.json            # Optional hash-bound human validation sidecar
├── bundle.manifest.json         # Stage fingerprints + bundle metadata
└── result-hash.txt              # Deterministic SHA-256 over derived/export artifacts
```

## Opt-In V2 Compatibility Exporter

Host integrations that still expect the legacy PaperForge V2 directory layout (`canonical/`, `structure/`, `render/` with Obsidian `![[render/figures/...]]` embeds, `health/`, `index/result-hash.txt`, `meta.json`) should consume the **opt-in downstream projector** rather than patching core `export/` or `materialization/`:

```python
from paperforge_ocr.compat import export_paperforge_v2

result = export_paperforge_v2(bundle_dir, v2_target_dir)
```

Or via CLI:

```bash
paperforge-ocr export-v2 <bundle_dir> --output <v2_dir> --json
```

The compatibility exporter reads strictly from a finalized `DocumentBundle` without modifying `bundle_dir` or re-running derivation.
