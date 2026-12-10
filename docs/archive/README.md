# Archived Historical Documents (`docs/archive/`)

> **Do not treat files in this directory as current architecture, metrics, or active code contracts.**
> They are preserved strictly for historical provenance and design archaeology.

## Archived Contents

| Path | Snapshot Date | Why Archived | Live Replacement (SSOT) |
|---|---|---|---|
| `plan-2026-12-04/PaperForge-ocr-重构方案.{md,pdf}` | 2026-12-04 | Pre-repository-init v1 extraction plan (proposed 16-crate Rust rewrite, superseded by v2). | `docs/architecture.md` |
| `plan-2026-12-04/PaperForge-ocr-重构方案-v2.md` + `figures/` | 2026-12-04 | Pre-repository-init Python-first extraction blueprint (`bd9bf94e` audit). Extraction completed in `v0.1.0`. | `docs/architecture.md`, `docs/ir-schema.md` |
| `legacy-2026-12-04/baseline_metrics.json` | 2026-12-04 | Pre-migration legacy PaperForge host benchmark (`PyMuPDF` vs `pypdfium2` micro-benchmarks). | `docs/BENCHMARK_REPORT.md` |
| `legacy-2026-12-04/ml_retrain_eval.json` | 2026-12-04 | Phase 5C Seam-1 de-pollution experiment on superseded `2026.12.01-v1` model bundle. | `src/paperforge_ocr/arbiter/models/manifest.json` |
| `legacy-2026-12-04/PROGRESS-v0.1.0.md` | 2026-12-05 | Bootstrap through `v0.1.0` worklog (predates `v0.1.1`, `v0.1.2`, visual benchmark v2, and v5 arbiter). | `git log` + `docs/VISUAL_BENCHMARK_REPORT.md` |
