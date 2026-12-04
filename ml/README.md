# PaperForge-ocr ML Training, Labeling, Evaluation & Export

Offline ML pipeline for training, evaluating, and exporting the lightweight
ONNX + pure-NumPy OCR Arbiter bundle shipped in
`src/paperforge_ocr/arbiter/models/`.

> **Runtime vs. Training Dependencies:** Production inference in `paperforge-ocr`
> requires only `numpy` and `onnxruntime` (zero `torch`, `torchvision`,
> `lightgbm`, or `scikit-learn` at runtime). Training and export scripts in this
> directory use the optional `[ml]` dependency group.

## 1. Installation

```bash
pip install -e ".[ml]"
```

Optional extras used by specific scripts:
- `sentence-transformers` + `psutil` (only for the Group D BGE benchmark in `ml/training/phase_e2_pareto_and_neural.py`, optional via `--skip-bge`).
- `GEMINI_API_KEY` environment variable (only for `ml/labeling/distill_som_teacher.py`).

## 2. Environment Variables & CLI Flags

All scripts accept standard CLI flags (`--vault-ocr-dir`, `--pdf-root`, `--db-path`, `--data-dir`, `--output-dir`, `--models-dir`) with `PFOCR_*` environment defaults:

| Env Variable | CLI Flag | Purpose | Default |
|---|---|---|---|
| `PFOCR_VAULT_DIR` | `--vault-dir` | Optional vault root used for relative PDF resolution | Unset |
| `PFOCR_VAULT_OCR_DIR` | `--vault-ocr-dir` | Path to `.paperforge/ocr` directory | `ml/data/vault/.paperforge/ocr` |
| `PFOCR_PDF_ROOT` | `--pdf-root` | Root directory for source PDFs | `ml/data/pdfs` |
| `PFOCR_DB_PATH` | `--db-path` | Optional SQLite metadata index (`paperforge.db`) | `ml/data/vault/.paperforge/indexes/paperforge.db` |
| `PFOCR_DATA_DIR` | `--data-dir` | Private split manifests and teacher JSONL directory | `ml/data/` |
| `PFOCR_OUTPUT_DIR` | `--output-dir` | Benchmark, audit, and preview output directory | `ml/outputs/` |
| `PFOCR_MODELS_DIR` | `--models-dir` | Export destination for ONNX/NPZ/manifest bundle | `src/paperforge_ocr/arbiter/models/` |

## 3. Directory Layout

```text
ml/
├── common.py                       # Shared PFOCR_* config, pypdfium2 rendering, PDF resolution
├── export_arbiter_bundle.py        # End-to-end bundle trainer & exporter (ONNX + NPZ + manifest.json)
├── manifests/README.md             # Split & teacher-label schemas (private data stays in ml/data/)
├── labeling/
│   ├── sample_som_complex_pages.py # Journal-disjoint 300-page SoM split sampler + overlay previews
│   └── distill_som_teacher.py      # Resumable Set-of-Mark VLM teacher distillation runner
├── training/
│   ├── phase_e1_e2_benchmark.py    # 80-paper journal-disjoint split + Seam 1 baseline benchmark
│   ├── phase_e2_pareto_and_neural.py # Size/latency/F1 Pareto + optional BGE-small hybrid benchmark
│   ├── train_eval_student_ab.py    # Student A (geom) / A+ (pixel probes) / B (MobileNetV3 RoI)
│   ├── train_eval_hybrid_neuro_symbolic.py # Hybrid (Rules + Student B + Hungarian assignment)
│   └── eval_retrain_seam1.py       # De-polluted Seam 1 (_RE_BIO ablation) retrain & eval benchmark
└── evaluation/
    ├── phase_e0_census.py          # Vault-wide structural & defect propagation census
    ├── verify_arbiter_real_vault.py # E2E replay comparing mode=off / shadow / hybrid
    ├── audit_independent_holdout.py # 7-stratum untouched holdout stress test & blind-spot audit
    └── frozen_100_blind_eval.py    # Frozen 100-paper blind evaluation (50 regular + 50 complex)
```

## 4. Workflows

### A. Structural Census & Journal-Disjoint Split (Seam 1)

```bash
export PFOCR_VAULT_OCR_DIR=/path/to/vault/.paperforge/ocr
export PFOCR_DB_PATH=/path/to/vault/.paperforge/indexes/paperforge.db

python ml/evaluation/phase_e0_census.py
python ml/training/phase_e1_e2_benchmark.py
python ml/training/phase_e2_pareto_and_neural.py --skip-bge
python ml/training/eval_retrain_seam1.py --out-json docs/ml_retrain_eval.json
```

### B. Set-of-Mark (SoM) Complex Page Sampling & Teacher Distillation (Seams 2–4)

```bash
export PFOCR_PDF_ROOT=/path/to/pdf_storage

python ml/labeling/sample_som_complex_pages.py --train-pages 200 --eval-pages 100
export GEMINI_API_KEY="your-api-key"
python ml/labeling/distill_som_teacher.py
```

### C. Student Distillation & Hybrid Neuro-Symbolic Benchmarks

```bash
python ml/training/train_eval_student_ab.py
python ml/training/train_eval_hybrid_neuro_symbolic.py
```

### D. Export the Production ONNX + Pure-NumPy Bundle

Exports `mobilenetv3_small_s16.onnx`, `ocr_arbiter_heads.npz`, and `manifest.json`
with exact SHA-256 checksums and train/serve parity assertions (`max_diff < 1e-4`):

```bash
python ml/export_arbiter_bundle.py --bundle-version 2026.12.01-v1
```

### E. Real-Vault Replay, Holdout Stress Audit & 100-Paper Blind Eval

```bash
python ml/evaluation/verify_arbiter_real_vault.py
python ml/evaluation/audit_independent_holdout.py
python ml/evaluation/frozen_100_blind_eval.py
```
