# HISTORICAL — PaperForge-ocr Dual-VLM Consensus Visual Benchmark (v2)

> **Superseded benchmark (2026-12-10).** This archived report used 72 papers /
> 144 pages and Dual-VLM consensus gold (scoring the 85.73% of blocks where two
> VLMs agreed, with masked fractions up to 77% on object metrics). Current
> benchmark: `docs/VISUAL_BENCHMARK_REPORT.md` (100 papers / 639 pages, manual
> native-PDF gold, dev/sealed, 1.6 vs 1.8, content metrics).

> **Run ID**: `20261210-184642-6986e3a` | **Git**: `6986e3a` (`dirty=True`) | **Engine**: `0.1.3` | **Arbiter**: `2026.12.11-v7-voe-unified`
> **Annotators (`V2-Consensus`)**: `gemini:gemini-3.5-flash-lite, siliconflow:Qwen/Qwen3-VL-32B-Instruct` | **Dual-VLM Block Agreement**: `2577/3006` (`85.73%`) | **Deterministic Ghost Boxes**: `59`

## 1. Corpus Design (Structural Archetype Stratified, Zero Train Leakage)

- **Papers**: `72` papers across **`65`** unique journals (`144` Dual-VLM consensus pages scored)
- **Page Archetypes**: `{"multipanel_figures": 21, "table_layouts": 20, "frontmatter_abstract": 24, "two_column_headings": 23, "reference_tail": 23, "general_page": 20, "formula_methods": 9, "callout_box": 4}`

## 2. Core Visual-Conversion & Anti-Swallow Metrics (`V2-Consensus` + `I1`)

| Metric | Evidence Tier | Value | Detail / 95% CI |
|---|---|---:|---|
| **Crash-Free / Consistency Pass** | `I1` | `72/72` / `72/72` | Full PDF-backed `parse_document` |
| **Layer 1 Anti-Swallow Gate All-Pass** | `I1` | **`72/72`** (`100.00%`) | Headings, cross-page IDs, cardinality, retention |
| **Heading Survival Recall** | `V2-Consensus` | **`99.05%`** | `208/210` (`95% CI: [0.9841, 1.0]`) |
| **Body / Formula Survival Recall** | `V2-Consensus` | **`98.78%`** | `487/493` (`95% CI: [0.9724, 0.9984]`) |
| **False Body-Swallow Rate** (lower better) | `V2-Consensus` | **`0.00%`** | `0/493` |
| **Broad Body-Swallow Rate** (lower better, SoM-comparable) | `V2-Consensus` | **`1.83%`** | `9/493` |
| **Independent Chrome Suppression** | `V2-Consensus` | **`99.59%`** | `488/490` (leaked: `2`) |
| **Duplicate Ghost Box Suppression** | `I1` | **`100.00%`** | `59/59` (leaked: `0`) |
| **Overall Role Macro-F1** (consensus blocks) | `V2-Consensus` | **`0.8905`** | Across 12 active roles |
| **Figure Multi-Panel Grouping F1** | `V2-Consensus` | **`0.9450`** | P=`0.9833` R=`0.9095` P-interval=`[0.4301, 0.9833]` masked=`56.26%` |
| **Figure `inner_text` Containment F1** | `V2-Consensus` | **`0.8836`** | P=`0.8186` R=`0.9598` P-interval=`[0.1847, 0.8186]` masked=`77.43%` |
| **Figure-Caption Pairing F1** | `V2-Consensus` | **`0.9669`** | P=`0.9865` R=`0.9481` P-interval=`[0.7087, 0.9865]` masked=`28.16%` |
| **Table-Caption Pairing F1** | `V2-Consensus` | **`0.9444`** | P=`1.0000` R=`0.8947` P-interval=`[0.4146, 1.0000]` masked=`58.54%` |
| **Complete Figure Exact-Match F1** | `V2-Consensus` | **`0.8939`** | P=`0.9219` R=`0.8676` P-interval=`[0.7662, 0.9219]` masked=`16.88%` (masked preds: `13`) |

### 2.1 Per-Class Structural Classification (`V2-Consensus`)

| Role | Precision | Recall | F1 | Support (TP+FN) |
|---|---:|---:|---:|---:|
| `paper_title` | `1.0000` | `1.0000` | **`1.0000`** | `30` |
| `frontmatter_meta` | `0.9773` | `0.9198` | **`0.9477`** | `187` |
| `heading` | `0.9704` | `0.9381` | **`0.9540`** | `210` |
| `figure_asset` | `0.9957` | `0.9871` | **`0.9914`** | `233` |
| `figure_inner_text` | `0.9375` | `0.9000` | **`0.9184`** | `50` |
| `figure_caption` | `0.9615` | `0.9740` | **`0.9677`** | `77` |
| `table_asset` | `1.0000` | `1.0000` | **`1.0000`** | `36` |
| `table_caption` | `0.9545` | `0.9130` | **`0.9333`** | `23` |
| `body_or_formula` | `0.9644` | `0.9899` | **`0.9770`** | `493` |
| `reference` | `1.0000` | `1.0000` | **`1.0000`** | `770` |
| `chrome_noise` | `1.0000` | `0.9939` | **`0.9969`** | `490` |
| `other` | `0.0000` | `0.0000` | **`0.0000`** | `0` |
- **Dual-VLM Disagreement Blocks**: `407` (top pairs: `[{"vlm_a_role": "frontmatter_meta", "vlm_b_role": "body_or_formula", "count": 38}, {"vlm_a_role": "body_or_formula", "vlm_b_role": "uncertain", "count": 34}, {"vlm_a_role": "figure_asset", "vlm_b_role": "figure_inner_text", "count": 31}, {"vlm_a_role": "frontmatter_meta", "vlm_b_role": "uncertain", "count": 28}, {"vlm_a_role": "table_asset", "vlm_b_role": "uncertain", "count": 28}, {"vlm_a_role": "frontmatter_meta", "vlm_b_role": "heading", "count": 27}, {"vlm_a_role": "chrome_noise", "vlm_b_role": "uncertain", "count": 22}, {"vlm_a_role": "frontmatter_meta", "vlm_b_role": "chrome_noise", "count": 22}, {"vlm_a_role": "chrome_noise", "vlm_b_role": "frontmatter_meta", "count": 20}, {"vlm_a_role": "body_or_formula", "vlm_b_role": "other", "count": 19}]`)

### 2.2 Per-Stratum Breakdown (`V2-Consensus`)

| Stratum | Pages | Heading Recall | Body Recall | False Swallow | Fig Group F1 | Fig Cap F1 | Tbl Pair F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `callout_box` | `4` | `100.0%` | `100.0%` | `0.0%` | `1.000` | `1.000` | `1.000` |
| `formula_methods` | `9` | `100.0%` | `94.6%` | `0.0%` | `1.000` | `1.000` | `1.000` |
| `frontmatter_abstract` | `24` | `95.1%` | `100.0%` | `0.0%` | `1.000` | `1.000` | `1.000` |
| `general_page` | `20` | `100.0%` | `100.0%` | `0.0%` | `0.000` | `0.971` | `1.000` |
| `multipanel_figures` | `21` | `100.0%` | `98.1%` | `0.0%` | `0.949` | `0.961` | `1.000` |
| `reference_tail` | `23` | `100.0%` | `100.0%` | `0.0%` | `1.000` | `1.000` | `1.000` |
| `table_layouts` | `20` | `100.0%` | `100.0%` | `0.0%` | `0.893` | `0.960` | `0.923` |
| `two_column_headings` | `23` | `100.0%` | `99.0%` | `0.0%` | `1.000` | `1.000` | `1.000` |

### 2.3 Split Isolation (`dev` vs Unseen-Journal `sealed_holdout`)

| Split | Papers | Pages | Macro-F1 | `frontmatter_meta` F1 | `frontmatter_meta` Recall | `body_or_formula` Prec | Heading Recall | Body Recall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `dev` | `36` | `72` | **`0.8964`** | **`0.9400`** | `91.3%` | `96.8%` | `98.2%` | `99.2%` |
| `sealed_holdout` | `36` | `72` | **`0.9650`** | **`0.9571`** | `92.9%` | `96.0%` | `100.0%` | `98.4%` |
