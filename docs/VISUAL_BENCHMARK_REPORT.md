# PaperForge-ocr Standard Visual Conversion Benchmark Report

> **Run ID**: `20261209-163919-bed9531` | **Git**: `bed9531` (`dirty=True`) | **Engine**: `0.1.2` | **Arbiter**: `2026.12.09-v5-meta-callout-seq`
> **Annotators (`V2-Consensus`)**: `gemini:gemini-3.5-flash-lite, siliconflow:Qwen/Qwen3-VL-32B-Instruct` | **Dual-VLM Block Agreement**: `2577/3006` (`85.73%`) | **Deterministic Ghost Boxes**: `59`

## 1. Corpus Design (Structural Archetype Stratified, Zero Train Leakage)

- **Papers**: `72` papers across **`65`** unique journals (`144` Dual-VLM consensus pages scored)
- **Page Archetypes**: `{"multipanel_figures": 21, "table_layouts": 20, "frontmatter_abstract": 24, "two_column_headings": 23, "reference_tail": 23, "general_page": 20, "formula_methods": 9, "callout_box": 4}`

## 2. Core Visual-Conversion & Anti-Swallow Metrics (`V2-Consensus` + `I1`)

| Metric | Evidence Tier | Value | Detail / 95% CI |
|---|---|---:|---|
| **Crash-Free / Consistency Pass** | `I1` | `72/72` / `72/72` | Full PDF-backed `parse_document` |
| **Layer 1 Anti-Swallow Gate All-Pass** | `I1` | **`72/72`** (`100.00%`) | Headings, cross-page IDs, cardinality, retention |
| **Heading Survival Recall** | `V2-Consensus` | **`98.57%`** | `207/210` (`95% CI: [0.979, 1.0]`) |
| **Body / Formula Survival Recall** | `V2-Consensus` | **`98.99%`** | `488/493` (`95% CI: [0.9814, 1.0]`) |
| **False Body-Swallow Rate** (lower better) | `V2-Consensus` | **`0.00%`** | `0/493` |
| **Independent Chrome Suppression** | `V2-Consensus` | **`99.59%`** | `488/490` (leaked: `2`) |
| **Duplicate Ghost Box Suppression** | `I1` | **`100.00%`** | `59/59` (leaked: `0`) |
| **Overall Role Macro-F1** (consensus blocks) | `V2-Consensus` | **`0.8868`** | Across 12 active roles |
| **Figure Multi-Panel Grouping F1** | `V2-Consensus` | **`0.9575`** | P=`0.9976` R=`0.9205` |
| **Figure `inner_text` Containment F1** | `V2-Consensus` | **`0.8901`** | P=`0.8342` R=`0.9540` |
| **Figure-Caption Pairing F1** | `V2-Consensus` | **`0.9630`** | P=`1.0000` R=`0.9286` |
| **Table-Caption Pairing F1** | `V2-Consensus` | **`0.8824`** | P=`1.0000` R=`0.7895` |

### 2.1 Per-Class Structural Classification (`V2-Consensus`)

| Role | Precision | Recall | F1 | Support (TP+FN) |
|---|---:|---:|---:|---:|
| `paper_title` | `1.0000` | `1.0000` | **`1.0000`** | `30` |
| `frontmatter_meta` | `0.9565` | `0.9412` | **`0.9488`** | `187` |
| `heading` | `0.9704` | `0.9381` | **`0.9540`** | `210` |
| `figure_asset` | `1.0000` | `0.9871` | **`0.9935`** | `233` |
| `figure_inner_text` | `0.9348` | `0.8600` | **`0.8958`** | `50` |
| `figure_caption` | `0.9474` | `0.9351` | **`0.9412`** | `77` |
| `table_asset` | `1.0000` | `1.0000` | **`1.0000`** | `36` |
| `table_caption` | `0.9545` | `0.9130` | **`0.9333`** | `23` |
| `body_or_formula` | `0.9626` | `0.9919` | **`0.9770`** | `493` |
| `reference` | `1.0000` | `1.0000` | **`1.0000`** | `770` |
| `chrome_noise` | `1.0000` | `0.9959` | **`0.9980`** | `490` |
| `other` | `0.0000` | `0.0000` | **`0.0000`** | `0` |

### 2.2 Per-Stratum Breakdown (`V2-Consensus`)

| Stratum | Pages | Heading Recall | Body Recall | False Swallow | Fig Group F1 | Fig Cap F1 | Tbl Pair F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `callout_box` | `4` | `100.0%` | `100.0%` | `0.0%` | `1.000` | `1.000` | `1.000` |
| `formula_methods` | `9` | `100.0%` | `94.6%` | `0.0%` | `1.000` | `0.923` | `1.000` |
| `frontmatter_abstract` | `24` | `95.1%` | `100.0%` | `0.0%` | `1.000` | `0.667` | `1.000` |
| `general_page` | `20` | `100.0%` | `100.0%` | `0.0%` | `1.000` | `1.000` | `1.000` |
| `multipanel_figures` | `21` | `100.0%` | `98.1%` | `0.0%` | `0.955` | `0.972` | `1.000` |
| `reference_tail` | `23` | `100.0%` | `100.0%` | `0.0%` | `1.000` | `1.000` | `1.000` |
| `table_layouts` | `20` | `97.2%` | `100.0%` | `0.0%` | `1.000` | `0.936` | `0.833` |
| `two_column_headings` | `23` | `100.0%` | `100.0%` | `0.0%` | `1.000` | `0.941` | `1.000` |

### 2.3 Split Isolation (`dev` vs Unseen-Journal `sealed_holdout`)

| Split | Papers | Pages | Macro-F1 | `frontmatter_meta` F1 | `frontmatter_meta` Recall | `body_or_formula` Prec | Heading Recall | Body Recall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `dev` | `36` | `72` | **`0.8985`** | **`0.9612`** | `96.1%` | `96.9%` | `97.4%` | `99.6%` |
| `sealed_holdout` | `36` | `72` | **`0.9560`** | **`0.9333`** | `91.7%` | `95.7%` | `100.0%` | `98.4%` |
