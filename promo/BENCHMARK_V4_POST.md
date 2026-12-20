# PaperForge-ocr Benchmark v4 发布文案

## 标题

`PaperForge-ocr Benchmark v4：100 篇论文 / 639 页人工 Gold，PaddleOCR-VL-1.6 vs 1.8`

## 正文

PaperForge-ocr 的 benchmark v4 已完成。

### Benchmark 怎么做的

- **Corpus**：100 篇论文 / 639 页，覆盖 100 个期刊
- **Gold**：13,506 个人工 block 标签，映射到 13,065 个 PDF 原生区域（PDF 文本行、图片、矢量区域）
  - 不绑定 OCR 模型的 block ID 或 bbox，任意 OCR 输出可以映射到同一套 gold
- **Split**：dev 50 篇 / 321 页，sealed_holdout 50 篇 / 318 页；已知期刊无交叉
- **盲标双标**：22.5%（144 页）跨标注者独立双标
  - 3 轮 audit 角色一致率：99.13% / 96.41% / 97.25%
  - Cohen's κ：0.9893 / 0.9555 / 0.9662
  - 分歧逐条裁决
- **评测**：同一批 PDF、同一套 gold，对比 PaddleOCR-VL-1.6 和 PaddleOCR-VL-1.8

### 结果

| 指标 | 1.6 | 1.8 |
|---|---:|---:|
| Role Macro-F1（整体） | 0.7709 | **0.7963** |
| Role Macro-F1（dev） | 0.7765 | **0.8193** |
| Role Macro-F1（sealed_holdout） | 0.7640 | **0.7721** |
| Heading survival | 98.20% | **98.77%** |
| Body survival | **85.34%** | 85.06% |
| Strict / broad body swallow | 0.28% / 15.41% | 0.34% / 15.85% |
| Chrome suppression | **99.32%** | 99.12% |
| Figure grouping F1 | 0.8172 | **0.8182** |
| Figure inner-text F1 | 0.5306 | **0.7955** |
| Figure-caption pairing F1 | 0.8927 | **0.9005** |
| Table-caption pairing F1 | 0.6600 | **0.6877** |
| Complete figure F1 | 0.8565 | 0.8516 |
| Text coverage | 98.17% | **99.89%** |
| CER micro | 0.2508 | **0.2461** |
| WER micro | 0.3058 | **0.2971** |
| Formula symbol proxy F1 | 0.3345 | **0.4603** |
| Reading order mean τ | 0.9672 | 0.9619 |
| Reading order concordant rate | 98.69% | **98.84%** |

### 1.8 比 1.6 提升了什么

- **角色分类整体更好**：Macro-F1 0.7709 → 0.7963（+0.0254）；dev +0.0428，sealed_holdout +0.0081
- **图内文字归属提升最大**：`figure_inner_text` 角色 F1 0.6093 → 0.9083（+0.299）；对象级 inner-text F1 0.5306 → 0.7955（+0.2649）
- **文本覆盖与识别质量提升**：文本覆盖率 98.17% → 99.89%，CER 0.2508 → 0.2461，WER 0.3058 → 0.2971
- **公式符号保留提升**：公式符号代理 F1 0.3345 → 0.4603
- **对象关系小幅提升**：图注配对 F1 0.8927 → 0.9005，表注配对 F1 0.6600 → 0.6877
- **没有提升或略退**：body survival 85.34% → 85.06%，table_asset F1 0.8413 → 0.8201，complete figure 0.8565 → 0.8516，chrome suppression 99.32% → 99.12%

完整报告（逐类指标、分 split、指标定义与统计口径）：

`docs/VISUAL_BENCHMARK_REPORT.md`

仓库：GitHub `LLLin000/PaperForge-ocr`（Apache-2.0，默认 pypdfium2 后端，不依赖 AGPL 的 PyMuPDF）

配图：`promo/xiaohongshu/05_benchmark_v4.png`

#科研工具 #论文阅读 #开源项目 #PDF转Markdown #Obsidian #PaperForge

---

## X / Twitter thread

1/5 — PaperForge-ocr Benchmark v4 is out.

- 100 papers / 639 pages / 100 journals
- Manual vision-verified gold: 13,506 block labels mapped to 13,065 PDF-native regions (lines/images/vectors)
- Labels are tied to PDF content, not OCR block IDs, so any OCR output maps to the same gold.

2/5 — Split and annotation reliability

- dev: 50 papers / 321 pages
- sealed_holdout: 50 papers / 318 pages
- Journal overlap: 0 (known journals)
- 22.5% (144 pages) blind double-annotated across 3 audits
- Role agreement: 99.13% / 96.41% / 97.25%; Cohen's κ 0.9893 / 0.9555 / 0.9662

3/5 — Same PDFs, same gold: PaddleOCR-VL-1.6 vs 1.8

- Role Macro-F1: 0.7709 → 0.7963
- dev / sealed Macro-F1: 0.7765 / 0.7640 → 0.8193 / 0.7721
- Heading survival: 98.20% → 98.77%
- Body survival: 85.34% → 85.06%
- Chrome suppression: 99.32% → 99.12%

4/5 — Object / content metrics

- Figure grouping F1: 0.8172 → 0.8182
- Figure inner-text F1: 0.5306 → 0.7955
- Figure-caption pairing F1: 0.8927 → 0.9005
- Table-caption pairing F1: 0.6600 → 0.6877
- Complete figure F1: 0.8565 → 0.8516
- Text coverage: 98.17% → 99.89%; CER 0.2508 → 0.2461; WER 0.3058 → 0.2971
- Formula symbol proxy F1: 0.3345 → 0.4603
- Reading-order mean τ: 0.9672 → 0.9619; concordant 98.69% → 98.84%

5/5 — Biggest 1.8 gain: figure inner-text attribution (+0.299 role F1, +0.2649 object F1). Regressions to watch: body survival (-0.28 pp), table_asset F1 (-0.0212), complete figure (-0.0049).

Full report: `docs/VISUAL_BENCHMARK_REPORT.md`
Code: github.com/LLLin000/PaperForge-ocr (Apache-2.0)
