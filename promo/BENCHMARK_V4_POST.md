# PaperForge-ocr Benchmark v4 发布文案（2026-12-20 重做）

## 标题

`重做了 PaperForge-ocr 的 benchmark：100 篇论文 / 639 页人工 Gold，v1.6 → v1.8 实测`

## 正文

PaperForge-ocr 的 benchmark 重做完成，当前版本为 **v4**：

- **100 篇论文 / 639 页**，来自 **100 个不同期刊**（原有 71 篇 + 新增 29 篇）
- **13,506 个人工 block 标签**，映射到 **13,065 个 PDF 原生区域**
  - 使用 PDF 原生文本行、图片、矢量区域
  - 不绑定任何 OCR 模型的 block ID 或 bbox，任意 OCR 输出都可以映射到同一套 gold
- 划分：**dev 50 篇 / 321 页**，**sealed_holdout 50 篇 / 318 页**
  - 已知期刊 overlap = 0
- 标注可靠性：**22.5%（144 页）跨标注者盲标双标**
  - 3 轮 audit 角色一致率 99.13% / 96.41% / 97.25%
  - Cohen's κ 0.9893 / 0.9555 / 0.9662
  - 全部分歧逐条裁决
- 同一套 PDF、同一套 gold，对比 **PaddleOCR-VL-1.6 vs 1.8**

### 结果

| 指标 | v1.6 raw OCR | v1.8 raw OCR |
|---|---:|---:|
| Role Macro-F1（整体） | 0.7709 | **0.7963** |
| Role Macro-F1（dev） | 0.7765 | **0.8193** |
| Role Macro-F1（sealed_holdout） | 0.7640 | **0.7721** |
| Heading survival recall | 98.20% | **98.77%** |
| Body survival recall | **85.34%** | 85.06% |
| Strict / broad body swallow | 0.28% / 15.41% | 0.34% / 15.85% |
| 独立 chrome 抑制率 | **99.32%** | 99.12% |
| 多子图聚合 / 图内文字 / 图注配对 F1 | 0.8172 / 0.5306 / 0.8927 | **0.8182 / 0.7955 / 0.9005** |
| 表注配对 / 完整图 F1 | 0.6600 / 0.8565 | **0.6877** / 0.8516 |
| 文本覆盖率 / CER / WER | 98.17% / 0.2508 / 0.3058 | **99.89% / 0.2461 / 0.2971** |
| 公式符号代理 P / R / F1 | 0.2298 / 0.6144 / 0.3345 | **0.3244 / 0.7921 / 0.4603** |
| 阅读顺序 mean τ / 一致 pair 率 | 0.9672 / 98.69% | 0.9619 / **98.84%** |

完整报告（含逐类指标、分 split 表、指标定义与统计口径）：

`docs/VISUAL_BENCHMARK_REPORT.md`

仓库：GitHub `LLLin000/PaperForge-ocr`（Apache-2.0，默认 pypdfium2 后端，不依赖 AGPL 的 PyMuPDF）

配图：`promo/xiaohongshu/05_benchmark_v4.png`

#科研工具 #论文阅读 #开源项目 #PDF转Markdown #Obsidian #PaperForge

---

## X / Twitter 版本（可直接发 thread）

1/5 — Rebuilt the PaperForge-ocr benchmark from scratch (v4).

- 100 papers / 639 pages
- 100 journals (71 existing + 29 new)
- Manual, vision-verified, adjudicated gold: 13,506 block labels → 13,065 PDF-native regions
- Labels map to PDF-native lines/images/vectors, not OCR block IDs, so any OCR output maps to the same gold.

2/5 — Split and reliability

- dev: 50 papers / 321 pages
- sealed_holdout: 50 papers / 318 pages
- Journal overlap: 0 (known journals)
- 22.5% (144 pages) blind double-annotated across 3 audits
- 3-audit role agreement: 99.13% / 96.41% / 97.25%, κ 0.9893 / 0.9555 / 0.9662

3/5 — Same PDFs, same gold: PaddleOCR-VL-1.6 vs 1.8

| Metric | 1.6 | 1.8 |
|---|---:|---:|
| Role Macro-F1 | 0.7709 | **0.7963** |
| dev / sealed Macro-F1 | 0.7765 / 0.7640 | **0.8193 / 0.7721** |
| Heading survival | 98.20% | **98.77%** |
| Body survival | **85.34%** | 85.06% |
| Chrome suppression | **99.32%** | 99.12% |

4/5 — Object / content metrics (1.6 → 1.8)

- Figure grouping: 0.8172 → **0.8182** F1
- Figure inner-text: 0.5306 → **0.7955** F1
- Figure-caption pairing: 0.8927 → **0.9005** F1
- Table-caption pairing: 0.6600 → **0.6877** F1
- Complete figure: 0.8565 → 0.8516 F1
- Text coverage: 98.17% → **99.89%**; CER 0.2508 → **0.2461**; WER 0.3058 → **0.2971**
- Formula symbol proxy F1: 0.3345 → **0.4603**
- Reading-order mean τ: 0.9672 → 0.9619; concordant 98.69% → **98.84%**

5/5 — Full report, metric definitions, split tables, and caveats:
`docs/VISUAL_BENCHMARK_REPORT.md`

Code: github.com/LLLin000/PaperForge-ocr (Apache-2.0)
