# PaperForge-ocr Two-Track Benchmark Report / 双轨基准评测报告

> **Generated**: `2026-12-05T04:04:42Z` | **Python**: `3.14.0` | **OS**: `Windows 11` (16 CPUs, 33.8 GB RAM) | **v2 PDF Backend**: `PdfiumBackend (fitz/pymupdf explicitly blocked)`
> **Truth-tier scope (updated 2026-12-20)**: 当前**主准确率基准**是人工 Native-PDF Gold：[`docs/VISUAL_BENCHMARK_REPORT.md`](VISUAL_BENCHMARK_REPORT.md)（100 篇 / 639 页，dev 50 / sealed 50，v1.6 vs v1.8，人工双标 22.5%）。本报告保留为 **Track A 迁移一致性 + Track B Raw OCR Lift + Blind-100 工程/性能**报告；其中 E1（v1-silver）、SoM（独立 VLM 标注）、Blind-100（工程属性）是不同真值口径，**不可与人工 Native-PDF Gold 混用或互相替代**。旧 72 篇 Dual-VLM consensus 报告已归档为历史回归套件：[`docs/archive/legacy-2026-12-10/VISUAL_BENCHMARK_REPORT_dual_vlm_v2.md`](archive/legacy-2026-12-10/VISUAL_BENCHMARK_REPORT_dual_vlm_v2.md)。

本报告通过严格无泄漏（Zero Train Leakage）的双轨实证评测，回答两个核心工程问题：
- **Track A (Migration Integrity / 迁移一致性与稳定性验证)**：独立抽离后的 `PaperForge-ocr (v2)`（Apache-2.0 `PdfiumBackend`）相比原宿主仓库 `Legacy PaperForge (v1)`（`PyMuPDF`），在未见过期刊与盲测语料上是否做到零退化、更高一致性与更高稳定性？
- **Track B (Academic OCR Lift / 学术版面解析增益)**：相比裸 OCR 原始输出（`Raw OCR Only`，以 PaddleOCR 原始块与版面标签为基线），接入 `PaperForge-ocr (v2)` 后在语义角色分类、页眉页脚与图内标签去噪、跨栏阅读顺序、图表多面板重建及确定性结构断言上带来了多大可量化提升？

---

## 0. Before vs After Hardening Summary (`c18d11f` → Hardened Engine)

> 注：下表对照基准基线提交 `c18d11f` 与本次加固后的引擎实跑结果；加固后基线同时包含 `eval_raw_ocr_lift.py` 跨栏 `S` 状态重置修复及 `eval_migration_vs_legacy.py` 20 篇纯后处理 (`materialize_assets=False`) 对等计时拆分。

| 核心指标 | Before (`c18d11f`) | After (Hardened) | 变化 |
|---|---:|---:|---:|
| **Blind-100 `R→L` Backward Jumps / 100 trans (v2)** | `25.96` (`283` 次) | **`0.55` (`3` 次)** | `-25.41` |
| **E1 Eval `R→L` Backward Jumps / 100 trans (v2)** | `12.79` (`44` 次) | **`0.00` (`0` 次)** | `-12.79` |
| **Blind-100 `audit_bundle_consistency` Pass** | `96/100` (`96.00%`) | **`100/100` (`100.00%`)** | `+4` |
| **Blind-100 olmOCR 8-Assertion All-Pass** | `95/100` (`95.00%`) | **`99/100` (`99.00%`)** | `+4` |
| **Sequential (`workers=1`) `v2_postprocess_only` P50 / Mean (`ms/pg`)** | `N/A (not split)` (v1: `212.49 / 285.54`) | **`215.76 / 239.47`** | `—` |
| **Sequential (`workers=1`) `v2_rebuild_cached` P50 / Mean (`ms/pg`)** | `N/A (no L2 cache)` | **`106.12 / 119.41`** | `—` |
| **Sequential (`workers=1`) `v2_full_with_crop` P50 / Mean (`ms/pg`)** | `1497.78 / 1524.44` | **`262.96 / 290.00`** | `-1234.82` P50 |
| **E1 Eval Role Macro-F1 (v2 vs v1-silver)** | `0.9746` | **`0.9768`** | `+0.0022` |
| **SoM `same_figure` Multi-Panel F1** | `0.7702` | **`0.7652`** | `-0.0050` |
| **SoM `inner_text` Containment F1** | `0.6794` | **`0.6729`** | `-0.0065` |
| **SoM `caption_match` F1** | `0.7610` | **`0.7522`** | `-0.0088` |
| **SoM `complete_figure` Exact-Match F1** | `0.6381` | **`0.6381`** | `+0.0000` |
| **SoM `table_pairing` F1** | `0.4865` | **`0.6341`** | `+0.1476` |

### 0.1 Performance Optimization Before vs After (`da632d0` → Optimized Engine)

| 测量模式 (`PdfiumBackend`, `fitz` blocked) | Before (`da632d0`) P50 / Mean (`ms/pg`) | After P50 / Mean (`ms/pg`) | Speedup (P50 / Mean) | Peak RSS (Before → After) |
|---|---:|---:|---:|---:|
| **Cold `v2_postprocess_only` (`workers=1`, `materialize=False`, 20p)** | `1197.74 / 1254.61` | **`215.76 / 239.47`** | **`5.55x` / `5.24x`** | `208.8 → 210.2 MB` |
| **Warm `v2_rebuild_cached` (`workers=1`, L2 evidence cache, 20p)** | `1197.74 / 1254.61` | **`106.12 / 119.41`** | **`11.29x` / `10.51x`** | `208.8 → 210.2 MB` |
| **Cold `v2_full_with_crop` (`workers=1`, `materialize=True`, 20p)** | `1239.41 / 1304.57` | **`262.96 / 290.00`** | **`4.71x` / `4.50x`** | `254.8 → 215.2 MB` |
| **Blind-100 Full Pool (`v2 PdfiumBackend`, `materialize=True`)** | `1358.38 / 1379.18` | **`308.15 / 344.85`** | **`4.41x` / `4.00x`** | `283.0 → 256.9 MB` |

---

## 1. Industry Benchmark Reference & Corpus Isolation / 行业基准对齐与严格防泄漏设计

### 1.1 行业评测框架对齐矩阵

| 行业主流基准 | 核心评测维度 | PaperForge-ocr 对应评测指标与数据载体 |
|---|---|---|
| **OmniDocBench** (CVPR 2025 / OpenDataLab / MinerU) | 多栏学术 PDF 阅读顺序、模块级结构 F1、图表配对、退化扫描分层 | **B1/A1** 6 类角色 Macro-F1（5 个退化/歧义分层）、**B3/A2** SoM VLM 教师真值图表重建 F1（6 个复杂排版分层）、**B4** 多栏跨栏跳变与 Y 轴逆序率 |
| **olmOCR-Bench** (AllenAI) | 确定性二元结构断言（页眉/页脚消除、阅读顺序不变式、表/图完整性） | **B5** 8 项确定性结构单元测试（`Blind-100` 逐篇二元通过率 + `audit_bundle_consistency` IR 审计） |
| **DocLayNet / Docling / Marker** | 类别均衡文档布局 Macro-F1、吞吐（`ms/page` P50/P95）与峰值内存（Peak RSS） | **A1/B1** 6 类均衡 Macro-F1、**A3** 隔离单进程无争用 `ms/page`（P50/Mean/P95）与 `Peak RSS MB` |

### 1.2 严格防数据泄漏语料隔离（Zero Train Data）

| 评估语料 | 样本规模 | 期刊 / 数据隔离机制 | 用途 |
|---|---|---|---|
| **E1 Eval (`phase_e1_split.json`)** | **30** 篇论文（**10,606** 非未知块 / **10,656** 总匹配块） | 严格期刊互斥（`journal_overlap=0`，22 个未见过期刊，覆盖 5 个困难分层） | A1/B1 角色分类与 v1↔v2 一致性审计、B2/B4 去噪与阅读顺序 |
| **SoM Eval (`som_teacher_labels.jsonl`)** | **100** 个复杂多图页面（来自 **57** 篇论文） | Gemini-3-Flash Set-of-Mark 独立 VLM 人工级真值，30 个未见过期刊；另附剔除 2 篇 E1-train 交叉论文后的严格子集 | A2/B3 独立真值图多面板聚合、`inner_text` 包含、Caption 配对、完整图精确匹配、表配对、正文误吞率 |
| **Blind-100 (Untouched Blind Pool)** | **100** 篇盲测论文（50 regular + 50 complex） | 排除全部 **288** 篇历史触及论文（E1/SoM/Spotlight/Holdout），全量绑定真实 Zotero PDF | A3 崩溃率、IR 一致性、双跑字节确定性、延迟/RSS、Delta 审计；B2/B4/B5 |

---

## 2. Track A: Legacy PaperForge (v1) vs Standalone PaperForge-ocr (v2)

### 2.1 E1 Unseen-Journal 角色分类与 v1↔v2 迁移差异审计 (`A1`)

> 注：E1 磁盘银标源自 v1 时代管线（`blocks.structured.jsonl`），存在天然的 v1 亲和性；因此下文同时报告「相对 E1 银标 F1」与「v1↔v2 实跑直接对齐与分类翻转审计」。

| 指标 (`N=10,606` 非未知块) | Legacy PaperForge (v1 live) | PaperForge-ocr (v2 live) | 差异 (v2 - v1) |
|---|---:|---:|---:|
| **Macro-F1** | `0.9976` | `0.9768` | `-0.0208` |
| **Weighted-F1** | `0.9969` | `0.9779` | `-0.0190` |
| **Accuracy** | `0.9969` | `0.9778` | `-0.0191` |
| **`unknown_structural` 块数 (率)** | `51` (`0.48%`) | `139` (`1.30%`) | `+88` |

**E1 实跑 v1↔v2 直接一致性**：跨全部 `10,656` 个匹配块，6 大类一致率 **`97.34%`**，细粒度角色完全一致率 **`90.69%`**（共 `992` 次细粒度角色变化）。主要变更分布如下：

- `body_to_other_shift`: **2**
- `heading_rescued_in_v2`: **38**
- `new_unknown_in_v2`: **134**
- `other_role_refinement`: **578**
- `other_to_body_rescue`: **194**
- `unknown_resolved_in_v2`: **46**

### 2.2 SoM 100 页独立 VLM 真值视觉对象重建 (`A2`)

| 视觉重建指标 (SoM Eval 100 页) | Legacy v1 Precision / Recall / F1 | PaperForge-ocr v2 Precision / Recall / F1 | Δ F1 (v2 - v1) |
|---|---|---|---|
| **Figure Multi-Panel Grouping (多面板聚合)** | `0.9468 / 0.6765 / 0.7891` | `0.9470 / 0.6419 / 0.7652` | `-0.0239` |
| **inner_text Containment (图内文本归属)** | `0.8512 / 0.2987 / 0.4422` | `0.7496 / 0.6105 / 0.6729` | `+0.2307` |
| **Figure-Caption Pairing (图-标题配对)** | `0.8950 / 0.6871 / 0.7774` | `0.8772 / 0.6583 / 0.7522` | `-0.0252` |
| **Complete Figure Exact-Match (完整图精确匹配)** | `0.7263 / 0.6053 / 0.6603` | `0.6979 / 0.5877 / 0.6381` | `-0.0222` |
| **Table Pairing (表-标题配对)** | `1.0000 / 0.3214 / 0.4865` | `1.0000 / 0.4643 / 0.6341` | `+0.1476` |

- **False Body-Swallow Rate（正文误吞率，越低越好）**：v1 `121/659` (**`18.36%`**) vs v2 `171/659` (**`25.95%`**).
- **严格剔除 E1-train 交叉论文子集（`97` 页）**：Multi-Panel F1 `0.8002 -> 0.7780`, Caption Pairing F1 `0.7791 -> 0.7568`, `inner_text` F1 `0.4581 -> 0.6708`, Complete Figure F1 `0.6633 -> 0.6400`.

#### SoM 6 大难度分层 F1 对比（v1 → v2）

| Stratum | Multi-Panel F1 (v1→v2) | inner_text F1 (v1→v2) | Caption Pairing F1 (v1→v2) | Complete Figure F1 (v1→v2) |
|---|---:|---:|---:|---:|
| `clean_multipanel_control` | `0.9000 → 0.9000` | `0.0000 → 1.0000` | `0.9615 → 0.9615` | `0.9206 → 0.9206` |
| `cluster_or_conflict` | `0.9873 → 0.9873` | `0.2857 → 0.9091` | `0.9286 → 0.9286` | `0.5714 → 0.5714` |
| `dense_multipanel` | `0.8856 → 0.8760` | `0.1244 → 0.9368` | `0.6706 → 0.6588` | `0.7111 → 0.7111` |
| `legend_residual` | `0.8090 → 0.7636` | `0.4319 → 0.4879` | `0.8404 → 0.7923` | `0.5867 → 0.5333` |
| `multi_asset_unmatched` | `0.6402 → 0.6402` | `0.7129 → 0.6711` | `0.6857 → 0.6857` | `0.0000 → 0.0000` |
| `single_unmatched_asset` | `0.0000 → 0.0000` | `0.0000 → 0.0952` | `0.0000 → 0.0000` | `0.0000 → 0.0000` |

### 2.3 Blind-100 工程稳定性、一致性与诚实退化/增量审计 (`A3`)

| 稳定性与完整性指标 (`N=100` 篇真实 PDF) | Legacy PaperForge (v1) | PaperForge-ocr (v2, PdfiumBackend) |
|---|---:|---:|
| **Crash-Free Rate (无崩溃通过率)** | `100/100` (`100.00%`) | `100/100` (`100.00%`) |
| **`audit_bundle_consistency` Pass Rate** | N/A (无原生 IR 审计) | `100/100` (`100.00%`) |
| **OwnershipLedger / Ownership Conflicts** | N/A | `19` ledger / `0` raw |
| **Rebuild Byte-Determinism (`derive_document` x2)** | N/A | `20/20` (`100.00%`) |
| **Matched Figures / Tables Total** | `419` figs / `217` tbls | `419` figs / `215` tbls |
| **Legacy `author_bio` False-Positive Rescues** | `13` 块误标 `author_bio*` | **1** 块直接挽救为正文/标题/参考文献 (`12` 非正文保留) |

#### 诚实逐篇 Delta 审计（Improved / Tied / Regressed）

| 缺陷指标（数值越低越好） | v1 总计 | v2 总计 | Improved (v2<v1) | Tied | Regressed (v2>v1) |
|---|---:|---:|---:|---:|---:|
| `unknown_structural` | `135` | `107` | **57** | 36 | 7 |
| `unmatched_assets` | `24` | `35` | **2** | 89 | 9 |
| `unmatched_legends` | `60` | `68` | **3** | 90 | 7 |
| `unmatched_table_caps` | `14` | `3` | **10** | 89 | 1 |
| `dup_fig_nums` | `1` | `1` | **0** | 100 | 0 |

- **正文字符保留率 (`v2 / v1` across `99` 篇)**: Median **`1.0239`**, P10 `1.0028`, Min `0.9373` (`<0.99`: 3 篇, `>1.01`: 70 篇).

---

## 3. Track B: Raw OCR Only vs Raw OCR + PaperForge-ocr (v2)

### 3.1 语义角色与文档结构分类增益 (`B1` — E1 Eval, 30 未见过期刊论文)

| 分类指标 (`N=10,606` blocks) | Raw OCR Only (PaddleOCR 原始标签) | + PaperForge-ocr (v2) | 绝对提升 (Δ) |
|---|---:|---:|---:|
| **Macro-F1** | `0.7451` | **`0.9768`** | **`+0.2317`** |
| **Weighted-F1** | `0.9245` | **`0.9779`** | **`+0.0534`** |
| **Accuracy** | `0.9249` | **`0.9778`** | **`+0.0529`** |

| 细分类别 Per-Class F1 | Raw OCR Only | + PaperForge-ocr (v2) | Δ F1 |
|---|---:|---:|---:|
| `body` | `0.8947` | **`0.9572`** | **`+0.0625`** |
| `heading` | `0.9766` | **`0.9751`** | **`-0.0015`** |
| `figure_caption` | `0.7086` | **`0.9873`** | **`+0.2787`** |
| `table_caption` | `0.0000` | **`0.9730`** | **`+0.9730`** |
| `reference` | `0.9989` | **`0.9980`** | **`-0.0009`** |
| `other` | `0.8921` | **`0.9704`** | **`+0.0783`** |

### 3.2 文档页眉页脚与图内碎片噪声抑制 (`B2`)

为避免构建稻草人基线，我们同时对比两个 Raw OCR 基线：**Raw-All**（导出全部非图/表文本块）与 **Raw-Label-Filtered**（已剔除 PaddleOCR 显式标记的 `header/footer/number/aside_text/footnote/vision_footnote`）：

| 语料与噪声指标 | Raw-All 泄漏量 | Raw-Label-Filtered 泄漏量 | + PaperForge-ocr (v2) 泄漏量 | 相对 Raw-Filtered 消除率 |
|---|---:|---:|---:|---:|
| **E1 Eval (`30` 篇) 噪声块 / 字符** | `2733` / `80,287` | `254` / `5,258` | **`0` / `0`** | **`100.00%`** 块 / **`100.00%`** 字符 |
| **Blind-100 (`100` 篇) 噪声块 / 字符** | `5498` / `154,118` | `722` / `26,019` | **`0` / `0`** | **`100.00%`** 块 / **`100.00%`** 字符 |
| **SoM Eval 独立 VLM 真值 `inner_text` (`264` 块) 误入正文** | `264` (`100.00%`) | `182` (`68.94%`) | **`53` (`20.08%`)** | **`70.88%`** 块 / **`18.70%`** 字符 |

- **非破坏性证明 — SoM 独立真值正文/公式召回率 (`Body Prose Recall`)**：`431/636` 块 (**`67.77%`**)，`191,003/198,733` 字符 (**`96.11%`**) 完整保留在最终渲染正文中。

### 3.3 学术视觉对象重建增益 (`B3` — SoM Eval, 100 未见过复杂页面)

| 视觉重建任务 | Raw OCR Only (孤立框) | Raw OCR + 最近邻几何启发式 | + PaperForge-ocr (v2) | 相对启发式 Δ F1 |
|---|---:|---:|---:|---:|
| **Figure Multi-Panel Grouping (多面板聚合)** | `0.0000` | `0.6939` | **`0.7652`** | **`+0.0713`** |
| **inner_text Containment (图内文本归属)** | `0.0000` | `0.0000` | **`0.6729`** | **`+0.6729`** |
| **Figure-Caption Pairing (图-标题配对)** | `0.0000` | `0.6052` | **`0.7522`** | **`+0.1470`** |
| **Complete Figure Exact-Match (完整图精确匹配)** | `0.0274` | `0.4682` | **`0.6381`** | **`+0.1699`** |
| **Table Pairing (表-标题配对)** | `0.0000` | `0.6341` | **`0.6341`** | **`+0.0000`** |

### 3.4 多栏阅读顺序与防跨栏穿插增益 (`B4`)

| 语料与多栏指标 | Raw OCR (`raw_order`) | + PaperForge-ocr (`xy_cut_plus_order`) | 变化 |
|---|---:|---:|---:|
| **E1 Eval 多栏页 (`267` 页) 逆向跨栏跳变 (`R→L` / 100 transitions)** | `2.40` (`6` 次) | **`0.00` (`0` 次)** | `-2.40` |
| **E1 Eval 同栏 Y 轴逆序率 (per 100 same-col transitions)** | `0.54` | **`0.02`** | `-0.52` |
| **Blind-100 多栏页 (`564` 页) 逆向跨栏跳变 (`R→L` / 100 transitions)** | `3.91` (`21` 次) | **`0.55` (`3` 次)** | `-3.36` |
| **Blind-100 同栏 Y 轴逆序率 (per 100 same-col transitions)** | `0.40` | **`0.03`** | `-0.37` |

- `xy_cut_plus_order` 在 Blind-100 上对 **`10.1%`** 的多栏页面与 **`13.0%`** 的单栏页面修正了原始块序。

### 3.5 olmOCR-Bench 风格确定性结构断言 (`B5` — Blind-100, N=100)

- **8 项全部通过（All-8 Pass）**: **`99/100` (`99.00%`)**

| 确定性断言 | 通过篇数 | 通过率 |
|---|---:|---:|
| `zero_unowned_inner_text_leak` | `100/100` | **`100.00%`** |
| `zero_duplicate_figure_ids` | `99/100` | **`99.00%`** |
| `zero_double_owned_assets` | `100/100` | **`100.00%`** |
| `chrome_suppression_in_markdown` | `100/100` | **`100.00%`** |
| `reference_zone_integrity` | `100/100` | **`100.00%`** |
| `raw_immutability_preserved` | `100/100` | **`100.00%`** |
| `markdown_embed_integrity` | `100/100` | **`100.00%`** |
| `bundle_consistency_pass` | `100/100` | **`100.00%`** |

> **Residual Blind-100 Audit Notes**: `audit_bundle_consistency` passed `100/100` (`0` remaining failures), olmOCR all-8 assertions passed `99/100`.

---

## 4. Performance & Resource Profile / 性能与内存开销分析

| 测量模式与引擎 | 样本数 | P50 (ms/page) | Mean (ms/page) | P95 (ms/page) | Peak RSS (MB) |
|---|---:|---:|---:|---:|---:|
| **无争用单进程 (`workers=1`) — Legacy v1 (`PyMuPDF`, 无资产裁剪)** | `20` | `188.91` | `254.19` | `678.84` | `361.4` |
| **无争用单进程 (`workers=1`) — PaperForge-ocr v2 (`v2_postprocess_only`, `materialize_assets=False`)** | `20` | `215.76` | `239.47` | `398.51` | `210.2` |
| **无争用单进程 (`workers=1`) — PaperForge-ocr v2 (`v2_rebuild_cached`, warm L2 evidence cache)** | `20` | `106.12` | `119.41` | `205.49` | `210.2` |
| **无争用单进程 (`workers=1`) — PaperForge-ocr v2 (`v2_full_with_crop`, `materialize_assets=True`)** | `20` | `262.96` | `290.00` | `500.95` | `215.2` |
| **Blind-100 全量汇总 (`v1`)** | `100` | `203.67` | `302.03` | `722.13` | `544.3` |
| **Blind-100 全量汇总 (`v2 PdfiumBackend`, `materialize_assets=True`)** | `100` | `308.15` | `344.85` | `595.97` | `256.9` |

> **Engineering Note (Apples-to-Apples Latency Split)**: Legacy `v1` does not crop/materialize PDF figure or table assets during post-processing. Accordingly, `v2_postprocess_only` (`materialize_assets=False`) provides the direct apples-to-apples post-processing comparison against `v1`, while `v2_full_with_crop` (`materialize_assets=True`) includes full PDF page rasterization + PNG/JPG asset cropping and disk write.

---

## 5. Reproducibility Commands / 可复现执行命令

所有评测脚本完全通过 CLI 参数或 `PFOCR_*` 环境变量配置，零硬编码路径、零修改原始库：

```bash
# 1. 配置环境变量（指向只读语料与历史参考仓库）
export PFOCR_VAULT_OCR_DIR=/path/to/vault/.paperforge/ocr
export PFOCR_ZOTERO_STORAGE=/path/to/Zotero/storage
export PFOCR_DB_PATH=/path/to/vault/.paperforge/indexes/paperforge.db
export PFOCR_E1_SPLIT_JSON=/path/to/splits/phase_e1_split.json
export PFOCR_SOM_LABELS_JSONL=/path/to/splits/som_teacher_labels.jsonl
export PFOCR_LEGACY_REPO_DIR=/path/to/legacy-paperforge-repo
export PFOCR_HOLDOUT_AUDIT_JSON=/path/to/splits/independent_holdout_audit.json

# 2. 运行全量双轨评测并重新生成 docs/benchmark_results.json 与 docs/BENCHMARK_REPORT.md
python benchmarks/run_full_benchmark.py --workers 6

# 3. 单独运行 Track A 或 Track B
python benchmarks/eval_migration_vs_legacy.py --output-json /tmp/track_a.json
python benchmarks/eval_raw_ocr_lift.py --output-json /tmp/track_b.json
```
