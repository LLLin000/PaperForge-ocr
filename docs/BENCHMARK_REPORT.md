# PaperForge-ocr Two-Track Benchmark Report / 双轨基准评测报告

> **Generated**: `2026-12-04T17:55:00Z` | **Python**: `3.14.0` | **OS**: `Windows 11` (16 CPUs, 33.8 GB RAM) | **v2 PDF Backend**: `PdfiumBackend (fitz/pymupdf explicitly blocked)`

本报告通过严格无泄漏（Zero Train Leakage）的双轨实证评测，回答两个核心工程问题：
- **Track A (Migration Integrity / 迁移一致性与稳定性验证)**：独立抽离后的 `PaperForge-ocr (v2)`（Apache-2.0 `PdfiumBackend`）相比原宿主仓库 `Legacy PaperForge (v1)`（`PyMuPDF`），在未见过期刊与盲测语料上是否做到零退化、更高一致性与更高稳定性？
- **Track B (Academic OCR Lift / 学术版面解析增益)**：相比裸 OCR 原始输出（`Raw OCR Only`，以 PaddleOCR 原始块与版面标签为基线），接入 `PaperForge-ocr (v2)` 后在语义角色分类、页眉页脚与图内标签去噪、跨栏阅读顺序、图表多面板重建及确定性结构断言上带来了多大可量化提升？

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
| **Macro-F1** | `0.9976` | `0.9746` | `-0.0230` |
| **Weighted-F1** | `0.9969` | `0.9749` | `-0.0220` |
| **Accuracy** | `0.9969` | `0.9747` | `-0.0222` |
| **`unknown_structural` 块数 (率)** | `51` (`0.48%`) | `157` (`1.47%`) | `+106` |

**E1 实跑 v1↔v2 直接一致性**：跨全部 `10,656` 个匹配块，6 大类一致率 **`96.95%`**，细粒度角色完全一致率 **`90.75%`**（共 `986` 次细粒度角色变化）。主要变更分布如下：

- `heading_rescued_in_v2`: **39**
- `new_unknown_in_v2`: **141**
- `other_role_refinement`: **544**
- `other_to_body_rescue`: **227**
- `unknown_resolved_in_v2`: **35**

### 2.2 SoM 100 页独立 VLM 真值视觉对象重建 (`A2`)

| 视觉重建指标 (SoM Eval 100 页) | Legacy v1 Precision / Recall / F1 | PaperForge-ocr v2 Precision / Recall / F1 | Δ F1 (v2 - v1) |
|---|---|---|---|
| **Figure Multi-Panel Grouping (多面板聚合)** | `0.9468 / 0.6765 / 0.7891` | `0.9533 / 0.6462 / 0.7702` | `-0.0189` |
| **inner_text Containment (图内文本归属)** | `0.8512 / 0.2987 / 0.4422` | `0.7567 / 0.6164 / 0.6794` | `+0.2372` |
| **Figure-Caption Pairing (图-标题配对)** | `0.8950 / 0.6871 / 0.7774` | `0.8875 / 0.6660 / 0.7610` | `-0.0164` |
| **Complete Figure Exact-Match (完整图精确匹配)** | `0.7263 / 0.6053 / 0.6603` | `0.6979 / 0.5877 / 0.6381` | `-0.0222` |
| **Table Pairing (表-标题配对)** | `1.0000 / 0.3214 / 0.4865` | `1.0000 / 0.3214 / 0.4865` | `+0.0000` |

- **False Body-Swallow Rate（正文误吞率，越低越好）**：v1 `121/659` (**`18.36%`**) vs v2 `125/659` (**`18.97%`**).
- **严格剔除 E1-train 交叉论文子集（`97` 页）**：Multi-Panel F1 `0.8002 -> 0.7780`, Caption Pairing F1 `0.7791 -> 0.7568`, `inner_text` F1 `0.4581 -> 0.6708`, Complete Figure F1 `0.6633 -> 0.6400`.

#### SoM 6 大难度分层 F1 对比（v1 → v2）

| Stratum | Multi-Panel F1 (v1→v2) | inner_text F1 (v1→v2) | Caption Pairing F1 (v1→v2) | Complete Figure F1 (v1→v2) |
|---|---:|---:|---:|---:|
| `clean_multipanel_control` | `0.9000 → 0.9000` | `0.0000 → 1.0000` | `0.9615 → 0.9615` | `0.9206 → 0.9206` |
| `cluster_or_conflict` | `0.9873 → 0.9873` | `0.2857 → 0.9091` | `0.9286 → 0.9286` | `0.5714 → 0.5714` |
| `dense_multipanel` | `0.8856 → 0.8979` | `0.1244 → 0.9591` | `0.6706 → 0.6825` | `0.7111 → 0.7111` |
| `legend_residual` | `0.8090 → 0.7636` | `0.4319 → 0.4879` | `0.8404 → 0.7923` | `0.5867 → 0.5333` |
| `multi_asset_unmatched` | `0.6402 → 0.6402` | `0.7129 → 0.6711` | `0.6857 → 0.6857` | `0.0000 → 0.0000` |
| `single_unmatched_asset` | `0.0000 → 0.0000` | `0.0000 → 0.0952` | `0.0000 → 0.0000` | `0.0000 → 0.0000` |

### 2.3 Blind-100 工程稳定性、一致性与诚实退化/增量审计 (`A3`)

| 稳定性与完整性指标 (`N=100` 篇真实 PDF) | Legacy PaperForge (v1) | PaperForge-ocr (v2, PdfiumBackend) |
|---|---:|---:|
| **Crash-Free Rate (无崩溃通过率)** | `100/100` (`100.00%`) | `100/100` (`100.00%`) |
| **`audit_bundle_consistency` Pass Rate** | N/A (无原生 IR 审计) | `96/100` (`96.00%`) |
| **OwnershipLedger / Ownership Conflicts** | N/A | `27` ledger / `4` raw |
| **Rebuild Byte-Determinism (`derive_document` x2)** | N/A | `20/20` (`100.00%`) |
| **Matched Figures / Tables Total** | `419` figs / `217` tbls | `420` figs / `212` tbls |
| **Legacy `author_bio` False-Positive Rescues** | `13` 块误标 `author_bio*` | **1** 块直接挽救为正文/标题/参考文献 (`12` 非正文保留) |

#### 诚实逐篇 Delta 审计（Improved / Tied / Regressed）

| 缺陷指标（数值越低越好） | v1 总计 | v2 总计 | Improved (v2<v1) | Tied | Regressed (v2>v1) |
|---|---:|---:|---:|---:|---:|
| `unknown_structural` | `135` | `107` | **57** | 36 | 7 |
| `unmatched_assets` | `24` | `33` | **1** | 91 | 8 |
| `unmatched_legends` | `60` | `68` | **2** | 92 | 6 |
| `unmatched_table_caps` | `14` | `11` | **2** | 98 | 0 |
| `dup_fig_nums` | `1` | `1` | **0** | 100 | 0 |

- **正文字符保留率 (`v2 / v1` across `99` 篇)**: Median **`1.0369`**, P10 `1.0071`, Min `0.9595` (`<0.99`: 4 篇, `>1.01`: 83 篇).
- **Secondary Fixtures Regression Check (`4` fixture papers, 含 train/eval 样本仅作回归对照)**: v1 `189/206` → v2 `177/206`.

---

## 3. Track B: Raw OCR Only vs Raw OCR + PaperForge-ocr (v2)

### 3.1 语义角色与文档结构分类增益 (`B1` — E1 Eval, 30 未见过期刊论文)

| 分类指标 (`N=10,606` blocks) | Raw OCR Only (PaddleOCR 原始标签) | + PaperForge-ocr (v2) | 绝对提升 (Δ) |
|---|---:|---:|---:|
| **Macro-F1** | `0.7451` | **`0.9746`** | **`+0.2295`** |
| **Weighted-F1** | `0.9245` | **`0.9749`** | **`+0.0504`** |
| **Accuracy** | `0.9249` | **`0.9747`** | **`+0.0498`** |

| 细分类别 Per-Class F1 | Raw OCR Only | + PaperForge-ocr (v2) | Δ F1 |
|---|---:|---:|---:|
| `body` | `0.8947` | **`0.9508`** | **`+0.0561`** |
| `heading` | `0.9766` | **`0.9744`** | **`-0.0022`** |
| `figure_caption` | `0.7086` | **`0.9858`** | **`+0.2772`** |
| `table_caption` | `0.0000` | **`0.9730`** | **`+0.9730`** |
| `reference` | `0.9989` | **`0.9981`** | **`-0.0008`** |
| `other` | `0.8921` | **`0.9655`** | **`+0.0734`** |

### 3.2 文档页眉页脚与图内碎片噪声抑制 (`B2`)

为避免构建稻草人基线，我们同时对比两个 Raw OCR 基线：**Raw-All**（导出全部非图/表文本块）与 **Raw-Label-Filtered**（已剔除 PaddleOCR 显式标记的 `header/footer/number/aside_text/footnote/vision_footnote`）：

| 语料与噪声指标 | Raw-All 泄漏量 | Raw-Label-Filtered 泄漏量 | + PaperForge-ocr (v2) 泄漏量 | 相对 Raw-Filtered 消除率 |
|---|---:|---:|---:|---:|
| **E1 Eval (`30` 篇) 噪声块 / 字符** | `2619` / `69,157` | `198` / `440` | **`0` / `0`** | **`100.00%`** 块 / **`100.00%`** 字符 |
| **Blind-100 (`100` 篇) 噪声块 / 字符** | `5270` / `129,218` | `495` / `1,195` | **`0` / `0`** | **`100.00%`** 块 / **`100.00%`** 字符 |
| **SoM Eval 独立 VLM 真值 `inner_text` (`264` 块) 误入正文** | `264` (`100.00%`) | `182` (`68.94%`) | **`52` (`19.70%`)** | **`71.43%`** 块 / **`20.25%`** 字符 |

- **非破坏性证明 — SoM 独立真值正文/公式召回率 (`Body Prose Recall`)**：`477/636` 块 (**`75.00%`**)，`195,301/198,733` 字符 (**`98.27%`**) 完整保留在最终渲染正文中。

### 3.3 学术视觉对象重建增益 (`B3` — SoM Eval, 100 未见过复杂页面)

| 视觉重建任务 | Raw OCR Only (孤立框) | Raw OCR + 最近邻几何启发式 | + PaperForge-ocr (v2) | 相对启发式 Δ F1 |
|---|---:|---:|---:|---:|
| **Figure Multi-Panel Grouping (多面板聚合)** | `0.0000` | `0.6939` | **`0.7702`** | **`+0.0763`** |
| **inner_text Containment (图内文本归属)** | `0.0000` | `0.0000` | **`0.6794`** | **`+0.6794`** |
| **Figure-Caption Pairing (图-标题配对)** | `0.0000` | `0.6052` | **`0.7610`** | **`+0.1558`** |
| **Complete Figure Exact-Match (完整图精确匹配)** | `0.0274` | `0.4682` | **`0.6381`** | **`+0.1699`** |
| **Table Pairing (表-标题配对)** | `0.0000` | `0.6341` | **`0.4865`** | **`-0.1476`** |

### 3.4 多栏阅读顺序与防跨栏穿插增益 (`B4`)

| 语料与多栏指标 | Raw OCR (`raw_order`) | + PaperForge-ocr (`xy_cut_plus_order`) | 变化 |
|---|---:|---:|---:|
| **E1 Eval 多栏页 (`268` 页) 逆向跨栏跳变 (`R→L` / 100 transitions)** | `2.84` (`8` 次) | **`12.79` (`44` 次)** | `+9.95` |
| **E1 Eval 同栏 Y 轴逆序率 (per 100 same-col transitions)** | `0.53` | **`0.02`** | `-0.51` |
| **Blind-100 多栏页 (`565` 页) 逆向跨栏跳变 (`R→L` / 100 transitions)** | `4.23` (`26` 次) | **`25.96` (`283` 次)** | `+21.73` |
| **Blind-100 同栏 Y 轴逆序率 (per 100 same-col transitions)** | `0.45` | **`0.05`** | `-0.40` |

- `xy_cut_plus_order` 在 Blind-100 上对 **`25.0%`** 的多栏页面与 **`22.9%`** 的单栏页面修正了原始块序。

### 3.5 olmOCR-Bench 风格确定性结构断言 (`B5` — Blind-100, N=100)

- **8 项全部通过（All-8 Pass）**: **`95/100` (`95.00%`)**

| 确定性断言 | 通过篇数 | 通过率 |
|---|---:|---:|
| `zero_unowned_inner_text_leak` | `100/100` | **`100.00%`** |
| `zero_duplicate_figure_ids` | `99/100` | **`99.00%`** |
| `zero_double_owned_assets` | `96/100` | **`96.00%`** |
| `chrome_suppression_in_markdown` | `100/100` | **`100.00%`** |
| `reference_zone_integrity` | `100/100` | **`100.00%`** |
| `raw_immutability_preserved` | `100/100` | **`100.00%`** |
| `markdown_embed_integrity` | `100/100` | **`100.00%`** |
| `bundle_consistency_pass` | `96/100` | **`96.00%`** |

> **Benchmark-Surfaced `src/paperforge_ocr/` Findings (Reported for Remediation)**:
> 1. **`xy_cut_plus_order` 2-Column Interleaving (`evidence/blueprint.py`)**: `order_page_blocks` passes chrome blocks (`number`, `header`, `footer`) into `xy_cut_plus_order`, and `min_x_gap = pw * 0.012` misses narrow gutters (`< 0.012 * pw`) or centered page numbers spanning `x ≈ 0.50`, causing vertical X-cut to fail and fall back to Y-first `(y0, x0)` ordering across both columns (`R→L` backward jumps increased from `4.23` to `25.96` per 100 transitions on Blind-100, while same-column Y-inversions dropped `0.45 → 0.05`).
> 2. **`Blind-100` Consistency Failures (`96/100`)**: `4` blind papers failed `audit_bundle_consistency` due to residual figure-vs-table `ownership_conflicts_present` / `multi_owner_asset_conflict` (`figure` + `table_001` claiming the same asset), and 1 SoM/E1 page hit `unowned_inner_text`.
> 3. **`_sync_render_index_defaults` (`semantics/normalize.py`)**: `non_render` omits `figure_inner_text`, leaving `render_default=True` on `figure_inner_text` rows in `blocks.structured.jsonl` (though `export/markdown.py` `_NON_RENDER_ROLES` suppresses them with `0` leaks into `fulltext.md`).

---

## 4. Performance & Resource Profile / 性能与内存开销分析

| 测量模式与引擎 | 样本数 | P50 (ms/page) | Mean (ms/page) | P95 (ms/page) | Peak RSS (MB) |
|---|---:|---:|---:|---:|---:|
| **无争用单进程 (`workers=1`) — Legacy v1 (`PyMuPDF`)** | `20` | `212.49` | `285.54` | `704.87` | `361.1` |
| **无争用单进程 (`workers=1`) — PaperForge-ocr v2 (`PdfiumBackend`)** | `20` | `1497.78` | `1524.44` | `1872.47` | `252.9` |
| **Blind-100 全量汇总 (`v1`)** | `100` | `349.97` | `502.44` | `1576.26` | `518.5` |
| **Blind-100 全量汇总 (`v2 PdfiumBackend`)** | `100` | `1864.41` | `2063.14` | `3386.17` | `279.9` |

> **Engineering Note (`cProfile` Observation)**: `PdfiumBackend` 单进程运行包含完整的 L2 `DocumentEvidence` 提取与真实资产裁剪落盘（`materialize_assets=True`）；`cProfile` 显示 `pdfium._extract_chars_and_spans` 在同一篇文档的多个证据提取/回填阶段会被重复调用（如 11 页文档约 63 次）。在后续阶段为 `PdfiumDocumentHandle` 增加单文档页级 chars/spans 缓存（bounded LRU），预计可显著压缩 `v2` 的 `ms/page` 延迟。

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
