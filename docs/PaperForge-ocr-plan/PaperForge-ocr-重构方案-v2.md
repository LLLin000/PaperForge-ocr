# PaperForge-ocr

## 独立学术文档解析引擎 · 源码实证重构与剪枝执行方案（v2）

**目标仓库：** `LLLin000/PaperForge-ocr`  
**审计基线：** PaperForge `github-release` `HEAD` (`bd9bf94e`，在 v1 基线 `8755533` 上含 `#454` 提交)  
**文档定位：** 基于全量源码实证审计的架构定型、旧规则清零剪枝清单、分阶段实施路线与 Agent Swarm 分工执行手册  
**配套原稿：** [PaperForge-ocr-重构方案.md](./PaperForge-ocr-重构方案.md)（保留 v1 原稿用于对照）

> **核心结论先行**：v1 方案的顶层架构原则（5 层 IR、不可变 raw、`derive_document()` 单入口、Provider 能力解耦、剥离 Zotero/Obsidian 宿主）方向完全正确，但基于源码逐文件审计，我们在执行策略上必须做 **6 项根本性修正**——尤其是**禁止 1:1 搬运污染 ML 的旧启发式规则**，以及**以 Python-First 净室抽离取代 Day-1 全量 16-crate Rust 重写**。

---

## v1 → v2 核心战略纠偏摘要

| 维度 | v1 原方案 | v2 实证修正方案 | 源码依据与决策理由 |
|---|---|---|---|
| **1. 技术栈路线** | Day-1 启动 16-crate Rust 全量重写（含 JSON-RPC + PyO3） | **Python-First 净室抽离与净化**（可选 Rust CLI/Bundle 外壳后置） | 瓶颈在 OCR 服务/模型而非后处理（`ocr_blueprint` < 2ms、ONNX CPU 17.2ms/页、`ocr_pairing_solver` < 0.1ms/页）；ML 特征依赖 `PyMuPDF` `rawdict` + 纯 NumPy，双语重写必引入 Train/Serve 几何偏移。 |
| **2. 规则迁移策略** | Parity-First：“先 1:1 搬迁现有语义规则对齐，Wave 04+ 再拆” | **先剪枝 + 翻转 ML 优先级 + 指标驱动验收** | `ocr_document`/`ocr_bio`/`ocr_families`/`ocr_tail_settlement` 正在上游篡改特征并架空 ML（`seam1_role` 被关在 4 个窄切片里）。1:1 搬运等于把污染源焊死进新仓库。 |
| **3. ML 能力释放** | 仅保留 `ocr_arbiter` 现状并做 Rust 推理移植 | **前置 `ocr_blueprint` + 解除 `seam1_role` 4 切片限制 + 剔除 `ocr_bio` 抢跑** | `seam1_role` F1 达 `0.9611`、`asset_real_fig` F1 达 `0.9825`、`inner_text` F1 达 `0.8039`（vs 旧规则 `0.486`），当前因后置且受限于窄切片而被旧规则大量截胡。 |
| **4. 版面引擎裁决** | 将 `worker/layout/*` 误判为“保留只读规划与门控” | **实测否决 `worker/layout/*`，确立 `ocr_blueprint.xy_cut_plus_order`（125L）为唯一高速版面引擎** | 实测 `worker/layout/*`（1,507L）比 `xy_cut_plus_order`（`0.111 ms/pg`）慢 **13x–71x**、`assess_plan` HOLD 率高达 **69%**（80/116 页），且 `regions.py:73-74` 存在跨带跳漏活 Bug；仅回收 ~100–150L 容器原子分组与可选离线诊断思路。 |
| **5. 死代码与生产 Bug** | 未区分 V1/V2 死代码，直接映射进新目录树 | **直接剔除 ~14,500+ LOC 死代码/legacy/污染规则，顺手修复已定位 Bug** | `ocr_figures.py` 51.9%（~3,975L）、`ocr_tables.py` 55.9%（393L）、`ocr.py` ~1,525L 为死/legacy 代码，叠加 `worker/layout/*` 与旧规则共约 14,500+ LOC；同时修复 `FinalAccountingPass` 顺序错位与 `can_claim_group` 断链等生产 Bug。 |
| **6. 合规与 ML 闭环** | 假设 `ml/training` 可直接拆出，未解决 AGPL 与 CC 冲突 | **Apache-2.0 已锁定 + 纯 `pypdfium2` 实测替代 PyMuPDF + ML 训练资产 100% 找回** | 已确认采用 **Apache-2.0**；实测纯 `pypdfium2`（含 `pypdfium2.raw` C 绑定）可 100% 替代 `PyMuPDF`（且碾压 `pdfplumber` 25x–120x）；全部 ML 训练/SoM 标注/导出/评测脚本已从 `.gemini` scratch 找回。 |

---

## 01. 源码实证审计与 v1 方案纠偏

### 1.1 v1 方案与实际源码的事实核对表

下表逐项核对 v1 方案在 `github-release`（`HEAD = bd9bf94e`）中的真实状态：

| 审计项 | v1 方案描述 | 源码真实情况（已验证路径与行数） |
|---|---|---|
| **基线与文件规模** | 基线 `8755533`；8 核心文件 25,863 行；62 个 `worker/ocr*.py` | 当前 `HEAD` 为 `bd9bf94e`（多 1 个提交 `#454`，改动 `commands/ocr.py`、`probes/ocr.py`、`ocr_maintenance.py`、`ocr_versions.py`）。8 核心文件实际合计 `25,855` 行，规模判断基本一致。 |
| **双生产入口（§1.2）** | `ocr.py` 与 `ocr_rebuild.py` 分别编排完整派生流；rebuild 改写 raw | **属实**：`ocr_rebuild.py:381`（`_phase1_span_and_lines`）确实原地覆写 `canonical/blocks.raw.jsonl`。两者已共享 `pre_match_normalize`、`run_association_stage`、`post_match_normalize`、`commit_object_roles`、`extract_and_write_objects`、`render_fulltext_markdown`、`build_ocr_health`，但顶层编排与旁路逻辑仍各自为政。 |
| **Provider 耦合（§1.3）** | `OCRProvider` 存在但 `resolve_ocr_provider()` 仅支持 PaddleOCR | **属实且更彻底**：`providers/__init__.py:32-38` 仅接受 `"paddleocr"`/`"paddle"` 且**生产代码从未调用 `resolve_ocr_provider`**（仅在单测调用）；`ocr.py:3056-4138` 硬编码 PaddleOCR HTTP 轮询；`ocr_blocks.py:479-488` 直接调用 `parse_paddleocr_*`；`ocr_versions.py:16` 硬编码 `EXPECTED_OCR_PROVIDER = "PaddleOCR"`。 |
| **未接入生产的死模块（§5.1）** | 将 `ocr_layout`、`ocr_emit`、`ocr_figure_vnext_*`、`ocr_figures`、`ocr_tables` 直接映射为新模块 | **严重误判**：<br>• `paperforge/worker/ocr_layout.py` (109L)、`ocr_attach.py` (97L)、`ocr_orchestrator.py` (43L)、`ocr_emit.py` (57L) 文件头均明确声明 `# NOTE: This module is not used in the OCR production path`。<br>• `ocr_figure_vnext_{types,state,corpus}.py` 是 3 个仅 3 行的空壳 re-export 文件。 |
| **Legacy 历史包袱占比** | 仅笼统提及“淘汰非生产路径” | **量化实锤超过半数代码是死路径**：<br>• `ocr_figures.py` (7,663L)：`build_figure_inventory_legacy` (1,973L) 及其独家可达的 45 个函数共 3,712L + 14 个完全不可达函数 227L + 仅测试调用 `is_embedded_figure_text` 36L = **~3,975L（51.9%）死代码**。<br>• `ocr_tables.py` (703L)：`build_table_inventory_legacy` (385L) + 8L 辅助 = **393L（55.9%）死代码**。<br>• `ocr.py` (4,138L)：`L659–2184`（~1,525L）为旧 V1/V2 渲染与启发式，仅因 `L2268` 调用 `render_page_blocks()` 后**丢弃 Markdown 返回值**、只为落盘兼容 `images/blocks/*.jpg` 而苟活。 |
| **`worker/layout/*` 状态（§5.1）** | 称“保留只读规划与接受门控” | `paperforge/worker/layout/`（8 个文件，1,507L）**在生产路径中零调用**（仅被 6 个 `scripts/dev/*` 脚本与 `tests/test_layout_*.py` 调用）。经 6 篇真实论文/116 页实测：`build_layout_plan`（`1.443 ms/pg`）比生产已在用的 `ocr_blueprint.xy_cut_plus_order`（`0.111 ms/pg`）慢 **13.0x**，`assess_plan`（`7.881 ms/pg`）慢 **71x** 且 HOLD 率高达 **69.0%**（80/116 页），并在 `regions.py:73-74` 存在导致阅读序错乱的跨带跳漏 Bug → **决定不扶正，改以 `ocr_blueprint.xy_cut_plus_order` 为唯一主版面引擎**。 |
| **ML 栈与训练代码（§1.4 / §10.1）** | 称拆分 `ml/training`、`ml/export` 并移植 LightGBM/MLP/SVD；将 `ocr_pairing_solver.py` 归入 ML | **3 处事实偏差（训练资产已找回）**：<br>1. `github-release` 仓库中确实没有训练脚本与标注集，但全部训练/SoM 标注/导出/评测脚本（`export_ocr_arbiter_bundle.py`、`phase_e1_e2_benchmark.py`、`train_eval_student_ab.py`、`train_eval_hybrid_neuro_symbolic.py`、`sample_som_complex_pages.py`、`distill_som_teacher.py`、`phase_e1_split.json`、`som_distillation_split.json`、`som_teacher_labels.jsonl`、`audit_independent_holdout.py`、`frozen_100_blind_eval.py`）已 **100% 找回**于 `C:\Users\Lin\.gemini\antigravity-cli\brain\4bd8be28-f8a3-4958-8c63-af7939ad7820\scratch\`，底层 972 篇 OCR 语料位于 `D:\L\OB\Literature-hub-test-2.0.14\.paperforge\ocr\`。<br>2. `ocr_arbiter.py` 推理时**已经零 LightGBM / 零 sklearn / 零 PyTorch 依赖**，仅依赖 `onnxruntime`（`mobilenetv3_small_s16.onnx`, 1.14 MB）+ 纯 NumPy 执行 `ocr_arbiter_heads.npz`（636 KB）。<br>3. `ocr_pairing_solver.py`（403L）是纯标准库确定性组合优化（分支定界二分匹配 + 相关聚类），不是 ML。 |
| **Profiles 概念混淆（§5.1 vs §10.3）** | 将 `ocr_families`、`ocr_profiles` 映射为“文档画像” | `ocr_profiles.py`（414L）只是按 role 聚合字号/span 统计（产物 `role_span_profiles.json` 无生产消费者）；`ocr_families.py`（654L）是 `25px` 粗桶 + 尾注正则，**均非 §10.3 所指的学术期刊画像学习**。 |
| **§5 遗漏的关联模块** | 主要聚焦 `worker/ocr*.py` | 遗漏了 `paperforge/probes/ocr.py` (498L)、`services/ocr_page_cache_migration.py` (1,817L)、`services/pdf_grounding.py` (1,390L)、`services/pdf_vision.py` (206L)、`policies/ocr_readiness_v1.yaml` 及 `fulltext_reconciliation.py` (541L)。 |

### 1.2 审计新定位的生产级代码缺陷（重构时一并修复）

1. **Pass 执行顺序倒挂导致账本失效**（`paperforge/worker/ocr_figures.py:3960-4108`）：`plan_cross_page_completeness_matches`（L4048–4107）、`_recover_missing_figure_numbers_from_assets`（L4022）和 `_finalize_figure_identities`（L4108）均在 `FinalAccountingPass`（L3960）**之后**运行，导致跨页补全匹配的图表资产绕过 `OwnershipLedger`，也未更新 `state.completeness`。
2. **组级预留契约断链**（`paperforge/worker/ocr_figure_vnext_passes.py:506-647`）：`CrossPageReservationPass` 调用了 `ledger.reserve_group(...)`，但下游 `LegendBundlePass`、`GroupSequentialPass`、`ClassicSequentialPass` 从未检查 `ledger.can_claim_group(...)`，只查了 `owner_of_asset(...)`。
3. **Raw Schema 版本号漂移**：`ocr.py:2289` 向 `raw/raw_meta.json` 写入 `"ocr_raw_schema_version": "1.0.0"`，而 `ocr_versions.py:17` 在 `meta.json["raw_version"]` 校验 `EXPECTED_OCR_RAW_SCHEMA_VERSION = "2.0.0"`。
4. **跨层反向依赖与断链 Import**：
   - `ocr_roles.py:1619` 反向从渲染器 `ocr_render.py` 导入 `_disambiguate_heading_role`。
   - `figure_reconciliation.py:1580` 尝试导入已不存在的 `ocr_figures._collect_same_page_multicolumn_legend_pairs`（被 `except Exception: pass` 静默吞掉）。
5. **代码复制粘贴**：`_resource_page()` 在 7 个 `ocr_figure_vnext_*.py` 文件中各拷贝一遍；`_match_role()` 在 `ocr_figures.py:126` 与 `ocr_tables.py:28` 重复定义；`extract_pdf_lines_normalized` 在 `ocr_pdf_spans.py`（L141-190 vs L923-992）重复定义。

---

## 02. ML 模型与旧启发式规则的冲突/污染全景审计

### 2.1 现有 ML 引擎资产清单（`paperforge/worker/models/`）

仓库自带的 Hybrid ML Bundle（版本 `2026.12.01-v1`）包含 `mobilenetv3_small_s16.onnx`（1,137,523 B，CPU 中位推理 `17.2 ms/page`，16-entry LRU 缓存）与 `ocr_arbiter_heads.npz`（636,491 B，纯 NumPy 推理），共 6 个已训练模型头：

| 模型头 | 架构 | 评估指标（Manifest） | 特征输入 |
|---|---|---|---|
| `seam1_role` | 3 层 MLP（`84→64→32→6`，ReLU+softmax）+ 经验贝叶斯样式池化（`0.75*p + 0.25*cluster_prior`） | Macro-F1 **`0.9611`**（6 类：`body`, `heading`, `figure_caption`, `table_caption`, `reference`, `other`） | 52 维结构/几何/PDF 样式/`DocumentBlueprint` + 32 维 TF-IDF(1,2) SVD |
| `same_figure_vis/geom` | 150 树 LightGBM（flattened into NPZ） | Late-fusion F1 **`0.9503`** | 50 维成对几何/样式/Blueprint + RoIAlign(2×2) 20 维 PCA |
| `caption_match_vis/geom` | 150 树 LightGBM | F1 **`0.8297`**（多图 **`0.8898`**） | 同上 50 维成对特征 + 20 维 RoI PCA |
| `inner_text_vis/geom` | 150 树 LightGBM | F1 **`0.8039`**（对比 V3 规则仅 `0.486`） | 同上 50 维成对特征 + 20 维 RoI PCA |
| `asset_real_fig_vis/geom` | 90 树 LightGBM | Visual F1 **`0.9825`** | 15 维资产几何 + 16 维 RoI PCA |
| `asset_is_table_vis/geom` | 80 树 LightGBM | Visual F1 **`0.9353`** | 14 维表格几何（含 `PageVectorLayout` 三线表/横线）+ 16 维 RoI PCA |

### 2.2 现行 V3 管线实况：旧规则如何架空与污染 ML

```mermaid
flowchart TD
    A["Raw Blocks (PaddleOCR)"] --> B["ocr_roles.assign_block_role (1,823L 启发式打 seed_role)"]
    B --> C["pre_match_normalize: 首遍运行 6,178L ocr_document"]
    C --> D["ocr_blueprint.prepare_document (基于脏 seed_role/role_candidate 建图)"]
    D --> E["Figure Matching (Seam 2/3) + write_back_figure_roles"]
    E --> F["【抢跑劫持】ocr_bio: residual_author_bio_pass + prune_figure_inventory_after_bio"]
    F --> G["Table Matching + Seam 4 asset_real_fig (被 ocr_bio 提前删图)"]
    G --> H["post_match_normalize: 第二遍运行 ocr_document + 强制锁定 ocr_bio"]
    H --> I["rescue_roles_with_document_context (无 Zotero 锚点时 100% 触发)"]
    I --> J["ocr_tail_settlement (尾部正则补丁)"]
    J --> K["【被关进 4 切片笼子】ocr_arbiter.seam1_role MLP (仅处理 4 类窄切片)"]
    K --> L["ocr_render.py: 550L 越权重排 + 英文关键词覆写 heading/footnote"]

    style F fill:#ffe6e6,stroke:#cc0000
    style H fill:#ffe6e6,stroke:#cc0000
    style I fill:#ffe6e6,stroke:#cc0000
    style K fill:#fff3cd,stroke:#d39e00
    style L fill:#ffe6e6,stroke:#cc0000
```

### 2.3 四条 ML 污染链的深度实证

1. **上游特征污染链（`ocr_document` + `ocr_tail_settlement` → `DocumentBlueprint` → `seam1_role`）**  
   `ocr_post_match_normalize.py:177-217` 先跑完第二遍 `normalize_document_structure()`、强制锁死 `ocr_bio`、触发 `rescue_roles_with_document_context()`（**只要没有 Zotero `source_anchors` 就必触发，独立版将 100% 触发**）以及 `ocr_tail_settlement`，最后才调用 `arbiter.arbitrate_ambiguous_roles()`。此时 `DocumentBlueprint` 是用被旧规则改脏的 `live_rows["role"]` 重建的（`ocr_arbiter.py:1109`），导致 `body_font_size`、`cluster_role_priors`（直接参与 `0.75 * p_vec + 0.25 * prior` 池化）和 `decode_macro_zones` 全部受污染。

2. **`seam1_role` MLP 被关在 4 个窄切片笼子里（`ocr_arbiter.py:1318-1334`）**  
   Pass 1B **仅**对以下 4 类块运行 `seam1_role`：`unknown_structural`、含正文动词的 `figure_caption*`、存在冲突的 `reference_item`、`raw_label=="reference_content"` 的正文。凡是被 `ocr_roles`/`ocr_document`/`ocr_bio`/`ocr_families` “自信地判错”为 `frontmatter_noise`、`non_body_insert`、`structured_insert`、`backmatter_body`、`footnote`、`authors` 的文本块，**根本接触不到 0.9611 F1 的 ML 模型**。更糟的是，`ocr_structural_gate.resolve_verified_role`（`ocr_document.py:6076`）会把未验证的标题/摘要/参考文献降级成 `unknown_structural`，人为制造混乱让 Seam 1 善后。

3. **`ocr_bio.py`（593 LOC）逐行实证：高误伤率 + 抢跑截胡 Seam 4 ML**  
   - **像素硬编码**：`_is_portrait_like`（`L143-158`）写死 `width > 400 or height > 400` px；`residual_author_bio_pass`（`L341, 400`）写死 `max_distance = 80` px，完全脱离 PDF DPI 与页宽尺度。
   - **超宽泛正则误杀尾部正文**：`_bio_text_score`（`L7-121`）匹配 `focused on/in`、`works in/at/on`（+2 分）、`MD`/`PhD`（+2 分）、`Department/University/Hospital of`（+1 分），参考文献后只要 `score >= 3` 即被 `post_ref_bio_cleanup`（`L438-542`）标为 `author_bio` → `backmatter_body`，导致论文尾部的 **Ethics / IRB / Acknowledgements / Funding** 频繁误杀，并在 `ocr_post_match_normalize.py:186-192` 被加锁屏蔽 ML。
   - **抢跑删图**：`ocr_object_stage.py:77-81` 在 `build_table_inventory` 和 Seam 4 `score_assets_real_figure_batch`（`vis_f1 = 0.9825`）**之前**执行 `prune_figure_inventory_after_bio()`，直接删除 `ambiguous_figures`/`held_figures`/`unmatched_legends`。
   - **安全退场边界**：`ocr_arbiter.py:94-98` 内置了一个更严格的 5 行 `_RE_BIO` 作为已训练权重（`seam1_role` feature #41 与 `asset_real_fig` feature #11）的输入特征。**在重训模型前，保留 `ocr_arbiter.py` 内这 5 行冻结特征位，同时整文件删除 `ocr_bio.py`**。

4. **其他脆弱/重复启发式规则**  
   - **渲染期越权**：`ocr_render.py` 塞入 ~550L 排版/分栏/尾部重排（`L447-1054`），并在渲染期用英文词表（`_convert_footnotes_to_callouts`、`_is_bogus_heading`）和 `_disambiguate_heading_role` 覆写角色。
   - **领域/语料过拟合补丁**：`ocr_figures.py:1061-1140` `_is_formal_legend` 硬编码生物医学词表（`"osteogenic"`, `"chondrogenic"`, `"adipogenic"`）；`ocr_figure_domain.py:203-215` 存在针对单篇语料命名的 `"37-like"` 补丁与 AJR/Radiology 专属正则；`ocr_table_passes.py:456-495` 用 `<120 字符 / 100px` 抓取表注。
   - **假设 1200×1600px 的硬编码阈值**：遍布 `ocr_roles.py`（`80px`、`bw>30, bh>15`）与 `ocr_document.py`（`w>=400`、`margin=50`、`gap<100`）。
   - **5 本期刊玩具词库**：`ocr_reference_signals.py` 加载的 `nlm_journal_abbreviations.json` 仅含 5 本期刊（NEJM/Lancet/JBMR/BMJ/Nat Rev Rheumatol）。
   - **三套重复引擎**：页眉页脚带检测 3 套（`ocr_blueprint` / `ocr_banding` / `ocr_document`），版面分栏 3 套（`ocr_blueprint` / `worker/layout` / `ocr_document`），参考文献区划分 3 套（`ocr_blueprint.decode_macro_zones` / `ocr_document` / `ocr_structural_gate`）。

### 2.4 目标 v2 管线：ML-First + 确定性不变量护栏

```mermaid
flowchart TD
    R["1. Raw Observation (不可变 Provider 标准化块)"] --> E["2. PDF Evidence + Layer-0 Blueprint (ocr_pdf_spans + ocr_blueprint)"]
    E --> L["3. Fast Layout Engine (ocr_blueprint.xy_cut_plus_order 0.11ms/pg + 容器原子分组)"]
    L --> S1["4. ML Seam 1 Role Arbitration (解除 4 切片笼子，ML 主判 + Pass 1A 确定性护栏)"]
    S1 --> S2["5. Object Association (Figure 12-pass 清理版 + Table 5-pass + Seam 2/3/4 + Pairing Solver + OwnershipLedger)"]
    S2 --> WB["6. Post-Match Claim Reassertion & Seam 4 Writeback (ocr_object_stage + ocr_object_writeback)"]
    WB --> MAT["7. Transactional Materialization (ocr_objects: inner_text 扩框裁图 + Journal 原子落盘)"]
    MAT --> EXP["8. Pure Projection & Export (通用 Markdown + IR 级 Consistency Audit + 可选 Host Adapter)"]

    style S1 fill:#e6f4ea,stroke:#1e8e3e
    style L fill:#e6f4ea,stroke:#1e8e3e
    style S2 fill:#e8f0fe,stroke:#1a73e8
```

---

## 03. 全量源码逐文件迁移与淘汰清单（Source-to-Target Map）

### 表 3.1：`KEEP` — 核心不变量与高价值算法（直接迁入并规范化）

| 原文件（`paperforge/` 下） | ~LOC | 核心价值与保留依据 | 目标模块 |
|---|---:|---|---|
| `worker/ocr_arbiter.py` + `worker/models/*` | 1,470 | ONNX MobileNetV3 + 纯 NumPy GBDT/MLP 推理与特征提取；前置运行并解除 `seam1_role` 4 切片限制（暂时冻结 `_RE_BIO` 特征位） | `arbiter/` + `ml/` |
| `worker/ocr_blueprint.py` | 1,460 | 全库最干净模块：PDF 原生 TOC/xref 线索、`PageVectorLayout`、1D Viterbi 宏观分区、`xy_cut_plus_order`（`0.111 ms/pg`） | `evidence/blueprint` + `layout/` |
| `worker/ocr_pairing_solver.py` + `_state.py` + `_types.py` + `_framework.py` | 680 | 纯标准库分支定界二分匹配、相关聚类、编号守恒规划、`OwnershipLedger` | `association/pairing` |
| `worker/ocr_object_stage.py` + `worker/ocr_object_writeback.py` | 886 | V3 单次关联契约、所有权回写、Seam 4 `inner_text` 否决/救援（剥离 `ocr_bio` 调用） | `association/writeback` |
| `worker/ocr_pdf_spans.py` | 992 | 单遍 `rawdict` span 回填、矢量容器检测、5-gram 裁剪文本回填（去一处重复函数） | `evidence/pdf_spans` |
| `worker/ocr_figure_domain.py` + `ocr_figure_reader.py` | 829 | `FigureCorpus`、`FigureCandidateIndex`、`synthesize_reader_figures`（泛化 AJR/`37-like` 补丁） | `association/figures` |
| `worker/ocr_figure_vnext_{passes,accounting_pass,bundle_pass,composite_pass,locator_pass,sidecar_pass}.py` | 2,182 | 生产级 Figure Pass（去重 `_resource_page`，修复 `FinalAccountingPass` 顺序与 `can_claim_group`） | `association/figures/passes` |
| `worker/ocr_table_domain.py` | 177 | 不可变 `TableCorpus`、`TableCandidateIndex`、`assemble_table_inventory` | `association/tables` |
| `worker/ocr_math.py` + `ocr_decisions.py` + `ocr_errors.py` + `ocr_index.py` + `ocr_hash.py` + `ocr_quality.py` + `ocr_quality_feedback.py` | 965 | 纯公式定界符清理、决策日志 `decisions.jsonl`、错误分类、角色索引、质量门控与人类反馈 sidecar | `export/` / `quality/` / `runtime/` |
| `worker/ocr_health.py` | 636 | `build_ocr_health` 与分项状态（剥离末尾 L608–636 `collect_ocr_health_summary(vault)` 至 Host） | `quality/health` |

### 表 3.2：`SIMPLIFY / REWRITE` — 保留核心契约，砍除 50%–85% 冗余与耦合

| 原文件 | ~LOC | 保留内容 | 剔除 / 重写内容 | 目标模块 |
|---|---:|---|---|---|
| `worker/ocr_figures.py` | 7,663 | `build_figure_inventory_vnext`、`resolve_media_asset_conflicts`、`_finalize_figure_identities`、`_suppress_ghost_matched_figures` | **直接砍掉 3,975L（51.9%）** legacy 与不可达函数；移除 `axis_words` 等生物医学词表与英文动词过滤 | `association/figures/` |
| `worker/ocr_figure_vnext_{group_seq,classic_seq}_pass.py` | 828 | 组/序列兜底逻辑核心 | 简化 `safe_unique_previous_asset` 7 重魔数，消除与 `plan_cross_page_completeness_matches` 的重叠 | `association/figures/passes` |
| `worker/ocr_tables.py` + `ocr_table_passes.py` | 1,289 | 5 个 Table Pass + 二分匹配 + Arbiter 矢量/ML 表格救援 | **砍掉 393L（55.9%）** `build_table_inventory_legacy`；重写 `<120字 / 100px` 脆弱表注启发式 | `association/tables/` |
| `worker/ocr_roles.py` | 1,823 | Provider 原始标签映射 + `Figure/Table` 确定性前缀与参考文献标题识别（约 250L） | **砍掉 85%**：扉页正则丛林、`resolve_final_role`、反向 `ocr_render` 导入、死函数 `second_pass_cross_validate` | `semantics/seed_roles` |
| `worker/ocr_objects.py` | 1,627 | `PageRenderContext`、3 级裁图、`inner_text` 扩框、事务 staging + `.materialization-journal.json` | 剥离 `_finalize_cross_page_delivery` 的 `![[render/...]]` 检查与 `../../` 相对路径硬编码 | `materialization/` |
| `worker/ocr_render.py` | 2,221 | 标准 Markdown 块渲染与图表表内格式化（约 700–800L） | 抽走 ~550L 排版重排至 `layout/`；删除 `_convert_footnotes_to_callouts`、`_is_bogus_heading` 等角色覆写；Obsidian `![[...]]`/`[!NOTE]` 移入插件 | `export/markdown` + Host Adapter |
| `worker/ocr.py` + `ocr_rebuild.py` | 5,236 | `postprocess_ocr_result` 与 `_rebuild_one_paper` 合并为唯一 `derive_document()` | **砍掉 `ocr.py` 1,525L 旧 V1/V2 `render_page_blocks`**；消除 `ocr_rebuild.py:381` 改写 `blocks.raw.jsonl`；剥离 Vault/Zotero/Note 胶水 | `runtime/` + `cli/` |
| `providers/paddleocr.py` (+ `base.py`, `__init__.py`) | 342 | PaddleOCR 协议解析与异步客户端 | 拆分为能力声明 + 传输执行 + Schema 标准化，彻底解除 `OCRProvider` 对远程轮询的耦合 | `providers/paddleocr` |
| `worker/ocr_structural_gate.py` | 1,037 | `build_document_abstract_span` 与 `ACCEPT/HOLD` 门控契约（~300L） | **砍掉 70%**：删除把未验证块打成 `unknown_structural` 的 `resolve_verified_role` 及 Zotero 锚点耦合 | `semantics/gates` |
| `worker/ocr_pre_match_normalize.py` + `ocr_post_match_normalize.py` | 260 | 匹配前候补角色、匹配后 `_reassert_claimed_roles` 所有权重申 | 砍掉双遍 `ocr_document` 调用、`ocr_bio` 锁、以及 `rescue_roles_with_document_context` | `pipeline/normalize` |
| `worker/ocr_blocks.py` + `ocr_signatures.py` + `ocr_scores.py` + `ocr_versions.py` + `ocr_artifacts.py` + `ocr_metadata.py` | 2,172 | `_merge_adjacent_headings`、封面检测、几何匹配分、运行时指纹、标题/DOI 轻投影 | 剥离 PaddleOCR 直连、`25px` 粗桶、`score_structured_insert`、Zotero `resolve_metadata` 与 V2 vault 路径 | `ir/` / `providers/` / `storage/` |
| `render_audit.py` + `fulltext_reconciliation.py` + `services/pdf_grounding.py` + `ocr_diagnostics.py` | 3,104 | 一致性/引用完整性不变量、PDF 字符对齐定位核心、Provider 诊断 | 剥离 Obsidian `![[...]]` 正则爬取、PDF.js 标注格式及 `credentials.py`/`paperforge auth` 耦合 | `quality/` + `grounding/` + `cli/doctor` |

### 表 3.3：`DROP` — 死代码、V1/V2 Legacy 与 ML 污染规则（合计 ~14,500+ LOC，严禁迁入）

| 原文件 / 模块范围 | ~LOC | 丢弃原因 |
|---|---:|---|
| `worker/ocr_document.py`（除 `_split_merged_heading_blocks` 与可选 `_merge_box_content` 外约 90%） | ~5,500+ | 双遍启发式分区、硬编码像素侧栏/插槽聚类、`rescue_roles_with_document_context` 及死函数；被 `ocr_blueprint` + `seam1_role` 全面替代 |
| `worker/layout/*`（8 文件，仅回收 ~100–150L 思路） | ~1,350+ | 实测比 `xy_cut_plus_order` 慢 **13x–71x**（`assess_plan` 每页重算全篇 SHA-1）、69% 页面被误判 `HOLD`，且 `regions.py:73-74` 存在跨带跳漏活 Bug；仅回收容器内标题优先原子分组与可选离线几何冲突诊断 |
| `worker/ocr_bio.py` | 593 | 整文件删除：硬编码 400px/80px 阈值与超宽泛正则误杀尾部正文并抢跑 Seam 4 ML |
| `worker/ocr_families.py` + `worker/ocr_profiles.py` | 1,068 | `25px` 粗桶与无消费者 span 统计，已被 `ocr_blueprint` 彻底取代 |
| `worker/ocr_tail_settlement.py` | 237 | 为旧 `infer_zones` 擦屁股的尾部正则补丁 |
| `worker/ocr_banding.py` | 227 | 与 `ocr_blueprint` 重复页眉页脚及矢量线检测完全重叠 |
| `worker/ocr_reference_signals.py` + `nlm_journal_abbreviations.json` | 69 | 仅含 5 本期刊的玩具死代码 |
| `worker/ocr_layout.py` + `ocr_attach.py` + `ocr_orchestrator.py` + `ocr_emit.py` + 3 个 `ocr_figure_vnext_*.py` 3 行空壳 | 315 | 全部为明确标注“未在生产使用”的原型/空壳文件 |
| `ocr_figures.py` / `ocr_tables.py` / `ocr.py` 中的 V1/V2 Legacy 路径 | ~5,893 | 已废弃的历史实现与仅为兼容落盘 `images/blocks/*.jpg` 保留的死渲染 |

### 表 3.4：`LEAVE IN HOST` — 留在 PaperForge 宿主仓库的胶水与上层消费

| 原文件 | ~LOC | 归属理由 |
|---|---:|---|
| `pdf_resolver.py` | 281 | 100% Zotero `storage:` / `attachments:` / Windows junction / `[[wikilink]]` 定位逻辑 |
| `figure_reconciliation.py` | 1,728 | 深度绑定 `vault`、`lineage`、`Zotero`、`AppData/PaperForge/staging` 与用户 R/P 提案工作流 |
| `worker/ocr_maintenance.py` | 569 | 绑定 `asset_index`、`pdf_resolver` 与 Obsidian 维护面板中文 UI 状态行 |
| `worker/ocr_fulltext_state.py` | 114 | 保护用户手动编辑过的 Obsidian `fulltext.md` 免被覆盖 |
| `probes/ocr.py` | 498 | PaperForge UI 能力探测与凭据检查 |
| `services/ocr_page_cache_migration.py` | 1,817 | 清理历史 Vault `pages/*.png` 到 `.paperforge/trash` 的一次性迁移工具 |
| `services/pdf_vision.py` + `worker/ocr_evidence.py` | 255 | 面向 Host `annotations_service` 与 RAG 检索的薄封装 |

---

## 04. 目标架构与包结构设计（Python-First 清洁内核）

### 4.1 八条不可违反的架构原则

保留 v1 的 **A1–A7**，并新增 **A8** 以从制度上杜绝旧规则污染重演：

| ID | 原则 | 核心约束 |
|---|---|---|
| **A1** | 模型可替换 | 核心引擎不得依赖任何具体 OCR Provider 的传输协议或私有 JSON 字段 |
| **A2** | 原始观察不可变 | `raw/` 只写一次永不改写；PDF span 等补充写入独立 `evidence/` 层 |
| **A3** | 单一派生管线 | 首次解析、离线重建、局部修复必须共享唯一 `derive_document()` 入口 |
| **A4** | 候选、仲裁、决策分离 | 候选生成与证据评分不得提前覆写最终结构，所有决策记入 `decisions.jsonl` |
| **A5** | 渲染纯投影 | 导出器/渲染器严禁重排块顺序、严禁修改任何已提交的 `role` 或 `owner_id` |
| **A6** | 降级显式报告 | 任何 ML 降级（`hybrid → geom_only → rule_fallback`）或数据缺失必须写入 `health` |
| **A7** | 零宿主依赖 | `PaperForge-ocr` 严禁 import PaperForge、Zotero、Obsidian 或读取 Vault 路径 |
| **A8** | **ML-First 与禁止脆弱启发式越权（新增）** | **布局由几何层主导、角色由 ML 主判、确定性规则仅做高置信护栏（如 `Figure N` 编号/矢量表格框），禁止英文关键词/硬编码像素阈值反向覆盖 ML** |

### 4.2 语言与技术栈选型：为什么选择 Python-First（Rust 外壳后置）

| 评估维度 | Python-First 方案（v2 推荐） | Day-1 全量 16-crate Rust（v1 方案） |
|---|---|---|
| **真实性能瓶颈** | 远程 OCR API 占 90%+ 耗时；本地 `ocr_blueprint` < 2ms、ONNX CPU 17.2ms/页、`ocr_pairing_solver` < 0.1ms/页，Python 完全胜任 | 仅在百万页批量校验/重哈希时有感知，对单篇或常规库优势极微 |
| **ML 零偏移保证** | 推理与未来重训共享同一份纯 NumPy `extract_*_features` 特征代码，**Zero Train/Serve Skew** | 必须在 Rust 重写 52 维/50 维特征、TF-IDF/SVD 分词、RoIAlign，双语漂移极难排查 |
| **PDF 底层一致性** | 默认使用 **纯 `pypdfium2` + `pypdfium2.raw` C 绑定**（Apache-2.0/BSD-3-Clause），实测 `0.000 pt` 字号精度对齐与矢量提取反超 PyMuPDF（`15.29` vs `16.34 ms/pg`），且 `PyMuPDF` 保留为可选 extra | Rust 侧若用 `PDFium` 而训练用 Python，会因双语包装层差异产生难以排查的坐标/字体偏移 |
| **开源生态与贡献门槛** | `pip install paperforge-ocr`，天然贴合 MinerU / PaddleOCR / Docling / PyTorch 社区 | 16 个 Rust crate + JSON-RPC Python worker + PyO3，大幅劝退学术 OCR 贡献者 |
| **演进弹性** | 先把边界与 IR 跑通；后续若需要高并发守护进程或跨平台单文件 CLI，再将 `storage/bundle/hashing` 迁入 Rust | 第一天即承担最高交付风险与 13-Wave 长周期 |

### 4.3 五层强类型 IR 与四坐标空间契约

在 Python 中以 `@dataclass(frozen=True, slots=True)`（或 Pydantic v2 `frozen=True`）固化 5 层 IR 与坐标类型，并自动导出标准 JSON Schema（为将来跨语言/Rust 消费保留契约）：

1. **5 层数据流（禁止跨层原地突变）**：
   - `L1 Observation`：`RawDocument` / `RawPage` / `RawBlock`（不可变，记录 Provider 原始文本、标签、原始坐标、阅读序）。
   - `L2 Evidence`：`PdfSpanEvidence` / `VectorLayoutEvidence` / `DocumentBlueprint` / `VisualFeatureMapRef`（所有外部补充证据独立存放）。
   - `L3 Candidate`：`LayoutPlan`（区域/分栏/阅读顺序）+ `RoleCandidates`（ML 概率分布 + 确定性护栏信号）+ `AssociationProposals`（`ClaimProposal`）。
   - `L4 Decision`：`ResolvedBlock`（唯一不可变的最终 `role`、`zone`、`reading_order`、`owner_id`）+ `ResolvedFigure` / `ResolvedTable` + `DecisionRecord`（`decisions.jsonl`）+ `OwnershipLedger` 快照。
   - `L5 Projection`：`MarkdownExport`（纯渲染产物）、`ReaderFigureProjection`、`StructureTree`、`RoleIndex`、`HealthReport`、`V2CompatProjection`。
2. **4 类显式坐标空间（杜绝像素混用）**：
   - `ProviderSpace`（各 OCR 引擎原生坐标，入库即归一化）
   - `PdfUserSpace`（PDF 点坐标 `pt`，与页码/旋转绑定）
   - `PageNormalizedSpace`（`[0.0, 1.0]` 相对页宽高坐标，**所有布局与几何特征统一使用此空间**，彻底消灭 1200×1600px 硬编码假设）
   - `RasterSpace`（仅在 `PageRenderContext` 裁图与 RoIAlign 采样时按实际 DPI 显式转换）

### 4.4 目标仓库目录结构

```text
PaperForge-ocr/
├── pyproject.toml                  # Apache-2.0
├── src/paperforge_ocr/
│   ├── ir/                         # 5 层冻结 IR、4 坐标空间、JSON Schema 导出
│   ├── pdf/                        # PdfBackend 协议 + 默认 PdfiumBackend (pypdfium2) + 可选 pymupdf extra
│   ├── providers/                  # ProviderCapabilities + Sync/Async/PreParsed 协议
│   │   ├── base.py
│   │   ├── paddleocr.py            # P0 迁移
│   │   ├── mineru.py               # 第二模型验证（Phase 5）
│   │   └── preparsed.py            # 直接导入已有 raw payload
│   ├── evidence/                   # ocr_pdf_spans + ocr_blueprint (原生Hint/矢量/Viterbi)
│   ├── layout/                     # xy_cut_plus_order (0.11ms/pg) + 容器原子分组 + box_merge (弃用旧 worker/layout/*)
│   ├── semantics/                  # 精简版 seed_roles + 摘要/门控契约 (无 ocr_bio/families)
│   ├── arbiter/                    # ocr_arbiter (ONNX + NumPy) + models/ (manifest + weights)
│   ├── association/                # 图表/公式/表格领域 + pairing_solver + vnext passes + writeback
│   ├── materialization/            # PageRenderContext + inner_text 扩框裁图 + 事务落盘
│   ├── export/                     # 纯 Markdown 导出器 + structure_tree + role_index
│   ├── quality/                    # health + readiness gate + IR 级 consistency audit + feedback
│   ├── storage/                    # Document Bundle 原子发布与阶段指纹缓存
│   ├── runtime/                    # 唯一 derive_document() 管线 + 任务状态机 + 错误分类
│   └── cli/                        # `paperforge-ocr` CLI (parse / rebuild / doctor / inspect / eval)
├── ml/                             # 从 .gemini scratch 找回并参数化的训练/SoM标注/评测/bundle导出脚本
├── benchmarks/                     # AB 评测基准与延迟/内存回归脚本
├── tests/                          # 单元测试、契约测试、金标准与 OA 论文集成测试
└── docs/
    ├── architecture.md
    ├── ir-schema.md
    └── host-integration.md
```

### 4.5 真正可插拔的 Provider 协议

将原耦合在 `OCRProvider` 中的“远程轮询”剥离，拆为两层：
- **能力声明（`ProviderCapabilities`）**：声明 `execution_mode`（`SYNC_LOCAL` / `ASYNC_REMOTE` / `PREPARSED_IMPORT`）、`coordinate_space`、`supports_tables`、`supports_formulas`、`supports_reading_order`、`max_batch_pages`。
- **标准化契约（`normalize_to_raw_observation()`）**：任何 Provider 只负责产出标准的 `RawDocument`（`L1 Observation`），下游 `evidence/`、`layout/`、`arbiter/`、`association/` 全程只认 `L1–L4 IR`，彻底移除 `ocr_blocks.py` 与 `ocr_versions.py` 中的 PaddleOCR 硬编码。

### 4.6 统一运行时与事务性 `Document Bundle`

- **唯一派生入口 `derive_document(bundle, pdf_path, options)`**：首次解析跑完 `Provider → L1 Raw` 后即落盘并锁定 `raw/`；无论是首次解析、离线重建还是局部参数调优，均调用同一 `derive_document()`。
- **阶段级指纹缓存与原子发布**：按 `raw_hash + pdf_fingerprint + engine_config_hash + model_manifest_hash` 计算阶段缓存；先写入 `.staging/` 并记录 `.journal.json`，全部校验通过后原子切换 `current` 指针并生成 `bundle.manifest.json`。

### 4.7 PDF 后端实证选型：纯 `pypdfium2`（Apache-2.0）全面替代 `PyMuPDF`

我们在当前环境（Python 3.14.0、`pymupdf 1.28.0`、`pypdfium2 5.3.0`、`pdfplumber 0.11.9`）下，使用 **6 篇 PDF / 38 页 / 135,160 字符**（`tests/fixtures/papers/paper_{a,b,c}.pdf` + Zotero 库中 3 篇真实多页学术论文 `Imler 2024` 8p、`Collarile 2018` 7p、`He 2024` 20p）完成了全能力端到端实测：

| 操作维度 | `PyMuPDF` (AGPL) | `pypdfium2` + raw C (Apache/BSD) | `pdfplumber` (MIT) | 速度比 (`p2 / fitz`) | 精度与能力对齐结果 |
|---|---:|---:|---:|---:|---|
| **150 DPI RGB 光栅化**（38 页） | `36.10 ms/pg` | **`52.44 ms/pg`** | N/A | 1.45x | `FPDFBitmap_BGR` + `rev_byteorder=True` 像素对齐 |
| **200 DPI RGB 光栅化**（38 页） | `81.10 ms/pg` | **`97.62 ms/pg`** | N/A | 1.20x | 4x 局部裁剪像素尺寸 100% 一致（800×800 px） |
| **384×512 MobileNetV3**（38 页） | `35.77 ms/pg` | **`64.36 ms/pg`** | N/A | 1.80x | 直接 RGB24 + PIL 缩放 |
| **文本/字符框/字号/粗斜体**（38 页） | `28.63 ms/pg` | **`73.94 ms/pg`** | `1,835.17 ms/pg`（**慢 64.1x**） | 2.58x（快于 pdfplumber **24.8x**） | **0.000 pt** 中位/最大字号误差；**38/38** 页斜体与粗体描述位完全一致 |
| **矢量线框/三线表横线**（38 页） | `16.34 ms/pg` | **`15.29 ms/pg`** | `1,832.89 ms/pg`（**慢 120x**） | **0.94x（反超 PyMuPDF！）** | **38/38** `table_band_count` 与 `header_rule` 一致（`\|Δh_rules\| = 1`） |
| **TOC / Named Dests / Boxes**（6 篇） | `18.46 ms/doc` | **`71.29 ms/doc`** | `pypdf`: `58.71 ms/doc` | 3.86x | TOC `15/18/32`、Named Dests `111/75/168` 数量完全一致 |

**工程裁决与 3 条硬性实现规范**：
1. **默认后端定死为 `PdfiumBackend`（`pypdfium2 >= 5.0`），严禁在热路径引入 `pdfplumber` / `pdfminer.six`**（后者 `~1.83 s/page` 慢 25–120 倍）；`PyMuPDF` 仅作可选 extra 插件。
2. **TeX 字号矩阵缩放修正（必须）**：TeX 排版 PDF 常设 `/F1 1 Tf` 并将真实字号写在变换矩阵中（`11 0 0 11 Tm`），直接调用 `FPDFText_GetFontSize` 会返回 `1.0 pt`（平均误差 5.59 pt）。必须乘以 `FPDFText_GetMatrix` 的 `hypot(mat.c, mat.d)`，可将误差降至 **`0.000 pt`**。
3. **`FPDFText_GetTextObject` 指针缓存 + 单次打开复用（必须）**：按 `FPDF_PAGEOBJECT` 指针缓存 `(font_name, flags, weight, fill_color, scaled_size)` 可减少 ~6 倍 ctypes 调用；遍历 `FPDF_PAGEOBJ_FORM` 子对象提取矢量表线，并在单个 `PdfDocument` 句柄内完成 Blueprint / Vectors / Spans / Raster 全流程（总耗时仅 ~`0.12–0.16 s/page`）。

---

## 05. PaperForge 宿主边界与双向契约

```mermaid
flowchart LR
    subgraph Host["PaperForge Host (Zotero / Obsidian / SQLite)"]
        Z["pdf_resolver.py (Zotero/BBT/wikilink)"]
        C["credentials.py & vault config"]
        S["sync.py / maintenance / figure_reconciliation"]
        D["ocr_fulltext_state.py (用户手改防覆盖)"]
        V2["V2 Compatibility Exporter (投影兼容旧路径)"]
    end

    subgraph Engine["PaperForge-ocr (独立引擎，零宿主依赖)"]
        CLI["paperforge-ocr SDK / CLI"]
        PIPE["derive_document() -> DocumentBundle"]
    end

    Z -- "resolved_pdf_path + metadata_hint" --> CLI
    C -- "provider_config / token" --> CLI
    CLI --> PIPE
    PIPE -- "DocumentBundle (IR / Assets / Health)" --> V2
    V2 -- "fulltext.md (![[...]]) / result-hash.txt / inventory" --> S
    D -. "保护用户笔记" .-> V2
```

- **入参契约（Host → `PaperForge-ocr`）**：只允许传入 `pdf_path: Path`（或 `raw_payload`）、`metadata_hint`（可选标题/DOI/作者提示，仅作轻投影，不绑定 Zotero key）、`provider_config`、`engine_options`。
- **出参契约（`PaperForge-ocr` → Host）**：输出自包含的 `DocumentBundle`（结构化 JSONL/JSON、裁图资产、通用 Markdown、质量指标、`decisions.jsonl`）。
- **Host 收缩策略**：在 PaperForge 宿主侧新增 `paperforge/integrations/pfocr/`，通过薄适配层把 `DocumentBundle` 投影为现有 Obsidian 插件与 RAG 消费的旧路径（`render/fulltext.md` 含 `![[render/figures/...]]`、`index/result-hash.txt`、`structure/*`），实现**引擎独立演进、上层零停机切换**。

---

## 06. 测试基线、指标驱动验收与开源合规门禁

### 6.1 现有测试与语料资产盘点

- **测试套件与 Phase 0 实跑基线**（`D:\programs\Python\python.exe` 3.14.0, `pytest 9.0.2`）：共 **147 个** OCR/Layout/Figure/Table/Grounding 测试文件。已实测核心基线：
  - 核心链路（`test_ocr_pipeline_v3.py` + `test_ocr_arbiter.py` + `test_e2e_ocr_pipeline.py` + `test_ocr_object_writeback.py` + `test_ocr_initial_fulltext_writeback.py`）：**58 passed, 0 failed, 0 skipped (39.08s)**。
  - 离线期望校验（`test_ocr_trace_vs_expectations.py`）：**4 passed, 0 failed (0.80s)**（81/81 断言全过）。
- **真实论文 Fixtures 与外部全量语料**：
  - `tests/fixtures/ocr_real_papers/`：**67 篇论文目录**（含 `block_trace.csv` + `regenerate_traces.py`）、**6 份完整原始 payload**（`37LK5T97`, `5MAW65YD`, `8CCATQE3`, `DWQQK2YB`, `PJBMGVTF`, `VAMSAZMG`）、**7 份人工 `expectations.json`**。
  - `tests/fixtures/ocr_vnext_real_papers/`：6 份覆盖 9 类复杂图表的 `blocks.structured.jsonl` 快照。
  - `tests/fixtures/figure_quality/`（`dev.json`、`regression.json`、`smoke.json`、`manual_findings.jsonl`）、`object_lifecycle_goldens.json`、`ocr_reading_order/`、`papers/paper_{a,b,c}.pdf`。
  - **本地外部全量评测语料**：`D:\L\OB\Literature-hub-test-2.0.14\.paperforge\ocr\`（**972 篇论文目录**）+ `D:\L\Med\Research\99_System\Zotero\storage\`（对应 PDF 源文件）。
- **关键评测与对拍脚本（`scripts/dev/`）**：`ocr_two_entry_parity.py`（双入口一致性）、`ocr_rebuild_paper.py`、`corpus_v3_diff_full.py`、`figure_quality_eval.py`、`table_structure_audit.py`。

### 6.2 指标驱动验收协议（拒绝“盲目复刻旧 Bug”）

剪除旧规则后，输出必然与旧系统存在差异。我们**不以“字节级 100% 复刻旧输出”为验收标准**，而采用以下硬性 AB 门禁：

1. **分类与结构准确率门禁**：在 `7 份 expectations.json` + `67 篇 block_trace.csv` + `figure_quality` 评测集上，v2 管线的 `seam1_role` Macro-F1、Figure/Table 召回率与精确率、`inner_text` 归属准确率 **不得低于 v1 基线，且 `ocr_bio` 误杀 case 必须显式清零（Intentional Delta 逐条归档）**。
2. **结构不变量门禁**：`OwnershipLedger` 冲突数为 0、所有 `inner_text` 已扩框合入图片而非残留在正文、`render_audit` 一致性错误数为 0、`ocr_two_entry_parity`（首跑 vs 重建）差异率为 0。
3. **性能门禁**：纯后处理 P50/P95 延迟与峰值 RSS 不劣于原 Python V3 基线。

### 6.3 四个合规与资产硬阻塞项及解决路径

| 阻塞项 | 现状风险 | 解决路径 |
|---|---|---|
| **1. ML 训练/导出代码（已找回解锁）** | 仅 `github-release` 缺失 | **已从 `.gemini` scratch 100% 找回**（`4bd8be28-f8a3-4958-8c63-af7939ad7820\scratch\` 含 `export_ocr_arbiter_bundle.py`、SoM 蒸馏标注及 80 篇/300 页 split）。Phase 0–4 先冻结复用现成 `onnx + npz`；Phase 5 将硬编码路径参数化迁入 `ml/`，在去污染特征上重训并移除 `_RE_BIO`。 |
| **2. 主仓库协议（已锁定 Apache-2.0）** | `pyproject.toml:11` 原为 `CC-BY-NC-SA-4.0` | Phase 0 创建私有开发库；已锁定公开协议为 **Apache-2.0**，Phase 6 公开前完成作者声明与协议切换。 |
| **3. PDF 后端 AGPL 隔离（已实测解锁）** | 原 `fitz` 为 `AGPL-3.0` | **已实测确认纯 `pypdfium2`（`PdfiumBackend`，Apache-2.0/BSD-3-Clause）可 100% 替代 `PyMuPDF`**，无需 `pdfplumber`；`PyMuPDF` 仅作可选 extra。 |
| **4. 公开测试集版权卫生** | `tests/fixtures/ocr_real_papers/` 含真实订阅期刊论文全文与 payload | 公开仓库仅保留**开源许可（CC-BY）OA 论文**与合成测试样本；原 67 篇 + 972 篇本地语料留在本地/私有测试仓库作为夜间回归集。 |

---

## 07. 分阶段实施路线（Phase 0 – Phase 6）

| 阶段 | 核心目标 | 关键交付与剪枝动作 | 硬性退出门禁（Exit Gate） |
|---|---|---|---|
| **Phase 0**<br>建仓与基线冻结 | 初始化 Git 仓库、落盘基线指标、纳入找回的 ML 资产 | • 在 `D:\L\AI\PaperForge-ocr` 初始化 Git + `pyproject.toml` (Apache-2.0) + CI<br>• 将 `.gemini` scratch 中找回的 ML 训练/SoM 脚本参数化纳入 `ml/`<br>• 固化 Phase 0 基线指标快照（58+4 tests 已通） | 基线指标 JSON 落盘可复现；仓库骨架与 CI 就绪 |
| **Phase 1**<br>IR + Pdfium + Provider 协议 | 冻结 5 层 IR 与 4 坐标空间；落地纯 `PdfiumBackend` 与 `OCRProvider` | • 实现 `ir/` 冻结数据类与 Schema 导出<br>• 实现 `pdf/pdfium.py`（含 TeX 矩阵字号缩放 + `TextObject` 缓存 + Form 递归）并迁入 `ocr_pdf_spans` / `ocr_blueprint`<br>• 实现 `ProviderCapabilities` + `paddleocr` + `preparsed` 适配器 | `PdfiumBackend` 与 `PyMuPDF` 字号/矢量/TOC 对齐全绿；IR 零可变 `dict` 透传 |
| **Phase 2**<br>ML-First 语义与版面引擎 | **核心剪枝阶段**：以 `xy_cut_plus_order` 为主排版，释放 `seam1_role`，清零污染规则 | • 基于 `xy_cut_plus_order`（0.111ms/pg）+ 容器原子分组建干净 `layout/`（**不迁入旧 `worker/layout/*`**）<br>• 精简 `ocr_roles.py`（砍 85%）、`ocr_structural_gate.py`（砍 70%）<br>• 前置 `ocr_blueprint` 并解除 `seam1_role` 4 切片笼子<br>• **整块剔除** `ocr_bio.py`、`ocr_families.py`、`ocr_profiles.py`、`ocr_tail_settlement.py`、`ocr_banding.py`、90% `ocr_document.py` | **AB 指标门禁**：在 67 篇/7 份 expectations 上，F1 不降反升，且原有 `author_bio` 误杀 case 清零 |
| **Phase 3**<br>图表对象、所有权与物化 | 迁入 V3 图表/表格配对与裁图核心，修复已知生产 Bug | • 迁入 `pairing_solver`、`object_stage`、`object_writeback`、`vnext` passes（砍掉 `ocr_figures`/`ocr_tables` 50%+ legacy 代码）<br>• 修复 `FinalAccountingPass` 顺序错位与 `can_claim_group` 断链<br>• 迁入 `ocr_objects.py` 并切换至 `PdfiumBackend` 裁图，剥离 Obsidian 路径硬编码 | `figure_quality`、`object_lifecycle_goldens`、`ocr_vnext_real_papers` 全绿；账本冲突数为 0 |
| **Phase 4**<br>纯导出器、质量审计与统一运行时 | 合一双入口为 `derive_document()`，纯化渲染与审计 | • 剥离 `ocr_render.py` 550L 重排与角色覆写，实现纯 Markdown 导出器<br>• 基于 IR 重写 `render_audit` 与 `fulltext_reconciliation` 核心<br>• 实现事务性 `DocumentBundle`、阶段缓存与 `paperforge-ocr` CLI | `ocr_two_entry_parity` 差异为 0；连续两次运行产物字节级确定性一致 |
| **Phase 5**<br>第二模型验证、ML 重训与 Shadow | 验证真正模型无关性，重训去污染 ML，在宿主侧灰度对拍 | • 接入第二个 OCR 后端（如 `mineru`）验证 `ProviderCapabilities`<br>• 运行找回的 `ml/` 脚本在去污染特征上重训 `seam1_role`（彻底移除 `_RE_BIO`）<br>• 在 PaperForge 宿主侧通过 `V2 Compatibility Exporter` 做 Shadow 全库对拍（972 篇本地语料） | 双后端走通同一 `derive_document()`；Shadow 对拍质量全面持平或超越旧引擎 |
| **Phase 6**<br>宿主收缩与开源发布 | 切换 PaperForge 上游依赖，完成合规终审与公开发布 | • 宿主删除原 `worker/ocr*.py` 冗余实现，保留 `integrations/pfocr/`<br>• 替换为 CC-BY OA 公开测试集，切换目标开源协议（Apache-2.0） | CI 在全新环境零私有路径通过；公开发布 `v0.1.0` |

---

## 08. 具体分工与 Agent Swarm 执行编排方案

### 8.1 协作铁律（防冲突与防返工）

1. **IR 契约未冻结，下游不许开工**：Phase 1 的 `ir/` 未经 `verifier` 验收通过前，`layout-ml`、`objects-mat`、`runtime-export` 严禁自建临时数据结构。
2. **目录写入权严格互斥**：同一时间每个目录只有一个 Owner Agent 可写，杜绝两个 Agent 同时改同一个文件。
3. **`verifier` 独立一票否决**：`verifier` 只读不写业务代码，专职跑单测、AB 指标对拍、越权检查（如检查 `ocr_render` 是否出现角色突变、是否引入宿主 import）。
4. **严禁静默重刷 Golden**：任何金标准或期望值差异必须以 `Intentional Delta` 报告形式列出前后对比与原因，经确认后才可更新。

### 8.2 6+1 Agent 角色分工与独占写入边界

| Agent 角色 | 推荐模型 | 核心职责 | 独占写入目录（仅限此范围） | 严禁触碰 |
|---|---|---|---|---|
| **`coordinator`** | 当前主模型 | 拆解工单、冻结跨模块契约、裁决 Intentional Delta、维护全局节奏 | 仅计划/协调，不直接写业务代码 | 任何 `src/` 业务文件 |
| **`core-ir-pdf`** | Hydrogen (High) | 5 层 IR 与 4 坐标空间、纯 `PdfiumBackend`（含 3 项 C-API 优化）、PDF span / `ocr_blueprint`、`ProviderCapabilities` 与 `paddleocr`/`preparsed` 适配器 | `src/paperforge_ocr/ir/`<br>`src/paperforge_ocr/pdf/`<br>`src/paperforge_ocr/evidence/`<br>`src/paperforge_ocr/providers/` | `association/`、`export/`、`PaperForge` 宿主 |
| **`layout-ml`** | Hydrogen (High) | 基于 `xy_cut_plus_order` 构建高速 `layout/`（弃用旧 `worker/layout/*`）、精简 `seed_roles`/`gates`、前置 `ocr_arbiter` 与解除 4 切片笼子、迁入并参数化 `ml/` 重训 | `src/paperforge_ocr/layout/`<br>`src/paperforge_ocr/semantics/`<br>`src/paperforge_ocr/arbiter/`<br>`ml/` | `ir/`、`providers/`、`materialization/` |
| **`objects-mat`** | Hydrogen (High) | 迁入并瘦身图表/表格配对、`pairing_solver`、`object_stage`、`writeback`、`ocr_objects` 裁图与事务日志；修 2 个已知 Bug | `src/paperforge_ocr/association/`<br>`src/paperforge_ocr/materialization/` | `semantics/`、`export/`、`runtime/` |
| **`runtime-export`** | Hydrogen (High) | 统一 `derive_document()`、`DocumentBundle` 事务存储、纯 Markdown 导出器、IR 级 `quality/health/audit`、`cli` | `src/paperforge_ocr/runtime/`<br>`src/paperforge_ocr/storage/`<br>`src/paperforge_ocr/export/`<br>`src/paperforge_ocr/quality/`<br>`src/paperforge_ocr/cli/` | `arbiter/`、`association/` |
| **`host-compat`** | Hydrogen (High) | 仅在 PaperForge 宿主侧开发 `integrations/pfocr/`、V2 兼容投影器、Shadow 对拍脚本与宿主清理 | `PaperForge/paperforge/integrations/pfocr/`<br>`PaperForge/scripts/dev/` | `PaperForge-ocr/src/` 核心引擎 |
| **`verifier`** | Hydrogen (High) | 独立跑测试与 67 篇 AB 指标基准、检查 A1–A8 架构红线（零宿主 import、零渲染期突变）、生成验收报告 | `tests/`（仅测试/基准）<br>`benchmarks/` | 任何 `src/` 生产代码 |

### 8.3 各 Phase 并行拓扑与交接关系

```mermaid
flowchart LR
    P0["Phase 0: coordinator + verifier 冻结基线与合规清单"] --> P1["Phase 1: core-ir-pdf 冻结 5层IR + Evidence + Provider"]
    P1 --> P2["Phase 2 (并行 track A): layout-ml 高速layout + 释放ML + 剪枝旧规则"]
    P1 --> P3["Phase 3 (并行 track B): objects-mat 迁入配对/写回/裁图 + 修Bug"]
    P2 --> P4["Phase 4: runtime-export 合一 derive_document + 纯导出 + CLI"]
    P3 --> P4
    P4 --> P5["Phase 5 (并行): host-compat Shadow对拍 & layout-ml ML重训 & core-ir-pdf 第二后端"]
    P5 --> P6["Phase 6: host-compat 宿主收缩 & verifier 合规终审发布"]

    P2 -. "A/B 指标门禁" .-> V["verifier 独立验收"]
    P3 -. "账本/物化门禁" .-> V
    P4 -. "双入口Parity门禁" .-> V
```

> **关键并行点**：一旦 Phase 1 的 `ir/` + `evidence/` 契约由 `verifier` 验收冻结，**Phase 2（`layout-ml`）与 Phase 3（`objects-mat`）可以完全并行推进**，互不阻塞、互不冲突目录。

### 8.4 Phase 0 & Phase 1 首波可执行工单包（决策已锁定，可直接派发）

- **工单 W0-1（`coordinator`）**：在 `D:\L\AI\PaperForge-ocr` 初始化 Git 仓库、`pyproject.toml`（Apache-2.0，依赖 `pypdfium2>=5.0`、`onnxruntime`、`numpy`、`pillow`）与 CI（`pytest`/`ruff`），并写入 Phase 0 基线指标快照（已实测 58+4 tests 全过）。
- **工单 W0-2（`layout-ml`）**：将 `C:\Users\Lin\.gemini\antigravity-cli\brain\4bd8be28-f8a3-4958-8c63-af7939ad7820\scratch\` 中找回的 ML 训练/SoM 标注/bundle 导出脚本参数化迁入 `ml/`（去硬编码路径）。
- **工单 W1-1（`core-ir-pdf`）**：编写 `src/paperforge_ocr/ir/`（5 层冻结 dataclass + 4 坐标空间类型 + JSON Schema 导出），提交给 `verifier` 冻结评审。
- **工单 W1-2（`core-ir-pdf`，W1-1 冻结后启动）**：实现 `src/paperforge_ocr/pdf/pdfium.py`（含 TeX 矩阵字号缩放 + `TextObject` 缓存 + Form 递归）并迁入 `ocr_pdf_spans.py`（去重）+ `ocr_blueprint.py` 至 `evidence/`；实现 `providers/base.py` + `paddleocr.py` + `preparsed.py`。
- **工单 W1-3（`verifier`）**：编写 IR 契约测试、`PdfiumBackend` vs `PyMuPDF` 对齐回归测试，以及 `preparsed` 回放现有 6 份完整 `ocr_payload.json` 的集成测试，验收通过后宣布解锁 Phase 2 & Phase 3 并行开工。

### 8.5 已拍板架构决策记录（ADR-01 ~ ADR-05，全部锁定）

- [x] **ADR-01 技术栈路线（已锁定）**：采用 **Python-First 净室抽离**（可选 Rust 外壳后置），不启动 Day-1 16-crate Rust 重写。
- [x] **ADR-02 剪枝与验收策略（已锁定）**：直接剔除 `ocr_bio`、`ocr_families`、`ocr_profiles`、`ocr_tail_settlement`、90% `ocr_document` 及全部 V1/V2 死代码，以 **AB 指标对比 + 架构不变量** 代替字节级复刻旧输出。
- [x] **ADR-03 ML 训练资产（已锁定）**：全部训练/SoM 标注/评测/`export_ocr_arbiter_bundle.py` 已从 `.gemini` scratch 找回，Phase 0 纳入 `ml/`，Phase 5 在去污染特征上重训。
- [x] **ADR-04 开源协议与 PDF 后端（已锁定）**：公开协议采用 **Apache-2.0**；实测确认默认使用 **纯 `pypdfium2`（`PdfiumBackend`）** 全面替代 AGPL `PyMuPDF`（比 `pdfplumber` 快 25x–120x，且字号/矢量/TOC 完全对齐）。
- [x] **ADR-05 版面引擎裁决（已锁定）**：经 116 页实测，`worker/layout/*` 慢 13x–71x、69% HOLD 率且含活 Bug（`regions.py:73-74`），**决定不扶正**；确立 `ocr_blueprint.xy_cut_plus_order`（`0.111 ms/pg`）为唯一高速主版面引擎。

> 当前 `D:\L\AI\PaperForge-ocr` 仅包含 `docs/` 目录（尚未 `git init`），随时可执行 Phase 0 初始化。
