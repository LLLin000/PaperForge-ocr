# PaperForge-ocr

## 独立学术文档解析引擎 · 完整重构方案

**目标仓库：** `LLLin000/PaperForge-ocr`  
**审计基线：** PaperForge `master`，[875553379bde5936f4420c9cc2414256fa891333](https://github.com/LLLin000/PaperForge/commit/875553379bde5936f4420c9cc2414256fa891333)  
**文档性质：** 架构审计、技术设计与渐进式迁移执行计划

本次重构的目标不是简单拆仓，也不是将 Python 代码逐行翻译成 Rust，而是建立一套能够独立维护、独立发布、独立训练和优化、支持任意 OCR 后端的学术文档解析基础设施。PaperForge-ocr 将成为 PaperForge 的上游依赖，而不是 PaperForge 的一个附属插件。

> 阅读说明：本方案保留此前讨论的 19 章及全部主要架构示意图。图中展示的是设计目标或仓库记录的基线，非已实现成果。代码片段和目录树为契约草案，须经过 Wave 验收后方可成为正式接口。

## 01. 当前实现审计

### 1.1 目前的 OCR 已经是一个大型独立子系统

根据当前仓库源码，而非仅根据此前设计文档，几个核心文件的实际规模如下。

![图 01 · 主要 OCR 源码文件规模（不含测试）](figures/01-source-size.svg)

仅上述 8 个文件合计 25,863 行，还不包含全部 Figure Pass、Table Pass、角色分类、评分、质量检查、参考文献处理和其他相关服务。这已经不是适合继续放在 `worker/` 中的普通功能模块，而是一套拥有自己的领域模型、生命周期、决策机制和存储协议的系统。

### 1.2 当前真正需要解决的架构问题

| 问题 | 当前源码中的表现 | 重构方向 |
|---|---|---|
| 双生产入口 | `ocr.py` 和 `ocr_rebuild.py` 分别组织完整派生流程 | 统一 Pipeline |
| 巨型领域模块 | `ocr_figures.py` 7664 行、`ocr_document.py` 6179 行 | 领域拆分 |
| 模型耦合 | `ocr_blocks.py` 直接依赖 PaddleOCR parser | Provider-neutral IR |
| 数据类型松散 | 大量 `dict`、字符串角色与隐式字段 | Rust 强类型契约 |
| 跨层依赖 | `ocr_rebuild.py` 依赖 Vault、PDF Resolver、Frontmatter、Asset Index | Host Adapter |
| 渲染职责过重 | `ocr_render.py` 同时进行结构调整、排序和渲染 | 语义处理与输出解耦 |
| 原始数据边界不彻底 | Rebuild 会重新写入补充 PDF 证据后的 raw blocks | 不可变观察层与可更新证据层分离 |
| 历史实现残留 | `ocr_figures.py` 同时存在 `vnext` 和 `legacy` 入口 | 冻结行为后淘汰非生产路径 |

源码依据：[ocr.py](https://github.com/LLLin000/PaperForge/blob/8755533/paperforge/worker/ocr.py) · [ocr_rebuild.py](https://github.com/LLLin000/PaperForge/blob/8755533/paperforge/worker/ocr_rebuild.py) · [ocr_figures.py](https://github.com/LLLin000/PaperForge/blob/8755533/paperforge/worker/ocr_figures.py) · [ocr_render.py](https://github.com/LLLin000/PaperForge/blob/8755533/paperforge/worker/ocr_render.py)

最关键的发现：**首次 OCR 和离线 Rebuild 虽已共享部分阶段函数，但仍然分别编排整条流水线。**

![图 02 · 当前双生产编排路径与潜在漂移](figures/02-dual-pipeline.svg)

新项目必须从架构层面消除双入口漂移，而不是继续依靠测试保证两套代码恰好同步。

### 1.3 当前的多模型架构还没有完全解耦

虽然已经定义包含 7 个方法的 `OCRProvider` Protocol，但 `providers/__init__.py` 的 `resolve_ocr_provider()` 实际只支持 PaddleOCR；`ocr_blocks.py` 直接调用 `parse_paddleocr_page_blocks()` 和 `parse_paddleocr_raw_blocks()`；`ocr_versions.py` 的 `EXPECTED_OCR_PROVIDER` 硬编码为 `PaddleOCR`；Provider 接口仍暴露远程提交、批次查询、Result URL 等 PaddleOCR 异步服务的特征。

因此，目前属于具备 Provider 抽象，但尚未真正实现 Provider Independence。PaperForge-ocr 必须解决这个问题，否则接入第二个模型时将出现大量针对不同模型的条件分支。

### 1.4 现有的机器学习引擎必须完整保留

| 当前资产 | 内容 |
|---|---|
| `ocr_arbiter.py` | HybridOCRArbiter、特征提取、批量评分 |
| `ocr_blueprint.py` | 文档蓝图、PDF 原生特征、矢量布局、XY-Cut+ |
| `mobilenetv3_small_s16.onnx` | 视觉特征提取模型 |
| `ocr_arbiter_heads.npz` | NumPy 推理参数、分类与关联评分模型 |
| `models/manifest.json` | 模型版本、SHA-256、训练集与评估指标 |
| `ocr_pairing_solver.py` | 二分图最优匹配、相关聚类、跨页完整性匹配 |

当前 Arbiter 默认模式已经是 `hybrid`，并支持 `off`、`shadow` 及 NumPy 几何模型、ONNX 视觉模型等运行路径。

![图 03 · 现有混合模型的未见期刊评估（Manifest 自报指标，未独立复跑）](figures/03-ml-metrics.svg)

[模型 Manifest：2026.12.01-v1](https://github.com/LLLin000/PaperForge/blob/8755533/paperforge/worker/models/manifest.json)。语义角色分类 Macro-F1 为 0.9611，ONNX CPU 单页中位推理 17.2 ms。图中混合评分分别为同一 Figure 归组 0.9503、Figure 内部文本 0.8039、Caption 匹配 0.8297、多图 Caption 匹配 0.8898。

PaperForge-ocr 应直接定位为 **Hybrid Academic Document Parsing Engine**，不是先做纯规则引擎，再从零设计机器学习。

## 02. 项目定位与设计原则

### 2.1 项目定义

| 属性 | 定义 |
|---|---|
| 项目名称 | PaperForge-ocr |
| GitHub 仓库 | `LLLin000/PaperForge-ocr` |
| CLI 名称 | `paperforge-ocr` |
| Rust package 前缀 | `pfocr-` |
| Python package | `paperforge_ocr` |
| 核心语言 | Rust |
| 训练与模型适配语言 | Python |
| 主要输入 | PDF、页面图像、第三方 OCR 原始结果 |
| 主要输出 | 结构化文档、Markdown、图表资产、质量报告 |
| 产品形态 | CLI + SDK + 可选可视化工作台 |
| 目标平台 | Windows、macOS、Linux |

> A model-agnostic academic document parsing engine with evidence-driven structural reconstruction, hybrid machine learning, and reproducible post-processing, built in Rust.

### 2.2 七条不可违反的架构原则

| ID | 原则 |
|---|---|
| A1 | 模型可替换，核心引擎不得依赖具体 OCR Provider |
| A2 | 原始观察不可变，任何纠错都必须保留来源 |
| A3 | 首次解析、重建和修复必须共享唯一派生管线 |
| A4 | 候选生成、证据仲裁、最终决策相互分离 |
| A5 | 渲染器不得反向修改已经提交的语义结构 |
| A6 | 任何自动降级、模型回退和数据缺失都必须显式报告 |
| A7 | PaperForge-ocr 不得依赖 PaperForge、Zotero 或 Obsidian |

Rust 的使用必须服务于这些架构原则，而不是为了使用 Rust 而使用 Rust。

## 03. 目标系统架构

![图 04 · 九层领域流水线与独立运行时控制面](figures/04-target-architecture.svg)

领域引擎与运行时引擎明确分开。领域引擎判断一篇文献应该是什么结构；运行时引擎判断哪些阶段已完成、哪些需要重试、哪些数据失效、哪些产物能够发布。控制面管理执行状态，但不自行做语义决策。这能避免再次出现所有逻辑集中到 `ocr.py` 的情况。

## 04. 从创建仓库开始

### 4.1 初始化仓库

建议先创建私有开发仓库，完成代码与模型资产授权审计后再公开。PaperForge 当前 [LICENSE](https://github.com/LLLin000/PaperForge/blob/8755533/LICENSE) 是 CC BY-NC-SA 4.0，不应直接替换为 MIT 而不处理原有代码的授权关系。

```bash
gh repo create LLLin000/PaperForge-ocr \
  --private \
  --description "Model-agnostic academic document parsing engine" \
  --clone

cd PaperForge-ocr
git branch -M main
```

不直接复制整个 PaperForge 仓库，也不携带旧项目所有历史依赖。

| 文件 | 作用 |
|---|---|
| `README.md` | 项目定位与快速开始 |
| `AGENTS.md` | Agent 开发、审查及架构约束 |
| `ARCHITECTURE.md` | 模块边界与依赖方向 |
| `SPEC.md` | 权威产品与技术契约 |
| `ROADMAP.md` | 各迁移 Wave |
| `CONTRIBUTING.md` | 贡献规则 |
| `SECURITY.md` | 安全报告机制 |
| `MIGRATION.md` | PaperForge 迁移方案 |
| `THIRD_PARTY_NOTICES` | 第三方资产授权 |
| `docs/adr/` | 架构决策记录 |
| `docs/contracts/` | IR、Provider、Pipeline 等正式契约 |
| `docs/migration/source-map.json` | 原始代码到新模块的迁移映射 |

### 4.2 最终仓库目录设计

```text
PaperForge-ocr/
├── Cargo.toml
├── Cargo.lock
├── rust-toolchain.toml
├── AGENTS.md
├── ARCHITECTURE.md
├── SPEC.md
├── crates/
│   ├── pfocr-ir/
│   ├── pfocr-geometry/
│   ├── pfocr-pdf/
│   ├── pfocr-provider/
│   ├── pfocr-evidence/
│   ├── pfocr-layout/
│   ├── pfocr-semantics/
│   ├── pfocr-association/
│   ├── pfocr-arbiter/
│   ├── pfocr-materialize/
│   ├── pfocr-export/
│   ├── pfocr-quality/
│   ├── pfocr-storage/
│   ├── pfocr-runtime/
│   ├── pfocr-engine/
│   └── pfocr-cli/
├── providers/
│   ├── paddleocr/
│   ├── mineru/
│   └── python-sdk/
├── bindings/
│   └── python/
├── ml/
│   ├── training/
│   ├── features/
│   ├── evaluation/
│   ├── export/
│   └── model-cards/
├── models/
│   ├── manifest.json
│   └── schemas/
├── compat/
│   ├── paperforge-v2/
│   └── python-reference/
├── schemas/
├── fixtures/
│   ├── synthetic/
│   ├── real-papers/
│   ├── providers/
│   └── golden/
├── benchmarks/
├── tests/
│   ├── differential/
│   ├── integration/
│   ├── contract/
│   ├── fault-injection/
│   └── compatibility/
├── tools/
├── docs/
└── .github/
    └── workflows/
```

这是目标架构，不要求第一天创建 16 个空 crate。初期只创建 `ir`、`geometry`、`engine`、`provider`、`cli`，按实际依赖和领域职责逐步拆分，避免过度模块化。

## 05. 现有源码的完整迁移边界

根据当前文件树，`paperforge/worker/ocr*.py` 共 62 个文件，约 1.80 MB；仅 `tests/test_ocr*` 和 `tests/test_layout*` 就有 108 个测试文件，约 1.95 MB。测试资产的重要性不低于源码。

### 5.1 领域模块映射

| PaperForge 当前模块 | PaperForge-ocr 目标位置 | 迁移策略 |
|---|---|---|
| `ocr.py` | `runtime`、`provider`、`engine`、`pdf` | 按职责拆解 |
| `ocr_rebuild.py` | `runtime`、`engine` | 消除重复编排 |
| `ocr_blocks` | `ir`、`semantics` | 拆分 Provider 与角色处理 |
| `ocr_signatures` | `evidence` | 保留特征定义 |
| `ocr_roles` | `semantics/roles` | 枚举化角色与候选 |
| `ocr_document` | `layout`、`semantics/document` | 重点拆解 |
| `ocr_banding`、`ocr_layout` | `layout` | 迁移几何分析 |
| `worker/layout/*` | `layout/planner` | 保留只读规划与接受门控 |
| `ocr_blueprint` | `layout`、`evidence` | 拆分 PDF 特征与文档蓝图 |
| `ocr_pdf_spans` | `pdf`、`evidence` | 保留坐标变换及原生证据 |
| `ocr_families`、`ocr_profiles` | `semantics/profiles` | 保留文档画像 |
| `ocr_structural_gate` | `semantics/verification` | 强类型验证门 |
| `ocr_pre_match_normalize` | `engine`、`semantics` | 保留阶段语义 |
| `ocr_post_match_normalize` | `engine`、`semantics` | 保留提交顺序 |
| `ocr_tail_settlement` | `semantics/tail` | 尾部边界结算 |
| `ocr_bio` | `semantics/biography` | 作者简介处理 |
| `ocr_metadata` | `semantics/metadata` | 输入改为通用元数据 |
| `ocr_figures` | `association/figure` | 拆除巨型文件 |
| `ocr_figure_vnext_*` | `association/figure/passes` | 保留全部生产 Pass |
| `ocr_figure_domain` | `association/figure/domain` | 迁移领域类型 |
| `ocr_figure_reader` | `ir`、`export` | Reader Projection |
| `ocr_tables`、`ocr_table_*` | `association/table` | 保留五阶段配对 |
| `ocr_pairing_*` | `association/common` | 统一配对基础设施 |
| `ocr_object_stage` | `engine/association` | 单一阶段入口 |
| `ocr_object_writeback` | `association/ownership` | 唯一所有权提交 |
| `ocr_arbiter` | `arbiter`、`ml` | 推理迁移，训练独立 |
| `ocr_scores`、`ocr_evidence` | `evidence`、`arbiter` | 明确分数和来源 |
| `ocr_decisions` | `ir/provenance` | 结构化决策日志 |
| `ocr_math` | `semantics/math` | 独立公式领域 |
| `ocr_reference_signals` | `semantics/references` | 独立参考文献领域 |
| `ocr_objects` | `materialize` | 裁剪、资产交付、事务 |
| `ocr_render`、`ocr_emit` | `export` | 纯渲染 |
| `ocr_index` | `export/index` | 角色索引 |
| `retrieval/structure_tree` | `ir`、`export/index` | 通用结构树 |
| `ocr_health`、`ocr_quality` | `quality` | 完整性与可用性评估 |
| `ocr_quality_feedback` | `quality/feedback` | 质量反馈 |
| `render_audit` | `quality/audit` | 产物一致性审计 |
| `ocr_versions`、`ocr_hash` | `storage/versioning` | 重新设计版本失效 |
| `ocr_artifacts` | `storage` | 独立文档 Bundle |
| `ocr_maintenance` | `runtime/status` + Host | 状态与应用展示分离 |
| `materialization/ocr` | `storage/validation` + Host | 产物检查 |
| `ocr_errors`、`_retry` | `runtime` | 错误分类与重试 |
| `ocr_diagnostics` | `cli/doctor` | 独立诊断 |
| `figure_reconciliation`、`fulltext_reconciliation` | `quality/reconcile` + Host | 通用审计迁移，应用操作保留 |

### 5.2 明确不能直接迁移的部分

| 模块 | 保留原因 |
|---|---|
| `pdf_resolver.py` | PaperForge/Zotero 附件定位 |
| `lineage.py` | 文献库血缘与工作区映射 |
| `worker/asset_index.py` | 全库资产索引 |
| `reader_gate.py` | RAG 与知识库读取门控 |
| `credentials.py` | PaperForge 凭据管理 |
| `commands/ocr.py` | PaperForge 原有 CLI 契约 |
| Obsidian Frontmatter | 用户笔记适配 |
| Vault Config | 应用工作区配置 |
| BBT Export | Zotero 数据导入 |
| Obsidian UI | 文献管理应用界面 |

`ocr_fulltext_state.py` 中机器生成全文、用户编辑漂移、备份与恢复的逻辑也要拆分。独立引擎管理不可变解析产物，用户编辑过的文献笔记由 PaperForge 负责保护。

## 06. 重构核心一：统一文档 IR

这是整个项目最重要的基础设施，应先于 Rust 算法迁移完成。

### 6.1 不再以可变 Block Dict 作为唯一数据模型

当前一个 Block 同时包含 `text`、`bbox`、`raw_label`、`raw_observation`、`span_metadata`、`marker_signature`、`layout_signature`、`span_signature`、`seed_role`、`seed_confidence`、`role_candidate`、`role`、`role_confidence`、`evidence`、`render_default`、`index_default`、`_object_owner_id`，实际混合了五类不同事实。

![图 05 · Observation、Evidence、Candidate、Decision、Projection 分离](figures/05-ir-layers.svg)

五种数据分别定义类型、版本和生命周期。

### 6.2 建议的 Rust 类型模型

以下为契约草案，而非可以直接编译的最终 API。

```rust
pub struct DocumentObservation {
    pub document_id: DocumentId,
    pub source_digest: ContentHash,
    pub provider: ProviderIdentity,
    pub pages: Vec<PageObservation>,
}

pub struct BlockObservation {
    pub id: BlockId,
    pub page_id: PageId,
    pub geometry: Option<GeometryRef>,
    pub text: Option<String>,
    pub provider_label: Option<String>,
    pub confidence: Option<f32>,
    pub provenance: ObservationProvenance,
}

pub struct RoleCandidate {
    pub block_id: BlockId,
    pub role: SemanticRole,
    pub score: Option<Score>,
    pub evidence: Vec<EvidenceId>,
}

pub enum Decision<T> {
    Accepted(T),
    Held(HoldReason),
    Rejected(RejectReason),
    Unresolved,
}

pub struct AcademicDocument {
    pub metadata: ResolvedMetadata,
    pub sections: SectionTree,
    pub blocks: Vec<CommittedBlock>,
    pub objects: Vec<DocumentObject>,
    pub references: Vec<ReferenceEntry>,
    pub provenance: ProvenanceGraph,
}
```

`confidence` 不应统一默认为 `1.0` 或 `0.0`。缺失置信度与低置信度是不同概念。

### 6.3 统一坐标系统

过去的 OCR 裁图和并行处理存在坐标转换风险，因此这次必须将坐标系统提升为独立基础设施。

| 坐标空间 | 用途 |
|---|---|
| `ProviderSpace` | OCR 模型原始坐标 |
| `PdfUserSpace` | PDF 原始坐标 |
| `PageNormalizedSpace` | 统一页面归一化坐标 |
| `RasterSpace` | 实际渲染图像像素坐标 |

内部统一使用左上角为原点、范围归一化的页面坐标进行几何分析，同时保存各空间之间的变换矩阵。

```rust
pub struct BoundingBox<S> {
    pub x_min: f64,
    pub y_min: f64,
    pub x_max: f64,
    pub y_max: f64,
    pub space: PhantomData<S>,
}
```

通过类型系统避免把 OCR 像素坐标直接传给 PDF 裁剪接口。必须针对旋转页面、CropBox、MediaBox、不同 DPI、边界裁剪、跨页对象建立单独测试。

### 6.4 统一对象身份

- `DocumentId`：文档逻辑身份。
- `RevisionId`：具体 PDF 内容版本。
- `ObservationId`：特定 Provider 运行产生的观察身份。
- `BlockId`：当前观察中的唯一 Block。
- `ObjectId`：语义对象身份。
- `DisplayLabel`：例如 `Figure 3`、`Table S2`。

**Figure 3 不能直接作为唯一对象 ID。** 更换模型后 Block 切分可能完全不同，不应假设 Block ID 天然跨模型稳定。跨模型建立显式映射，而非复用旧 ID。

## 07. 重构核心二：真正可插拔的 OCR Provider 系统

### 7.1 将识别后端与推理方式分开

当前 Provider Protocol 将任务提交、轮询、解析集中在一个接口。新架构需要适配远程异步服务、本地同步模型和用户直接提供 OCR 结果的场景。

![图 06 · Provider Runtime、Adapter 与 Canonical Observation](figures/06-provider.svg)

### 7.2 Provider 能力声明

| Capability | 内容 |
|---|---|
| Input | PDF / Image / Page Range |
| Execution | Sync / Async / Local / Remote |
| Text | 是否支持文字识别 |
| Geometry | 是否返回 Block/Word 坐标 |
| Layout | 是否提供版面结构 |
| Formula | 是否提供公式或 LaTeX |
| Table | 是否提供表格结构 |
| Confidence | 是否具有可解释的置信度 |
| Partial Result | 是否支持部分页面结果 |
| Cancellation | 是否支持真正取消任务 |
| Privacy | 是否需要上传原始 PDF |

不能因为一个模型支持 Markdown 输出，就假定它支持完整结构重建。

| 优先级 | Provider | 目的 |
|---|---|---|
| P0 | PaperForge Legacy Import | 继承现有原始数据 |
| P0 | PaddleOCR | 保证现有生产能力 |
| P1 | MinerU | 验证第二个独立结构化后端 |
| P1 | Generic JSON | 开放第三方模型接入 |
| P2 | Local Python Worker | 接入各类本地模型 |
| P2 | Vision-language Model | 针对困难页面补充识别 |
| P3 | Multi-provider Ensemble | 多模型结果融合 |

### 7.3 插件机制

第一版不建议使用 Rust 动态库插件 ABI，也不建议将所有模型依赖编译进核心二进制。同时支持 Rust 静态 Provider 和基于进程协议的外部 Provider：

```text
PaperForge-ocr
       │ JSON-RPC / NDJSON
       ▼
Python Provider Process
       │
       ▼
PyTorch / CUDA / OCR Model
```

外部进程协议至少包含 `handshake`、`capabilities`、`submit`、`poll` 或 `recognize`、`cancel`、`result`。模型切换只需更换 Provider 与对应配置，核心语义算法不变。后续可实现 Page-level Model Routing，但第一版先保证单模型解析和离线后处理稳定，多模型融合不作为首次发布前置条件。

## 08. 重构核心三：学术文档语义引擎

这是 PaperForge-ocr 相对于通用 OCR 项目的主要竞争力。

### 8.1 将 `ocr_document.py` 拆成文档理解子系统

目前 6179 行的 `ocr_document.py` 不应整体翻译成 Rust，而应按不同决策尺度拆分。

```text
semantics/
├── roles/
│   ├── seed.rs
│   ├── candidates.rs
│   ├── signatures.rs
│   └── verification.rs
├── document/
│   ├── regions.rs
│   ├── body_spine.rs
│   ├── section_tree.rs
│   └── boundaries.rs
├── frontmatter/
│   ├── title.rs
│   ├── authors.rs
│   ├── affiliations.rs
│   └── abstract.rs
├── backmatter/
│   ├── funding.rs
│   ├── acknowledgments.rs
│   ├── disclosures.rs
│   └── biography.rs
├── references/
├── math/
├── profiles/
└── settlement/
```

每一个领域模块只负责自己的判断，不允许直接修改其他模块已提交的结论。例如 Funding 检测器发现疑似资助声明时，应提出 `BackmatterHeadingCandidate`，而不是直接归为 Backmatter；随后 Document Engine 根据当前位置、Body Spine、Reference Zone 和章节边界作最终判断。

### 8.2 统一 Evidence Arbitration

在现有 `ocr_evidence`、`ocr_scores`、`ocr_structural_gate` 和 `ocr_arbiter` 基础上建立统一证据协议。

![图 07 · 证据、候选、约束仲裁与决策账本](figures/07-arbitration.svg)

硬约束不能被机器学习分数覆盖。一个语义候选即使置信度达到 0.99，只要违反已验证的对象归属约束，就不能直接提交。也不要在迁移初期将所有规则替换为一个全局优化求解器。现有 Pass 的优先级和保留机制包含大量经验，第一阶段应保留，再通过 Benchmark 逐步优化。

## 09. 重构核心四：图表对象生命周期

`build_figure_inventory_vnext()` 的真实生产执行顺序如下。

![图 08 · Figure 12 阶段生产 Pass 与 Table 5 阶段生产 Pass](figures/08-object-passes.svg)

Table Pipeline 同样具备五个生产阶段：Weak Caption Recovery、Same Page、Adjacent Page、Notes Attachment、Final Accounting。这些顺序不能在没有差分验证的情况下改变。

将当前 [OBJECT-LIFECYCLE-CONTRACT.md](https://github.com/LLLin000/PaperForge/blob/8755533/docs/OBJECT-LIFECYCLE-CONTRACT.md) 升级为一级核心契约。

| 阶段 | 输出 | 主要约束 |
|---|---|---|
| Observation | 原始对象观察 | 不提交身份 |
| Candidate | Figure/Table 候选 | 不提交所有权 |
| Association | 关联提案 | 不生成正式资产 |
| Ownership | 唯一归属账本 | 排除跨类型冲突 |
| Identity | 稳定语义对象 | 防止 ID 冲突 |
| Materialization | 裁剪资产 | 不改变语义所有权 |
| Delivery | 阅读器与导出结果 | 不漏交、不重复 |
| Reconciliation | 一致性报告 | 不静默修复 |

### 9.1 统一资源所有权

当前 Figure 与 Table 分别创建 `OwnershipLedger`，随后通过 `resolve_media_asset_conflicts()` 处理跨类型冲突。长期建立统一的资源声明空间：

```rust
pub enum ObjectKind {
    Figure,
    Table,
    Equation,
    BoxedContent,
}

pub struct OwnershipClaim {
    pub resource_id: ResourceId,
    pub proposed_owner: ObjectId,
    pub score: Option<Score>,
    pub evidence: Vec<EvidenceId>,
    pub originating_pass: PassId,
}
```

迁移时首先保留现有分阶段仲裁，达到等价性之后，再尝试将 Figure/Table 归属冲突纳入统一资源求解。最终确保：

- 同一排他性资源不能同时属于两个独立对象。
- Figure 内部文字必须属于 Figure，不能污染正文。
- 子图与复合图的父子关系必须显式记录。
- 被拒绝、暂缓或无法匹配的资源仍保留可追溯记录。
- 任何显示图号冲突都必须被发现，而不是通过文件覆盖解决。

### 9.2 公式与其他科学对象

建议 Formula 逐渐升级为与 Figure/Table 并列的独立对象，而不是简单文本标签。未来可以支持 Algorithm、Boxed Content、Chemical Structure 和 Supplementary Material 等学术对象。但第一版只实现现有 Figure、Table、Formula 的行为等价，不要过早扩张领域范围。

## 10. 重构核心五：保留并升级 Hybrid Arbiter

### 10.1 Rust 推理 + Python 训练

整体迁移现有机器学习能力，保留 Python 训练生态。

| 模块 | 目标技术 |
|---|---|
| 特征提取 | Rust |
| 几何计算 | Rust |
| TF-IDF / SVD Transform | Rust 或经验证的 ONNX 图 |
| NumPy MLP Head | Rust 或 ONNX |
| LightGBM 推理 | Rust 实现的等价推理或模型导出 |
| MobileNetV3 | ONNX Runtime |
| ROI 特征池化 | Rust |
| 模型训练 | Python |
| 数据集管理 | Python |
| 模型评估 | Python + Rust CLI |
| 模型 Manifest | Rust/Python 共享契约 |

先使用现有 Python Arbiter 作为参考实现，通过稳定进程协议供 Rust 调用，然后逐个迁移计算密集部分。尤其保护 `ocr_arbiter.py` 的特征顺序和预处理行为，即使 Rust 推理公式正确，特征顺序改变也会使模型失效。

### 10.2 模型资产独立版本化

模型 Manifest 建议包含以下字段（示例）：

```json
{
  "bundle_version": "2026.12.01-v1",
  "feature_schema_version": "1.0.0",
  "model_format": "onnx",
  "model_sha256": "...",
  "training_dataset_version": "...",
  "evaluation_dataset_version": "...",
  "supported_tasks": [
    "block_role",
    "same_figure",
    "caption_match",
    "inner_text_ownership",
    "asset_real_figure",
    "asset_is_table"
  ]
}
```

缓存及版本失效需要记录实际使用的模型、特征版本和推理 Backend，而不能仅根据某个依赖是否安装来推断最终运行行为。

### 10.3 学术期刊画像学习

期刊与年份版式学习纳入独立项目，但要建立正式的统计约束。

```text
Global Academic Profile
  └── Publisher Profile
       └── Journal Profile
            └── Journal Era / Layout Cluster
                 └── Document-local Blueprint
```

当前文档的直接证据优先于历史先验；期刊画像根据样本量及与当前文档的匹配程度加权。训练评估必须包含未见期刊、未见年份、版式变化和跨 Provider 四类测试，避免模型仅记住特定期刊排版。普通用户解析过的论文不应自动上传至训练系统；训练数据收集必须单独授权，默认全部本地处理。

## 11. 重构核心六：统一运行时内核

新项目不能再让每个阶段自行判断前序状态、写入文件、处理重试、决定是否成功，而应建立统一 Runtime。

### 11.1 双入口合一

```rust
pub async fn parse(request: ParseRequest)
    -> Result<PublishedDocument>;

pub async fn rebuild(request: RebuildRequest)
    -> Result<PublishedDocument>;
```

![图 09 · Parse / Rebuild 共用 derive_document()](figures/09-unified-runtime.svg)

两者区别仅在于 Observation 如何获取。从 Observation 开始，所有后处理必须走同一个 `derive_document()`，不存在独立的 Rebuild 语义实现。

### 11.2 任务状态机

Job 生命周期与 Artifact 生命周期分开，不能再用单个 `done` 状态表示所有事情。

| Job 状态 | 含义 |
|---|---|
| Created | 已创建 |
| Validating | 检查输入 |
| Queued | 等待执行 |
| Recognizing | OCR 模型识别 |
| Deriving | 派生文档结构 |
| Materializing | 生成资产 |
| Auditing | 完整性检查 |
| Publishing | 提交产物 |
| Completed | 本次任务成功 |
| Failed | 本次任务失败 |
| Cancelled | 用户取消 |
| Interrupted | 进程意外终止 |

已发布产物生命周期独立存在：`Missing / Valid / Stale / Degraded / Corrupt`。一次 Rebuild 被取消，不应该让之前健康的已发布结果立即变为不可用。

### 11.3 增量失效与阶段级缓存

在已有 `raw_version` / `derived_version` 分离基础上，进一步发展为阶段级依赖指纹。

| 发生变化 | 应重新执行 |
|---|---|
| PDF 内容变化 | 受影响的全部阶段 |
| OCR 模型变化 | Observation 及依赖阶段 |
| Provider Adapter 变化 | Observation 规范化及依赖阶段 |
| PDF Evidence 算法变化 | Evidence 及依赖阶段 |
| Layout 算法变化 | Layout 及依赖阶段 |
| Arbiter 模型更新 | 仲裁及依赖阶段 |
| Figure 匹配规则更新 | 对象关联及依赖阶段 |
| Markdown Renderer 更新 | Export 与对应审计 |
| 质量策略更新 | Quality Evaluation |

不能每次修改后处理算法都重新运行 OCR，更不能在用户选择 `--offline` 时偷偷调用网络。实现可采用固定的有向无环阶段依赖图，第一版不引入庞大的通用 Workflow DSL。

### 11.4 缓存、失败与修复

Runtime 统一提供阶段检查点、可重入执行、任务取消、有限重试、资源配额、进程崩溃恢复、旧产物保留、状态查询。错误分类建议：

```text
ProviderNetworkError
ProviderAuthenticationError
ProviderRateLimitError
ProviderSchemaError
ProviderPartialResult
PdfDecodeError
InvalidGeometry
ModelUnavailable
ModelIntegrityError
StructuralValidationError
OwnershipConflict
ArtifactIntegrityError
PublicationError
Cancelled
```

网络错误可以按策略重试；确定性的语义验证错误不能无限重试。没有证据的结果进入 HOLD，而不是将同一套算法重新运行十次。

## 12. 存储引擎与唯一真相源

### 12.1 独立 Document Bundle

第一版仍采用用户可检查、可迁移的目录格式，不急于将所有内容写入数据库。

```text
document.pfocr/
├── manifest.json
├── source.json
├── observations/
│   └── <observation-id>/
│       ├── provider.json
│       ├── payload.jsonl
│       └── blocks.jsonl
├── evidence/
│   └── <evidence-id>/
│       ├── pdf-spans.jsonl
│       ├── page-geometry.json
│       └── visual-features.bin
├── revisions/
│   └── <revision-id>/
│       ├── document.json
│       ├── blocks.jsonl
│       ├── objects.json
│       ├── decisions.jsonl
│       ├── quality.json
│       ├── manifest.json
│       ├── assets/
│       └── exports/
├── current.json
├── cache/
└── runtime/
    └── jobs/
```

`current.json` 指向当前已验证并发布的 Revision。同一文档可保留多个 Provider Observation 和多个派生版本，因此可以直接比较 `PaddleOCR + Pipeline 1.0`、`PaddleOCR + Pipeline 1.1`、`MinerU + Pipeline 1.1`，不必覆盖原始 OCR 数据实现模型切换。

### 12.2 原子发布

PaperForge 的 `result-hash.txt` 当前对三个文件按固定顺序计算 SHA-256：

```text
structure/blocks.structured.jsonl
index/structure-tree.json
index/role-index.json
```

它是有效的下游检索发布门控，但不是对所有 Figure、Table、Render 产物的完整 Bundle 校验。新项目应使用包含完整产物列表及各自哈希的 Manifest，在以下条件全部成立后更新 Revision 指针。

![图 10 · Staging Revision 到 Current Revision 的事务化发布](figures/10-publication.svg)

需要测试 Windows 文件锁、进程被强杀、磁盘空间不足、并发任务竞争、系统断电等情况，不能仅依赖一个 `rename()` 就宣称完整崩毁安全。如果需要 SQLite，可以将它作为 Job Registry 和全局缓存索引，但不应与文件系统同时拥有两个互相竞争的文档真值源。

## 13. Rust 技术选型

以下是候选方案，需要通过专项技术验证后锁定版本。

| 技术领域 | 候选方案 |
|---|---|
| 数据序列化 | `serde`、`serde_json` |
| JSON Schema | `schemars` |
| 异步运行时 | `tokio` |
| CLI | `clap` |
| HTTP | `reqwest` |
| CPU 并行计算 | `rayon` |
| 空间索引 | `rstar` |
| 数值与线性代数 | `ndarray` |
| PDF Backend | PDFium、可选 MuPDF |
| 图像处理 | `image` |
| ONNX 推理 | `ort` |
| 文件完整性 | `sha2` |
| 日志与追踪 | `tracing` |
| 错误管理 | `thiserror` |
| Python Bindings | PyO3 + maturin |
| 性能基准 | Criterion |
| 属性测试 | `proptest` |
| 快照测试 | `insta` |

**PDF Backend 是 Rust 重构中风险最高的技术选型之一。** 现有 PaperForge 对 PyMuPDF 的使用不仅涉及渲染，还包括字符级字体信息、原生文字提取、矢量图形、页面旋转、视觉容器检测和文字补全。因此不能认定换成 PDFium 后即可获得相同行为。

先定义 `PdfBackend` Trait，保留 Python/PyMuPDF 作为迁移期参考后端，再用 PDFium 进行逐项能力与性能对照。PDF 后端许可证兼容性也需要独立审核。不建议自行编写 PDF 解析器，也不应仅凭 Rust 实现就承诺数量级性能提升。

## 14. 对外接口与产品使用方式

### 14.1 独立 CLI

第一版实现完整稳定的 CLI，而非优先做 GUI。以下为建议的命令契约。

```bash
# 执行完整文档解析
paperforge-ocr parse paper.pdf --provider paddleocr --output ./result

# 使用其他识别模型
paperforge-ocr parse paper.pdf --provider mineru

# 导入 PaperForge 已有 OCR 产物
paperforge-ocr import ./legacy-result --format paperforge-v2

# 只执行后处理，不调用 OCR 服务
paperforge-ocr rebuild ./result --offline

# 只重建受影响阶段
paperforge-ocr rebuild ./result --from association

# 质量检查
paperforge-ocr audit ./result

# 查看某个对象的判定依据
paperforge-ocr explain ./result --object figure-3

# 比较不同模型或不同版本
paperforge-ocr compare ./result-a ./result-b

# 批量解析
paperforge-ocr batch ./papers --workers 4

# 查看可用模型
paperforge-ocr providers list

# 环境与模型诊断
paperforge-ocr doctor
```

所有命令应支持标准化 `--json` 模式，进度事件和最终结果必须有清晰协议，诊断日志不能污染机器可读输出。

### 14.2 可视化 OCR Inspector

后续单独开发 OCR Inspector，定位不是 PDF 阅读器，而是文档解析开发与维护工作台。

![图 11 · PaperForge-ocr Inspector 概念草图，非实际运行界面](figures/11-inspector.svg)

最终可切换查看 Raw OCR、Layout、Reading Order、Semantic Role、Figure/Table Association、Confidence Heatmap 和不同模型结果差异。这比单纯展示 OCR 转换后 Markdown 更有价值，也显著提高后续算法调试与训练标注效率。但属于引擎稳定之后的开发任务。

## 15. 完整实施路线：Wave 00–12

采用每个 Wave 都有可运行成果和独立验收门的渐进式开发，而非一次性重写。

![图 12 · 四个迁移阶段、13 个 Wave](figures/12-roadmap.svg)

### Wave 00 — Repository Bootstrap

目标：建立独立工程治理框架。创建仓库、Cargo Workspace、许可证审计、架构 ADR、CI、分支保护、Agent 约束，并固定 PaperForge 来源 commit。

**验收：** 新仓库能独立构建；没有 PaperForge 运行时依赖；没有复制任何授权状态不明的模型或数据。

### Wave 01 — 真实生产路径普查与冻结

这是整个计划中最重要的 Wave。对所有 OCR 相关代码进行 AST 依赖分析、动态调用追踪和真实运行路径普查，而非仅按文件名迁移。

| 产物 | 内容 |
|---|---|
| `source-inventory.json` | 全部候选文件、函数、测试 |
| `dependency-graph.json` | 静态依赖及反向依赖 |
| `production-route.json` | 真实生产调用链 |
| `migration-map.json` | 每个函数迁往哪里 |
| `legacy-classification.json` | 生产、兼容、实验、废弃路径 |
| `fixture-manifest.json` | 测试文献、覆盖范围、授权 |
| `baseline-report.json` | 当前准确率、耗时、内存 |
| `golden-manifest.json` | 各阶段参考输出及哈希 |

现有 Python 实现作为冻结 Reference Engine，必须能在固定环境、固定配置、固定模型权重下重放测试文献。

**验收：** 实际运行 Parse、Rebuild、Legacy Backfill、Redo 等路径，确认每个迁移对象有明确去向；未知依赖不得静默忽略。

### Wave 02 — IR 与 Geometry

建立强类型 IR、坐标系统、身份模型、Schema、Provider Capability 和 Provenance。建立 Legacy Importer，使 PaperForge 既有 `blocks.raw.jsonl` 可被 Rust 读取并生成规范化文档观察。

**验收：** 现有合法 Raw 数据可无语义损失导入，所有重要坐标变换通过真实 PDF 测试和属性测试。

### Wave 03 — Provider 与 PDF Backend

实现 PaddleOCR Provider、Legacy Import Provider、PDF Backend Trait 和外部模型进程协议。此时 Rust CLI 能接收 PDF 并生成原始观察，后处理允许暂时调用冻结 Python Reference Engine。

**验收：** 第一条独立端到端 CLI 路径能够完成；验证模型超时、取消、错误响应、部分页面失败，以及 PDF 原生证据等价性。

### Wave 04 — Layout 与 Semantic Engine

迁移文档蓝图、几何分析、阅读顺序、角色候选、Frontmatter、Body Spine、Reference Zone、Backmatter 和公式基础能力。先保留现有语义规则，再拆除冗余规则。

**验收：** Rust 与 Python 在固定真实文献上的语义结构差异均可解释；不得出现无记录的正文丢失、章节乱序或候选角色直接晋升。

### Wave 05 — Association 与 Ownership

迁移 Figure 12 个 Pass、Table 5 个 Pass、公共配对框架、所有权账本、跨页预留、资源冲突仲裁及对象身份。

**验收：** 对所有复杂图表测试集逐阶段差分对照。不能只比较最终 Figure 数量，因为数量一致也可能匹配错位。

### Wave 06 — Hybrid Arbiter

迁移现有特征提取、模型推理、模型注册表及 Shadow 机制。建立 Python/Rust Feature Parity、Inference Parity 与 Decision Parity 三层测试。

**验收：** 模型加载失败、数值误差、后端回退都能正确检测；相同输入和模型下，不得出现未解释的仲裁结果漂移。

### Wave 07 — Materialization 与 Export

迁移图表裁剪、跨页资产交付、Reader Projection、Markdown 渲染、结构树、角色索引和审计。渲染模块必须只读已验证 IR。旧 Renderer 中存在的角色重判兼容路径，要迁至上游语义结算层，不继续保留在导出层。

**验收：** 每个对象的身份、图注、裁图、引用和输出路径全部一致；不存在资产覆盖、重复图号、丢失图注和无效链接。

### Wave 08 — Runtime 与 Storage

将早期最小运行时完善为完整状态机，加入阶段依赖失效、断点恢复、资源限制、原子发布、版本回滚和缓存管理。

**验收：** 任意写入阶段模拟进程中止，旧的已验证 Revision 保持可读，失败的新 Revision 不会被当作有效结果发布。

### Wave 09 — Multi-provider 与 Benchmark

接入第二个真正独立的 OCR 后端，例如 MinerU，完善 Generic JSON Provider；建立同文献、不同模型、同后处理算法实验框架。

**验收：** 新 Provider 的接入原则上只修改 Adapter 和必要能力映射，Core 不需要大量 `if provider == "xxx"` 分支。

### Wave 10 — PaperForge Shadow Integration

PaperForge 通过独立 Adapter 调用 `paperforge-ocr`，保留现有 Python 后端。新引擎运行结果进入独立 Shadow Directory，不覆盖生产数据。优先使用 CLI 进程作为跨语言边界，方便独立更新、故障隔离、日志诊断和二进制分发；稳定后再决定是否引入 Python Binding 作为生产调用方式。

**验收：** 在个人真实文献库完成全库离线 Shadow Rebuild，形成逐篇差异与错误分布报告。

### Wave 11 — 正式切换与公开发布

PaperForge 提供显式引擎选择：

```toml
[ocr]
engine = "rust"
provider = "paddleocr"
```

旧引擎仍可作为显式回滚选项，但不能在新引擎失败时不报告就自动切换。发布顺序：

| 版本 | 目标 |
|---|---|
| `0.1.0-alpha` | IR、Provider、Legacy Import 可用 |
| `0.2.0-alpha` | 核心后处理可运行 |
| `0.3.0-beta` | 多模型、质量报告、完整 CLI |
| `0.9.0-rc` | PaperForge 生产兼容性验证 |
| `1.0.0` | 正式稳定发布 |

许可审计、真实测试、迁移验证全部完成后公开仓库，发布 GitHub Releases、Rust Crates 及 Python Wheel。

### Wave 12 — 独立长期优化

进入独立研究与产品开发阶段：Inspector、期刊画像训练、模型路由、多模型融合、公式与表格增强、人工标注反馈和更先进的文档结构理解算法。

## 16. Benchmark 和测试体系

已有真实文献测试、VNext Cutover Manifest、Reading Order Fixture、Tail Regression、Ownership Test、Materialization Atomicity Test 等，不能在重构中丢弃。

[ocr_vnext_cutover_manifest.json](https://github.com/LLLin000/PaperForge/blob/8755533/tests/fixtures/ocr_vnext_cutover_manifest.json) 已明确覆盖复杂场景：

| 现有文献夹具 | 主要测试价值 |
|---|---|
| `2HEUD5P9` | 多面板图组、未匹配资源 |
| `DWQQK2YB` | 跨页图注集合、延续图注、定位桥接 |
| `YGH7VEX6` | 顺序匹配兜底 |
| `28JLIHLS` | Sidecar Caption |
| `24YKLTHQ` | 密集复合图父级 |

这些仅是已有资产的一部分。进一步纳入全量真实文献回归，对可公开发布测试集单独版权筛查。

### 16.1 测试分层

| Level | 测试 | 必须覆盖 |
|---|---|---|
| L0 | Static | 格式、Clippy、依赖方向、Schema |
| L1 | Unit | 几何、评分、字符串、基础算法 |
| L2 | Property | 坐标往返、排列不变性、ID 唯一性 |
| L3 | Stage Contract | 阶段输入输出、角色提交 |
| L4 | Differential | Python/Rust 逐阶段对照 |
| L5 | Real Paper | 真实论文结构与图表 |
| L6 | Provider Contract | 多模型接口与错误行为 |
| L7 | Fault Injection | 断电模拟、强杀、磁盘异常 |
| L8 | Cross-platform | Windows、macOS、Linux |
| L9 | Host Integration | PaperForge 真实使用路径 |
| L10 | Performance | 冷启动、吞吐、内存、重建速度 |

### 16.2 正式切换门槛

以下为建议的初始验收标准，属于待确认工程目标，并非已达到的测试结果。

**Production Cutover Gate（0/11，待验证）**

- [ ] 全部既有关键回归用例通过（Regression）
- [ ] 首次解析与离线重建派生结果语义等价（Producer parity）
- [ ] P0 文档完整性错误为零（Integrity）
- [ ] 非法重复对象 ID 为零（Identity）
- [ ] 排他性对象归属冲突为零（Ownership）
- [ ] 无记录的正文丢失为零（Content preservation）
- [ ] 离线重建远程请求次数为零（Offline）
- [ ] 三个操作系统真实运行门禁全绿（Platform）
- [ ] 真实文献集关键指标不劣于冻结基线（Quality）
- [ ] 崩溃恢复、回滚与旧数据保护通过（Recovery）
- [ ] 依赖、模型及测试数据授权审核通过（License）

性能方面先建立基线，再制定 SLO。重点测试纯后处理 P50/P95 延迟、峰值 RSS、每分钟处理文献数及批量重建吞吐量，而非混合远程 OCR 等待时间后比较 Rust 与 Python。

必须区分 **行为等价**（Rust 是否忠实继承原实现）和 **客观正确**（原实现及新实现结果是否符合真实标注）。Python Golden Output 不是天然 Ground Truth。已知错误可以修复，但任何变化必须作为有证据的 intentional delta，不能直接重新生成 Golden 后宣称通过。

## 17. PaperForge 旧架构如何最终收缩

独立项目发布并完成切换后，PaperForge 不再拥有 OCR 算法实现，只保留集成层：

```text
PaperForge/
└── paperforge/
    ├── integrations/
    │   └── pfocr/
    │       ├── client.py
    │       ├── protocol.py
    │       ├── artifacts.py
    │       ├── compatibility.py
    │       └── lifecycle.py
    └── commands/
        └── ocr.py
```

![图 13 · PaperForge 与 PaperForge-ocr 的单向依赖及职责边界](figures/13-host-split.svg)

为兼容现有 Obsidian 插件、RAG 和索引系统，迁移期需要 PaperForge V2 Compatibility Exporter，生成原有路径与 Schema：

```text
canonical/blocks.raw.jsonl
structure/blocks.structured.jsonl
structure/figure_inventory.json
structure/table_inventory.json
structure/reader_figures.json
render/fulltext.md
render/render-map.json
assets/
health/
index/role-index.json
index/structure-tree.json
index/result-hash.txt
```

这套兼容产物是新引擎正式 Bundle 生成的投影，不能反过来成为第二套独立真值源。等 PaperForge 全部消费者完成新协议迁移后，再淘汰旧格式。不要在 Rust 引擎切换当天同时修改所有上层消费者。

## 18. Agent Swarm 的任务编排

从一开始建立明确的 Agent 职责与文件所有权。

| Agent | 职责 | 写入范围 |
|---|---|---|
| Architect | 契约、依赖方向、架构决策 | `docs/contracts/`、`docs/adr/` |
| Census Agent | 旧代码普查、生产路径识别 | `docs/migration/` |
| IR Agent | 类型、几何、Schema | `pfocr-ir`、`geometry` |
| Provider Agent | OCR 与 PDF 适配 | `provider`、`pdf` |
| Semantic Agent | 版面与语义重建 | `layout`、`semantics` |
| Association Agent | 图表及所有权 | `association` |
| ML Agent | 模型迁移与推理等价性 | `arbiter`、`ml` |
| Runtime Agent | 运行时、缓存、事务 | `runtime`、`storage` |
| QA Agent | 独立测试与基准 | `tests`、`benchmarks` |
| Integration Agent | PaperForge Host 适配 | `compat`、PaperForge 集成层 |
| Reviewer | 独立验收、阻断不合规变更 | Review 报告 |

在 IR 契约冻结之前，不建议所有 Agent 同时开始写 Rust 实现，否则每个 Agent 可能自行定义 Block、BBox、Evidence 和 Object ID，最终又需大规模集成重构。

### 第一条可以直接交给 Antigravity 的启动任务

#### PaperForge-ocr — Wave 00 / Wave 01 Bootstrap Mission

**Objective**

Establish `LLLin000/PaperForge-ocr` as an independent, Rust-first, model-agnostic academic document parsing engine extracted from PaperForge.

The existing PaperForge OCR implementation is the behavioral reference, not disposable legacy code.

**Source baseline**

- Repository: `LLLin000/PaperForge`
- Source commit: `875553379bde5936f4420c9cc2414256fa891333`
- Target repository: `LLLin000/PaperForge-ocr`
- Initial visibility: private pending licensing and dataset review

**Execution scope**

Execute Wave 00 and Wave 01 only.

1. Create the independent repository and establish repository governance, Cargo Workspace, CI and architecture documentation.
2. Audit the complete OCR-related dependency closure, including modules outside `worker/ocr*.py`.
3. Trace the actual production execution paths for initial OCR, derived rebuild, legacy backfill, redo, recovery, materialization and publication.
4. Classify all relevant functions as production, compatibility, experimental, dead-code candidate, host-specific or unresolved.
5. Establish a frozen Python Reference Engine pinned to the source commit, dependency versions and model bundle.
6. Inventory all existing unit tests, real-paper fixtures, regression cases, model assets and evaluation scripts.
7. Build reproducible Golden Outputs at intermediate pipeline stages, not only final Markdown output.
8. Measure the baseline quality, latency, memory and throughput using reproducible configurations.
9. Audit source licensing, third-party dependencies, model weights and fixture redistribution rights.
10. Produce the complete Rust migration mapping and dependency-boundary proposal.

**Non-negotiable constraints**

- Do not modify PaperForge production behavior.
- Do not remove or disable existing OCR tests.
- Do not begin wholesale Python-to-Rust translation.
- Do not change Figure/Table Pass order.
- Do not silently regenerate failing Golden Outputs.
- Do not treat the Python reference implementation as infallible ground truth.
- Do not introduce dependencies from PaperForge-ocr back into PaperForge.
- Do not expose credentials, private paper contents or unauthorized datasets.
- Do not claim runtime verification based solely on mocked tests.

**Required deliverables**

- `ARCHITECTURE.md`
- `SPEC.md`
- `AGENTS.md`
- `ROADMAP.md`
- `MIGRATION.md`
- `docs/migration/source-inventory.json`
- `docs/migration/dependency-graph.json`
- `docs/migration/production-route.json`
- `docs/migration/migration-map.json`
- `docs/migration/legacy-classification.json`
- `docs/migration/fixture-manifest.json`
- `docs/migration/baseline-report.json`
- `docs/migration/golden-manifest.json`
- License and model provenance audit
- Wave 02 implementation specification

**Verification**

All findings must include concrete source references, observed behavior and verification evidence.

Unknown or unverified findings must be explicitly marked as unresolved. Distinguish inspected code, dynamically verified behavior and proposed architecture.

The Reviewer Agent must independently verify the migration census and baseline reproducibility before Wave 02 may begin.

## 19. 最终优先级

| 优先级 | 能力 | 原因 |
|---|---|---|
| P0 | Canonical IR | 决定模型能否真正可替换 |
| P0 | Golden Baseline | 保护此前全部优化成果 |
| P0 | Pipeline Runtime | 解决系统状态与双入口漂移 |
| P0 | Figure/Table Ownership | 当前项目最有特色的能力之一 |
| P0 | Hybrid Arbiter | 已有机器学习资产，不能重写丢失 |
| P1 | Rust Geometry Engine | 类型安全、几何正确性及计算效率 |
| P1 | PDF Evidence Engine | 保证学术文档信息完整性 |
| P1 | Incremental Rebuild | 降低后续算法优化成本 |
| P1 | Multi-provider Adapter | 扩大项目适用范围 |
| P2 | Inspector | 提高后处理开发与维护效率 |
| P2 | Journal Learning | 形成学术文献领域差异化 |
| P3 | Model Ensemble | 更进一步的识别与融合能力 |

**最终目标不是让 PaperForge-ocr 拥有更多代码，而是让它具备稳定内核、清晰领域边界、完整证据系统和可持续算法优化机制。**

PaperForge 已积累相当多的图表配对、文档语义识别、几何分析和机器学习经验。新项目的价值是将这些积累从原应用环境释放出来，形成可复用的科研基础设施。

### 审计范围与尚未解决的事项

此前审计已读取固定 `master` 的完整文件树、主要生产入口、配对框架、Provider 协议、模型 Manifest、PDF 处理、渲染、质量审计及部分真实文献测试源码，但尚未逐一执行全部测试，也没有完成全仓库 AST 依赖闭包与动态调用追踪。因此，这部分明确列入 Wave 01 强制交付，而非假定已经完成。本方案未实际创建仓库。架构、技术选型、发布节奏、私有建仓建议和验收门槛为设计建议，尚待项目所有者确认与工程验证。

**现在最合适的第一步是执行 Wave 00–01，而不是马上让 Agent 重写 Rust。** 基线冻结后，重构才真正成为有边界、可验证、可回滚的工程迁移。
