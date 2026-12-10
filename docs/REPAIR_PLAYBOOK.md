# PaperForge-ocr 架构解析、ML 与规则边界及安全修复手册

> 本手册面向 `PaperForge-ocr` 的持续迭代与真实文献问题修复。核心目标：**每次修掉一个真实文献的细微结构错误，都不破坏跨期刊、跨版式的已有准确率，并且用可审计证据证明改进。**

---

## 1. 先诚实回答：当前 Benchmark 能确保“100% 最准结构、零未识别块”吗？

**不能直接这样宣称。** 目前建成的是 **36 篇 / 31 期刊 / 72 页的无偏 `V2-Consensus` 基准（`Gemini-3.5-flash-lite` + `Qwen3-VL-8B-Instruct`）+ 确定性防吞噬门禁（`I1`）**，已经能高信噪比地抓出真 bug，但它仍有 **3 个明确边界**：
> **基线更新说明**：下文第 1 节表中的 `36 篇 / Qwen3-VL-8B` 数字为首版基线记录；当前标准视觉基准已扩至 **72 篇 / 65 期刊 / 144 页（`Qwen3-VL-32B-Instruct`）**，最新实测见 `docs/VISUAL_BENCHMARK_REPORT.md`。

| 边界 | 实测现状 | 潜在盲区 | 补齐方法 |
|---|---|---|---|
| **1. VLM 分歧块尚未人工裁决** | `1,036 / 1,509` 块达成双 VLM 共识；**`473` 块（`31.35%`）存在分歧**（其中 `reference` vs `body_or_formula` 占 `113` 块、`uncertain` 占 `184` 块）；图级 `29` 共识 / `16` 分歧，表级 `12` 共识 / `14` 分歧 | 当前评测只评分 `1,036` 个共识块，分歧页的复杂边缘（多图混排、参考文献边界）尚未计入总分 | 将 VLM-B 升级为更强视觉模型（如 `Qwen3-VL-32B-Instruct`）或对 `disagreement` 块做人工快审，升级为 `H2-Adjudicated` |
| **2. Raw-box SoM 看不到“OCR 完全漏检的框”** | SoM 是把 `canonical/blocks.raw.jsonl` 的框画到原图上让 VLM 分类；72 页中已发现 **11 个有图无字的 `ocr_raw_error` 空块** | 如果底层 OCR Provider（如 PaddleOCR）**压根没框出某个小标题、页脚或行间公式**，SoM 清单里没有这个 ID，VLM 不会凭空补框 | ① 对数字原生 PDF 接入 `PdfiumBackend` 文本层覆盖率审计（`audit_rendered_text_coverage`），对比“PDF 有字但 Markdown 没字”的段落；② 增加开放式 VLM 漏检巡检（让 VLM 检查“原图上有但没有任何 `#id` 框覆盖的标题/图表”） |
| **3. 阅读顺序与端到端文字 CER 尚未纳入同一基准** | 当前重点测了**结构分类、防吞噬、图表关联** | 尚未对 72 页逐块标注人工阅读顺序（Pairwise Order / Kendall's τ）和公式/数字转录 CER | 后续在同一个 `visual_benchmark_corpus_v1` 上增量追加阅读顺序与 PDF 文本层对齐评测 |

---

## 2. 当前 PaperForge-ocr 端到端架构（代码实核）

在 `src/paperforge_ocr/runtime/pipeline.py` 中，`parse_document()`（首次解析）与 `derive_document()`（离线重建）严格执行同一条 9 阶段确定性管线：

```text
[L1 Raw] OCRProvider (PaddleOCR / MinerU / PreParsed) -> raw/raw_document.json (不可变)
   │
   ▼
[L2 Evidence] PdfiumBackend 单次打开提取 spans(字号/粗体/斜体)、PageVectorLayout(表线/页眉线)、PdfNativeHints(TOC/书签) + 缺失文本回填
   │
   ▼
[Layout] assign_seed_roles() ──▶ merge_box_content() ──▶ order_document_blocks() (XY-Cut++ 栏序与容器成组)
   │
   ▼
[Blueprint + Seam 1 候选] pre_match_normalize():
   ├─ build_document_blueprint()      # 全局统计：正文主字号、4状态宏区域 Viterbi (FRONTMATTER/ABSTRACT/BODY/REFERENCES)、跨页重复页眉页脚
   └─ arbiter.arbitrate_roles(candidate_only=True)   # 生成 role_candidate，保留 role=seed_role 供图表匹配
   │
   ▼
[Association (Seam 2/3/4)] run_association_stage():
   ├─ build_figure_inventory()        # 12-pass 图关联 + same_figure 相关性聚类 + Bipartite Solver + OwnershipLedger
   ├─ build_table_inventory()         # 5-pass 表关联 + 表族/跨页表匹配
   ├─ resolve_media_asset_conflicts() # 图表互斥冲突消解
   └─ Seam 4 视觉真图过滤           # MobileNetV3-Small ONNX + GBDT 剔除 logo/装饰徽章/作者头像
   │
   ▼
[Commit] post_match_normalize() ──▶ commit_object_roles() ──▶ build_document_abstract_span()
   │   (Seam 1 终审裁决 + _reassert_claimed_roles 对象所有权最高优先 + Seam 4 figure_inner_text 回写)
   ▼
[Export & Quality] render_fulltext_markdown() (纯只读 L5 投影) + build_ocr_health() + audit_bundle_consistency()
```

### ML 模型 (`HybridOCRArbiter`) vs 确定性代码规则的职责矩阵

| 组件 / 层级 | 核心实现 | 它真正擅长什么（应该承担的责任） | 它**不该**做什么（越界就会出连锁 bug） |
|---|---|---|---|
| **L2 全局证据 (`DocumentBlueprint` + `PdfiumBackend`)** | `evidence/blueprint.py` | **跨页统计与物理证据**：正文众数字号、字体粗斜体对比、跨页重复页眉页脚指纹、矢量分割线 (`header_rules` / `table_band`)、PDF 书签 TOC、4 状态宏区域 Viterbi | 不要依赖单个关键词就强制改变整页宏区域 |
| **Thin Seed (`seed_roles.py`)** | `semantics/seed_roles.py` | **只给高确定性种子 + 保留歧义**：显式 `Figure N.` / `Table N:` 前缀、`table` 标签、`abstract` 标签、`reference` 标签 | **严禁在单块阶段用宽松几何规则强行下终判**（例如 `y0 < 0.25` 无编号 `paragraph_title` 直接判 `paper_title`）——此时还没有全篇字号分布和栏结构！ |
| **ML 模型 (`HybridOCRArbiter`, `arbiter/hybrid.py`)** | `MobileNetV3-Small` ONNX + 纯 NumPy GBDT/MLP (`ocr_arbiter_heads.npz`) | **多特征软融合与概率排序**（4 个 Seam）：<br>• **Seam 1 (`seam1_role`)**：结合 51 维排版/位置/上下文特征对 `paragraph_title`、`body_paragraph`、`frontmatter_noise`、`figure_inner_text` 等歧义块打分<br>• **Seam 2 (`caption_match`)**：图与图注候选配对打分<br>• **Seam 3 (`same_figure`)**：16 维上下文特征（含邻近图注是否相同/各自有独立图注）判断两块图能否合并<br>• **Seam 4 (`real_figure`)**：视觉+几何特征过滤小图标/logo/作者头像 | 不要直接用低置信度 ML 分数推翻强物理隔离（例如两栏各自下方有明显不同编号的 `Figure 4` 与 `Figure 5`）或推翻已确认的对象所有权 |
| **Pass 1A 与关联护栏 (`hybrid.py` Pass 1A & `association/`)** | 确定性物理不变式 | **只做高置信硬边界**：<br>• 对象所有权最高优先（`_reassert_claimed_roles`）<br>• 跨页 `(page, block_id)` 精确键控<br>• 硬物理隔断（文本分隔符、矢量分割线、不同栏各自拥有独立图注时写入 `hard_cuts`）<br>• 跨页重复且位于边栏/页眉带的真正 Chrome 降噪 | **不要写“经验补丁式”特例 regex**（如针对某一家期刊写死一个局部坐标阈值或单词白名单），否则换一本期刊就会误杀正文或吞标题 |
| **纯导出层 (`export/markdown.py`)** | L5 只读投影 | 严格按 `zone`、`role`、`render_default`、`emitted_block_events` 输出标准 GFM Markdown | **严禁在导出层偷偷改角色、猜合并或做二次语义过滤** |

---

## 3. 本次 36 篇 Benchmark 定位出的 5 个真实错误与安全修复方案

下面每个问题都遵循 **“只改最小根因层、优先用物理/上下文硬证据、不写过严硬规则”** 的原则：

### 问题 1：`vis_036` p5 — 右栏 `Figure 5` 跨栏吞掉左栏 `Figure 4` 的图像，且 `Figure 4` 图注静默消失
- **精准定位**：
  1. `vis_036` p5 左栏有图块 `#2` + 图注 `#3`（`"Figure 4 In this photograph..."`，**数字后为空格+大写字母，无句号/冒号**）；右栏有图块 `#8, #9, #10` + 图注 `#11`（`"Figure 5 (A)..."`）。
  2. 在 [scoring.py:535-628](file:///D:/L/AI/PaperForge-ocr/src/paperforge_ocr/association/figures/scoring.py#L535-L628) 中，`cross_col_stack_veto` 只把 `rule_merge` 置为 `False`，并未加入 `hard_cuts`；随后 `solve_correlation_clustering` 仍依据 `p_same >= 0.58` 把左栏 `#2` 并入右栏 `Figure 5` 组。
  3. 同时，`_RE_FORMAL_CAP_DELIM`（[hybrid.py:116](file:///D:/L/AI/PaperForge-ocr/src/paperforge_ocr/arbiter/hybrid.py#L116)）要求 `Figure N` 后必须跟 `[.:|—–-]`，导致 `"Figure 4 In..."` 在 `extract_same_figure_context_features` 中未被识别为显式局部图注。
  4. `#2` 被 `Figure 5` 抢走后，左栏 `#3` 既未匹配图、也未出现在 `unmatched_legends`（[primary.py](file:///D:/L/AI/PaperForge-ocr/src/paperforge_ocr/association/figures/passes/primary.py) 过滤逻辑需要审计）。
- **安全修复策略（低连锁风险）**：
  - **在特征/边界层而非强硬坐标规则修复**：在 `scoring.py` 中，只有当两图块分属**不同列带（`a_band != b_band`）且各自下方（同列带内）存在不同编号的 `figure_caption`（即使无 `.`/`:`，只要符合 `Figure \d+ [A-Z]` 且 `seed_role in ("figure_caption", "figure_caption_candidate")`）** 时，才向 `hard_cuts` 写入切边——这**不会误伤跨双栏大图**（跨栏大图通常共享同一条居中/跨栏图注），却能 100% 防止并排独立双图合并。
  - **保底不变量**：在 `build_figure_inventory` 末尾检查，任何 `role == "figure_caption"` 且带有效编号的块，若未绑定到任何 `matched_figures`，**必须**出现在 `unmatched_legends` 中（除非已被显式证伪降级为正文），禁止静默丢失。

### 问题 2：`vis_011` (`Authors`) & `vis_014` (`Key Points`) — 首页上方小节标题被误判为 `paper_title` 而吞掉
- **精准定位**：
  - [seed_roles.py:464-465](file:///D:/L/AI/PaperForge-ocr/src/paperforge_ocr/semantics/seed_roles.py#L464-L465)：
    ```python
    if page_num == 1 and y0 < 0.25 and not _heading_depth(text) and not RE_TOP_LEVEL_ANCHOR.match(text):
        return RoleAssignment("paper_title", 0.72, ...)
    ```
  - 当页已经有真正的 `doc_title`（主标题）时，位于 `y0 < 0.25` 的侧栏/摘要盒标题（如 JAMA 的 `Key Points`、或 `Authors`）仍被 `seed_roles` 硬标成 `paper_title`，随后在 [markdown.py:30](file:///D:/L/AI/PaperForge-ocr/src/paperforge_ocr/export/markdown.py#L30) 被 `_CONSUMED_FRONTMATTER_ROLES` 整块跳过。
- **安全修复策略**：
  - **收窄 Seed 规则，把判别权交还给全局 Blueprint + ML**：
    1. 若同页已经存在 `raw_label == "doc_title"`，或文本匹配非 IMRAD 栏目标题（如 `hybrid.py` 已有的 `_RE_NON_IMRAD_HEAD`，含 `Key Points` / `Highlights` / `Graphical Abstract`），`seed_roles` 不得将 `paragraph_title` 判为 `paper_title`，应保留为 `section_heading` / `subsection_heading`；
    2. 在 `post_match_normalize` 或导出前检查：**每篇论文最多只消费 1 个主 `paper_title`（以及可选 1 个双语副标题如中文+英文标题）**，其余任何被标为 `paper_title` 但字号明显小于主标题的短标题，自动退回 `subsection_heading` 正常渲染，绝不静默丢弃。

### 问题 3：`vis_008` p1 — `Article history: Received...` 混入 `## Abstract` 首段
- **精准定位**：
  - `vis_008` 为 Elsevier 双栏首页布局：左侧窄栏（`x=[99, 370]`）是 `ARTICLE INFO` / `Article history:` / `Keywords:`，右侧宽栏（`x=[428, 1100]`）才是 `ABSTRACT` + `Objectives: ...`。
  - [gates.py:258-317](file:///D:/L/AI/PaperForge-ocr/src/paperforge_ocr/semantics/gates.py#L258-L317) 的 `build_document_abstract_span` 中，`_EXCLUDED_FRONTMATTER_PREFIXES` 未拦截左栏的 `article history:`（且左侧窄栏未被标成 `frontmatter_support`），导致 `blk 13` 在 `blk 16` 之前被纳入 `abstract_span`，或导出了 `Article history` 污染摘要。
- **安全修复策略**：
  - **双层协同（语义前缀 + 几何侧栏隔离）**：
    1. 在 `gates.py` / `blueprint.py` 扩展出版商投稿元数据栏识别（`article history`, `received ... accepted`, `available online`, `contents lists available` → `frontmatter_support` / `frontmatter_noise`），避免进入 `abstract_span`；
    2. 当 `abstract_heading` 与 `abstract_body` 存在明确左边缘对齐（如 `x0 >= 0.30`）时，处于其左侧独立窄栏（`x1 < abstract_heading.x0 - 0.03`）且包含元数据关键词的块不得纳入 `abstract_body`。

### 问题 4：`vis_024`（中文期刊栏目/页眉泄漏）与 `vis_027`（中文标题与正文粘连）
- **精准定位**：
  - `vis_024` p1：`·综述` 与跨英文摘要后的 `J Spinal Surg, 2024, 22(2): 135-140` 属于 `raw_label=text`，既非多页重复页眉也未落入首行固定阈值，漏成 `body_paragraph`。
  - `vis_027` p1：`一、数字技术辅助老年髋部骨折术前规划\n在老年髋部骨折...` 被上游 OCR 合并进同一物理框内。
- **安全修复策略**：
  - **谨慎原则**：**不要**在 `seed_roles` 里对所有 `·xxx` 或 `年, 卷(期): 页码` 做全篇暴力过滤（以免误杀正文或参考文献里的期刊引用！）。
  - 对引用行噪声（如 `J Spinal Surg, 2024, 22(2): 135-140`），仅当它位于 **`zone == FRONTMATTER` 或页眉/栏顶窄行、且不含句末标点与引文编号** 时，由 `Blueprint` / `Seam 1` 协同判为 `frontmatter_noise`；
  - 对 `vis_027` 类“框内首行标题+正文粘连”，这是块拆分（Block Splitting）问题，应作为独立的 `pre_split` 候选在满足**“多行块 + 首行匹配明确中文/数字章节编号 (`^[一二三四五六七八九十]+、`) 且 PDF span 首行字号/加粗显著异于第二行”**时才拆块，避免仅凭正则误拆普通列表句。

### 问题 5：11 处 `ocr_raw_error`（原图可见公式/文本但 `blocks.raw.jsonl` 为空）
- **精准定位**：属于 L1 OCR Provider 漏字且 L2 `backfill_missing_text_from_pdf`（[pipeline.py:594](file:///D:/L/AI/PaperForge-ocr/src/paperforge_ocr/runtime/pipeline.py#L594)）未成功从 PDF 文本层回填（常见于无内嵌文本层的扫描公式或编码字体公式）。
- **应对原则**：不要强行在结构层猜测文本；保留 `ocr_raw_error` 显式退化标记在 `HealthSummary`，后续如需要可在 L1/L2 对这类区域做局部公式 OCR 兜底。

---

## 4. 防止“修一个引入三个新问题”的 4 步工程铁律

1. **禁止“拍脑袋加全局强规则”，优先改物理/证据/上下文特征**
   - 修改优先级：**跨页/跨块物理约束（如 L2 `PdfNativeHints`/矢量线/左右栏各自图注） > Seam 1/3 ML 上下文特征重训 > 极少数高置信不变式（`Pass 1A`） > 禁止在 `seed_roles` 加宽松启发式。**
   - 任何新规则必须回答：**“如果某篇论文没有封面、是单栏、或是中文论文，这条规则会不会误杀？”**

2. **先写合成回归单测，再改引擎代码（Bug → Test 闭环）**
   - 修复前先在 `tests/` 构造最小复现用例（例如左栏 `Figure 4 In...` + 右栏 `Figure 5`；首页有 `doc_title` + `Key Points`；Elsevier `Article history` 侧栏），确认修前必挂、修后必过。

3. **每次改动后必须同时跑通 3 道基准验收（跨文献防退化）**
   - **L0 快速全量单测 + 架构红线**：
     ```powershell
     ruff check src tests benchmarks ml scripts
     pytest -q
     ```
   - **L1 36 篇 / 72 页视觉转换基准 + 消融 + Diff**：
     ```powershell
     python benchmarks/run_visual_benchmark.py --corpus-json ml/data/visual_benchmark_corpus_v1.json --gold-jsonl ml/data/visual_conversion_gold_v1.jsonl --ablate-arbiter --output-json docs/visual_benchmark_results.slow_cand.json
     ```
     核查：`Heading Survival Recall` 不下降、`False Body-Swallow Rate` 不上升、`Table-Caption Pairing` / `Figure Grouping` 提升、`Layer 1 Anti-Swallow Gate` 提升（目标 `33/36 -> 36/36`）。
   - **L2 全库盲测 & 旧版回归（发版前）**：
     ```powershell
     python benchmarks/run_full_benchmark.py --compare-json docs/benchmark_results.json --workers 6
     python benchmarks/bench_diff.py docs/benchmark_results.json docs/benchmark_results.new.json --fail-on-regression
     ```

4. **把新撞出的真实错例持续沉淀进 Benchmark（飞轮机制）**
   - 每次在真实阅读中发现新故障页：先用 `dual_check.py` 跑一次双 VLM 标注追加进金标集，再走上述 1→3 步修复验收。新问题修掉后就成为永久回归防线。
