<div align="center">

# PaperForge-ocr

**挂在 PaddleOCR / MinerU 之上的轻量纯 CPU 学术 PDF 版面重建与视觉对象理解引擎**

[English](README.md) · [简体中文](README_CN.md) · [架构设计](docs/architecture.md) · [视觉基准报告](docs/VISUAL_BENCHMARK_REPORT.md) · [双轨基准报告](docs/BENCHMARK_REPORT.md)

[![License](https://img.shields.io/badge/License-Apache_2.0-2E7D32.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](pyproject.toml)
[![Arbiter Size](https://img.shields.io/badge/纯CPU仲裁模型-1.96_MB_ONNX-D97706.svg)](src/paperforge_ocr/arbiter/models/manifest.json)
[![PDF Backend](https://img.shields.io/badge/默认PDF后端-pypdfium2_(Apache--2.0)-0F766E.svg)](docs/architecture.md)

</div>

---

> **先说清楚定位：它是什么，不是什么**
> PaperForge-ocr **不是**端到端文字识别模型（不替代 PaddleOCR / MinerU 认字认公式）。它工作在 OCR 识别之后，作为**学术版面精修与视觉对象大脑**：将上游 OCR 输出与 `pypdfium2` 提取的 PDF 原生几何/矢量证据融合，由内置的 **1.96 MB 纯 CPU 轻量模型（ONNX MobileNetV3 + GBDT）** 完成多子图合并、图注/表注配对、页眉页脚去噪、双栏阅读排序与正文防误吞——**零 GPU、零运行时大模型 API 费用、Apache-2.0 协议**。ONNX 推理组件约 9.7 ms/页；单进程全流程约 216–308 ms/页（见下方 benchmark）。

## 真实顶刊前后对比（零 P 图）

以下为 `paperforge-ocr v0.1.5` 在未见过公开 OA 顶刊页面（*Ma et al., Nature Communications 15, 654, 2024, Fig. 3, CC-BY 4.0*）上的真实运行对比：

![真实论文前后对比：裸 PaddleOCR vs PaperForge-ocr v0.1.5](docs/assets/before_after_medsam_fig3.png)

- **裸 PaddleOCR**：把 Fig. 3 拆成 3 块碎图（2 个 `chart` + 1 个 `image`），子图字母 `"b"` 被误标为 `figure_title`，双栏图注被截成两段，顶部 `Article` / DOI 页眉混入结果。
- **+ PaperForge-ocr**：自动将 3 块子图合并为 1 张完整的 `figure_003.jpg`，游离 `"b"` 吸收为图内文字，双栏图注完整拼接，页眉噪声全部清除。

## 它在哪一层工作（大白话架构）

![PaperForge-ocr 大白话工作原理图](docs/assets/architecture_simple.png)

核心工程特性（详见 [docs/architecture.md](docs/architecture.md)）：
- **5 层冻结中间表示（L1–L5）**：原始 OCR 结果写入不可变 `raw/raw_document.json`，后续可离线反复重建且字节级确定性复现。
- **统一视觉对象引擎（VOE v2）**：用单一原子归属账本（`OwnershipLedger`）解决多面板复合图合并、图内碎片剥离与图表标题配对，避免正文被误吞。
- **Apache-2.0 纯净 PDF 后端**：默认使用 `pypdfium2` C 绑定（支持 TeX 字体矩阵缩放与 Form XObject 矢量线提取），完全不强依赖 AGPL 的 PyMuPDF（仅作可选 `[pymupdf]` 扩展）。
- **零宿主耦合**：纯独立 Python 包，不依赖 PaperForge 宿主、Zotero 或 Obsidian。

---

## Benchmark（2026-12-20 重做）

**100 篇论文 / 639 页** — 13,506 个人工 block 标签映射到 13,065 个 PDF 原生区域（PDF 文本行/图片/矢量，不依赖 OCR block ID）。划分：**dev 50 篇 / 321 页**，**sealed_holdout 50 / 318 页**（已知期刊无交叉）。22.5%（144 页）三轮盲标双标（κ 0.9893 / 0.9555 / 0.9662）。

| 指标 | v1.6 raw OCR | v1.8 raw OCR |
|---|---:|---:|
| **Role Macro-F1**（整体） | 0.7709 | **0.7963** |
| Role Macro-F1（dev / sealed_holdout） | 0.7765 / 0.7640 | **0.8193 / 0.7721** |
| Heading survival recall | 98.20% | **98.77%** |
| Body survival recall | **85.34%** | 85.06% |
| strict / broad body swallow | 0.28% / 15.41% | 0.34% / 15.85% |
| 独立 chrome 抑制率 | **99.32%** | 99.12% |
| 多子图聚合 / 图内文字 / 图注配对 F1 | 0.8172 / 0.5306 / 0.8927 | **0.8182 / 0.7955 / 0.9005** |
| 表注配对 / 完整图 F1 | 0.6600 / 0.8565 | **0.6877** / 0.8516 |
| 文本覆盖率 / CER / WER | 98.17% / 0.2508 / 0.3058 | **99.89% / 0.2461 / 0.2971** |
| 公式符号代理 P / R / F1 | 0.2298 / 0.6144 / 0.3345 | **0.3244 / 0.7921 / 0.4603** |
| 阅读顺序 mean τ / 一致 pair 率 | 0.9672 / 98.69% | 0.9619 / **98.84%** |

完整报告与指标定义：[`docs/VISUAL_BENCHMARK_REPORT.md`](docs/VISUAL_BENCHMARK_REPORT.md)。
工程 / Raw-OCR 增益基准：[`docs/BENCHMARK_REPORT.md`](docs/BENCHMARK_REPORT.md)。

---

## 安装

需要 Python **3.11+**。

```bash
git clone https://github.com/LLLin000/PaperForge-ocr.git
cd PaperForge-ocr
pip install -e .
```

可选扩展：
- `pip install -e ".[paddleocr]"` — PaddleOCR 远程 API 的 `requests` 传输层（不装也可走标准库 `urllib`）
- `pip install -e ".[pymupdf]"` — 可选 PyMuPDF 后端适配器
- `pip install -e ".[dev]"` — 开发测试依赖（`pytest`、`ruff`、`mypy`）
- `pip install -e ".[ml]"` — 模型训练与仲裁包导出依赖

安装后检查环境与内置 1.96 MB ONNX 模型校验和：

```bash
paperforge-ocr doctor --json
paperforge-ocr providers --json
```

---

## 快速上手

### 命令行（CLI）：已有 OCR JSON + 原始 PDF

```bash
# 解析 PaddleOCR / MinerU 原始结果并结合原 PDF 几何精修与裁图
paperforge-ocr parse ocr_payload.json \
  --pdf paper.pdf \
  --provider paddleocr \
  --output ./out_bundle

# 基于不可变 raw/ 离线重算（无需重跑 OCR）
paperforge-ocr rebuild ./out_bundle --pdf paper.pdf

# 导出干净 Markdown 与合并后的高清图表
paperforge-ocr export ./out_bundle ./exported_md
```

### Python API：直连 PaddleOCR 远程接口

```python
import os
from paperforge_ocr.runtime.pipeline import EngineOptions, parse_document

result = parse_document(
    "paper.pdf",
    "./out_bundle",
    pdf_path="paper.pdf",
    provider="paddleocr",
    provider_config={
        "token": os.environ["PADDLEOCR_API_TOKEN"],
        # 数字原生论文建议关闭文档矫正，避免 PaddleOCR 裁边导致框坐标相对原 PDF 偏移：
        "optional_payload": {
            "useDocOrientationClassify": False,
            "useDocUnwarping": False,
            "useChartRecognition": False,
        },
    },
    options=EngineOptions(
        arbiter_mode="hybrid",
        pdf_backend="pdfium",
        materialize_assets=True,
        export_markdown=True,
    ),
)

print(result.health.overall_status, len(result.resolved_document.figures))
# 干净全文 Markdown：./out_bundle/exports/fulltext.md
# 合并裁剪的高清整图：./out_bundle/assets/figures/figure_001.jpg ...
```

### 已适配上游 OCR 引擎

| Provider | 支持输入 | 说明 |
|---|---|---|
| `paddleocr` | PaddleOCR JSON/JSONL 或 PDF（配合 API Token） | 完整支持版面、公式、表格 |
| `mineru` | MinerU `content_list.json` / `middle.json` 或 PDF（本地 CLI） | 统一归一化至 `L1 RawDocument` |
| `preparsed` | `raw_document.json` / `blocks.raw.jsonl` | 离线确定性重算与批量实验 |

---

## 输出目录结构

```text
out_bundle/
├── raw/raw_document.json            # 不可变 L1 原始观测
├── derived/
│   ├── resolved_document.json       # L4 最终结构、图表对象与原子归属
│   ├── blocks.structured.jsonl      # 经 XY-Cut++ 排序的角色块
│   └── decisions.jsonl              # 完整 ML 与护栏决策溯源日志
├── assets/figures/                  # 自动合并裁剪的高清整图（figure_001.jpg ...）
└── exports/fulltext.md              # 干净 GFM Markdown（无页眉噪声、图文已绑定）
```

## 关于 PaperForge 生态

`PaperForge-ocr` 是 **PaperForge** 科研精读与文献记忆工作台的独立开源底层解析引擎。欢迎先试用底层引擎或在 Issue 中提交最难啃的顶刊排版样例！

## 许可与致谢

- 开源协议：[Apache-2.0](LICENSE)
- 示例论文致谢：Ma et al., *Nature Communications* 15, 654 (2024), [DOI: 10.1038/s41467-024-44824-z](https://doi.org/10.1038/s41467-024-44824-z)（CC-BY 4.0 开放获取）。
