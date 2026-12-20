# 小红书发帖文案（PaperForge-ocr 开源 · 衔接 1.5 置顶）— HISTORICAL

> **已过时（2026-12-10 旧版 Dual-VLM benchmark）。** 当前 benchmark 发布文案见 `promo/BENCHMARK_V4_POST.md`，当前报告见 `docs/VISUAL_BENCHMARK_REPORT.md`。本文件仅保留作历史记录，其中数字不再作为当前 benchmark 口径。

## 配图顺序（`promo/xiaohongshu/` · 瑞士建筑画册风 · 4320×5760 超清）

1. `01_cover.png` — 全景封面：Nature (AlphaFold 2 第 4 页) 整页四层一一对应
2. `02_structure_tree.png` — 文献结构树 & 14 类语义角色：NeurIPS (Transformer 第 4 页 8 类角色零误判 + 真实 `structure-tree.json` + 5 层文档包)
3. `03_multipanel_real.png` — 复合彩图重建实测：Nature Communications (MedSAM Fig. 3 3 块碎片 → 1 张完整 `figure_003.jpg` + 双栏图注拼接)
4. `04_noise_and_order.png` — 复杂双栏阅读序 & 公式隔离：ICCV Best Paper / IEEE 双栏 (Swin Transformer 第 4 页 1→11 严格双栏 + 6 条公式 + 图内标签收编)
5. `05_benchmark.png` — 65 个未见期刊盲测成绩单 + Sealed Holdout F1 0.965 + 诚实能力边界
6. `06_paperforge_teaser.png` — PaperForge 1.5 续更预告 + 开源地址 + 难啃期刊样本征集

---

## 选定标题

`之前发的 PaperForge 1.5 没鸽，先把重写的论文解析底座开源了`

---

## 正文（直接复制）

之前发完 PaperForge 1.5 之后一阵没更新，其实一直在彻底重写最底层的论文 PDF 结构化解析引擎。

平时用 PaddleOCR 或者 MinerU 转顶刊 PDF，单字和公式识别其实已经够用了，但导出来的结果只是“一页页散乱的文本框”——章节层级是扁平的、标题正文经常混在一起、Nature/Cell 的多面板彩图会被切碎、图内字母被当成图注、双栏偶尔串行，每页的页眉和 DOI 还会把正文拦腰截断。后面不管是丢给 AI 精读还是建知识库，脏数据都很难处理。

所以我把 PaperForge 的底层解析单独拆出来重写了一套，先按 Apache-2.0 开源了，叫 PaperForge-ocr。

先说清楚定位和边界：
它不替代 PaddleOCR / MinerU 认字，本身不是端到端文字识别模型。它挂在上游 OCR 之后，叠加 pypdfium2（不依赖 AGPL 的 PyMuPDF）提取出来的 PDF 原生字号、矢量线与跨页页眉指纹，过一个 1.96 MB 的纯 CPU 混合模型（9.7ms/页，不用显卡也不花大模型 API 钱），把整篇 PDF 重建成一套带坐标溯源的结构化文档包：

图 1–4 分别拉了 4 套完全不同出版体系的经典公开论文（Nature 的 AlphaFold 2、NeurIPS 的 Transformer 原论文、Nature Communications 的 MedSAM、ICCV 最佳论文 Swin Transformer）直接全量实跑，无任何手修：
- 文献结构树（structure-tree.json）：Transformer 第 4 页自动重建 H2→H3→H4 章节层级，8 类角色（图、图注、正文、H4 节标题、Attention 公式与 (1) 编号、独立脚注、页码）零误判，每个节点绑好跨页 page_span 和块级坐标。
- 多子图重建与图文配对：MedSAM 的 Fig. 3 原本被切碎成 3 块、字母 b 还被误标成图注，跑完自动合成单张完整 figure_003.jpg，双栏图注拼回一段。
- 复杂 IEEE 双栏与去噪：Swin Transformer 第 4 页 1→5 左栏、6→11 右栏零串行，中间穿插 6 条公式与编号 (1)(2)(3) 全部分清，图内子标 (a)/(b) 自动收编进整图，底部脚注独立隔离；AlphaFold 2 顶部刊头和页码干净剥离。
- 原子一致性校验：每次输出附带 consistency.json 冲突校验（0 errors）和 SHA-256 字节级确定性复现。

在 65 个没进过训练集的期刊上盲测了一轮（脚本和报告都在仓库 docs 里）：
- 正文误吞率 0.00%（0/493，宁可少合并也不吃掉正文）
- 正文 / 标题存活率 98.8% / 99.1%
- 多子图聚合 F1 94.5%，图注 / 表注配对 F1 96.7% / 94.4%
- 页眉噪声清除 99.6%，100 篇独立盲测 PDF 零崩溃
- 36 篇完全未见过期刊的封存留出集 F1 0.965

目前先放了纯 Python 版，GitHub 搜 LLLin000/PaperForge-ocr 就能看到。接下来我会直接把它接回新版 PaperForge 里，不想折腾命令行的等主程序更新就行（想看主程序长啥样的可以翻我主页置顶的 1.5 那篇）。

平时读文献如果遇到什么特别难啃、现有工具一转就乱的期刊排版，可以在评论区留个期刊名，我找公开论文跑一跑，顺便继续打磨这套底座。

#科研工具 #论文阅读 #开源项目 #PDF转Markdown #Obsidian #PaperForge

---

## 发完顺手在评论区补一条

仓库在 GitHub 搜 LLLin000/PaperForge-ocr（Apache-2.0，不依赖 AGPL 的 PyMuPDF）。
再补一句边界：单字和复杂 LaTeX 公式认得准不准还是取决于上游 PaddleOCR / MinerU，这个引擎专攻文献结构树重建、14 类语义精确分类、多子图合并、图文配对、去噪和阅读序。

---

## 顺手去 1.5 置顶老帖（4665 浏览那篇）下补一条评论引流

汇报下进度：之前大家吐槽最多的顶刊 PDF 解析乱、没有结构树、多子图切碎的问题，我把底层解析引擎重写成纯 CPU 的 PaperForge-ocr 先单独开源了，主页最新那篇有真实论文实测对比，新版 PaperForge 马上换上这套底座。
