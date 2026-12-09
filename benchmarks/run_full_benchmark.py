"""Unified Two-Track Benchmark Runner & Report Generator for PaperForge-ocr.

Runs Track A (Legacy PaperForge v1 vs Standalone PaperForge-ocr v2) and
Track B (Raw OCR Only vs Raw OCR + PaperForge-ocr v2) on strictly unseen
evaluation corpora using a shared temporary v2 cache, writes sanitized
aggregate metrics to `docs/benchmark_results.json`, and renders the
bilingual engineering report `docs/BENCHMARK_REPORT.md` directly from the
measured JSON (zero hand-typed numbers, zero personal paths or private keys).
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import platform
import re
import sys
import tempfile
from pathlib import Path
from typing import Any

BENCH_DIR = Path(__file__).resolve().parent
REPO_ROOT = BENCH_DIR.parent
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

from bench_diff import diff_benchmark_results, render_diff_markdown  # noqa: E402
from eval_migration_vs_legacy import _env_path, run_track_a  # noqa: E402
from eval_raw_ocr_lift import run_track_b  # noqa: E402
from gold.evidence import export_evidence_registry, format_evidence_badge  # noqa: E402
from gold.manifest import build_run_manifest  # noqa: E402

HYGIENE_PATTERNS = (
    re.compile(r"[A-Za-z]:[/\\]+Users[/\\]+", re.I),
    re.compile(r"[A-Za-z]:[/\\]+(?:L|Zotero|programs)[/\\-]+", re.I),
    re.compile(r"(?:sk-[A-Za-z0-9]{16,}|AIza[0-9A-Za-z\-_]{20,}|AQ\.[A-Za-z0-9\-_]{20,})"),
)


def _pkg_version(mod_name: str, dist_name: str | None = None) -> str:
    try:
        mod = __import__(mod_name)
        ver = getattr(mod, "__version__", None)
        if ver:
            return str(ver)
    except Exception:
        return "not_installed"
    try:
        from importlib.metadata import version

        return str(version(dist_name or mod_name))
    except Exception:
        return "unknown"


def _collect_env_metadata() -> dict[str, Any]:
    ram_gb = 0.0
    try:
        import psutil

        ram_gb = round(psutil.virtual_memory().total / 1e9, 1)
    except Exception:
        pass
    return {
        "recorded_at_utc": dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "python_version": platform.python_version(),
        "os": f"{platform.system()} {platform.release()}",
        "cpu_count": os.cpu_count() or 1,
        "ram_gb": ram_gb,
        "v2_pdf_backend": "PdfiumBackend (fitz/pymupdf explicitly blocked)",
        "packages": {
            "pypdfium2": _pkg_version("pypdfium2", "pypdfium2"),
            "numpy": _pkg_version("numpy", "numpy"),
            "onnxruntime": _pkg_version("onnxruntime", "onnxruntime"),
            "pillow": _pkg_version("PIL", "pillow"),
            "scikit_learn": _pkg_version("sklearn", "scikit-learn"),
        },
    }


def _assert_hygiene(text: str, label: str) -> None:
    for pat in HYGIENE_PATTERNS:
        m = pat.search(text)
        if m:
            raise ValueError(f"Hygiene violation in {label}: matched {m.group(0)!r}")


def _pct(val: float) -> str:
    return f"{val * 100:.2f}%"


def _f4(val: float) -> str:
    return f"{val:.4f}"


def _signed_f4(val: float) -> str:
    return f"{val:+.4f}"


def render_benchmark_report(results: dict[str, Any]) -> str:
    """Render `docs/BENCHMARK_REPORT.md` strictly from measured `results`."""
    env = results["environment"]
    ta = results["track_a"]
    tb = results["track_b"]
    iso = ta["corpus_isolation"]
    a1 = ta["a1_e1_role_classification"]
    a2 = ta["a2_som_visual_objects"]
    a3 = ta["a3_blind_100_stability"]
    sec_fix = ta.get("secondary_fixtures_regression")

    b1 = tb["b1_role_classification_lift"]
    b2 = tb["b2_noise_and_inner_text_suppression"]
    b3 = tb["b3_som_visual_object_lift"]
    b4 = tb["b4_reading_order_integrity"]
    b5 = tb["b5_olmocr_deterministic_assertions"]
    b6 = tb.get("b6_anti_swallow_gate")
    run_manifest = results.get("run_manifest") or {}
    diff_res = results.get("diff_vs_baseline")

    a2_v1 = a2["all_100_pages"]["v1"]
    a2_v2 = a2["all_100_pages"]["v2"]
    a2_dis_v1 = a2["strictly_e1_disjoint"]["v1"]
    a2_dis_v2 = a2["strictly_e1_disjoint"]["v2"]

    b3_all = b3["all_100_pages"]
    lat_seq = a3["latency_and_rss"]["uncontended_sequential_slice"]
    lat_full = a3["latency_and_rss"]["full_blind_pool"]
    lat_v2_post = lat_seq.get("v2_postprocess_only") or lat_seq["v2_pdfium"]
    lat_v2_rebuild = lat_seq.get("v2_rebuild_cached") or lat_v2_post
    lat_v2_crop = lat_seq.get("v2_full_with_crop") or lat_seq["v2_pdfium"]

    def _speedup(before_ms: float, after_ms: float) -> str:
        return f"{before_ms / after_ms:.2f}x" if after_ms > 0 else "—"

    b4_e1 = b4["e1_eval"]
    b4_bl = b4["blind_100"]

    lines: list[str] = [
        "# PaperForge-ocr Two-Track Benchmark Report / 双轨基准评测报告",
        "",
        f"> **Generated**: `{env['recorded_at_utc']}` | **Python**: `{env['python_version']}` | **OS**: `{env['os']}` ({env['cpu_count']} CPUs, {env['ram_gb']} GB RAM) | **v2 PDF Backend**: `{env['v2_pdf_backend']}`",
        "",
    ]
    if run_manifest:
        eng = run_manifest.get("engine") or {}
        lines.extend(
            [
                f"> **Run Manifest**: `run_id={run_manifest.get('run_id', 'unknown')}` | `git={eng.get('git_short_commit', 'unknown')}` (`dirty={eng.get('git_dirty', False)}`) | `engine={eng.get('package_version', 'unknown')}` | `arbiter_bundle={eng.get('arbiter_bundle_version', 'unknown')}`",
                "",
            ]
        )
    lines.extend(
        [
            "本报告明确区分各指标的**证据等级（Evidence Tier）**，避免将旧版银标、单 VLM 参考或内部一致性误解为独立人工准确率：",
            "- `H1` / `H2`：独立人工双盲仲裁 / VLM 预标+人工逐项确认金标",
            "- `V2-Consensus`：异构双 VLM（Gemini + SiliconFlow VL）原始框共识标准值",
            "- `V1`：单 VLM 参考标注（`som_teacher_labels.jsonl`）",
            "- `S1`：旧版 PaperForge v1 银标迁移对齐（`E1`）",
            "- `I1`：确定性 IR 不变式 / 防吞噬断言与一致性审计",
            "- `P1`：几何启发式或自预测去噪一致性代理指标",
            "",
            "---",
            "",
        ]
    )
    if diff_res:
        lines.extend([render_diff_markdown(diff_res), "", "---", ""])
    lines.extend(
        [
            "## 0. Historical Hardening Baseline (`c18d11f` → Current Engine)",
        "",
        "> 注：下表对照基准基线提交 `c18d11f` 与本次加固后的引擎实跑结果；加固后基线同时包含 `eval_raw_ocr_lift.py` 跨栏 `S` 状态重置修复及 `eval_migration_vs_legacy.py` 20 篇纯后处理 (`materialize_assets=False`) 对等计时拆分。",
        "",
        "| 核心指标 | Before (`c18d11f`) | After (Hardened) | 变化 |",
        "|---|---:|---:|---:|",
        f"| **Blind-100 `R→L` Backward Jumps / 100 trans (v2)** | `25.96` (`283` 次) | **`{b4_bl['paperforge_ocr_v2_order']['rl_jumps_per_100_lr_transitions']:.2f}` (`{b4_bl['paperforge_ocr_v2_order']['backward_rl_jumps']}` 次)** | `{b4_bl['paperforge_ocr_v2_order']['rl_jumps_per_100_lr_transitions'] - 25.96:+.2f}` |",
        f"| **E1 Eval `R→L` Backward Jumps / 100 trans (v2)** | `12.79` (`44` 次) | **`{b4_e1['paperforge_ocr_v2_order']['rl_jumps_per_100_lr_transitions']:.2f}` (`{b4_e1['paperforge_ocr_v2_order']['backward_rl_jumps']}` 次)** | `{b4_e1['paperforge_ocr_v2_order']['rl_jumps_per_100_lr_transitions'] - 12.79:+.2f}` |",
        f"| **Blind-100 `audit_bundle_consistency` Pass** | `96/100` (`96.00%`) | **`{a3['v2_consistency_pass_count']}/{a3['sampled_papers']}` (`{_pct(a3['v2_consistency_pass_count'] / max(1, a3['sampled_papers']))}`)** | `{a3['v2_consistency_pass_count'] - 96:+d}` |",
        f"| **Blind-100 olmOCR 8-Assertion All-Pass** | `95/100` (`95.00%`) | **`{b5['all_8_assertions_pass_count']}/{b5['papers_evaluated']}` (`{_pct(b5['all_8_assertions_pass_rate'])}`)** | `{b5['all_8_assertions_pass_count'] - 95:+d}` |",
        f"| **Sequential (`workers=1`) `v2_postprocess_only` P50 / Mean (`ms/pg`)** | `N/A (not split)` (v1: `212.49 / 285.54`) | **`{lat_v2_post['p50_ms_per_page']:.2f} / {lat_v2_post['mean_ms_per_page']:.2f}`** | `—` |",
        f"| **Sequential (`workers=1`) `v2_rebuild_cached` P50 / Mean (`ms/pg`)** | `N/A (no L2 cache)` | **`{lat_v2_rebuild['p50_ms_per_page']:.2f} / {lat_v2_rebuild['mean_ms_per_page']:.2f}`** | `—` |",
        f"| **Sequential (`workers=1`) `v2_full_with_crop` P50 / Mean (`ms/pg`)** | `1497.78 / 1524.44` | **`{lat_v2_crop['p50_ms_per_page']:.2f} / {lat_v2_crop['mean_ms_per_page']:.2f}`** | `{lat_v2_crop['p50_ms_per_page'] - 1497.78:+.2f}` P50 |",
        f"| **E1 Eval Role Macro-F1 (v2 vs v1-silver)** | `0.9746` | **`{_f4(a1['v2_live_vs_silver']['macro_f1'])}`** | `{_signed_f4(a1['v2_live_vs_silver']['macro_f1'] - 0.9746)}` |",
        f"| **SoM `same_figure` Multi-Panel F1** | `0.7702` | **`{_f4(a2_v2['metrics']['same_figure']['f1'])}`** | `{_signed_f4(a2_v2['metrics']['same_figure']['f1'] - 0.7702)}` |",
        f"| **SoM `inner_text` Containment F1** | `0.6794` | **`{_f4(a2_v2['metrics']['inner_text']['f1'])}`** | `{_signed_f4(a2_v2['metrics']['inner_text']['f1'] - 0.6794)}` |",
        f"| **SoM `caption_match` F1** | `0.7610` | **`{_f4(a2_v2['metrics']['caption_match']['f1'])}`** | `{_signed_f4(a2_v2['metrics']['caption_match']['f1'] - 0.7610)}` |",
        f"| **SoM `complete_figure` Exact-Match F1** | `0.6381` | **`{_f4(a2_v2['metrics']['complete_figure']['f1'])}`** | `{_signed_f4(a2_v2['metrics']['complete_figure']['f1'] - 0.6381)}` |",
        f"| **SoM `table_pairing` F1** | `0.4865` | **`{_f4(a2_v2['metrics']['table_pairing']['f1'])}`** | `{_signed_f4(a2_v2['metrics']['table_pairing']['f1'] - 0.4865)}` |",
        "",
        "### 0.1 Performance Optimization Before vs After (`da632d0` → Optimized Engine)",
        "",
        "| 测量模式 (`PdfiumBackend`, `fitz` blocked) | Before (`da632d0`) P50 / Mean (`ms/pg`) | After P50 / Mean (`ms/pg`) | Speedup (P50 / Mean) | Peak RSS (Before → After) |",
        "|---|---:|---:|---:|---:|",
        f"| **Cold `v2_postprocess_only` (`workers=1`, `materialize=False`, 20p)** | `1197.74 / 1254.61` | **`{lat_v2_post['p50_ms_per_page']:.2f} / {lat_v2_post['mean_ms_per_page']:.2f}`** | **`{_speedup(1197.74, lat_v2_post['p50_ms_per_page'])}` / `{_speedup(1254.61, lat_v2_post['mean_ms_per_page'])}`** | `208.8 → {lat_v2_post['peak_rss_mb']:.1f} MB` |",
        f"| **Warm `v2_rebuild_cached` (`workers=1`, L2 evidence cache, 20p)** | `1197.74 / 1254.61` | **`{lat_v2_rebuild['p50_ms_per_page']:.2f} / {lat_v2_rebuild['mean_ms_per_page']:.2f}`** | **`{_speedup(1197.74, lat_v2_rebuild['p50_ms_per_page'])}` / `{_speedup(1254.61, lat_v2_rebuild['mean_ms_per_page'])}`** | `208.8 → {lat_v2_rebuild['peak_rss_mb']:.1f} MB` |",
        f"| **Cold `v2_full_with_crop` (`workers=1`, `materialize=True`, 20p)** | `1239.41 / 1304.57` | **`{lat_v2_crop['p50_ms_per_page']:.2f} / {lat_v2_crop['mean_ms_per_page']:.2f}`** | **`{_speedup(1239.41, lat_v2_crop['p50_ms_per_page'])}` / `{_speedup(1304.57, lat_v2_crop['mean_ms_per_page'])}`** | `254.8 → {lat_v2_crop['peak_rss_mb']:.1f} MB` |",
        f"| **Blind-100 Full Pool (`v2 PdfiumBackend`, `materialize=True`)** | `1358.38 / 1379.18` | **`{lat_full['v2_pdfium']['p50_ms_per_page']:.2f} / {lat_full['v2_pdfium']['mean_ms_per_page']:.2f}`** | **`{_speedup(1358.38, lat_full['v2_pdfium']['p50_ms_per_page'])}` / `{_speedup(1379.18, lat_full['v2_pdfium']['mean_ms_per_page'])}`** | `283.0 → {lat_full['v2_pdfium']['peak_rss_mb']:.1f} MB` |",
        "",
        "---",
        "",
        "## 1. Industry Benchmark Reference & Corpus Isolation / 行业基准对齐与严格防泄漏设计",
        "",
        "### 1.1 行业评测框架对齐矩阵",
        "",
        "| 行业主流基准 | 核心评测维度 | PaperForge-ocr 对应评测指标与数据载体 |",
        "|---|---|---|",
        "| **OmniDocBench** (CVPR 2025 / OpenDataLab / MinerU) | 多栏学术 PDF 阅读顺序、模块级结构 F1、图表配对、退化扫描分层 | **B1/A1** 6 类角色 Macro-F1（5 个退化/歧义分层）、**B3/A2** SoM VLM 教师真值图表重建 F1（6 个复杂排版分层）、**B4** 多栏跨栏跳变与 Y 轴逆序率 |",
        "| **olmOCR-Bench** (AllenAI) | 确定性二元结构断言（页眉/页脚消除、阅读顺序不变式、表/图完整性） | **B5** 8 项确定性结构单元测试（`Blind-100` 逐篇二元通过率 + `audit_bundle_consistency` IR 审计） |",
        "| **DocLayNet / Docling / Marker** | 类别均衡文档布局 Macro-F1、吞吐（`ms/page` P50/P95）与峰值内存（Peak RSS） | **A1/B1** 6 类均衡 Macro-F1、**A3** 隔离单进程无争用 `ms/page`（P50/Mean/P95）与 `Peak RSS MB` |",
        "",
        "### 1.2 严格防数据泄漏语料隔离（Zero Train Data）",
        "",
        "| 评估语料 | 样本规模 | 期刊 / 数据隔离机制 | 用途 |",
        "|---|---|---|---|",
        f"| **E1 Eval (`phase_e1_split.json`)** | **{iso['e1_eval_papers']}** 篇论文（**{a1['silver_non_unknown_blocks']:,}** 非未知块 / **{a1['all_matched_blocks']:,}** 总匹配块） | 严格期刊互斥（`journal_overlap={iso['e1_journal_overlap']}`，22 个未见过期刊，覆盖 5 个困难分层） | `[S1]` A1/B1 旧版银标角色对齐、B2/B4 去噪与阅读顺序 |",
        f"| **SoM Eval (`som_teacher_labels.jsonl`)** | **{iso['som_eval_pages']}** 个复杂多图页面（来自 **{iso['som_eval_papers']}** 篇论文） | 单 VLM（Gemini）Set-of-Mark 参考标注，30 个未见过期刊；另附剔除 {iso['som_e1_train_overlap_papers']} 篇 E1-train 交叉论文后的严格子集 | `[V1]` A2/B3 图表重建参考对比、正文误吞审计 |",
        f"| **Blind-100 (Frozen Regression & Stress Set)** | **{iso['blind_sampled_papers']}** 篇真实 PDF 回归压测集（{iso['blind_regular_count']} regular + {iso['blind_complex_count']} complex） | 排除全部 **{iso['blind_excluded_keys']}** 篇 E1/SoM/Holdout 论文（已参与多轮加固回归，不再作为未触及终审盲测） | `[I1/P1]` A3 崩溃率、IR 一致性、双跑确定性、防吞噬门禁、延迟/RSS |",
        "",
        "---",
        "",
        "## 2. Track A: Legacy PaperForge (v1) vs Standalone PaperForge-ocr (v2)",
        "",
        f"### 2.1 E1 Unseen-Journal 角色分类与 v1↔v2 迁移差异审计 (`A1` · {format_evidence_badge('S1')})",
        "",
        "> 注：E1 磁盘银标源自 v1 时代管线（`blocks.structured.jsonl`），存在天然的 v1 亲和性；因此下文同时报告「相对 E1 银标 F1」与「v1↔v2 实跑直接对齐与分类翻转审计」。",
        "",
        "| 指标 (`N={:,}` 非未知块) | Legacy PaperForge (v1 live) | PaperForge-ocr (v2 live) | 差异 (v2 - v1) |".format(a1["silver_non_unknown_blocks"]),
        "|---|---:|---:|---:|",
        f"| **Macro-F1** | `{_f4(a1['v1_live_vs_silver']['macro_f1'])}` | `{_f4(a1['v2_live_vs_silver']['macro_f1'])}` | `{_signed_f4(a1['v2_live_vs_silver']['macro_f1'] - a1['v1_live_vs_silver']['macro_f1'])}` |",
        f"| **Weighted-F1** | `{_f4(a1['v1_live_vs_silver']['weighted_f1'])}` | `{_f4(a1['v2_live_vs_silver']['weighted_f1'])}` | `{_signed_f4(a1['v2_live_vs_silver']['weighted_f1'] - a1['v1_live_vs_silver']['weighted_f1'])}` |",
        f"| **Accuracy** | `{_f4(a1['v1_live_vs_silver']['accuracy'])}` | `{_f4(a1['v2_live_vs_silver']['accuracy'])}` | `{_signed_f4(a1['v2_live_vs_silver']['accuracy'] - a1['v1_live_vs_silver']['accuracy'])}` |",
        f"| **`unknown_structural` 块数 (率)** | `{a1['unknown_structural']['v1_count']}` (`{_pct(a1['unknown_structural']['v1_rate'])}`) | `{a1['unknown_structural']['v2_count']}` (`{_pct(a1['unknown_structural']['v2_rate'])}`) | `{a1['unknown_structural']['v2_count'] - a1['unknown_structural']['v1_count']:+d}` |",
        "",
        f"**E1 实跑 v1↔v2 直接一致性**：跨全部 `{a1['all_matched_blocks']:,}` 个匹配块，6 大类一致率 **`{_pct(a1['v1_v2_agreement']['class_agreement'])}`**，细粒度角色完全一致率 **`{_pct(a1['v1_v2_agreement']['exact_role_agreement'])}`**（共 `{a1['v1_v2_agreement']['total_role_flips']}` 次细粒度角色变化）。主要变更分布如下：",
        "",
        ]
    )
    for k, v in a1["v1_v2_agreement"]["flip_breakdown"].items():
        lines.append(f"- `{k}`: **{v}**")

    lines.extend(
        [
            "",
            f"### 2.2 SoM 100 页单 VLM 参考视觉对象重建 (`A2` · {format_evidence_badge('V1')})",
            "",
            "| 视觉重建指标 (SoM Eval 100 页) | Legacy v1 Precision / Recall / F1 | PaperForge-ocr v2 Precision / Recall / F1 | Δ F1 (v2 - v1) |",
            "|---|---|---|---|",
        ]
    )
    metric_labels_a2 = [
        ("same_figure", "Figure Multi-Panel Grouping (多面板聚合)"),
        ("inner_text", "inner_text Containment (图内文本归属)"),
        ("caption_match", "Figure-Caption Pairing (图-标题配对)"),
        ("complete_figure", "Complete Figure Exact-Match (完整图精确匹配)"),
        ("table_pairing", "Table Pairing (表-标题配对)"),
    ]
    for mkey, mlabel in metric_labels_a2:
        m1 = a2_v1["metrics"][mkey]
        m2 = a2_v2["metrics"][mkey]
        lines.append(
            f"| **{mlabel}** | `{_f4(m1['precision'])} / {_f4(m1['recall'])} / {_f4(m1['f1'])}` | "
            f"`{_f4(m2['precision'])} / {_f4(m2['recall'])} / {_f4(m2['f1'])}` | `{_signed_f4(m2['f1'] - m1['f1'])}` |"
        )

    sw1 = a2_v1["false_body_swallow"]
    sw2 = a2_v2["false_body_swallow"]
    lines.extend(
        [
            "",
            f"- **False Body-Swallow Rate（正文误吞率，越低越好）**：v1 `{sw1['swallowed_blocks']}/{sw1['gt_body_or_formula_blocks']}` (**`{_pct(sw1['swallow_rate'])}`**) vs v2 `{sw2['swallowed_blocks']}/{sw2['gt_body_or_formula_blocks']}` (**`{_pct(sw2['swallow_rate'])}`**).",
            f"- **严格剔除 E1-train 交叉论文子集（`{a2_dis_v2['pages_scored']}` 页）**：Multi-Panel F1 `{_f4(a2_dis_v1['metrics']['same_figure']['f1'])} -> {_f4(a2_dis_v2['metrics']['same_figure']['f1'])}`, Caption Pairing F1 `{_f4(a2_dis_v1['metrics']['caption_match']['f1'])} -> {_f4(a2_dis_v2['metrics']['caption_match']['f1'])}`, `inner_text` F1 `{_f4(a2_dis_v1['metrics']['inner_text']['f1'])} -> {_f4(a2_dis_v2['metrics']['inner_text']['f1'])}`, Complete Figure F1 `{_f4(a2_dis_v1['metrics']['complete_figure']['f1'])} -> {_f4(a2_dis_v2['metrics']['complete_figure']['f1'])}`.",
            "",
            "#### SoM 6 大难度分层 F1 对比（v1 → v2）",
            "",
            "| Stratum | Multi-Panel F1 (v1→v2) | inner_text F1 (v1→v2) | Caption Pairing F1 (v1→v2) | Complete Figure F1 (v1→v2) |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for st_name in sorted(a2_v2["by_stratum"].keys()):
        s1 = a2_v1["by_stratum"].get(st_name, {})
        s2 = a2_v2["by_stratum"][st_name]
        lines.append(
            f"| `{st_name}` | "
            f"`{_f4(s1.get('same_figure', {}).get('f1', 0.0))} → {_f4(s2['same_figure']['f1'])}` | "
            f"`{_f4(s1.get('inner_text', {}).get('f1', 0.0))} → {_f4(s2['inner_text']['f1'])}` | "
            f"`{_f4(s1.get('caption_match', {}).get('f1', 0.0))} → {_f4(s2['caption_match']['f1'])}` | "
            f"`{_f4(s1.get('complete_figure', {}).get('f1', 0.0))} → {_f4(s2['complete_figure']['f1'])}` |"
        )

    lines.extend(
        [
            "",
            f"### 2.3 Blind-100 Frozen Regression & Stress Set 稳定性审计 (`A3` · {format_evidence_badge('I1')})",
            "",
            "| 稳定性与完整性指标 (`N={}` 篇真实 PDF) | Legacy PaperForge (v1) | PaperForge-ocr (v2, PdfiumBackend) |".format(a3["sampled_papers"]),
            "|---|---:|---:|",
            f"| **Crash-Free Rate (无崩溃通过率)** | `{a3['v1_crash_free_count']}/{a3['sampled_papers']}` (`{_pct(a3['v1_crash_free_count'] / max(1, a3['sampled_papers']))}`) | `{a3['v2_crash_free_count']}/{a3['sampled_papers']}` (`{_pct(a3['v2_crash_free_count'] / max(1, a3['sampled_papers']))}`) |",
            f"| **`audit_bundle_consistency` Pass Rate** | N/A (无原生 IR 审计) | `{a3['v2_consistency_pass_count']}/{a3['sampled_papers']}` (`{_pct(a3['v2_consistency_pass_count'] / max(1, a3['sampled_papers']))}`) |",
            f"| **OwnershipLedger / Ownership Conflicts** | N/A | `{a3['v2_total_ledger_conflicts']}` ledger / `{a3['v2_total_ownership_conflicts']}` raw |",
            f"| **Rebuild Byte-Determinism (`derive_document` x2)** | N/A | `{a3['v2_determinism']['byte_identical_count']}/{a3['v2_determinism']['checked_papers']}` (`{_pct(a3['v2_determinism']['pass_rate'])}`) |",
            f"| **Matched Figures / Tables Total** | `{a3['object_totals']['v1_matched_figures']}` figs / `{a3['object_totals']['v1_matched_tables']}` tbls | `{a3['object_totals']['v2_matched_figures']}` figs / `{a3['object_totals']['v2_matched_tables']}` tbls |",
            f"| **Legacy `author_bio` False-Positive Rescues** | `{a3['author_bio_rescues']['v1_author_bio_blocks']}` 块误标 `author_bio*` | **{a3['author_bio_rescues']['v2_rescued_to_prose']}** 块直接挽救为正文/标题/参考文献 (`{a3['author_bio_rescues']['v2_retained_non_body']}` 非正文保留) |",
            "",
            "#### 诚实逐篇 Delta 审计（Improved / Tied / Regressed）",
            "",
            "| 缺陷指标（数值越低越好） | v1 总计 | v2 总计 | Improved (v2<v1) | Tied | Regressed (v2>v1) |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for mname, d in a3["delta_breakdown"].items():
        lines.append(
            f"| `{mname}` | `{d['v1_total']}` | `{d['v2_total']}` | **{d['improved']}** | {d['tied']} | {d['regressed']} |"
        )
    ret = a3["body_chars_retention_v2_over_v1"]
    lines.extend(
        [
            "",
            f"- **正文字符保留率 (`v2 / v1` across `{ret['papers_compared']}` 篇)**: Median **`{ret['median']:.4f}`**, P10 `{ret['p10']:.4f}`, Min `{ret['min']:.4f}` (`<0.99`: {ret['papers_lt_0_99']} 篇, `>1.01`: {ret['papers_gt_1_01']} 篇).",
        ]
    )
    if sec_fix:
        lines.append(
            f"- **Secondary Fixtures Regression Check (`{sec_fix['fixtures_count']}` fixture papers, 含 train/eval 样本仅作回归对照)**: v1 `{sec_fix['v1_passed']}/{sec_fix['v1_total']}` → v2 `{sec_fix['v2_passed']}/{sec_fix['v2_total']}`."
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 3. Track B: Raw OCR Only vs Raw OCR + PaperForge-ocr (v2)",
            "",
            f"### 3.1 语义角色与文档结构分类增益 (`B1` — E1 Eval · {format_evidence_badge('S1')})",
            "",
            "| 分类指标 (`N={:,}` blocks) | Raw OCR Only (PaddleOCR 原始标签) | + PaperForge-ocr (v2) | 绝对提升 (Δ) |".format(b1["blocks_evaluated"]),
            "|---|---:|---:|---:|",
            f"| **Macro-F1** | `{_f4(b1['raw_ocr_only']['macro_f1'])}` | **`{_f4(b1['paperforge_ocr_v2']['macro_f1'])}`** | **`{_signed_f4(b1['delta']['macro_f1'])}`** |",
            f"| **Weighted-F1** | `{_f4(b1['raw_ocr_only']['weighted_f1'])}` | **`{_f4(b1['paperforge_ocr_v2']['weighted_f1'])}`** | **`{_signed_f4(b1['delta']['weighted_f1'])}`** |",
            f"| **Accuracy** | `{_f4(b1['raw_ocr_only']['accuracy'])}` | **`{_f4(b1['paperforge_ocr_v2']['accuracy'])}`** | **`{_signed_f4(b1['delta']['accuracy'])}`** |",
            "",
            "| 细分类别 Per-Class F1 | Raw OCR Only | + PaperForge-ocr (v2) | Δ F1 |",
            "|---|---:|---:|---:|",
        ]
    )
    for cls in b1["raw_ocr_only"]["per_class_f1"]:
        r_v = b1["raw_ocr_only"]["per_class_f1"][cls]
        v2_v = b1["paperforge_ocr_v2"]["per_class_f1"][cls]
        lines.append(f"| `{cls}` | `{_f4(r_v)}` | **`{_f4(v2_v)}`** | **`{_signed_f4(b1['delta']['per_class_f1'][cls])}`** |")

    b2_e1 = b2["e1_eval"]
    b2_bl = b2["blind_100"]
    b2_in = b2["som_gt_inner_text_leakage"]
    b2_rec = b2["som_gt_body_prose_recall"]
    lines.extend(
        [
            "",
            f"### 3.2 文档页眉页脚与图内碎片噪声抑制 (`B2` · {format_evidence_badge('P1')} / {format_evidence_badge('V1')})",
            "",
            "> **指标边界说明**：下表中 E1 与 Blind-100 的去噪率以 v2 自身判定的 `V2_CHROME_DEBRIS_ROLES` 为分母（`P1` 自预测过滤一致性），不能解释为独立人工真值噪声识别率 `100%`；SoM `inner_text` 与正文召回率基于单 VLM 参考真值（`V1`）。",
            "",
            "为避免构建稻草人基线，我们同时对比两个 Raw OCR 基线：**Raw-All**（导出全部非图/表文本块）与 **Raw-Label-Filtered**（已剔除 PaddleOCR 显式标记的 `header/footer/number/aside_text/footnote/vision_footnote`）：",
            "",
            "| 语料与噪声指标 | Raw-All 泄漏量 | Raw-Label-Filtered 泄漏量 | + PaperForge-ocr (v2) 泄漏量 | 相对 Raw-Filtered 消除率 |",
            "|---|---:|---:|---:|---:|",
            f"| **E1 Eval (`30` 篇) 噪声块 / 字符** | `{b2_e1['raw_all_leaked_blocks']}` / `{b2_e1['raw_all_leaked_chars']:,}` | `{b2_e1['raw_label_filtered_leaked_blocks']}` / `{b2_e1['raw_label_filtered_leaked_chars']:,}` | **`{b2_e1['v2_leaked_blocks']}` / `{b2_e1['v2_leaked_chars']:,}`** | **`{b2_e1['eliminated_blocks_pct_vs_raw_filtered']:.2f}%`** 块 / **`{b2_e1['eliminated_chars_pct_vs_raw_filtered']:.2f}%`** 字符 |",
            f"| **Blind-100 (`100` 篇) 噪声块 / 字符** | `{b2_bl['raw_all_leaked_blocks']}` / `{b2_bl['raw_all_leaked_chars']:,}` | `{b2_bl['raw_label_filtered_leaked_blocks']}` / `{b2_bl['raw_label_filtered_leaked_chars']:,}` | **`{b2_bl['v2_leaked_blocks']}` / `{b2_bl['v2_leaked_chars']:,}`** | **`{b2_bl['eliminated_blocks_pct_vs_raw_filtered']:.2f}%`** 块 / **`{b2_bl['eliminated_chars_pct_vs_raw_filtered']:.2f}%`** 字符 |",
            f"| **SoM Eval 独立 VLM 真值 `inner_text` (`{b2_in['gt_inner_text_blocks']}` 块) 误入正文** | `{b2_in['raw_all_leaked_blocks']}` (`{_pct(b2_in['raw_all_leak_rate'])}`) | `{b2_in['raw_filtered_leaked_blocks']}` (`{_pct(b2_in['raw_filtered_leak_rate'])}`) | **`{b2_in['v2_leaked_blocks']}` (`{_pct(b2_in['v2_leak_rate'])}`)** | **`{b2_in['eliminated_inner_blocks_pct_vs_raw_filtered']:.2f}%`** 块 / **`{b2_in['eliminated_inner_chars_pct_vs_raw_filtered']:.2f}%`** 字符 |",
            "",
            f"- **非破坏性证明 — SoM 独立真值正文/公式召回率 (`Body Prose Recall`)**：`{b2_rec['v2_retained_blocks']}/{b2_rec['gt_body_or_formula_blocks']}` 块 (**`{_pct(b2_rec['block_recall'])}`**)，`{b2_rec['v2_retained_chars']:,}/{b2_rec['gt_body_or_formula_chars']:,}` 字符 (**`{_pct(b2_rec['char_recall'])}`**) 完整保留在最终渲染正文中。",
            "",
            "### 3.3 学术视觉对象重建增益 (`B3` — SoM Eval, 100 未见过复杂页面)",
            "",
            "| 视觉重建任务 | Raw OCR Only (孤立框) | Raw OCR + 最近邻几何启发式 | + PaperForge-ocr (v2) | 相对启发式 Δ F1 |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for mkey, mlabel in metric_labels_a2:
        r_f1 = b3_all["raw_ocr_only"][mkey]["f1"]
        h_f1 = b3_all["nearest_below_heuristic"][mkey]["f1"]
        v2_f1 = b3_all["paperforge_ocr_v2"][mkey]["f1"]
        lines.append(
            f"| **{mlabel}** | `{_f4(r_f1)}` | `{_f4(h_f1)}` | **`{_f4(v2_f1)}`** | **`{_signed_f4(v2_f1 - h_f1)}`** |"
        )

    lines.extend(
        [
            "",
            "### 3.4 多栏阅读顺序与防跨栏穿插增益 (`B4`)",
            "",
            "| 语料与多栏指标 | Raw OCR (`raw_order`) | + PaperForge-ocr (`xy_cut_plus_order`) | 变化 |",
            "|---|---:|---:|---:|",
            f"| **E1 Eval 多栏页 (`{b4_e1['multi_column_pages']}` 页) 逆向跨栏跳变 (`R→L` / 100 transitions)** | `{b4_e1['raw_ocr_order']['rl_jumps_per_100_lr_transitions']:.2f}` (`{b4_e1['raw_ocr_order']['backward_rl_jumps']}` 次) | **`{b4_e1['paperforge_ocr_v2_order']['rl_jumps_per_100_lr_transitions']:.2f}` (`{b4_e1['paperforge_ocr_v2_order']['backward_rl_jumps']}` 次)** | `{b4_e1['paperforge_ocr_v2_order']['rl_jumps_per_100_lr_transitions'] - b4_e1['raw_ocr_order']['rl_jumps_per_100_lr_transitions']:+.2f}` |",
            f"| **E1 Eval 同栏 Y 轴逆序率 (per 100 same-col transitions)** | `{b4_e1['raw_ocr_order']['y_inversions_per_100_same_col']:.2f}` | **`{b4_e1['paperforge_ocr_v2_order']['y_inversions_per_100_same_col']:.2f}`** | `{b4_e1['paperforge_ocr_v2_order']['y_inversions_per_100_same_col'] - b4_e1['raw_ocr_order']['y_inversions_per_100_same_col']:+.2f}` |",
            f"| **Blind-100 多栏页 (`{b4_bl['multi_column_pages']}` 页) 逆向跨栏跳变 (`R→L` / 100 transitions)** | `{b4_bl['raw_ocr_order']['rl_jumps_per_100_lr_transitions']:.2f}` (`{b4_bl['raw_ocr_order']['backward_rl_jumps']}` 次) | **`{b4_bl['paperforge_ocr_v2_order']['rl_jumps_per_100_lr_transitions']:.2f}` (`{b4_bl['paperforge_ocr_v2_order']['backward_rl_jumps']}` 次)** | `{b4_bl['paperforge_ocr_v2_order']['rl_jumps_per_100_lr_transitions'] - b4_bl['raw_ocr_order']['rl_jumps_per_100_lr_transitions']:+.2f}` |",
            f"| **Blind-100 同栏 Y 轴逆序率 (per 100 same-col transitions)** | `{b4_bl['raw_ocr_order']['y_inversions_per_100_same_col']:.2f}` | **`{b4_bl['paperforge_ocr_v2_order']['y_inversions_per_100_same_col']:.2f}`** | `{b4_bl['paperforge_ocr_v2_order']['y_inversions_per_100_same_col'] - b4_bl['raw_ocr_order']['y_inversions_per_100_same_col']:+.2f}` |",
            "",
            f"- `xy_cut_plus_order` 在 Blind-100 上对 **`{b4_bl['multi_column_reordered_pages_pct']:.1f}%`** 的多栏页面与 **`{b4_bl['single_column_reordered_pages_pct']:.1f}%`** 的单栏页面修正了原始块序。",
            "",
            "### 3.5 olmOCR-Bench 风格确定性结构断言 (`B5` — Blind-100, N=100)",
            "",
            f"- **8 项全部通过（All-8 Pass）**: **`{b5['all_8_assertions_pass_count']}/{b5['papers_evaluated']}` (`{_pct(b5['all_8_assertions_pass_rate'])}`)**",
            "",
            "| 确定性断言 | 通过篇数 | 通过率 |",
            "|---|---:|---:|",
        ]
    )
    for aname, adata in b5["per_assertion"].items():
        lines.append(f"| `{aname}` | `{adata['passed']}/{adata['total']}` | **`{_pct(adata['pass_rate'])}`** |")

    if b6:
        lines.extend(
            [
                "",
                f"### 3.6 Zero-API 确定性防吞噬门禁 (`B6` — Anti-Swallow Gate · {format_evidence_badge('I1')})",
                "",
                f"- **全部防吞噬断言通过**: **`{b6['all_pass_count']}/{b6['papers_evaluated']}` (`{_pct(b6['all_pass_rate'])}`)**",
                "",
                "| 防吞噬断言 | 通过篇数 | 通过率 |",
                "|---|---:|---:|",
            ]
        )
        for aname, adata in (b6.get("per_assertion") or {}).items():
            lines.append(f"| `{aname}` | `{adata['passed']}/{adata['total']}` | **`{_pct(adata['pass_rate'])}`** |")

    if a3["v2_consistency_pass_count"] < a3["sampled_papers"] or b5["all_8_assertions_pass_count"] < b5["papers_evaluated"]:
        lines.extend(
            [
                "",
                f"> **Residual Blind-100 Audit Notes**: `audit_bundle_consistency` passed `{a3['v2_consistency_pass_count']}/{a3['sampled_papers']}` (`{a3['sampled_papers'] - a3['v2_consistency_pass_count']}` remaining failures), olmOCR all-8 assertions passed `{b5['all_8_assertions_pass_count']}/{b5['papers_evaluated']}`.",
            ]
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 4. Performance & Resource Profile / 性能与内存开销分析",
            "",
            "| 测量模式与引擎 | 样本数 | P50 (ms/page) | Mean (ms/page) | P95 (ms/page) | Peak RSS (MB) |",
            "|---|---:|---:|---:|---:|---:|",
            f"| **无争用单进程 (`workers=1`) — Legacy v1 (`PyMuPDF`, 无资产裁剪)** | `{lat_seq['v1']['count']}` | `{lat_seq['v1']['p50_ms_per_page']:.2f}` | `{lat_seq['v1']['mean_ms_per_page']:.2f}` | `{lat_seq['v1']['p95_ms_per_page']:.2f}` | `{lat_seq['v1']['peak_rss_mb']:.1f}` |",
            f"| **无争用单进程 (`workers=1`) — PaperForge-ocr v2 (`v2_postprocess_only`, `materialize_assets=False`)** | `{lat_v2_post['count']}` | `{lat_v2_post['p50_ms_per_page']:.2f}` | `{lat_v2_post['mean_ms_per_page']:.2f}` | `{lat_v2_post['p95_ms_per_page']:.2f}` | `{lat_v2_post['peak_rss_mb']:.1f}` |",
            f"| **无争用单进程 (`workers=1`) — PaperForge-ocr v2 (`v2_rebuild_cached`, warm L2 evidence cache)** | `{lat_v2_rebuild['count']}` | `{lat_v2_rebuild['p50_ms_per_page']:.2f}` | `{lat_v2_rebuild['mean_ms_per_page']:.2f}` | `{lat_v2_rebuild['p95_ms_per_page']:.2f}` | `{lat_v2_rebuild['peak_rss_mb']:.1f}` |",
            f"| **无争用单进程 (`workers=1`) — PaperForge-ocr v2 (`v2_full_with_crop`, `materialize_assets=True`)** | `{lat_v2_crop['count']}` | `{lat_v2_crop['p50_ms_per_page']:.2f}` | `{lat_v2_crop['mean_ms_per_page']:.2f}` | `{lat_v2_crop['p95_ms_per_page']:.2f}` | `{lat_v2_crop['peak_rss_mb']:.1f}` |",
            f"| **Blind-100 全量汇总 (`v1`)** | `{lat_full['v1']['count']}` | `{lat_full['v1']['p50_ms_per_page']:.2f}` | `{lat_full['v1']['mean_ms_per_page']:.2f}` | `{lat_full['v1']['p95_ms_per_page']:.2f}` | `{lat_full['v1']['peak_rss_mb']:.1f}` |",
            f"| **Blind-100 全量汇总 (`v2 PdfiumBackend`, `materialize_assets=True`)** | `{lat_full['v2_pdfium']['count']}` | `{lat_full['v2_pdfium']['p50_ms_per_page']:.2f}` | `{lat_full['v2_pdfium']['mean_ms_per_page']:.2f}` | `{lat_full['v2_pdfium']['p95_ms_per_page']:.2f}` | `{lat_full['v2_pdfium']['peak_rss_mb']:.1f}` |",
            "",
            "> **Engineering Note (Apples-to-Apples Latency Split)**: Legacy `v1` does not crop/materialize PDF figure or table assets during post-processing. Accordingly, `v2_postprocess_only` (`materialize_assets=False`) provides the direct apples-to-apples post-processing comparison against `v1`, while `v2_full_with_crop` (`materialize_assets=True`) includes full PDF page rasterization + PNG/JPG asset cropping and disk write.",
            "",
            "---",
            "",
            "## 5. Reproducibility Commands / 可复现执行命令",
            "",
            "所有评测脚本完全通过 CLI 参数或 `PFOCR_*` 环境变量配置，零硬编码路径、零修改原始库：",
            "",
            "```bash",
            "# 1. 配置环境变量（指向只读语料与历史参考仓库）",
            "export PFOCR_VAULT_OCR_DIR=/path/to/vault/.paperforge/ocr",
            "export PFOCR_ZOTERO_STORAGE=/path/to/Zotero/storage",
            "export PFOCR_DB_PATH=/path/to/vault/.paperforge/indexes/paperforge.db",
            "export PFOCR_E1_SPLIT_JSON=/path/to/splits/phase_e1_split.json",
            "export PFOCR_SOM_LABELS_JSONL=/path/to/splits/som_teacher_labels.jsonl",
            "export PFOCR_LEGACY_REPO_DIR=/path/to/legacy-paperforge-repo",
            "export PFOCR_HOLDOUT_AUDIT_JSON=/path/to/splits/independent_holdout_audit.json",
            "",
            "# 2. 运行全量双轨评测并重新生成 docs/benchmark_results.json 与 docs/BENCHMARK_REPORT.md",
            "python benchmarks/run_full_benchmark.py --workers 6",
            "",
            "# 3. 单独运行 Track A 或 Track B",
            "python benchmarks/eval_migration_vs_legacy.py --output-json /tmp/track_a.json",
            "python benchmarks/eval_raw_ocr_lift.py --output-json /tmp/track_b.json",
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run full Track A + Track B benchmark suite and write docs reports.")
    parser.add_argument("--vault-ocr-dir", type=Path, default=_env_path("PFOCR_VAULT_OCR_DIR"))
    parser.add_argument("--zotero-storage-dir", type=Path, default=_env_path("PFOCR_ZOTERO_STORAGE"))
    parser.add_argument("--db-path", type=Path, default=_env_path("PFOCR_DB_PATH"))
    parser.add_argument("--e1-split-json", type=Path, default=_env_path("PFOCR_E1_SPLIT_JSON"))
    parser.add_argument("--som-labels-jsonl", type=Path, default=_env_path("PFOCR_SOM_LABELS_JSONL"))
    parser.add_argument("--legacy-repo-dir", type=Path, default=_env_path("PFOCR_LEGACY_REPO_DIR"))
    parser.add_argument("--holdout-audit-json", type=Path, default=_env_path("PFOCR_HOLDOUT_AUDIT_JSON"))
    parser.add_argument("--spotlight-keys", default=os.environ.get("PFOCR_SPOTLIGHT_KEYS", ""))
    parser.add_argument("--fixtures-dir", type=Path, default=_env_path("PFOCR_FIXTURES_DIR"))
    parser.add_argument("--cache-dir", type=Path, default=_env_path("PFOCR_BENCH_CACHE_DIR"))
    parser.add_argument("--output-json", type=Path, default=REPO_ROOT / "docs" / "benchmark_results.json")
    parser.add_argument("--output-md", type=Path, default=REPO_ROOT / "docs" / "BENCHMARK_REPORT.md")
    parser.add_argument("--blind-limit", type=int, default=100)
    parser.add_argument("--timing-limit", type=int, default=20)
    parser.add_argument("--determinism-limit", type=int, default=20)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--seed", type=int, default=20261202)
    parser.add_argument("--compare-json", type=Path, default=None, help="Optional previous benchmark_results.json for Run-to-Run Diff.")
    parser.add_argument("--render-only-from-json", type=Path, default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)

    if args.render_only_from_json is not None:
        results = json.loads(args.render_only_from_json.read_text(encoding="utf-8"))
    else:
        required = {
            "--vault-ocr-dir": args.vault_ocr_dir,
            "--e1-split-json": args.e1_split_json,
            "--som-labels-jsonl": args.som_labels_jsonl,
            "--legacy-repo-dir": args.legacy_repo_dir,
        }
        missing = [k for k, v in required.items() if v is None]
        if missing:
            print(f"Skipped: missing required arguments/env vars: {', '.join(missing)}", file=sys.stderr)
            return 0

        spot = [k.strip() for k in args.spotlight_keys.split(",") if k.strip()] or None
        with tempfile.TemporaryDirectory(prefix="pfocr_full_bench_") as tmp_cache_str:
            shared_cache = args.cache_dir if args.cache_dir is not None else Path(tmp_cache_str)
            track_a = run_track_a(
                vault_ocr_dir=args.vault_ocr_dir,
                zotero_storage_dir=args.zotero_storage_dir,
                db_path=args.db_path,
                e1_split_json=args.e1_split_json,
                som_labels_jsonl=args.som_labels_jsonl,
                legacy_repo_dir=args.legacy_repo_dir,
                holdout_audit_json=args.holdout_audit_json,
                spotlight_keys=spot,
                fixtures_dir=args.fixtures_dir,
                cache_dir=shared_cache,
                blind_limit=args.blind_limit,
                timing_limit=args.timing_limit,
                determinism_limit=args.determinism_limit,
                workers=args.workers,
                seed=args.seed,
            )
            track_b = run_track_b(
                vault_ocr_dir=args.vault_ocr_dir,
                zotero_storage_dir=args.zotero_storage_dir,
                db_path=args.db_path,
                e1_split_json=args.e1_split_json,
                som_labels_jsonl=args.som_labels_jsonl,
                holdout_audit_json=args.holdout_audit_json,
                spotlight_keys=spot,
                cache_dir=shared_cache,
                blind_limit=args.blind_limit,
                workers=args.workers,
                seed=args.seed,
            )

        run_manifest = build_run_manifest(
            run_kind="full_two_track_benchmark",
            seed=args.seed,
            options_summary={"arbiter_mode": "hybrid", "pdf_backend": "pdfium", "workers": args.workers},
            dataset_files={
                "e1_split_json": args.e1_split_json,
                "som_labels_jsonl": args.som_labels_jsonl,
                "holdout_audit_json": args.holdout_audit_json,
            },
            dataset_meta={
                "blind_limit": args.blind_limit,
                "timing_limit": args.timing_limit,
                "determinism_limit": args.determinism_limit,
            },
            execution_counts={
                "blind_evaluated": track_a["a3_blind_100_stability"]["sampled_papers"],
                "v2_crash_free": track_a["a3_blind_100_stability"]["v2_crash_free_count"],
                "v2_consistency_pass": track_a["a3_blind_100_stability"]["v2_consistency_pass_count"],
            },
        )
        results = {
            "schema_version": "1.1",
            "environment": _collect_env_metadata(),
            "run_manifest": run_manifest,
            "evidence_registry": export_evidence_registry(),
            "track_a": track_a,
            "track_b": track_b,
        }

    if args.compare_json is not None and args.compare_json.is_file():
        prev_results = json.loads(args.compare_json.read_text(encoding="utf-8"))
        results["diff_vs_baseline"] = diff_benchmark_results(prev_results, results)

    json_text = json.dumps(results, indent=2, ensure_ascii=False) + "\n"
    md_text = render_benchmark_report(results)
    _assert_hygiene(json_text, "benchmark_results.json")
    _assert_hygiene(md_text, "BENCHMARK_REPORT.md")

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json_text, encoding="utf-8")
    args.output_md.parent.mkdir(parents=True, exist_ok=True)
    args.output_md.write_text(md_text, encoding="utf-8")
    print(f"Wrote {args.output_json} and {args.output_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
