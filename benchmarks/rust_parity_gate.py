"""Automated Phase R0-R4 Rust-vs-Python Parity & Speedup Gate for PaperForge-ocr.

Zero-extra-dependency standalone CLI (uses Python stdlib + PaperForge-ocr's own runtime
packages when executing parity checks). Auto-discovers `paperforge-ocr-rs`, `pdfium`,
`onnxruntime`, and the built-in model bundle, then executes stage-by-stage shadow parity
and timing benchmarks:

  - R0: `doctor`, `xy_cut_plus` 100% order parity, `decode_macro_zones` 100% zone parity,
        `compute_result_hash` byte-exact parity, and 50-page batch speedup.
  - R1: `shadow-evidence` page/span/vector parity, Python vs Rust extract `ms/pg`,
        and PFEC binary cache vs JSON reload latency & size reduction.
  - R2: `shadow-arbiter` 119-key `.npz` load, `max_abs_diff <= 1e-5` across all 15 heads
        (plus PCA, TF-IDF/SVD, MC stacker, RoIAlign), and end-to-end MobileNetV3-Small
        vision pipeline (`min_cos >= 0.999`, stage timings & speedup).
  - R3: `shadow-assoc` (grouping + caption + conflict + writeback) and `shadow-export`
        (GFM/Obsidian markdown + inner_text non-leakage + atomic bundle + byte-exact hash).
  - R4: End-to-end `paperforge-ocr-rs parse` + `rebuild` on real PDFs/bundles,
        20/20 byte-identical `result-hash.txt` determinism, `consistency_passed == true`,
        cold `parse` ms/pg & warm `rebuild` ms/pg timings, plus corpus cutover thresholds.

Example usage:
  python benchmarks/rust_parity_gate.py --synthetic
  python benchmarks/rust_parity_gate.py --json-out rust/target/parity_gate.json
  python benchmarks/rust_parity_gate.py --pdfs build/promo_cache/attn_sub.pdf --stages r0,r1,r2
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import shutil
import subprocess
import sys
import time
import uuid
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if SRC_ROOT.is_dir() and str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

DEFAULT_MODEL_DIR = REPO_ROOT / "src" / "paperforge_ocr" / "arbiter" / "models"
DEFAULT_PROMO_DIR = REPO_ROOT / "build" / "promo_cache"
DEFAULT_TARGET_DIR = REPO_ROOT / "target"
DEFAULT_TMP_DIR = REPO_ROOT / "rust" / "target" / "gate_tmp"
DEFAULT_BENCH_JSON = REPO_ROOT / "docs" / "benchmark_results.json"

RUST_BIN_CANDIDATES = (
    REPO_ROOT / "rust" / "target" / "release" / "paperforge-ocr-rs.exe",
    REPO_ROOT / "rust" / "target" / "release" / "paperforge-ocr-rs",
    REPO_ROOT / "rust" / "target" / "debug" / "paperforge-ocr-rs.exe",
    REPO_ROOT / "rust" / "target" / "debug" / "paperforge-ocr-rs",
)

LGBM_HEAD_NAMES = (
    "asset_is_table_geom",
    "asset_is_table_vis",
    "asset_real_fig_geom",
    "asset_real_fig_vis",
    "caption_match_geom",
    "caption_match_vis",
    "inner_text_geom",
    "inner_text_vis",
    "same_figure_geom",
    "same_figure_vis",
    "table_caption_match_geom",
    "table_caption_match_vis",
)
MLP_HEAD_NAMES = ("seam1_role", "seam1_meta_callout")
PCA_HEAD_NAMES = (
    "asset_is_table",
    "asset_real_fig",
    "caption_match",
    "inner_text",
    "same_figure",
    "table_caption_match",
)

R4_BASELINE_FALLBACK = {
    "e1_macro_f1": 0.9768,
    "chrome_suppression_pct": 100.0,
    "complete_figure_f1": 0.6381,
    "table_pairing_f1": 0.6341,
    "blind_rl_jumps": 0.55,
    "crash_free": "100/100",
    "byte_determinism": "20/20",
}


# ---------------------------------------------------------------------------
# Result schema
# ---------------------------------------------------------------------------


@dataclass
class CheckResult:
    name: str
    status: str  # PASS | FAIL | SKIP | PENDING
    detail: str
    metrics: dict[str, Any] = field(default_factory=dict)


@dataclass
class StageReport:
    stage: str
    title: str
    status: str  # PASS | FAIL | SKIP
    elapsed_ms: float
    checks: list[CheckResult] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Discovery & subprocess helpers
# ---------------------------------------------------------------------------


def discover_rust_bin(override: str | None = None) -> Path | None:
    if override:
        p = Path(override)
        return p if p.is_file() else None
    env_bin = os.environ.get("PAPERFORGE_OCR_RS_BIN")
    if env_bin:
        p = Path(env_bin)
        if p.is_file():
            return p
    for cand in RUST_BIN_CANDIDATES:
        if cand.is_file():
            return cand
    which = shutil.which("paperforge-ocr-rs")
    if which:
        return Path(which)
    cargo_toml = REPO_ROOT / "rust" / "Cargo.toml"
    if cargo_toml.is_file() and shutil.which("cargo"):
        try:
            meta = json.loads(
                subprocess.check_output(
                    [
                        "cargo",
                        "metadata",
                        "--no-deps",
                        "--format-version",
                        "1",
                        "--manifest-path",
                        str(cargo_toml),
                    ],
                    text=True,
                    encoding="utf-8",
                    stderr=subprocess.DEVNULL,
                )
            )
            tdir = Path(meta["target_directory"])
            for profile in ("release", "debug"):
                for name in ("paperforge-ocr-rs.exe", "paperforge-ocr-rs"):
                    cand = tdir / profile / name
                    if cand.is_file():
                        return cand
        except (OSError, subprocess.SubprocessError, KeyError, ValueError):
            pass
    return None


def discover_pdfium_lib(override: str | None = None) -> Path | None:
    if override:
        p = Path(override)
        return p if p.is_file() else None
    try:
        import pypdfium2_raw
    except ImportError:
        return None
    pkg_dir = Path(pypdfium2_raw.__file__).resolve().parent
    for name in ("pdfium.dll", "libpdfium.so", "libpdfium.dylib"):
        cand = pkg_dir / name
        if cand.is_file():
            return cand
    return None


def discover_ort_lib(override: str | None = None) -> Path | None:
    if override:
        p = Path(override)
        return p if p.is_file() else None
    try:
        import onnxruntime
    except ImportError:
        return None
    capi_dir = Path(onnxruntime.__file__).resolve().parent / "capi"
    for name in ("onnxruntime.dll", "libonnxruntime.so", "libonnxruntime.dylib"):
        cand = capi_dir / name
        if cand.is_file():
            return cand
    return None


def discover_model_dir(override: str | None = None) -> Path | None:
    p = Path(override) if override else DEFAULT_MODEL_DIR
    if p.is_dir() and (p / "ocr_arbiter_heads.npz").is_file():
        return p
    return None


def run_rs(bin_path: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [str(bin_path), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        cwd=str(REPO_ROOT),
        check=check,
    )


def detect_subcommands(bin_path: Path) -> tuple[set[str], str]:
    proc = run_rs(bin_path, "--help", check=False)
    help_text = (proc.stdout or "") + "\n" + (proc.stderr or "")
    subcmds = set(re.findall(r"paperforge-ocr-rs\s+([a-z][a-z0-9_-]*)", help_text))
    return subcmds, help_text.strip()


def discover_default_pdfs() -> list[Path]:
    if not DEFAULT_PROMO_DIR.is_dir():
        return []
    return sorted(p for p in DEFAULT_PROMO_DIR.glob("*.pdf") if p.is_file())


def discover_default_bundles() -> list[Path]:
    if not DEFAULT_TARGET_DIR.is_dir():
        return []
    bundles: list[Path] = []
    for cand in sorted(DEFAULT_TARGET_DIR.glob("*_direct_check")):
        if cand.is_dir() and (cand / "result-hash.txt").is_file():
            bundles.append(cand)
    return bundles


def _safe_rmtree(path: Path, retries: int = 4) -> None:
    for attempt in range(retries):
        if not path.exists():
            return
        try:
            shutil.rmtree(path)
            return
        except OSError:
            if attempt + 1 < retries:
                time.sleep(0.05 * (attempt + 1))


def _load_r4_baselines(path: Path) -> dict[str, Any]:
    out = dict(R4_BASELINE_FALLBACK)
    if not path.is_file():
        return out
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        ta = data.get("track_a", {})
        tb = data.get("track_b", {})

        v2_e1 = ta.get("a1_e1_role_classification", {}).get("v2_live_vs_silver", {})
        if "macro_f1" in v2_e1:
            out["e1_macro_f1"] = float(v2_e1["macro_f1"])

        som_v2 = ta.get("a2_som_visual_objects", {}).get("all_100_pages", {}).get("v2", {}).get("metrics", {})
        if "complete_figure" in som_v2 and "f1" in som_v2["complete_figure"]:
            out["complete_figure_f1"] = float(som_v2["complete_figure"]["f1"])
        if "table_pairing" in som_v2 and "f1" in som_v2["table_pairing"]:
            out["table_pairing_f1"] = float(som_v2["table_pairing"]["f1"])

        b2 = tb.get("b2_noise_suppression", {})
        if isinstance(b2, dict):
            blind_elim = b2.get("blind100", {}).get("block_elimination_rate_vs_filtered")
            if isinstance(blind_elim, (int, float)):
                out["chrome_suppression_pct"] = round(float(blind_elim) * 100.0, 2)

        b4 = tb.get("b4_reading_order", {})
        if isinstance(b4, dict):
            blind_rl = b4.get("blind100", {}).get("after_xy_cut_plus", {}).get("rl_jumps_per_100")
            if isinstance(blind_rl, (int, float)):
                out["blind_rl_jumps"] = float(blind_rl)

        a3 = ta.get("a3_blind100_engineering", {})
        if isinstance(a3, dict):
            v2_a3 = a3.get("v2", {})
            cf = v2_a3.get("crash_free_count")
            n_tot = v2_a3.get("papers_total")
            if cf is not None and n_tot is not None:
                out["crash_free"] = f"{cf}/{n_tot}"
            det = v2_a3.get("byte_determinism", {})
            if det.get("passed") is not None and det.get("tested") is not None:
                out["byte_determinism"] = f"{det['passed']}/{det['tested']}"
    except (OSError, ValueError, TypeError, KeyError):
        pass
    return out


# ---------------------------------------------------------------------------
# Synthetic fixtures (layout, macro-zone, PDF 1.4)
# ---------------------------------------------------------------------------


def _blk(
    block_id: str,
    bbox: list[float] | None,
    *,
    role: str = "body_paragraph",
    role_candidate: str | None = None,
    raw_label: str = "text",
    text: str = "",
    page: int = 1,
    marker_type: str | None = None,
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "block_id": block_id,
        "page": page,
        "bbox": bbox,
        "role": role,
        "raw_label": raw_label,
        "text": text,
    }
    if role_candidate is not None:
        row["role_candidate"] = role_candidate
    if marker_type is not None:
        row["marker_signature"] = {"type": marker_type}
    return row


def _to_rs_block(b: dict[str, Any]) -> dict[str, Any]:
    marker_sig = b.get("marker_signature")
    marker_type = marker_sig.get("type") if isinstance(marker_sig, dict) else None
    return {
        "block_id": b["block_id"],
        "page": b.get("page", 1),
        "bbox": b.get("bbox"),
        "role": b.get("role", ""),
        "role_candidate": b.get("role_candidate"),
        "raw_label": b.get("raw_label", ""),
        "text": b.get("text", ""),
        "marker_type": marker_type,
    }


def _build_layout_cases() -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = [
        {
            "case_id": "single_col",
            "page_width": 1.0,
            "page_height": 1.0,
            "v_rules": [],
            "blocks": [
                _blk("ftr", [0.1, 0.94, 0.9, 0.98], role="page_footer"),
                _blk("p3", [0.1, 0.65, 0.9, 0.85]),
                _blk("p1", [0.1, 0.12, 0.9, 0.30]),
                _blk("hdr", [0.1, 0.02, 0.9, 0.06], role="page_header"),
                _blk("p2", [0.1, 0.36, 0.9, 0.58]),
            ],
        },
        {
            "case_id": "two_col_spanning",
            "page_width": 1.0,
            "page_height": 1.0,
            "v_rules": [],
            "blocks": [
                _blk("hdr", [0.05, 0.01, 0.95, 0.04], raw_label="header"),
                _blk("title", [0.08, 0.07, 0.92, 0.15], role="paper_title"),
                _blk("r1", [0.53, 0.20, 0.92, 0.35]),
                _blk("l1", [0.08, 0.20, 0.47, 0.35]),
                _blk("r2", [0.53, 0.38, 0.92, 0.48]),
                _blk("l2", [0.08, 0.38, 0.47, 0.48]),
                _blk("mid_h", [0.22, 0.52, 0.78, 0.56], role="section_heading"),
                _blk("r3", [0.53, 0.60, 0.92, 0.86]),
                _blk("l3", [0.08, 0.60, 0.47, 0.86]),
                _blk("ftr", [0.05, 0.93, 0.95, 0.97], raw_label="footer"),
            ],
        },
        {
            "case_id": "three_col",
            "page_width": 1.0,
            "page_height": 1.0,
            "v_rules": [],
            "blocks": [
                _blk("c3_1", [0.69, 0.18, 0.94, 0.48]),
                _blk("c2_2", [0.37, 0.52, 0.63, 0.86]),
                _blk("c1_1", [0.06, 0.18, 0.31, 0.48]),
                _blk("c3_2", [0.69, 0.52, 0.94, 0.86]),
                _blk("c1_2", [0.06, 0.52, 0.31, 0.86]),
                _blk("c2_1", [0.37, 0.18, 0.63, 0.48]),
                _blk("top", [0.06, 0.06, 0.94, 0.13], role="section_heading"),
            ],
        },
        {
            "case_id": "centered_narrow_heading",
            "page_width": 1.0,
            "page_height": 1.0,
            "v_rules": [],
            "blocks": [
                _blk("centered", [0.35, 0.10, 0.65, 0.14], role="section_heading"),
                _blk("l1", [0.08, 0.22, 0.46, 0.45]),
                _blk("r1", [0.54, 0.22, 0.92, 0.45]),
                _blk("l2", [0.08, 0.50, 0.46, 0.78]),
                _blk("r2", [0.54, 0.50, 0.92, 0.78]),
            ],
        },
        {
            "case_id": "pixel_tight_gutter",
            "page_width": 1000.0,
            "page_height": 1400.0,
            "v_rules": [],
            "blocks": [
                _blk("r1", [504.0, 120.0, 940.0, 500.0]),
                _blk("l2", [60.0, 540.0, 496.0, 1100.0]),
                _blk("l1", [60.0, 120.0, 496.0, 500.0]),
                _blk("r2", [504.0, 540.0, 940.0, 1100.0]),
                _blk("hdr", [60.0, 15.0, 940.0, 60.0], role="page_header"),
                _blk("ftr_num", [480.0, 1320.0, 520.0, 1350.0], raw_label="number"),
            ],
        },
        {
            "case_id": "v_rule_split",
            "page_width": 1.0,
            "page_height": 1.0,
            "v_rules": [[0.50, 0.15, 0.501, 0.88]],
            "blocks": [
                _blk("r1", [0.505, 0.18, 0.90, 0.45]),
                _blk("l1", [0.10, 0.18, 0.495, 0.45]),
                _blk("r2", [0.505, 0.50, 0.90, 0.82]),
                _blk("l2", [0.10, 0.50, 0.495, 0.82]),
            ],
        },
    ]

    dense_blocks: list[dict[str, Any]] = [
        _blk("nobox_1", None),
        _blk("chrome_nobox", None, role="noise"),
        _blk("hdr_a", [0.1, 0.02, 0.4, 0.05], role="page_header"),
        _blk("hdr_b", [0.1, 0.02, 0.4, 0.05], role="watermark"),
    ]
    for i in range(18):
        x0 = 0.05 + (i % 6) * 0.155
        y0 = 0.15 + (i // 6) * 0.22
        dense_blocks.append(_blk(f"d_{i}", [x0, y0, x0 + 0.145, y0 + 0.20]))
    cases.append(
        {
            "case_id": "dense_with_nobox_and_ties",
            "page_width": 1.0,
            "page_height": 1.0,
            "v_rules": [],
            "blocks": dense_blocks,
        }
    )

    rng = random.Random(20261220)
    for seed_i in range(20):
        pw = 1.0 if seed_i % 2 == 0 else 1200.0
        ph = 1.0 if seed_i % 2 == 0 else 1600.0
        blocks: list[dict[str, Any]] = []
        n = rng.randint(6, 28)
        for j in range(n):
            col = rng.choice([0, 1, 2])
            if col == 0:
                x0, x1 = rng.uniform(0.05, 0.12), rng.uniform(0.40, 0.485)
            elif col == 1:
                x0, x1 = rng.uniform(0.515, 0.58), rng.uniform(0.86, 0.95)
            else:
                x0, x1 = rng.uniform(0.06, 0.20), rng.uniform(0.80, 0.94)
            y0 = rng.uniform(0.02, 0.90)
            y1 = min(0.98, y0 + rng.uniform(0.02, 0.12))
            role = rng.choice(
                [
                    "body_paragraph",
                    "body_paragraph",
                    "body_paragraph",
                    "section_heading",
                    "page_header",
                    "page_footer",
                ]
            )
            blocks.append(_blk(f"r_{seed_i}_{j}", [x0 * pw, y0 * ph, x1 * pw, y1 * ph], role=role))
        rng.shuffle(blocks)
        cases.append(
            {
                "case_id": f"rand_{seed_i}",
                "page_width": pw,
                "page_height": ph,
                "v_rules": [[0.50, 0.10, 0.501, 0.90]] if seed_i % 5 == 0 else [],
                "blocks": blocks,
            }
        )
    return cases


def _build_zone_cases() -> list[dict[str, Any]]:
    return [
        {
            "case_id": "standard_flow_with_appendix",
            "chrome_keys": [[1, "hdr"]],
            "ref_start_page": 4,
            "has_cover_p1": None,
            "blocks": [
                _blk("hdr", None, role="page_header", page=1, text="Journal Header"),
                _blk("t", None, role="paper_title", raw_label="doc_title", page=1, text="Novel Imaging Study"),
                _blk("a", None, role="authors", page=1, text="Alice Smith, Bob Lee"),
                _blk("abs_h", None, role="abstract_heading", raw_label="abstract", page=1, text="Abstract"),
                _blk("abs_b", None, role="abstract_body", page=1, text="Background and methods."),
                _blk("intro_h", None, role="section_heading", page=1, text="1. Introduction"),
                _blk("intro_b", None, role="body_paragraph", page=2, text="We studied a cohort."),
                _blk("meth_h", None, role="body_paragraph", page=2, text="Methods"),
                _blk("meth_p", None, role="body_paragraph", page=3, text="Statistical analysis used R."),
                _blk("ref_h", None, role="reference_heading", page=4, text="References"),
                _blk("ref_1", None, role="reference_item", raw_label="reference", page=4, text="[1] Doe et al. 2022."),
                _blk("ref_2", None, role="reference_item", raw_label="reference", page=4, text="[2] Roe et al. 2023."),
                _blk("app_h", None, role="backmatter_heading", page=5, text="Appendix A"),
                _blk("app_b", None, role="body_paragraph", page=5, text="Supplementary derivations."),
                _blk("app_b2", None, role="body_paragraph", page=5, text="Additional ablation table."),
            ],
        },
        {
            "case_id": "cover_page_preproof",
            "chrome_keys": [],
            "ref_start_page": 3,
            "has_cover_p1": None,
            "blocks": [
                _blk("cov", None, role="frontmatter_noise", page=1, text="Journal Pre-proof", marker_type="preproof_marker"),
                _blk("ttl", None, role="paper_title", page=2, text="Preproof Title"),
                _blk("abs", None, role="unknown_structural", role_candidate="abstract_body", page=2, text="Summary"),
                _blk("bg", None, role="body_paragraph", page=2, text="Background"),
                _blk("body", None, role="body_paragraph", page=3, text="Results are strong."),
                _blk("refs", None, role="body_paragraph", page=3, text="References"),
                _blk("r1", None, role="reference_item", page=3, text="1. Paper one."),
            ],
        },
        {
            "case_id": "chinese_academic_flow",
            "chrome_keys": [],
            "ref_start_page": None,
            "has_cover_p1": None,
            "blocks": [
                _blk("t", None, raw_label="doc_title", role="unknown_structural", page=1, text="医学影像分析"),
                _blk("ab", None, role="unknown_structural", page=1, text="摘要"),
                _blk("in", None, role="section_heading", page=1, text="引言"),
                _blk("bd", None, role="body_paragraph", page=2, text="本研究提出了一种新方法。"),
                _blk("rf", None, role="unknown_structural", page=3, text="参考文献"),
                _blk("ri", None, raw_label="reference_content", role="body_paragraph", page=3, text="[1] 张三, 2025."),
                _blk("ap", None, role="body_paragraph", page=4, text="附录"),
                _blk("ab2", None, role="backmatter_body", page=4, text="实验细节。"),
            ],
        },
    ]


def build_synthetic_pdf(out_path: Path) -> None:
    """Write a minimal valid 3-page PDF 1.4 fixture with text, rules, rect, and rotation."""
    objects: list[bytes] = []

    def add_obj(body: bytes) -> int:
        objects.append(body)
        return len(objects)

    catalog_id = add_obj(b"")
    pages_id = add_obj(b"")
    f_helv = add_obj(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    f_bold = add_obj(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>")

    def make_content(text_ops: str) -> int:
        data = text_ops.encode("latin-1")
        return add_obj(f"<< /Length {len(data)} >>\nstream\n".encode("ascii") + data + b"\nendstream")

    c1 = make_content(
        "BT /F2 16 Tf 72 720 Td (PaperForge Rust Parity Gate Fixture) Tj ET\n"
        "BT /F1 11 Tf 72 680 Td (Hello world from page one with vector rules.) Tj ET\n"
        "BT /F1 11 Tf 72 660 Td (Second body line for span geometry verification.) Tj ET\n"
        "0.8 w 0 0 0 RG 72 640 m 540 640 l S\n"
        "0.8 w 0 0 0 RG 306 200 m 306 600 l S\n"
        "0.6 w 0.2 0.2 0.8 RG 72 400 200 120 re S\n"
    )
    c2 = make_content(
        "BT /F2 14 Tf 50 780 Td (Table 1. Synthetic Benchmark Summary) Tj ET\n"
        "BT /F1 10 Tf 50 740 Td (Row Alpha 12.3 ms vs 1.4 ms) Tj ET\n"
        "BT /F1 10 Tf 50 720 Td (Row Beta 45.6 ms vs 3.2 ms) Tj ET\n"
        "1.0 w 0 0 0 RG 50 760 m 545 760 l S\n"
        "0.5 w 0 0 0 RG 50 700 m 545 700 l S\n"
    )
    c3 = make_content(
        "BT /F2 12 Tf 72 700 Td (Rotated Landscape Page Check) Tj ET\n"
        "0.8 w 0 0 0 RG 72 680 m 500 680 l S\n"
    )

    p1 = add_obj(
        f"<< /Type /Page /Parent {pages_id} 0 R /MediaBox [0 0 612 792] "
        f"/Resources << /Font << /F1 {f_helv} 0 R /F2 {f_bold} 0 R >> >> /Contents {c1} 0 R >>".encode("ascii")
    )
    p2 = add_obj(
        f"<< /Type /Page /Parent {pages_id} 0 R /MediaBox [0 0 595 842] "
        f"/Resources << /Font << /F1 {f_helv} 0 R /F2 {f_bold} 0 R >> >> /Contents {c2} 0 R >>".encode("ascii")
    )
    p3 = add_obj(
        f"<< /Type /Page /Parent {pages_id} 0 R /MediaBox [0 0 612 792] /Rotate 90 "
        f"/Resources << /Font << /F1 {f_helv} 0 R /F2 {f_bold} 0 R >> >> /Contents {c3} 0 R >>".encode("ascii")
    )

    objects[catalog_id - 1] = f"<< /Type /Catalog /Pages {pages_id} 0 R >>".encode("ascii")
    objects[pages_id - 1] = f"<< /Type /Pages /Kids [{p1} 0 R {p2} 0 R {p3} 0 R] /Count 3 >>".encode("ascii")

    buf = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets = [0]
    for idx, body in enumerate(objects, start=1):
        offsets.append(len(buf))
        buf.extend(f"{idx} 0 obj\n".encode("ascii"))
        buf.extend(body)
        buf.extend(b"\nendobj\n")

    xref_pos = len(buf)
    buf.extend(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
    buf.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        buf.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    buf.extend(
        f"trailer\n<< /Size {len(objects) + 1} /Root {catalog_id} 0 R >>\n"
        f"startxref\n{xref_pos}\n%%EOF\n".encode("ascii")
    )
    out_path.write_bytes(bytes(buf))


# ---------------------------------------------------------------------------
# Gate R0: Doctor + Layout + Viterbi + Hash + Speedup
# ---------------------------------------------------------------------------


def run_r0_gate(bin_path: Path, bundles: list[Path], work_dir: Path) -> StageReport:
    from paperforge_ocr.evidence.blueprint import decode_macro_zones, xy_cut_plus_order
    from paperforge_ocr.ir.geometry import BBox, CoordinateSpace
    from paperforge_ocr.ir.layers import PageVectorLayout, VectorRule
    from paperforge_ocr.storage.bundle import RESULT_HASH_ARTIFACTS, compute_result_hash

    t_stage0 = time.perf_counter()
    checks: list[CheckResult] = []
    metrics: dict[str, Any] = {}

    # 1. Version & doctor
    try:
        ver_str = run_rs(bin_path, "--version").stdout.strip()
        doc_payload = json.loads(run_rs(bin_path, "doctor", "--json").stdout)
        doc_ok = (
            ver_str.startswith("paperforge-ocr-rs ")
            and doc_payload.get("binary") == "paperforge-ocr-rs"
            and doc_payload.get("result_hash_artifacts") == list(RESULT_HASH_ARTIFACTS)
        )
        checks.append(
            CheckResult(
                name="doctor",
                status="PASS" if doc_ok else "FAIL",
                detail=f"{ver_str} phase={doc_payload.get('phase')} crates={len(doc_payload.get('crates', []))}",
                metrics={"version": ver_str, "phase": doc_payload.get("phase")},
            )
        )
    except Exception as exc:
        checks.append(CheckResult("doctor", "FAIL", str(exc)))

    # 2. xy_cut_plus & decode_macro_zones curated parity
    layout_cases = _build_layout_cases()
    zone_cases = _build_zone_cases()
    rs_in = {
        "layout_cases": [
            {
                "case_id": c["case_id"],
                "page_width": c["page_width"],
                "page_height": c["page_height"],
                "v_rules": c["v_rules"],
                "blocks": [_to_rs_block(b) for b in c["blocks"]],
            }
            for c in layout_cases
        ],
        "zone_cases": [
            {
                "case_id": c["case_id"],
                "chrome_keys": c["chrome_keys"],
                "ref_start_page": c["ref_start_page"],
                "has_cover_p1": c["has_cover_p1"],
                "blocks": [_to_rs_block(b) for b in c["blocks"]],
            }
            for c in zone_cases
        ],
    }
    in_path = work_dir / "r0_parity_input.json"
    in_path.write_text(json.dumps(rs_in), encoding="utf-8")
    rs_out = json.loads(run_rs(bin_path, "shadow-layout", str(in_path)).stdout)

    layout_mismatches: list[str] = []
    for case, rs_res in zip(layout_cases, rs_out["layout_results"], strict=True):
        vlayout = None
        if case["v_rules"]:
            v_rules = tuple(
                VectorRule(
                    page=1,
                    bbox=BBox(r[0], r[1], r[2], r[3], space=CoordinateSpace.PAGE_NORMALIZED),
                    orientation="v",
                )
                for r in case["v_rules"]
            )
            vlayout = PageVectorLayout(page=1, v_rules=v_rules)
        py_ordered = [
            b["block_id"]
            for b in xy_cut_plus_order(
                case["blocks"],
                page_width=case["page_width"],
                page_height=case["page_height"],
                vlayout=vlayout,
            )
        ]
        if rs_res["ordered_block_ids"] != py_ordered:
            layout_mismatches.append(case["case_id"])
    layout_ok = len(layout_mismatches) == 0
    checks.append(
        CheckResult(
            name="xy_cut_plus_order",
            status="PASS" if layout_ok else "FAIL",
            detail=(
                f"{len(layout_cases) - len(layout_mismatches)}/{len(layout_cases)} exact (100%)"
                if layout_ok
                else f"mismatch in {layout_mismatches}"
            ),
            metrics={"cases": len(layout_cases), "mismatches": layout_mismatches},
        )
    )

    zone_mismatches: list[str] = []
    for case, rs_res in zip(zone_cases, rs_out["zone_results"], strict=True):
        chrome = {(int(pg), str(bid)) for pg, bid in case["chrome_keys"]}
        py_zm = decode_macro_zones(
            case["blocks"],
            chrome_keys=chrome,
            ref_start_page=case["ref_start_page"],
            has_cover_p1=case["has_cover_p1"],
        )
        py_zones = [py_zm[(b["page"], b["block_id"])] for b in case["blocks"]]
        if rs_res["zones"] != py_zones:
            zone_mismatches.append(case["case_id"])
    zone_ok = len(zone_mismatches) == 0
    checks.append(
        CheckResult(
            name="decode_macro_zones",
            status="PASS" if zone_ok else "FAIL",
            detail=(
                f"{len(zone_cases) - len(zone_mismatches)}/{len(zone_cases)} exact (100%)"
                if zone_ok
                else f"mismatch in {zone_mismatches}"
            ),
            metrics={"cases": len(zone_cases), "mismatches": zone_mismatches},
        )
    )

    # 3. compute_result_hash byte-exact parity (synthetic + real bundles)
    syn_dir = work_dir / "synthetic_bundle"
    for rel in RESULT_HASH_ARTIFACTS:
        p = syn_dir / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(f"artifact={rel}\n中文内容\n".encode())
    py_syn = compute_result_hash(syn_dir)
    rs_syn = json.loads(run_rs(bin_path, "hash", str(syn_dir), "--json").stdout)
    hash_mismatches: list[str] = []
    if py_syn is None or rs_syn.get("result_hash") != py_syn:
        hash_mismatches.append("synthetic_bundle")
    checked_bundles = ["synthetic_bundle"]
    for bdir in bundles:
        if not bdir.is_dir():
            continue
        py_h = compute_result_hash(bdir)
        rs_h = json.loads(run_rs(bin_path, "hash", str(bdir), "--json").stdout)
        checked_bundles.append(bdir.name)
        disk_ok = True
        disk_file = bdir / "result-hash.txt"
        if disk_file.is_file():
            disk_h = disk_file.read_text(encoding="utf-8").strip()
            disk_ok = rs_h.get("result_hash") == disk_h and bool(rs_h.get("matches_disk"))
        if py_h is None or rs_h.get("result_hash") != py_h or not disk_ok:
            hash_mismatches.append(bdir.name)
    hash_ok = len(hash_mismatches) == 0
    checks.append(
        CheckResult(
            name="compute_result_hash",
            status="PASS" if hash_ok else "FAIL",
            detail=(
                f"{len(checked_bundles) - len(hash_mismatches)}/{len(checked_bundles)} byte-exact "
                f"({', '.join(checked_bundles)})"
                if hash_ok
                else f"mismatch in {hash_mismatches}"
            ),
            metrics={"bundles": checked_bundles, "mismatches": hash_mismatches},
        )
    )

    # 4. 50-page synthetic batch timing
    rng = random.Random(42)
    b_layout: list[dict[str, Any]] = []
    b_zone: list[dict[str, Any]] = []
    for pg in range(50):
        blocks: list[dict[str, Any]] = [
            _blk(f"p{pg}_hdr", [0.06, 0.01, 0.94, 0.04], role="page_header", page=1, text="Header"),
            _blk(f"p{pg}_title", [0.08, 0.06, 0.92, 0.12], role="section_heading", page=1, text=f"Section {pg}"),
        ]
        for j in range(28):
            col = j % 2
            x0 = 0.07 + col * 0.46
            y0 = 0.15 + (j // 2) * 0.055
            blocks.append(
                _blk(
                    f"p{pg}_b{j}",
                    [x0, y0, x0 + 0.40, y0 + 0.048],
                    role="body_paragraph",
                    page=1 if pg < 2 else (2 if pg < 42 else 3),
                    text="Empirical evaluation shows consistent layout accuracy across academic journals.",
                )
            )
        blocks.append(_blk(f"p{pg}_ftr", [0.06, 0.95, 0.94, 0.98], role="page_footer", page=1, text=str(pg + 1)))
        rng.shuffle(blocks)
        b_layout.append({"case_id": f"pg_{pg}", "page_width": 1.0, "page_height": 1.0, "v_rules": [], "blocks": blocks})
        b_zone.append(
            {"case_id": f"zpg_{pg}", "chrome_keys": [], "ref_start_page": 3, "has_cover_p1": False, "blocks": blocks}
        )

    _ = xy_cut_plus_order(b_layout[0]["blocks"], 1.0, 1.0)
    _ = decode_macro_zones(b_zone[0]["blocks"], ref_start_page=3, has_cover_p1=False)

    t0 = time.perf_counter()
    py_layouts = [[b["block_id"] for b in xy_cut_plus_order(c["blocks"], 1.0, 1.0)] for c in b_layout]
    py_layout_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    py_zones = []
    for c in b_zone:
        zm = decode_macro_zones(c["blocks"], ref_start_page=3, has_cover_p1=False)
        py_zones.append([zm[(b["page"], b["block_id"])] for b in c["blocks"]])
    py_zone_ms = (time.perf_counter() - t1) * 1000.0

    bench_path = work_dir / "r0_bench_50p.json"
    bench_path.write_text(
        json.dumps(
            {
                "layout_cases": [
                    {
                        "case_id": c["case_id"],
                        "page_width": c["page_width"],
                        "page_height": c["page_height"],
                        "v_rules": c["v_rules"],
                        "blocks": [_to_rs_block(b) for b in c["blocks"]],
                    }
                    for c in b_layout
                ],
                "zone_cases": [
                    {
                        "case_id": c["case_id"],
                        "chrome_keys": c["chrome_keys"],
                        "ref_start_page": c["ref_start_page"],
                        "has_cover_p1": c["has_cover_p1"],
                        "blocks": [_to_rs_block(b) for b in c["blocks"]],
                    }
                    for c in b_zone
                ],
            }
        ),
        encoding="utf-8",
    )
    rs_b = json.loads(run_rs(bin_path, "shadow-layout", str(bench_path)).stdout)
    batch_exact = all(
        rs_l["ordered_block_ids"] == py_l for py_l, rs_l in zip(py_layouts, rs_b["layout_results"], strict=True)
    ) and all(rs_z["zones"] == py_z for py_z, rs_z in zip(py_zones, rs_b["zone_results"], strict=True))

    rs_layout_ms = rs_b["layout_elapsed_us"] / 1000.0
    rs_zone_ms = rs_b["zone_elapsed_us"] / 1000.0
    py_total_ms = py_layout_ms + py_zone_ms
    rs_total_ms = rs_b["elapsed_us"] / 1000.0
    layout_speedup = py_layout_ms / max(0.001, rs_layout_ms)
    zone_speedup = py_zone_ms / max(0.001, rs_zone_ms)
    total_speedup = py_total_ms / max(0.001, rs_total_ms)

    metrics = {
        "batch_pages": 50,
        "py_layout_ms": round(py_layout_ms, 3),
        "rs_layout_ms": round(rs_layout_ms, 3),
        "layout_speedup_x": round(layout_speedup, 1),
        "py_zone_ms": round(py_zone_ms, 3),
        "rs_zone_ms": round(rs_zone_ms, 3),
        "zone_speedup_x": round(zone_speedup, 1),
        "py_total_ms": round(py_total_ms, 3),
        "rs_total_ms": round(rs_total_ms, 3),
        "total_speedup_x": round(total_speedup, 1),
    }
    checks.append(
        CheckResult(
            name="batch_50p_speedup",
            status="PASS" if batch_exact else "FAIL",
            detail=(
                f"xy_cut {layout_speedup:.1f}x ({py_layout_ms:.2f}->{rs_layout_ms:.3f} ms), "
                f"viterbi {zone_speedup:.1f}x ({py_zone_ms:.2f}->{rs_zone_ms:.3f} ms), "
                f"combined {total_speedup:.1f}x"
            ),
            metrics=metrics,
        )
    )

    stage_status = "PASS" if all(c.status == "PASS" for c in checks) else "FAIL"
    return StageReport(
        stage="R0",
        title="Layout, Viterbi & Result Hash",
        status=stage_status,
        elapsed_ms=round((time.perf_counter() - t_stage0) * 1000.0, 2),
        checks=checks,
        metrics=metrics,
    )


# ---------------------------------------------------------------------------
# Gate R1: PDFium Evidence Extraction & PFEC Binary Cache
# ---------------------------------------------------------------------------


def run_r1_gate(
    bin_path: Path,
    pdfium_lib: Path | None,
    pdfs: list[Path],
    work_dir: Path,
) -> StageReport:
    t_stage0 = time.perf_counter()
    if pdfium_lib is None:
        return StageReport(
            stage="R1",
            title="PDFium Evidence & PFEC Cache",
            status="SKIP",
            elapsed_ms=0.0,
            checks=[CheckResult("pdfium_lib", "SKIP", "pypdfium2_raw pdfium library not found")],
        )
    if not pdfs:
        return StageReport(
            stage="R1",
            title="PDFium Evidence & PFEC Cache",
            status="SKIP",
            elapsed_ms=0.0,
            checks=[CheckResult("pdf_fixtures", "SKIP", "no PDF fixtures provided or found")],
        )

    from paperforge_ocr.pdf.pdfium import PdfiumBackend

    backend = PdfiumBackend()
    checks: list[CheckResult] = []
    per_pdf: list[dict[str, Any]] = []
    tot_pages = 0
    tot_py_ext_ms = 0.0
    tot_rs_ext_ms = 0.0
    tot_py_read_ms = 0.0
    tot_rs_read_ms = 0.0
    tot_json_bytes = 0
    tot_pfec_bytes = 0

    for pdf_path in pdfs:
        label = pdf_path.stem
        try:
            t_py0 = time.perf_counter()
            with backend.open(pdf_path) as handle:
                py_pages: list[dict[str, Any]] = []
                for pno in range(handle.page_count):
                    w, h = handle.page_size(pno)
                    rot = handle.page_rotation(pno)
                    spans = handle.extract_page_spans(pno)
                    lines = handle.extract_page_lines(pno)
                    vl = handle.extract_page_vectors(pno)
                    py_pages.append(
                        {
                            "page": pno + 1,
                            "width_pt": w,
                            "height_pt": h,
                            "rotation": rot,
                            "spans": spans,
                            "lines": lines,
                            "vl": vl,
                            "text": "\n".join(ln.text for ln in lines),
                        }
                    )
            py_extract_ms = (time.perf_counter() - t_py0) * 1000.0

            py_json_path = work_dir / f"{label}.py_l2.json"
            py_json_payload = {
                "pages": [
                    {
                        "page": p["page"],
                        "width_pt": p["width_pt"],
                        "height_pt": p["height_pt"],
                        "rotation": p["rotation"],
                        "spans": [
                            {
                                "text": s.text,
                                "size": s.size,
                                "font": s.font,
                                "flags": s.flags,
                                "color": s.color,
                                "bbox": [s.bbox.x0, s.bbox.y0, s.bbox.x1, s.bbox.y1] if s.bbox else None,
                                "is_bold": s.is_bold,
                                "is_italic": s.is_italic,
                            }
                            for s in p["spans"]
                        ],
                        "lines": [
                            {"text": ln.text, "bbox": [ln.bbox.x0, ln.bbox.y0, ln.bbox.x1, ln.bbox.y1]}
                            for ln in p["lines"]
                        ],
                        "h_rules": [[r.bbox.x0, r.bbox.y0, r.bbox.x1, r.bbox.y1] for r in p["vl"].h_rules],
                        "v_rules": [[r.bbox.x0, r.bbox.y0, r.bbox.x1, r.bbox.y1] for r in p["vl"].v_rules],
                    }
                    for p in py_pages
                ]
            }
            py_json_path.write_text(json.dumps(py_json_payload), encoding="utf-8")
            json_bytes = py_json_path.stat().st_size

            t_pyr0 = time.perf_counter()
            _ = json.loads(py_json_path.read_text(encoding="utf-8"))
            py_cache_read_ms = (time.perf_counter() - t_pyr0) * 1000.0

            pfec_path = work_dir / f"{label}.pfec"
            rs_out = json.loads(
                run_rs(
                    bin_path,
                    "shadow-evidence",
                    str(pdf_path),
                    "--pdfium-lib",
                    str(pdfium_lib),
                    "--cache",
                    str(pfec_path),
                    "--json",
                ).stdout
            )

            errors: list[str] = []
            if rs_out["page_count"] != len(py_pages):
                errors.append(f"page_count py={len(py_pages)} rs={rs_out['page_count']}")
            if rs_out.get("cache_roundtrip_exact") is not True:
                errors.append("cache_roundtrip_exact != true")
            if not pfec_path.is_file():
                errors.append("pfec cache file missing")

            if not errors:
                for py_p, rs_p in zip(py_pages, rs_out["pages"], strict=True):
                    pg = py_p["page"]
                    if abs(rs_p["width_pt"] - py_p["width_pt"]) > 0.5:
                        errors.append(f"p{pg} width mismatch")
                    if abs(rs_p["height_pt"] - py_p["height_pt"]) > 0.5:
                        errors.append(f"p{pg} height mismatch")
                    if rs_p["rotation"] != py_p["rotation"]:
                        errors.append(f"p{pg} rotation mismatch")
                    if rs_p["text"] != py_p["text"]:
                        errors.append(f"p{pg} text mismatch")
                    if rs_p["span_count"] != len(py_p["spans"]):
                        errors.append(f"p{pg} span_count py={len(py_p['spans'])} rs={rs_p['span_count']}")
                    for s_idx, (py_s, rs_s) in enumerate(zip(py_p["spans"][:20], rs_p["sample_spans"], strict=True)):
                        if (
                            rs_s["text"] != py_s.text
                            or rs_s["font"] != py_s.font
                            or abs(rs_s["size"] - py_s.size) > 1e-3
                            or rs_s["is_bold"] != py_s.is_bold
                            or rs_s["is_italic"] != py_s.is_italic
                            or rs_s["flags"] != py_s.flags
                            or rs_s["color"] != py_s.color
                        ):
                            errors.append(f"p{pg} s{s_idx} span attr mismatch")
                            break
                        if py_s.bbox is None or rs_s["bbox"] is None:
                            errors.append(f"p{pg} s{s_idx} missing bbox")
                            break
                        for k, c_py in enumerate((py_s.bbox.x0, py_s.bbox.y0, py_s.bbox.x1, py_s.bbox.y1)):
                            if abs(rs_s["bbox"][k] - c_py) > 0.1:
                                errors.append(f"p{pg} s{s_idx} bbox[{k}] mismatch")
                                break
                    if rs_p["h_rules"] != len(py_p["vl"].h_rules):
                        errors.append(f"p{pg} h_rules py={len(py_p['vl'].h_rules)} rs={rs_p['h_rules']}")
                    if rs_p["v_rules"] != len(py_p["vl"].v_rules):
                        errors.append(f"p{pg} v_rules py={len(py_p['vl'].v_rules)} rs={rs_p['v_rules']}")
                    for r_py, r_rs in zip(py_p["vl"].h_rules[:100], rs_p["h_rule_boxes"], strict=True):
                        if any(abs(r_rs[k] - c_py) > 1e-3 for k, c_py in enumerate((r_py.bbox.x0, r_py.bbox.y0, r_py.bbox.x1, r_py.bbox.y1))):
                            errors.append(f"p{pg} h_rule bbox mismatch")
                            break
                    for r_py, r_rs in zip(py_p["vl"].v_rules[:100], rs_p["v_rule_boxes"], strict=True):
                        if any(abs(r_rs[k] - c_py) > 1e-3 for k, c_py in enumerate((r_py.bbox.x0, r_py.bbox.y0, r_py.bbox.x1, r_py.bbox.y1))):
                            errors.append(f"p{pg} v_rule bbox mismatch")
                            break
                    if len(errors) >= 3:
                        break

            n_pg = max(1, len(py_pages))
            rs_extract_ms = rs_out["extract_us"] / 1000.0
            rs_cache_read_ms = rs_out["cache_read_us"] / 1000.0
            pfec_bytes = int(rs_out["cache_bytes"])
            size_reduction_pct = (1.0 - pfec_bytes / max(1, json_bytes)) * 100.0
            ext_speedup = py_extract_ms / max(0.001, rs_extract_ms)
            read_speedup = py_cache_read_ms / max(0.001, rs_cache_read_ms)

            tot_pages += len(py_pages)
            tot_py_ext_ms += py_extract_ms
            tot_rs_ext_ms += rs_extract_ms
            tot_py_read_ms += py_cache_read_ms
            tot_rs_read_ms += rs_cache_read_ms
            tot_json_bytes += json_bytes
            tot_pfec_bytes += pfec_bytes

            row = {
                "pdf": label,
                "pages": len(py_pages),
                "py_extract_ms_pg": round(py_extract_ms / n_pg, 2),
                "rs_extract_ms_pg": round(rs_extract_ms / n_pg, 2),
                "extract_speedup_x": round(ext_speedup, 2),
                "pdfium_load_ms": round(rs_out.get("pdfium_load_us", 0) / 1000.0, 2),
                "py_json_read_ms": round(py_cache_read_ms, 3),
                "rs_pfec_read_ms": round(rs_cache_read_ms, 3),
                "cache_read_speedup_x": round(read_speedup, 1),
                "json_bytes": json_bytes,
                "pfec_bytes": pfec_bytes,
                "size_reduction_pct": round(size_reduction_pct, 1),
            }
            per_pdf.append(row)

            checks.append(
                CheckResult(
                    name=f"evidence:{label}",
                    status="PASS" if not errors else "FAIL",
                    detail=(
                        f"{len(py_pages)}p exact | extract {py_extract_ms/n_pg:.2f}->{rs_extract_ms/n_pg:.2f} ms/pg "
                        f"({ext_speedup:.2f}x) | cache {py_cache_read_ms:.2f}->{rs_cache_read_ms:.3f} ms "
                        f"({read_speedup:.1f}x, {size_reduction_pct:.1f}% smaller)"
                        if not errors
                        else "; ".join(errors[:3])
                    ),
                    metrics=row,
                )
            )
        except Exception as exc:
            checks.append(CheckResult(f"evidence:{label}", "FAIL", str(exc)))

    agg_n = max(1, tot_pages)
    metrics = {
        "total_pages": tot_pages,
        "py_extract_ms_pg": round(tot_py_ext_ms / agg_n, 2),
        "rs_extract_ms_pg": round(tot_rs_ext_ms / agg_n, 2),
        "extract_speedup_x": round(tot_py_ext_ms / max(0.001, tot_rs_ext_ms), 2),
        "py_json_read_ms": round(tot_py_read_ms, 3),
        "rs_pfec_read_ms": round(tot_rs_read_ms, 3),
        "cache_read_speedup_x": round(tot_py_read_ms / max(0.001, tot_rs_read_ms), 1),
        "json_bytes": tot_json_bytes,
        "pfec_bytes": tot_pfec_bytes,
        "size_reduction_pct": round((1.0 - tot_pfec_bytes / max(1, tot_json_bytes)) * 100.0, 1),
        "per_pdf": per_pdf,
    }
    stage_status = "PASS" if all(c.status == "PASS" for c in checks) else "FAIL"
    return StageReport(
        stage="R1",
        title="PDFium Evidence & PFEC Cache",
        status=stage_status,
        elapsed_ms=round((time.perf_counter() - t_stage0) * 1000.0, 2),
        checks=checks,
        metrics=metrics,
    )


# ---------------------------------------------------------------------------
# Gate R2: NPZ + 15 Heads + MobileNetV3-Small Vision Pipeline
# ---------------------------------------------------------------------------


def run_r2_gate(
    bin_path: Path,
    model_dir: Path | None,
    pdfium_lib: Path | None,
    ort_lib: Path | None,
    pdfs: list[Path],
    work_dir: Path,
    *,
    batch_size: int = 4,
    max_cached_pages: int = 128,
    max_head_diff: float = 1e-5,
    min_cos_threshold: float = 0.999,
) -> StageReport:
    t_stage0 = time.perf_counter()
    if model_dir is None:
        return StageReport(
            stage="R2",
            title="Arbiter NPZ Heads & Vision ORT",
            status="SKIP",
            elapsed_ms=0.0,
            checks=[CheckResult("model_dir", "SKIP", "arbiter model bundle not found")],
        )

    import numpy as np

    from paperforge_ocr.arbiter.hybrid import (
        _numpy_lgbm_predict_proba,
        _numpy_mlp_predict_proba,
        _numpy_roi_align_mean,
        _tfidf_svd_transform,
        apply_mc_neighborhood_stacker_numpy,
    )

    checks: list[CheckResult] = []
    metrics: dict[str, Any] = {}

    # 1. NPZ 119-key load + 15 heads + PCA + TF-IDF/SVD + MC stacker + RoIAlign
    npz_path = model_dir / "ocr_arbiter_heads.npz"
    try:
        with np.load(str(npz_path), allow_pickle=False) as arc:
            store = {k: arc[k] for k in arc.files}

        rng = np.random.default_rng(20261220)
        n_rows = 64
        heads_x: dict[str, np.ndarray] = {}
        for name in LGBM_HEAD_NAMES:
            dim = int(np.max(store[f"{name}__feat"])) + 1
            x = rng.normal(loc=0.25, scale=0.6, size=(n_rows, dim)).astype(np.float32)
            thr_vals = store[f"{name}__thr"]
            feat_vals = store[f"{name}__feat"]
            valid = np.nonzero(feat_vals >= 0)[0]
            if valid.size > 0:
                for r in range(0, n_rows, 4):
                    idx = int(valid[r % valid.size])
                    x[r, int(feat_vals[idx])] = np.float32(thr_vals[idx])
            heads_x[name] = x

        for name in MLP_HEAD_NAMES:
            dim = int(store[f"{name}__mean"].shape[0])
            heads_x[name] = rng.normal(loc=0.0, scale=1.0, size=(n_rows, dim)).astype(np.float32)

        pca_x = {
            name: rng.normal(loc=0.0, scale=0.8, size=(16, int(store[f"{name}__pca_mean"].shape[0]))).astype(np.float32)
            for name in PCA_HEAD_NAMES
        }
        sample_texts = [
            "Figure 1. Architecture overview of our multimodal neural network for radiology.",
            "Table 2: Diagnostic performance across external validation cohorts (n=512).",
            "Keywords: deep learning, segmentation, magnetic resonance imaging, clinical validation.",
            "Received 12 March 2025; accepted 20 August 2025; available online 1 September 2025.",
            "1. Introduction\nWe present a robust framework for automated document parsing.",
            "Department of Radiology, University Hospital. Corresponding author: alice@example.org",
            "Key points: High sensitivity; strong calibration; zero journal overlap.",
            "摘要 本研究提出了一种用于医学文献版面解析的轻量级方法。",
        ]
        mc_probs = rng.dirichlet(np.ones(5), size=12).astype(np.float64)
        mc_seq_ids = ["p1"] * 4 + ["p2"] * 5 + ["p3"] * 3
        mc_cont_ids = ["c1"] * 2 + ["c2"] * 2 + ["c3"] * 5 + ["c4"] * 3
        roi_feat = rng.normal(size=(96, 16, 12)).astype(np.float32)
        roi_boxes = [
            [0.0, 0.0, 1.0, 1.0],
            [0.08, 0.12, 0.48, 0.45],
            [0.52, 0.50, 0.94, 0.88],
            [0.33, 0.33, 0.34, 0.34],
        ]

        role_vocab = {str(t): i for i, t in enumerate(store["seam1_vocab_terms"].tolist())}
        mc_vocab = {str(t): i for i, t in enumerate(store["seam1_mc_vocab_terms"].tolist())}

        # Warmup one head
        _ = _numpy_lgbm_predict_proba(LGBM_HEAD_NAMES[0], store, heads_x[LGBM_HEAD_NAMES[0]])

        t_py0 = time.perf_counter()
        py_heads = {name: _numpy_lgbm_predict_proba(name, store, heads_x[name]) for name in LGBM_HEAD_NAMES}
        for name in MLP_HEAD_NAMES:
            py_heads[name] = _numpy_mlp_predict_proba(name, store, heads_x[name])
        py_pca = {
            name: ((pca_x[name] - store[f"{name}__pca_mean"]) @ store[f"{name}__pca_components"].T).astype(np.float32)
            for name in PCA_HEAD_NAMES
        }
        py_tfidf = {
            "seam1_role": _tfidf_svd_transform(sample_texts, role_vocab, store["seam1_idf"], store["seam1_svd_components"]),
            "seam1_meta_callout": _tfidf_svd_transform(
                sample_texts, mc_vocab, store["seam1_mc_idf"], store["seam1_mc_svd_components"]
            ),
        }
        py_mc = apply_mc_neighborhood_stacker_numpy(
            mc_probs,
            mc_seq_ids,
            mc_cont_ids,
            coef=store["seam1_mc_stack_coef"],
            intercept=store["seam1_mc_stack_intercept"],
        )
        py_roi = _numpy_roi_align_mean(roi_feat, [tuple(b) for b in roi_boxes])
        py_eval_ms = (time.perf_counter() - t_py0) * 1000.0

        in_json = work_dir / "r2_arbiter_features.json"
        in_json.write_text(
            json.dumps(
                {
                    "heads": {k: v.tolist() for k, v in heads_x.items()},
                    "pca": {k: v.tolist() for k, v in pca_x.items()},
                    "tfidf_svd": {"seam1_role": sample_texts, "seam1_meta_callout": sample_texts},
                    "mc_stacker": {"probs": mc_probs.tolist(), "seq_ids": mc_seq_ids, "container_ids": mc_cont_ids},
                    "roi_align": {
                        "feat": roi_feat.ravel().tolist(),
                        "channels": 96,
                        "feat_h": 16,
                        "feat_w": 12,
                        "boxes": roi_boxes,
                    },
                }
            ),
            encoding="utf-8",
        )
        rs_out = json.loads(
            run_rs(bin_path, "shadow-arbiter", str(model_dir), "--input-json", str(in_json), "--json").stdout
        )

        npz_keys = int(rs_out["npz_key_count"])
        heads_loaded = len(rs_out["heads_loaded"])
        diffs: dict[str, float] = {}
        for name in (*LGBM_HEAD_NAMES, *MLP_HEAD_NAMES):
            rs_p = np.asarray(rs_out["head_results"][name]["probs"], dtype=np.float32)
            diffs[name] = float(np.max(np.abs(rs_p - py_heads[name])))
        for name in PCA_HEAD_NAMES:
            rs_p = np.asarray(rs_out["pca_results"][name], dtype=np.float32)
            diffs[f"pca:{name}"] = float(np.max(np.abs(rs_p - py_pca[name])))
        for name in ("seam1_role", "seam1_meta_callout"):
            rs_t = np.asarray(rs_out["tfidf_results"][name], dtype=np.float32)
            diffs[f"tfidf:{name}"] = float(np.max(np.abs(rs_t - py_tfidf[name])))
        diffs["seam1_mc_stack"] = float(np.max(np.abs(np.asarray(rs_out["mc_stacker_result"], dtype=np.float64) - py_mc)))
        diffs["roi_align_mean"] = float(np.max(np.abs(np.asarray(rs_out["roi_align_result"], dtype=np.float32) - py_roi)))

        worst_name = max(diffs, key=diffs.__getitem__)
        worst_diff = diffs[worst_name]
        rs_eval_ms = rs_out["heads_eval_us"] / 1000.0
        eval_speedup = py_eval_ms / max(0.001, rs_eval_ms)
        npz_load_ms = rs_out["npz_load_us"] / 1000.0

        heads_ok = npz_keys == 119 and heads_loaded == 15 and worst_diff <= max_head_diff
        metrics["npz_keys"] = npz_keys
        metrics["heads_loaded"] = heads_loaded
        metrics["npz_load_ms"] = round(npz_load_ms, 3)
        metrics["py_heads_eval_ms"] = round(py_eval_ms, 3)
        metrics["rs_heads_eval_ms"] = round(rs_eval_ms, 3)
        metrics["heads_speedup_x"] = round(eval_speedup, 1)
        metrics["worst_head_diff"] = worst_diff
        metrics["worst_head_name"] = worst_name

        checks.append(
            CheckResult(
                name="npz_and_15_heads",
                status="PASS" if heads_ok else "FAIL",
                detail=(
                    f"{npz_keys} keys, {heads_loaded} heads | worst_diff={worst_diff:.2e} ({worst_name} <= {max_head_diff:.0e}) "
                    f"| npz_load={npz_load_ms:.2f} ms | eval {py_eval_ms:.2f}->{rs_eval_ms:.3f} ms ({eval_speedup:.1f}x)"
                ),
                metrics={"worst_diff": worst_diff, "worst_name": worst_name, "diffs": {k: round(v, 10) for k, v in diffs.items()}},
            )
        )
    except Exception as exc:
        checks.append(CheckResult("npz_and_15_heads", "FAIL", str(exc)))

    # 2. End-to-end MobileNetV3-Small vision pipeline
    if pdfium_lib is None or ort_lib is None:
        checks.append(
            CheckResult(
                "vision_mobilenetv3",
                "SKIP",
                "pdfium or onnxruntime native library not found",
            )
        )
    elif not pdfs:
        checks.append(CheckResult("vision_mobilenetv3", "SKIP", "no PDF fixtures provided or found"))
    else:
        import onnxruntime as ort

        from paperforge_ocr.pdf.pdfium import PdfiumBackend

        onnx_path = model_dir / "mobilenetv3_small_s16.onnx"
        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = min(4, max(1, (os.cpu_count() or 2) // 2))
        sess_opts.inter_op_num_threads = 1
        ort_sess = ort.InferenceSession(str(onnx_path), sess_options=sess_opts, providers=["CPUExecutionProvider"])
        mean_rgb = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
        std_rgb = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)
        backend = PdfiumBackend()

        per_pdf_vis: list[dict[str, Any]] = []
        tot_pages = 0
        tot_py_r_ms = 0.0
        tot_py_p_ms = 0.0
        tot_py_o_ms = 0.0
        tot_rs_r_ms = 0.0
        tot_rs_p_ms = 0.0
        tot_rs_o_ms = 0.0
        global_min_cos = 1.0
        global_max_mae = 0.0

        for pdf_path in pdfs:
            label = pdf_path.stem
            try:
                py_render_s = 0.0
                py_prep_s = 0.0
                py_ort_s = 0.0
                py_feats: list[np.ndarray] = []

                with backend.open(pdf_path) as handle:
                    n_pages = handle.page_count
                    for pno in range(n_pages):
                        t0 = time.perf_counter()
                        pil_img = handle.render_page_rgb(pno, target_size=(384, 512))
                        py_render_s += time.perf_counter() - t0

                        t1 = time.perf_counter()
                        x = np.asarray(pil_img, dtype=np.float32).transpose(2, 0, 1)[None, :, :, :] / 255.0
                        x = (x - mean_rgb) / std_rgb
                        py_prep_s += time.perf_counter() - t1

                        t2 = time.perf_counter()
                        feat = ort_sess.run(None, {"image": x})[0][0]
                        py_ort_s += time.perf_counter() - t2
                        py_feats.append(feat)

                feat_bin = work_dir / f"{label}_feats.bin"
                rs_out = json.loads(
                    run_rs(
                        bin_path,
                        "shadow-arbiter",
                        str(model_dir),
                        "--pdf",
                        str(pdf_path),
                        "--pdfium-lib",
                        str(pdfium_lib),
                        "--ort-lib",
                        str(ort_lib),
                        "--features-out",
                        str(feat_bin),
                        "--batch-size",
                        str(batch_size),
                        "--max-cached-pages",
                        str(max_cached_pages),
                        "--json",
                    ).stdout
                )
                vis = rs_out["vision"]
                rs_feats = np.fromfile(str(feat_bin), dtype=np.float32).reshape(n_pages, 96, 16, 12)

                min_cos = 1.0
                max_mae = 0.0
                max_abs = 0.0
                for pno, py_f in enumerate(py_feats):
                    a = py_f.ravel().astype(np.float64)
                    b = rs_feats[pno].ravel().astype(np.float64)
                    denom = np.linalg.norm(a) * np.linalg.norm(b)
                    cos = float(np.dot(a, b) / max(1e-12, denom))
                    mae = float(np.mean(np.abs(a - b)))
                    mabs = float(np.max(np.abs(a - b)))
                    min_cos = min(min_cos, cos)
                    max_mae = max(max_mae, mae)
                    max_abs = max(max_abs, mabs)

                global_min_cos = min(global_min_cos, min_cos)
                global_max_mae = max(global_max_mae, max_mae)

                np_f = max(1, n_pages)
                py_r_ms = py_render_s * 1000.0
                py_p_ms = py_prep_s * 1000.0
                py_o_ms = py_ort_s * 1000.0
                py_t_ms = py_r_ms + py_p_ms + py_o_ms
                rs_r_ms = vis["render_us"] / 1000.0
                rs_p_ms = vis["preprocess_us"] / 1000.0
                rs_o_ms = vis["ort_us"] / 1000.0
                rs_t_ms = rs_r_ms + rs_p_ms + rs_o_ms

                tot_pages += n_pages
                tot_py_r_ms += py_r_ms
                tot_py_p_ms += py_p_ms
                tot_py_o_ms += py_o_ms
                tot_rs_r_ms += rs_r_ms
                tot_rs_p_ms += rs_p_ms
                tot_rs_o_ms += rs_o_ms

                vis_ok = (
                    vis["page_count"] == n_pages
                    and vis["cache_len"] == min(n_pages, max_cached_pages)
                    and min_cos >= min_cos_threshold
                    and max_mae <= 0.05
                )
                row = {
                    "pdf": label,
                    "pages": n_pages,
                    "min_cos": round(min_cos, 6),
                    "max_mae": max_mae,
                    "max_abs": max_abs,
                    "py_render_ms_pg": round(py_r_ms / np_f, 2),
                    "rs_render_ms_pg": round(rs_r_ms / np_f, 2),
                    "py_prep_ms_pg": round(py_p_ms / np_f, 2),
                    "rs_prep_ms_pg": round(rs_p_ms / np_f, 2),
                    "py_ort_ms_pg": round(py_o_ms / np_f, 2),
                    "rs_ort_ms_pg": round(rs_o_ms / np_f, 2),
                    "py_pipe_ms_pg": round(py_t_ms / np_f, 2),
                    "rs_pipe_ms_pg": round(rs_t_ms / np_f, 2),
                    "pipe_speedup_x": round(py_t_ms / max(0.001, rs_t_ms), 2),
                    "ort_version": vis.get("ort_version"),
                    "dynamic_batch": vis.get("dynamic_batch"),
                    "ort_load_ms": round(vis.get("ort_load_us", 0) / 1000.0, 2),
                }
                per_pdf_vis.append(row)
                checks.append(
                    CheckResult(
                        name=f"vision:{label}",
                        status="PASS" if vis_ok else "FAIL",
                        detail=(
                            f"{n_pages}p min_cos={min_cos:.6f} (>={min_cos_threshold}) max_mae={max_mae:.2e} | "
                            f"prep {py_p_ms/np_f:.2f}->{rs_p_ms/np_f:.2f} | "
                            f"pipe {py_t_ms/np_f:.2f}->{rs_t_ms/np_f:.2f} ms/pg ({py_t_ms/max(0.001, rs_t_ms):.2f}x)"
                        ),
                        metrics=row,
                    )
                )
            except Exception as exc:
                checks.append(CheckResult(f"vision:{label}", "FAIL", str(exc)))

        agg_n = max(1, tot_pages)
        py_tot = tot_py_r_ms + tot_py_p_ms + tot_py_o_ms
        rs_tot = tot_rs_r_ms + tot_rs_p_ms + tot_rs_o_ms
        metrics["vision"] = {
            "total_pages": tot_pages,
            "min_cos": round(global_min_cos, 6),
            "max_mae": global_max_mae,
            "py_render_ms_pg": round(tot_py_r_ms / agg_n, 2),
            "rs_render_ms_pg": round(tot_rs_r_ms / agg_n, 2),
            "py_prep_ms_pg": round(tot_py_p_ms / agg_n, 2),
            "rs_prep_ms_pg": round(tot_rs_p_ms / agg_n, 2),
            "py_ort_ms_pg": round(tot_py_o_ms / agg_n, 2),
            "rs_ort_ms_pg": round(tot_rs_o_ms / agg_n, 2),
            "py_pipe_ms_pg": round(py_tot / agg_n, 2),
            "rs_pipe_ms_pg": round(rs_tot / agg_n, 2),
            "pipe_speedup_x": round(py_tot / max(0.001, rs_tot), 2),
            "per_pdf": per_pdf_vis,
        }

    active = [c for c in checks if c.status != "SKIP"]
    if not active:
        stage_status = "SKIP"
    elif all(c.status == "PASS" for c in active):
        stage_status = "PASS"
    else:
        stage_status = "FAIL"
    return StageReport(
        stage="R2",
        title="Arbiter NPZ Heads & Vision ORT",
        status=stage_status,
        elapsed_ms=round((time.perf_counter() - t_stage0) * 1000.0, 2),
        checks=checks,
        metrics=metrics,
    )


# ---------------------------------------------------------------------------
# Gate R3: Association & Export Parity (auto-detected)
# ---------------------------------------------------------------------------


def _build_r3_assoc_fixture() -> dict[str, Any]:
    return {
        "grouping_cases": [
            {
                "case_id": "gate_two_panel_fig",
                "page": 1,
                "max_nodes": 64,
                "assets": [
                    {
                        "proposal_id": "a1",
                        "page": 1,
                        "bbox": {"x0": 0.10, "y0": 0.20, "x1": 0.45, "y1": 0.48},
                        "source_block_ids": ["a1"],
                    },
                    {
                        "proposal_id": "a2",
                        "page": 1,
                        "bbox": {"x0": 0.48, "y0": 0.20, "x1": 0.85, "y1": 0.48},
                        "source_block_ids": ["a2"],
                    },
                ],
                "profiles": {
                    "a1": {"semantic_kind": "figure", "representation": "raster", "role": "scientific"},
                    "a2": {"semantic_kind": "figure", "representation": "raster", "role": "scientific"},
                },
                "pair_edges": [
                    {"src_id": "a1", "dst_id": "a2", "probability": 0.88},
                ],
            }
        ],
        "caption_texts": [
            "Figure 1. Architecture overview.",
            "Table II: Cohort summary.",
            "Figure 1 shows the overall pipeline.",
        ],
        "figure_inventory": {
            "matched_figures": [
                {
                    "figure_id": "figure_001",
                    "page": 1,
                    "legend_page": 1,
                    "legend_block_id": "c1",
                    "text": "Figure 1. Architecture overview.",
                    "asset_block_ids": ["a1"],
                    "matched_assets": [{"block_id": "a1", "page": 1, "bbox": [0.10, 0.20, 0.85, 0.48]}],
                    "crop_bbox": [0.10, 0.20, 0.85, 0.48],
                }
            ]
        },
        "table_inventory": {"tables": []},
        "structured_blocks": [
            {
                "block_id": "a1",
                "page": 1,
                "bbox": [0.10, 0.20, 0.85, 0.48],
                "role": "figure_asset",
                "raw_label": "image",
                "text": "",
            },
            {
                "block_id": "inner1",
                "page": 1,
                "bbox": [0.15, 0.25, 0.30, 0.32],
                "role": "figure_inner_text",
                "raw_label": "text",
                "text": "(A)",
            },
            {
                "block_id": "c1",
                "page": 1,
                "bbox": [0.10, 0.50, 0.85, 0.55],
                "role": "figure_caption",
                "raw_label": "text",
                "text": "Figure 1. Architecture overview.",
            },
        ],
        "resolve_conflicts": True,
    }


def _build_r3_export_fixture() -> dict[str, Any]:
    def sbox(x0: float, y0: float, x1: float, y1: float) -> dict[str, Any]:
        return {"x0": x0, "y0": y0, "x1": x1, "y1": y1, "space": "page_normalized"}

    return {
        "doc_id": "r3_gate_doc",
        "schema_version": "2.0.0",
        "blocks": [
            {
                "block_id": "b_h1",
                "page": 1,
                "text": "1 Introduction",
                "bbox": sbox(0.10, 0.08, 0.50, 0.11),
                "role": "section_heading",
                "zone": "body",
                "reading_order": 0,
            },
            {
                "block_id": "b_asset_1",
                "page": 1,
                "text": "",
                "bbox": sbox(0.10, 0.15, 0.80, 0.45),
                "role": "figure_asset",
                "zone": "body",
                "reading_order": 1,
                "owner_id": "figure_001",
                "owner_family": "figure",
                "consumed": True,
            },
            {
                "block_id": "b_inner_1",
                "page": 1,
                "text": "INNER_TEXT_SENTINEL_R3_GATE",
                "bbox": sbox(0.05, 0.25, 0.12, 0.35),
                "role": "figure_inner_text",
                "zone": "body",
                "reading_order": 2,
                "owner_id": "figure_001",
                "owner_family": "figure",
                "association_reason": "side_adjacent",
                "consumed": True,
            },
            {
                "block_id": "b_cap_1",
                "page": 1,
                "text": "Figure 1. Gate fixture curve.",
                "bbox": sbox(0.10, 0.48, 0.80, 0.52),
                "role": "figure_caption",
                "zone": "body",
                "reading_order": 3,
                "owner_id": "figure_001",
                "owner_family": "figure",
                "consumed": False,
            },
            {
                "block_id": "b_tcap_1",
                "page": 2,
                "text": "Table 1. Gate summary.",
                "bbox": sbox(0.10, 0.10, 0.80, 0.14),
                "role": "table_caption",
                "zone": "body",
                "reading_order": 4,
                "owner_id": "table_001",
                "owner_family": "table",
                "consumed": False,
            },
            {
                "block_id": "b_tasset_1",
                "page": 2,
                "text": "",
                "bbox": sbox(0.10, 0.16, 0.80, 0.35),
                "role": "table_asset",
                "zone": "body",
                "reading_order": 5,
                "owner_id": "table_001",
                "owner_family": "table",
                "consumed": True,
            },
        ],
        "figures": [
            {
                "figure_id": "figure_001",
                "figure_number": 1,
                "page": 1,
                "legend_block_id": "b_cap_1",
                "asset_block_ids": ["b_asset_1"],
                "inner_text_block_ids": ["b_inner_1"],
                "caption_text": "Figure 1. Gate fixture curve.",
                "crop_bbox": sbox(0.05, 0.15, 0.80, 0.45),
                "image_path": "assets/figures/figure_001.png",
                "status": "matched",
                "confidence": 0.98,
            }
        ],
        "tables": [
            {
                "table_id": "table_001",
                "table_number": 1,
                "page": 2,
                "caption_block_id": "b_tcap_1",
                "asset_block_ids": ["b_tasset_1"],
                "caption_text": "Table 1. Gate summary.",
                "crop_bbox": sbox(0.10, 0.16, 0.80, 0.35),
                "html_content": "<table><tr><th>Metric</th><th>Val</th></tr><tr><td>F1</td><td>0.99</td></tr></table>",
                "status": "matched",
                "confidence": 0.95,
            }
        ],
    }


def run_r3_gate(bin_path: Path, subcmds: set[str], work_dir: Path) -> StageReport:
    from paperforge_ocr.storage.bundle import compute_result_hash

    t_stage0 = time.perf_counter()
    checks: list[CheckResult] = []
    metrics: dict[str, Any] = {}

    if "shadow-assoc" not in subcmds:
        checks.append(CheckResult("shadow-assoc", "SKIP", "subcommand `shadow-assoc` not built"))
    else:
        try:
            assoc_in = work_dir / "r3_assoc_fixture.json"
            assoc_in.write_text(json.dumps(_build_r3_assoc_fixture()), encoding="utf-8")
            proc = run_rs(bin_path, "shadow-assoc", str(assoc_in), "--json", check=False)
            if proc.returncode != 0:
                checks.append(CheckResult("shadow-assoc", "FAIL", f"exit={proc.returncode} {proc.stderr.strip()[:140]}"))
            else:
                out = json.loads(proc.stdout)
                clusters = out["grouping_results"][0]["clusters"]
                parsed = out["parsed_captions"]
                cap_ok = (
                    parsed[0] is not None
                    and parsed[0]["kind"] == "figure"
                    and parsed[1] is not None
                    and parsed[1]["kind"] == "table"
                    and parsed[2] is None
                )
                wb_ok = out.get("writebacks", {}).get("applied_count", 0) >= 1
                ok = len(clusters) == 1 and cap_ok and wb_ok
                metrics["assoc_us"] = out.get("elapsed_us", 0)
                metrics["assoc_clusters"] = len(clusters)
                checks.append(
                    CheckResult(
                        name="shadow-assoc",
                        status="PASS" if ok else "FAIL",
                        detail=f"clusters={len(clusters)} captions_exact={cap_ok} writebacks={out.get('writebacks', {}).get('applied_count', 0)} ({out.get('elapsed_us', 0)} us)",
                        metrics={"elapsed_us": out.get("elapsed_us", 0), "clusters": len(clusters)},
                    )
                )
        except Exception as exc:
            checks.append(CheckResult("shadow-assoc", "FAIL", str(exc)))

    if "shadow-export" not in subcmds:
        checks.append(CheckResult("shadow-export", "SKIP", "subcommand `shadow-export` not built"))
    else:
        try:
            exp_in = work_dir / "r3_export_fixture.json"
            exp_in.write_text(json.dumps(_build_r3_export_fixture()), encoding="utf-8")
            fmt_errors: list[str] = []
            export_us_list: list[int] = []
            for fmt in ("gfm", "obsidian"):
                out_dir = work_dir / f"r3_export_{fmt}"
                proc = run_rs(
                    bin_path,
                    "shadow-export",
                    str(exp_in),
                    "--output",
                    str(out_dir),
                    "--format",
                    fmt,
                    "--json",
                    check=False,
                )
                if proc.returncode != 0:
                    fmt_errors.append(f"{fmt}: exit={proc.returncode} {proc.stderr.strip()[:120]}")
                    continue
                res = json.loads(proc.stdout)
                py_hash = compute_result_hash(out_dir)
                md = (out_dir / "exports" / "fulltext.md").read_text(encoding="utf-8")
                if not res.get("consistency_passed"):
                    fmt_errors.append(f"{fmt}: consistency failed {res.get('consistency_errors')}")
                elif res.get("leaked_inner_text") or "INNER_TEXT_SENTINEL_R3_GATE" in md:
                    fmt_errors.append(f"{fmt}: inner_text leaked")
                elif py_hash is None or res.get("result_hash") != py_hash:
                    fmt_errors.append(f"{fmt}: result_hash mismatch")
                else:
                    export_us_list.append(int(res.get("elapsed_us", 0)))
            metrics["export_us"] = max(export_us_list) if export_us_list else 0
            checks.append(
                CheckResult(
                    name="shadow-export",
                    status="PASS" if not fmt_errors else "FAIL",
                    detail=(
                        f"gfm+obsidian PASS, consistency=PASS, leaked_inner_text=False, hash byte-exact ({metrics['export_us']} us)"
                        if not fmt_errors
                        else "; ".join(fmt_errors)
                    ),
                    metrics={"elapsed_us": metrics["export_us"], "errors": fmt_errors},
                )
            )
        except Exception as exc:
            checks.append(CheckResult("shadow-export", "FAIL", str(exc)))

    active = [c for c in checks if c.status != "SKIP"]
    stage_status = "SKIP" if not active else ("PASS" if all(c.status == "PASS" for c in active) else "FAIL")
    return StageReport(
        stage="R3",
        title="Association & Export Parity",
        status=stage_status,
        elapsed_ms=round((time.perf_counter() - t_stage0) * 1000.0, 2),
        checks=checks,
        metrics=metrics,
    )


# ---------------------------------------------------------------------------
# Gate R4: End-to-End Runtime (`providers`, `parse`, `rebuild`, 20/20 determinism)
# ---------------------------------------------------------------------------


def run_r4_gate(
    bin_path: Path,
    subcmds: set[str],
    pdfium_lib: Path | None,
    pdfs: list[Path],
    bundles: list[Path],
    work_dir: Path,
    *,
    determinism_runs: int = 20,
) -> StageReport:
    from paperforge_ocr.storage.bundle import compute_result_hash

    t_stage0 = time.perf_counter()
    checks: list[CheckResult] = []
    metrics: dict[str, Any] = {}

    if not {"providers", "parse", "rebuild"}.issubset(subcmds):
        missing = sorted({"providers", "parse", "rebuild"} - subcmds)
        checks.append(CheckResult("r4_runtime", "SKIP", f"missing subcommand(s): {missing}"))
        return StageReport(
            stage="R4",
            title="End-to-End Runtime & Determinism",
            status="SKIP",
            elapsed_ms=round((time.perf_counter() - t_stage0) * 1000.0, 2),
            checks=checks,
        )

    # 1. `providers --json` SDK schema check
    try:
        proc = run_rs(bin_path, "providers", "--json")
        prov_payload = json.loads(proc.stdout)
        provs = prov_payload.get("providers", [])
        required_keys = {
            "name",
            "aliases",
            "provider_name",
            "provider_version",
            "execution_mode",
            "coordinate_space",
            "supports_tables",
            "supports_formulas",
            "supports_reading_order",
            "max_batch_pages",
            "state",
            "ready",
            "reason",
            "credential_env",
            "help_url",
        }
        names = [p.get("name") for p in provs]
        schema_ok = (
            "preparsed" in names
            and "native_pdf" in names
            and all(required_keys.issubset(set(p.keys())) for p in provs)
        )
        checks.append(
            CheckResult(
                name="providers_sdk_schema",
                status="PASS" if schema_ok else "FAIL",
                detail=f"providers={names} schema_ok={schema_ok}",
                metrics={"providers": names},
            )
        )
    except Exception as exc:
        checks.append(CheckResult("providers_sdk_schema", "FAIL", str(exc)))

    # 2. Cold `parse` + warm `rebuild` timings on PDFs (native_pdf) & pre-parsed bundles
    total_pdf_pages = 0
    cold_parse_ms_total = 0.0
    warm_rebuild_ms_total = 0.0
    per_source: list[dict[str, Any]] = []
    det_target_bundle: Path | None = None
    det_expected_hash: str | None = None
    parse_errors: list[str] = []

    if pdfium_lib is not None:
        for pdf in pdfs:
            bdir = work_dir / f"r4_native_{pdf.stem}"
            cmd_parse = [
                "parse",
                str(pdf),
                "--bundle",
                str(bdir),
                "--provider",
                "native_pdf",
                "--pdfium-lib",
                str(pdfium_lib),
                "--arbiter",
                "geom_only",
                "--no-materialize",
                "--json",
            ]
            t_p0 = time.perf_counter()
            proc_p = run_rs(bin_path, *cmd_parse, check=False)
            parse_ms = (time.perf_counter() - t_p0) * 1000.0
            if proc_p.returncode != 0:
                parse_errors.append(f"{pdf.name}: parse exit={proc_p.returncode} {proc_p.stderr.strip()[:120]}")
                continue
            ps = json.loads(proc_p.stdout)

            cmd_reb = [
                "rebuild",
                str(bdir),
                "--arbiter",
                "geom_only",
                "--no-materialize",
                "--json",
            ]
            t_r0 = time.perf_counter()
            proc_r = run_rs(bin_path, *cmd_reb, check=False)
            rebuild_ms = (time.perf_counter() - t_r0) * 1000.0
            if proc_r.returncode != 0:
                parse_errors.append(f"{pdf.name}: rebuild exit={proc_r.returncode} {proc_r.stderr.strip()[:120]}")
                continue
            rs = json.loads(proc_r.stdout)

            pg = max(1, int(ps.get("page_count", 1)))
            py_hash = compute_result_hash(bdir)
            if not ps.get("consistency_passed") or not rs.get("consistency_passed"):
                parse_errors.append(f"{pdf.name}: consistency_passed=False")
                continue
            if ps.get("result_hash") != rs.get("result_hash") or ps.get("result_hash") != py_hash:
                parse_errors.append(f"{pdf.name}: parse/rebuild hash mismatch")
                continue
            if not rs.get("cache_hit"):
                parse_errors.append(f"{pdf.name}: warm rebuild did not hit PFEC cache")
                continue

            total_pdf_pages += pg
            cold_parse_ms_total += parse_ms
            warm_rebuild_ms_total += rebuild_ms
            per_source.append(
                {
                    "source": pdf.name,
                    "provider": "native_pdf",
                    "pages": pg,
                    "cold_parse_ms_pg": round(parse_ms / pg, 2),
                    "warm_rebuild_ms_pg": round(rebuild_ms / pg, 2),
                    "cache_hit": bool(rs.get("cache_hit")),
                    "blocks": int(ps.get("block_count", 0)),
                    "figures": int(ps.get("figure_count", 0)),
                    "tables": int(ps.get("table_count", 0)),
                }
            )
            if det_target_bundle is None:
                det_target_bundle = bdir
                det_expected_hash = str(ps["result_hash"])

    for bsrc in bundles:
        raw_src = bsrc / "raw" / "raw_document.json"
        if not raw_src.is_file():
            continue
        out_bdir = work_dir / f"r4_preparsed_{bsrc.name}"
        t_p0 = time.perf_counter()
        proc_p = run_rs(
            bin_path,
            "parse",
            str(raw_src),
            "--bundle",
            str(out_bdir),
            "--provider",
            "preparsed",
            "--arbiter",
            "geom_only",
            "--no-materialize",
            "--json",
            check=False,
        )
        parse_ms = (time.perf_counter() - t_p0) * 1000.0
        if proc_p.returncode != 0:
            parse_errors.append(f"{bsrc.name}: preparsed exit={proc_p.returncode} {proc_p.stderr.strip()[:120]}")
            continue
        ps = json.loads(proc_p.stdout)
        py_hash = compute_result_hash(out_bdir)
        if not ps.get("consistency_passed") or ps.get("result_hash") != py_hash:
            parse_errors.append(f"{bsrc.name}: preparsed consistency/hash failure")
            continue
        pg = max(1, int(ps.get("page_count", 1)))
        per_source.append(
            {
                "source": bsrc.name,
                "provider": "preparsed",
                "pages": pg,
                "cold_parse_ms_pg": round(parse_ms / pg, 2),
                "warm_rebuild_ms_pg": None,
                "cache_hit": False,
                "blocks": int(ps.get("block_count", 0)),
                "figures": int(ps.get("figure_count", 0)),
                "tables": int(ps.get("table_count", 0)),
            }
        )
        if det_target_bundle is None:
            det_target_bundle = out_bdir
            det_expected_hash = str(ps["result_hash"])

    cold_ms_pg = round(cold_parse_ms_total / max(1, total_pdf_pages), 2) if total_pdf_pages else 0.0
    warm_ms_pg = round(warm_rebuild_ms_total / max(1, total_pdf_pages), 2) if total_pdf_pages else 0.0
    metrics["total_pdf_pages"] = total_pdf_pages
    metrics["cold_parse_ms_pg"] = cold_ms_pg
    metrics["warm_rebuild_ms_pg"] = warm_ms_pg
    metrics["per_source"] = per_source

    checks.append(
        CheckResult(
            name="parse_and_rebuild_e2e",
            status="PASS" if (not parse_errors and per_source) else "FAIL",
            detail=(
                f"{len(per_source)} source(s) OK, {total_pdf_pages}p cold parse {cold_ms_pg} ms/pg, warm rebuild {warm_ms_pg} ms/pg"
                if (not parse_errors and per_source)
                else ("; ".join(parse_errors[:3]) or "no sources available")
            ),
            metrics={"cold_parse_ms_pg": cold_ms_pg, "warm_rebuild_ms_pg": warm_ms_pg, "sources": len(per_source)},
        )
    )

    # 3. 20/20 byte-identical `result-hash.txt` determinism across repeated rebuilds
    det_passed = 0
    if det_target_bundle is not None and det_expected_hash is not None:
        for _ in range(determinism_runs):
            proc_d = run_rs(
                bin_path,
                "rebuild",
                str(det_target_bundle),
                "--arbiter",
                "geom_only",
                "--no-materialize",
                "--json",
                check=False,
            )
            if proc_d.returncode != 0:
                break
            ds = json.loads(proc_d.stdout)
            disk_h = (det_target_bundle / "result-hash.txt").read_text(encoding="utf-8").strip()
            if (
                ds.get("consistency_passed")
                and ds.get("result_hash") == det_expected_hash
                and disk_h == det_expected_hash
            ):
                det_passed += 1
    det_ok = det_passed == determinism_runs
    metrics["determinism_passed"] = det_passed
    metrics["determinism_total"] = determinism_runs
    checks.append(
        CheckResult(
            name="byte_determinism_20x",
            status="PASS" if det_ok else "FAIL",
            detail=f"{det_passed}/{determinism_runs} byte-identical result-hash.txt",
            metrics={"passed": det_passed, "total": determinism_runs},
        )
    )

    stage_status = "PASS" if all(c.status == "PASS" for c in checks) else "FAIL"
    return StageReport(
        stage="R4",
        title="End-to-End Runtime & Determinism",
        status=stage_status,
        elapsed_ms=round((time.perf_counter() - t_stage0) * 1000.0, 2),
        checks=checks,
        metrics=metrics,
    )


# ---------------------------------------------------------------------------
# R4 Cutover Thresholds Table & Markdown Renderer
# ---------------------------------------------------------------------------


def build_r4_thresholds(baselines: dict[str, Any]) -> list[dict[str, str]]:
    return [
        {
            "metric": "E1 Role Macro-F1",
            "threshold": ">= 0.9768",
            "baseline_v2": f"{baselines['e1_macro_f1']:.4f}",
            "gate_status": "PENDING (full E1 30p corpus)",
        },
        {
            "metric": "Chrome Suppression",
            "threshold": "== 100.00%",
            "baseline_v2": f"{baselines['chrome_suppression_pct']:.2f}%",
            "gate_status": "PENDING (E1 + Blind-100 corpus)",
        },
        {
            "metric": "SoM complete_figure F1",
            "threshold": ">= 0.6381",
            "baseline_v2": f"{baselines['complete_figure_f1']:.4f}",
            "gate_status": "PENDING (SoM 100p corpus)",
        },
        {
            "metric": "SoM table_pairing F1",
            "threshold": ">= 0.6341",
            "baseline_v2": f"{baselines['table_pairing_f1']:.4f}",
            "gate_status": "PENDING (SoM 100p corpus)",
        },
        {
            "metric": "Blind-100 R->L Jumps / 100 trans",
            "threshold": "<= 0.55",
            "baseline_v2": f"{baselines['blind_rl_jumps']:.2f}",
            "gate_status": "PENDING (Blind-100 corpus)",
        },
        {
            "metric": "Crash-Free Stability",
            "threshold": "300/300 (100.00%)",
            "baseline_v2": f"{baselines['crash_free']} (Blind-100)",
            "gate_status": "PENDING (300-paper corpus)",
        },
        {
            "metric": "Byte-Determinism (x2 rebuild)",
            "threshold": "20/20 (100.00%)",
            "baseline_v2": f"{baselines['byte_determinism']}",
            "gate_status": "PENDING (R3/R4 full rebuild)",
        },
    ]


def render_markdown(report: dict[str, Any]) -> str:
    env = report["environment"]
    lines: list[str] = [
        "# PaperForge-ocr Rust-vs-Python Parity & Speedup Gate",
        "",
        f"- **Generated (UTC)**: `{env['recorded_at_utc']}`",
        f"- **Binary**: `{env['rust_bin']}` (`{env['rust_version']}`)",
        f"- **PDFium**: `{env['pdfium_lib'] or 'missing'}` | **ORT**: `{env['ort_lib'] or 'missing'}`",
        f"- **Models**: `{env['model_dir'] or 'missing'}`",
        f"- **Overall Gate**: **`{report['overall_status']}`** (`{report['total_elapsed_ms']:.1f} ms`)",
        "",
        "## Stage Summary",
        "",
        "| Stage | Scope | Status | Elapsed (ms) | Key Metric |",
        "|---|---|---|---:|---|",
    ]
    for st in report["stages"]:
        m = st["metrics"]
        if st["stage"] == "R0" and "total_speedup_x" in m:
            key = f"50p combined **{m['total_speedup_x']}x** (`xy_cut` {m['layout_speedup_x']}x, `viterbi` {m['zone_speedup_x']}x)"
        elif st["stage"] == "R1" and "extract_speedup_x" in m:
            key = (
                f"{m['total_pages']}p extract **{m['extract_speedup_x']}x** "
                f"(`{m['py_extract_ms_pg']}->{m['rs_extract_ms_pg']} ms/pg`), "
                f"PFEC read **{m['cache_read_speedup_x']}x** (`{m['size_reduction_pct']}%` smaller)"
            )
        elif st["stage"] == "R2" and "worst_head_diff" in m:
            vis = m.get("vision")
            vis_txt = (
                f", vision `min_cos={vis['min_cos']:.6f}` **{vis['pipe_speedup_x']}x**"
                if vis
                else ""
            )
            key = f"{m['heads_loaded']} heads `worst={m['worst_head_diff']:.2e}` ({m['heads_speedup_x']}x){vis_txt}"
        elif st["stage"] == "R3":
            if st["status"] == "SKIP":
                key = "subcommands not yet built"
            else:
                key = f"assoc `{m.get('assoc_us', 0)} us`, export `{m.get('export_us', 0)} us`, hash byte-exact"
        elif st["stage"] == "R4" and "determinism_passed" in m:
            key = (
                f"cold `{m.get('cold_parse_ms_pg', 0)} ms/pg`, warm `{m.get('warm_rebuild_ms_pg', 0)} ms/pg`, "
                f"det **{m['determinism_passed']}/{m['determinism_total']}**"
            )
        else:
            key = "-"
        lines.append(f"| **{st['stage']}** | {st['title']} | **{st['status']}** | `{st['elapsed_ms']:.1f}` | {key} |")

    lines.extend(["", "## Check Details", ""])
    lines.append("| Stage | Check | Status | Detail |")
    lines.append("|---|---|---|---|")
    for st in report["stages"]:
        for ck in st["checks"]:
            lines.append(f"| {st['stage']} | `{ck['name']}` | **{ck['status']}** | {ck['detail']} |")

    # Detailed R1 / R2 per-PDF tables when present
    for st in report["stages"]:
        if st["stage"] == "R1" and st["metrics"].get("per_pdf"):
            lines.extend(
                [
                    "",
                    "## R1 Evidence & PFEC Breakdown",
                    "",
                    "| PDF | Pages | Py Extract (ms/pg) | Rs Extract (ms/pg) | Speedup | Py JSON Read (ms) | Rs PFEC Read (ms) | Read Speedup | Size Saved |",
                    "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
                ]
            )
            for row in st["metrics"]["per_pdf"]:
                lines.append(
                    f"| `{row['pdf']}` | {row['pages']} | {row['py_extract_ms_pg']:.2f} | "
                    f"{row['rs_extract_ms_pg']:.2f} | {row['extract_speedup_x']:.2f}x | "
                    f"{row['py_json_read_ms']:.3f} | {row['rs_pfec_read_ms']:.3f} | "
                    f"{row['cache_read_speedup_x']:.1f}x | {row['size_reduction_pct']:.1f}% |"
                )
        if st["stage"] == "R2" and st["metrics"].get("vision", {}).get("per_pdf"):
            lines.extend(
                [
                    "",
                    "## R2 Vision MobileNetV3-Small Breakdown",
                    "",
                    "| PDF | Pages | `min_cos` | `max_mae` | Py Prep (ms/pg) | Rs Prep (ms/pg) | Py Pipe (ms/pg) | Rs Pipe (ms/pg) | Speedup |",
                    "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
                ]
            )
            for row in st["metrics"]["vision"]["per_pdf"]:
                lines.append(
                    f"| `{row['pdf']}` | {row['pages']} | {row['min_cos']:.6f} | {row['max_mae']:.2e} | "
                    f"{row['py_prep_ms_pg']:.2f} | {row['rs_prep_ms_pg']:.2f} | "
                    f"{row['py_pipe_ms_pg']:.2f} | {row['rs_pipe_ms_pg']:.2f} | {row['pipe_speedup_x']:.2f}x |"
                )
        if st["stage"] == "R4" and st["metrics"].get("per_source"):
            lines.extend(
                [
                    "",
                    "## R4 End-to-End Runtime Breakdown",
                    "",
                    "| Source | Provider | Pages | Cold Parse (ms/pg) | Warm Rebuild (ms/pg) | PFEC Hit | Blocks | Figs | Tables |",
                    "|---|---|---:|---:|---:|---|---:|---:|---:|",
                ]
            )
            for row in st["metrics"]["per_source"]:
                warm_s = f"{row['warm_rebuild_ms_pg']:.2f}" if row["warm_rebuild_ms_pg"] is not None else "-"
                lines.append(
                    f"| `{row['source']}` | `{row['provider']}` | {row['pages']} | "
                    f"{row['cold_parse_ms_pg']:.2f} | {warm_s} | {row['cache_hit']} | "
                    f"{row['blocks']} | {row['figures']} | {row['tables']} |"
                )

    lines.extend(
        [
            "",
            "## R4 Hard Cutover Thresholds",
            "",
            "| Metric | Hard Cutover Threshold | Baseline (v2) | Status |",
            "|---|---|---|---|",
        ]
    )
    for row in report["r4_cutover_thresholds"]:
        lines.append(f"| {row['metric']} | `{row['threshold']}` | `{row['baseline_v2']}` | {row['gate_status']} |")

    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# CLI entrypoint
# ---------------------------------------------------------------------------


def _parse_stages(raw: str) -> set[str]:
    text = raw.strip().lower()
    if text in ("", "all"):
        return {"r0", "r1", "r2", "r3", "r4"}
    allowed = {"r0", "r1", "r2", "r3", "r4"}
    chosen = {tok.strip() for tok in text.split(",") if tok.strip()}
    unknown = chosen - allowed
    if unknown:
        raise argparse.ArgumentTypeError(f"Unknown stage(s): {sorted(unknown)}; valid: r0,r1,r2,r3,r4,all")
    return chosen


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Automated Phase R0-R4 Rust-vs-Python Parity & Speedup Gate for PaperForge-ocr."
    )
    parser.add_argument("--bin", dest="rust_bin", default=None, help="Path to paperforge-ocr-rs binary.")
    parser.add_argument("--pdfium-lib", default=None, help="Override path to pdfium shared library.")
    parser.add_argument("--ort-lib", default=None, help="Override path to onnxruntime shared library.")
    parser.add_argument("--model-dir", default=None, help="Override path to arbiter model bundle directory.")
    parser.add_argument("--pdfs", nargs="*", default=None, help="PDF file(s) to test (default: build/promo_cache/*.pdf).")
    parser.add_argument(
        "--bundles",
        nargs="*",
        default=None,
        help="Bundle dir(s) for hash/R3 checks (default: target/*_direct_check if present).",
    )
    parser.add_argument("--synthetic", action="store_true", help="Synthesize a multi-page PDF fixture instead of scanning defaults.")
    parser.add_argument("--stages", type=_parse_stages, default={"r0", "r1", "r2", "r3", "r4"}, help="Comma-separated stages (r0,r1,r2,r3,r4,all).")
    parser.add_argument("--batch-size", type=int, default=4, help="ORT batch size for R2 vision benchmark.")
    parser.add_argument("--max-cached-pages", type=int, default=128, help="Feature-map cache capacity for R2 vision.")
    parser.add_argument("--min-cos", type=float, default=0.999, help="Minimum cosine similarity gate for R2 vision.")
    parser.add_argument("--max-head-diff", type=float, default=1e-5, help="Maximum abs diff gate for R2 ML heads.")
    parser.add_argument("--tmp-dir", default=str(DEFAULT_TMP_DIR), help="Workspace-local temporary directory (cleaned on exit).")
    parser.add_argument("--keep-tmp", action="store_true", help="Keep temporary run directory for inspection.")
    parser.add_argument("--json-out", default=None, help="Write structured JSON gate report to this path.")
    parser.add_argument("--markdown-out", default=None, help="Also write Markdown scoreboard to this path.")
    args = parser.parse_args(argv)

    bin_path = discover_rust_bin(args.rust_bin)
    if bin_path is None:
        print(
            "ERROR: paperforge-ocr-rs binary not found. "
            "Pass --bin, set PAPERFORGE_OCR_RS_BIN, or build `cargo build --release -p paperforge-ocr-cli` in rust/.",
            file=sys.stderr,
        )
        return 2

    pdfium_lib = discover_pdfium_lib(args.pdfium_lib)
    ort_lib = discover_ort_lib(args.ort_lib)
    model_dir = discover_model_dir(args.model_dir)
    subcmds, _ = detect_subcommands(bin_path)
    ver_str = run_rs(bin_path, "--version", check=False).stdout.strip() or "unknown"

    tmp_root = Path(args.tmp_dir).resolve()
    run_dir = tmp_root / f"run_{uuid.uuid4().hex[:10]}"
    run_dir.mkdir(parents=True, exist_ok=True)
    tmp_root_existed = tmp_root.exists()

    t_all0 = time.perf_counter()
    stages: list[StageReport] = []
    try:
        if args.pdfs is not None:
            pdfs = [Path(p).resolve() for p in args.pdfs]
        elif args.synthetic:
            syn_pdf = run_dir / "synthetic_3p.pdf"
            build_synthetic_pdf(syn_pdf)
            pdfs = [syn_pdf]
        else:
            pdfs = discover_default_pdfs()
            if not pdfs:
                syn_pdf = run_dir / "synthetic_3p.pdf"
                build_synthetic_pdf(syn_pdf)
                pdfs = [syn_pdf]

        if args.bundles is not None:
            bundles = [Path(b).resolve() for b in args.bundles]
        elif args.synthetic:
            bundles = []
        else:
            bundles = discover_default_bundles()

        if "r0" in args.stages:
            stages.append(run_r0_gate(bin_path, bundles, run_dir))
        if "r1" in args.stages:
            stages.append(run_r1_gate(bin_path, pdfium_lib, pdfs, run_dir))
        if "r2" in args.stages:
            stages.append(
                run_r2_gate(
                    bin_path,
                    model_dir,
                    pdfium_lib,
                    ort_lib,
                    pdfs,
                    run_dir,
                    batch_size=args.batch_size,
                    max_cached_pages=args.max_cached_pages,
                    max_head_diff=args.max_head_diff,
                    min_cos_threshold=args.min_cos,
                )
            )
        if "r3" in args.stages:
            stages.append(run_r3_gate(bin_path, subcmds, run_dir))
        if "r4" in args.stages:
            stages.append(run_r4_gate(bin_path, subcmds, pdfium_lib, pdfs, bundles, run_dir))
    finally:
        if not args.keep_tmp:
            _safe_rmtree(run_dir)
            if not tmp_root_existed and tmp_root.exists():
                try:
                    tmp_root.rmdir()
                except OSError:
                    pass
            elif tmp_root.exists():
                try:
                    if not any(tmp_root.iterdir()):
                        tmp_root.rmdir()
                except OSError:
                    pass

    any_fail = any(s.status == "FAIL" for s in stages)
    overall = "FAIL" if any_fail else "PASS"
    baselines = _load_r4_baselines(DEFAULT_BENCH_JSON)
    report: dict[str, Any] = {
        "schema_version": "1.0",
        "overall_status": overall,
        "total_elapsed_ms": round((time.perf_counter() - t_all0) * 1000.0, 2),
        "environment": {
            "recorded_at_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "python_version": sys.version.split()[0],
            "os": sys.platform,
            "rust_bin": str(bin_path),
            "rust_version": ver_str,
            "subcommands": sorted(subcmds),
            "pdfium_lib": str(pdfium_lib) if pdfium_lib else None,
            "ort_lib": str(ort_lib) if ort_lib else None,
            "model_dir": str(model_dir) if model_dir else None,
            "pdfs": [str(p) for p in pdfs],
            "bundles": [str(b) for b in bundles],
            "synthetic_mode": bool(args.synthetic),
        },
        "stages": [asdict(s) for s in stages],
        "r4_cutover_thresholds": build_r4_thresholds(baselines),
    }

    md = render_markdown(report)
    print(md, end="")

    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    if args.markdown_out:
        out_md = Path(args.markdown_out)
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_md.write_text(md, encoding="utf-8")

    return 1 if any_fail else 0


if __name__ == "__main__":
    raise SystemExit(main())
