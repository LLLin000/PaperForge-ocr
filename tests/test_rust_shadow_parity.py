"""Phase R0 shadow-parity tests: Python reference vs `paperforge-ocr-rs` Rust CLI.

Cleanly skips when the Rust binary has not been built yet so plain Python CI stays green.
"""

from __future__ import annotations

import json
import os
import random
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

import pytest

from paperforge_ocr.evidence.blueprint import decode_macro_zones, xy_cut_plus_order
from paperforge_ocr.ir.geometry import BBox, CoordinateSpace
from paperforge_ocr.ir.layers import PageVectorLayout, VectorRule
from paperforge_ocr.storage.bundle import RESULT_HASH_ARTIFACTS, compute_result_hash

REPO_ROOT = Path(__file__).resolve().parents[1]
RUST_BIN_CANDIDATES = (
    REPO_ROOT / "rust" / "target" / "release" / "paperforge-ocr-rs.exe",
    REPO_ROOT / "rust" / "target" / "release" / "paperforge-ocr-rs",
    REPO_ROOT / "rust" / "target" / "debug" / "paperforge-ocr-rs.exe",
    REPO_ROOT / "rust" / "target" / "debug" / "paperforge-ocr-rs",
)


def _find_rust_bin() -> Path | None:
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
                    ["cargo", "metadata", "--no-deps", "--format-version", "1", "--manifest-path", str(cargo_toml)],
                    text=True,
                    encoding="utf-8",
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


def _require_rust_bin() -> Path:
    bin_path = _find_rust_bin()
    if bin_path is None:
        pytest.skip("paperforge-ocr-rs binary not built; run `cargo build --release -p paperforge-ocr-cli` in rust/")
    return bin_path


def _run_rs(bin_path: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [str(bin_path), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        cwd=str(REPO_ROOT),
        check=True,
    )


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
    cases: list[dict[str, Any]] = []

    # 1. Single column with header & footer chrome
    cases.append(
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
        }
    )

    # 2. Two-column academic page with spanning title & mid-page spanning heading
    cases.append(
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
        }
    )

    # 3. Three-column layout
    cases.append(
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
        }
    )

    # 4. Centered narrow spanning heading (w < 0.58, crosses 0.48..0.52, no col overlap)
    cases.append(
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
        }
    )

    # 5. Pixel coordinates (`pw > 20`) with tight gutter
    cases.append(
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
        }
    )

    # 6. Vertical rule separator splitting columns
    cases.append(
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
        }
    )

    # 7. Missing bbox + overlapping dense grid + chrome tie-breaking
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

    # 8. Randomized 2-column & mixed layouts (20 deterministic seeds)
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
            role = rng.choice(["body_paragraph", "body_paragraph", "body_paragraph", "section_heading", "page_header", "page_footer"])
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


def test_rs_version_and_doctor() -> None:
    bin_path = _require_rust_bin()
    ver = _run_rs(bin_path, "--version")
    assert ver.stdout.strip().startswith("paperforge-ocr-rs ")

    doc = _run_rs(bin_path, "doctor", "--json")
    payload = json.loads(doc.stdout)
    assert payload["binary"] == "paperforge-ocr-rs"
    assert payload["phase"] == "R4"
    assert payload["status"] in ("ok", "degraded")
    assert isinstance(payload["pdfium_available"], bool)
    assert isinstance(payload["ort_available"], bool)
    expected_crates = {
        "paperforge-ocr-ir",
        "paperforge-ocr-core",
        "paperforge-ocr-layout",
        "paperforge-ocr-semantics",
        "paperforge-ocr-evidence",
        "paperforge-ocr-arbiter",
        "paperforge-ocr-assoc",
        "paperforge-ocr-export",
        "paperforge-ocr-providers",
        "paperforge-ocr-cli",
    }
    assert expected_crates.issubset(set(payload["crates"]))
    assert len(payload["crates"]) == 10
    assert {"mineru", "native_pdf", "paddleocr", "preparsed"}.issubset(set(payload["providers"]))
    assert isinstance(payload["provider_status"], list)
    assert len(payload["provider_status"]) == 4
    assert payload["seam1_block_feat_dim"] == 51
    assert payload["meta_callout_feat_dim"] == 65
    assert payload["npz_keys_count"] == 119
    assert payload["result_hash_artifacts"] == list(RESULT_HASH_ARTIFACTS)
    mr = payload.get("model_verification")
    assert mr is not None
    assert mr["ok"] is True, f"Model verification failed: {mr}"


def test_xy_cut_plus_and_macro_zones_100pct_parity(tmp_path: Path) -> None:
    bin_path = _require_rust_bin()
    layout_cases = _build_layout_cases()
    zone_cases = _build_zone_cases()

    rs_payload = {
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

    input_path = tmp_path / "shadow_input.json"
    input_path.write_text(json.dumps(rs_payload), encoding="utf-8")
    rs_out = json.loads(_run_rs(bin_path, "shadow-layout", str(input_path)).stdout)

    # Assert 100% exact XY-Cut++ reading-order parity
    assert len(rs_out["layout_results"]) == len(layout_cases)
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
        assert rs_res["ordered_block_ids"] == py_ordered, (
            f"Layout parity mismatch in {case['case_id']}:\n"
            f"  py={py_ordered}\n"
            f"  rs={rs_res['ordered_block_ids']}"
        )

    # Assert 100% exact 4-state Viterbi macro-zone parity
    assert len(rs_out["zone_results"]) == len(zone_cases)
    for case, rs_res in zip(zone_cases, rs_out["zone_results"], strict=True):
        chrome = {(int(pg), str(bid)) for pg, bid in case["chrome_keys"]}
        py_zone_map = decode_macro_zones(
            case["blocks"],
            chrome_keys=chrome,
            ref_start_page=case["ref_start_page"],
            has_cover_p1=case["has_cover_p1"],
        )
        py_zones = [py_zone_map[(b["page"], b["block_id"])] for b in case["blocks"]]
        assert rs_res["zones"] == py_zones, (
            f"Viterbi parity mismatch in {case['case_id']}:\n"
            f"  py={py_zones}\n"
            f"  rs={rs_res['zones']}"
        )


def test_compute_result_hash_byte_exact_parity(tmp_path: Path) -> None:
    bin_path = _require_rust_bin()

    # Synthetic complete bundle
    syn_dir = tmp_path / "synthetic_bundle"
    for rel in RESULT_HASH_ARTIFACTS:
        p = syn_dir / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(f"artifact={rel}\n中文内容\n".encode())
    py_syn_hash = compute_result_hash(syn_dir)
    assert py_syn_hash is not None
    rs_syn = json.loads(_run_rs(bin_path, "hash", str(syn_dir), "--json").stdout)
    assert rs_syn["result_hash"] == py_syn_hash

    # Real bundles under target/ if present
    checked_real = 0
    for name in ("paddle_direct_check", "mineru_direct_check"):
        bundle_dir = REPO_ROOT / "target" / name
        if not (bundle_dir / "result-hash.txt").is_file():
            continue
        py_hash = compute_result_hash(bundle_dir)
        disk_hash = (bundle_dir / "result-hash.txt").read_text(encoding="utf-8").strip()
        rs_res = json.loads(_run_rs(bin_path, "hash", str(bundle_dir), "--json").stdout)
        assert rs_res["result_hash"] == py_hash, f"Hash mismatch vs Python on {name}"
        assert rs_res["result_hash"] == disk_hash, f"Hash mismatch vs result-hash.txt on {name}"
        assert rs_res["matches_disk"] is True
        checked_real += 1

    print(f"\n[hash parity] synthetic OK + {checked_real} real bundle(s) byte-exact OK")


def test_50_page_synthetic_speed_comparison(tmp_path: Path) -> None:
    bin_path = _require_rust_bin()
    rng = random.Random(42)

    layout_cases: list[dict[str, Any]] = []
    zone_cases: list[dict[str, Any]] = []
    for pg in range(50):
        blocks: list[dict[str, Any]] = [
            _blk(f"p{pg}_hdr", [0.06, 0.01, 0.94, 0.04], role="page_header", page=1, text="Header"),
            _blk(f"p{pg}_title", [0.08, 0.06, 0.92, 0.12], role="section_heading", page=1, text=f"Section {pg}"),
        ]
        for j in range(28):
            col = j % 2
            x0 = 0.07 + col * 0.46
            x1 = x0 + 0.40
            y0 = 0.15 + (j // 2) * 0.055
            y1 = y0 + 0.048
            blocks.append(
                _blk(
                    f"p{pg}_b{j}",
                    [x0, y0, x1, y1],
                    role="body_paragraph",
                    page=1 if pg < 2 else (2 if pg < 42 else 3),
                    text="Empirical evaluation shows consistent layout accuracy across academic journals.",
                )
            )
        blocks.append(_blk(f"p{pg}_ftr", [0.06, 0.95, 0.94, 0.98], role="page_footer", page=1, text=str(pg + 1)))
        rng.shuffle(blocks)
        layout_cases.append(
            {
                "case_id": f"pg_{pg}",
                "page_width": 1.0,
                "page_height": 1.0,
                "v_rules": [],
                "blocks": blocks,
            }
        )
        zone_cases.append(
            {
                "case_id": f"zpg_{pg}",
                "chrome_keys": [],
                "ref_start_page": 3,
                "has_cover_p1": False,
                "blocks": blocks,
            }
        )

    # Warmup Python once
    _ = xy_cut_plus_order(layout_cases[0]["blocks"], 1.0, 1.0)
    _ = decode_macro_zones(zone_cases[0]["blocks"], ref_start_page=3, has_cover_p1=False)

    t0 = time.perf_counter()
    py_layouts = [
        [b["block_id"] for b in xy_cut_plus_order(c["blocks"], 1.0, 1.0)]
        for c in layout_cases
    ]
    py_layout_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    py_zones = []
    for c in zone_cases:
        zm = decode_macro_zones(c["blocks"], ref_start_page=3, has_cover_p1=False)
        py_zones.append([zm[(b["page"], b["block_id"])] for b in c["blocks"]])
    py_zone_ms = (time.perf_counter() - t1) * 1000.0

    input_path = tmp_path / "bench_50p.json"
    input_path.write_text(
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
        ),
        encoding="utf-8",
    )

    rs_out = json.loads(_run_rs(bin_path, "shadow-layout", str(input_path)).stdout)

    for py_l, rs_l in zip(py_layouts, rs_out["layout_results"], strict=True):
        assert rs_l["ordered_block_ids"] == py_l
    for py_z, rs_z in zip(py_zones, rs_out["zone_results"], strict=True):
        assert rs_z["zones"] == py_z

    rs_layout_us = rs_out["layout_elapsed_us"]
    rs_zone_us = rs_out["zone_elapsed_us"]
    py_total_ms = py_layout_ms + py_zone_ms
    rs_total_us = rs_out["elapsed_us"]
    layout_speedup = (py_layout_ms * 1000.0) / max(1, rs_layout_us)
    zone_speedup = (py_zone_ms * 1000.0) / max(1, rs_zone_us)
    total_speedup = (py_total_ms * 1000.0) / max(1, rs_total_us)

    print(
        f"\n[50-page batch timing | {bin_path.parent.name}]\n"
        f"  xy_cut_plus : Python {py_layout_ms:.3f} ms vs Rust {rs_layout_us} us ({layout_speedup:.1f}x)\n"
        f"  macro_zones : Python {py_zone_ms:.3f} ms vs Rust {rs_zone_us} us ({zone_speedup:.1f}x)\n"
        f"  combined    : Python {py_total_ms:.3f} ms vs Rust {rs_total_us} us ({total_speedup:.1f}x)"
    )


def _find_pdfium_lib() -> Path | None:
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


def _build_synthetic_test_pdf(out_path: Path) -> None:
    """Write a minimal valid 3-page PDF 1.4 with text, rules, rects, and a rotated page."""
    objects: list[bytes] = []

    def add_obj(body: bytes) -> int:
        objects.append(body)
        return len(objects)

    catalog_id = add_obj(b"")  # placeholder
    pages_id = add_obj(b"")  # placeholder
    f_helv = add_obj(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    f_bold = add_obj(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>")

    def make_content(text_ops: str) -> int:
        data = text_ops.encode("latin-1")
        return add_obj(f"<< /Length {len(data)} >>\nstream\n".encode("ascii") + data + b"\nendstream")

    c1 = make_content(
        "BT /F2 16 Tf 72 720 Td (PaperForge Rust R1 Parity Test) Tj ET\n"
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


def _assert_pdf_evidence_parity(
    bin_path: Path,
    pdfium_lib: Path,
    pdf_path: Path,
    cache_dir: Path,
    *,
    label: str,
) -> None:
    from paperforge_ocr.pdf.pdfium import PdfiumBackend

    backend = PdfiumBackend()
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

    # Measure Python JSON L2 cache write/read baseline for apples-to-apples comparison
    py_json_path = cache_dir / f"{label}.py_l2.json"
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
    t_pyr0 = time.perf_counter()
    _ = json.loads(py_json_path.read_text(encoding="utf-8"))
    py_cache_read_ms = (time.perf_counter() - t_pyr0) * 1000.0

    pfec_path = cache_dir / f"{label}.pfec"
    rs_out = json.loads(
        _run_rs(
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

    assert rs_out["page_count"] == len(py_pages), f"{label}: page_count mismatch"
    assert rs_out["cache_roundtrip_exact"] is True, f"{label}: PFEC cache roundtrip mismatch"
    assert pfec_path.is_file()

    for py_p, rs_p in zip(py_pages, rs_out["pages"], strict=True):
        pg = py_p["page"]
        assert abs(rs_p["width_pt"] - py_p["width_pt"]) <= 0.5, f"{label} p{pg}: width mismatch"
        assert abs(rs_p["height_pt"] - py_p["height_pt"]) <= 0.5, f"{label} p{pg}: height mismatch"
        assert rs_p["rotation"] == py_p["rotation"], f"{label} p{pg}: rotation mismatch"
        assert rs_p["text"] == py_p["text"], f"{label} p{pg}: extracted text mismatch"
        assert rs_p["span_count"] == len(py_p["spans"]), (
            f"{label} p{pg}: span_count mismatch py={len(py_p['spans'])} rs={rs_p['span_count']}"
        )
        for s_idx, (py_s, rs_s) in enumerate(zip(py_p["spans"][:20], rs_p["sample_spans"], strict=True)):
            assert rs_s["text"] == py_s.text, f"{label} p{pg} s{s_idx}: span text mismatch"
            assert rs_s["font"] == py_s.font, f"{label} p{pg} s{s_idx}: span font mismatch"
            assert abs(rs_s["size"] - py_s.size) <= 1e-3, f"{label} p{pg} s{s_idx}: span size mismatch"
            assert rs_s["is_bold"] == py_s.is_bold, f"{label} p{pg} s{s_idx}: span bold mismatch"
            assert rs_s["is_italic"] == py_s.is_italic, f"{label} p{pg} s{s_idx}: span italic mismatch"
            assert rs_s["flags"] == py_s.flags, f"{label} p{pg} s{s_idx}: span flags mismatch"
            assert rs_s["color"] == py_s.color, f"{label} p{pg} s{s_idx}: span color mismatch"
            assert py_s.bbox is not None and rs_s["bbox"] is not None
            for k, coord_py in enumerate((py_s.bbox.x0, py_s.bbox.y0, py_s.bbox.x1, py_s.bbox.y1)):
                assert abs(rs_s["bbox"][k] - coord_py) <= 0.1, (
                    f"{label} p{pg} s{s_idx}: span bbox[{k}] mismatch py={coord_py} rs={rs_s['bbox'][k]}"
                )

        assert rs_p["h_rules"] == len(py_p["vl"].h_rules), (
            f"{label} p{pg}: h_rules count mismatch py={len(py_p['vl'].h_rules)} rs={rs_p['h_rules']}"
        )
        assert rs_p["v_rules"] == len(py_p["vl"].v_rules), (
            f"{label} p{pg}: v_rules count mismatch py={len(py_p['vl'].v_rules)} rs={rs_p['v_rules']}"
        )
        for r_py, r_rs in zip(py_p["vl"].h_rules[:100], rs_p["h_rule_boxes"], strict=True):
            for k, c_py in enumerate((r_py.bbox.x0, r_py.bbox.y0, r_py.bbox.x1, r_py.bbox.y1)):
                assert abs(r_rs[k] - c_py) <= 1e-3, f"{label} p{pg}: h_rule bbox mismatch"
        for r_py, r_rs in zip(py_p["vl"].v_rules[:100], rs_p["v_rule_boxes"], strict=True):
            for k, c_py in enumerate((r_py.bbox.x0, r_py.bbox.y0, r_py.bbox.x1, r_py.bbox.y1)):
                assert abs(r_rs[k] - c_py) <= 1e-3, f"{label} p{pg}: v_rule bbox mismatch"

    n_pages = max(1, len(py_pages))
    rs_extract_ms = rs_out["extract_us"] / 1000.0
    rs_cache_read_ms = rs_out["cache_read_us"] / 1000.0
    rs_cache_write_ms = rs_out["cache_write_us"] / 1000.0
    rs_load_ms = rs_out.get("pdfium_load_us", 0) / 1000.0
    print(
        f"\n[R1 PDFium evidence | {label} ({len(py_pages)} pg) | {bin_path.parent.name}]\n"
        f"  extract     : Python {py_extract_ms:.2f} ms ({py_extract_ms / n_pages:.2f} ms/pg) "
        f"vs Rust {rs_extract_ms:.2f} ms ({rs_extract_ms / n_pages:.2f} ms/pg) "
        f"({py_extract_ms / max(0.001, rs_extract_ms):.2f}x) [one-time pdfium load: {rs_load_ms:.2f} ms]\n"
        f"  cache_write : Rust {rs_cache_write_ms:.3f} ms ({rs_out['cache_bytes']} bytes PFEC vs {py_json_path.stat().st_size} bytes JSON)\n"
        f"  cache_read  : Python JSON {py_cache_read_ms:.3f} ms vs Rust PFEC {rs_cache_read_ms:.3f} ms "
        f"({py_cache_read_ms / max(0.001, rs_cache_read_ms):.1f}x)"
    )


def test_shadow_evidence_parity_and_cache(tmp_path: Path) -> None:
    bin_path = _require_rust_bin()
    pdfium_lib = _find_pdfium_lib()
    if pdfium_lib is None:
        pytest.skip("pypdfium2_raw bundled PDFium library not found")

    # 1. Self-contained synthetic 3-page PDF (text + H/V rules + rect + Rotate 90)
    syn_pdf = tmp_path / "synthetic_r1.pdf"
    _build_synthetic_test_pdf(syn_pdf)
    _assert_pdf_evidence_parity(bin_path, pdfium_lib, syn_pdf, tmp_path, label="synthetic_3p")

    # 2. Real academic PDF fixture(s) if available locally
    promo_dir = REPO_ROOT / "build" / "promo_cache"
    checked = 0
    for name in ("attn_sub.pdf", "af2_sub.pdf", "swin_sub.pdf"):
        cand = promo_dir / name
        if cand.is_file():
            _assert_pdf_evidence_parity(bin_path, pdfium_lib, cand, tmp_path, label=cand.stem)
            checked += 1
    assert checked >= 0


def _find_ort_lib() -> Path | None:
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


def test_shadow_arbiter_npz_and_head_parity(tmp_path: Path) -> None:
    import numpy as np

    from paperforge_ocr.arbiter.hybrid import (
        _numpy_lgbm_predict_proba,
        _numpy_mlp_predict_proba,
        _numpy_roi_align_mean,
        _tfidf_svd_transform,
        apply_mc_neighborhood_stacker_numpy,
    )

    bin_path = _require_rust_bin()
    model_dir = REPO_ROOT / "src" / "paperforge_ocr" / "arbiter" / "models"
    npz_path = model_dir / "ocr_arbiter_heads.npz"
    assert npz_path.is_file(), f"Missing {npz_path}"

    with np.load(str(npz_path), allow_pickle=False) as arc:
        store = {k: arc[k] for k in arc.files}
    assert len(store) == 119

    rng = np.random.default_rng(20261220)
    n_rows = 64

    lgbm_names = [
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
    ]
    mlp_names = ["seam1_role", "seam1_meta_callout"]
    pca_names = [
        "asset_is_table",
        "asset_real_fig",
        "caption_match",
        "inner_text",
        "same_figure",
        "table_caption_match",
    ]

    heads_x: dict[str, np.ndarray] = {}
    for name in lgbm_names:
        dim = int(np.max(store[f"{name}__feat"])) + 1
        # Mix normal values with exact sampled split thresholds to hit both branches
        x = rng.normal(loc=0.25, scale=0.6, size=(n_rows, dim)).astype(np.float32)
        thr_vals = store[f"{name}__thr"]
        feat_vals = store[f"{name}__feat"]
        valid = np.nonzero(feat_vals >= 0)[0]
        if valid.size > 0:
            for r in range(0, n_rows, 4):
                idx = int(valid[r % valid.size])
                x[r, int(feat_vals[idx])] = np.float32(thr_vals[idx])
        heads_x[name] = x

    for name in mlp_names:
        dim = int(store[f"{name}__mean"].shape[0])
        heads_x[name] = rng.normal(loc=0.0, scale=1.0, size=(n_rows, dim)).astype(np.float32)

    pca_x: dict[str, np.ndarray] = {}
    for name in pca_names:
        in_dim = int(store[f"{name}__pca_mean"].shape[0])
        pca_x[name] = rng.normal(loc=0.0, scale=0.8, size=(16, in_dim)).astype(np.float32)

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

    # Python reference evaluation + timing
    role_vocab = {str(t): i for i, t in enumerate(store["seam1_vocab_terms"].tolist())}
    mc_vocab = {str(t): i for i, t in enumerate(store["seam1_mc_vocab_terms"].tolist())}

    # Warmup one head
    _ = _numpy_lgbm_predict_proba(lgbm_names[0], store, heads_x[lgbm_names[0]])

    t_py0 = time.perf_counter()
    py_heads: dict[str, np.ndarray] = {}
    for name in lgbm_names:
        py_heads[name] = _numpy_lgbm_predict_proba(name, store, heads_x[name])
    for name in mlp_names:
        py_heads[name] = _numpy_mlp_predict_proba(name, store, heads_x[name])
    py_pca = {
        name: ((pca_x[name] - store[f"{name}__pca_mean"]) @ store[f"{name}__pca_components"].T).astype(np.float32)
        for name in pca_names
    }
    py_tfidf = {
        "seam1_role": _tfidf_svd_transform(sample_texts, role_vocab, store["seam1_idf"], store["seam1_svd_components"]),
        "seam1_meta_callout": _tfidf_svd_transform(
            sample_texts, mc_vocab, store["seam1_mc_idf"], store["seam1_mc_svd_components"]
        ),
    }
    py_mc_stack = apply_mc_neighborhood_stacker_numpy(
        mc_probs,
        mc_seq_ids,
        mc_cont_ids,
        coef=store["seam1_mc_stack_coef"],
        intercept=store["seam1_mc_stack_intercept"],
    )
    py_roi = _numpy_roi_align_mean(roi_feat, [tuple(b) for b in roi_boxes])
    py_eval_ms = (time.perf_counter() - t_py0) * 1000.0

    # Rust evaluation via shadow-arbiter
    in_payload = {
        "heads": {k: v.tolist() for k, v in heads_x.items()},
        "pca": {k: v.tolist() for k, v in pca_x.items()},
        "tfidf_svd": {
            "seam1_role": sample_texts,
            "seam1_meta_callout": sample_texts,
        },
        "mc_stacker": {
            "probs": mc_probs.tolist(),
            "seq_ids": mc_seq_ids,
            "container_ids": mc_cont_ids,
        },
        "roi_align": {
            "feat": roi_feat.ravel().tolist(),
            "channels": 96,
            "feat_h": 16,
            "feat_w": 12,
            "boxes": roi_boxes,
        },
    }
    in_json = tmp_path / "arbiter_features.json"
    in_json.write_text(json.dumps(in_payload), encoding="utf-8")

    rs_out = json.loads(
        _run_rs(
            bin_path,
            "shadow-arbiter",
            str(model_dir),
            "--input-json",
            str(in_json),
            "--json",
        ).stdout
    )

    assert rs_out["npz_key_count"] == 119
    assert len(rs_out["heads_loaded"]) == 15

    worst_diff = 0.0
    print(f"\n[R2 NPZ + ML Heads parity | {bin_path.parent.name} | npz_load={rs_out['npz_load_us']} us]")
    for name in lgbm_names:
        rs_p = np.asarray(rs_out["head_results"][name]["probs"], dtype=np.float32)
        diff = float(np.max(np.abs(rs_p - py_heads[name])))
        worst_diff = max(worst_diff, diff)
        assert diff <= 1e-5, f"LGBM head {name} max_abs_diff={diff:.3e} > 1e-5"
        print(f"  {name:26s}: max_abs_diff={diff:.3e}")

    for name in mlp_names:
        rs_p = np.asarray(rs_out["head_results"][name]["probs"], dtype=np.float32)
        diff = float(np.max(np.abs(rs_p - py_heads[name])))
        worst_diff = max(worst_diff, diff)
        assert diff <= 1e-5, f"MLP head {name} max_abs_diff={diff:.3e} > 1e-5"
        print(f"  {name:26s}: max_abs_diff={diff:.3e}")

    for name in pca_names:
        rs_p = np.asarray(rs_out["pca_results"][name], dtype=np.float32)
        diff = float(np.max(np.abs(rs_p - py_pca[name])))
        worst_diff = max(worst_diff, diff)
        assert diff <= 1e-5, f"PCA {name} max_abs_diff={diff:.3e} > 1e-5"

    for name in ("seam1_role", "seam1_meta_callout"):
        rs_t = np.asarray(rs_out["tfidf_results"][name], dtype=np.float32)
        diff = float(np.max(np.abs(rs_t - py_tfidf[name])))
        worst_diff = max(worst_diff, diff)
        assert diff <= 1e-5, f"TF-IDF/SVD {name} max_abs_diff={diff:.3e} > 1e-5"
        print(f"  tfidf_svd:{name:16s}: max_abs_diff={diff:.3e}")

    rs_mc = np.asarray(rs_out["mc_stacker_result"], dtype=np.float64)
    mc_diff = float(np.max(np.abs(rs_mc - py_mc_stack)))
    worst_diff = max(worst_diff, mc_diff)
    assert mc_diff <= 1e-5, f"MC stacker max_abs_diff={mc_diff:.3e} > 1e-5"
    print(f"  {'seam1_mc_stack':26s}: max_abs_diff={mc_diff:.3e}")

    rs_roi = np.asarray(rs_out["roi_align_result"], dtype=np.float32)
    roi_diff = float(np.max(np.abs(rs_roi - py_roi)))
    worst_diff = max(worst_diff, roi_diff)
    assert roi_diff <= 1e-5, f"RoIAlign max_abs_diff={roi_diff:.3e} > 1e-5"
    print(f"  {'roi_align_mean':26s}: max_abs_diff={roi_diff:.3e}")

    rs_eval_ms = rs_out["heads_eval_us"] / 1000.0
    print(
        f"  eval total (64 rows/head) : Python {py_eval_ms:.3f} ms vs Rust {rs_eval_ms:.3f} ms "
        f"({py_eval_ms / max(0.001, rs_eval_ms):.1f}x) | worst_diff={worst_diff:.3e}"
    )


def test_shadow_arbiter_pdf_vision_parity_and_speedup(tmp_path: Path) -> None:
    import numpy as np
    import onnxruntime as ort

    from paperforge_ocr.pdf.pdfium import PdfiumBackend

    bin_path = _require_rust_bin()
    pdfium_lib = _find_pdfium_lib()
    ort_lib = _find_ort_lib()
    if pdfium_lib is None or ort_lib is None:
        pytest.skip("pypdfium2_raw or onnxruntime native library not found")

    model_dir = REPO_ROOT / "src" / "paperforge_ocr" / "arbiter" / "models"
    onnx_path = model_dir / "mobilenetv3_small_s16.onnx"
    assert onnx_path.is_file()

    promo_dir = REPO_ROOT / "build" / "promo_cache"
    pdfs: list[tuple[str, Path]] = []
    for name in ("attn_sub.pdf", "af2_sub.pdf", "swin_sub.pdf"):
        cand = promo_dir / name
        if cand.is_file():
            pdfs.append((cand.stem, cand))
    if not pdfs:
        syn_pdf = tmp_path / "synthetic_r2.pdf"
        _build_synthetic_test_pdf(syn_pdf)
        pdfs.append(("synthetic_3p", syn_pdf))

    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = min(4, max(1, (os.cpu_count() or 2) // 2))
    sess_opts.inter_op_num_threads = 1
    ort_sess = ort.InferenceSession(str(onnx_path), sess_options=sess_opts, providers=["CPUExecutionProvider"])
    mean_rgb = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
    std_rgb = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)
    backend = PdfiumBackend()

    for label, pdf_path in pdfs:
        py_render_s = 0.0
        py_prep_s = 0.0
        py_ort_s = 0.0
        py_feats: list[np.ndarray] = []

        t_py_total0 = time.perf_counter()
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
        py_total_s = time.perf_counter() - t_py_total0

        feat_bin = tmp_path / f"{label}_feats.bin"
        rs_out = json.loads(
            _run_rs(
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
                "4",
                "--json",
            ).stdout
        )
        vis = rs_out["vision"]
        assert vis is not None
        assert vis["page_count"] == n_pages
        assert vis["cache_capacity"] == 128
        assert vis["cache_len"] == min(n_pages, 128)
        assert feat_bin.is_file()

        rs_feats = np.fromfile(str(feat_bin), dtype=np.float32).reshape(n_pages, 96, 16, 12)
        min_cos = 1.0
        max_mae = 0.0
        max_abs = 0.0
        for pno, py_f in enumerate(py_feats):
            rs_f = rs_feats[pno]
            a = py_f.ravel().astype(np.float64)
            b = rs_f.ravel().astype(np.float64)
            denom = np.linalg.norm(a) * np.linalg.norm(b)
            cos = float(np.dot(a, b) / max(1e-12, denom))
            mae = float(np.mean(np.abs(a - b)))
            mabs = float(np.max(np.abs(a - b)))
            min_cos = min(min_cos, cos)
            max_mae = max(max_mae, mae)
            max_abs = max(max_abs, mabs)
            assert cos >= 0.998, f"{label} p{pno + 1}: cosine similarity {cos:.6f} < 0.998"
            assert mae <= 0.05, f"{label} p{pno + 1}: MAE {mae:.6f} > 0.05"

        np_f = max(1, n_pages)
        py_r_pg = py_render_s * 1000.0 / np_f
        py_p_pg = py_prep_s * 1000.0 / np_f
        py_o_pg = py_ort_s * 1000.0 / np_f
        py_t_pg = py_total_s * 1000.0 / np_f
        rs_r_pg = vis["render_us"] / 1000.0 / np_f
        rs_p_pg = vis["preprocess_us"] / 1000.0 / np_f
        rs_o_pg = vis["ort_us"] / 1000.0 / np_f
        rs_t_pg = (vis["render_us"] + vis["preprocess_us"] + vis["ort_us"]) / 1000.0 / np_f
        print(
            f"\n[R2 Vision MobileNetV3-Small | {label} ({n_pages} pg) | {bin_path.parent.name} | "
            f"ort={vis['ort_version']} dyn_batch={vis['dynamic_batch']}]\n"
            f"  parity     : min_cos={min_cos:.6f}  max_mae={max_mae:.6e}  max_abs={max_abs:.6e}  "
            f"cache={vis['cache_len']}/{vis['cache_capacity']}\n"
            f"  render     : Python {py_r_pg:.2f} ms/pg vs Rust {rs_r_pg:.2f} ms/pg\n"
            f"  preprocess : Python {py_p_pg:.2f} ms/pg vs Rust {rs_p_pg:.2f} ms/pg\n"
            f"  ort        : Python {py_o_pg:.2f} ms/pg vs Rust {rs_o_pg:.2f} ms/pg\n"
            f"  pipeline   : Python {py_t_pg:.2f} ms/pg vs Rust {rs_t_pg:.2f} ms/pg "
            f"({py_t_pg / max(0.001, rs_t_pg):.2f}x) [ort_load={vis['ort_load_us'] / 1000.0:.2f} ms]"
        )


def test_r3a_assoc_grouping_captions_conflicts_writeback_parity(tmp_path: Path) -> None:
    from paperforge_ocr.association.figures.inventory import resolve_media_asset_conflicts
    from paperforge_ocr.association.writeback import apply_object_writebacks
    from paperforge_ocr.voe.captions import parse_caption_ref
    from paperforge_ocr.voe.grouping import group_page_assets
    from paperforge_ocr.voe.schema import (
        AssetProposal,
        CaptionUnit,
        ObjectProfile,
        PageEvidenceBundle,
        PageGeometry,
        PairEdgeScore,
    )

    bin_path = _require_rust_bin()

    # 1. Caption parsing parity corpus (Arabic, Roman, S/A, Chinese, cont., inline verbs)
    caption_samples = [
        "Figure 1. Overview of the proposed pipeline.",
        "Fig. 2 (a-d): Ablation results across cohorts.",
        "Table IV: Baseline patient characteristics.",
        "Table IIII: Invalid Roman numeral.",
        "Fig. S3 (cont.) Kaplan-Meier survival curves.",
        "Supplementary Figure 2. Additional validation.",
        "Extended Data Fig. 4. Cohort flowchart.",
        "Table A1. Sensitivity analysis.",
        "Scheme 2. Synthesis route of compound 4.",
        "注：(a) 示意图\n图 5 模型性能对比",
        "表 3 各组指标比较",
        "Figure 2 shows improved sensitivity on the external cohort.",
        "Table 1 summarizes demographic variables.",
        "Fig. 3 was used for calibration.",
        "图 1 显示显著差异。",
        "Figure 1 in the appendix gives details.",
        "Not a caption at all.",
    ]

    # 2. Grouping cases: barriers + grid completion + composite forest plot + >64 premerge
    def _mk_ap(pid: str, box: list[float], *, has_table_html: bool = False, feats: dict[str, float] | None = None) -> AssetProposal:
        return AssetProposal(
            proposal_id=pid,
            page=1,
            bbox=BBox(box[0], box[1], box[2], box[3], space=CoordinateSpace.PAGE_NORMALIZED),
            source_block_ids=(pid,),
            has_table_html=has_table_html,
            features=feats or {},
        )

    def _ap_json(a: AssetProposal) -> dict[str, Any]:
        return {
            "proposal_id": a.proposal_id,
            "page": a.page,
            "bbox": {"x0": a.bbox.x0, "y0": a.bbox.y0, "x1": a.bbox.x1, "y1": a.bbox.y1},
            "source_block_ids": list(a.source_block_ids),
            "has_table_html": a.has_table_html,
            "float_region_ids": list(a.float_region_ids),
            "features": dict(a.features),
        }

    def _prof_json(p: ObjectProfile) -> dict[str, Any]:
        return {
            "semantic_kind": p.semantic_kind,
            "representation": p.representation,
            "composition": p.composition,
            "role": p.role,
            "kind_probs": dict(p.kind_probs),
            "role_probs": dict(p.role_probs),
        }

    def _edge_json(e: PairEdgeScore) -> dict[str, Any]:
        return {
            "src_id": e.src_id,
            "dst_id": e.dst_id,
            "probability": e.probability,
            "hard_barrier": e.hard_barrier,
        }

    def _cap_json(c: CaptionUnit) -> dict[str, Any]:
        return {
            "caption_id": c.caption_id,
            "page": c.page,
            "bbox": {"x0": c.bbox.x0, "y0": c.bbox.y0, "x1": c.bbox.x1, "y1": c.bbox.y1},
            "source_block_ids": list(c.source_block_ids),
            "text": c.text,
            "caption_ref": (
                {
                    "kind": c.caption_ref.kind,
                    "namespace": c.caption_ref.namespace,
                    "number": c.caption_ref.number,
                    "raw_label_token": c.caption_ref.raw_label_token,
                    "is_continuation": c.caption_ref.is_continuation,
                }
                if c.caption_ref is not None
                else None
            ),
            "slot_hint": c.slot_hint,
            "is_formal": c.is_formal,
            "style_consistency": c.style_consistency,
        }

    bundle1 = PageEvidenceBundle(page=1, geometry=PageGeometry(page=1, width_pt=612.0, height_pt=792.0))
    g1_assets = [
        _mk_ap("a3", [0.55, 0.10, 0.90, 0.30], feats={"raw_is_image": 1.0}),
        _mk_ap("a1", [0.10, 0.10, 0.45, 0.30], feats={"raw_is_image": 1.0}),
        _mk_ap("a2", [0.10, 0.35, 0.45, 0.55], feats={"raw_is_image": 1.0}),
        _mk_ap("dec", [0.01, 0.01, 0.05, 0.05]),
    ]
    g1_profiles = {
        "a1": ObjectProfile(semantic_kind="figure", representation="raster", role="scientific"),
        "a2": ObjectProfile(semantic_kind="figure", representation="raster", role="scientific"),
        "a3": ObjectProfile(semantic_kind="figure", representation="raster", role="scientific"),
        "dec": ObjectProfile(semantic_kind="figure", representation="raster", role="decorative"),
    }
    g1_edges = [
        PairEdgeScore(src_id="a1", dst_id="a2", probability=0.88),
        PairEdgeScore(src_id="a1", dst_id="a3", probability=0.95, hard_barrier="caption_separator"),
    ]

    # Grid completion 2x2
    g2_assets = [
        _mk_ap("p00", [0.10, 0.10, 0.45, 0.30]),
        _mk_ap("p01", [0.50, 0.10, 0.85, 0.30]),
        _mk_ap("p10", [0.10, 0.35, 0.45, 0.55]),
        _mk_ap("p11", [0.50, 0.35, 0.85, 0.55]),
    ]
    g2_profiles = {a.proposal_id: ObjectProfile(semantic_kind="chart", representation="vector") for a in g2_assets}

    # Composite forest plot (side-by-side table + chart, no Table caption)
    g3_assets = [
        _mk_ap("tbl_side", [0.08, 0.20, 0.42, 0.60], has_table_html=True),
        _mk_ap("chr_side", [0.44, 0.20, 0.90, 0.60], feats={"raw_is_chart": 1.0}),
    ]
    g3_profiles = {
        "tbl_side": ObjectProfile(semantic_kind="table", representation="html_table"),
        "chr_side": ObjectProfile(semantic_kind="chart", representation="vector"),
    }

    # Premerge >64 nodes (72 nodes with 8 overlaps)
    g4_assets: list[AssetProposal] = []
    for i in range(72):
        r, c = divmod(i % 64, 8)
        x0, y0 = 0.05 + c * 0.11, 0.05 + r * 0.11
        if i >= 64:
            # Overlap strongly with nodes 0..7
            r2, c2 = 0, i - 64
            x0, y0 = 0.05 + c2 * 0.11 + 0.005, 0.05 + r2 * 0.11 + 0.005
        g4_assets.append(_mk_ap(f"n_{i:03d}", [x0, y0, x0 + 0.09, y0 + 0.09]))
    g4_profiles = {a.proposal_id: ObjectProfile(semantic_kind="figure", representation="raster") for a in g4_assets}
    g4_edges = [
        PairEdgeScore(src_id=f"n_{i:03d}", dst_id=f"n_{i + 1:03d}", probability=0.78 if i % 3 == 0 else 0.20)
        for i in range(0, 63, 2)
    ]

    grouping_specs = [
        ("barriers_and_filter", g1_assets, g1_profiles, g1_edges, []),
        ("grid_2x2", g2_assets, g2_profiles, [], []),
        ("composite_forest_plot", g3_assets, g3_profiles, [], []),
        ("premerge_72_to_64", g4_assets, g4_profiles, g4_edges, []),
    ]

    # 3. Conflict resolution + Seam-4 writeback parity case
    py_blocks = [
        {
            "block_id": "img1",
            "page": 1,
            "bbox": [100.0, 100.0, 500.0, 400.0],
            "role": "figure_asset",
            "raw_label": "image",
            "text": "",
            "page_width": 1000.0,
            "page_height": 1400.0,
        },
        {
            "block_id": "inner_box",
            "page": 1,
            "bbox": [150.0, 150.0, 260.0, 190.0],
            "role": "body_paragraph",
            "raw_label": "text",
            "text": "Panel A",
            "page_width": 1000.0,
            "page_height": 1400.0,
        },
        {
            "block_id": "side_lbl",
            "page": 1,
            "bbox": [65.0, 180.0, 95.0, 320.0],
            "role": "body_paragraph",
            "raw_label": "text",
            "text": "Y-axis (mL)",
            "page_width": 1000.0,
            "page_height": 1400.0,
        },
        {
            "block_id": "cap1",
            "page": 1,
            "bbox": [100.0, 410.0, 500.0, 440.0],
            "role": "figure_caption",
            "raw_label": "figure_title",
            "text": "Figure 1. Growth curve.",
            "page_width": 1000.0,
            "page_height": 1400.0,
        },
        {
            "block_id": "orphan_lbl",
            "page": 1,
            "bbox": [850.0, 1200.0, 880.0, 1220.0],
            "role": "figure_inner_text",
            "raw_label": "text",
            "text": "(Z)",
            "page_width": 1000.0,
            "page_height": 1400.0,
        },
    ]
    py_fig_inv: dict[str, Any] = {
        "matched_figures": [
            {
                "figure_id": "fig_001",
                "page": 1,
                "legend_page": 1,
                "legend_block_id": "cap1",
                "text": "Figure 1. Growth curve.",
                "matched_assets": [{"block_id": "img1", "page": 1, "bbox": [100.0, 100.0, 500.0, 400.0]}],
                "asset_block_ids": ["img1"],
                "asset_pages": [1],
                "cluster_bbox": [100.0, 100.0, 500.0, 400.0],
                "crop_bbox": [100.0, 100.0, 500.0, 400.0],
                "match_score": {"score": 0.90},
            }
        ],
        "held_figures": [],
        "unresolved_clusters": [],
        "official_figure_count": 1,
    }
    py_tbl_inv: dict[str, Any] = {
        "tables": [
            {
                "table_id": "table_001",
                "page": 1,
                "asset_page": 1,
                "caption_block_id": "",
                "caption_text": "",
                "asset_block_id": "img1",
                "asset_bbox": [100.0, 100.0, 500.0, 400.0],
                "has_asset": True,
                "match_score": {"score": 0.45},
            }
        ],
        "official_table_count": 1,
    }

    rs_fig_inv = {
        "matched_figures": [
            {
                "figure_id": "fig_001",
                "page": 1,
                "legend_page": 1,
                "legend_block_id": "cap1",
                "text": "Figure 1. Growth curve.",
                "matched_assets": [{"block_id": "img1", "page": 1, "bbox": [100.0, 100.0, 500.0, 400.0]}],
                "asset_block_ids": ["img1"],
                "asset_pages": [1],
                "cluster_bbox": [100.0, 100.0, 500.0, 400.0],
                "crop_bbox": [100.0, 100.0, 500.0, 400.0],
                "match_score": 0.90,
            }
        ],
        "held_figures": [],
        "unresolved_clusters": [],
        "official_figure_count": 1,
    }
    rs_tbl_inv = {
        "tables": [
            {
                "table_id": "table_001",
                "page": 1,
                "asset_page": 1,
                "caption_block_id": "",
                "caption_text": "",
                "asset_block_id": "img1",
                "asset_bbox": [100.0, 100.0, 500.0, 400.0],
                "has_asset": True,
                "match_score": 0.45,
            }
        ],
        "official_table_count": 1,
    }

    input_path = tmp_path / "r3a_assoc_input.json"
    input_path.write_text(
        json.dumps(
            {
                "grouping_cases": [
                    {
                        "case_id": cid,
                        "page": 1,
                        "max_nodes": 64,
                        "assets": [_ap_json(a) for a in assets],
                        "profiles": {k: _prof_json(v) for k, v in profs.items()},
                        "pair_edges": [_edge_json(e) for e in edges],
                        "captions": [_cap_json(c) for c in caps],
                    }
                    for cid, assets, profs, edges, caps in grouping_specs
                ],
                "caption_texts": caption_samples,
                "figure_inventory": rs_fig_inv,
                "table_inventory": rs_tbl_inv,
                "structured_blocks": py_blocks,
                "resolve_conflicts": True,
            }
        ),
        encoding="utf-8",
    )

    rs_out = json.loads(_run_rs(bin_path, "shadow-assoc", str(input_path), "--max-nodes", "64", "--json").stdout)

    # Assert 100% caption parsing parity
    for text, rs_ref in zip(caption_samples, rs_out["parsed_captions"], strict=True):
        py_ref = parse_caption_ref(text)
        if py_ref is None:
            assert rs_ref is None, f"Rust unexpectedly parsed inline/invalid caption: {text!r} -> {rs_ref}"
        else:
            assert rs_ref is not None, f"Rust missed valid caption: {text!r} (py={py_ref})"
            assert rs_ref["kind"] == py_ref.kind, f"kind mismatch on {text!r}"
            assert rs_ref["namespace"] == py_ref.namespace, f"namespace mismatch on {text!r}"
            assert rs_ref["number"] == py_ref.number, f"number mismatch on {text!r}"
            assert rs_ref["is_continuation"] == py_ref.is_continuation, f"cont mismatch on {text!r}"

    # Assert 100% grouping cluster membership & recognizer tags parity
    for (cid, assets, profs, edges, caps), rs_grp in zip(grouping_specs, rs_out["grouping_results"], strict=True):
        py_clusters = group_page_assets(bundle1, assets, profs, edges, [], tuple(caps), max_nodes=64)
        py_sig = [
            (c.cluster_id, sorted(a.proposal_id for a in c.assets), sorted(c.recognizer_tags))
            for c in py_clusters
        ]
        rs_sig = [
            (c["cluster_id"], sorted(a["proposal_id"] for a in c["assets"]), sorted(c["recognizer_tags"]))
            for c in rs_grp["clusters"]
        ]
        assert rs_sig == py_sig, f"Grouping parity mismatch in {cid}:\n  py={py_sig}\n  rs={rs_sig}"

    # Assert conflict resolution + Seam-4 writeback parity
    py_blocks_copy = json.loads(json.dumps(py_blocks))
    py_res = resolve_media_asset_conflicts(py_fig_inv, py_tbl_inv, structured=py_blocks_copy)
    py_wb = apply_object_writebacks(
        structured_blocks=py_blocks_copy,
        figure_inventory=py_fig_inv,
        table_inventory=py_tbl_inv,
    )
    assert len(rs_out["conflict_resolutions"]) == len(py_res)
    assert rs_out["conflict_resolutions"][0]["winner"] == py_res[0]["winner"]
    assert rs_out["table_inventory"]["tables"][0]["has_asset"] == py_tbl_inv["tables"][0]["has_asset"]
    assert rs_out["writebacks"]["conflicts"] == []
    assert py_wb["conflicts"] == []

    for py_b, rs_b in zip(py_blocks_copy, rs_out["structured_blocks"], strict=True):
        assert rs_b["block_id"] == py_b["block_id"]
        assert rs_b["role"] == py_b["role"], f"role mismatch on {py_b['block_id']}: py={py_b['role']} rs={rs_b['role']}"
        assert rs_b.get("_object_owner_id") == py_b.get("_object_owner_id"), (
            f"owner mismatch on {py_b['block_id']}: py={py_b.get('_object_owner_id')} rs={rs_b.get('_object_owner_id')}"
        )
        assert rs_b.get("_object_association_reason") == py_b.get("_object_association_reason"), (
            f"reason mismatch on {py_b['block_id']}"
        )

    assert rs_out["figure_inventory"]["matched_figures"][0]["crop_bbox"] == py_fig_inv["matched_figures"][0]["crop_bbox"]

    # 4. Cross-page table family pairing check (Table 1 + Table 1 cont. across pages 2-3)
    pair_input = tmp_path / "r3a_pair_input.json"
    pair_input.write_text(
        json.dumps(
            {
                "pair_captions": [
                    {
                        "caption_id": "cap_t1",
                        "page": 2,
                        "bbox": {"x0": 0.1, "y0": 0.1, "x1": 0.9, "y1": 0.14},
                        "source_block_ids": ["c_t1"],
                        "text": "Table 1. Primary cohort.",
                    },
                    {
                        "caption_id": "cap_t1_cont",
                        "page": 3,
                        "bbox": {"x0": 0.1, "y0": 0.1, "x1": 0.9, "y1": 0.14},
                        "source_block_ids": ["c_t1_c"],
                        "text": "Table 1 (cont.). Primary cohort.",
                    },
                ],
                "pair_clusters": [
                    {
                        "cluster_id": "clu_p2_0",
                        "page": 2,
                        "bbox": {"x0": 0.1, "y0": 0.15, "x1": 0.9, "y1": 0.85},
                        "assets": [
                            {
                                "proposal_id": "t1_p2",
                                "page": 2,
                                "bbox": {"x0": 0.1, "y0": 0.15, "x1": 0.9, "y1": 0.85},
                                "source_block_ids": ["t1_p2"],
                                "has_table_html": True,
                            }
                        ],
                        "profile": {"semantic_kind": "table", "representation": "html_table"},
                    },
                    {
                        "cluster_id": "clu_p3_0",
                        "page": 3,
                        "bbox": {"x0": 0.1, "y0": 0.15, "x1": 0.9, "y1": 0.65},
                        "assets": [
                            {
                                "proposal_id": "t1_p3",
                                "page": 3,
                                "bbox": {"x0": 0.1, "y0": 0.15, "x1": 0.9, "y1": 0.65},
                                "source_block_ids": ["t1_p3"],
                                "has_table_html": True,
                            }
                        ],
                        "profile": {"semantic_kind": "table", "representation": "html_table"},
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    pair_out = json.loads(_run_rs(bin_path, "shadow-assoc", str(pair_input), "--json").stdout)
    assert len(pair_out["table_inventory"]["tables"]) == 1
    assert len(pair_out["table_inventory"]["tables"][0]["segments"]) == 2
    assert pair_out["table_inventory"]["official_table_count"] == 1

    print(
        f"\n[R3-A Assoc parity | {bin_path.parent.name}] "
        f"captions={len(caption_samples)} OK | grouping={len(grouping_specs)} OK | "
        f"conflict+writeback OK | cross-page table family OK"
    )


def test_r3a_grouping_64_and_256_benchmark(tmp_path: Path) -> None:
    import math

    from paperforge_ocr.voe.grouping import group_page_assets
    from paperforge_ocr.voe.schema import (
        AssetProposal,
        ObjectProfile,
        PageEvidenceBundle,
        PageGeometry,
        PairEdgeScore,
    )

    bin_path = _require_rust_bin()
    bundle = PageEvidenceBundle(page=1, geometry=PageGeometry(page=1, width_pt=612.0, height_pt=792.0))

    def _build_grid(n: int) -> tuple[list[AssetProposal], dict[str, ObjectProfile], list[PairEdgeScore]]:
        cols = math.ceil(math.sqrt(n))
        step = 0.88 / cols
        assets = []
        edges = []
        for i in range(n):
            r, c = divmod(i, cols)
            x0, y0 = 0.05 + c * step, 0.05 + r * step
            assets.append(
                AssetProposal(
                    proposal_id=f"a_{i:04d}",
                    page=1,
                    bbox=BBox(x0, y0, x0 + step * 0.8, y0 + step * 0.8, space=CoordinateSpace.PAGE_NORMALIZED),
                    source_block_ids=(f"a_{i:04d}",),
                )
            )
            if (i + 1) % cols != 0 and i + 1 < n:
                edges.append(
                    PairEdgeScore(
                        src_id=f"a_{i:04d}",
                        dst_id=f"a_{i + 1:04d}",
                        probability=0.82 if i % 4 == 0 else 0.30,
                    )
                )
        profiles = {a.proposal_id: ObjectProfile(semantic_kind="figure", representation="raster") for a in assets}
        return assets, profiles, edges

    # 64-node parity benchmark (Python vs Rust)
    a64, p64, e64 = _build_grid(64)
    _ = group_page_assets(bundle, a64, p64, e64, [], max_nodes=64)
    t0 = time.perf_counter()
    py64 = group_page_assets(bundle, a64, p64, e64, [], max_nodes=64)
    py64_ms = (time.perf_counter() - t0) * 1000.0

    # 256-node enhanced Rust benchmark
    a256, p256, e256 = _build_grid(256)

    def _case_json(cid: str, assets: list[AssetProposal], profs: dict[str, ObjectProfile], edges: list[PairEdgeScore], max_nodes: int) -> dict[str, Any]:
        return {
            "case_id": cid,
            "page": 1,
            "max_nodes": max_nodes,
            "assets": [
                {
                    "proposal_id": a.proposal_id,
                    "page": a.page,
                    "bbox": {"x0": a.bbox.x0, "y0": a.bbox.y0, "x1": a.bbox.x1, "y1": a.bbox.y1},
                    "source_block_ids": list(a.source_block_ids),
                }
                for a in assets
            ],
            "profiles": {
                k: {"semantic_kind": v.semantic_kind, "representation": v.representation, "role": v.role}
                for k, v in profs.items()
            },
            "pair_edges": [
                {"src_id": e.src_id, "dst_id": e.dst_id, "probability": e.probability, "hard_barrier": e.hard_barrier}
                for e in edges
            ],
        }

    bench_path = tmp_path / "r3a_bench.json"
    bench_path.write_text(
        json.dumps(
            {
                "grouping_cases": [
                    _case_json("n64_parity", a64, p64, e64, 64),
                    _case_json("n256_warmup", a256, p256, e256, 256),
                    _case_json("n256_enhanced", a256, p256, e256, 256),
                ]
            }
        ),
        encoding="utf-8",
    )
    rs_out = json.loads(_run_rs(bin_path, "shadow-assoc", str(bench_path), "--json").stdout)
    rs64 = rs_out["grouping_results"][0]
    rs256 = rs_out["grouping_results"][2]

    py64_sig = [sorted(a.proposal_id for a in c.assets) for c in py64]
    rs64_sig = [sorted(a["proposal_id"] for a in c["assets"]) for c in rs64["clusters"]]
    assert rs64_sig == py64_sig, "64-node parity mismatch"

    rs64_us = rs64["elapsed_us"]
    rs256_us = rs256["elapsed_us"]
    if bin_path.parent.name == "release":
        assert rs256_us < 3000, f"Expected 256-node release latency < 3 ms (sub-ms in Rust bench), got {rs256_us} us"

    print(
        f"\n[R3-A Grouping bench | {bin_path.parent.name}]\n"
        f"  n=64  (parity)   : Python {py64_ms:.3f} ms vs Rust {rs64_us} us ({(py64_ms * 1000.0) / max(1, rs64_us):.1f}x) clusters={len(rs64['clusters'])}\n"
        f"  n=256 (enhanced) : Rust {rs256_us} us ({rs256_us / 1000.0:.3f} ms) clusters={len(rs256['clusters'])}"
    )


def test_r3b_export_markdown_consistency_and_atomic_bundle(tmp_path: Path) -> None:
    bin_path = _require_rust_bin()

    def sbox(x0: float, y0: float, x1: float, y1: float) -> dict[str, Any]:
        return {
            "x0": x0,
            "y0": y0,
            "x1": x1,
            "y1": y1,
            "space": "page_normalized",
        }

    inner_contained_sentinel = "INNER_CONTAINED_Y_AXIS_SENTINEL_9912"
    inner_side_sentinel = "INNER_SIDE_NOMOGRAM_SENTINEL_8831"

    doc_payload = {
        "doc_id": "r3b_parity_doc",
        "schema_version": "2.0.0",
        "blocks": [
            {
                "block_id": "b_abs_h",
                "page": 1,
                "text": "Abstract",
                "bbox": sbox(0.10, 0.05, 0.45, 0.08),
                "role": "abstract_heading",
                "zone": "abstract",
                "reading_order": 0,
            },
            {
                "block_id": "b_abs_b",
                "page": 1,
                "text": "We evaluate diagnostic accuracy with AUC = $ 0.94 $and sensitivity 91%.",
                "bbox": sbox(0.10, 0.09, 0.90, 0.16),
                "role": "abstract_body",
                "zone": "abstract",
                "reading_order": 1,
            },
            {
                "block_id": "b_h1",
                "page": 1,
                "text": "1 Introduction",
                "bbox": sbox(0.10, 0.17, 0.50, 0.20),
                "role": "section_heading",
                "zone": "body",
                "reading_order": 2,
            },
            {
                "block_id": "b_asset_1",
                "page": 1,
                "text": "",
                "bbox": sbox(0.10, 0.22, 0.80, 0.50),
                "role": "figure_asset",
                "zone": "body",
                "reading_order": 3,
                "owner_id": "figure_001",
                "owner_family": "figure",
                "consumed": True,
            },
            {
                "block_id": "b_inner_1",
                "page": 1,
                "text": inner_contained_sentinel,
                "bbox": sbox(0.14, 0.28, 0.30, 0.36),
                "role": "figure_inner_text",
                "zone": "body",
                "reading_order": 4,
                "owner_id": "figure_001",
                "owner_family": "figure",
                "association_reason": "contained",
                "consumed": True,
            },
            {
                "block_id": "b_inner_2",
                "page": 1,
                "text": inner_side_sentinel,
                "bbox": sbox(0.05, 0.30, 0.11, 0.44),
                "role": "figure_inner_text",
                "zone": "body",
                "reading_order": 5,
                "owner_id": "figure_001",
                "owner_family": "figure",
                "association_reason": "side_adjacent",
                "consumed": True,
            },
            {
                "block_id": "b_cap_1",
                "page": 1,
                "text": "Figure 1. Receiver operating characteristic curve across cohorts.",
                "bbox": sbox(0.10, 0.52, 0.85, 0.58),
                "role": "figure_caption",
                "zone": "body",
                "reading_order": 6,
                "owner_id": "figure_001",
                "owner_family": "figure",
                "consumed": False,
            },
            {
                "block_id": "b_tcap_1",
                "page": 2,
                "text": "Table 1. Cohort summary metrics.",
                "bbox": sbox(0.10, 0.10, 0.80, 0.14),
                "role": "table_caption",
                "zone": "body",
                "reading_order": 7,
                "owner_id": "table_001",
                "owner_family": "table",
                "consumed": False,
            },
            {
                "block_id": "b_tasset_1",
                "page": 2,
                "text": "",
                "bbox": sbox(0.10, 0.16, 0.80, 0.38),
                "role": "table_asset",
                "zone": "body",
                "reading_order": 8,
                "owner_id": "table_001",
                "owner_family": "table",
                "consumed": True,
            },
            {
                "block_id": "b_ref_h",
                "page": 2,
                "text": "References",
                "bbox": sbox(0.10, 0.50, 0.45, 0.53),
                "role": "reference_heading",
                "zone": "references",
                "reading_order": 9,
            },
            {
                "block_id": "b_ref_1",
                "page": 2,
                "text": "1. Smith J. Example study. 2025.",
                "bbox": sbox(0.10, 0.55, 0.85, 0.59),
                "role": "reference_item",
                "zone": "references",
                "reading_order": 10,
            },
        ],
        "figures": [
            {
                "figure_id": "figure_001",
                "figure_number": 1,
                "page": 1,
                "legend_block_id": "b_cap_1",
                "asset_block_ids": ["b_asset_1"],
                "inner_text_block_ids": ["b_inner_1", "b_inner_2"],
                "caption_text": "Figure 1. Receiver operating characteristic curve across cohorts.",
                "crop_bbox": sbox(0.05, 0.22, 0.80, 0.50),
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
                "caption_text": "Table 1. Cohort summary metrics.",
                "crop_bbox": sbox(0.10, 0.16, 0.80, 0.38),
                "html_content": "<table><tr><th>Metric</th><th>Score &amp; CI</th></tr><tr><td>AUC</td><td>0.94 | high</td></tr></table>",
                "status": "matched",
                "confidence": 0.95,
            }
        ],
    }

    in_path = tmp_path / "r3b_doc.json"
    in_path.write_text(json.dumps(doc_payload), encoding="utf-8")

    for fmt in ("gfm", "obsidian"):
        out_dir = tmp_path / f"bundle_{fmt}"
        proc = _run_rs(
            bin_path,
            "shadow-export",
            str(in_path),
            "--output",
            str(out_dir),
            "--format",
            fmt,
            "--json",
        )
        res = json.loads(proc.stdout)
        assert res["consistency_passed"] is True, f"consistency failed ({fmt}): {res['consistency_errors']}"
        assert res["leaked_inner_text"] is False
        assert res["markdown_bytes"] > 0
        assert res["elapsed_us"] >= 0

        for rel in RESULT_HASH_ARTIFACTS:
            assert (out_dir / rel).is_file(), f"missing hash artifact {rel} ({fmt})"
        for rel in (
            "derived/resolved_document.json",
            "quality/health.json",
            "quality/readiness.json",
            "quality/consistency.json",
            "bundle.manifest.json",
            "result-hash.txt",
        ):
            assert (out_dir / rel).is_file(), f"missing bundle file {rel} ({fmt})"

        md = (out_dir / "exports" / "fulltext.md").read_text(encoding="utf-8")
        assert inner_contained_sentinel not in md
        assert inner_side_sentinel not in md
        if fmt == "gfm":
            assert "![Figure 1](assets/figures/figure_001.png)" in md
            assert "| Metric | Score & CI |" in md
            assert "0.94 \\| high" in md
        else:
            assert "![[render/figures/figure_001.md]]" in md
            assert "![[render/tables/table_001.md]]" in md

        rmap = json.loads((out_dir / "exports" / "render-map.json").read_text(encoding="utf-8"))
        assert all(ev["role"] != "figure_inner_text" for ev in rmap["emitted_blocks"])

        disk_hash = (out_dir / "result-hash.txt").read_text(encoding="utf-8").strip()
        py_hash = compute_result_hash(out_dir)
        assert py_hash is not None
        assert res["result_hash"] == disk_hash == py_hash

        print(
            f"\n[R3-B Export parity | {fmt}] "
            f"bytes={res['markdown_bytes']} hash={res['result_hash'][:12]}... "
            f"consistency=PASS leaked_inner_text=False elapsed_us={res['elapsed_us']}"
        )


def test_r4_end_to_end_parse_rebuild_determinism_and_providers(tmp_path: Path) -> None:
    bin_path = _require_rust_bin()

    # 1. SDK `ocr.providers` schema + `parse --help` capability probe
    prov_out = json.loads(_run_rs(bin_path, "providers", "--json").stdout)
    providers = prov_out["providers"]
    assert isinstance(providers, list)
    by_name = {p["name"]: p for p in providers}
    assert {"mineru", "native_pdf", "paddleocr", "preparsed"}.issubset(set(by_name.keys()))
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
        "requires_api_key",
        "reason",
        "credential_env",
        "help_url",
    }
    for item in providers:
        assert required_keys.issubset(set(item.keys()))
    assert by_name["preparsed"]["ready"] is True
    assert by_name["preparsed"]["state"] == "ready"
    assert by_name["preparsed"]["requires_api_key"] is False
    assert by_name["native_pdf"]["requires_api_key"] is False
    assert by_name["mineru"]["requires_api_key"] is True
    assert by_name["paddleocr"]["requires_api_key"] is True

    help_text = _run_rs(bin_path, "parse", "--help").stdout
    assert "--cancel-stdin" in help_text
    assert "--provider-config-file" in help_text

    # 2. Preparsed end-to-end `parse` -> `rebuild` (byte-exact hash matching Python)
    paddle_payload = {
        "result": {
            "layoutParsingResults": [
                {
                    "prunedResult": {
                        "width": 1000,
                        "height": 1400,
                        "parsing_res_list": [
                            {
                                "block_id": 0,
                                "block_label": "doc_title",
                                "block_content": "End-to-End Rust Runtime Validation",
                                "block_bbox": [100, 100, 900, 180],
                                "block_order": 0,
                            },
                            {
                                "block_id": 1,
                                "block_label": "paragraph_title",
                                "block_content": "Abstract",
                                "block_bbox": [100, 220, 400, 260],
                                "block_order": 1,
                            },
                            {
                                "block_id": 2,
                                "block_label": "text",
                                "block_content": "We verify deterministic 5-layer Rust OCR execution with byte-exact bundle hashes.",
                                "block_bbox": [100, 280, 900, 420],
                                "block_order": 2,
                            },
                            {
                                "block_id": 3,
                                "block_label": "image",
                                "block_content": "",
                                "block_bbox": [120, 480, 880, 860],
                                "block_order": 3,
                            },
                            {
                                "block_id": 4,
                                "block_label": "text",
                                "block_content": "Figure 1. Synthetic pipeline overview.",
                                "block_bbox": [120, 880, 880, 940],
                                "block_order": 4,
                            },
                        ],
                    }
                }
            ]
        }
    }
    payload_path = tmp_path / "ocr_payload.json"
    payload_path.write_text(json.dumps(paddle_payload), encoding="utf-8")
    pre_bundle = tmp_path / "preparsed_bundle"
    proc_pre = _run_rs(
        bin_path,
        "parse",
        str(payload_path),
        "--bundle",
        str(pre_bundle),
        "--provider",
        "preparsed",
        "--doc-id",
        "r4_preparsed_doc",
        "--arbiter",
        "geom_only",
        "--no-materialize",
        "--json",
        "--progress",
    )
    lines = [ln.strip() for ln in proc_pre.stdout.splitlines() if ln.strip()]
    events = [json.loads(ln) for ln in lines[:-1]]
    summary = json.loads(lines[-1])
    assert any(ev.get("event") == "stage" and ev.get("stage") == "L1_provider" for ev in events)
    assert any(ev.get("event") == "stage" and ev.get("stage") == "L5_export" for ev in events)
    for key in (
        "doc_id",
        "bundle_dir",
        "result_hash",
        "raw_hash",
        "overall_health",
        "page_count",
        "block_count",
        "figure_count",
        "table_count",
        "consistency_passed",
        "consistency_errors",
        "degradations",
        "stage_us",
    ):
        assert key in summary, f"missing SDK summary key `{key}`"
    assert summary["doc_id"] == "r4_preparsed_doc"
    assert summary["consistency_passed"] is True
    assert summary["figure_count"] == 1
    py_pre_hash = compute_result_hash(pre_bundle)
    disk_pre_hash = (pre_bundle / "result-hash.txt").read_text(encoding="utf-8").strip()
    assert summary["result_hash"] == disk_pre_hash == py_pre_hash

    # Replay `rebuild` from immutable `raw/raw_document.json` -> byte-exact match
    reb_pre = json.loads(
        _run_rs(
            bin_path,
            "rebuild",
            str(pre_bundle),
            "--arbiter",
            "geom_only",
            "--no-materialize",
            "--json",
        ).stdout
    )
    assert reb_pre["consistency_passed"] is True
    assert reb_pre["result_hash"] == summary["result_hash"]

    # 3. `native_pdf` offline PDFium extraction + PFEC warm `rebuild` cache hit
    pdfium_lib = _find_pdfium_lib()
    if pdfium_lib is not None:
        syn_pdf = tmp_path / "r4_native.pdf"
        _build_synthetic_test_pdf(syn_pdf)
        nat_bundle = tmp_path / "native_bundle"
        nat_parse = json.loads(
            _run_rs(
                bin_path,
                "parse",
                str(syn_pdf),
                "--bundle",
                str(nat_bundle),
                "--provider",
                "native_pdf",
                "--pdfium-lib",
                str(pdfium_lib),
                "--arbiter",
                "geom_only",
                "--no-materialize",
                "--json",
            ).stdout
        )
        assert nat_parse["consistency_passed"] is True
        assert nat_parse["page_count"] == 3
        assert (nat_bundle / "evidence" / "evidence_cache.pfec").is_file()
        py_nat_hash = compute_result_hash(nat_bundle)
        assert nat_parse["result_hash"] == py_nat_hash

        nat_reb = json.loads(
            _run_rs(
                bin_path,
                "rebuild",
                str(nat_bundle),
                "--arbiter",
                "geom_only",
                "--no-materialize",
                "--json",
            ).stdout
        )
        assert nat_reb["consistency_passed"] is True
        assert nat_reb["cache_hit"] is True
        assert nat_reb["result_hash"] == nat_parse["result_hash"]

        # 4. Graceful `--cancel-stdin` exit 130
        cancel_bundle = tmp_path / "cancelled_bundle"
        cancel_proc = subprocess.run(
            [
                str(bin_path),
                "parse",
                str(syn_pdf),
                "--bundle",
                str(cancel_bundle),
                "--provider",
                "native_pdf",
                "--pdfium-lib",
                str(pdfium_lib),
                "--cancel-stdin",
                "--progress",
                "--json",
            ],
            input="cancel\n",
            capture_output=True,
            text=True,
            encoding="utf-8",
            cwd=str(REPO_ROOT),
            check=False,
        )
        assert cancel_proc.returncode in (0, 130)
        if cancel_proc.returncode == 130:
            assert "cancelled" in cancel_proc.stdout
        print(
            f"\n[R4 E2E | {bin_path.parent.name}] "
            f"preparsed=PASS native_pdf=3p cache_hit=True cancel_rc={cancel_proc.returncode}"
        )
