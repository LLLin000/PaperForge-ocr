"""v0.1.4: symmetric table-caption pair head (v6-safe) + Chinese frontmatter labels."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from paperforge_ocr.arbiter.hybrid import (
    HybridOCRArbiter,
    _numpy_lgbm_predict_proba,
    extract_pair_geom_features,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
_ML_TRAINING = str(REPO_ROOT / "ml" / "training")
if _ML_TRAINING not in sys.path:
    sys.path.insert(0, _ML_TRAINING)

PW, PH = 612.0, 792.0


def _blocks() -> list[dict[str, Any]]:
    return [
        {"block_id": "tbl_cap", "page": 1, "page_width": PW, "page_height": PH,
         "raw_label": "text", "role": "table_caption", "bbox": [72.0, 100.0, 540.0, 130.0],
         "text": "Table 1. Baseline characteristics of the cohort."},
        {"block_id": "tbl_asset", "page": 1, "page_width": PW, "page_height": PH,
         "raw_label": "table", "role": "table_asset", "bbox": [72.0, 140.0, 540.0, 320.0],
         "text": "<table><tr><td>Age</td></tr></table>"},
        {"block_id": "fig_asset", "page": 1, "page_width": PW, "page_height": PH,
         "raw_label": "image", "role": "figure_asset", "bbox": [72.0, 360.0, 290.0, 560.0],
         "text": ""},
        {"block_id": "fig_cap", "page": 1, "page_width": PW, "page_height": PH,
         "raw_label": "text", "role": "figure_caption", "bbox": [72.0, 570.0, 290.0, 600.0],
         "text": "Figure 1. Forest plot of the primary outcome."},
    ]


def _arbiter_with_store(tmp_path: Path, store: dict[str, Any]) -> HybridOCRArbiter:
    arb = HybridOCRArbiter(mode="hybrid", models_dir=tmp_path / "empty_models", allow_onnx=False)
    arb._bundle = {"store": store, "has_vision": False, "manifest": {}}
    arb.mode = "hybrid"
    arb.has_vision = False
    return arb


def _synthetic_table_store() -> dict[str, Any]:
    # One stump on feature 0: leaf values -1/+1 around threshold 0.
    return {
        "table_caption_match__geom_init": np.array([0.0], dtype=np.float32),
        "table_caption_match__geom_dim": np.array([50], dtype=np.int32),
        "table_caption_match_geom__roots": np.array([0], dtype=np.int32),
        "table_caption_match_geom__feat": np.array([0, -1, -1], dtype=np.int16),
        "table_caption_match_geom__thr": np.array([0.0, 0.0, 0.0], dtype=np.float64),
        "table_caption_match_geom__left": np.array([1, -1, -1], dtype=np.int32),
        "table_caption_match_geom__right": np.array([2, -1, -1], dtype=np.int32),
        "table_caption_match_geom__val": np.array([0.0, -1.0, 1.0], dtype=np.float64),
        "table_caption_match__pca_mean": np.zeros((4,), dtype=np.float32),
        "table_caption_match__pca_components": np.zeros((2, 4), dtype=np.float32),
    }


def test_table_caption_match_returns_none_on_v6_bundle(tmp_path: Path) -> None:
    blocks = _blocks()
    pairs = [(blocks[0], blocks[1]), (blocks[3], blocks[1])]
    # v6-style store: caption_match present, no table_caption_match keys at all.
    arb = _arbiter_with_store(tmp_path, {"caption_match__geom_dim": np.array([50], dtype=np.int32)})
    assert arb.score_table_caption_match_batch(1, pairs, blocks) is None
    # Real shipped bundle, when present in this checkout, must behave identically.
    real = HybridOCRArbiter(mode="hybrid", allow_onnx=False)
    try:
        if real.mode != "off" and real._bundle is not None:
            store = real._bundle["store"]
            if "table_caption_match__geom_init" not in store and "table_caption_match_geom__roots" not in store:
                assert real.score_table_caption_match_batch(1, pairs, blocks) is None
    finally:
        real.close()


def test_table_caption_match_synthetic_gbdt_probabilities(tmp_path: Path) -> None:
    _gbdt_predict_proba = _numpy_lgbm_predict_proba  # hybrid's vectorized GBDT inference
    blocks = _blocks()
    pairs = [(blocks[0], blocks[1]), (blocks[3], blocks[1]), (blocks[0], blocks[2])]
    store = _synthetic_table_store()
    arb = _arbiter_with_store(tmp_path, store)
    try:
        scores = arb.score_table_caption_match_batch(1, pairs, blocks)
        assert scores is not None and len(scores) == len(pairs)
        assert all(0.0 <= s <= 1.0 for s in scores)
        xg = np.vstack([extract_pair_geom_features(a, b, blocks, [b for b in blocks if b["raw_label"] in ("table", "image")]) for a, b in pairs]).astype(np.float32)
        expected = _gbdt_predict_proba("table_caption_match_geom", store, xg[:, :50])
        assert np.allclose(scores, expected, atol=1e-6)
    finally:
        arb.close()


def test_chinese_frontmatter_labels_never_callout() -> None:
    import train_meta_callout_head as trainer

    structured = [
        "中图分类号：R687",
        "文献标志码：A",
        "文章编号：1000-1234(2026)01-0001-08",
        "作者简介：张三，男，教授。",
        "通信作者：李四，E-mail: lisi@example.edu",
        "基金项目：国家自然科学基金（No. 12345678）",
        "【关键词】髋关节置换；临床疗效",
        "【Key Words】hip arthroplasty; clinical outcome",
        "关键词：影像学诊断",
        "Key Words: medical imaging",
        "Bilingual Title // 张三，Li Si",
    ]
    for txt in structured:
        blk = {"text": txt, "page": 1, "raw_label": "text"}
        assert trainer._chinese_frontmatter_label(txt, 1, "FRONTMATTER") == "meta_structured", txt
        assert trainer._map_gold_consensus_label("callout_box", blk, zone="FRONTMATTER") == "meta_structured", txt
        assert trainer._map_gold_consensus_label("other", blk, zone="FRONTMATTER") == "meta_structured", txt
        assert trainer._map_e1_role("structured_insert", txt, page=1, zone="FRONTMATTER") == "meta_structured", txt

    # Chinese publisher dates on p1 frontmatter are noise, not structured/callout.
    noise_blk = {"text": "收稿日期：2026-01-01；修回日期：2026-03-01", "page": 1, "raw_label": "text"}
    assert trainer._map_gold_consensus_label("callout_box", noise_blk, zone="FRONTMATTER") == "meta_noise"

    # Genuine clinical callout boxes stay callout_box.
    kp_blk = {"text": "Key Points: the intervention reduced adverse events by 18%.", "page": 1, "raw_label": "text"}
    assert trainer._map_gold_consensus_label("callout_box", kp_blk, zone="FRONTMATTER") == "callout_box"
    assert trainer._map_e1_role("non_body_insert", kp_blk["text"], page=1, zone="FRONTMATTER") == "callout_box"

    # Page/zone guards: same cue outside p1 frontmatter is not forced to meta.
    assert trainer._chinese_frontmatter_label("中图分类号：R687", 2, "FRONTMATTER") is None
    assert trainer._chinese_frontmatter_label("中图分类号：R687", 1, "BODY") is None


@pytest.mark.parametrize("txt", ["中图分类号：R687", "【Key Words】x;y"])
def test_frontmatter_helper_rejects_empty(txt: str) -> None:
    import train_meta_callout_head as trainer

    assert trainer._map_gold_consensus_label("callout_box", {"text": "", "page": 1}, zone="FRONTMATTER") is None
    assert trainer._chinese_frontmatter_label(txt, 1, "FRONTMATTER") == "meta_structured"
