"""Phase 3B tests: L2 vector/visual callout features, Pass 1C heading rescue, in-fold stacking."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

from paperforge_ocr.arbiter.hybrid import (
    extract_callout_vector_visual_features,
    extract_meta_callout_features,
)
from paperforge_ocr.evidence.blueprint import build_document_blueprint
from paperforge_ocr.ir.geometry import BBox
from paperforge_ocr.ir.layers import PageVectorLayout, VectorRect, VectorRule

REPO_ROOT = Path(__file__).resolve().parents[1]
_ML_TRAINING = str(REPO_ROOT / "ml" / "training")
if _ML_TRAINING not in sys.path:
    sys.path.insert(0, _ML_TRAINING)

PW, PH = 1000.0, 1400.0


def _blk(bid: str, y0: float, y1: float, text: str, role: str = "body_paragraph", font: str = "Times-Roman", size: float = 10.0, x0: float = 80.0, x1: float = 920.0) -> dict:
    return {
        "block_id": bid,
        "page": 1,
        "page_width": PW,
        "page_height": PH,
        "raw_label": "text",
        "seed_role": role,
        "role": role,
        "bbox": [x0, y0, x1, y1],
        "text": text,
        "span_metadata": [{"size": size, "font": font, "flags": 16 if "Bold" in font else 0, "color": 0}],
    }


def test_vector_visual_features_distinguish_framed_from_plain() -> None:
    framed = _blk("framed", 280.0, 500.0, "Key Points: the intervention reduced events.", role="callout_box", x0=100.0, x1=900.0)
    plain = _blk("plain", 700.0, 800.0, "This paragraph describes the cohort and its baseline characteristics in detail without any frame at all.")
    body_a = _blk("body_a", 850.0, 950.0, "Additional body text follows the plain paragraph in the same column of the page layout.")
    blocks = [framed, plain, body_a]
    bp = build_document_blueprint(blocks)
    vlayout = PageVectorLayout(
        page=1,
        rects=(VectorRect(page=1, bbox=BBox(0.08, 0.18, 0.92, 0.38), is_filled=True, is_stroked=True),),
        h_rules=(
            VectorRule(page=1, bbox=BBox(0.08, 0.19, 0.92, 0.192), orientation="h"),
            VectorRule(page=1, bbox=BBox(0.08, 0.365, 0.92, 0.367), orientation="h"),
        ),
        v_rules=(
            VectorRule(page=1, bbox=BBox(0.07, 0.18, 0.072, 0.38), orientation="v"),
            VectorRule(page=1, bbox=BBox(0.905, 0.18, 0.907, 0.38), orientation="v"),
        ),
    )
    feats = extract_callout_vector_visual_features(blocks, bp, [0, 1], vlayouts_by_page={1: vlayout})
    assert feats.shape == (2, 28)
    # 0 has_vlayout, 1 coverage, 2 IoU, 3-6 rules, 7 filled, 8 stroked
    assert feats[0, 0] == 1.0 and feats[0, 1] > 0.95 and feats[0, 2] > 0.50
    assert feats[0, 3] == 1.0 and feats[0, 4] == 1.0 and feats[0, 5] == 1.0 and feats[0, 6] == 1.0
    assert feats[0, 7] == 1.0 and feats[0, 8] == 1.0
    assert feats[1, 1] == 0.0 and feats[1, 2] == 0.0
    assert feats[1, 3] == 0.0 and feats[1, 4] == 0.0 and feats[1, 5] == 0.0 and feats[1, 6] == 0.0
    assert feats[1, 7] == 0.0
    # Visual block zero-filled without embeddings; shipped 65-dim contract untouched.
    assert np.all(feats[:, 12:] == 0.0)
    x65, _, _ = extract_meta_callout_features(blocks, bp, [0, 1])
    assert x65.shape == (2, 65)
    # Dict visual embeddings bucket-pool to 16 non-zero dims for the framed block only.
    feats_vis = extract_callout_vector_visual_features(
        blocks, bp, [0, 1], vlayouts_by_page={1: vlayout},
        visual_embeddings={(1, "framed"): np.ones(32, dtype=np.float32)},
    )
    assert np.allclose(feats_vis[0, 12:], 1.0)
    assert np.all(feats_vis[1, 12:] == 0.0)
    # No layout at all: graceful zeros in the vector-enclosure dims.
    feats_none = extract_callout_vector_visual_features(blocks, bp, [0, 1])
    assert feats_none.shape == (2, 28) and np.all(feats_none[:, :9] == 0.0)


def test_pass1c_heading_rescue_standout_only(monkeypatch: pytest.MonkeyPatch) -> None:
    import paperforge_ocr.arbiter.hybrid as hybrid_mod
    from paperforge_ocr.arbiter import create_ocr_arbiter

    blocks = [
        _blk("fm_support", 60.0, 100.0, "Manuscript Portal", role="frontmatter_support", font="Times-Bold"),
        _blk("fm_body", 140.0, 180.0, "Publisher Office", role="body_paragraph", font="Times-Bold"),
        _blk("intro", 220.0, 280.0, "1. Introduction", role="section_heading", font="Times-Bold", size=12.0),
        _blk("body1", 320.0, 460.0, "Articular cartilage exhibits limited intrinsic healing capacity following focal osteochondral injury in adult joints."),
        _blk("target", 500.0, 545.0, "Study Limitations", role="body_paragraph", font="Times-Bold"),
        _blk("long_sent", 585.0, 720.0, "This study evaluated the diagnostic performance of the proposed imaging biomarker across multiple independent clinical cohorts and sites."),
        _blk("body2", 760.0, 900.0, "Quantitative mapping confirmed improved collagen fibril organization in the scaffold-treated defects at follow-up."),
    ]
    orig_predict = hybrid_mod._numpy_mlp_predict_proba

    def _fake_predict(prefix: str, store: dict, X: object) -> object:
        if prefix == "seam1_meta_callout":
            n_rows = int(np.asarray(X).shape[0])
            probs = np.full((n_rows, 5), 0.0225, dtype=np.float32)
            probs[:, 4] = 0.91  # heading class @ 0.91 for every meta candidate
            return probs
        return orig_predict(prefix, store, X)

    monkeypatch.setattr(hybrid_mod, "_numpy_mlp_predict_proba", _fake_predict)
    arbiter = create_ocr_arbiter(mode="hybrid", allow_onnx=False)
    if arbiter.mode == "off":
        pytest.skip("arbiter bundle unavailable")
    try:
        decisions = arbiter.arbitrate_roles(blocks, uncaged=False)
    finally:
        arbiter.close()
    by_id = {b["block_id"]: b for b in blocks}
    rescue = [d for d in decisions if d.get("reason") == "arbiter_seam1_mc_heading_rescue"]
    # Bold short title after the first body section is rescued; sentence/frontmatter are not.
    assert by_id["target"]["role"] in ("section_heading", "subsection_heading")
    assert any(d["block_id"] == "target" for d in rescue)
    assert by_id["target"].get("render_default") is True
    assert by_id["target"].get("index_default") is True
    assert by_id["long_sent"]["role"] == "body_paragraph"
    assert not any(d["block_id"] == "long_sent" for d in rescue)
    assert by_id["fm_body"]["role"] == "body_paragraph"
    assert not any(d["block_id"] == "fm_body" for d in rescue)
    assert by_id["fm_support"]["role"] == "frontmatter_support"
    assert not any(d["block_id"] == "fm_support" for d in rescue)


def test_infold_neighborhood_stacking_deterministic_and_leakage_free() -> None:
    import train_meta_callout_head as trainer

    rng = np.random.RandomState(7)
    n_groups, n_cls = 6, 3
    probs_list: list[np.ndarray] = []
    y_list: list[int] = []
    groups_list: list[str] = []
    seq_list: list[str] = []
    for g in range(n_groups):
        pattern = [0, 0, 1, 1, 2, 2, 0, 1]
        for cls in pattern:
            p = np.full(n_cls, 0.15, dtype=np.float64)
            p[cls] = 0.60
            p[(cls + 1) % n_cls] += 0.10 * rng.rand()
            probs_list.append(p / p.sum())
            y_list.append(cls)
            groups_list.append(f"journal_{g}")
            seq_list.append(f"paper_{g}:1")
    probs = np.asarray(probs_list)
    y_arr = np.asarray(y_list)
    feats = trainer.build_neighborhood_stack_features(probs, seq_list)
    assert feats.shape == (len(y_arr), 4 * n_cls)
    # Edge rows fall back to own probs for the missing neighbor slot.
    assert np.allclose(feats[0, n_cls:2 * n_cls], probs[0])

    preds_a = trainer.run_infold_neighborhood_stacking_cv(probs, y_arr, groups_list, seq_list, n_splits=3)
    preds_b = trainer.run_infold_neighborhood_stacking_cv(probs, y_arr, groups_list, seq_list, n_splits=3)
    assert np.array_equal(preds_a, preds_b)
    assert preds_a.shape == y_arr.shape

    # Flipping a group's labels must not change its own OOF predictions:
    # that group is excluded from its own fold's stacker training set.
    y_flipped = y_arr.copy()
    mask_g0 = np.asarray([g == "journal_0" for g in groups_list])
    y_flipped[mask_g0] = (y_flipped[mask_g0] + 1) % n_cls
    preds_flipped = trainer.run_infold_neighborhood_stacking_cv(probs, y_flipped, groups_list, seq_list, n_splits=3)
    assert np.array_equal(preds_a[mask_g0], preds_flipped[mask_g0])
