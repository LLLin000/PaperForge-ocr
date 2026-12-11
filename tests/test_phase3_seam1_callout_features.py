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
    pytest.importorskip("sklearn")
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

def test_mc_neighborhood_stacker_numpy_parity_with_sklearn() -> None:
    pytest.importorskip("sklearn")
    import train_meta_callout_head as trainer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    from paperforge_ocr.arbiter.hybrid import apply_mc_neighborhood_stacker_numpy

    rng = np.random.RandomState(11)
    n_cls = 5
    seq_ids: list[str] = []
    container_ids: list[str] = []
    probs_list: list[np.ndarray] = []
    y_list: list[int] = []
    for seq_idx in range(12):
        seq = f"paper_{seq_idx}:1"
        cont = f"{seq}:box-a"
        for row_idx in range(20):
            cls = int(rng.randint(n_cls))
            p_vec = rng.rand(n_cls) * 0.2
            p_vec[cls] += 0.8
            probs_list.append(p_vec / p_vec.sum())
            y_list.append(cls)
            seq_ids.append(seq)
            container_ids.append(cont if row_idx in range(6) else seq)
    probs = np.asarray(probs_list)
    y_arr = np.asarray(y_list)
    assert set(y_list) == set(range(n_cls))
    feats = trainer.build_neighborhood_stack_features(probs, seq_ids, container_ids)

    clf = LogisticRegression(max_iter=1000, C=1.0, solver="lbfgs", random_state=42).fit(feats, y_arr)
    assert list(clf.classes_) == list(range(n_cls))
    expected = clf.predict_proba(feats)
    actual = apply_mc_neighborhood_stacker_numpy(
        probs, seq_ids, container_ids, coef=clf.coef_, intercept=clf.intercept_
    )
    assert 1e-5 > float(np.max(np.abs(actual - expected)))
    assert np.allclose(actual.sum(axis=1), 1.0)

    pipe = make_pipeline(
        StandardScaler(), LogisticRegression(max_iter=1000, C=1.0, solver="lbfgs", random_state=42)
    ).fit(feats, y_arr)
    scaler = pipe.steps[0][1]
    lr = pipe.steps[1][1]
    expected_scaled = pipe.predict_proba(feats)
    actual_scaled = apply_mc_neighborhood_stacker_numpy(
        probs,
        seq_ids,
        container_ids,
        coef=lr.coef_,
        intercept=lr.intercept_,
        mean=scaler.mean_,
        scale=scaler.scale_,
    )
    assert 1e-5 > float(np.max(np.abs(actual_scaled - expected_scaled)))

def test_meta_callout_pass_handles_v5_and_v6_bundles(monkeypatch: pytest.MonkeyPatch) -> None:
    import paperforge_ocr.arbiter.hybrid as hybrid_mod
    from paperforge_ocr.arbiter import create_ocr_arbiter

    orig_predict = hybrid_mod._numpy_mlp_predict_proba
    orig_stacker = hybrid_mod.apply_mc_neighborhood_stacker_numpy
    captured: dict[str, object] = {"dims": [], "vl_pages": [], "stack_calls": 0}

    def _fake_predict(prefix: str, store: dict, X: object) -> object:
        if prefix == "seam1_meta_callout":
            dims = captured["dims"]
            assert isinstance(dims, list)
            dims.append(int(np.asarray(X).shape[1]))
            n_rows = int(np.asarray(X).shape[0])
            probs = np.full((n_rows, 5), 0.02, dtype=np.float64)
            probs[:, 0] = 0.92
            return probs
        return orig_predict(prefix, store, X)

    def _spy_stacker(probs: object, seq_ids: object, container_ids: object = None, *, coef: object, intercept: object, mean: object = None, scale: object = None) -> object:
        captured["stack_calls"] = int(captured["stack_calls"]) + 1  # type: ignore[arg-type]
        return orig_stacker(probs, seq_ids, container_ids, coef=coef, intercept=intercept, mean=mean, scale=scale)

    monkeypatch.setattr(hybrid_mod, "_numpy_mlp_predict_proba", _fake_predict)
    monkeypatch.setattr(hybrid_mod, "apply_mc_neighborhood_stacker_numpy", _spy_stacker)
    arbiter = create_ocr_arbiter(mode="hybrid", allow_onnx=False)
    if arbiter.mode == "off":
        pytest.skip("arbiter bundle unavailable")
    store = arbiter._bundle["store"]
    store_snapshot = dict(store)
    vlayout = PageVectorLayout(
        page=1,
        rects=(VectorRect(page=1, bbox=BBox(0.08, 0.18, 0.92, 0.38), is_filled=True, is_stroked=True),),
        h_rules=(),
        v_rules=(),
    )

    def _blocks() -> list[dict]:
        return [
            _blk("fm_support", 60.0, 100.0, "Manuscript Portal", role="frontmatter_support", font="Times-Bold"),
            _blk("fm_body", 140.0, 180.0, "Publisher Office", role="body_paragraph", font="Times-Bold"),
            _blk("intro", 220.0, 280.0, "1. Introduction", role="section_heading", font="Times-Bold", size=12.0),
            _blk("body1", 320.0, 460.0, "Articular cartilage exhibits limited intrinsic healing capacity following focal osteochondral injury in adult joints."),
            _blk("target", 500.0, 545.0, "Study Limitations", role="body_paragraph", font="Times-Bold"),
            _blk("body2", 585.0, 720.0, "This study evaluated the diagnostic performance of the proposed imaging biomarker across multiple independent clinical cohorts and sites."),
            _blk("body3", 760.0, 900.0, "Quantitative mapping confirmed improved collagen fibril organization in the scaffold-treated defects at follow-up."),
        ]

    def _run_case(*, v6: bool) -> None:
        dims = captured["dims"]
        vl_pages = captured["vl_pages"]
        assert isinstance(dims, list) and isinstance(vl_pages, list)
        dims.clear()
        vl_pages.clear()
        captured["stack_calls"] = 0
        for key in ("seam1_mc_stack_coef", "seam1_mc_stack_intercept", "seam1_mc_stack_mean", "seam1_mc_stack_scale"):
            store.pop(key, None)
        store["seam1_meta_callout__mean"] = np.zeros((117 if v6 else 89,), dtype=np.float32)
        if v6:
            coef = np.zeros((5, 20), dtype=np.float32)
            coef[0, 0] = 10.0
            store["seam1_mc_stack_coef"] = coef
            store["seam1_mc_stack_intercept"] = np.zeros((5,), dtype=np.float32)

        def _fake_vlayout(page_num: int) -> object:
            vl_pages.append(int(page_num))
            return vlayout

        arbiter.get_page_vector_layout = _fake_vlayout  # type: ignore[method-assign]
        arbiter._blueprint = None
        arbiter._blueprint_block_count = -1
        arbiter.arbitrate_roles(_blocks(), uncaged=False)

    try:
        _run_case(v6=False)
        assert captured["dims"], "v5 meta-callout pass never ran"
        assert set(captured["dims"]) == {89}
        assert captured["vl_pages"] == []
        assert captured["stack_calls"] == 0
        _run_case(v6=True)
        assert captured["dims"], "v6 meta-callout pass never ran"
        assert set(captured["dims"]) == {117}
        assert set(captured["vl_pages"]) == {1}
        assert int(captured["stack_calls"]) >= 1  # type: ignore[arg-type]
    finally:
        store.clear()
        store.update(store_snapshot)
        arbiter.close()
