"""Layer 2 Lightweight Neuro-Symbolic OCR Arbiter (ML-First, PdfBackend-native).

Consumes Layer 0 whole-document facts (`paperforge_ocr.evidence.blueprint`) and
adds lightweight orthogonal visual + lexical probability arbitration across 4
OCR seams with zero heavy mandatory runtime dependencies:

- Zero top-level heavy imports (`numpy` and `onnxruntime` load lazily only in
  `shadow` or `hybrid` mode).
- Zero `fitz` / `pymupdf` / `pdfplumber` imports: all PDF hints, vector layouts,
  and raster page images flow through `paperforge_ocr.pdf.PdfBackend`
  (`PdfiumBackend` default).
- Shared `MobileNetV3-Small[:10]` ONNX visual backbone + pure-NumPy bilinear
  RoIAlign(2x2) + pure-NumPy flattened GBDT/MLP heads (`ocr_arbiter_heads.npz`),
  SHA-256 verified against `manifest.json`.
- ML-First uncaged `seam1_role` arbitration (`uncaged=True` default) guarded by
  Pass 1A deterministic invariants.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import threading
from collections import OrderedDict, defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from paperforge_ocr.arbiter.models import MODELS_DIR as _DEFAULT_MODELS_DIR_CONST
from paperforge_ocr.evidence.blueprint import (
    RE_BODY_VERB_AFTER_FIG,
    RE_FIG_CAP,
    RE_H1_NUM,
    RE_H2_NUM,
    RE_H3_NUM,
    RE_TBL_CAP,
    RE_TOP_LEVEL_ANCHOR,
    ROLE_CLASSES,
    ROMAN_NUMERAL_TOKEN,
    BlueprintAnalysis,
    build_document_blueprint,
    count_h_rules_in_box,
    detect_cover_page_one,
    extract_pdf_style,
    infer_authoritative_heading_level,
    norm_box,
    overlaps_table_band,
    roman_to_int,
)
from paperforge_ocr.evidence.blueprint import (
    _infer_page_dims as infer_page_dims,
)
from paperforge_ocr.ir.layers import PageVectorLayout, PdfNativeHints
from paperforge_ocr.pdf.backend import PdfBackend, PdfDocumentHandle

logger = logging.getLogger(__name__)

_MODELS_DIR = _DEFAULT_MODELS_DIR_CONST
DEFAULT_MODELS_DIR = _MODELS_DIR
_ROLE_CLASSES = ROLE_CLASSES
_ROLE_RAW_VOCAB = (
    "text", "paragraph_title", "doc_title", "figure_title", "table_title",
    "image", "chart", "figure", "table", "header", "footer", "number",
    "footnote", "reference", "reference_content", "abstract", "aside_text",
    "formula", "formula_number", "algorithm", "seal", "vision_footnote",
    "content", "caption", "other",
)
_ROLE_RAW_TO_ID = {k: i for i, k in enumerate(_ROLE_RAW_VOCAB)}

_PAIR_RAW_LABELS = (
    "text", "image", "figure", "chart", "table", "figure_title", "table_title",
    "paragraph_title", "formula", "number", "caption", "other",
)
_PAIR_RAW_TO_ID = {k: i for i, k in enumerate(_PAIR_RAW_LABELS)}

_RE_NUM_HEAD = re.compile(r"^\s*\d+(?:\.\d+){0,3}\.?\s+[A-Za-z\u4e00-\u9fff]")
_RE_ROMAN_HEAD = re.compile(r"^\s*[IVX]{1,4}\.\s+[A-Z]")
_RE_STD_HEAD = re.compile(
    r"^\s*(?:abstract|introduction|background|methods?|materials?\s+and\s+methods?|patients?\s+and\s+methods?|"
    r"experimental|results?|discussion|conclusions?|acknowledg(?:e)?ments?|references|funding|ethics|limitations|"
    r"statistical\s+analysis|引言|前言|摘要|摘\s*要|材料与方法|结果|讨论|结论|参考文献)\s*\.?\s*$",
    re.I,
)
_RE_BIB = re.compile(
    r"(?:\bet\s+al\.|\bdoi\s*:|\b(?:19|20)\d{2}\s*[;:,]\s*\d+|\[\d+\]\s+[A-Z]|\d{4};\s*\d+\(\d+\))",
    re.I,
)
_RE_CJK = re.compile(r"[\u4e00-\u9fff]")
_RE_PANEL_LETTER = re.compile(r"^\s*\(?[a-zA-Z]\)?\.?\s*$")
_RE_AXIS_UNIT = re.compile(
    r"(?:\((?:mV|ms|nm|μm|um|mm|cm|s|h|min|%|pA|nA|kDa|°C|Hz|MHz|mol|mg|ml|mL)\)|"
    r"\b(?:time|days?|hours?|concentration|voltage|current|size|counts?|intensity|wavelength|frequency)\b)",
    re.I,
)
_RE_TOKEN_WORD = re.compile(r"(?u)\b\w\w+\b")
_RE_NON_HEADING_GUARD = re.compile(
    r"(?:^\s*(?:keywords?|key\s+words?|index\s+terms?)\s*[:：]|"
    r"^\s*[•●▪◦]\s+|"
    r"@[a-z0-9.-]+\.[a-z]{2,}|"
    r"submit\s+your\s+next\s+manuscript|"
    r"just\s+accepted\s+manuscripts)",
    re.I,
)
_RE_NON_IMRAD_HEAD = re.compile(
    r"^\s*(?:lay\s+summary|graphical\s+abstract|highlights|key\s+points|"
    r"nomenclature|abbreviations|glossary|clinical\s+significance|"
    r"significance\s+statement|anatomical\s+study|case\s+presentation|"
    r"supporting\s+information|supplementary\s+(?:material|data|information)|"
    r"research\s+in\s+context|author\s+summary)\s*$",
    re.I,
)
_RE_FORMAL_CAP_DELIM = re.compile(
    r"^\s*(?:supplementary\s+|extended\s+data\s+)?(?:fig(?:ure|\.)?|table|tbl\.?|表|附表|续表)\s*[sS]?\d+(?:[a-zA-Z])?\s*[.:|—–-]",
    re.I,
)
_RE_FIG_CAP_KEY = re.compile(
    rf"^\s*(?:supplementary\s+|extended\s+data\s+)?fig(?:ure|\.)?\s*"
    rf"(?:(?P<prefix>[A-Z])\.?\s*)?"
    rf"(?:(?P<num>S?\d+(?:\.\d+)?)|(?P<roman>{ROMAN_NUMERAL_TOKEN}))"
    rf"(?P<alpha>[a-zA-Z](?![a-zA-Z]))?"
    rf"(?=\s*[(:.\|—–-]|\s+[A-Z0-9(]|\s*$)",
    re.I,
)
_RE_ZH_FIG_CAP_KEY = re.compile(
    r"^\s*(?:附图|图|圖|ͼ)\s*(?P<prefix>[A-Z])?\s*(?P<num>\d+(?:\.\d+)?)(?P<alpha>[a-zA-Z])?",
)
_RE_PAGE1_ARTICLE_TYPE = re.compile(
    r"^\s*(?:review(?:\s+article)?|research\s+article|original\s+article|"
    r"case\s+report|brief\s+communication|rapid\s+communication)\s*$",
    re.I,
)
META_CALLOUT_CLASSES = ("body_prose", "meta_structured", "meta_noise", "callout_box", "heading")
_RE_MC_DOI_URL = re.compile(r"(?:10\.\d{4,9}/\S+|\borcid\b|https?://|www\.|\bdoi\s*:|\bpii\s*:|\bissn\b)", re.I)
_RE_MC_COPYRIGHT = re.compile(
    r"(?:©|\(c\)\s*\d{4}|\bcopyright\b|\ball\s+rights\s+reserved\b|\bcreative\s+commons\b|"
    r"\bopen\s+access\b|\bdistributed\s+under\s+the\s+terms\b|\belsevier\b|\bspringer\b|\bwiley\b)",
    re.I,
)
_RE_MC_DATES = re.compile(
    r"(?:\barticle\s+history\b|\bcontents\s+lists\s+available\b|\bjournal\s+homepage\b|"
    r"\b(?:received|revised|accepted|published|available\s+online)\b.{0,80}\b(?:19|20)\d{2}\b)",
    re.I | re.S,
)
_RE_MC_AFFIL = re.compile(
    r"(?:\bdepartment\s+of\b|\buniversity\b|\bhospital\b|\binstitute\b|\bschool\s+of\b|"
    r"\bcollege\b|\bcenter\s+for\b|\bcentre\s+for\b|\blaboratory\b|\bfaculty\s+of\b|"
    r"学院|大学|医院|研究所|实验室)",
    re.I,
)
_RE_MC_KEYWORDS = re.compile(r"^\s*(?:keywords?|key\s+words?|index\s+terms?|关键词|关键字)\s*[:：]?", re.I)
_RE_MC_FUNDING_COI = re.compile(
    r"\b(?:funding|conflicts?\s+of\s+interest|competing\s+interests?|acknowledg?ments?|"
    r"author\s+contributions?|correspond(?:ence|ing)|ethics\s+approval|data\s+availability|"
    r"financial\s+support|grant\s+(?:no|number))\b",
    re.I,
)
_RE_MC_CALLOUT_KV = re.compile(
    r"(?:^\s*(?:•|▪|■|►|\*\s+|\-\s+|(?:Question|Findings|Meaning)(?:\s*:|\s+(?-i:[A-Z]))|"
    r"(?:Key\s+points?|Highlights?|Research\s+in\s+context|Added\s+value|Clinical\s+perspective|Box\s+\d+)\b))",
    re.I | re.M,
)
_RE_MC_CALLOUT_EXPLICIT_CUE = re.compile(
    r"(?:^\s*(?:(?:Question|Findings|Meaning)(?:\s*:|\s+(?-i:[A-Z]))|"
    r"(?:Key\s+points?|Highlights?|Research\s+in\s+context|Added\s+value|"
    r"Clinical\s+perspective|In\s+brief|Lay\s+summary|Box\s+\d+)\b))",
    re.I | re.M,
)
_RE_BULLET_START = re.compile(r"^\s*(?:[•▪■►●]|[-*]\s+)")
_RE_LIST_NUM_LINE = re.compile(r"^\s*(?:[•▪■►●]|[-*]\s+|\d+[\.\)]\s+)")
_RE_CALLOUT_HEAD_BYPASS = re.compile(
    r"^\s*(?:highlights?|key\s+points?|research\s+in\s+context|in\s+brief|lay\s+summary)\s*:?\s*$",
    re.I,
)
_LOCKED_ASSET_ROLES = frozenset(
    {
        "media_asset",
        "figure_asset",
        "table_html",
        "table_asset",
        "display_formula",
        "formula_number",
        "author_bio_asset",
        "ocr_raw_error",
    }
)


@runtime_checkable
class OCRArbiter(Protocol):
    """Unified Layer 2 arbitration contract consumed by semantics & association stages."""

    mode: str
    has_vision: bool

    def prepare_document(self, structured_blocks: list[dict[str, Any]]) -> BlueprintAnalysis: ...

    def get_blueprint(self) -> BlueprintAnalysis | None: ...

    def arbitrate_roles(
        self,
        structured_blocks: list[dict[str, Any]],
        *,
        uncaged: bool = True,
        candidate_only: bool = False,
    ) -> list[dict[str, Any]]: ...

    def arbitrate_ambiguous_roles(self, structured_blocks: list[dict[str, Any]]) -> list[dict[str, Any]]: ...

    def score_same_figure_batch(
        self, page: int, pairs: list[tuple[dict[str, Any], dict[str, Any]]], page_blocks: list[dict[str, Any]]
    ) -> list[float] | None: ...

    def score_caption_match_batch(
        self, page: int, items: list[tuple[dict[str, Any], list[dict[str, Any]]]], page_blocks: list[dict[str, Any]]
    ) -> list[float | None] | None: ...
    def score_table_caption_match_batch(
        self, page: int, pairs: list[tuple[dict[str, Any], dict[str, Any]]], page_blocks: list[dict[str, Any]]
    ) -> list[float] | None: ...


    def score_inner_text_batch(
        self, page: int, text_blocks: list[dict[str, Any]], figure: dict[str, Any], page_blocks: list[dict[str, Any]]
    ) -> list[float] | None: ...

    def score_assets_real_figure_batch(
        self, page: int, assets: list[dict[str, Any]], page_blocks: list[dict[str, Any]], total_pages: int = 1
    ) -> list[float] | None: ...

    def score_assets_is_table_batch(
        self,
        page: int,
        assets: list[dict[str, Any]],
        page_blocks: list[dict[str, Any]],
        vlayout: PageVectorLayout | None = None,
    ) -> list[float] | None: ...

    def drain_shadow_events(self) -> list[dict[str, Any]]: ...

    def runtime_identity(self) -> dict[str, str]: ...

    def close(self) -> None: ...


class NoOpArbiter:
    """Zero-overhead fallback when arbiter is disabled or bundle is unavailable."""

    mode: str = "off"
    has_vision: bool = False

    def prepare_document(self, structured_blocks: list[dict[str, Any]]) -> BlueprintAnalysis:
        return BlueprintAnalysis()

    def get_blueprint(self) -> BlueprintAnalysis | None:
        return None

    def arbitrate_roles(
        self,
        structured_blocks: list[dict[str, Any]],
        *,
        uncaged: bool = True,
        candidate_only: bool = False,
    ) -> list[dict[str, Any]]:
        return []

    def arbitrate_ambiguous_roles(self, structured_blocks: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return []

    def score_same_figure_batch(
        self, page: int, pairs: list[tuple[dict[str, Any], dict[str, Any]]], page_blocks: list[dict[str, Any]]
    ) -> list[float] | None:
        return None

    def score_same_figure_pairs_batch(
        self, page: int, pairs: list[tuple[dict[str, Any], dict[str, Any]]], page_blocks: list[dict[str, Any]]
    ) -> list[float] | None:
        return None

    def score_same_figure_pair(
        self, page: int, asset_a: dict[str, Any], asset_b: dict[str, Any], page_blocks: list[dict[str, Any]]
    ) -> float | None:
        return None

    def score_caption_match_batch(
        self, page: int, items: list[tuple[dict[str, Any], list[dict[str, Any]]]], page_blocks: list[dict[str, Any]]
    ) -> list[float | None] | None:
        return None

    def score_caption_match_groups_batch(
        self, page: int, items: list[tuple[dict[str, Any], list[dict[str, Any]]]], page_blocks: list[dict[str, Any]]
    ) -> list[float | None] | None:
        return None

    def score_caption_match_group(
        self, page: int, legend: dict[str, Any], asset_blocks: list[dict[str, Any]], page_blocks: list[dict[str, Any]]
    ) -> float | None:
        return None

    def score_table_caption_match_batch(
        self, page: int, pairs: list[tuple[dict[str, Any], dict[str, Any]]], page_blocks: list[dict[str, Any]]
    ) -> list[float] | None:
        return None

    def score_inner_text_batch(
        self, page: int, text_blocks: list[dict[str, Any]], figure: dict[str, Any], page_blocks: list[dict[str, Any]]
    ) -> list[float] | None:
        return None

    def score_inner_text_ownership(
        self, page: int, text_block: dict[str, Any], figure: dict[str, Any], page_blocks: list[dict[str, Any]]
    ) -> float | None:
        return None

    def score_assets_real_figure_batch(
        self, page: int, assets: list[dict[str, Any]], page_blocks: list[dict[str, Any]], total_pages: int = 1
    ) -> list[float] | None:
        return None

    def score_assets_is_table_batch(
        self,
        page: int,
        assets: list[dict[str, Any]],
        page_blocks: list[dict[str, Any]],
        vlayout: PageVectorLayout | None = None,
    ) -> list[float] | None:
        return None

    def record_shadow_event(self, event: dict[str, Any]) -> None:
        pass

    def drain_shadow_events(self) -> list[dict[str, Any]]:
        return []

    def runtime_identity(self) -> dict[str, str]:
        return {
            "arbiter_mode": "off",
            "arbiter_bundle_version": "none",
            "arbiter_backend": "noop",
        }

    def close(self) -> None:
        pass


_BUNDLE_LOCK = threading.Lock()
_BUNDLE_LOAD_LOCK = threading.Lock()
_BUNDLE_CACHE: dict[tuple[Any, ...], dict[str, Any]] = {}


def _file_stat_sig(path: Path) -> tuple[int, int]:
    try:
        st = path.stat()
        return (int(st.st_mtime_ns), int(st.st_size))
    except OSError:
        return (0, 0)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_shared_bundle(models_dir: Path, allow_onnx: bool = True) -> dict[str, Any] | None:
    resolved_dir = str(models_dir.resolve())
    manifest_path = models_dir / "manifest.json"
    npz_path = models_dir / "ocr_arbiter_heads.npz"
    onnx_path = models_dir / "mobilenetv3_small_s16.onnx"
    cache_key = (
        resolved_dir,
        bool(allow_onnx),
        _file_stat_sig(manifest_path),
        _file_stat_sig(npz_path),
        _file_stat_sig(onnx_path) if allow_onnx else (0, 0),
    )
    with _BUNDLE_LOCK:
        cached = _BUNDLE_CACHE.get(cache_key)
        if cached is not None:
            return cached

    if not manifest_path.is_file() or not npz_path.is_file():
        return None

    with _BUNDLE_LOAD_LOCK:
        with _BUNDLE_LOCK:
            cached = _BUNDLE_CACHE.get(cache_key)
            if cached is not None:
                return cached

        try:
            import numpy as np
        except Exception:
            logger.debug("OCRArbiter unavailable: numpy not installed")
            return None

        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            files_meta = manifest.get("files") or {}
            expected_npz_sha = (files_meta.get("ocr_arbiter_heads.npz") or {}).get("sha256")
            if expected_npz_sha and _sha256_file(npz_path) != expected_npz_sha:
                logger.warning("OCRArbiter heads checksum mismatch; failing closed to NoOpArbiter")
                return None

            with np.load(str(npz_path), allow_pickle=False) as arc:
                store = {k: arc[k] for k in arc.files}
            vocab_index = {str(term): idx for idx, term in enumerate(store["seam1_vocab_terms"].tolist())}
        except Exception as exc:
            logger.warning("OCRArbiter heads load failed (%s); failing closed to NoOpArbiter", exc)
            return None

        ort_sess = None
        if allow_onnx and onnx_path.is_file():
            try:
                expected_onnx_sha = (files_meta.get("mobilenetv3_small_s16.onnx") or {}).get("sha256")
                if expected_onnx_sha and _sha256_file(onnx_path) != expected_onnx_sha:
                    logger.warning("OCRArbiter ONNX checksum mismatch; degrading to geom-only fallback")
                else:
                    import onnxruntime as ort

                    sess_opts = ort.SessionOptions()
                    sess_opts.intra_op_num_threads = min(4, max(1, (os.cpu_count() or 2) // 2))
                    sess_opts.inter_op_num_threads = 1
                    ort_sess = ort.InferenceSession(
                        str(onnx_path),
                        sess_options=sess_opts,
                        providers=["CPUExecutionProvider"],
                    )
            except Exception as exc:
                logger.debug("OCRArbiter ONNX unavailable (%s); using pure-NumPy geometry fallback", exc)
                ort_sess = None

        bundle = {
            "store": store,
            "vocab_index": vocab_index,
            "ort_sess": ort_sess,
            "has_vision": ort_sess is not None,
            "manifest": manifest,
        }
        with _BUNDLE_LOCK:
            # Evict stale versions for the same (resolved_dir, allow_onnx) if files changed on disk
            stale = [
                k for k in _BUNDLE_CACHE
                if len(k) >= 2 and k[0] == resolved_dir and k[1] == bool(allow_onnx) and k != cache_key
            ]
            for k in stale:
                _BUNDLE_CACHE.pop(k, None)
            _BUNDLE_CACHE[cache_key] = bundle
        return bundle


def _is_raw_asset(b: dict[str, Any]) -> bool:
    rl = str(b.get("raw_label") or "").lower()
    return rl in ("image", "figure", "chart") or str(b.get("role") or "") in ("figure_asset", "media_asset")


def _numpy_roi_align_mean(feat_chw: Any, boxes_norm: list[tuple[float, float, float, float]]) -> Any:
    import numpy as np

    c, fh, fw = feat_chw.shape
    n = len(boxes_norm)
    if n == 0:
        return np.zeros((0, c), dtype=np.float32)

    out = np.zeros((n, c), dtype=np.float32)
    rel = (0.25, 0.75)
    for idx, (x0n, y0n, x1n, y1n) in enumerate(boxes_norm):
        x0, y0 = x0n * fw, y0n * fh
        x1, y1 = max(x0 + 0.5, x1n * fw), max(y0 + 0.5, y1n * fh)
        acc = np.zeros(c, dtype=np.float32)
        for ry in rel:
            sy = max(0.0, min(fh - 1.0001, y0 + ry * (y1 - y0) - 0.5))
            iy0 = int(sy)
            iy1 = min(fh - 1, iy0 + 1)
            wy1 = sy - iy0
            wy0 = 1.0 - wy1
            for rx in rel:
                sx = max(0.0, min(fw - 1.0001, x0 + rx * (x1 - x0) - 0.5))
                ix0 = int(sx)
                ix1 = min(fw - 1, ix0 + 1)
                wx1 = sx - ix0
                wx0 = 1.0 - wx1
                acc += (
                    feat_chw[:, iy0, ix0] * (wy0 * wx0)
                    + feat_chw[:, iy0, ix1] * (wy0 * wx1)
                    + feat_chw[:, iy1, ix0] * (wy1 * wx0)
                    + feat_chw[:, iy1, ix1] * (wy1 * wx1)
                )
        out[idx] = acc * 0.25
    return out


def _numpy_mlp_predict_proba(prefix: str, store: dict[str, Any], X: Any) -> Any:
    import numpy as np

    scale = store[f"{prefix}__scale"]
    h = (X.astype(np.float32) - store[f"{prefix}__mean"]) / np.where(scale == 0, 1.0, scale)
    n_layers = int(store[f"{prefix}__n_layers"][0])
    for i in range(n_layers):
        h = h @ store[f"{prefix}__w{i}"] + store[f"{prefix}__b{i}"]
        if i < n_layers - 1:
            h = np.maximum(0.0, h)
    if h.shape[1] == 1:
        p1 = 1.0 / (1.0 + np.exp(-np.clip(h[:, 0], -30.0, 30.0)))
        return np.stack([1.0 - p1, p1], axis=1)
    h = h - np.max(h, axis=1, keepdims=True)
    ex = np.exp(np.clip(h, -30.0, 30.0))
    return ex / np.sum(ex, axis=1, keepdims=True)


def apply_mc_neighborhood_stacker_numpy(
    probs: Any,
    seq_ids: Any,
    container_ids: Any = None,
    *,
    coef: Any,
    intercept: Any,
    mean: Any = None,
    scale: Any = None,
) -> Any:
    """Pure-NumPy ``seam1_meta_callout`` neighborhood stacker (v6).

    Builds the exact ``[own, prev, next, container_mean]`` matrix used by
    ``train_meta_callout_head.build_neighborhood_stack_features`` (rows must
    be in reading order; prev/next fall back to own probs at sequence edges;
    container mean defaults to the sequence group), optionally standardizes
    it, then applies ``softmax(X @ coef.T + intercept)`` with a numerically
    stable softmax. Matches sklearn ``LogisticRegression.predict_proba``.
    """
    import numpy as np

    p = np.asarray(probs, dtype=np.float64)
    if p.ndim == 1:
        p = p.reshape(-1, 1)
    coef_arr = np.asarray(coef, dtype=np.float64)
    if coef_arr.ndim == 1:
        coef_arr = coef_arr.reshape(1, -1)
    intercept_arr = np.asarray(intercept, dtype=np.float64).ravel()
    n_rows, n_cls = p.shape
    if n_rows == 0:
        return np.zeros((0, int(coef_arr.shape[0])), dtype=np.float64)
    seq_list = [str(s) for s in list(seq_ids)]
    cont_list = [str(c) for c in list(container_ids)] if container_ids is not None else list(seq_list)
    cont_sum: dict[str, Any] = {}
    cont_cnt: dict[str, int] = {}
    for i_c in range(n_rows):
        key_c = cont_list[i_c]
        cont_sum[key_c] = p[i_c].copy() if key_c not in cont_sum else cont_sum[key_c] + p[i_c]
        cont_cnt[key_c] = cont_cnt.get(key_c, 0) + 1
    feats = np.zeros((n_rows, 4 * n_cls), dtype=np.float32)
    for i_r in range(n_rows):
        prev_i = i_r - 1 if i_r > 0 and seq_list[i_r - 1] == seq_list[i_r] else i_r
        next_i = i_r + 1 if n_rows > i_r + 1 and seq_list[i_r + 1] == seq_list[i_r] else i_r
        cont_mean = cont_sum[cont_list[i_r]] / max(1, cont_cnt[cont_list[i_r]])
        feats[i_r] = np.concatenate([p[i_r], p[prev_i], p[next_i], cont_mean]).astype(np.float32)
    x_feats = feats.astype(np.float64)
    if mean is not None and scale is not None:
        scale_arr = np.asarray(scale, dtype=np.float64).ravel()
        x_feats = (x_feats - np.asarray(mean, dtype=np.float64).ravel()) / np.where(scale_arr == 0, 1.0, scale_arr)
    logits = x_feats @ coef_arr.T + intercept_arr
    logits = logits - np.max(logits, axis=1, keepdims=True)
    ex = np.exp(logits)
    return ex / np.sum(ex, axis=1, keepdims=True)


def _numpy_lgbm_predict_proba(prefix: str, store: dict[str, Any], X: Any) -> Any:
    import numpy as np

    roots = store[f"{prefix}__roots"]
    feat = store[f"{prefix}__feat"]
    thr = store[f"{prefix}__thr"]
    left = store[f"{prefix}__left"]
    right = store[f"{prefix}__right"]
    val = store[f"{prefix}__val"]

    n = X.shape[0]
    if n == 0:
        return np.zeros((0,), dtype=np.float32)
    n_trees = len(roots)
    if n_trees == 0:
        return np.full((n,), 0.5, dtype=np.float32)
    X64 = np.asarray(X, dtype=np.float64)
    cur = np.broadcast_to(np.asarray(roots, dtype=np.int32)[None, :], (n, n_trees)).copy()
    while True:
        f = feat[cur]
        active = f >= 0
        if not np.any(active):
            break
        r_idx, c_idx = np.nonzero(active)
        nodes = cur[r_idx, c_idx]
        go_left = X64[r_idx, f[r_idx, c_idx]] <= thr[nodes]
        cur[r_idx, c_idx] = np.where(go_left, left[nodes], right[nodes])
    raw = val[cur].sum(axis=1, dtype=np.float64)
    return (1.0 / (1.0 + np.exp(-np.clip(raw, -30.0, 30.0)))).astype(np.float32)


def _tfidf_svd_transform(
    texts: list[str],
    vocab_index: dict[str, int],
    idf: Any,
    svd_components: Any,
) -> Any:
    import numpy as np

    n = len(texts)
    k = svd_components.shape[0]
    out = np.zeros((n, k), dtype=np.float32)
    for row_i, raw in enumerate(texts):
        tokens = _RE_TOKEN_WORD.findall(raw.lower())
        if not tokens:
            continue
        counts: dict[int, int] = {}
        for t in tokens:
            idx = vocab_index.get(t)
            if idx is not None:
                counts[idx] = counts.get(idx, 0) + 1
        for a, b in zip(tokens, tokens[1:], strict=False):
            idx = vocab_index.get(f"{a} {b}")
            if idx is not None:
                counts[idx] = counts.get(idx, 0) + 1
        if not counts:
            continue
        idxs = np.fromiter(counts.keys(), dtype=np.int32)
        cnts = np.fromiter(counts.values(), dtype=np.float32)
        w = (1.0 + np.log(cnts)) * idf[idxs]
        norm = float(np.linalg.norm(w))
        if norm > 0.0:
            w = w / norm
            out[row_i] = svd_components[:, idxs] @ w
    return out


def _compute_page_layout_stats(
    structured_blocks: list[dict[str, Any]],
) -> tuple[dict[int, list[int]], dict[int, tuple[float, float]], dict[int, float], dict[int, float]]:
    import numpy as np

    by_page: dict[int, list[int]] = defaultdict(list)
    for i, b in enumerate(structured_blocks):
        by_page[int(b.get("page") or 1)].append(i)

    page_dims: dict[int, tuple[float, float]] = {}
    page_med_h: dict[int, float] = {}
    page_med_w: dict[int, float] = {}
    for pg, idxs in by_page.items():
        fpw, fph = infer_page_dims([structured_blocks[i] for i in idxs])
        page_dims[pg] = (fpw, fph)
        hs, ws = [], []
        for idx in idxs:
            x0, y0, x1, y1 = norm_box(structured_blocks[idx], fpw, fph)
            if x1 > x0 and y1 > y0:
                ws.append(x1 - x0)
                hs.append(y1 - y0)
        page_med_h[pg] = float(np.median(hs)) if hs else 0.03
        page_med_w[pg] = float(np.median(ws)) if ws else 0.40
    return by_page, page_dims, page_med_h, page_med_w


def _is_author_list_cue(text: str) -> bool:
    """Detect structured author-byline blocks without overly broad prose false positives."""
    if not text or len(text) > 500 or text.endswith("."):
        return False
    if _RE_MC_DATES.search(text) or _RE_MC_AFFIL.search(text):
        return False
    parts = [p.strip() for p in re.split(r"[,;]", text) if p.strip()]
    if len(parts) < 2:
        return False
    name_hits = sum(
        1 for p in parts if re.match(r"^[A-Z][a-zA-Z'\-]+(?:\s+[A-Z]\.?(?:[A-Z]\.?)?|\s+[A-Z][a-zA-Z'\-]+)", p)
    )
    has_sup_markers = bool(re.search(r"[a-zA-Z]\s*[,*†‡§\d]{1,3}(?:[,;\s]|$)", text))
    return name_hits >= 2 and (len(parts) >= 3 or has_sup_markers)


def _resolve_structured_meta_role(text: str) -> str:
    """Map predicted `meta_structured` to the finest compatible engine metadata role."""
    if _RE_MC_KEYWORDS.match(text):
        return "keywords"
    if "@" in text or re.search(r"\bcorrespond(?:ence|ing)\b", text, re.I):
        return "correspondence"
    if _RE_MC_DOI_URL.search(text) and len(text) <= 200:
        return "doi"
    if _RE_MC_AFFIL.search(text):
        return "affiliation"
    if _is_author_list_cue(text):
        return "authors"
    return "frontmatter_support"


def extract_seam1_block_features(
    structured_blocks: list[dict[str, Any]],
    blueprint: BlueprintAnalysis | None = None,
    indices: list[int] | None = None,
) -> tuple[Any, list[str], list[dict[str, Any]]]:
    """Extract 51-dim block features (local + PDF native style + Blueprint)."""
    import numpy as np

    bp = blueprint if blueprint is not None else build_document_blueprint(structured_blocks)
    target_indices = list(range(len(structured_blocks))) if indices is None else list(indices)
    if not target_indices:
        return np.zeros((0, 51), dtype=np.float32), [], []

    max_page = max(1, bp.total_pages)
    by_page, page_dims, page_med_h, page_med_w = _compute_page_layout_stats(structured_blocks)

    feats: list[list[float]] = []
    texts: list[str] = []
    styles: list[dict[str, Any]] = []

    for i in target_indices:
        b = structured_blocks[i]
        pg = int(b.get("page") or 1)
        bid = str(b.get("block_id") or "")
        fpw, fph = page_dims[pg]
        x0, y0, x1, y1 = norm_box(b, fpw, fph)
        w, h = max(0.0, x1 - x0), max(0.0, y1 - y0)
        gap_above = gap_below = 1.0
        prev_rl = next_rl = _ROLE_RAW_TO_ID["other"]
        prev_len = next_len = 0.0
        if i > 0 and int(structured_blocks[i - 1].get("page") or 0) == pg:
            _, _, _, py1 = norm_box(structured_blocks[i - 1], fpw, fph)
            gap_above = max(-0.2, min(1.0, y0 - py1))
            prev_rl = _ROLE_RAW_TO_ID.get(
                str(structured_blocks[i - 1].get("raw_label") or "").lower(), _ROLE_RAW_TO_ID["other"]
            )
            prev_len = math.log1p(len(str(structured_blocks[i - 1].get("text") or "")))
        if i + 1 < len(structured_blocks) and int(structured_blocks[i + 1].get("page") or 0) == pg:
            _, ny0, _, _ = norm_box(structured_blocks[i + 1], fpw, fph)
            gap_below = max(-0.2, min(1.0, ny0 - y1))
            next_rl = _ROLE_RAW_TO_ID.get(
                str(structured_blocks[i + 1].get("raw_label") or "").lower(), _ROLE_RAW_TO_ID["other"]
            )
            next_len = math.log1p(len(str(structured_blocks[i + 1].get("text") or "")))

        text = str(b.get("text") or "").strip()
        texts.append(text)
        n_chars = len(text)
        n_words = len(text.split())
        alpha = sum(1 for c in text if c.isalpha())
        upper = sum(1 for c in text if c.isupper())
        digits = sum(1 for c in text if c.isdigit())
        rl_str = str(b.get("raw_label") or "").lower()
        rl_id = _ROLE_RAW_TO_ID.get(rl_str, _ROLE_RAW_TO_ID["other"])

        st = extract_pdf_style(b)
        styles.append(st)
        if st["rel_override"] is not None:
            fs_ratio = st["rel_override"]
        elif st["font_size"] is not None and bp.has_body_style and bp.body_font_size:
            fs_ratio = max(0.4, min(3.5, st["font_size"] / bp.body_font_size))
        else:
            fs_ratio = 1.0
        is_bold = 1.0 if (st["is_bold"] and not bp.body_is_bold) else 0.0
        is_italic = 1.0 if (st["is_italic"] and not bp.body_is_italic) else 0.0
        is_colored = 1.0 if (st["is_colored"] and not bp.body_is_colored) else 0.0

        cid = bp.cluster_by_key.get((pg, bid))
        cluster_spread = (bp.cluster_page_spread.get(cid, 0) / float(max_page)) if cid else 0.0
        matches_body = 1.0 if bp.matches_body_style(b) else 0.0
        matches_cap = 1.0 if bp.matches_caption_style(b) else 0.0
        is_chrome = 1.0 if (pg, bid) in bp.repeating_chrome_keys else 0.0
        after_ref = 1.0 if (bp.ref_start_page is not None and pg >= bp.ref_start_page) else 0.0

        p_idxs = by_page[pg]
        pos_in_page = p_idxs.index(i) / max(1, len(p_idxs) - 1) if len(p_idxs) > 1 else 0.5

        feats.append(
            [
                float(rl_id),
                1.0 if rl_str == "text" else 0.0,
                1.0 if rl_str == "paragraph_title" else 0.0,
                1.0 if rl_str in ("figure_title", "caption") else 0.0,
                1.0 if rl_str == "table_title" else 0.0,
                1.0 if rl_str in ("reference", "reference_content") else 0.0,
                1.0 if rl_str in ("image", "chart", "figure", "table") else 0.0,
                1.0 if rl_str in ("header", "footer", "number", "footnote", "aside_text") else 0.0,
                x0, y0, x1, y1, w, h, w * h, w / max(0.001, h),
                h / max(0.001, page_med_h[pg]),
                w / max(0.001, page_med_w[pg]),
                abs((x0 + x1) * 0.5 - 0.5),
                pg / float(max_page),
                1.0 if pg == 1 else 0.0,
                1.0 if pg >= max(2, max_page - 1) else 0.0,
                pos_in_page,
                1.0 if b.get("_in_visual_container") else 0.0,
                gap_above, gap_below, float(prev_rl), float(next_rl), prev_len, next_len,
                fs_ratio, is_bold, is_italic,
                math.log1p(n_chars),
                math.log1p(n_words),
                1.0 if text.endswith((".", "!", "?")) else 0.0,
                (upper / max(1, alpha)) if alpha > 0 else 0.0,
                digits / max(1, n_chars),
                1.0 if RE_FIG_CAP.match(text) else 0.0,
                1.0 if RE_TBL_CAP.match(text) else 0.0,
                1.0 if _RE_NUM_HEAD.match(text) else 0.0,
                1.0 if _RE_ROMAN_HEAD.match(text) else 0.0,
                1.0 if _RE_STD_HEAD.match(text) else 0.0,
                float(min(4, len(_RE_BIB.findall(text)))),
                1.0 if _RE_CJK.search(text) else 0.0,
                is_colored,
                matches_body,
                matches_cap,
                cluster_spread,
                is_chrome,
                after_ref,
            ]
        )

    return np.asarray(feats, dtype=np.float32), texts, styles


def extract_meta_callout_features(
    structured_blocks: list[dict[str, Any]],
    blueprint: BlueprintAnalysis | None = None,
    indices: list[int] | None = None,
) -> tuple[Any, list[str], list[dict[str, Any]]]:
    """Extract 65-dim topology, container, typography, callout-style, and neighbor sequence features."""
    import numpy as np

    bp = blueprint if blueprint is not None else build_document_blueprint(structured_blocks)
    target_indices = list(range(len(structured_blocks))) if indices is None else list(indices)
    if not target_indices:
        return np.zeros((0, 65), dtype=np.float32), [], []

    max_page = max(1, bp.total_pages)
    _by_page, page_dims, page_med_h, page_med_w = _compute_page_layout_stats(structured_blocks)

    abs_anchor_idx: dict[int, int] = {}
    page_callout_cue: dict[int, float] = {}
    for g_idx, blk in enumerate(structured_blocks):
        pg_g = int(blk.get("page") or 1)
        r_g = str(blk.get("role") or "")
        rl_g = str(blk.get("raw_label") or "").lower()
        t_g = str(blk.get("text") or "").strip()
        if pg_g not in abs_anchor_idx and (r_g == "abstract_heading" or rl_g == "abstract"):
            abs_anchor_idx[pg_g] = g_idx
        if blk.get("_in_visual_container") or _RE_MC_CALLOUT_KV.search(t_g):
            page_callout_cue[pg_g] = 1.0

    style_cache: dict[int, dict[str, Any]] = {}

    def _get_style(blk_i: int) -> dict[str, Any]:
        st_c = style_cache.get(blk_i)
        if st_c is None:
            st_c = extract_pdf_style(structured_blocks[blk_i])
            style_cache[blk_i] = st_c
        return st_c

    def _nb_cue(nb: dict[str, Any], nb_txt: str) -> float:
        if (
            _RE_MC_CALLOUT_KV.search(nb_txt)
            or nb.get("_in_visual_container")
            or _RE_BULLET_START.match(nb_txt)
            or nb_txt.endswith(("?", "？"))
        ):
            return 1.0
        return 0.0

    def _neighbor_feats(nb_idx: int, cur_pg: int, cur_x0: float, cur_w: float, cur_dims: tuple[float, float]) -> list[float]:
        if nb_idx < 0 or nb_idx >= len(structured_blocks):
            return [0.0, 0.0, 0.0, 0.0, 0.0]
        nb = structured_blocks[nb_idx]
        if int(nb.get("page") or 1) != cur_pg:
            return [0.0, 0.0, 0.0, 0.0, 0.0]
        nb_x0, _, nb_x1, _ = norm_box(nb, *cur_dims)
        nb_w = max(0.0, nb_x1 - nb_x0)
        nb_txt = str(nb.get("text") or "").strip()
        nb_rl = str(nb.get("raw_label") or "").lower()
        nb_role = str(nb.get("role") or "")
        nb_st = _get_style(nb_idx)
        return [
            1.0 if abs(cur_x0 - nb_x0) <= 0.04 else 0.0,
            1.0 if abs(cur_w - nb_w) <= 0.10 else 0.0,
            _nb_cue(nb, nb_txt),
            1.0 if (nb_rl == "paragraph_title" or (nb_st["is_bold"] and 0 < len(nb_txt) <= 60)) else 0.0,
            1.0 if (nb_role in ("abstract_heading", "abstract_body") or nb_rl == "abstract") else 0.0,
        ]

    feats: list[list[float]] = []
    texts: list[str] = []
    styles: list[dict[str, Any]] = []
    for i in target_indices:
        b = structured_blocks[i]
        pg = int(b.get("page") or 1)
        bid = str(b.get("block_id") or "")
        fpw, fph = page_dims[pg]
        x0, y0, x1, y1 = norm_box(b, fpw, fph)
        w, h = max(0.0, x1 - x0), max(0.0, y1 - y0)
        gap_above = gap_below = 1.0
        if i > 0 and int(structured_blocks[i - 1].get("page") or 0) == pg:
            _, _, _, py1 = norm_box(structured_blocks[i - 1], fpw, fph)
            gap_above = max(-0.2, min(1.0, y0 - py1))
        if i + 1 < len(structured_blocks) and int(structured_blocks[i + 1].get("page") or 0) == pg:
            _, ny0, _, _ = norm_box(structured_blocks[i + 1], fpw, fph)
            gap_below = max(-0.2, min(1.0, ny0 - y1))

        text = str(b.get("text") or "").strip()
        texts.append(text)
        n_chars = len(text)
        n_words = len(text.split())
        lines = [ln for ln in text.splitlines() if ln.strip()]
        n_lines = max(1, len(lines)) if text else 0

        st = _get_style(i)
        styles.append(st)
        if st["rel_override"] is not None:
            fs_ratio = st["rel_override"]
        elif st["font_size"] is not None and bp.has_body_style and bp.body_font_size:
            fs_ratio = max(0.4, min(3.5, st["font_size"] / bp.body_font_size))
        else:
            fs_ratio = 1.0
        is_bold = 1.0 if (st["is_bold"] and not bp.body_is_bold) else 0.0
        is_italic = 1.0 if (st["is_italic"] and not bp.body_is_italic) else 0.0
        is_colored = 1.0 if (st["is_colored"] and not bp.body_is_colored) else 0.0
        cid = bp.cluster_by_key.get((pg, bid))
        cluster_spread = (bp.cluster_page_spread.get(cid, 0) / float(max_page)) if cid else 0.0

        zone = bp.macro_zone_for(b)
        rl_str = str(b.get("raw_label") or "").lower()

        is_question = 1.0 if text.endswith(("?", "？")) else 0.0
        is_bullet_start = 1.0 if _RE_BULLET_START.match(text) else 0.0
        bullet_line_ratio = (
            sum(1 for ln in lines if _RE_LIST_NUM_LINE.match(ln)) / float(len(lines))
            if lines
            else 0.0
        )
        is_short_title_like = 1.0 if (3 <= n_chars <= 48 and n_lines == 1 and not text.endswith((".", "。"))) else 0.0
        is_abstract_rl = 1.0 if rl_str == "abstract" else 0.0
        abs_idx = abs_anchor_idx.get(pg)
        rel_to_abstract = (
            (-1.0 if i < abs_idx else (1.0 if i > abs_idx else 0.0))
            if abs_idx is not None
            else 0.0
        )

        prev1_f = _neighbor_feats(i - 1, pg, x0, w, (fpw, fph))
        next1_f = _neighbor_feats(i + 1, pg, x0, w, (fpw, fph))
        prev2_cue = (
            _nb_cue(structured_blocks[i - 2], str(structured_blocks[i - 2].get("text") or "").strip())
            if (i - 2 >= 0 and int(structured_blocks[i - 2].get("page") or 0) == pg)
            else 0.0
        )
        next2_cue = (
            _nb_cue(structured_blocks[i + 2], str(structured_blocks[i + 2].get("text") or "").strip())
            if (i + 2 < len(structured_blocks) and int(structured_blocks[i + 2].get("page") or 0) == pg)
            else 0.0
        )

        # Callout anchor shadow + same-column contiguous bullet/Q&A run + bold lead-in phrase
        def _same_col(b_a: tuple[float, float, float, float], b_b: tuple[float, float, float, float]) -> bool:
            if abs(b_a[0] - b_b[0]) <= 0.08:
                return True
            w_a = max(1e-6, b_a[2] - b_a[0])
            w_b = max(1e-6, b_b[2] - b_b[0])
            ov = max(0.0, min(b_a[2], b_b[2]) - max(b_a[0], b_b[0]))
            return (ov / min(w_a, w_b)) >= 0.50

        in_callout_anchor_shadow = 0.0
        cur_box = (x0, y0, x1, y1)
        prev_top_y0 = y0
        steps_back = 0
        for back_j in range(i - 1, -1, -1):
            ab = structured_blocks[back_j]
            if int(ab.get("page") or 1) != pg:
                break
            ab_role = str(ab.get("role") or "")
            ab_txt = str(ab.get("text") or "").strip()
            if ab_role == "abstract_heading" or RE_H1_NUM.match(ab_txt) or RE_H2_NUM.match(ab_txt) or RE_TOP_LEVEL_ANCHOR.match(ab_txt):
                break
            abb = norm_box(ab, fpw, fph)
            if not _same_col(cur_box, abb):
                continue
            if prev_top_y0 - abb[3] > 0.08:
                break
            steps_back += 1
            if _RE_MC_CALLOUT_KV.search(ab_txt) or ab.get("_in_visual_container"):
                in_callout_anchor_shadow = 1.0 / (1.0 + steps_back)
                break
            prev_top_y0 = abb[1]
            if steps_back >= 8:
                break

        def _is_bullet_or_q(t_s: str) -> bool:
            return bool(_RE_BULLET_START.match(t_s) or t_s.endswith(("?", "？")))

        bullet_run_cnt = 1 if _is_bullet_or_q(text) else 0
        if bullet_run_cnt > 0:
            # Scan up to 4 same-column neighbors backward and forward
            for step_dir in (-1, 1):
                steps_s = 0
                ref_y0, ref_y1 = y0, y1
                j_cur = i + step_dir
                while 0 <= j_cur < len(structured_blocks) and steps_s < 4:
                    nb_s = structured_blocks[j_cur]
                    if int(nb_s.get("page") or 1) != pg:
                        break
                    nbb = norm_box(nb_s, fpw, fph)
                    j_cur += step_dir
                    if not _same_col(cur_box, nbb):
                        continue
                    vgap_s = (ref_y0 - nbb[3]) if step_dir == -1 else (nbb[1] - ref_y1)
                    if vgap_s > 0.06 or vgap_s < -0.02:
                        break
                    nb_t_s = str(nb_s.get("text") or "").strip()
                    if not _is_bullet_or_q(nb_t_s):
                        break
                    bullet_run_cnt += 1
                    steps_s += 1
                    ref_y0, ref_y1 = nbb[1], nbb[3]
        same_col_bullet_run_len = min(1.0, bullet_run_cnt / 5.0)

        spans_raw = [
            s for s in (b.get("span_metadata") or ())
            if isinstance(s, dict) and str(s.get("text") or "").strip()
        ]
        if len(spans_raw) >= 2 and n_chars >= 45:
            first_sp_txt = str(spans_raw[0].get("text") or "").strip()
            tail_sps = spans_raw[1:]
            tail_bold_ratio = sum(1 for s in tail_sps if s.get("is_bold")) / float(len(tail_sps))
            has_bold_leadin_phrase = (
                1.0
                if (bool(spans_raw[0].get("is_bold")) and 3 <= len(first_sp_txt) <= 45 and tail_bold_ratio <= 0.25)
                else 0.0
            )
        else:
            has_bold_leadin_phrase = (
                1.0
                if re.match(r"^(?:Question|Findings|Meaning|Evidence\s+before|Added\s+value|Implications)\b", text, re.I)
                else 0.0
            )
        has_page_callout = page_callout_cue.get(pg, 0.0)

        feats.append(
            [
                1.0 if zone == "FRONTMATTER" else 0.0,
                1.0 if zone == "ABSTRACT" else 0.0,
                1.0 if zone == "BODY" else 0.0,
                1.0 if zone == "REFERENCES" else 0.0,
                1.0 if bp.is_before_first_body_section(b) else 0.0,
                1.0 if bp.is_backmatter_meta_region(b) else 0.0,
                float(pg - 1) / float(max(1, max_page - 1)),
                x0, y0, x1, y1, w, h, w * h,
                h / max(0.001, page_med_h[pg]),
                w / max(0.001, page_med_w[pg]),
                1.0 if (w <= 0.36 and (x1 <= 0.42 or x0 >= 0.58)) else 0.0,
                1.0 if b.get("_in_visual_container") else 0.0,
                1.0 if (b.get("_container_of") or b.get("_container_text")) else 0.0,
                gap_above, gap_below,
                1.0 if bp.matches_body_style(b) else 0.0,
                fs_ratio, is_bold, is_italic, is_colored, cluster_spread,
                math.log1p(n_chars),
                math.log1p(n_words),
                math.log1p(n_lines),
                math.log1p(n_words / max(1, n_lines)),
                1.0 if text.endswith((".", "!", "?", "。")) else 0.0,
                1.0 if "@" in text else 0.0,
                1.0 if _RE_MC_DOI_URL.search(text) else 0.0,
                1.0 if _RE_MC_COPYRIGHT.search(text) else 0.0,
                1.0 if _RE_MC_DATES.search(text) else 0.0,
                1.0 if _RE_MC_AFFIL.search(text) else 0.0,
                1.0 if _is_author_list_cue(text) else 0.0,
                1.0 if _RE_MC_KEYWORDS.match(text) else 0.0,
                1.0 if _RE_MC_FUNDING_COI.search(text) else 0.0,
                1.0 if _RE_MC_CALLOUT_KV.search(text) else 0.0,
                1.0 if rl_str == "paragraph_title" else 0.0,
                1.0 if rl_str == "doc_title" else 0.0,
                is_question,
                is_bullet_start,
                bullet_line_ratio,
                is_short_title_like,
                is_abstract_rl,
                rel_to_abstract,
                *prev1_f,
                *next1_f,
                prev2_cue,
                next2_cue,
                in_callout_anchor_shadow,
                same_col_bullet_run_len,
                has_bold_leadin_phrase,
                has_page_callout,
            ]
        )

    return np.asarray(feats, dtype=np.float32), texts, styles

CALLOUT_VECTOR_DIM = 12
CALLOUT_VISUAL_DIM = 16
CALLOUT_VECTOR_VISUAL_DIM = CALLOUT_VECTOR_DIM + CALLOUT_VISUAL_DIM


def _bbox_tuple(raw: Any) -> tuple[float, float, float, float]:
    if hasattr(raw, "x0") and hasattr(raw, "y1"):
        return (float(raw.x0), float(raw.y0), float(raw.x1), float(raw.y1))
    vals = [float(v) for v in tuple(raw)[:4]]
    return (vals[0], vals[1], vals[2], vals[3]) if len(vals) >= 4 else (0.0, 0.0, 0.0, 0.0)


def extract_callout_vector_visual_features(
    structured_blocks: list[dict[str, Any]],
    bp: BlueprintAnalysis | None = None,
    indices: list[int] | None = None,
    *,
    vlayouts_by_page: dict[int, Any] | None = None,
    visual_embeddings: Any = None,
) -> Any:
    """Extract 28-dim L2 vector-enclosure + visual callout features (12 + 16).

    Vector part (12): has_vlayout, best rect coverage, best rect IoU, h-rule
    above, h-rule below, v-rule left, v-rule right, best rect filled, best
    rect stroked/filled-color, width/page-width ratio, vertical gap
    isolation, indent offset from the page column-left median. Rect/rule
    geometry is PAGE_NORMALIZED. Visual part (16): bucket-mean pooled
    RoI embedding, zero-filled when no visual embedding is supplied so
    geometry-only callers and unit tests run seamlessly. This extractor is
    additive research infrastructure; ``extract_meta_callout_features``
    (the shipped 65-dim v5 contract) is unchanged.
    """
    import numpy as np

    target_indices = list(range(len(structured_blocks))) if indices is None else list(indices)
    if not target_indices:
        return np.zeros((0, CALLOUT_VECTOR_VISUAL_DIM), dtype=np.float32)
    by_page, page_dims, _med_h, _med_w = _compute_page_layout_stats(structured_blocks)
    layouts = vlayouts_by_page or {}
    col_left: dict[int, float] = {}
    for pg_c, idxs_c in by_page.items():
        xs = [norm_box(structured_blocks[i_c], *page_dims[pg_c])[0] for i_c in idxs_c]
        col_left[pg_c] = float(np.median(xs)) if xs else 0.0

    emb_arr = None
    if visual_embeddings is not None and not isinstance(visual_embeddings, dict):
        emb_arr = np.asarray(visual_embeddings, dtype=np.float32)
        if emb_arr.ndim == 1:
            emb_arr = emb_arr.reshape(1, -1)

    def _visual16(global_idx: int, pos: int, blk: dict[str, Any]) -> list[float]:
        vec: Any = None
        if isinstance(visual_embeddings, dict):
            pg_v = int(blk.get("page") or 1)
            bid_v = str(blk.get("block_id") or "")
            for key_v in ((pg_v, bid_v), bid_v, global_idx, str(global_idx), pos):
                if key_v in visual_embeddings:
                    vec = visual_embeddings[key_v]
                    break
        elif emb_arr is not None and emb_arr.size:
            if emb_arr.shape[0] == len(structured_blocks):
                vec = emb_arr[global_idx]
            elif emb_arr.shape[0] == len(target_indices):
                vec = emb_arr[pos]
            elif emb_arr.shape[0] == 1:
                vec = emb_arr[0]
        if vec is None:
            return [0.0] * CALLOUT_VISUAL_DIM
        arr_v = np.asarray(vec, dtype=np.float64).ravel()
        if arr_v.size == 0:
            return [0.0] * CALLOUT_VISUAL_DIM
        if arr_v.size < CALLOUT_VISUAL_DIM:
            return [float(v) for v in arr_v] + [0.0] * (CALLOUT_VISUAL_DIM - int(arr_v.size))
        chunks = np.array_split(arr_v, CALLOUT_VISUAL_DIM)
        return [float(np.mean(ch)) if ch.size else 0.0 for ch in chunks]

    tol = 0.03
    feats: list[list[float]] = []
    for pos, i in enumerate(target_indices):
        b = structured_blocks[i]
        pg = int(b.get("page") or 1)
        fpw, fph = page_dims.get(pg, (1.0, 1.0))
        x0, y0, x1, y1 = norm_box(b, fpw, fph)
        bw, bh = max(0.0, x1 - x0), max(0.0, y1 - y0)
        area = bw * bh
        vl = layouts.get(pg)
        has_vl = 1.0 if vl is not None else 0.0
        best_cov = best_iou = 0.0
        rect_filled = rect_stroked = 0.0
        h_above = h_below = v_left = v_right = 0.0
        if vl is not None and area > 0.0:
            for rect in getattr(vl, "rects", ()) or ():
                rx0, ry0, rx1, ry1 = _bbox_tuple(getattr(rect, "bbox", (0.0, 0.0, 0.0, 0.0)))
                inter = max(0.0, min(x1, rx1) - max(x0, rx0)) * max(0.0, min(y1, ry1) - max(y0, ry0))
                if inter <= 0.0:
                    continue
                cov = inter / area
                union = area + max(0.0, (rx1 - rx0) * (ry1 - ry0)) - inter
                iou = inter / union if union > 0.0 else 0.0
                if cov > best_cov or (cov == best_cov and iou > best_iou):
                    best_cov, best_iou = cov, iou
                    rect_filled = 1.0 if getattr(rect, "is_filled", False) else 0.0
                    rect_stroked = (
                        1.0
                        if (getattr(rect, "is_stroked", False) or getattr(rect, "fill_color", None) is not None)
                        else 0.0
                    )
            for rule in getattr(vl, "h_rules", ()) or ():
                rx0, ry0, rx1, ry1 = _bbox_tuple(getattr(rule, "bbox", (0.0, 0.0, 0.0, 0.0)))
                ov = max(0.0, min(x1, rx1) - max(x0, rx0))
                if bw <= 0.0 or ov / bw < 0.30:
                    continue
                if 0.0 <= y0 - ry1 <= tol:
                    h_above = 1.0
                if 0.0 <= ry0 - y1 <= tol:
                    h_below = 1.0
            for rule in getattr(vl, "v_rules", ()) or ():
                rx0, ry0, rx1, ry1 = _bbox_tuple(getattr(rule, "bbox", (0.0, 0.0, 0.0, 0.0)))
                ov = max(0.0, min(y1, ry1) - max(y0, ry0))
                if bh <= 0.0 or ov / bh < 0.30:
                    continue
                if 0.0 <= x0 - rx1 <= tol:
                    v_left = 1.0
                if 0.0 <= rx0 - x1 <= tol:
                    v_right = 1.0
        gap_above = gap_below = 0.1
        if i > 0 and int(structured_blocks[i - 1].get("page") or 1) == pg:
            gap_above = y0 - norm_box(structured_blocks[i - 1], fpw, fph)[3]
        if i + 1 < len(structured_blocks) and int(structured_blocks[i + 1].get("page") or 1) == pg:
            gap_below = norm_box(structured_blocks[i + 1], fpw, fph)[1] - y1
        isolation = max(0.0, min(1.0, min(gap_above, gap_below)))
        indent = max(-1.0, min(1.0, x0 - col_left.get(pg, x0)))
        vec12 = [
            has_vl,
            float(best_cov),
            float(best_iou),
            h_above,
            h_below,
            v_left,
            v_right,
            rect_filled,
            rect_stroked,
            float(min(1.0, bw)),
            float(isolation),
            float(indent),
        ]
        feats.append(vec12 + _visual16(i, pos, b))
    return np.asarray(feats, dtype=np.float32)


def extract_asset_geom_features(
    asset: dict[str, Any],
    page_blocks: list[dict[str, Any]],
    total_pages: int = 1,
) -> Any:
    """Extract 14-dim geometry/context features for Asset Visual Semantic head."""
    import numpy as np

    fpw, fph = infer_page_dims(page_blocks or [asset])
    x0, y0, x1, y1 = norm_box(asset, fpw, fph)
    w, h = max(1e-5, x1 - x0), max(1e-5, y1 - y0)
    area = w * h
    aspect = min(10.0, w / h)
    pg = int(asset.get("page") or asset.get("page_num") or 1)
    mp = max(1, total_pages, pg)

    n_page_assets = 0
    near_fig_cap = 0.0
    min_cap_dist = 2.0
    for ob in page_blocks:
        if _is_raw_asset(ob):
            n_page_assets += 1
            continue
        otxt = str(ob.get("text") or "").strip()
        if not otxt:
            continue
        ox0, oy0, ox1, oy1 = norm_box(ob, fpw, fph)
        d = math.hypot(max(0.0, max(x0, ox0) - min(x1, ox1)), max(0.0, max(y0, oy0) - min(y1, oy1)))
        if RE_FIG_CAP.match(otxt):
            min_cap_dist = min(min_cap_dist, d)
            if d <= 0.25:
                near_fig_cap = 1.0

    return np.array(
        [
            x0, y0, x1, y1, w, h, area, aspect,
            pg / float(mp),
            1.0 if pg == 1 else 0.0,
            1.0 if pg >= max(2, mp - 1) else 0.0,
            near_fig_cap,
            min(2.0, min_cap_dist),
            float(n_page_assets),
        ],
        dtype=np.float32,
    )


def extract_table_asset_geom_features(
    asset: dict[str, Any],
    page_blocks: list[dict[str, Any]],
    vlayout: PageVectorLayout | None = None,
) -> Any:
    """Extract 14-dim geometry + PDF vector features for Image-Table semantic head."""
    import numpy as np

    fpw, fph = infer_page_dims(page_blocks or [asset])
    x0, y0, x1, y1 = norm_box(asset, fpw, fph)
    w, h = max(1e-5, x1 - x0), max(1e-5, y1 - y0)
    area = w * h
    aspect = min(10.0, w / h)

    min_tbl_dist = 2.0
    min_fig_dist = 2.0
    tbl_cap_above = 0.0
    for ob in page_blocks:
        if _is_raw_asset(ob) or str(ob.get("raw_label") or "").lower() == "table":
            continue
        otxt = str(ob.get("text") or "").strip()
        if not otxt:
            continue
        ox0, oy0, ox1, oy1 = norm_box(ob, fpw, fph)
        d = math.hypot(max(0.0, max(x0, ox0) - min(x1, ox1)), max(0.0, max(y0, oy0) - min(y1, oy1)))
        if RE_TBL_CAP.match(otxt) and not RE_BODY_VERB_AFTER_FIG.match(otxt):
            if d < min_tbl_dist:
                min_tbl_dist = d
            if oy1 <= y0 + 0.03 and d <= 0.12:
                tbl_cap_above = 1.0
        elif RE_FIG_CAP.match(otxt) and not RE_BODY_VERB_AFTER_FIG.match(otxt):
            if d < min_fig_dist:
                min_fig_dist = d

    has_vl = 1.0 if vlayout is not None else 0.0
    h_rule_cnt = float(count_h_rules_in_box(vlayout, (x0, y0, x1, y1))) if vlayout is not None else 0.0
    in_tbl_band = 1.0 if (vlayout is not None and overlaps_table_band(vlayout, (x0, y0, x1, y1))) else 0.0

    return np.array(
        [
            x0, y0, x1, y1, w, h, area, aspect,
            min(2.0, min_tbl_dist),
            min(2.0, min_fig_dist),
            tbl_cap_above,
            has_vl,
            min(10.0, h_rule_cnt),
            in_tbl_band,
        ],
        dtype=np.float32,
    )


def extract_pair_geom_features(
    bi: dict[str, Any],
    bj: dict[str, Any],
    page_blocks: list[dict[str, Any]],
    asset_blocks: list[dict[str, Any]],
    blueprint: BlueprintAnalysis | None = None,
    *,
    _precomputed: tuple[
        float,
        float,
        dict[int, tuple[float, float, float, float]],
        list[tuple[str, float, float]],
        list[tuple[str, float, float, float, float]],
    ]
    | None = None,
) -> Any:
    """Extract 50-dim pair features (42 geom/lex + 8 PDF style/Blueprint)."""
    import numpy as np

    if _precomputed is not None:
        fpw, fph, nbox_map, obs_candidates, asset_norm_boxes = _precomputed
        ax0, ay0, ax1, ay1 = nbox_map.get(id(bi)) or norm_box(bi, fpw, fph)
        bx0, by0, bx1, by1 = nbox_map.get(id(bj)) or norm_box(bj, fpw, fph)
    else:
        fpw, fph = infer_page_dims(page_blocks or [bi, bj])
        ax0, ay0, ax1, ay1 = norm_box(bi, fpw, fph)
        bx0, by0, bx1, by1 = norm_box(bj, fpw, fph)
    aw, ah = max(1e-5, ax1 - ax0), max(1e-5, ay1 - ay0)
    bw, bh = max(1e-5, bx1 - bx0), max(1e-5, by1 - by0)
    acx, acy = 0.5 * (ax0 + ax1), 0.5 * (ay0 + ay1)
    bcx, bcy = 0.5 * (bx0 + bx1), 0.5 * (by0 + by1)

    dx, dy = bcx - acx, bcy - acy
    dist = math.hypot(dx, dy)
    gap_x = max(0.0, max(ax0, bx0) - min(ax1, bx1))
    gap_y = max(0.0, max(ay0, by0) - min(ay1, by1))
    edge_dist = math.hypot(gap_x, gap_y)

    ov_x = max(0.0, min(ax1, bx1) - max(ax0, bx0))
    ov_y = max(0.0, min(ay1, by1) - max(ay0, by0))
    ov_x_ratio = ov_x / max(1e-5, min(aw, bw))
    ov_y_ratio = ov_y / max(1e-5, min(ah, bh))
    inter = ov_x * ov_y
    union = aw * ah + bw * bh - inter
    iou = inter / max(1e-5, union)
    contain_i_in_j = inter / max(1e-5, aw * ah)

    i_col = -1 if ax1 < 0.53 else (1 if ax0 > 0.47 else 0)
    j_col = -1 if bx1 < 0.53 else (1 if bx0 > 0.47 else 0)
    crosses_col_gutter = 1.0 if (i_col * j_col == -1) else 0.0
    same_col = 1.0 if (i_col == j_col and i_col != 0) else 0.0

    ux0, uy0, ux1, uy1 = min(ax0, bx0), min(ay0, by0), max(ax1, bx1), max(ay1, by1)
    id_i, id_j = str(bi.get("block_id")), str(bj.get("block_id"))
    obstruction_text_cnt = 0
    if _precomputed is not None:
        for ob_id, ocx, ocy in obs_candidates:
            if ob_id != id_i and ob_id != id_j and ux0 <= ocx <= ux1 and uy0 <= ocy <= uy1:
                obstruction_text_cnt += 1
        dists_to_assets = []
        for aid, ox0, oy0, ox1, oy1 in asset_norm_boxes:
            ogx = max(0.0, max(ax0, ox0) - min(ax1, ox1))
            ogy = max(0.0, max(ay0, oy0) - min(ay1, oy1))
            dists_to_assets.append((math.hypot(ogx, ogy), aid))
    else:
        for other in page_blocks:
            if str(other.get("block_id")) in (id_i, id_j) or _is_raw_asset(other):
                continue
            if len(str(other.get("text") or "").strip()) < 60:
                continue
            ox0, oy0, ox1, oy1 = norm_box(other, fpw, fph)
            ocx, ocy = 0.5 * (ox0 + ox1), 0.5 * (oy0 + oy1)
            if ux0 <= ocx <= ux1 and uy0 <= ocy <= uy1:
                obstruction_text_cnt += 1

        dists_to_assets = []
        for ab in asset_blocks:
            ox0, oy0, ox1, oy1 = norm_box(ab, fpw, fph)
            ogx = max(0.0, max(ax0, ox0) - min(ax1, ox1))
            ogy = max(0.0, max(ay0, oy0) - min(ay1, oy1))
            dists_to_assets.append((math.hypot(ogx, ogy), str(ab.get("block_id"))))
    dists_to_assets.sort(key=lambda t: t[0])
    rank_j = next((r for r, (_, aid) in enumerate(dists_to_assets) if aid == id_j), len(dists_to_assets))
    is_nearest_asset = 1.0 if rank_j == 0 else 0.0
    dist_ratio = edge_dist / max(1e-4, dists_to_assets[0][0] + 0.01) if dists_to_assets else 1.0

    txt = str(bi.get("text") or "").strip()
    tlen = len(txt)
    words = len(txt.split())
    rl_i = _PAIR_RAW_TO_ID.get(str(bi.get("raw_label") or "").lower(), _PAIR_RAW_TO_ID["other"])
    rl_j = _PAIR_RAW_TO_ID.get(str(bj.get("raw_label") or "").lower(), _PAIR_RAW_TO_ID["other"])
    is_fig_pref = 1.0 if RE_FIG_CAP.match(txt) else 0.0
    is_tbl_pref = 1.0 if RE_TBL_CAP.match(txt) else 0.0
    is_panel_let = 1.0 if (tlen <= 4 and _RE_PANEL_LETTER.match(txt)) else 0.0
    has_axis_tok = 1.0 if _RE_AXIS_UNIT.search(txt) else 0.0
    has_math = 1.0 if ("$" in txt or "=" in txt) else 0.0
    ends_period = 1.0 if txt.endswith(".") else 0.0
    is_long_prose = 1.0 if (tlen >= 120 and not is_fig_pref and not is_tbl_pref) else 0.0

    st_i = extract_pdf_style(bi)
    has_style_i = 1.0 if st_i["has_style"] else 0.0
    if st_i["rel_override"] is not None:
        fs_ratio_i = max(0.4, min(2.5, float(st_i["rel_override"])))
    elif st_i["font_size"] is not None and blueprint is not None and blueprint.has_body_style and blueprint.body_font_size:
        fs_ratio_i = max(0.4, min(2.5, st_i["font_size"] / blueprint.body_font_size))
    else:
        fs_ratio_i = 1.0
    is_bold_i = 1.0 if st_i["is_bold"] else 0.0
    is_italic_i = 1.0 if st_i["is_italic"] else 0.0
    matches_body_i = 1.0 if (blueprint is not None and blueprint.matches_body_style(bi)) else 0.0
    matches_cap_i = 1.0 if (blueprint is not None and blueprint.matches_caption_style(bi)) else 0.0
    same_fam_body_i = (
        1.0
        if (blueprint is not None and blueprint.body_font_family and st_i["font_family"] == blueprint.body_font_family)
        else 0.0
    )
    cap_distinct = 1.0 if (blueprint is not None and blueprint.caption_style_distinct_from_body) else 0.0

    return np.array(
        [
            ax0, ay0, ax1, ay1, aw, ah,
            bx0, by0, bx1, by1, bw, bh,
            dx, dy, dist, gap_x, gap_y, edge_dist,
            ov_x_ratio, ov_y_ratio, iou, contain_i_in_j,
            crosses_col_gutter, same_col, float(obstruction_text_cnt),
            float(len(asset_blocks)), float(rank_j), is_nearest_asset, min(10.0, dist_ratio),
            math.log1p(tlen), math.log1p(words), float(rl_i), float(rl_j),
            is_fig_pref, is_tbl_pref, is_panel_let, has_axis_tok, has_math, ends_period, is_long_prose,
            1.0 if ay0 >= by1 - 0.02 else 0.0,
            1.0 if ay1 <= by0 + 0.02 else 0.0,
            has_style_i, fs_ratio_i, is_bold_i, is_italic_i,
            matches_body_i, matches_cap_i, same_fam_body_i, cap_distinct,
        ],
        dtype=np.float32,
    )


def _extract_formal_fig_caption_key(text: str) -> tuple[str, int, str] | None:
    """Return canonical ``(namespace, number, alpha_suffix)`` for a formal figure caption."""
    txt = str(text or "").strip()
    if not txt or RE_TBL_CAP.match(txt) or RE_BODY_VERB_AFTER_FIG.match(txt):
        return None
    m = _RE_FIG_CAP_KEY.match(txt)
    if m:
        raw_num = m.group("num")
        raw_roman = m.group("roman")
        prefix = (m.group("prefix") or "").upper()
        alpha = (m.group("alpha") or "").lower()
        low = txt[:40].lower()
        ns = "supplementary" if ("supplementary" in low or (raw_num and raw_num.upper().startswith("S"))) else (
            "extended_data" if "extended data" in low else (prefix if prefix and prefix != "S" else "main")
        )
        if raw_num:
            num_clean = raw_num.lstrip("sS")
            try:
                num = int(float(num_clean))
            except (TypeError, ValueError):
                return None
        elif raw_roman:
            num = roman_to_int(raw_roman)
            if num is None:
                return None
        else:
            return None
        return (ns, num, alpha)
    zm = _RE_ZH_FIG_CAP_KEY.match(txt)
    if zm:
        prefix = (zm.group("prefix") or "").upper()
        alpha = (zm.group("alpha") or "").lower()
        try:
            num = int(float(zm.group("num")))
        except (TypeError, ValueError):
            return None
        ns = prefix if prefix and prefix != "S" else ("supplementary" if prefix == "S" else "main")
        return (ns, num, alpha)
    return None


def _norm_gap_rect(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
) -> tuple[float, float, float, float]:
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    ov_y = max(0.0, min(ay1, by1) - max(ay0, by0))
    gap_x = max(0.0, max(ax0, bx0) - min(ax1, bx1))
    ov_x = max(0.0, min(ax1, bx1) - max(ax0, bx0))
    gap_y = max(0.0, max(ay0, by0) - min(ay1, by1))
    if ov_y > 0.0 and gap_x > 0.0:
        return (min(ax1, bx1), max(ay0, by0), max(ax0, bx0), min(ay1, by1))
    if ov_x > 0.0 and gap_y > 0.0:
        return (max(ax0, bx0), min(ay1, by1), min(ax1, bx1), max(ay0, by0))
    return (min(ax0, bx0), min(ay0, by0), max(ax1, bx1), max(ay1, by1))


def _box_overlap_frac(
    rect: tuple[float, float, float, float],
    box: tuple[float, float, float, float],
) -> float:
    ix0 = max(rect[0], box[0])
    iy0 = max(rect[1], box[1])
    ix1 = min(rect[2], box[2])
    iy1 = min(rect[3], box[3])
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    area = max(1e-6, (box[2] - box[0]) * (box[3] - box[1]))
    return inter / area


def _precompute_same_figure_context(
    page_blocks: list[dict[str, Any]],
    asset_blocks: list[dict[str, Any]],
    fpw: float,
    fph: float,
    nbox_map: dict[int, tuple[float, float, float, float]],
) -> tuple[
    float,
    float,
    dict[int, tuple[float, float, float, float]],
    list[tuple[int, str, tuple[float, float, float, float], int, tuple[str, int, str] | None, bool, bool]],
    list[tuple[int, tuple[float, float, float, float], int]],
    list[tuple[str, tuple[float, float, float, float]]],
]:
    cap_records: list[
        tuple[int, str, tuple[float, float, float, float], int, tuple[str, int, str] | None, bool, bool]
    ] = []
    text_blocks: list[tuple[int, tuple[float, float, float, float], int]] = []
    for ob in page_blocks:
        if _is_raw_asset(ob):
            continue
        txt = str(ob.get("text") or "").strip()
        if not txt:
            continue
        nb = nbox_map.get(id(ob))
        if nb is None:
            nb = norm_box(ob, fpw, fph)
            nbox_map[id(ob)] = nb
        cw = max(1e-5, nb[2] - nb[0])
        col_band = -1 if nb[2] < 0.53 else (1 if nb[0] > 0.47 else 0)
        is_narrow = cw < 0.55
        fkey = _extract_formal_fig_caption_key(txt)
        is_numbered = fkey is not None
        rl = str(ob.get("raw_label") or "").lower()
        is_cap_like = is_numbered or (
            rl == "figure_title" and len(txt) >= 12 and not RE_TBL_CAP.match(txt) and not RE_BODY_VERB_AFTER_FIG.match(txt)
        )
        if is_cap_like:
            cap_records.append((id(ob), str(ob.get("block_id") or ""), nb, col_band, fkey, is_numbered, is_narrow))
        elif len(txt) >= 15:
            text_blocks.append((id(ob), nb, len(txt)))
    asset_boxes: list[tuple[str, tuple[float, float, float, float]]] = []
    for ab in asset_blocks:
        nb = nbox_map.get(id(ab))
        if nb is None:
            nb = norm_box(ab, fpw, fph)
            nbox_map[id(ab)] = nb
        asset_boxes.append((str(ab.get("block_id") or ""), nb))
    return (fpw, fph, nbox_map, cap_records, text_blocks, asset_boxes)


def extract_same_figure_context_features(
    bi: dict[str, Any],
    bj: dict[str, Any],
    page_blocks: list[dict[str, Any]],
    asset_blocks: list[dict[str, Any]],
    *,
    _precomputed_ctx: Any = None,
) -> Any:
    """Extract 16-dim page-wide caption/body layout context features for ``same_figure``."""
    import numpy as np

    if _precomputed_ctx is not None:
        fpw, fph, nbox_map, cap_records, text_blocks, asset_boxes = _precomputed_ctx
        abox = nbox_map.get(id(bi)) or norm_box(bi, fpw, fph)
        bbox = nbox_map.get(id(bj)) or norm_box(bj, fpw, fph)
    else:
        fpw, fph = infer_page_dims(page_blocks or [bi, bj])
        nbox_map = {}
        ctx = _precompute_same_figure_context(page_blocks, asset_blocks, fpw, fph, nbox_map)
        _, _, nbox_map, cap_records, text_blocks, asset_boxes = ctx
        abox = norm_box(bi, fpw, fph)
        bbox = norm_box(bj, fpw, fph)

    numbered_caps = [c for c in cap_records if c[5]]
    n_formal_caps = float(min(10, len({c[4] for c in numbered_caps if c[4] is not None}) or len(numbered_caps)))
    n_all_caps = float(min(10, len(cap_records)))

    grect = _norm_gap_rect(abox, bbox)
    cap_in_gap_numbered = float(sum(1 for c in numbered_caps if _box_overlap_frac(grect, c[2]) >= 0.25))
    cap_in_gap_any = float(sum(1 for c in cap_records if _box_overlap_frac(grect, c[2]) >= 0.25))
    body_in_gap_cnt = float(sum(1 for _, tb, _ in text_blocks if _box_overlap_frac(grect, tb) >= 0.25))

    pool = numbered_caps if numbered_caps else cap_records
    id_i, id_j = str(bi.get("block_id") or ""), str(bj.get("block_id") or "")

    def _nearest_cap(box: tuple[float, float, float, float], self_id: str) -> tuple[float, float, float, float, Any]:
        if not pool:
            return (2.0, 0.0, 0.0, 0.0, None)
        x0, y0, x1, y1 = box
        bw = max(1e-5, x1 - x0)
        b_col = -1 if x1 < 0.53 else (1 if x0 > 0.47 else 0)
        best = None
        best_rank = (9, 9, 999.0, 999.0)
        for c in pool:
            _, _, cb, c_col, _, _, is_narrow = c
            gx = max(0.0, max(x0, cb[0]) - min(x1, cb[2]))
            gy = max(0.0, max(y0, cb[1]) - min(y1, cb[3]))
            ed = math.hypot(gx, gy)
            ovx = max(0.0, min(x1, cb[2]) - max(x0, cb[0]))
            xov = ovx / max(1e-5, min(bw, max(1e-5, cb[2] - cb[0])))
            cross_col_miss = 1 if (b_col != 0 and c_col != 0 and c_col != b_col and xov == 0.0) else 0
            rk = (cross_col_miss, 0 if xov > 0.0 else 1, ed - 0.02 * xov, ed)
            if rk < best_rank:
                best_rank = rk
                best = (c, ed, xov, c_col, is_narrow)
        assert best is not None
        c, ed, xov, c_col, is_narrow = best
        narrow_same = 1.0 if (is_narrow and b_col != 0 and c_col == b_col) else 0.0
        cgrect = _norm_gap_rect(box, c[2])
        blocked = any(_box_overlap_frac(cgrect, tb) >= 0.25 for _, tb, tlen in text_blocks if tlen >= 40)
        if not blocked:
            blocked = any(
                aid != self_id and _box_overlap_frac(cgrect, ab) >= 0.25
                for aid, ab in asset_boxes
            )
        return (min(2.0, ed), xov, narrow_same, 0.0 if blocked else 1.0, c)

    a_dist, a_xov, a_nsame, a_unob, cap_a = _nearest_cap(abox, id_i)
    b_dist, b_xov, b_nsame, b_unob, cap_b = _nearest_cap(bbox, id_j)

    if cap_a is not None and cap_b is not None:
        if cap_a[0] == cap_b[0] or (cap_a[4] is not None and cap_a[4] == cap_b[4]):
            same_nearest = 1.0
        else:
            same_nearest = 0.0
        distinct_local = (
            1.0
            if (same_nearest == 0.0 and a_unob >= 0.5 and b_unob >= 0.5 and max(a_dist, b_dist) <= 0.12)
            else 0.0
        )
        if cap_a[0] == cap_b[0]:
            cb = cap_a[2]
            ov_a = max(0.0, min(abox[2], cb[2]) - max(abox[0], cb[0])) > 0.0
            ov_b = max(0.0, min(bbox[2], cb[2]) - max(bbox[0], cb[0])) > 0.0
            shared_spans = 1.0 if (ov_a and ov_b) or cap_a[3] == 0 else 0.0
        else:
            shared_spans = 0.0
    else:
        same_nearest = 0.5
        distinct_local = 0.0
        shared_spans = 0.0

    return np.array(
        [
            n_formal_caps,
            n_all_caps,
            cap_in_gap_numbered,
            cap_in_gap_any,
            body_in_gap_cnt,
            a_dist,
            a_xov,
            a_nsame,
            a_unob,
            b_dist,
            b_xov,
            b_nsame,
            b_unob,
            same_nearest,
            distinct_local,
            shared_spans,
        ],
        dtype=np.float32,
    )


class HybridOCRArbiter:
    """Per-paper Layer 2 arbiter holding a shared Blueprint & bounded 16-page feature cache."""

    MAX_CACHED_PAGES = 16

    def __init__(
        self,
        *,
        mode: str = "hybrid",
        pdf_path: Path | str | None = None,
        pdf_backend: PdfBackend | None = None,
        page_image_provider: Callable[[int], Any] | None = None,
        models_dir: Path | None = None,
        allow_onnx: bool = True,
    ) -> None:
        self.mode = mode
        self._pdf_path = Path(pdf_path) if pdf_path else None
        self._pdf_backend = pdf_backend
        self._pdf_doc: PdfDocumentHandle | None = None
        self._page_image_provider = page_image_provider
        self._models_dir = models_dir or _MODELS_DIR
        self._bundle = _load_shared_bundle(self._models_dir, allow_onnx=allow_onnx) if mode != "off" else None
        if self._bundle is None:
            self.mode = "off"
        self.has_vision = bool(self._bundle and self._bundle.get("has_vision"))
        self._feat_cache: OrderedDict[int, Any] = OrderedDict()
        self._vector_cache: OrderedDict[int, PageVectorLayout | None] = OrderedDict()
        self._pdf_hints: PdfNativeHints | None = None
        self._pdf_hints_loaded: bool = False
        self._blueprint: BlueprintAnalysis | None = None
        self._blueprint_block_count: int = -1
        self._shadow_events: list[dict[str, Any]] = []

    def _ensure_pdf_doc(self) -> PdfDocumentHandle | None:
        if self._pdf_doc is not None:
            return self._pdf_doc
        if self._pdf_path is None or not self._pdf_path.is_file():
            return None
        try:
            backend = self._pdf_backend
            if backend is None:
                from paperforge_ocr.pdf.pdfium import PdfiumBackend

                backend = PdfiumBackend()
                self._pdf_backend = backend
            self._pdf_doc = backend.open(self._pdf_path)
        except Exception as exc:
            logger.debug("OCRArbiter failed to open PDF via PdfBackend (%s)", exc)
            self._pdf_doc = None
        return self._pdf_doc

    def _ensure_pdf_hints(self) -> PdfNativeHints | None:
        if self._pdf_hints_loaded:
            return self._pdf_hints
        self._pdf_hints_loaded = True
        doc = self._ensure_pdf_doc()
        if doc is not None:
            try:
                self._pdf_hints = doc.extract_native_hints()
            except Exception:
                self._pdf_hints = None
        return self._pdf_hints

    def set_preloaded_evidence(
        self,
        *,
        pdf_hints: PdfNativeHints | None = None,
        vector_layouts: dict[int, PageVectorLayout] | None = None,
    ) -> None:
        """Seed pre-extracted/cached L2 native hints and per-page vector layouts."""
        if pdf_hints is not None:
            self._pdf_hints = pdf_hints
            self._pdf_hints_loaded = True
        if vector_layouts:
            for pg, vl in vector_layouts.items():
                self._vector_cache[int(pg)] = vl
                while len(self._vector_cache) > 64:
                    self._vector_cache.popitem(last=False)

    def prepare_document(self, structured_blocks: list[dict[str, Any]]) -> BlueprintAnalysis:
        """Compute and cache Layer 0 BlueprintAnalysis on clean seed/provider blocks."""
        self._blueprint = build_document_blueprint(structured_blocks, pdf_hints=self._ensure_pdf_hints())
        self._blueprint_block_count = len(structured_blocks)
        return self._blueprint

    def get_blueprint(self) -> BlueprintAnalysis | None:
        return self._blueprint

    def runtime_identity(self) -> dict[str, str]:
        if self.mode == "off" or self._bundle is None:
            return {
                "arbiter_mode": self.mode,
                "arbiter_bundle_version": "none" if self.mode == "off" else "unavailable",
                "arbiter_backend": "noop",
            }
        manifest = self._bundle.get("manifest") or {}
        bver = str(manifest.get("bundle_version") or "unknown")
        heads_sha = str(((manifest.get("files") or {}).get("ocr_arbiter_heads.npz") or {}).get("sha256") or "")[:8]
        bundle_id = f"{bver}:{heads_sha}" if heads_sha else bver
        return {
            "arbiter_mode": self.mode,
            "arbiter_bundle_version": bundle_id,
            "arbiter_backend": "onnx_vision" if self.has_vision else "numpy_geom",
        }

    def get_page_vector_layout(self, page_num: int) -> PageVectorLayout | None:
        """Lazily extract & cache PDF native vector rules/table bands via PdfBackend."""
        if page_num in self._vector_cache:
            self._vector_cache.move_to_end(page_num)
            return self._vector_cache[page_num]
        doc = self._ensure_pdf_doc()
        layout: PageVectorLayout | None = None
        if doc is not None and 1 <= page_num <= doc.page_count:
            try:
                layout = doc.extract_page_vectors(page_num - 1)
            except Exception:
                layout = None
        self._vector_cache[page_num] = layout
        while len(self._vector_cache) > 32:
            self._vector_cache.popitem(last=False)
        return layout

    def _render_pdf_page_rgb(self, page_num: int, target_w: int = 384, target_h: int = 512) -> Any | None:
        doc = self._ensure_pdf_doc()
        if doc is None or page_num < 1 or page_num > doc.page_count:
            return None
        try:
            import numpy as np

            pil_img = doc.render_page_rgb(page_num - 1, target_size=(target_w, target_h))
            return np.asarray(pil_img, dtype=np.uint8)
        except Exception:
            return None

    def _get_page_feature_map(self, page: int) -> Any | None:
        if not self.has_vision or self._bundle is None:
            return None
        if page in self._feat_cache:
            self._feat_cache.move_to_end(page)
            return self._feat_cache[page]

        img_rgb = None
        if self._page_image_provider is not None:
            try:
                img_rgb = self._page_image_provider(page)
            except Exception:
                img_rgb = None
        elif self._pdf_path is not None and self._pdf_path.is_file():
            img_rgb = self._render_pdf_page_rgb(page)

        if img_rgb is None:
            return None

        try:
            import numpy as np

            mean_rgb = self._bundle.get("_mean_rgb")
            std_rgb = self._bundle.get("_std_rgb")
            if mean_rgb is None or std_rgb is None:
                mean_rgb = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
                std_rgb = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)
                self._bundle["_mean_rgb"] = mean_rgb
                self._bundle["_std_rgb"] = std_rgb
            x = np.asarray(img_rgb, dtype=np.float32)
            if x.ndim != 3 or x.shape[2] != 3:
                return None
            x = x.transpose(2, 0, 1)[None, :, :, :] / 255.0
            x = (x - mean_rgb) / std_rgb
            feat = self._bundle["ort_sess"].run(None, {"image": x})[0][0]
            self._feat_cache[page] = feat
            while len(self._feat_cache) > self.MAX_CACHED_PAGES:
                self._feat_cache.popitem(last=False)
            return feat
        except Exception as exc:
            logger.debug("OCRArbiter visual pass failed on p%s: %s", page, exc)
            return None

    def _score_pair_task_batch(
        self,
        task_name: str,
        page: int,
        pairs: list[tuple[dict[str, Any], dict[str, Any]]],
        page_blocks: list[dict[str, Any]],
    ) -> list[float] | None:
        if self._bundle is None or self.mode == "off" or not pairs:
            return None
        import numpy as np

        store = self._bundle["store"]
        asset_blocks = [b for b in page_blocks if _is_raw_asset(b)] or [pairs[0][1]]
        fpw, fph = infer_page_dims(page_blocks or [pairs[0][0], pairs[0][1]])
        nbox_map: dict[int, tuple[float, float, float, float]] = {}
        obs_candidates: list[tuple[str, float, float]] = []
        for other in page_blocks:
            nb = norm_box(other, fpw, fph)
            nbox_map[id(other)] = nb
            if not _is_raw_asset(other) and len(str(other.get("text") or "").strip()) >= 60:
                obs_candidates.append((str(other.get("block_id")), 0.5 * (nb[0] + nb[2]), 0.5 * (nb[1] + nb[3])))
        asset_norm_boxes: list[tuple[str, float, float, float, float]] = []
        for ab in asset_blocks:
            nb = nbox_map.get(id(ab))
            if nb is None:
                nb = norm_box(ab, fpw, fph)
                nbox_map[id(ab)] = nb
            asset_norm_boxes.append((str(ab.get("block_id")), nb[0], nb[1], nb[2], nb[3]))
        precomputed = (fpw, fph, nbox_map, obs_candidates, asset_norm_boxes)
        precomputed_ctx = (
            _precompute_same_figure_context(page_blocks, asset_blocks, fpw, fph, nbox_map)
            if task_name == "same_figure"
            else None
        )
        xg_base = np.vstack(
            [
                extract_pair_geom_features(
                    bi,
                    bj,
                    page_blocks,
                    asset_blocks,
                    blueprint=self._blueprint,
                    _precomputed=precomputed,
                )
                for bi, bj in pairs
            ]
        ).astype(np.float32)
        if task_name == "same_figure":
            x_ctx = np.vstack(
                [
                    extract_same_figure_context_features(
                        bi,
                        bj,
                        page_blocks,
                        asset_blocks,
                        _precomputed_ctx=precomputed_ctx,
                    )
                    for bi, bj in pairs
                ]
            ).astype(np.float32)
            xg = np.hstack([xg_base, x_ctx]).astype(np.float32)
        else:
            xg = xg_base

        feat_chw = self._get_page_feature_map(page)
        if feat_chw is not None:
            uniq_boxes: dict[tuple[float, float, float, float], int] = {}
            box_list: list[tuple[float, float, float, float]] = []

            def _reg(box: tuple[float, float, float, float]) -> int:
                idx = uniq_boxes.get(box)
                if idx is None:
                    idx = len(box_list)
                    uniq_boxes[box] = idx
                    box_list.append(box)
                return idx

            pair_triplets: list[tuple[int, int, int]] = []
            for bi, bj in pairs:
                b1 = nbox_map.get(id(bi)) or norm_box(bi, fpw, fph)
                b2 = nbox_map.get(id(bj)) or norm_box(bj, fpw, fph)
                ub = (min(b1[0], b2[0]), min(b1[1], b2[1]), max(b1[2], b2[2]), max(b1[3], b2[3]))
                pair_triplets.append((_reg(b1), _reg(b2), _reg(ub)))

            all_vecs = _numpy_roi_align_mean(feat_chw, box_list)
            i_idx = np.fromiter((t[0] for t in pair_triplets), dtype=np.int32, count=len(pairs))
            j_idx = np.fromiter((t[1] for t in pair_triplets), dtype=np.int32, count=len(pairs))
            u_idx = np.fromiter((t[2] for t in pair_triplets), dtype=np.int32, count=len(pairs))

            vi, vj, vu = all_vecs[i_idx], all_vecs[j_idx], all_vecs[u_idx]
            cos_ij = np.sum(vi * vj, axis=1) / (np.linalg.norm(vi, axis=1) * np.linalg.norm(vj, axis=1) + 1e-6)
            l2_ij = np.linalg.norm(vi - vj, axis=1)
            raw_vis = np.hstack([vi, vu]).astype(np.float32)
            pca_proj = (raw_vis - store[f"{task_name}__pca_mean"]) @ store[f"{task_name}__pca_components"].T
            xc = np.hstack([cos_ij[:, None], l2_ij[:, None], pca_proj]).astype(np.float32)
            expected_g = int(store.get(f"{task_name}__geom_dim", np.array([42]))[0])
            xg_use = xg[:, :expected_g] if xg.shape[1] > expected_g else xg
            return [float(p) for p in _numpy_lgbm_predict_proba(f"{task_name}_vis", store, np.hstack([xg_use, xc]))]

        expected_g = int(store.get(f"{task_name}__geom_dim", np.array([42]))[0])
        xg_use = xg[:, :expected_g] if xg.shape[1] > expected_g else xg
        return [float(p) for p in _numpy_lgbm_predict_proba(f"{task_name}_geom", store, xg_use)]

    def score_same_figure_batch(
        self, page: int, pairs: list[tuple[dict[str, Any], dict[str, Any]]], page_blocks: list[dict[str, Any]]
    ) -> list[float] | None:
        return self._score_pair_task_batch("same_figure", page, pairs, page_blocks)

    score_same_figure_pairs_batch = score_same_figure_batch

    def score_same_figure_pair(
        self, page: int, asset_a: dict[str, Any], asset_b: dict[str, Any], page_blocks: list[dict[str, Any]]
    ) -> float | None:
        res = self._score_pair_task_batch("same_figure", page, [(asset_a, asset_b)], page_blocks)
        return res[0] if res else None

    def score_caption_match_batch(
        self,
        page: int,
        items: list[tuple[dict[str, Any], list[dict[str, Any]]]],
        page_blocks: list[dict[str, Any]],
    ) -> list[float | None] | None:
        if not items or self._bundle is None or self.mode == "off":
            return None
        flat_pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
        slices: list[tuple[int, int]] = []
        for legend, asset_blocks in items:
            start = len(flat_pairs)
            for a in asset_blocks:
                flat_pairs.append((legend, a))
            slices.append((start, len(flat_pairs)))
        if not flat_pairs:
            return [None for _ in items]
        flat_scores = self._score_pair_task_batch("caption_match", page, flat_pairs, page_blocks)
        if not flat_scores:
            return None
        return [
            None if end <= start else float(sum(flat_scores[start:end]) / (end - start))
            for start, end in slices
        ]

    score_caption_match_groups_batch = score_caption_match_batch

    def score_caption_match_group(
        self, page: int, legend: dict[str, Any], asset_blocks: list[dict[str, Any]], page_blocks: list[dict[str, Any]]
    ) -> float | None:
        if not asset_blocks or self._bundle is None or self.mode == "off":
            return None
        scores = self._score_pair_task_batch("caption_match", page, [(legend, a) for a in asset_blocks], page_blocks)
        return float(sum(scores) / len(scores)) if scores else None

    def score_table_caption_match_batch(
        self,
        page_num: int,
        pairs: list[tuple[dict[str, Any], dict[str, Any] | list[dict[str, Any]]]],
        page_blocks: list[dict[str, Any]],
    ) -> list[float | None] | None:
        # Symmetric table counterpart of caption_match; accepts either (cap, asset) or (cap, [assets]).
        if self._bundle is None or self.mode == "off" or not pairs:
            return None
        store = self._bundle["store"]
        if not (
            "table_caption_match__geom_init" in store
            or "table_caption_match__vis_init" in store
            or "table_caption_match_geom__roots" in store
            or "table_caption_match_vis__roots" in store
        ):
            return None
        flat: list[tuple[dict[str, Any], dict[str, Any]]] = []
        spans: list[tuple[int, int]] = []
        for cap, asset_or_list in pairs:
            start = len(flat)
            if isinstance(asset_or_list, list):
                for a in asset_or_list:
                    if isinstance(a, dict):
                        flat.append((cap, a))
            elif isinstance(asset_or_list, dict):
                flat.append((cap, asset_or_list))
            spans.append((start, len(flat)))
        if not flat:
            return [None] * len(pairs)
        scores = self._score_pair_task_batch("table_caption_match", page_num, flat, page_blocks)
        if not scores:
            return None
        out: list[float | None] = []
        for s, e in spans:
            out.append(float(sum(scores[s:e]) / (e - s)) if e > s else None)
        return out
    def _figure_asset_blocks(
        self, figure: dict[str, Any], page_blocks: list[dict[str, Any]], ref_block: dict[str, Any] | None = None
    ) -> list[dict[str, Any]]:
        asset_ids = {str(a.get("block_id")) for a in (figure.get("matched_assets") or []) if a.get("block_id") is not None}
        asset_ids.update(str(bid) for bid in (figure.get("asset_block_ids") or []) if bid is not None)
        asset_blocks = [b for b in page_blocks if str(b.get("block_id")) in asset_ids]
        if asset_blocks:
            return asset_blocks
        cb = figure.get("cluster_bbox")
        if isinstance(cb, (list, tuple)) and len(cb) >= 4:
            return [
                {
                    "block_id": figure.get("figure_id") or "fig",
                    "raw_label": "figure",
                    "bbox": list(cb[:4]),
                    "page_width": figure.get("page_width") or (ref_block or {}).get("page_width") or 1200.0,
                    "page_height": figure.get("page_height") or (ref_block or {}).get("page_height") or 1600.0,
                }
            ]
        return []

    def score_inner_text_batch(
        self, page: int, text_blocks: list[dict[str, Any]], figure: dict[str, Any], page_blocks: list[dict[str, Any]]
    ) -> list[float] | None:
        if not text_blocks or self._bundle is None or self.mode == "off":
            return None
        asset_blocks = self._figure_asset_blocks(figure, page_blocks, text_blocks[0])
        if not asset_blocks:
            return None
        n_a = len(asset_blocks)
        flat = self._score_pair_task_batch(
            "inner_text", page, [(tb, a) for tb in text_blocks for a in asset_blocks], page_blocks
        )
        if not flat:
            return None
        return [float(max(flat[idx * n_a : (idx + 1) * n_a])) for idx in range(len(text_blocks))]

    def score_inner_text_ownership(
        self, page: int, text_block: dict[str, Any], figure: dict[str, Any], page_blocks: list[dict[str, Any]]
    ) -> float | None:
        res = self.score_inner_text_batch(page, [text_block], figure, page_blocks)
        return res[0] if res else None

    def score_assets_real_figure_batch(
        self,
        page: int,
        assets: list[dict[str, Any]],
        page_blocks: list[dict[str, Any]],
        total_pages: int = 1,
    ) -> list[float] | None:
        if not assets or self._bundle is None or self.mode == "off":
            return None
        store = self._bundle["store"]
        if "asset_real_fig_geom__roots" not in store:
            return None
        import numpy as np

        tp = max(total_pages, self._blueprint.total_pages if self._blueprint else 1)
        xg = np.vstack([extract_asset_geom_features(a, page_blocks, tp) for a in assets]).astype(np.float32)
        feat_chw = self._get_page_feature_map(page)
        if feat_chw is not None and "asset_real_fig_vis__roots" in store:
            fpw, fph = infer_page_dims(page_blocks or assets)
            boxes = [norm_box(a, fpw, fph) for a in assets]
            vecs = _numpy_roi_align_mean(feat_chw, boxes)
            pca_proj = (vecs - store["asset_real_fig__pca_mean"]) @ store["asset_real_fig__pca_components"].T
            X = np.hstack([xg, pca_proj.astype(np.float32)])
            return [float(p) for p in _numpy_lgbm_predict_proba("asset_real_fig_vis", store, X)]
        return [float(p) for p in _numpy_lgbm_predict_proba("asset_real_fig_geom", store, xg)]

    def score_assets_is_table_batch(
        self,
        page: int,
        assets: list[dict[str, Any]],
        page_blocks: list[dict[str, Any]],
        vlayout: PageVectorLayout | None = None,
    ) -> list[float] | None:
        if not assets or self._bundle is None or self.mode == "off":
            return None
        store = self._bundle["store"]
        if "asset_is_table_geom__roots" not in store:
            return None
        import numpy as np

        vl = vlayout if vlayout is not None else self.get_page_vector_layout(page)
        xg = np.vstack([extract_table_asset_geom_features(a, page_blocks, vl) for a in assets]).astype(np.float32)
        feat_chw = self._get_page_feature_map(page)
        if feat_chw is not None and "asset_is_table_vis__roots" in store:
            fpw, fph = infer_page_dims(page_blocks or assets)
            boxes = [norm_box(a, fpw, fph) for a in assets]
            vecs = _numpy_roi_align_mean(feat_chw, boxes)
            pca_proj = (vecs - store["asset_is_table__pca_mean"]) @ store["asset_is_table__pca_components"].T
            return [float(p) for p in _numpy_lgbm_predict_proba("asset_is_table_vis", store, np.hstack([xg, pca_proj]))]
        return [float(p) for p in _numpy_lgbm_predict_proba("asset_is_table_geom", store, xg)]

    def arbitrate_roles(
        self,
        structured_blocks: list[dict[str, Any]],
        *,
        uncaged: bool = True,
        candidate_only: bool = False,
    ) -> list[dict[str, Any]]:
        """Seam 1: Pass 1A deterministic guardrails + uncaged ML-First role arbitration."""
        if self._bundle is None or self.mode == "off" or not structured_blocks:
            return []
        import numpy as np

        store = self._bundle["store"]
        vocab_index = self._bundle["vocab_index"]
        if self._blueprint is None or self._blueprint_block_count != len(structured_blocks):
            bp = self.prepare_document(structured_blocks)
        else:
            bp = self._blueprint

        decisions: list[dict[str, Any]] = []
        locked_keys: set[tuple[int, str]] = set()

        def _emit(
            b: dict[str, Any],
            old_role: str,
            new_role: str,
            conf: float,
            reason: str,
            *,
            render_default: bool = True,
            index_default: bool = True,
            lock: bool = True,
        ) -> None:
            pg_k = (int(b.get("page") or 1), str(b.get("block_id") or ""))
            if lock:
                locked_keys.add(pg_k)
            ev = {
                "seam": "seam1_role",
                "page": b.get("page"),
                "block_id": b.get("block_id"),
                "old_role": old_role,
                "new_role": new_role,
                "confidence": round(conf, 4),
                "reason": reason,
                "applied": self.mode == "hybrid",
                "candidate_only": candidate_only,
            }
            decisions.append(ev)
            self._shadow_events.append(ev)
            if self.mode == "hybrid":
                if candidate_only:
                    b["role_candidate"] = new_role
                    b["role_source"] = "ocr_arbiter_hybrid_candidate"
                    b["role_confidence"] = round(conf, 4)
                else:
                    b["role"] = new_role
                    b["role_source"] = "ocr_arbiter_hybrid"
                    b["role_confidence"] = round(conf, 4)
                    b["render_default"] = render_default
                    b["index_default"] = index_default

        page_dims_cache: dict[int, tuple[float, float]] = {}
        has_cover_p1 = bp.has_cover_p1 or detect_cover_page_one(structured_blocks)
        spurious_abs_min_pg = 4 if has_cover_p1 else 3

        # ── Pass 1A: Deterministic Guardrails & PDF Native Style/TOC Authority ──
        for b in structured_blocks:
            old_role = str(b.get("role") or "")
            pg = int(b.get("page") or 1)
            bid = str(b.get("block_id") or "")
            key = (pg, bid)
            rl_low = str(b.get("raw_label") or "").lower()

            if key in bp.non_figure_icon_keys and not b.get("_object_owner_id"):
                _emit(b, old_role, "noise", 0.96, "blueprint_non_figure_icon", render_default=False, index_default=False)
                continue

            if key in bp.watermark_keys and not b.get("_object_owner_id"):
                _emit(b, old_role, "watermark", 0.96, "blueprint_rotated_margin_watermark", render_default=False, index_default=False)
                continue

            if b.get("_object_owner_id") or old_role in _LOCKED_ASSET_ROLES or rl_low in ("image", "figure", "chart", "table"):
                locked_keys.add(key)
                continue

            macro_zone = bp.macro_zone_for(b)
            prev_cont = bp.split_continuation_prev.get(key)
            if prev_cont is not None and self.mode == "hybrid":
                b["_continues_prev_paragraph"] = [prev_cont[0], prev_cont[1]]

            if key in bp.repeating_chrome_keys and old_role in (
                "unknown_structural",
                "body_paragraph",
                "footnote",
                "figure_caption",
                "figure_caption_candidate",
                "table_caption",
                "table_caption_candidate",
            ):
                txt_c = str(b.get("text") or b.get("block_content") or "").strip()
                if RE_FIG_CAP.match(txt_c) or RE_TBL_CAP.match(txt_c):
                    can_demote = False
                elif old_role in (
                    "figure_caption",
                    "figure_caption_candidate",
                    "table_caption",
                    "table_caption_candidate",
                ) or (old_role == "body_paragraph" and rl_low not in ("header", "footer", "number", "aside_text")):
                    if pg not in page_dims_cache:
                        page_dims_cache[pg] = infer_page_dims([x for x in structured_blocks if int(x.get("page") or 1) == pg])
                    nb_c = norm_box(b, *page_dims_cache[pg])
                    can_demote = (0.13 >= nb_c[3]) or (nb_c[1] >= 0.87) or (0.12 >= nb_c[2]) or (nb_c[0] >= 0.88)
                else:
                    can_demote = True
                if can_demote:
                    _emit(b, old_role, "noise", 0.99, "blueprint_repeating_chrome", render_default=False, index_default=False)
                    continue

            if old_role == "unknown_structural":
                if rl_low in ("header_image", "footer_image"):
                    _emit(b, old_role, "noise", 0.95, "provider_chrome_image_noise", render_default=False, index_default=False)
                    continue
                if rl_low == "display_formula":
                    _emit(b, old_role, "display_formula", 0.95, "provider_display_formula_authority")
                    continue
                if rl_low == "formula_number":
                    _emit(b, old_role, "formula_number", 0.95, "provider_formula_number_authority", render_default=False, index_default=False)
                    continue
                if key in bp.formula_connector_keys:
                    _emit(b, old_role, "body_paragraph", 0.96, "blueprint_formula_connector")
                    continue
                if rl_low in ("text", "header", "footer", "number", "aside_text") and self._pdf_path is not None:
                    if pg not in page_dims_cache:
                        page_dims_cache[pg] = infer_page_dims([x for x in structured_blocks if int(x.get("page") or 1) == pg])
                    nb = norm_box(b, *page_dims_cache[pg])
                    if nb[3] <= 0.14 or nb[1] >= 0.86:
                        vlayout = self.get_page_vector_layout(pg)
                        if vlayout is not None and vlayout.header_rules:
                            above_hdr = any(nb[3] <= r.bbox.y0 + 0.005 for r in vlayout.header_rules if r.bbox.y0 <= 0.15)
                            below_ftr = any(nb[1] >= r.bbox.y0 - 0.005 for r in vlayout.header_rules if r.bbox.y0 >= 0.85)
                            if above_hdr or below_ftr:
                                _emit(b, old_role, "noise", 0.97, "blueprint_vector_chrome_rule", render_default=False, index_default=False)
                                continue

            txt = str(b.get("text") or "").strip()
            if not txt:
                locked_keys.add(key)
                continue
            lower = txt.lower()
            st = extract_pdf_style(b)

            # Lock deterministic page-1 article-type labels, cover markers, and editorial-history metadata
            if old_role == "frontmatter_noise" and pg == 1 and (
                _RE_PAGE1_ARTICLE_TYPE.match(txt)
                or "pre-proof" in lower
                or "preproof" in lower
                or lower.startswith(("article history:", "contents lists available at", "journal homepage:"))
                or bool(
                    re.match(
                        r"^received\s+(?:\d{1,2}\s+)?[a-z]+\s+\d{4}\b.{0,120}\b(?:revised|accepted|published|available\s+online)\b",
                        lower,
                        re.S,
                    )
                )
            ):
                locked_keys.add(key)
                continue

            # Lock deterministic formal captions (e.g. "Figure 1. ..." / "Table 2: ...")
            if (
                old_role in ("figure_caption", "table_caption")
                and _RE_FORMAL_CAP_DELIM.match(txt)
                and not RE_BODY_VERB_AFTER_FIG.match(txt)
            ):
                locked_keys.add(key)
                continue

            toc_role = bp.toc_heading_level_by_key.get(key)
            if toc_role is not None and not _RE_NON_HEADING_GUARD.search(txt):
                if RE_H3_NUM.match(txt):
                    resolved_toc_role = "sub_subsection_heading"
                elif RE_H2_NUM.match(txt):
                    resolved_toc_role = "subsection_heading"
                elif RE_H1_NUM.match(txt) or RE_TOP_LEVEL_ANCHOR.match(txt):
                    resolved_toc_role = "section_heading"
                elif bp.toc_is_flat:
                    resolved_toc_role = infer_authoritative_heading_level(txt, st, bp, str(b.get("seed_role") or ""))
                else:
                    resolved_toc_role = toc_role

                if old_role in ("unknown_structural", "body_paragraph"):
                    if old_role == "body_paragraph":
                        has_num = bool(RE_H1_NUM.match(txt) or RE_H2_NUM.match(txt) or RE_H3_NUM.match(txt) or RE_TOP_LEVEL_ANCHOR.match(txt))
                        style_contradicts = bool(
                            rl_low == "text"
                            and not has_num
                            and bp.has_body_style
                            and st["has_style"]
                            and bp.matches_body_style(b)
                        )
                        if style_contradicts or (len(txt) > 105 and not has_num and rl_low != "paragraph_title"):
                            continue
                    _emit(b, old_role, resolved_toc_role, 0.98, "pdf_toc_heading_rescue")
                    continue
                if old_role in ("section_heading", "subsection_heading", "sub_subsection_heading"):
                    if not bp.toc_is_flat and resolved_toc_role != old_role:
                        _emit(b, old_role, resolved_toc_role, 0.97, "pdf_toc_hierarchy_calibration")
                    else:
                        locked_keys.add(key)
                    continue

            if old_role == "unknown_structural" and RE_TOP_LEVEL_ANCHOR.match(txt) and len(txt) <= 80:
                _emit(b, old_role, "section_heading", 0.97, "blueprint_standard_section_anchor")
                continue

            if (
                old_role in ("unknown_structural", "body_paragraph")
                and macro_zone != "REFERENCES"
                and _RE_NON_IMRAD_HEAD.match(txt)
                and not txt.endswith(".")
                and not (bp.is_before_first_body_section(b) and _RE_CALLOUT_HEAD_BYPASS.match(txt))
            ):
                _emit(b, old_role, infer_authoritative_heading_level(txt, st, bp, str(b.get("seed_role") or "")), 0.95, "viterbi_non_imrad_heading_rescue")
                continue

            if old_role == "abstract_heading" and pg >= spurious_abs_min_pg and macro_zone in ("BODY", "REFERENCES"):
                _emit(b, old_role, "section_heading" if len(txt) <= 40 else "body_paragraph", 0.94, "viterbi_spurious_abstract_guard")
                continue

            if old_role == "abstract_body" and pg >= spurious_abs_min_pg and macro_zone in ("BODY", "REFERENCES"):
                _emit(b, old_role, "body_paragraph", 0.95, "viterbi_spurious_abstract_body_guard")
                continue

            if pg <= (spurious_abs_min_pg - 1) and len(txt) <= 24:
                if re.sub(r"\s+", "", lower) == "abstract" and old_role in (
                    "body_paragraph", "section_heading", "subsection_heading", "unknown_structural", "abstract_heading"
                ):
                    if old_role != "abstract_heading":
                        _emit(b, old_role, "abstract_heading", 0.99, "pdf_spaced_abstract_fix")
                    else:
                        locked_keys.add(key)
                    continue
                if lower == "article info" and old_role in (
                    "body_paragraph", "section_heading", "subsection_heading", "unknown_structural"
                ):
                    _emit(b, old_role, "frontmatter_heading", 0.99, "pdf_article_info_heading", render_default=False, index_default=False)
                    continue

            if old_role in ("figure_caption", "figure_caption_candidate") and bp.is_body_prose_masquerading_as_caption(b):
                _emit(b, old_role, "body_paragraph", 0.95, "blueprint_body_style_caption_demote")
                continue

            if (
                old_role == "body_paragraph"
                and 4 <= len(txt) <= 115
                and not txt.endswith(".")
                and not _RE_NON_HEADING_GUARD.search(txt)
                and (RE_H2_NUM.match(txt) or RE_H3_NUM.match(txt) or _RE_ROMAN_HEAD.match(txt))
                and st["has_style"]
                and bp.has_body_style
                and bp.body_font_size
            ):
                fs_ratio = (
                    st["rel_override"]
                    if st["rel_override"] is not None
                    else (st["font_size"] / bp.body_font_size if st["font_size"] is not None else 1.0)
                )
                matches_tier = (st["font_size_bucket"], st["font_family"]) in bp.tier_by_sig
                stands_out = (
                    fs_ratio >= 1.05
                    or (st["is_bold"] and not bp.body_is_bold)
                    or (st["is_italic"] and not bp.body_is_italic)
                    or (bool(st["font_family"]) and st["font_family"] != bp.body_font_family)
                )
                if matches_tier or stands_out:
                    _emit(b, old_role, infer_authoritative_heading_level(txt, st, bp, str(b.get("seed_role") or "")), 0.96, "pdf_style_numbered_heading_rescue")
                    continue

            # Lock existing numbered or standard-anchor headings so ML never demotes explicit structure
            if old_role in ("section_heading", "subsection_heading", "sub_subsection_heading"):
                if RE_H1_NUM.match(txt) or RE_H2_NUM.match(txt) or RE_H3_NUM.match(txt) or _RE_ROMAN_HEAD.match(txt) or RE_TOP_LEVEL_ANCHOR.match(txt):
                    locked_keys.add(key)
                if old_role == "sub_subsection_heading" and not RE_H3_NUM.match(txt):
                    fs_ratio = 1.0
                    if st["has_style"] and bp.has_body_style and bp.body_font_size:
                        fs_ratio = (
                            st["rel_override"]
                            if st["rel_override"] is not None
                            else (st["font_size"] / bp.body_font_size if st["font_size"] is not None else 1.0)
                        )
                    if fs_ratio >= 1.25 or RE_TOP_LEVEL_ANCHOR.match(txt) or RE_H1_NUM.match(txt):
                        _emit(b, old_role, "section_heading", 0.95, "pdf_style_hierarchy_calibration")
                        continue
                    if RE_H2_NUM.match(txt):
                        _emit(b, old_role, "subsection_heading", 0.95, "pdf_style_hierarchy_calibration")
                        continue

        # ── Pass 1B: Uncaged Blueprint-Aware Seam 1 MLP + Style-Cluster Posterior Pooling ──
        candidate_indices: list[int] = []
        for idx, b in enumerate(structured_blocks):
            role = str(b.get("role") or "")
            txt = str(b.get("text") or "").strip()
            if not txt:
                continue
            pg = int(b.get("page") or 1)
            bid = str(b.get("block_id") or "")
            if (pg, bid) in locked_keys:
                continue
            rl_low = str(b.get("raw_label") or "").lower()
            if uncaged:
                # Uncaged ML-First: arbitrate ALL non-locked text blocks across roles!
                if role not in _LOCKED_ASSET_ROLES:
                    candidate_indices.append(idx)
            else:
                if role == "unknown_structural":
                    candidate_indices.append(idx)
                elif role in ("figure_caption", "table_caption", "figure_caption_candidate", "table_caption_candidate") and RE_BODY_VERB_AFTER_FIG.match(txt):
                    candidate_indices.append(idx)
                elif role == "reference_item" and (rl_low not in ("reference", "reference_content") or bp.macro_zone_for(b) != "REFERENCES"):
                    candidate_indices.append(idx)
                elif role in ("body_paragraph", "backmatter_body") and rl_low == "reference_content" and bp.macro_zone_for(b) == "REFERENCES":
                    candidate_indices.append(idx)

        def _run_meta_callout_pass() -> None:
            # ── Pass 1C: Position-Independent Frontmatter Meta & Callout Container Arbitration ──
            if candidate_only or "seam1_meta_callout__w0" not in store or "seam1_mc_vocab_terms" not in store:
                return
            mc_roles_eligible = {
                "body_paragraph",
                "abstract_body",
                "backmatter_body",
                "unknown_structural",
                "frontmatter_noise",
                "footnote",
                "non_body_insert",
                "structured_insert",
                "callout_box",
            }
            mc_indices = [
                idx
                for idx, b in enumerate(structured_blocks)
                if (int(b.get("page") or 1), str(b.get("block_id") or "")) not in locked_keys
                and not b.get("_object_owner_id")
                and str(b.get("text") or "").strip()
                and (
                    str(b.get("role") or "") in mc_roles_eligible
                    or (
                        str(b.get("role") or "") in {"section_heading", "subsection_heading"}
                        and bp.is_before_first_body_section(b)
                        and not RE_H1_NUM.match(str(b.get("text") or ""))
                        and not RE_H2_NUM.match(str(b.get("text") or ""))
                        and not RE_TOP_LEVEL_ANCHOR.match(str(b.get("text") or ""))
                    )
                )
            ]
            if not mc_indices:
                return
            mc_vocab = {str(t): idx for idx, t in enumerate(store["seam1_mc_vocab_terms"].tolist())}
            X_mc_struct, mc_texts, _ = extract_meta_callout_features(structured_blocks, bp, mc_indices)
            expected_mc_struct = int(store["seam1_meta_callout__mean"].shape[0]) - int(
                store["seam1_mc_svd_components"].shape[0]
            )
            if expected_mc_struct > X_mc_struct.shape[1]:
                # v6 (93-dim) bundle: append 28-dim L2 vector/visual features.
                # Layouts are cached on the arbiter, so no extra PDF scans.
                _mc_pages = sorted({int(structured_blocks[i].get("page") or 1) for i in mc_indices})
                vlayouts_by_page = {pg: self.get_page_vector_layout(pg) for pg in _mc_pages}
                X_vec = extract_callout_vector_visual_features(
                    structured_blocks, bp, mc_indices, vlayouts_by_page=vlayouts_by_page
                )
                X_mc_struct = np.hstack([X_mc_struct, X_vec])
            if X_mc_struct.shape[1] > expected_mc_struct:
                X_mc_struct = X_mc_struct[:, :expected_mc_struct]
            elif expected_mc_struct > X_mc_struct.shape[1]:
                X_mc_struct = np.hstack(
                    [
                        X_mc_struct,
                        np.zeros(
                            (X_mc_struct.shape[0], expected_mc_struct - X_mc_struct.shape[1]),
                            dtype=np.float32,
                        ),
                    ]
                )
            X_mc_lex = _tfidf_svd_transform(
                mc_texts, mc_vocab, store["seam1_mc_idf"], store["seam1_mc_svd_components"]
            )
            mc_probs = _numpy_mlp_predict_proba(
                "seam1_meta_callout", store, np.hstack([X_mc_struct, X_mc_lex])
            )
            # v6 trained neighborhood stacker replaces ad-hoc pooling/smoothing below.
            _mc_stacker_applied = False
            if "seam1_mc_stack_coef" in store and "seam1_mc_stack_intercept" in store:
                _seq_ids_mc = [str(int(structured_blocks[i].get("page") or 1)) for i in mc_indices]
                _container_ids_mc: list[str] = []
                for _bi in mc_indices:
                    _b = structured_blocks[_bi]
                    _pg = str(int(_b.get("page") or 1))
                    _cbb = _b.get("_container_bbox")
                    if isinstance(_cbb, (list, tuple)) and len(_cbb) >= 4:
                        _container_ids_mc.append(f"{_pg}:{tuple(round(float(v), 1) for v in _cbb[:4])}")
                    else:
                        _container_ids_mc.append(_pg)
                mc_probs = apply_mc_neighborhood_stacker_numpy(
                    mc_probs,
                    _seq_ids_mc,
                    _container_ids_mc,
                    coef=store["seam1_mc_stack_coef"],
                    intercept=store["seam1_mc_stack_intercept"],
                    mean=store["seam1_mc_stack_mean"] if "seam1_mc_stack_mean" in store else None,
                    scale=store["seam1_mc_stack_scale"] if "seam1_mc_stack_scale" in store else None,
                )
                _mc_stacker_applied = True

            # Container-level pooling for shared VectorRect visual boxes
            vgroups: dict[tuple[int, tuple[float, ...]], list[int]] = defaultdict(list)
            for row_k, blk_idx in enumerate(mc_indices):
                b = structured_blocks[blk_idx]
                cbb = b.get("_container_bbox")
                if b.get("_in_visual_container") and isinstance(cbb, (list, tuple)) and len(cbb) >= 4:
                    pg = int(b.get("page") or 1)
                    vgroups[(pg, tuple(round(float(x), 1) for x in cbb[:4]))].append(row_k)
            for grp_rows in vgroups.values():
                if len(grp_rows) >= 2 and not _mc_stacker_applied:
                    mean_p = np.mean(mc_probs[grp_rows], axis=0)
                    for rk in grp_rows:
                        mc_probs[rk] = 0.60 * mc_probs[rk] + 0.40 * mean_p

            # 1D same-column contiguous sequence smoothing across adjacent candidate blocks
            body_cls_idx = META_CALLOUT_CLASSES.index("body_prose")
            head_cls_idx = META_CALLOUT_CLASSES.index("heading")
            _mc_pdims: dict[int, tuple[float, float]] = {}
            runs: list[list[int]] = []
            cur_run: list[int] = []
            for row_k, blk_idx in enumerate(mc_indices):
                b = structured_blocks[blk_idx]
                pg = int(b.get("page") or 1)
                if pg not in _mc_pdims:
                    _mc_pdims[pg] = infer_page_dims([x for x in structured_blocks if int(x.get("page") or 1) == pg])
                bb = norm_box(b, *_mc_pdims[pg])
                if not cur_run:
                    cur_run = [row_k]
                    continue
                prev_rk = cur_run[-1]
                prev_blk_idx = mc_indices[prev_rk]
                pb = structured_blocks[prev_blk_idx]
                if int(pb.get("page") or 1) != pg:
                    runs.append(cur_run)
                    cur_run = [row_k]
                    continue
                pbb = norm_box(pb, *_mc_pdims[pg])
                vgap = bb[1] - pbb[3]
                same_col = abs(bb[0] - pbb[0]) <= 0.08 or (
                    max(0.0, min(bb[2], pbb[2]) - max(bb[0], pbb[0])) / max(1e-6, min(bb[2] - bb[0], pbb[2] - pbb[0])) >= 0.50
                )
                crossed_anchor = any(
                    str(structured_blocks[mid].get("role") or "") == "abstract_heading"
                    or bool(RE_H1_NUM.match(str(structured_blocks[mid].get("text") or "")))
                    or bool(RE_H2_NUM.match(str(structured_blocks[mid].get("text") or "")))
                    or bool(RE_TOP_LEVEL_ANCHOR.match(str(structured_blocks[mid].get("text") or "")))
                    for mid in range(prev_blk_idx + 1, blk_idx)
                    if int(structured_blocks[mid].get("page") or 1) == pg
                )
                if same_col and (-0.01 <= vgap <= 0.055) and not crossed_anchor:
                    cur_run.append(row_k)
                else:
                    runs.append(cur_run)
                    cur_run = [row_k]
            if cur_run:
                runs.append(cur_run)

            smoothed_rows: dict[int, Any] = {}
            for run in runs:
                if 2 > len(run) or _mc_stacker_applied:
                    continue
                L = len(run)
                for pos, rk in enumerate(run):
                    raw_p = mc_probs[rk]
                    top_c = int(np.argmax(raw_p))
                    if top_c in (body_cls_idx, head_cls_idx) and float(raw_p[top_c]) >= 0.85:
                        continue
                    prev_p = mc_probs[run[max(0, pos - 1)]]
                    next_p = mc_probs[run[min(L - 1, pos + 1)]]
                    mix = 0.72 * raw_p + 0.14 * prev_p + 0.14 * next_p
                    s_sum = float(np.sum(mix))
                    if s_sum > 0.0:
                        smoothed_rows[rk] = mix / s_sum
            for rk, mix in smoothed_rows.items():
                mc_probs[rk] = mix

            for row_k, blk_idx in enumerate(mc_indices):
                b = structured_blocks[blk_idx]
                old_role = str(b.get("role") or "")
                txt = mc_texts[row_k]
                p_vec = mc_probs[row_k]
                pred_id = int(np.argmax(p_vec))
                pred_mc = META_CALLOUT_CLASSES[pred_id]
                conf = float(p_vec[pred_id])
                if pred_mc == "heading":
                    # Heading rescue: the 5-class head's `heading` class is strong
                    # (OOF F1 ~0.94) but unnumbered headings left as body_paragraph
                    # by Pass 1B were discarded. Rescue only on confident,
                    # physically standout (vs body median) short title text.
                    zone_h = bp.macro_zone_for(b)
                    pg_h = int(b.get("page") or 1)
                    key_h = (pg_h, str(b.get("block_id") or ""))
                    st_h = extract_pdf_style(b)
                    eff_fs_h = st_h["font_size"]
                    if eff_fs_h is None and st_h["rel_override"] is not None and bp.body_font_size:
                        eff_fs_h = float(st_h["rel_override"]) * float(bp.body_font_size)
                    gap_above_h = gap_below_h = 0.02
                    dims_h = _mc_pdims.get(pg_h)
                    if dims_h is not None:
                        hx0, hy0, hx1, hy1 = norm_box(b, *dims_h)
                        if blk_idx > 0 and int(structured_blocks[blk_idx - 1].get("page") or 1) == pg_h:
                            gap_above_h = hy0 - norm_box(structured_blocks[blk_idx - 1], *dims_h)[3]
                        if blk_idx + 1 < len(structured_blocks) and int(
                            structured_blocks[blk_idx + 1].get("page") or 1
                        ) == pg_h:
                            gap_below_h = norm_box(structured_blocks[blk_idx + 1], *dims_h)[1] - hy1
                    words_h = re.findall(r"[A-Za-z]+", txt)
                    cased_h = [ch for ch in txt if ch.isalpha()]
                    is_caps_h = len(cased_h) >= 2 and all(ch.isupper() for ch in cased_h)
                    is_title_h = bool(words_h) and len(words_h) <= 8 and all(wd[0].isupper() for wd in words_h)
                    caps_title_h = (is_caps_h or is_title_h) and (gap_above_h >= 0.012 or gap_below_h >= 0.012)
                    standout_h = bool(
                        (st_h["is_bold"] and not bp.body_is_bold)
                        or (
                            eff_fs_h is not None
                            and bp.body_font_size is not None
                            and eff_fs_h >= bp.body_font_size + 0.5
                        )
                        or caps_title_h
                    )
                    is_cap_ref_stat_h = bool(
                        RE_FIG_CAP.match(txt)
                        or RE_TBL_CAP.match(txt)
                        or _RE_FORMAL_CAP_DELIM.match(txt)
                        or _RE_BIB.search(txt)
                        or re.search(
                            r"\b(?:p\s*[<=>]|95%\s*CI|confidence\s+interval|odds\s+ratio|hazard\s+ratio)\b",
                            txt,
                            re.I,
                        )
                    )
                    if (
                        conf >= 0.86
                        and old_role == "body_paragraph"
                        and zone_h in ("BODY", "ABSTRACT")
                        and not bp.is_before_first_body_section(b)
                        and 3 <= len(txt) <= 100
                        and not txt.endswith((".", "。", ",", ";"))
                        and not is_cap_ref_stat_h
                        and str(b.get("raw_label") or "").lower()
                        not in ("figure_title", "table_title", "caption", "reference", "reference_content")
                        and not b.get("_in_visual_container")
                        and key_h not in bp.split_continuation_prev
                        and standout_h
                    ):
                        lvl_h = infer_authoritative_heading_level(
                            txt, st_h, bp, str(b.get("seed_role") or "")
                        )
                        if lvl_h == "sub_subsection_heading":
                            lvl_h = "subsection_heading"
                        _emit(
                            b,
                            old_role,
                            lvl_h,
                            conf,
                            "arbiter_seam1_mc_heading_rescue",
                            render_default=True,
                            index_default=True,
                            lock=False,
                        )
                    continue
                if pred_mc not in ("meta_structured", "meta_noise", "callout_box"):
                    continue

                zone_b = bp.macro_zone_for(b)
                rl_mc = str(b.get("raw_label") or "").lower()
                strong_meta_signal = bool(
                    "@" in txt
                    or _RE_MC_DOI_URL.search(txt)
                    or _RE_MC_COPYRIGHT.search(txt)
                    or _RE_MC_DATES.search(txt)
                    or _RE_MC_KEYWORDS.match(txt)
                )
                # Protect figure/table footnotes & vision_footnotes in BODY/REFERENCES from frontmatter hijack
                if rl_mc in ("footnote", "vision_footnote") and not bp.is_before_first_body_section(b) and not strong_meta_signal:
                    continue
                # Keep tail backmatter prose/headings as normal backmatter (not frontmatter metadata)
                if zone_b == "BACKMATTER" and pred_mc in ("meta_structured", "meta_noise") and not (
                    _RE_MC_COPYRIGHT.search(txt) or _RE_MC_DOI_URL.search(txt)
                ):
                    continue
                # Hard bidirectional guard against swallowing true body prose
                if old_role in ("body_paragraph", "abstract_body", "backmatter_body"):
                    if (
                        bp.matches_body_style(b)
                        and not b.get("_in_visual_container")
                        and len(txt) >= 130
                        and txt.endswith((".", "!", "?", "。"))
                        and not bp.is_before_first_body_section(b)
                        and not strong_meta_signal
                    ):
                        continue
                    if old_role == "abstract_body" and zone_b == "ABSTRACT" and not strong_meta_signal and pred_mc != "callout_box":
                        continue

                cjk_chars = sum(1 for ch in txt if "\u4e00" <= ch <= "\u9fff")
                is_narrative_body_prose = (
                    old_role in ("body_paragraph", "abstract_body", "backmatter_body")
                    and zone_b == "BODY"
                    and (len(txt) >= 100 or cjk_chars >= 35)
                    and not strong_meta_signal
                    and not _is_author_list_cue(txt)
                    and not _RE_MC_AFFIL.search(txt)
                )
                has_explicit_callout_cue = bool(_RE_MC_CALLOUT_EXPLICIT_CUE.search(txt))

                key_b = (int(b.get("page") or 1), str(b.get("block_id") or ""))
                if key_b in bp.split_continuation_prev and not strong_meta_signal:
                    continue

                target_role: str | None = None
                reason = ""
                if (
                    pred_mc in ("meta_structured", "meta_noise")
                    and conf >= 0.72
                    and old_role in ("section_heading", "subsection_heading", "frontmatter_noise")
                    and rl_mc == "paragraph_title"
                    and len(txt) <= 32
                    and not strong_meta_signal
                    and not _is_author_list_cue(txt)
                    and not re.search(r"\b(?:19|20)\d{2}\b", txt)
                ):
                    target_role = "frontmatter_heading"
                    reason = "arbiter_seam1_frontmatter_heading"
                elif pred_mc == "meta_structured" and (
                    conf >= 0.72 or (bp.is_before_first_body_section(b) and conf >= 0.65)
                ):
                    cand_role = _resolve_structured_meta_role(txt)
                    if cand_role == "frontmatter_support" and (
                        is_narrative_body_prose or old_role in ("section_heading", "subsection_heading")
                    ):
                        continue
                    target_role = cand_role
                    reason = f"arbiter_seam1_meta_structured:{target_role}"
                elif pred_mc == "meta_noise" and conf >= 0.80:
                    if is_narrative_body_prose:
                        continue
                    target_role = "frontmatter_noise"
                    reason = "arbiter_seam1_meta_noise"
                elif pred_mc == "callout_box" and (
                    conf >= 0.72
                    or (
                        conf >= 0.60
                        and (b.get("_in_visual_container") or b.get("_container_of") or has_explicit_callout_cue)
                    )
                ):
                    if (
                        zone_b == "BODY"
                        and not bp.is_before_first_body_section(b)
                        and not b.get("_in_visual_container")
                        and not b.get("_container_of")
                        and not has_explicit_callout_cue
                    ):
                        continue
                    if (
                        old_role == "abstract_body"
                        and zone_b == "ABSTRACT"
                        and not (
                            _RE_BULLET_START.match(txt)
                            or txt.endswith(("?", "？"))
                            or b.get("_in_visual_container")
                            or conf >= 0.88
                        )
                    ):
                        continue
                    if not (
                        RE_H1_NUM.match(txt)
                        or RE_H2_NUM.match(txt)
                        or RE_TOP_LEVEL_ANCHOR.match(txt)
                    ):
                        target_role = "callout_box"
                        reason = "arbiter_seam1_callout_box"

                if target_role and target_role != old_role:
                    is_non_render = target_role in ("noise", "page_header", "page_footer", "frontmatter_noise", "frontmatter_heading")
                    _emit(
                        b,
                        old_role,
                        target_role,
                        conf,
                        reason,
                        render_default=not is_non_render and target_role != "structured_insert",
                        index_default=target_role not in ("noise", "frontmatter_noise", "frontmatter_heading", "structured_insert"),
                        lock=False,
                    )

        if not candidate_indices:
            _run_meta_callout_pass()
            return decisions

        X_struct, cand_texts, cand_styles = extract_seam1_block_features(structured_blocks, bp, candidate_indices)
        expected_dim = int(store["seam1_role__mean"].shape[0]) - int(store["seam1_svd_components"].shape[0])
        if X_struct.shape[1] > expected_dim:
            X_struct = X_struct[:, :expected_dim]
        X_lex = _tfidf_svd_transform(cand_texts, vocab_index, store["seam1_idf"], store["seam1_svd_components"])
        probs = _numpy_mlp_predict_proba("seam1_role", store, np.hstack([X_struct, X_lex]))

        ref_cls_idx = _ROLE_CLASSES.index("reference")
        for row_k, blk_idx in enumerate(candidate_indices):
            b = structured_blocks[blk_idx]
            old_role = str(b.get("role") or "")
            txt = cand_texts[row_k]
            p_vec = probs[row_k].copy()

            key_b = (int(b.get("page") or 1), str(b.get("block_id") or ""))
            cid = bp.cluster_by_key.get(key_b)
            if cid is not None and bp.cluster_page_spread.get(cid, 0) >= 2:
                prior_info = bp.cluster_role_priors.get(cid)
                if prior_info is not None and prior_info[0] >= 4 and max(prior_info[1]) >= 0.75:
                    p_vec = 0.75 * p_vec + 0.25 * np.asarray(prior_info[1], dtype=np.float32)

            pred_id = int(np.argmax(p_vec))
            pred_cls = _ROLE_CLASSES[pred_id]
            conf = float(p_vec[pred_id])
            p_ref = float(p_vec[ref_cls_idx])
            rl_low = str(b.get("raw_label") or "").lower()
            macro_zone_b = bp.macro_zone_for(b)

            new_role: str | None = None
            reason = ""
            eff_conf = conf

            if old_role in ("body_paragraph", "abstract_body", "backmatter_body"):
                if rl_low == "reference_content" and macro_zone_b == "REFERENCES" and p_ref >= 0.35 and pred_cls in ("reference", "body"):
                    new_role = "reference_item"
                    reason = "arbiter_viterbi_reference_rescue"
                    eff_conf = p_ref
                elif uncaged:
                    if pred_cls == "reference" and macro_zone_b == "REFERENCES" and conf >= 0.90:
                        new_role = "reference_item"
                        reason = "arbiter_uncaged_body_to_reference"
                    elif (
                        old_role == "body_paragraph"
                        and pred_cls == "other"
                        and conf >= 0.90
                        and (macro_zone_b == "FRONTMATTER" or (has_cover_p1 and int(b.get("page") or 1) == 1))
                        and key_b not in bp.split_continuation_prev
                        and not RE_FIG_CAP.match(txt)
                        and not RE_TBL_CAP.match(txt)
                        and not RE_H1_NUM.match(txt)
                        and not RE_H2_NUM.match(txt)
                        and not RE_H3_NUM.match(txt)
                        and not RE_TOP_LEVEL_ANCHOR.match(txt)
                    ):
                        new_role = "frontmatter_noise"
                        reason = "arbiter_uncaged_frontmatter_boilerplate"
                    elif (
                        pred_cls == "heading"
                        and conf >= 0.92
                        and 4 <= len(txt) <= 115
                        and not txt.endswith(".")
                        and key_b not in bp.split_continuation_prev
                        and not _RE_NON_HEADING_GUARD.search(txt)
                    ):
                        new_role = infer_authoritative_heading_level(txt, cand_styles[row_k], bp, str(b.get("seed_role") or ""))
                        reason = "arbiter_uncaged_body_to_heading"
            elif old_role == "reference_item":
                non_ref_ok = (conf >= 0.88 and p_ref < 0.12) or (uncaged and macro_zone_b != "REFERENCES" and conf >= 0.80)
                if non_ref_ok:
                    if pred_cls == "body":
                        new_role = "body_paragraph"
                        reason = "arbiter_false_reference_to_body"
                    elif pred_cls == "heading" and uncaged and len(txt) <= 120 and not _RE_NON_HEADING_GUARD.search(txt):
                        new_role = infer_authoritative_heading_level(txt, cand_styles[row_k], bp, str(b.get("seed_role") or ""))
                        reason = "arbiter_false_reference_to_heading"
                    elif pred_cls in ("figure_caption", "table_caption"):
                        new_role = pred_cls
                        reason = "arbiter_false_reference_to_caption"
                    elif pred_cls == "other" and str(b.get("seed_role") or "") in ("noise", "page_header", "page_footer", "frontmatter_noise"):
                        new_role = str(b.get("seed_role"))
                        reason = "arbiter_false_reference_to_noise"
            elif old_role == "unknown_structural":
                if pred_cls == "reference" and (conf >= 0.88 or (rl_low == "reference_content" and macro_zone_b == "REFERENCES" and p_ref >= 0.50)):
                    new_role = "reference_item"
                    reason = "arbiter_unknown_reference_rescue"
                    eff_conf = max(conf, p_ref)
                elif conf >= 0.88:
                    if (
                        pred_cls == "heading"
                        and len(txt) <= 120
                        and key_b not in bp.split_continuation_prev
                        and not (macro_zone_b == "REFERENCES" and not RE_H1_NUM.match(txt) and not RE_TOP_LEVEL_ANCHOR.match(txt))
                        and not _RE_NON_HEADING_GUARD.search(txt)
                        and not (len(txt) > 45 and txt.endswith(":"))
                    ):
                        new_role = infer_authoritative_heading_level(txt, cand_styles[row_k], bp, str(b.get("seed_role") or ""))
                        reason = "arbiter_unknown_heading_rescue"
                    elif pred_cls == "body" and len(txt) >= 60 and not _RE_NON_HEADING_GUARD.search(txt):
                        new_role = "body_paragraph"
                        reason = "arbiter_unknown_body_rescue"
                    elif pred_cls in ("figure_caption", "table_caption") and conf >= 0.90 and not RE_BODY_VERB_AFTER_FIG.match(txt):
                        new_role = pred_cls
                        reason = "arbiter_unknown_caption_rescue"
            elif old_role in ("figure_caption", "table_caption", "figure_caption_candidate", "table_caption_candidate"):
                if conf >= 0.88 and pred_cls == "body" and not b.get("_object_owner_id") and (
                    RE_BODY_VERB_AFTER_FIG.match(txt) or (not RE_FIG_CAP.match(txt) and not RE_TBL_CAP.match(txt))
                ):
                    new_role = "body_paragraph"
                    reason = "arbiter_false_caption_veto"
            elif uncaged and old_role in (
                "frontmatter_noise",
                "footnote",
                "authors",
                "structured_insert",
                "non_body_insert",
                "structured_insert_candidate",
                "backmatter_heading_candidate",
            ):
                if pred_cls == "heading" and conf >= 0.85 and len(txt) <= 120 and not _RE_NON_HEADING_GUARD.search(txt):
                    new_role = infer_authoritative_heading_level(txt, cand_styles[row_k], bp, str(b.get("seed_role") or ""))
                    reason = "arbiter_uncaged_rescue_heading"
                elif pred_cls == "body" and conf >= 0.85 and len(txt) >= 30 and not _RE_NON_HEADING_GUARD.search(txt):
                    new_role = "body_paragraph"
                    reason = "arbiter_uncaged_rescue_body"
                elif pred_cls == "reference" and macro_zone_b == "REFERENCES" and conf >= 0.88:
                    new_role = "reference_item"
                    reason = "arbiter_uncaged_rescue_reference"
            elif uncaged and old_role in ("section_heading", "subsection_heading", "sub_subsection_heading"):
                if pred_cls == "body" and conf >= 0.92 and (len(txt) > 90 or txt.endswith(".")):
                    new_role = "body_paragraph"
                    reason = "arbiter_uncaged_overheading_to_body"

            if new_role and new_role != old_role:
                is_non_render = new_role in ("noise", "page_header", "page_footer", "frontmatter_noise")
                _emit(
                    b,
                    old_role,
                    new_role,
                    eff_conf,
                    reason,
                    render_default=not is_non_render,
                    index_default=new_role not in ("noise", "frontmatter_noise"),
                    lock=False,
                )

        _run_meta_callout_pass()
        return decisions

    def arbitrate_ambiguous_roles(self, structured_blocks: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return self.arbitrate_roles(structured_blocks, uncaged=True, candidate_only=False)

    def record_shadow_event(self, event: dict[str, Any]) -> None:
        self._shadow_events.append(event)

    def drain_shadow_events(self) -> list[dict[str, Any]]:
        ev = list(self._shadow_events)
        self._shadow_events.clear()
        return ev

    def close(self) -> None:
        self._feat_cache.clear()
        self._vector_cache.clear()
        self._blueprint = None
        self._blueprint_block_count = -1
        self._pdf_hints = None
        self._pdf_hints_loaded = False
        if self._pdf_doc is not None:
            try:
                self._pdf_doc.close()
            except Exception:
                pass
            self._pdf_doc = None


def resolve_arbiter_mode(explicit_mode: str | None = None) -> str:
    raw = (
        explicit_mode if explicit_mode is not None else os.environ.get("PAPERFORGE_OCR_ARBITER", "hybrid")
    ).strip().lower()
    if raw in ("0", "false", "no", "off", "disabled"):
        return "off"
    if raw in ("shadow", "audit", "log"):
        return "shadow"
    return "hybrid"


def create_ocr_arbiter(
    *,
    mode: str | None = None,
    pdf_path: Path | str | None = None,
    pdf_backend: PdfBackend | None = None,
    page_image_provider: Callable[[int], Any] | None = None,
    models_dir: Path | None = None,
    allow_onnx: bool = True,
) -> OCRArbiter:
    """Factory returning a ready-to-use Layer 2 OCRArbiter or NoOpArbiter."""
    resolved = resolve_arbiter_mode(mode)
    if resolved == "off":
        return NoOpArbiter()
    arb = HybridOCRArbiter(
        mode=resolved,
        pdf_path=pdf_path,
        pdf_backend=pdf_backend,
        page_image_provider=page_image_provider,
        models_dir=models_dir,
        allow_onnx=allow_onnx,
    )
    return NoOpArbiter() if arb.mode == "off" else arb
