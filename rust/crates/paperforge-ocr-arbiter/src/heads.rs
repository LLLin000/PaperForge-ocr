//! Exact numerical-parity ML heads for PaperForge-ocr Layer 2 Arbiter.
//!
//! Matches `src/paperforge_ocr/arbiter/hybrid.py` evaluation order:
//! - LightGBM: `f64` split threshold (`<=`), `f64` sum across trees, clip `[-30, 30]`, cast `f32`
//! - MLP: `f32` standardize (`scale == 0 -> 1`), ReLU hidden layers, stable softmax / sigmoid
//! - TF-IDF + SVD: `(?u)\b\w\w+\b` unigrams + bigrams, sublinear TF, `f32` L2 norm
//! - MC neighborhood stacker: `f32` concat `[own, prev, next, cont_mean]` -> `f64` linear + softmax
//! - RoIAlign(2x2): exact bilinear sampling matching `_numpy_roi_align_mean`

use std::collections::{BTreeMap, HashMap};
use std::path::Path;

use serde::Serialize;
use thiserror::Error;

use crate::npz::{NpzArchive, NpzError};

#[derive(Debug, Error)]
pub enum HeadError {
    #[error("NPZ error: {0}")]
    Npz(#[from] NpzError),
    #[error("invalid head `{head}`: {detail}")]
    InvalidHead { head: String, detail: String },
    #[error("unknown head `{0}`")]
    UnknownHead(String),
    #[error("input dimension mismatch for `{head}`: expected {expected}, got {actual}")]
    InputDimMismatch {
        head: String,
        expected: usize,
        actual: usize,
    },
    #[error("node index out of bounds in LGBM head `{head}`: {detail}")]
    IndexOutOfBounds { head: String, detail: String },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum HeadKind {
    LgbmBinary,
    MlpClassifier,
    McStacker,
}

#[derive(Debug, Clone, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum HeadOutput {
    /// Binary probabilities `[n_rows]` in `f32`.
    Binary { probs: Vec<f32> },
    /// Multiclass probabilities `[n_rows][n_classes]` in `f32`.
    Multiclass { probs: Vec<Vec<f32>> },
    /// Stacker probabilities `[n_rows][n_classes]` in `f64`.
    Stacker { probs: Vec<Vec<f64>> },
}

/// Flattened LightGBM binary tree ensemble matching `_numpy_lgbm_predict_proba`.
#[derive(Debug, Clone)]
pub struct LgbmHead {
    pub name: String,
    pub roots: Vec<i32>,
    pub feat: Vec<i16>,
    pub thr: Vec<f64>,
    pub left: Vec<i32>,
    pub right: Vec<i32>,
    pub val: Vec<f64>,
    pub max_feat_idx: Option<usize>,
}

impl LgbmHead {
    pub fn from_npz(archive: &NpzArchive, prefix: &str) -> Result<Self, HeadError> {
        let roots = archive.require(&format!("{prefix}__roots"))?.to_i32_vec()?;
        let feat = archive.require(&format!("{prefix}__feat"))?.to_i16_vec()?;
        let thr = archive.require(&format!("{prefix}__thr"))?.to_f64_vec()?;
        let left = archive.require(&format!("{prefix}__left"))?.to_i32_vec()?;
        let right = archive.require(&format!("{prefix}__right"))?.to_i32_vec()?;
        let val = archive.require(&format!("{prefix}__val"))?.to_f64_vec()?;

        let n_nodes = feat.len();
        if thr.len() != n_nodes
            || left.len() != n_nodes
            || right.len() != n_nodes
            || val.len() != n_nodes
        {
            return Err(HeadError::InvalidHead {
                head: prefix.to_string(),
                detail: format!(
                    "node array lengths differ: feat={n_nodes} thr={} left={} right={} val={}",
                    thr.len(),
                    left.len(),
                    right.len(),
                    val.len()
                ),
            });
        }
        for (t, &r) in roots.iter().enumerate() {
            if r < 0 || (r as usize) >= n_nodes {
                return Err(HeadError::IndexOutOfBounds {
                    head: prefix.to_string(),
                    detail: format!("root[{t}]={r} out of range 0..{n_nodes}"),
                });
            }
        }
        let mut max_feat: Option<usize> = None;
        for (idx, &f) in feat.iter().enumerate() {
            if f >= 0 {
                let fu = f as usize;
                max_feat = Some(max_feat.map_or(fu, |m| m.max(fu)));
                let l = left[idx];
                let r = right[idx];
                if l < 0 || (l as usize) >= n_nodes || r < 0 || (r as usize) >= n_nodes {
                    return Err(HeadError::IndexOutOfBounds {
                        head: prefix.to_string(),
                        detail: format!("node {idx} child ({l}, {r}) out of range 0..{n_nodes}"),
                    });
                }
            }
        }
        Ok(Self {
            name: prefix.to_string(),
            roots,
            feat,
            thr,
            left,
            right,
            val,
            max_feat_idx: max_feat,
        })
    }

    pub fn n_trees(&self) -> usize {
        self.roots.len()
    }

    /// Predict binary probability for one feature vector (`f32` row, `f64` split compare).
    #[inline]
    pub fn predict_one_f32(&self, row: &[f32]) -> Result<f32, HeadError> {
        if let Some(mf) = self.max_feat_idx {
            if row.len() <= mf {
                return Err(HeadError::InputDimMismatch {
                    head: self.name.clone(),
                    expected: mf + 1,
                    actual: row.len(),
                });
            }
        }
        if self.roots.is_empty() {
            return Ok(0.5);
        }
        let mut raw = 0.0_f64;
        for &root in &self.roots {
            let mut cur = root as usize;
            loop {
                let f = self.feat[cur];
                if f < 0 {
                    break;
                }
                let x = row[f as usize] as f64;
                cur = if x <= self.thr[cur] {
                    self.left[cur] as usize
                } else {
                    self.right[cur] as usize
                };
            }
            raw += self.val[cur];
        }
        let clipped = raw.clamp(-30.0, 30.0);
        Ok((1.0_f64 / (1.0_f64 + (-clipped).exp())) as f32)
    }

    /// Predict binary probabilities for a batch of feature vectors (`f32` rows).
    pub fn predict_batch_f32(&self, rows: &[Vec<f32>]) -> Result<Vec<f32>, HeadError> {
        if rows.is_empty() {
            return Ok(Vec::new());
        }
        let mut out = Vec::with_capacity(rows.len());
        for row in rows {
            out.push(self.predict_one_f32(row)?);
        }
        Ok(out)
    }

    /// Predict binary probability for a contiguous `f64` slice (testing/exactness helper).
    pub fn predict_one_f64(&self, row: &[f64]) -> Result<f32, HeadError> {
        if let Some(mf) = self.max_feat_idx {
            if row.len() <= mf {
                return Err(HeadError::InputDimMismatch {
                    head: self.name.clone(),
                    expected: mf + 1,
                    actual: row.len(),
                });
            }
        }
        if self.roots.is_empty() {
            return Ok(0.5);
        }
        let mut raw = 0.0_f64;
        for &root in &self.roots {
            let mut cur = root as usize;
            loop {
                let f = self.feat[cur];
                if f < 0 {
                    break;
                }
                cur = if row[f as usize] <= self.thr[cur] {
                    self.left[cur] as usize
                } else {
                    self.right[cur] as usize
                };
            }
            raw += self.val[cur];
        }
        let clipped = raw.clamp(-30.0, 30.0);
        Ok((1.0_f64 / (1.0_f64 + (-clipped).exp())) as f32)
    }
}

/// Linear PCA projection `(x - mean) @ components.T` in `f32`.
#[derive(Debug, Clone)]
pub struct PcaProjection {
    pub name: String,
    pub mean: Vec<f32>,
    /// Row-major `[n_comp, in_dim]`.
    pub components: Vec<f32>,
    pub n_comp: usize,
    pub in_dim: usize,
}

impl PcaProjection {
    pub fn from_npz(archive: &NpzArchive, prefix: &str) -> Result<Self, HeadError> {
        let mean_arr = archive.require(&format!("{prefix}__pca_mean"))?;
        let comp_arr = archive.require(&format!("{prefix}__pca_components"))?;
        let mean = mean_arr.to_f32_vec()?;
        let components = comp_arr.to_f32_vec()?;
        let shape = comp_arr.shape();
        if shape.len() != 2 || shape[1] != mean.len() {
            return Err(HeadError::InvalidHead {
                head: prefix.to_string(),
                detail: format!(
                    "PCA shape mismatch: mean len={} components shape={shape:?}",
                    mean.len()
                ),
            });
        }
        Ok(Self {
            name: prefix.to_string(),
            mean,
            components,
            n_comp: shape[0],
            in_dim: shape[1],
        })
    }

    pub fn project(&self, x: &[f32]) -> Result<Vec<f32>, HeadError> {
        if x.len() != self.in_dim {
            return Err(HeadError::InputDimMismatch {
                head: self.name.clone(),
                expected: self.in_dim,
                actual: x.len(),
            });
        }
        let mut out = vec![0.0_f32; self.n_comp];
        for (k, out_k) in out.iter_mut().enumerate() {
            let row = &self.components[k * self.in_dim..(k + 1) * self.in_dim];
            let mut acc = 0.0_f32;
            for j in 0..self.in_dim {
                acc += (x[j] - self.mean[j]) * row[j];
            }
            *out_k = acc;
        }
        Ok(out)
    }
}

/// Dense linear layer with row-major weights `[in_dim, out_dim]` and bias `[out_dim]`.
#[derive(Debug, Clone)]
pub struct DenseLayer {
    pub in_dim: usize,
    pub out_dim: usize,
    pub weights: Vec<f32>,
    pub bias: Vec<f32>,
}

/// Standardized ReLU MLP matching `_numpy_mlp_predict_proba`.
#[derive(Debug, Clone)]
pub struct MlpHead {
    pub name: String,
    pub mean: Vec<f32>,
    pub scale: Vec<f32>,
    pub layers: Vec<DenseLayer>,
}

impl MlpHead {
    pub fn from_npz(archive: &NpzArchive, prefix: &str) -> Result<Self, HeadError> {
        let mean = archive.require(&format!("{prefix}__mean"))?.to_f32_vec()?;
        let scale = archive.require(&format!("{prefix}__scale"))?.to_f32_vec()?;
        if mean.len() != scale.len() {
            return Err(HeadError::InvalidHead {
                head: prefix.to_string(),
                detail: format!("mean len {} != scale len {}", mean.len(), scale.len()),
            });
        }
        let n_layers = archive
            .require(&format!("{prefix}__n_layers"))?
            .scalar_i32()?;
        if n_layers <= 0 {
            return Err(HeadError::InvalidHead {
                head: prefix.to_string(),
                detail: format!("n_layers must be > 0, got {n_layers}"),
            });
        }
        let mut layers = Vec::with_capacity(n_layers as usize);
        let mut expected_in = mean.len();
        for i in 0..(n_layers as usize) {
            let w_arr = archive.require(&format!("{prefix}__w{i}"))?;
            let b_arr = archive.require(&format!("{prefix}__b{i}"))?;
            let ws = w_arr.shape();
            if ws.len() != 2 || ws[0] != expected_in {
                return Err(HeadError::InvalidHead {
                    head: prefix.to_string(),
                    detail: format!("w{i} shape {ws:?} incompatible with input dim {expected_in}"),
                });
            }
            let bias = b_arr.to_f32_vec()?;
            if bias.len() != ws[1] {
                return Err(HeadError::InvalidHead {
                    head: prefix.to_string(),
                    detail: format!("b{i} len {} != w{i} out_dim {}", bias.len(), ws[1]),
                });
            }
            layers.push(DenseLayer {
                in_dim: ws[0],
                out_dim: ws[1],
                weights: w_arr.to_f32_vec()?,
                bias,
            });
            expected_in = ws[1];
        }
        Ok(Self {
            name: prefix.to_string(),
            mean,
            scale,
            layers,
        })
    }

    pub fn input_dim(&self) -> usize {
        self.mean.len()
    }

    pub fn num_classes(&self) -> usize {
        let last = self.layers.last().map(|l| l.out_dim).unwrap_or(0);
        if last == 1 {
            2
        } else {
            last
        }
    }

    pub fn predict_one(&self, x: &[f32]) -> Result<Vec<f32>, HeadError> {
        let in_dim = self.mean.len();
        if x.len() != in_dim {
            return Err(HeadError::InputDimMismatch {
                head: self.name.clone(),
                expected: in_dim,
                actual: x.len(),
            });
        }
        let mut h = Vec::with_capacity(in_dim);
        for (j, &xj) in x.iter().enumerate() {
            let s = if self.scale[j] == 0.0 {
                1.0
            } else {
                self.scale[j]
            };
            h.push((xj - self.mean[j]) / s);
        }
        let last_idx = self.layers.len() - 1;
        for (li, layer) in self.layers.iter().enumerate() {
            let mut next = layer.bias.clone();
            for (j, &hj) in h.iter().enumerate() {
                let w_row = &layer.weights[j * layer.out_dim..(j + 1) * layer.out_dim];
                for o in 0..layer.out_dim {
                    next[o] += hj * w_row[o];
                }
            }
            if li < last_idx {
                for v in &mut next {
                    if *v < 0.0 {
                        *v = 0.0;
                    }
                }
            }
            h = next;
        }
        if h.len() == 1 {
            let p1 = 1.0_f32 / (1.0_f32 + (-h[0].clamp(-30.0, 30.0)).exp());
            return Ok(vec![1.0_f32 - p1, p1]);
        }
        let mut max_v = f32::NEG_INFINITY;
        for &v in &h {
            if v > max_v {
                max_v = v;
            }
        }
        let mut ex = Vec::with_capacity(h.len());
        let mut sum = 0.0_f32;
        for &v in &h {
            let e = (v - max_v).clamp(-30.0, 30.0).exp();
            ex.push(e);
            sum += e;
        }
        for e in &mut ex {
            *e /= sum;
        }
        Ok(ex)
    }

    pub fn predict_batch(&self, rows: &[Vec<f32>]) -> Result<Vec<Vec<f32>>, HeadError> {
        let mut out = Vec::with_capacity(rows.len());
        for row in rows {
            out.push(self.predict_one(row)?);
        }
        Ok(out)
    }
}

/// Sublinear TF-IDF (unigrams + bigrams) followed by truncated SVD matching `_tfidf_svd_transform`.
#[derive(Debug, Clone)]
pub struct TfidfSvd {
    pub name: String,
    pub vocab: HashMap<String, usize>,
    pub idf: Vec<f32>,
    /// Row-major `[n_comp, n_vocab]`.
    pub svd_components: Vec<f32>,
    pub n_comp: usize,
    pub n_vocab: usize,
}

impl TfidfSvd {
    pub fn from_npz(
        archive: &NpzArchive,
        name: &str,
        vocab_key: &str,
        idf_key: &str,
        svd_key: &str,
    ) -> Result<Self, HeadError> {
        let terms = archive.require(vocab_key)?.to_strings()?;
        let idf = archive.require(idf_key)?.to_f32_vec()?;
        let svd_arr = archive.require(svd_key)?;
        let svd_components = svd_arr.to_f32_vec()?;
        let shape = svd_arr.shape();
        if shape.len() != 2 || shape[1] != idf.len() || terms.len() != idf.len() {
            return Err(HeadError::InvalidHead {
                head: name.to_string(),
                detail: format!(
                    "TF-IDF/SVD mismatch: vocab={} idf={} svd={shape:?}",
                    terms.len(),
                    idf.len()
                ),
            });
        }
        let mut vocab = HashMap::with_capacity(terms.len());
        for (i, t) in terms.into_iter().enumerate() {
            vocab.insert(t, i);
        }
        Ok(Self {
            name: name.to_string(),
            vocab,
            idf,
            svd_components,
            n_comp: shape[0],
            n_vocab: shape[1],
        })
    }

    pub fn transform_one(&self, text: &str) -> Vec<f32> {
        let mut out = vec![0.0_f32; self.n_comp];
        let lower = text.to_lowercase();
        let tokens = tokenize_words_min2(&lower);
        if tokens.is_empty() {
            return out;
        }
        let mut counts: HashMap<usize, u32> = HashMap::new();
        for t in &tokens {
            if let Some(&idx) = self.vocab.get(*t) {
                *counts.entry(idx).or_insert(0) += 1;
            }
        }
        for pair in tokens.windows(2) {
            let bigram = format!("{} {}", pair[0], pair[1]);
            if let Some(&idx) = self.vocab.get(&bigram) {
                *counts.entry(idx).or_insert(0) += 1;
            }
        }
        if counts.is_empty() {
            return out;
        }
        let mut entries: Vec<(usize, f32)> = Vec::with_capacity(counts.len());
        let mut norm_sq = 0.0_f32;
        for (idx, cnt) in counts {
            let w = (1.0_f32 + (cnt as f32).ln()) * self.idf[idx];
            norm_sq += w * w;
            entries.push((idx, w));
        }
        let norm = norm_sq.sqrt();
        if norm > 0.0 {
            for (_, w) in &mut entries {
                *w /= norm;
            }
            for (k, out_k) in out.iter_mut().enumerate() {
                let row = &self.svd_components[k * self.n_vocab..(k + 1) * self.n_vocab];
                let mut acc = 0.0_f32;
                for &(idx, w) in &entries {
                    acc += row[idx] * w;
                }
                *out_k = acc;
            }
        }
        out
    }

    pub fn transform_batch(&self, texts: &[String]) -> Vec<Vec<f32>> {
        texts.iter().map(|t| self.transform_one(t)).collect()
    }
}

/// Match Python `re.compile(r"(?u)\b\w\w+\b")`: contiguous Unicode word chars of length >= 2.
fn tokenize_words_min2(lower: &str) -> Vec<&str> {
    let mut tokens = Vec::new();
    let mut start: Option<usize> = None;
    let mut char_count = 0usize;
    for (byte_idx, ch) in lower.char_indices() {
        let is_word = ch.is_alphanumeric() || ch == '_';
        if is_word {
            if start.is_none() {
                start = Some(byte_idx);
                char_count = 0;
            }
            char_count += 1;
        } else if let Some(s) = start.take() {
            if char_count >= 2 {
                tokens.push(&lower[s..byte_idx]);
            }
            char_count = 0;
        }
    }
    if let Some(s) = start {
        if char_count >= 2 {
            tokens.push(&lower[s..]);
        }
    }
    tokens
}

/// Pure-Rust `seam1_meta_callout` neighborhood stacker matching `apply_mc_neighborhood_stacker_numpy`.
#[derive(Debug, Clone)]
pub struct McNeighborhoodStacker {
    /// Row-major `[n_classes, 4 * n_classes]` stored in `f64` (cast from `.npz` `<f4` once at load).
    pub coef: Vec<f64>,
    pub intercept: Vec<f64>,
    pub mean: Option<Vec<f64>>,
    pub scale: Option<Vec<f64>>,
    pub n_classes: usize,
    pub in_dim: usize,
}

impl McNeighborhoodStacker {
    pub fn from_npz(archive: &NpzArchive) -> Result<Self, HeadError> {
        let coef_arr = archive.require("seam1_mc_stack_coef")?;
        let intercept_arr = archive.require("seam1_mc_stack_intercept")?;
        let shape = coef_arr.shape();
        if shape.len() != 2 {
            return Err(HeadError::InvalidHead {
                head: "seam1_mc_stack".to_string(),
                detail: format!("coef must be 2D, got {shape:?}"),
            });
        }
        let coef_f32 = coef_arr.to_f32_vec()?;
        let intercept_f32 = intercept_arr.to_f32_vec()?;
        if intercept_f32.len() != shape[0] {
            return Err(HeadError::InvalidHead {
                head: "seam1_mc_stack".to_string(),
                detail: format!(
                    "intercept len {} != coef rows {}",
                    intercept_f32.len(),
                    shape[0]
                ),
            });
        }
        let mean = if let Some(a) = archive.get("seam1_mc_stack_mean") {
            Some(a.to_f32_vec()?.into_iter().map(f64::from).collect())
        } else {
            None
        };
        let scale = if let Some(a) = archive.get("seam1_mc_stack_scale") {
            Some(a.to_f32_vec()?.into_iter().map(f64::from).collect())
        } else {
            None
        };
        Ok(Self {
            coef: coef_f32.into_iter().map(f64::from).collect(),
            intercept: intercept_f32.into_iter().map(f64::from).collect(),
            mean,
            scale,
            n_classes: shape[0],
            in_dim: shape[1],
        })
    }

    pub fn apply(
        &self,
        probs: &[Vec<f64>],
        seq_ids: &[String],
        container_ids: Option<&[String]>,
    ) -> Result<Vec<Vec<f64>>, HeadError> {
        apply_mc_neighborhood_stacker(self, probs, seq_ids, container_ids)
    }
}

pub fn apply_mc_neighborhood_stacker(
    stacker: &McNeighborhoodStacker,
    probs: &[Vec<f64>],
    seq_ids: &[String],
    container_ids: Option<&[String]>,
) -> Result<Vec<Vec<f64>>, HeadError> {
    let n_rows = probs.len();
    if n_rows == 0 {
        return Ok(Vec::new());
    }
    if seq_ids.len() != n_rows {
        return Err(HeadError::InvalidHead {
            head: "seam1_mc_stack".to_string(),
            detail: format!("seq_ids len {} != probs rows {n_rows}", seq_ids.len()),
        });
    }
    let cont_slice: &[String] = match container_ids {
        Some(c) if c.len() == n_rows => c,
        Some(c) => {
            return Err(HeadError::InvalidHead {
                head: "seam1_mc_stack".to_string(),
                detail: format!("container_ids len {} != probs rows {n_rows}", c.len()),
            });
        }
        None => seq_ids,
    };
    let n_cls = probs[0].len();
    if 4 * n_cls != stacker.in_dim {
        return Err(HeadError::InputDimMismatch {
            head: "seam1_mc_stack".to_string(),
            expected: stacker.in_dim,
            actual: 4 * n_cls,
        });
    }

    let mut cont_sum: HashMap<&str, Vec<f64>> = HashMap::new();
    let mut cont_cnt: HashMap<&str, usize> = HashMap::new();
    for (i_c, row) in probs.iter().enumerate() {
        if row.len() != n_cls {
            return Err(HeadError::InputDimMismatch {
                head: "seam1_mc_stack".to_string(),
                expected: n_cls,
                actual: row.len(),
            });
        }
        let key = cont_slice[i_c].as_str();
        let entry = cont_sum.entry(key).or_insert_with(|| vec![0.0_f64; n_cls]);
        for c in 0..n_cls {
            entry[c] += row[c];
        }
        *cont_cnt.entry(key).or_insert(0) += 1;
    }

    let mut out = Vec::with_capacity(n_rows);
    let mut x_feats = vec![0.0_f64; 4 * n_cls];
    for i_r in 0..n_rows {
        let prev_i = if i_r > 0 && seq_ids[i_r - 1] == seq_ids[i_r] {
            i_r - 1
        } else {
            i_r
        };
        let next_i = if i_r + 1 < n_rows && seq_ids[i_r + 1] == seq_ids[i_r] {
            i_r + 1
        } else {
            i_r
        };
        let key = cont_slice[i_r].as_str();
        let csum = &cont_sum[key];
        let denom = cont_cnt[key].max(1) as f64;

        // Match hybrid.py exact cast path: concat -> f32 -> f64
        for c in 0..n_cls {
            x_feats[c] = (probs[i_r][c] as f32) as f64;
            x_feats[n_cls + c] = (probs[prev_i][c] as f32) as f64;
            x_feats[2 * n_cls + c] = (probs[next_i][c] as f32) as f64;
            x_feats[3 * n_cls + c] = ((csum[c] / denom) as f32) as f64;
        }
        if let (Some(ref mean), Some(ref scale)) = (&stacker.mean, &stacker.scale) {
            for j in 0..x_feats.len() {
                let s = if scale[j] == 0.0 { 1.0 } else { scale[j] };
                x_feats[j] = (x_feats[j] - mean[j]) / s;
            }
        }
        let mut logits = Vec::with_capacity(stacker.n_classes);
        let mut max_l = f64::NEG_INFINITY;
        for c in 0..stacker.n_classes {
            let coef_row = &stacker.coef[c * stacker.in_dim..(c + 1) * stacker.in_dim];
            let mut acc = 0.0_f64;
            for j in 0..stacker.in_dim {
                acc += x_feats[j] * coef_row[j];
            }
            let v = acc + stacker.intercept[c];
            if v > max_l {
                max_l = v;
            }
            logits.push(v);
        }
        let mut sum = 0.0_f64;
        for v in &mut logits {
            let e = (*v - max_l).exp();
            *v = e;
            sum += e;
        }
        for v in &mut logits {
            *v /= sum;
        }
        out.push(logits);
    }
    Ok(out)
}

/// Exact bilinear 2x2 RoIAlign mean pooling matching `_numpy_roi_align_mean`.
/// `feat_chw` is contiguous `[channels, feat_h, feat_w]`, `boxes_norm` are `(x0, y0, x1, y1)` in `[0, 1]`.
pub fn roi_align_mean(
    feat_chw: &[f32],
    channels: usize,
    feat_h: usize,
    feat_w: usize,
    boxes_norm: &[[f32; 4]],
) -> Vec<Vec<f32>> {
    if boxes_norm.is_empty() || channels == 0 || feat_h == 0 || feat_w == 0 {
        return Vec::new();
    }
    let hw = feat_h * feat_w;
    let fh = feat_h as f64;
    let fw = feat_w as f64;
    let fh_clamp = (fh - 1.0001).max(0.0);
    let fw_clamp = (fw - 1.0001).max(0.0);
    let rel = [0.25_f64, 0.75_f64];

    let mut out = Vec::with_capacity(boxes_norm.len());
    for &[x0n, y0n, x1n, y1n] in boxes_norm {
        let x0 = x0n as f64 * fw;
        let y0 = y0n as f64 * fh;
        let x1 = (x0 + 0.5).max(x1n as f64 * fw);
        let y1 = (y0 + 0.5).max(y1n as f64 * fh);
        let mut acc = vec![0.0_f32; channels];
        for &ry in &rel {
            let sy = (y0 + ry * (y1 - y0) - 0.5).clamp(0.0, fh_clamp);
            let iy0 = sy as usize;
            let iy1 = (iy0 + 1).min(feat_h - 1);
            let wy1 = (sy - iy0 as f64) as f32;
            let wy0 = 1.0_f32 - wy1;
            for &rx in &rel {
                let sx = (x0 + rx * (x1 - x0) - 0.5).clamp(0.0, fw_clamp);
                let ix0 = sx as usize;
                let ix1 = (ix0 + 1).min(feat_w - 1);
                let wx1 = (sx - ix0 as f64) as f32;
                let wx0 = 1.0_f32 - wx1;
                let w00 = wy0 * wx0;
                let w01 = wy0 * wx1;
                let w10 = wy1 * wx0;
                let w11 = wy1 * wx1;
                let o00 = iy0 * feat_w + ix0;
                let o01 = iy0 * feat_w + ix1;
                let o10 = iy1 * feat_w + ix0;
                let o11 = iy1 * feat_w + ix1;
                for (c, acc_c) in acc.iter_mut().enumerate() {
                    let base = c * hw;
                    *acc_c += feat_chw[base + o00] * w00
                        + feat_chw[base + o01] * w01
                        + feat_chw[base + o10] * w10
                        + feat_chw[base + o11] * w11;
                }
            }
        }
        for v in &mut acc {
            *v *= 0.25_f32;
        }
        out.push(acc);
    }
    out
}

const LGBM_TASK_NAMES: &[&str] = &[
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
];

const PCA_TASK_NAMES: &[&str] = &[
    "asset_is_table",
    "asset_real_fig",
    "caption_match",
    "inner_text",
    "same_figure",
    "table_caption_match",
];

/// Complete loaded head bundle from `ocr_arbiter_heads.npz` (119 keys / 9 head families).
#[derive(Debug, Clone)]
pub struct ArbiterHeads {
    pub npz_key_count: usize,
    pub lgbm_heads: BTreeMap<String, LgbmHead>,
    pub pca_projections: BTreeMap<String, PcaProjection>,
    pub geom_dims: BTreeMap<String, i32>,
    pub mlp_heads: BTreeMap<String, MlpHead>,
    pub tfidf_svd: BTreeMap<String, TfidfSvd>,
    pub struct_dims: BTreeMap<String, i32>,
    pub mc_stacker: Option<McNeighborhoodStacker>,
    pub table_caption_match_geom_init: Option<f32>,
    pub table_caption_match_vis_init: Option<f32>,
}

impl ArbiterHeads {
    pub fn load_npz(path: &Path) -> Result<Self, HeadError> {
        let archive = NpzArchive::open(path)?;
        Self::from_archive(&archive)
    }

    pub fn load_npz_bytes(bytes: &[u8]) -> Result<Self, HeadError> {
        let archive = NpzArchive::from_bytes(bytes.to_vec())?;
        Self::from_archive(&archive)
    }

    pub fn load_embedded() -> Result<Self, HeadError> {
        Self::load_npz_bytes(crate::EMBEDDED_ARBITER_HEADS_NPZ)
    }

    pub fn from_archive(archive: &NpzArchive) -> Result<Self, HeadError> {
        let mut lgbm_heads = BTreeMap::new();
        for &name in LGBM_TASK_NAMES {
            if archive.contains(&format!("{name}__roots")) {
                lgbm_heads.insert(name.to_string(), LgbmHead::from_npz(archive, name)?);
            }
        }

        let mut pca_projections = BTreeMap::new();
        let mut geom_dims = BTreeMap::new();
        for &name in PCA_TASK_NAMES {
            if archive.contains(&format!("{name}__pca_components")) {
                pca_projections.insert(name.to_string(), PcaProjection::from_npz(archive, name)?);
            }
            if let Some(gd) = archive.get(&format!("{name}__geom_dim")) {
                geom_dims.insert(name.to_string(), gd.scalar_i32()?);
            }
        }

        let mut mlp_heads = BTreeMap::new();
        for &name in &["seam1_role", "seam1_meta_callout"] {
            if archive.contains(&format!("{name}__n_layers")) {
                mlp_heads.insert(name.to_string(), MlpHead::from_npz(archive, name)?);
            }
        }

        let mut tfidf_svd = BTreeMap::new();
        if archive.contains("seam1_vocab_terms") {
            tfidf_svd.insert(
                "seam1_role".to_string(),
                TfidfSvd::from_npz(
                    archive,
                    "seam1_role",
                    "seam1_vocab_terms",
                    "seam1_idf",
                    "seam1_svd_components",
                )?,
            );
        }
        if archive.contains("seam1_mc_vocab_terms") {
            tfidf_svd.insert(
                "seam1_meta_callout".to_string(),
                TfidfSvd::from_npz(
                    archive,
                    "seam1_meta_callout",
                    "seam1_mc_vocab_terms",
                    "seam1_mc_idf",
                    "seam1_mc_svd_components",
                )?,
            );
        }

        let mut struct_dims = BTreeMap::new();
        if let Some(a) = archive.get("seam1_struct_dim") {
            struct_dims.insert("seam1_role".to_string(), a.scalar_i32()?);
        }
        if let Some(a) = archive.get("seam1_mc_struct_dim") {
            struct_dims.insert("seam1_meta_callout".to_string(), a.scalar_i32()?);
        }

        let mc_stacker = if archive.contains("seam1_mc_stack_coef") {
            Some(McNeighborhoodStacker::from_npz(archive)?)
        } else {
            None
        };

        let table_caption_match_geom_init = archive
            .get("table_caption_match__geom_init")
            .map(|a| a.scalar_f32())
            .transpose()?;
        let table_caption_match_vis_init = archive
            .get("table_caption_match__vis_init")
            .map(|a| a.scalar_f32())
            .transpose()?;

        Ok(Self {
            npz_key_count: archive.len(),
            lgbm_heads,
            pca_projections,
            geom_dims,
            mlp_heads,
            tfidf_svd,
            struct_dims,
            mc_stacker,
            table_caption_match_geom_init,
            table_caption_match_vis_init,
        })
    }

    /// Names of all loaded callable heads (12 LGBM + 2 MLP + 1 MC stacker = 15).
    pub fn loaded_head_names(&self) -> Vec<String> {
        let mut names: Vec<String> = self
            .lgbm_heads
            .keys()
            .chain(self.mlp_heads.keys())
            .cloned()
            .collect();
        if self.mc_stacker.is_some() {
            names.push("seam1_mc_stack".to_string());
        }
        names.sort();
        names
    }

    /// Evaluate a named LGBM or MLP head on `f32` feature rows.
    pub fn predict_head(&self, name: &str, rows: &[Vec<f32>]) -> Result<HeadOutput, HeadError> {
        if let Some(lgbm) = self.lgbm_heads.get(name) {
            return Ok(HeadOutput::Binary {
                probs: lgbm.predict_batch_f32(rows)?,
            });
        }
        if let Some(mlp) = self.mlp_heads.get(name) {
            return Ok(HeadOutput::Multiclass {
                probs: mlp.predict_batch(rows)?,
            });
        }
        Err(HeadError::UnknownHead(name.to_string()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loads_embedded_arbiter_heads_without_disk_io() {
        let heads = ArbiterHeads::load_embedded().expect("load embedded heads");
        assert_eq!(heads.npz_key_count, 119);
        assert_eq!(heads.lgbm_heads.len(), 12);
        assert_eq!(heads.mlp_heads.len(), 2);
        assert_eq!(heads.tfidf_svd.len(), 2);
        assert!(heads.mc_stacker.is_some());
        assert_eq!(heads.loaded_head_names().len(), 15);
    }

    #[test]
    fn loads_all_arbiter_heads_and_evaluates_smoke() {
        let npz_path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../../models/arbiter/ocr_arbiter_heads.npz");
        if !npz_path.is_file() {
            return;
        }
        let heads = ArbiterHeads::load_npz(&npz_path).expect("load heads");
        assert_eq!(heads.npz_key_count, 119);
        assert_eq!(heads.lgbm_heads.len(), 12);
        assert_eq!(heads.pca_projections.len(), 6);
        assert_eq!(heads.mlp_heads.len(), 2);
        assert_eq!(heads.tfidf_svd.len(), 2);
        assert!(heads.mc_stacker.is_some());
        assert_eq!(heads.loaded_head_names().len(), 15);

        // Smoke evaluate one row per LGBM head
        for (name, h) in &heads.lgbm_heads {
            let dim = h.max_feat_idx.unwrap_or(0) + 1;
            let p = h.predict_one_f32(&vec![0.1_f32; dim]).unwrap();
            assert!((0.0..=1.0).contains(&p), "{name} invalid prob {p}");
        }
        // Smoke evaluate MLP heads
        for (name, h) in &heads.mlp_heads {
            let p = h.predict_one(&vec![0.0_f32; h.input_dim()]).unwrap();
            let sum: f32 = p.iter().sum();
            assert!((sum - 1.0).abs() < 1e-5, "{name} probs sum {sum}");
        }
        // Smoke evaluate TF-IDF/SVD
        let vec_role =
            heads.tfidf_svd["seam1_role"].transform_one("Figure 1. Architecture overview.");
        assert_eq!(vec_role.len(), 32);
        let vec_mc = heads.tfidf_svd["seam1_meta_callout"].transform_one("Keywords: deep learning");
        assert_eq!(vec_mc.len(), 24);
    }

    #[test]
    fn tokenize_matches_unicode_word_min2() {
        let toks = tokenize_words_min2("fig. 1: a neural_net 2026, 中文");
        assert_eq!(toks, vec!["fig", "neural_net", "2026", "中文"]);
    }

    #[test]
    fn roi_align_mean_single_constant_plane() {
        let feat = vec![2.5_f32; 2 * 4 * 4];
        let out = roi_align_mean(&feat, 2, 4, 4, &[[0.1, 0.2, 0.8, 0.9]]);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].len(), 2);
        assert!((out[0][0] - 2.5).abs() < 1e-5);
        assert!((out[0][1] - 2.5).abs() < 1e-5);
    }
}
