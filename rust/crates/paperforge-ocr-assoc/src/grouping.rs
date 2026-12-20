//! Deterministic bounded asset grouping + plug-in structure recognizers.
//!
//! Mirrors `paperforge_ocr.voe.grouping` with exact top-k (k=3) average-linkage
//! agglomerative clustering and tie-breaking `(-avg_score, min_id, max_id)`.
//! Uses an associative `Top3` monoid over a flat symmetric matrix so merges
//! update linkages in O(N) instead of recomputing over all member pairs,
//! lifting the `max_nodes = 64` cap to `256+` with sub-millisecond latency.

use std::collections::{BTreeMap, BTreeSet};

use paperforge_ocr_ir::BBox;
use serde::{Deserialize, Serialize};

use crate::captions::CaptionUnit;

/// Default node cap matching Python `voe/grouping.py`.
pub const DEFAULT_MAX_NODES_PARITY: usize = 64;
/// Default enhanced Rust node cap.
pub const DEFAULT_MAX_NODES_ENHANCED: usize = 256;
/// Default merge threshold matching Python `voe/grouping.py`.
pub const DEFAULT_MERGE_THRESHOLD: f64 = 0.55;

const FILTERED_ROLES: &[&str] = &["decorative", "chrome_header", "watermark"];
const KIND_PRIORITY: &[&str] = &["table", "chart", "figure", "scheme", "plate", "unknown"];

/// One candidate visual/table asset proposal on a page.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AssetProposal {
    pub proposal_id: String,
    pub page: i32,
    pub bbox: BBox,
    #[serde(default)]
    pub source_block_ids: Vec<String>,
    #[serde(default)]
    pub has_table_html: bool,
    #[serde(default)]
    pub float_region_ids: Vec<String>,
    #[serde(default)]
    pub features: BTreeMap<String, f64>,
}

/// Semantic/structural profile attached to an asset or cluster.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ObjectProfile {
    #[serde(default = "default_unknown")]
    pub semantic_kind: String,
    #[serde(default = "default_unknown")]
    pub representation: String,
    #[serde(default = "default_single")]
    pub composition: String,
    #[serde(default = "default_scientific")]
    pub role: String,
    #[serde(default)]
    pub kind_probs: BTreeMap<String, f64>,
    #[serde(default)]
    pub role_probs: BTreeMap<String, f64>,
}

fn default_unknown() -> String {
    "unknown".to_string()
}

fn default_single() -> String {
    "single".to_string()
}

fn default_scientific() -> String {
    "scientific".to_string()
}

impl Default for ObjectProfile {
    fn default() -> Self {
        Self {
            semantic_kind: default_unknown(),
            representation: default_unknown(),
            composition: default_single(),
            role: default_scientific(),
            kind_probs: BTreeMap::new(),
            role_probs: BTreeMap::new(),
        }
    }
}

/// Pairwise `same_figure` score edge and optional hard barrier.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PairEdgeScore {
    pub src_id: String,
    pub dst_id: String,
    #[serde(default)]
    pub probability: f64,
    #[serde(default)]
    pub hard_barrier: Option<String>,
}

/// Resulting deterministic cluster of assets on one page.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ObjectCluster {
    pub cluster_id: String,
    pub page: i32,
    pub bbox: BBox,
    pub assets: Vec<AssetProposal>,
    #[serde(default)]
    pub embedded_asset_ids: Vec<String>,
    #[serde(default)]
    pub profile: ObjectProfile,
    #[serde(default)]
    pub float_region_ids: Vec<String>,
    #[serde(default)]
    pub grouping_reasons: Vec<String>,
    #[serde(default)]
    pub recognizer_tags: Vec<String>,
}

/// Configuration for [`group_page_assets`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GroupOptions {
    /// Maximum cluster nodes before deterministic pre-merge (`64` parity, `256+` enhanced).
    pub max_nodes: usize,
    /// Minimum top-3 average linkage probability required to merge.
    pub merge_threshold: f64,
    /// Weight for combining geometric proximity/alignment affinity with edge probabilities.
    /// `0.0` (default) gives exact Python parity.
    pub geo_boost_weight: f64,
}

impl Default for GroupOptions {
    fn default() -> Self {
        Self {
            max_nodes: DEFAULT_MAX_NODES_PARITY,
            merge_threshold: DEFAULT_MERGE_THRESHOLD,
            geo_boost_weight: 0.0,
        }
    }
}

impl GroupOptions {
    /// Exact Python parity settings (`max_nodes = 64`, pure edge scores).
    pub fn python_parity() -> Self {
        Self::default()
    }

    /// Enhanced Rust settings (`max_nodes = 256`, optional geometric affinity weight).
    pub fn enhanced(max_nodes: usize, geo_boost_weight: f64) -> Self {
        Self {
            max_nodes: max_nodes.max(1),
            merge_threshold: DEFAULT_MERGE_THRESHOLD,
            geo_boost_weight: geo_boost_weight.clamp(0.0, 1.0),
        }
    }
}

// ---------------------------------------------------------------------------
// Geometry & ordering helpers
// ---------------------------------------------------------------------------

#[inline]
fn round4(v: f64) -> i64 {
    // Stable rounding matching Python's round(x, 4) for normalized/pixel bboxes.
    (v * 10_000.0).round() as i64
}

#[inline]
fn bbox_area(b: BBox) -> f64 {
    b.width().max(0.0) * b.height().max(0.0)
}

#[inline]
fn inter_area(a: BBox, b: BBox) -> f64 {
    let w = a.x1.min(b.x1) - a.x0.max(b.x0);
    let h = a.y1.min(b.y1) - a.y0.max(b.y0);
    if w > 0.0 && h > 0.0 {
        w * h
    } else {
        0.0
    }
}

#[inline]
fn overlap_len(a0: f64, a1: f64, b0: f64, b1: f64) -> f64 {
    (a1.min(b1) - a0.max(b0)).max(0.0)
}

#[inline]
fn union_bbox(assets: &[AssetProposal]) -> BBox {
    let mut x0 = assets[0].bbox.x0;
    let mut y0 = assets[0].bbox.y0;
    let mut x1 = assets[0].bbox.x1;
    let mut y1 = assets[0].bbox.y1;
    for a in &assets[1..] {
        x0 = x0.min(a.bbox.x0);
        y0 = y0.min(a.bbox.y0);
        x1 = x1.max(a.bbox.x1);
        y1 = y1.max(a.bbox.y1);
    }
    BBox::from_xyxy(x0, y0, x1, y1)
}

#[inline]
fn feat(asset: &AssetProposal, key: &str) -> f64 {
    asset.features.get(key).copied().unwrap_or(0.0)
}

#[inline]
fn edge_key<'a>(a: &'a str, b: &'a str) -> (&'a str, &'a str) {
    if a <= b {
        (a, b)
    } else {
        (b, a)
    }
}

fn edge_map(pair_edges: &[PairEdgeScore]) -> BTreeMap<(&str, &str), &PairEdgeScore> {
    let mut out = BTreeMap::new();
    for e in pair_edges {
        out.entry(edge_key(&e.src_id, &e.dst_id)).or_insert(e);
    }
    out
}

fn sort_assets(assets: &mut [AssetProposal]) {
    assets.sort_by(|a, b| {
        round4(a.bbox.y0)
            .cmp(&round4(b.bbox.y0))
            .then_with(|| round4(a.bbox.x0).cmp(&round4(b.bbox.x0)))
            .then_with(|| a.proposal_id.cmp(&b.proposal_id))
    });
}

fn dedup_preserve(items: Vec<String>) -> Vec<String> {
    let mut seen = BTreeSet::new();
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        if seen.insert(item.clone()) {
            out.push(item);
        }
    }
    out
}

/// Compute a normalized `[0, 1]` geometric affinity between two asset bboxes
/// combining spatial proximity and horizontal/vertical alignment.
pub fn default_geometric_affinity(a: BBox, b: BBox) -> f64 {
    let dx = (b.x0 - a.x1).max(a.x0 - b.x1).max(0.0);
    let dy = (b.y0 - a.y1).max(a.y0 - b.y1).max(0.0);
    let gap = (dx * dx + dy * dy).sqrt();
    let proximity = (1.0 - gap / 0.15).clamp(0.0, 1.0);

    let h_ov = overlap_len(a.x0, a.x1, b.x0, b.x1);
    let min_w = a.width().min(b.width()).max(1e-6);
    let v_ov = overlap_len(a.y0, a.y1, b.y0, b.y1);
    let min_h = a.height().min(b.height()).max(1e-6);

    let h_align = (h_ov / min_w).clamp(0.0, 1.0);
    let v_align = (v_ov / min_h).clamp(0.0, 1.0);
    let align = h_align.max(v_align);

    let left_edge = (1.0 - (a.x0 - b.x0).abs() / 0.05).clamp(0.0, 1.0);
    let top_edge = (1.0 - (a.y0 - b.y0).abs() / 0.05).clamp(0.0, 1.0);
    let edge_align = left_edge.max(top_edge);

    (0.50 * proximity + 0.35 * align + 0.15 * edge_align).clamp(0.0, 1.0)
}

// ---------------------------------------------------------------------------
// Profile derivation & cluster builders
// ---------------------------------------------------------------------------

fn derive_profile(
    assets: &[AssetProposal],
    profiles: &BTreeMap<String, ObjectProfile>,
) -> ObjectProfile {
    let present: Vec<&ObjectProfile> = assets
        .iter()
        .filter_map(|a| profiles.get(&a.proposal_id))
        .collect();
    if present.is_empty() {
        return ObjectProfile::default();
    }

    let mut counts: BTreeMap<&str, usize> = BTreeMap::new();
    let mut reps: BTreeSet<&str> = BTreeSet::new();
    let mut kind_probs: BTreeMap<String, f64> = BTreeMap::new();
    let mut role_probs: BTreeMap<String, f64> = BTreeMap::new();

    for p in &present {
        *counts.entry(p.semantic_kind.as_str()).or_insert(0) += 1;
        reps.insert(p.representation.as_str());
        for (k, &v) in &p.kind_probs {
            *kind_probs.entry(k.clone()).or_insert(0.0) += v;
        }
        for (k, &v) in &p.role_probs {
            *role_probs.entry(k.clone()).or_insert(0.0) += v;
        }
    }

    let best_count = counts.values().copied().max().unwrap_or(0);
    let semantic_kind = KIND_PRIORITY
        .iter()
        .copied()
        .find(|k| counts.get(k).copied().unwrap_or(0) == best_count)
        .unwrap_or("unknown")
        .to_string();

    let representation = if reps.len() == 1 {
        (*reps.iter().next().unwrap_or(&"unknown")).to_string()
    } else {
        "mixed".to_string()
    };

    let denom = present.len() as f64;
    for v in kind_probs.values_mut() {
        *v /= denom;
    }
    for v in role_probs.values_mut() {
        *v /= denom;
    }

    ObjectProfile {
        semantic_kind,
        representation,
        composition: if assets.len() == 1 {
            "single".to_string()
        } else {
            "multi_panel".to_string()
        },
        role: "scientific".to_string(),
        kind_probs,
        role_probs,
    }
}

fn make_cluster(
    mut assets: Vec<AssetProposal>,
    profiles: &BTreeMap<String, ObjectProfile>,
    reasons: Vec<String>,
    tags: Vec<String>,
    embedded: Vec<String>,
) -> ObjectCluster {
    sort_assets(&mut assets);
    let mut float_set = BTreeSet::new();
    for a in &assets {
        for fid in &a.float_region_ids {
            float_set.insert(fid.clone());
        }
    }
    let mut emb_set = BTreeSet::new();
    for id in embedded {
        emb_set.insert(id);
    }
    let cluster_id = assets
        .iter()
        .map(|a| a.proposal_id.as_str())
        .min()
        .unwrap_or("")
        .to_string();
    let page = assets[0].page;
    let bbox = union_bbox(&assets);
    let profile = derive_profile(&assets, profiles);
    ObjectCluster {
        cluster_id,
        page,
        bbox,
        assets,
        embedded_asset_ids: emb_set.into_iter().collect(),
        profile,
        float_region_ids: float_set.into_iter().collect(),
        grouping_reasons: dedup_preserve(reasons),
        recognizer_tags: dedup_preserve(tags),
    }
}

fn merge_clusters(
    a: ObjectCluster,
    b: ObjectCluster,
    reason: &str,
    profiles: &BTreeMap<String, ObjectProfile>,
) -> ObjectCluster {
    let mut assets = a.assets;
    assets.extend(b.assets);
    let mut reasons = a.grouping_reasons;
    reasons.extend(b.grouping_reasons);
    reasons.push(reason.to_string());
    let mut tags = a.recognizer_tags;
    tags.extend(b.recognizer_tags);
    let mut embedded = a.embedded_asset_ids;
    embedded.extend(b.embedded_asset_ids);
    make_cluster(assets, profiles, reasons, tags, embedded)
}

#[inline]
fn min_id(cluster: &ObjectCluster) -> &str {
    cluster
        .assets
        .iter()
        .map(|a| a.proposal_id.as_str())
        .min()
        .unwrap_or("")
}

// ---------------------------------------------------------------------------
// Union-Find pre-merge when len(assets) > max_nodes
// ---------------------------------------------------------------------------

struct UnionFind {
    parent: Vec<usize>,
}

impl UnionFind {
    fn new(n: usize) -> Self {
        Self {
            parent: (0..n).collect(),
        }
    }

    fn find(&mut self, mut x: usize) -> usize {
        while self.parent[x] != x {
            let p = self.parent[x];
            self.parent[x] = self.parent[p];
            x = p;
        }
        x
    }

    fn union(&mut self, x: usize, y: usize) -> bool {
        let rx = self.find(x);
        let ry = self.find(y);
        if rx == ry {
            return false;
        }
        let lo = rx.min(ry);
        let hi = rx.max(ry);
        self.parent[hi] = lo;
        true
    }
}

fn premerge_groups(assets: Vec<AssetProposal>, max_nodes: usize) -> Vec<Vec<AssetProposal>> {
    let n = assets.len();
    if n <= max_nodes {
        return assets.into_iter().map(|a| vec![a]).collect();
    }

    let mut pairs: Vec<(f64, usize, usize)> = Vec::new();
    for i in 0..n {
        let ai = bbox_area(assets[i].bbox);
        for j in (i + 1)..n {
            let aj = bbox_area(assets[j].bbox);
            let inter = inter_area(assets[i].bbox, assets[j].bbox);
            let min_a = ai.min(aj);
            let containment = if min_a > 0.0 { inter / min_a } else { 0.0 };
            let union_a = ai + aj - inter;
            let iou = if union_a > 0.0 { inter / union_a } else { 0.0 };
            let overlap = containment.max(iou);
            if overlap >= 0.5 {
                pairs.push((-overlap, i, j));
            }
        }
    }
    pairs.sort_by(|a, b| {
        a.0.total_cmp(&b.0)
            .then_with(|| assets[a.1].proposal_id.cmp(&assets[b.1].proposal_id))
            .then_with(|| assets[a.2].proposal_id.cmp(&assets[b.2].proposal_id))
    });

    let mut uf = UnionFind::new(n);
    let mut count = n;
    for (_neg, i, j) in pairs {
        if count <= max_nodes {
            break;
        }
        if uf.union(i, j) {
            count -= 1;
        }
    }

    let mut buckets: BTreeMap<usize, Vec<AssetProposal>> = BTreeMap::new();
    for (idx, a) in assets.into_iter().enumerate() {
        buckets.entry(uf.find(idx)).or_default().push(a);
    }
    let mut groups: Vec<Vec<AssetProposal>> = buckets.into_values().collect();
    let mut gboxes: Vec<BBox> = groups.iter().map(|g| union_bbox(g)).collect();
    let mut gids: Vec<String> = groups
        .iter()
        .map(|g| {
            g.iter()
                .map(|a| a.proposal_id.as_str())
                .min()
                .unwrap_or("")
                .to_string()
        })
        .collect();

    while groups.len() > max_nodes {
        let mut best: Option<(f64, &str, &str, usize, usize)> = None;
        for i in 0..groups.len() {
            let bi = gboxes[i];
            for j in (i + 1)..groups.len() {
                let bj = gboxes[j];
                let dx = (bj.x0 - bi.x1).max(bi.x0 - bj.x1).max(0.0);
                let dy = (bj.y0 - bi.y1).max(bi.y0 - bj.y1).max(0.0);
                let gap = (dx * dx + dy * dy).sqrt();
                let is_better = match best {
                    None => true,
                    Some((bg, bi_id, bj_id, _, _)) => {
                        gap < bg
                            || (gap == bg && (gids[i].as_str(), gids[j].as_str()) < (bi_id, bj_id))
                    }
                };
                if is_better {
                    best = Some((gap, gids[i].as_str(), gids[j].as_str(), i, j));
                }
            }
        }
        let (_, _, _, i, j) = best.unwrap();
        let removed = groups.remove(j);
        groups[i].extend(removed);
        gboxes.remove(j);
        gboxes[i] = union_bbox(&groups[i]);
        let r_id = gids.remove(j);
        if r_id < gids[i] {
            gids[i] = r_id;
        }
    }
    groups
}

// ---------------------------------------------------------------------------
// Exact incremental Top-3 average-linkage matrix
// ---------------------------------------------------------------------------

/// Fixed-size stack-allocated top-3 descending score accumulator.
/// Merging two `Top3` values is associative and exact for top-k (k=3) linkage.
#[derive(Debug, Clone, Copy)]
struct Top3 {
    scores: [f64; 3],
    len: u8,
    barrier: bool,
}

impl Top3 {
    const EMPTY: Self = Self {
        scores: [0.0; 3],
        len: 0,
        barrier: false,
    };

    #[inline]
    fn push(&mut self, v: f64) {
        if self.len < 3 {
            self.scores[self.len as usize] = v;
            self.len += 1;
            let mut k = self.len as usize - 1;
            while k > 0 && self.scores[k] > self.scores[k - 1] {
                self.scores.swap(k, k - 1);
                k -= 1;
            }
        } else if v > self.scores[2] {
            self.scores[2] = v;
            if self.scores[2] > self.scores[1] {
                self.scores.swap(2, 1);
                if self.scores[1] > self.scores[0] {
                    self.scores.swap(1, 0);
                }
            }
        }
    }

    #[inline]
    fn merge_from(&mut self, other: &Self) {
        self.barrier |= other.barrier;
        for idx in 0..(other.len as usize) {
            self.push(other.scores[idx]);
        }
    }

    #[inline]
    fn avg_for_sizes(&self, sa: usize, sb: usize) -> f64 {
        let k = sa.saturating_mul(sb).min(3);
        if k == 0 || self.len == 0 {
            return 0.0;
        }
        let take = (self.len as usize).min(k);
        let sum = match take {
            1 => self.scores[0],
            2 => self.scores[0] + self.scores[1],
            _ => self.scores[0] + self.scores[1] + self.scores[2],
        };
        sum / (k as f64)
    }
}

#[inline]
fn tri_idx(i: usize, j: usize, n: usize) -> usize {
    let (a, b) = if i < j { (i, j) } else { (j, i) };
    // Row-major upper triangle without diagonal.
    a * (2 * n - a - 1) / 2 + (b - a - 1)
}

#[inline]
fn raw_has_barrier(a_ids: &[usize], b_ids: &[usize], raw_barrier: &[bool], n_raw: usize) -> bool {
    for &i in a_ids {
        for &j in b_ids {
            if i != j && raw_barrier[tri_idx(i, j, n_raw)] {
                return true;
            }
        }
    }
    false
}

fn has_real_barrier(
    a: &ObjectCluster,
    b: &ObjectCluster,
    edges: &BTreeMap<(&str, &str), &PairEdgeScore>,
) -> bool {
    for aa in &a.assets {
        for bb in &b.assets {
            if let Some(e) = edges.get(&edge_key(&aa.proposal_id, &bb.proposal_id)) {
                if let Some(hb) = e.hard_barrier.as_deref() {
                    if !hb.is_empty() && hb != "cross_modality_table_figure" {
                        return true;
                    }
                }
            }
        }
    }
    false
}

// ---------------------------------------------------------------------------
// 2D grid completion (soft boosting, never a hard gate)
// ---------------------------------------------------------------------------

fn grid_rows<'a>(assets: &[&'a AssetProposal]) -> Vec<Vec<&'a AssetProposal>> {
    let mut ordered = assets.to_vec();
    ordered.sort_by(|a, b| {
        a.bbox
            .center()
            .1
            .total_cmp(&b.bbox.center().1)
            .then_with(|| a.bbox.x0.total_cmp(&b.bbox.x0))
            .then_with(|| a.proposal_id.cmp(&b.proposal_id))
    });
    let mut rows: Vec<Vec<&AssetProposal>> = Vec::new();
    let mut spans: Vec<(f64, f64)> = Vec::new();
    for a in ordered {
        let (y0, y1) = (a.bbox.y0, a.bbox.y1);
        let mut placed = false;
        for (idx, (ry0, ry1)) in spans.iter_mut().enumerate() {
            let ov = overlap_len(y0, y1, *ry0, *ry1);
            let min_h = (y1 - y0).min(*ry1 - *ry0);
            let center_diff = (a.bbox.center().1 - 0.5 * (*ry0 + *ry1)).abs();
            if (min_h > 0.0 && ov / min_h >= 0.4) || center_diff <= 0.03 {
                rows[idx].push(a);
                *ry0 = (*ry0).min(y0);
                *ry1 = (*ry1).max(y1);
                placed = true;
                break;
            }
        }
        if !placed {
            rows.push(vec![a]);
            spans.push((y0, y1));
        }
    }
    rows.sort_by(|ra, rb| {
        let ya = ra.iter().map(|a| a.bbox.y0).fold(f64::INFINITY, f64::min);
        let yb = rb.iter().map(|a| a.bbox.y0).fold(f64::INFINITY, f64::min);
        ya.total_cmp(&yb).then_with(|| {
            let xa = ra.iter().map(|a| a.bbox.x0).fold(f64::INFINITY, f64::min);
            let xb = rb.iter().map(|a| a.bbox.x0).fold(f64::INFINITY, f64::min);
            xa.total_cmp(&xb)
        })
    });
    for r in &mut rows {
        r.sort_by(|a, b| {
            a.bbox
                .x0
                .total_cmp(&b.bbox.x0)
                .then_with(|| a.proposal_id.cmp(&b.proposal_id))
        });
    }
    rows
}

fn grid_completion(
    clusters: Vec<ObjectCluster>,
    pair_edges: &[PairEdgeScore],
    profiles: &BTreeMap<String, ObjectProfile>,
) -> Vec<ObjectCluster> {
    if clusters.len() < 2 {
        return clusters;
    }
    // Assign dense integer indices once; asset bboxes and barriers are static.
    let mut all_assets: Vec<&AssetProposal> = Vec::new();
    let mut owner_of_asset: Vec<usize> = Vec::new();
    let mut id_to_raw: BTreeMap<&str, usize> = BTreeMap::new();
    for (ci, c) in clusters.iter().enumerate() {
        for a in &c.assets {
            let rid = all_assets.len();
            id_to_raw.insert(a.proposal_id.as_str(), rid);
            all_assets.push(a);
            owner_of_asset.push(ci);
        }
    }
    let n_raw = all_assets.len();
    let mut any_barrier = false;
    let mut raw_barrier = Vec::new();
    if n_raw >= 2
        && pair_edges
            .iter()
            .any(|e| e.hard_barrier.as_deref().is_some_and(|s| !s.is_empty()))
    {
        raw_barrier = vec![false; n_raw * (n_raw - 1) / 2];
        for e in pair_edges {
            if e.hard_barrier.as_deref().is_some_and(|s| !s.is_empty()) {
                if let (Some(&i), Some(&j)) = (
                    id_to_raw.get(e.src_id.as_str()),
                    id_to_raw.get(e.dst_id.as_str()),
                ) {
                    if i != j {
                        raw_barrier[tri_idx(i, j, n_raw)] = true;
                        any_barrier = true;
                    }
                }
            }
        }
    }

    // Compute 2D grid rows ONCE (bboxes never change during grid completion).
    let rows = grid_rows(&all_assets);
    let row_raw_ids: Vec<Vec<usize>> = rows
        .iter()
        .map(|r| {
            r.iter()
                .map(|a| id_to_raw[a.proposal_id.as_str()])
                .collect()
        })
        .collect();

    let mut aligned_pairs: Vec<(usize, usize)> = Vec::new();
    for ri in 0..rows.len().saturating_sub(1) {
        let top = &rows[ri];
        let bot = &rows[ri + 1];
        if top.len() != bot.len() || top.len() < 2 {
            continue;
        }
        let mut aligned = true;
        for (ta, ba) in top.iter().zip(bot.iter()) {
            if (ta.bbox.x0 - ba.bbox.x0).abs() > 0.05
                || (ta.bbox.center().0 - ba.bbox.center().0).abs() > 0.05
            {
                aligned = false;
                break;
            }
            let wa = ta.bbox.width();
            let wb = ba.bbox.width();
            if wa > 0.0 && wb > 0.0 {
                let ratio = wa / wb;
                if !(0.55..=1.8).contains(&ratio) {
                    aligned = false;
                    break;
                }
            }
        }
        if !aligned {
            continue;
        }
        let top_y1 = top
            .iter()
            .map(|a| a.bbox.y1)
            .fold(f64::NEG_INFINITY, f64::max);
        let bot_y0 = bot.iter().map(|a| a.bbox.y0).fold(f64::INFINITY, f64::min);
        let gap = bot_y0 - top_y1;
        if (-0.02..=0.12).contains(&gap) {
            aligned_pairs.push((ri, ri + 1));
        }
    }
    if aligned_pairs.is_empty() {
        return clusters;
    }

    let n_clu = clusters.len();
    let mut clu_members: Vec<Vec<usize>> = vec![Vec::new(); n_clu];
    for (rid, &ci) in owner_of_asset.iter().enumerate() {
        clu_members[ci].push(rid);
    }
    let mut clu_order: Vec<usize> = (0..n_clu).collect();
    let mut clu_merged_flag: Vec<bool> = vec![false; n_clu];
    let mut clu_reasons: Vec<Vec<String>> = clusters
        .iter()
        .map(|c| c.grouping_reasons.clone())
        .collect();
    let mut clu_tags: Vec<Vec<String>> =
        clusters.iter().map(|c| c.recognizer_tags.clone()).collect();
    let mut clu_emb: Vec<Vec<String>> = clusters
        .iter()
        .map(|c| c.embedded_asset_ids.clone())
        .collect();

    loop {
        let mut merged_any = false;
        for &(r_top, r_bot) in &aligned_pairs {
            let mut involved: Vec<usize> = Vec::new();
            for &rid in row_raw_ids[r_top].iter().chain(row_raw_ids[r_bot].iter()) {
                let ci = owner_of_asset[rid];
                if !involved.contains(&ci) {
                    involved.push(ci);
                }
            }
            if involved.len() < 2 {
                continue;
            }
            involved.sort_unstable();
            if any_barrier {
                let mut blocked = false;
                'outer: for i in 0..involved.len() {
                    for j in (i + 1)..involved.len() {
                        if raw_has_barrier(
                            &clu_members[involved[i]],
                            &clu_members[involved[j]],
                            &raw_barrier,
                            n_raw,
                        ) {
                            blocked = true;
                            break 'outer;
                        }
                    }
                }
                if blocked {
                    continue;
                }
            }
            let target = involved[0];
            let mut moved_members = Vec::new();
            for &ci in &involved[1..] {
                let ms = std::mem::take(&mut clu_members[ci]);
                for &rid in &ms {
                    owner_of_asset[rid] = target;
                }
                moved_members.extend(ms);
                let rs = std::mem::take(&mut clu_reasons[ci]);
                clu_reasons[target].extend(rs);
                let ts = std::mem::take(&mut clu_tags[ci]);
                clu_tags[target].extend(ts);
                let es = std::mem::take(&mut clu_emb[ci]);
                clu_emb[target].extend(es);
            }
            clu_members[target].extend(moved_members);
            clu_reasons[target].push("grid_completion".to_string());
            clu_merged_flag[target] = true;
            clu_order.retain(|&c| !involved.contains(&c));
            clu_order.push(target);
            merged_any = true;
            break;
        }
        if !merged_any {
            break;
        }
    }

    let any_merged = clu_order.iter().any(|&ci| clu_merged_flag[ci]);
    if !any_merged {
        return clusters;
    }

    let mut slots: Vec<Option<ObjectCluster>> = clusters.into_iter().map(Some).collect();
    let mut raw_to_asset: Vec<Option<AssetProposal>> = (0..n_raw).map(|_| None).collect();
    let mut next_rid = 0usize;
    // Re-extract assets in exact initial raw order without string lookups.
    for (ci, slot) in slots.iter_mut().enumerate() {
        if clu_merged_flag[ci] || clu_members[ci].is_empty() {
            if let Some(c) = slot.take() {
                for a in c.assets {
                    raw_to_asset[next_rid] = Some(a);
                    next_rid += 1;
                }
            }
        } else if let Some(c) = slot.as_ref() {
            next_rid += c.assets.len();
        }
    }

    let mut out = Vec::with_capacity(clu_order.len());
    for ci in clu_order {
        if !clu_merged_flag[ci] {
            if let Some(c) = slots[ci].take() {
                out.push(c);
            }
        } else {
            let mut assets = Vec::with_capacity(clu_members[ci].len());
            for &rid in &clu_members[ci] {
                if let Some(a) = raw_to_asset[rid].take() {
                    assets.push(a);
                }
            }
            out.push(make_cluster(
                assets,
                profiles,
                std::mem::take(&mut clu_reasons[ci]),
                std::mem::take(&mut clu_tags[ci]),
                std::mem::take(&mut clu_emb[ci]),
            ));
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Plug-in specialized structure recognizers
// ---------------------------------------------------------------------------

fn is_table_asset(asset: &AssetProposal, profiles: &BTreeMap<String, ObjectProfile>) -> bool {
    if let Some(p) = profiles.get(&asset.proposal_id) {
        if p.semantic_kind == "table" {
            return true;
        }
    }
    asset.has_table_html
        || feat(asset, "has_table_html") >= 0.5
        || feat(asset, "raw_is_table") >= 0.5
}

fn is_chart_asset(asset: &AssetProposal, profiles: &BTreeMap<String, ObjectProfile>) -> bool {
    if is_table_asset(asset, profiles) {
        return false;
    }
    if let Some(p) = profiles.get(&asset.proposal_id) {
        if matches!(
            p.semantic_kind.as_str(),
            "chart" | "figure" | "scheme" | "plate"
        ) {
            return true;
        }
    }
    feat(asset, "raw_is_chart") >= 0.5 || feat(asset, "raw_is_image") >= 0.5
}

fn caption_ids_near<'a>(
    box_: BBox,
    captions: &'a [CaptionUnit],
    kinds: &[&str],
    expand: f64,
) -> BTreeSet<&'a str> {
    let mut out = BTreeSet::new();
    let rx0 = box_.x0 - expand;
    let ry0 = box_.y0 - expand;
    let rx1 = box_.x1 + expand;
    let ry1 = box_.y1 + expand;
    for cap in captions {
        let Some(ref cref) = cap.caption_ref else {
            continue;
        };
        if !kinds.contains(&cref.kind.as_str()) {
            continue;
        }
        let cb = cap.bbox;
        if cb.x0 <= rx1 && rx0 <= cb.x1 && cb.y0 <= ry1 && ry0 <= cb.y1 {
            out.insert(cap.caption_id.as_str());
        }
    }
    out
}

fn distinct_caption_claim(table_box: BBox, _chart_box: BBox, captions: &[CaptionUnit]) -> bool {
    !caption_ids_near(table_box, captions, &["table"], 0.10).is_empty()
}

fn side_by_side(table_assets: &[&AssetProposal], chart_assets: &[&AssetProposal]) -> bool {
    for ta in table_assets {
        for ca in chart_assets {
            let ov_h = overlap_len(ta.bbox.y0, ta.bbox.y1, ca.bbox.y0, ca.bbox.y1);
            let min_h = ta.bbox.height().min(ca.bbox.height());
            if min_h <= 0.0 || ov_h / min_h < 0.55 {
                continue;
            }
            let dx = (ca.bbox.x0 - ta.bbox.x1)
                .max(ta.bbox.x0 - ca.bbox.x1)
                .max(0.0);
            if dx <= 0.06 {
                return true;
            }
        }
    }
    false
}

fn is_table_only(cl: &ObjectCluster, profiles: &BTreeMap<String, ObjectProfile>) -> bool {
    if cl.assets.is_empty() {
        return false;
    }
    cl.assets.iter().all(|a| is_table_asset(a, profiles))
        || (cl.profile.semantic_kind == "table"
            && !cl.assets.iter().any(|a| is_chart_asset(a, profiles)))
}

fn is_chart_only(cl: &ObjectCluster, profiles: &BTreeMap<String, ObjectProfile>) -> bool {
    if cl.assets.is_empty() || cl.assets.iter().any(|a| is_table_asset(a, profiles)) {
        return false;
    }
    cl.assets.iter().any(|a| is_chart_asset(a, profiles))
        || matches!(cl.profile.semantic_kind.as_str(), "chart" | "figure")
}

fn embedded_profile(
    assets: &[AssetProposal],
    profiles: &BTreeMap<String, ObjectProfile>,
) -> ObjectProfile {
    let mut base = derive_profile(assets, profiles);
    base.semantic_kind = "figure".to_string();
    base.representation = "mixed".to_string();
    base.composition = "embedded_table".to_string();
    base
}

fn bbox_of_refs(assets: &[&AssetProposal]) -> BBox {
    let mut x0 = assets[0].bbox.x0;
    let mut y0 = assets[0].bbox.y0;
    let mut x1 = assets[0].bbox.x1;
    let mut y1 = assets[0].bbox.y1;
    for a in &assets[1..] {
        x0 = x0.min(a.bbox.x0);
        y0 = y0.min(a.bbox.y0);
        x1 = x1.max(a.bbox.x1);
        y1 = y1.max(a.bbox.y1);
    }
    BBox::from_xyxy(x0, y0, x1, y1)
}

/// Merge/tag side-by-side `table` + `chart` composite forest plots.
pub fn recognize_composite_forest_plots(
    clusters: Vec<ObjectCluster>,
    captions: &[CaptionUnit],
    pair_edges: &[PairEdgeScore],
    profiles: &BTreeMap<String, ObjectProfile>,
) -> Vec<ObjectCluster> {
    let edges = edge_map(pair_edges);
    let mut result = Vec::new();
    let mut consumed = BTreeSet::new();

    for (idx, cl) in clusters.iter().enumerate() {
        let tbls: Vec<&AssetProposal> = cl
            .assets
            .iter()
            .filter(|a| is_table_asset(a, profiles))
            .collect();
        let chrs: Vec<&AssetProposal> = cl
            .assets
            .iter()
            .filter(|a| is_chart_asset(a, profiles))
            .collect();
        if tbls.is_empty() || chrs.is_empty() || !side_by_side(&tbls, &chrs) {
            continue;
        }
        if distinct_caption_claim(bbox_of_refs(&tbls), bbox_of_refs(&chrs), captions) {
            continue;
        }
        let mut updated = cl.clone();
        let mut emb: Vec<String> = tbls.iter().map(|a| a.proposal_id.clone()).collect();
        emb.sort();
        updated.embedded_asset_ids = emb;
        updated.profile = embedded_profile(&updated.assets, profiles);
        updated
            .recognizer_tags
            .push("composite_forest_plot".to_string());
        updated.recognizer_tags = dedup_preserve(updated.recognizer_tags);
        updated
            .grouping_reasons
            .push("composite_forest_plot".to_string());
        updated.grouping_reasons = dedup_preserve(updated.grouping_reasons);
        result.push(updated);
        consumed.insert(idx);
    }

    let mut merged_into: BTreeMap<usize, ObjectCluster> = BTreeMap::new();
    let mut used = consumed.clone();
    let mut ordered_idx: Vec<usize> = (0..clusters.len()).collect();
    ordered_idx.sort_by(|&a, &b| min_id(&clusters[a]).cmp(min_id(&clusters[b])));

    for &i in &ordered_idx {
        if used.contains(&i) || merged_into.contains_key(&i) {
            continue;
        }
        let ci = &clusters[i];
        if !is_table_only(ci, profiles) {
            continue;
        }
        let ci_refs: Vec<&AssetProposal> = ci.assets.iter().collect();
        let mut chart_idx = None;
        for &j in &ordered_idx {
            if j == i || used.contains(&j) || merged_into.contains_key(&j) {
                continue;
            }
            let cj = &clusters[j];
            if !is_chart_only(cj, profiles) || has_real_barrier(ci, cj, &edges) {
                continue;
            }
            let cj_refs: Vec<&AssetProposal> = cj.assets.iter().collect();
            if !side_by_side(&ci_refs, &cj_refs)
                || distinct_caption_claim(ci.bbox, cj.bbox, captions)
            {
                continue;
            }
            chart_idx = Some(j);
            break;
        }
        if let Some(j) = chart_idx {
            let cj = &clusters[j];
            let mut assets = ci.assets.clone();
            assets.extend(cj.assets.clone());
            let mut reasons = ci.grouping_reasons.clone();
            reasons.extend(cj.grouping_reasons.clone());
            reasons.push("composite_forest_plot".to_string());
            let mut tags = ci.recognizer_tags.clone();
            tags.extend(cj.recognizer_tags.clone());
            tags.push("composite_forest_plot".to_string());
            let emb: Vec<String> = ci
                .assets
                .iter()
                .filter(|a| is_table_asset(a, profiles))
                .map(|a| a.proposal_id.clone())
                .collect();
            let mut merged = make_cluster(assets, profiles, reasons, tags, emb);
            merged.profile = embedded_profile(&merged.assets, profiles);
            merged_into.insert(i, merged);
            used.insert(i);
            used.insert(j);
        }
    }

    for (idx, cl) in clusters.into_iter().enumerate() {
        if let Some(m) = merged_into.remove(&idx) {
            result.push(m);
        } else if !used.contains(&idx) && !consumed.contains(&idx) {
            result.push(cl);
        }
    }

    let mut seen: BTreeSet<Vec<String>> = BTreeSet::new();
    let mut out = Vec::with_capacity(result.len());
    for cl in result {
        let mut key: Vec<String> = cl.assets.iter().map(|a| a.proposal_id.clone()).collect();
        key.sort();
        if seen.insert(key) {
            out.push(cl);
        }
    }
    out
}

/// Tag native HTML / vector-rule tables as `html_table` + `table_structure`.
pub fn recognize_table_structures(
    clusters: Vec<ObjectCluster>,
    profiles: &BTreeMap<String, ObjectProfile>,
) -> Vec<ObjectCluster> {
    clusters
        .into_iter()
        .map(|mut cl| {
            if cl.profile.composition == "embedded_table" {
                return cl;
            }
            let is_tbl = cl.assets.iter().any(|a| is_table_asset(a, profiles))
                || cl.profile.semantic_kind == "table";
            let has_rules = cl.assets.iter().any(|a| feat(a, "h_rule_count") >= 2.0);
            let has_html = cl
                .assets
                .iter()
                .any(|a| a.has_table_html || feat(a, "has_table_html") >= 0.5);
            let raw_tbl = cl
                .assets
                .first()
                .is_some_and(|a| feat(a, "raw_is_table") >= 0.5);
            if is_tbl && (has_html || has_rules || raw_tbl || cl.profile.semantic_kind == "table") {
                cl.profile.representation = "html_table".to_string();
                cl.recognizer_tags.push("table_structure".to_string());
                cl.recognizer_tags = dedup_preserve(cl.recognizer_tags);
            }
            cl
        })
        .collect()
}

/// Tag non-embedded multi-asset clusters as `multi_panel` plates.
pub fn recognize_multipanel_plates(clusters: Vec<ObjectCluster>) -> Vec<ObjectCluster> {
    clusters
        .into_iter()
        .map(|mut cl| {
            if cl.assets.len() >= 2 && cl.profile.composition != "embedded_table" {
                cl.profile.composition = "multi_panel".to_string();
                cl.recognizer_tags.push("multipanel_plate".to_string());
                cl.recognizer_tags = dedup_preserve(cl.recognizer_tags);
            }
            cl
        })
        .collect()
}

/// Tag vector/image clusters adjacent to `Scheme`/`Chart` captions.
pub fn recognize_scheme_diagrams(
    clusters: Vec<ObjectCluster>,
    captions: &[CaptionUnit],
) -> Vec<ObjectCluster> {
    clusters
        .into_iter()
        .map(|mut cl| {
            if !caption_ids_near(cl.bbox, captions, &["scheme", "chart"], 0.10).is_empty() {
                cl.recognizer_tags.push("scheme_diagram".to_string());
                cl.recognizer_tags = dedup_preserve(cl.recognizer_tags);
            }
            cl
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Entry point
// ---------------------------------------------------------------------------

/// Group one page's scientific assets into deterministic [`ObjectCluster`]s.
pub fn group_page_assets(
    page: i32,
    assets: &[AssetProposal],
    profiles: &BTreeMap<String, ObjectProfile>,
    pair_edges: &[PairEdgeScore],
    captions: &[CaptionUnit],
    options: GroupOptions,
) -> Vec<ObjectCluster> {
    let mut kept: Vec<AssetProposal> = assets
        .iter()
        .filter(|a| {
            profiles
                .get(&a.proposal_id)
                .is_none_or(|p| !FILTERED_ROLES.contains(&p.role.as_str()))
        })
        .cloned()
        .collect();
    if kept.is_empty() {
        return Vec::new();
    }

    kept.sort_by(|a, b| a.proposal_id.cmp(&b.proposal_id));

    let groups = premerge_groups(kept, options.max_nodes.max(1));
    let mut clusters: Vec<ObjectCluster> = groups
        .into_iter()
        .map(|g| {
            let reasons = if g.len() > 1 {
                vec!["premerged".to_string()]
            } else {
                Vec::new()
            };
            make_cluster(g, profiles, reasons, Vec::new(), Vec::new())
        })
        .collect();

    // Build flat upper-triangular Top-3 matrix ONLY over candidate clusters that can
    // possibly merge (for geo_w == 0, any node with >= 1 edge >= merge_threshold).
    // Cuts memory 5x-10x and keeps the matrix inside L2 cache at N=256+.
    let n = clusters.len();
    if n >= 2 {
        let geo_w = options.geo_boost_weight.clamp(0.0, 1.0);
        let thr = options.merge_threshold;
        let mut id_to_clu: BTreeMap<&str, usize> = BTreeMap::new();
        for (ci, cl) in clusters.iter().enumerate() {
            for a in &cl.assets {
                id_to_clu.insert(a.proposal_id.as_str(), ci);
            }
        }

        let mut is_cand = vec![geo_w > 0.0; n];
        if geo_w == 0.0 {
            for e in pair_edges {
                if e.probability >= thr && e.hard_barrier.as_deref().is_none_or(str::is_empty) {
                    if let (Some(&ci), Some(&cj)) = (
                        id_to_clu.get(e.src_id.as_str()),
                        id_to_clu.get(e.dst_id.as_str()),
                    ) {
                        if ci != cj {
                            is_cand[ci] = true;
                            is_cand[cj] = true;
                        }
                    }
                }
            }
        }

        let mut cand_clu_ids: Vec<usize> = Vec::new();
        let mut clu_to_m: Vec<usize> = vec![usize::MAX; n];
        for (ci, &flag) in is_cand.iter().enumerate() {
            if flag {
                clu_to_m[ci] = cand_clu_ids.len();
                cand_clu_ids.push(ci);
            }
        }
        let m = cand_clu_ids.len();
        if m >= 2 {
            let mut mat = vec![Top3::EMPTY; m * (m - 1) / 2];
            let mut active_clu: Vec<bool> = vec![true; n];
            let mut active_m: Vec<usize> = (0..m).collect();
            let mut min_ids: Vec<String> = cand_clu_ids
                .iter()
                .map(|&ci| min_id(&clusters[ci]).to_string())
                .collect();
            let mut clu_sizes: Vec<usize> = cand_clu_ids
                .iter()
                .map(|&ci| clusters[ci].assets.len())
                .collect();

            if geo_w > 0.0 {
                for a in 0..m {
                    for b in (a + 1)..m {
                        let mut cell = Top3::EMPTY;
                        for aa in &clusters[cand_clu_ids[a]].assets {
                            for bb in &clusters[cand_clu_ids[b]].assets {
                                cell.push(geo_w * default_geometric_affinity(aa.bbox, bb.bbox));
                            }
                        }
                        mat[tri_idx(a, b, m)] = cell;
                    }
                }
            }

            for e in pair_edges {
                let (Some(&ci), Some(&cj)) = (
                    id_to_clu.get(e.src_id.as_str()),
                    id_to_clu.get(e.dst_id.as_str()),
                ) else {
                    continue;
                };
                if ci == cj {
                    continue;
                }
                let ma = clu_to_m[ci];
                let mb = clu_to_m[cj];
                if ma == usize::MAX || mb == usize::MAX {
                    continue;
                }
                let cell = &mut mat[tri_idx(ma, mb, m)];
                if e.hard_barrier.as_deref().is_some_and(|s| !s.is_empty()) {
                    cell.barrier = true;
                }
                let score = if geo_w > 0.0 {
                    (1.0 - geo_w) * e.probability
                } else {
                    e.probability
                };
                if score > 0.0 {
                    cell.push(score);
                }
            }

            // Exact average-linkage loop with deterministic (-avg_score, ida, idb) tie-breaking.
            loop {
                let mut best_avg = f64::NEG_INFINITY;
                let mut best_ida: &str = "";
                let mut best_idb: &str = "";
                let mut best_pair: Option<(usize, usize)> = None;

                for pos_a in 0..active_m.len() {
                    let a = active_m[pos_a];
                    for &b in &active_m[(pos_a + 1)..] {
                        let cell = mat[tri_idx(a, b, m)];
                        if cell.barrier || cell.len == 0 {
                            continue;
                        }
                        let avg = cell.avg_for_sizes(clu_sizes[a], clu_sizes[b]);
                        if avg < thr {
                            continue;
                        }
                        let (ida, idb) = if min_ids[a] <= min_ids[b] {
                            (min_ids[a].as_str(), min_ids[b].as_str())
                        } else {
                            (min_ids[b].as_str(), min_ids[a].as_str())
                        };
                        let better = match best_pair {
                            None => true,
                            Some(_) => {
                                avg > best_avg
                                    || (avg == best_avg && (ida, idb) < (best_ida, best_idb))
                            }
                        };
                        if better {
                            best_avg = avg;
                            best_ida = ida;
                            best_idb = idb;
                            best_pair = Some((a, b));
                        }
                    }
                }

                let Some((a, b)) = best_pair else {
                    break;
                };
                let ci_idx = cand_clu_ids[a];
                let cj_idx = cand_clu_ids[b];

                let cj = std::mem::replace(
                    &mut clusters[cj_idx],
                    ObjectCluster {
                        cluster_id: String::new(),
                        page,
                        bbox: BBox::from_xyxy(0.0, 0.0, 0.0, 0.0),
                        assets: Vec::new(),
                        embedded_asset_ids: Vec::new(),
                        profile: ObjectProfile::default(),
                        float_region_ids: Vec::new(),
                        grouping_reasons: Vec::new(),
                        recognizer_tags: Vec::new(),
                    },
                );
                let ci = std::mem::replace(
                    &mut clusters[ci_idx],
                    ObjectCluster {
                        cluster_id: String::new(),
                        page,
                        bbox: BBox::from_xyxy(0.0, 0.0, 0.0, 0.0),
                        assets: Vec::new(),
                        embedded_asset_ids: Vec::new(),
                        profile: ObjectProfile::default(),
                        float_region_ids: Vec::new(),
                        grouping_reasons: Vec::new(),
                        recognizer_tags: Vec::new(),
                    },
                );
                clusters[ci_idx] = merge_clusters(ci, cj, "average_linkage", profiles);
                clu_sizes[a] += clu_sizes[b];
                if min_ids[b] < min_ids[a] {
                    min_ids[a] = min_ids[b].clone();
                }
                active_clu[cj_idx] = false;
                active_m.retain(|&idx| idx != b);

                for &k in &active_m {
                    if k == a {
                        continue;
                    }
                    let src = mat[tri_idx(b, k, m)];
                    let dst = &mut mat[tri_idx(a, k, m)];
                    dst.merge_from(&src);
                }
            }

            clusters = clusters
                .into_iter()
                .enumerate()
                .filter_map(|(idx, c)| if active_clu[idx] { Some(c) } else { None })
                .collect();
        }
    }

    clusters = grid_completion(clusters, pair_edges, profiles);
    clusters = recognize_composite_forest_plots(clusters, captions, pair_edges, profiles);
    clusters = recognize_table_structures(clusters, profiles);
    clusters = recognize_multipanel_plates(clusters);
    clusters = recognize_scheme_diagrams(clusters, captions);

    clusters.sort_by(|a, b| {
        round4(a.bbox.y0)
            .cmp(&round4(b.bbox.y0))
            .then_with(|| round4(a.bbox.x0).cmp(&round4(b.bbox.x0)))
            .then_with(|| a.cluster_id.cmp(&b.cluster_id))
    });
    for (idx, cl) in clusters.iter_mut().enumerate() {
        cl.cluster_id = format!("clu_p{page}_{idx}");
    }
    clusters
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    fn mk_asset(id: &str, page: i32, x0: f64, y0: f64, x1: f64, y1: f64) -> AssetProposal {
        AssetProposal {
            proposal_id: id.to_string(),
            page,
            bbox: BBox::from_xyxy(x0, y0, x1, y1),
            source_block_ids: vec![id.to_string()],
            has_table_html: false,
            float_region_ids: Vec::new(),
            features: BTreeMap::new(),
        }
    }

    #[test]
    fn clusters_with_barriers_and_tie_break() {
        let assets = vec![
            mk_asset("a3", 1, 0.55, 0.10, 0.90, 0.30),
            mk_asset("a1", 1, 0.10, 0.10, 0.45, 0.30),
            mk_asset("a2", 1, 0.10, 0.35, 0.45, 0.55),
        ];
        let edges = vec![
            PairEdgeScore {
                src_id: "a1".into(),
                dst_id: "a2".into(),
                probability: 0.85,
                hard_barrier: None,
            },
            PairEdgeScore {
                src_id: "a1".into(),
                dst_id: "a3".into(),
                probability: 0.90,
                hard_barrier: Some("caption_separator".into()),
            },
        ];
        let out = group_page_assets(
            1,
            &assets,
            &BTreeMap::new(),
            &edges,
            &[],
            GroupOptions::python_parity(),
        );
        assert_eq!(out.len(), 2);
        let merged = out.iter().find(|c| c.assets.len() == 2).unwrap();
        assert!(merged
            .recognizer_tags
            .contains(&"multipanel_plate".to_string()));
        assert_eq!(out[0].cluster_id, "clu_p1_0");
    }

    #[test]
    fn bench_64_and_256_nodes_release_speed() {
        for &n in &[64usize, 256usize] {
            let mut assets = Vec::with_capacity(n);
            let cols = (n as f64).sqrt().ceil() as usize;
            let step = 0.88 / cols as f64;
            for i in 0..n {
                let r = i / cols;
                let c = i % cols;
                let x0 = 0.05 + c as f64 * step;
                let y0 = 0.05 + r as f64 * step;
                assets.push(mk_asset(
                    &format!("a_{i:04}"),
                    1,
                    x0,
                    y0,
                    x0 + step * 0.8,
                    y0 + step * 0.8,
                ));
            }
            let mut edges = Vec::new();
            for i in 0..n {
                if (i + 1) % cols != 0 && i + 1 < n {
                    edges.push(PairEdgeScore {
                        src_id: format!("a_{i:04}"),
                        dst_id: format!("a_{:04}", i + 1),
                        probability: if i % 4 == 0 { 0.82 } else { 0.30 },
                        hard_barrier: None,
                    });
                }
            }
            let opts = GroupOptions::enhanced(n, 0.0);
            // Warmup once
            let _ = group_page_assets(1, &assets, &BTreeMap::new(), &edges, &[], opts);
            let iters = 10;
            let t0 = Instant::now();
            let mut last_len = 0;
            for _ in 0..iters {
                last_len = group_page_assets(1, &assets, &BTreeMap::new(), &edges, &[], opts).len();
            }
            let avg_us = t0.elapsed().as_secs_f64() * 1_000_000.0 / iters as f64;
            println!(
                "[grouping bench] n={n} max_nodes={n} clusters={last_len} avg={avg_us:.1} us ({:.4} ms)",
                avg_us / 1000.0
            );
            assert!(last_len > 0);
        }
    }
}
