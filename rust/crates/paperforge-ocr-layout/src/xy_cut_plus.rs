//! Exact Rust port of `paperforge_ocr.evidence.blueprint.xy_cut_plus_order`.

use paperforge_ocr_ir::BBox;

use crate::LayoutBlock;

const LAYOUT_CHROME_ROLES: &[&str] = &[
    "page_header",
    "page_footer",
    "noise",
    "frontmatter_noise",
    "watermark",
    "formula_number",
    "figure_inner_text",
];

const LAYOUT_CHROME_RAW_LABELS: &[&str] =
    &["header", "header_image", "footer", "footer_image", "number"];

/// Return `true` when block is non-content chrome/noise excluded from layout cuts.
#[inline]
pub fn is_layout_chrome_block(block: &LayoutBlock) -> bool {
    let role = block.role.to_ascii_lowercase();
    if LAYOUT_CHROME_ROLES.contains(&role.as_str()) {
        return true;
    }
    let rl = block.raw_label.to_ascii_lowercase();
    LAYOUT_CHROME_RAW_LABELS.contains(&rl.as_str())
}

#[derive(Clone, Copy)]
struct IndexedBox {
    orig_i: usize,
    x0: f64,
    y0: f64,
    x1: f64,
    y1: f64,
}

#[derive(Clone, Copy)]
enum Axis {
    X,
    Y,
}

fn find_cuts(items: &[IndexedBox], axis: Axis, min_gap: f64) -> Vec<Vec<IndexedBox>> {
    if items.len() <= 1 {
        return vec![items.to_vec()];
    }
    let mut s_items = items.to_vec();
    s_items.sort_by(|a, b| {
        let (a_lo, a_hi, b_lo, b_hi) = match axis {
            Axis::X => (a.x0, a.x1, b.x0, b.x1),
            Axis::Y => (a.y0, a.y1, b.y0, b.y1),
        };
        a_lo.total_cmp(&b_lo)
            .then_with(|| a_hi.total_cmp(&b_hi))
            .then_with(|| a.orig_i.cmp(&b.orig_i))
    });

    let hi = |it: &IndexedBox| match axis {
        Axis::X => it.x1,
        Axis::Y => it.y1,
    };
    let lo = |it: &IndexedBox| match axis {
        Axis::X => it.x0,
        Axis::Y => it.y0,
    };

    let mut groups: Vec<Vec<IndexedBox>> = vec![vec![s_items[0]]];
    let mut cur_max = hi(&s_items[0]);
    for it in s_items.into_iter().skip(1) {
        if lo(&it) - cur_max >= min_gap {
            cur_max = hi(&it);
            groups.push(vec![it]);
        } else {
            let h = hi(&it);
            if h > cur_max {
                cur_max = h;
            }
            groups.last_mut().expect("non-empty groups").push(it);
        }
    }
    groups
}

fn group_y_bounds(group: &[IndexedBox]) -> (f64, f64) {
    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for it in group {
        if it.y0 < min_y {
            min_y = it.y0;
        }
        if it.y1 > max_y {
            max_y = it.y1;
        }
    }
    (min_y, max_y)
}

fn find_tight_gutter_groups(
    items: &[IndexedBox],
    pw: f64,
    ph: f64,
    tight_x_gap: f64,
    v_rules: &[BBox],
) -> Option<Vec<Vec<IndexedBox>>> {
    let tight_groups = find_cuts(items, Axis::X, tight_x_gap);
    if tight_groups.len() >= 2 {
        if tight_groups.len() == 2 {
            let g_l = &tight_groups[0];
            let g_r = &tight_groups[1];
            let max_l_x1 = g_l.iter().map(|it| it.x1).fold(f64::NEG_INFINITY, f64::max);
            let min_r_x0 = g_r.iter().map(|it| it.x0).fold(f64::INFINITY, f64::min);
            let cut_x = 0.5 * (max_l_x1 + min_r_x0);
            let (ly0, ly1) = group_y_bounds(g_l);
            let (ry0, ry1) = group_y_bounds(g_r);
            let y_l = ly1 - ly0;
            let y_r = ry1 - ry0;
            if (0.32 * pw <= cut_x && cut_x <= 0.68 * pw)
                && (g_l.len() >= 2 || g_r.len() >= 2 || y_l.min(y_r) >= ph * 0.04)
            {
                return Some(tight_groups);
            }
        }
        if tight_groups.iter().any(|g| {
            let (y0, y1) = group_y_bounds(g);
            g.len() >= 2 && (y1 - y0) >= ph * 0.06
        }) {
            return Some(tight_groups);
        }
    }

    if !v_rules.is_empty() {
        let (items_y0, items_y1) = group_y_bounds(items);
        for vr in v_rules {
            let rx_norm = vr.x0;
            if !((0.42..=0.58).contains(&rx_norm) && (vr.y1 - vr.y0) >= 0.20) {
                continue;
            }
            if vr.y1 * ph < items_y0 || vr.y0 * ph > items_y1 {
                continue;
            }
            let rx = rx_norm * pw;
            let left_v: Vec<IndexedBox> = items
                .iter()
                .copied()
                .filter(|it| 0.5 * (it.x0 + it.x1) <= rx)
                .collect();
            let right_v: Vec<IndexedBox> = items
                .iter()
                .copied()
                .filter(|it| 0.5 * (it.x0 + it.x1) > rx)
                .collect();
            if !left_v.is_empty()
                && !right_v.is_empty()
                && left_v.iter().all(|it| it.x1 <= rx + pw * 0.02)
                && right_v.iter().all(|it| it.x0 >= rx - pw * 0.02)
            {
                return Some(vec![left_v, right_v]);
            }
        }
    }

    if items.len() >= 4 {
        let mut cand_xs: Vec<f64> = items
            .iter()
            .filter_map(|it| {
                if pw * 0.42 <= it.x1 && it.x1 <= pw * 0.58 {
                    Some(it.x1)
                } else {
                    None
                }
            })
            .collect();
        cand_xs.sort_by(f64::total_cmp);
        cand_xs.dedup_by(|a, b| *a == *b);
        let tol = pw * 0.003;
        for cx in cand_xs {
            let left_p: Vec<IndexedBox> = items
                .iter()
                .copied()
                .filter(|it| 0.5 * (it.x0 + it.x1) <= cx)
                .collect();
            let right_p: Vec<IndexedBox> = items
                .iter()
                .copied()
                .filter(|it| 0.5 * (it.x0 + it.x1) > cx)
                .collect();
            if left_p.len() < 2 || right_p.len() < 2 {
                continue;
            }
            let max_l = left_p
                .iter()
                .map(|it| it.x1)
                .fold(f64::NEG_INFINITY, f64::max);
            let min_r = right_p.iter().map(|it| it.x0).fold(f64::INFINITY, f64::min);
            if max_l > cx + tol || min_r < cx - tol {
                continue;
            }
            let (ly0, ly1) = group_y_bounds(&left_p);
            let (ry0, ry1) = group_y_bounds(&right_p);
            if ly1.min(ry1) > ly0.max(ry0) {
                return Some(vec![left_p, right_p]);
            }
        }
    }

    None
}

fn sort_reading_fallback(items: &[IndexedBox], out: &mut Vec<usize>) {
    let mut s = items.to_vec();
    s.sort_by(|a, b| {
        a.y0.total_cmp(&b.y0)
            .then_with(|| a.x0.total_cmp(&b.x0))
            .then_with(|| a.orig_i.cmp(&b.orig_i))
    });
    for it in s {
        out.push(it.orig_i);
    }
}

struct XyCtx<'a> {
    pw: f64,
    ph: f64,
    min_x_gap: f64,
    tight_x_gap: f64,
    min_y_gap: f64,
    v_rules: &'a [BBox],
}

fn recursive_xy(items: &[IndexedBox], depth: usize, ctx: &XyCtx<'_>, out: &mut Vec<usize>) {
    if items.is_empty() {
        return;
    }
    if items.len() == 1 {
        out.push(items[0].orig_i);
        return;
    }
    if depth > 14 {
        sort_reading_fallback(items, out);
        return;
    }

    let mut v_groups = find_cuts(items, Axis::X, ctx.min_x_gap);
    if v_groups.len() < 2 {
        if let Some(tight_groups) =
            find_tight_gutter_groups(items, ctx.pw, ctx.ph, ctx.tight_x_gap, ctx.v_rules)
        {
            v_groups = tight_groups;
        }
    }
    if v_groups.len() >= 2 {
        for vg in &v_groups {
            recursive_xy(vg, depth + 1, ctx, out);
        }
        return;
    }

    let h_groups = find_cuts(items, Axis::Y, ctx.min_y_gap);
    if h_groups.len() >= 2 {
        for hg in &h_groups {
            recursive_xy(hg, depth + 1, ctx, out);
        }
        return;
    }

    sort_reading_fallback(items, out);
}

/// Compute XY-Cut++ reading order as indices into `blocks`.
///
/// Exact line-for-line match of `paperforge_ocr.evidence.blueprint.xy_cut_plus_order`.
pub fn xy_cut_plus_order_indices(
    blocks: &[LayoutBlock],
    page_width: f64,
    page_height: f64,
    v_rules: &[BBox],
) -> Vec<usize> {
    if blocks.len() <= 1 {
        return (0..blocks.len()).collect();
    }

    let mut chrome_raw: Vec<(usize, Option<[f64; 4]>)> = Vec::new();
    let mut no_bbox: Vec<usize> = Vec::new();
    let mut indexed: Vec<IndexedBox> = Vec::with_capacity(blocks.len());
    let mut max_x = page_width;
    let mut max_y = page_height;

    for (orig_i, b) in blocks.iter().enumerate() {
        let coords = b.bbox.filter(|&arr| arr[2] > arr[0] && arr[3] > arr[1]);
        if let Some(c) = coords {
            if c[2] > max_x {
                max_x = c[2];
            }
            if c[3] > max_y {
                max_y = c[3];
            }
        }
        if is_layout_chrome_block(b) {
            chrome_raw.push((orig_i, coords));
        } else if let Some(c) = coords {
            indexed.push(IndexedBox {
                orig_i,
                x0: c[0],
                y0: c[1],
                x1: c[2],
                y1: c[3],
            });
        } else {
            no_bbox.push(orig_i);
        }
    }

    let pw = max_x.max(1e-6);
    let ph = max_y.max(1e-6);

    let mut top_chrome_items: Vec<(f64, f64, usize)> = Vec::new();
    let mut bot_chrome_items: Vec<(f64, f64, usize)> = Vec::new();
    for (orig_i, coords) in chrome_raw {
        match coords {
            None => bot_chrome_items.push((f64::INFINITY, f64::INFINITY, orig_i)),
            Some(c) if 0.5 * (c[1] + c[3]) < ph * 0.5 => {
                top_chrome_items.push((c[1], c[0], orig_i));
            }
            Some(c) => {
                bot_chrome_items.push((c[1], c[0], orig_i));
            }
        }
    }
    let chrome_cmp = |a: &(f64, f64, usize), b: &(f64, f64, usize)| {
        a.0.total_cmp(&b.0)
            .then_with(|| a.1.total_cmp(&b.1))
            .then_with(|| a.2.cmp(&b.2))
    };
    top_chrome_items.sort_by(chrome_cmp);
    bot_chrome_items.sort_by(chrome_cmp);

    let mut ordered = Vec::with_capacity(blocks.len());
    ordered.extend(top_chrome_items.iter().map(|t| t.2));
    ordered.extend(no_bbox.iter().copied());

    if indexed.len() <= 1 {
        ordered.extend(indexed.iter().map(|it| it.orig_i));
        ordered.extend(bot_chrome_items.iter().map(|t| t.2));
        return ordered;
    }

    let mut min_x_gap = pw * 0.012;
    let mut tight_x_gap = pw * 0.004;
    let mut min_y_gap = ph * 0.008;
    if pw > 20.0 {
        min_x_gap = min_x_gap.max(4.0);
        tight_x_gap = tight_x_gap.max(1.5);
    }
    if ph > 20.0 {
        min_y_gap = min_y_gap.max(3.0);
    }

    let narrow_items: Vec<IndexedBox> = indexed
        .iter()
        .copied()
        .filter(|it| (it.x1 - it.x0) < pw * 0.52)
        .collect();
    let col_narrow_items: Vec<IndexedBox> = narrow_items
        .iter()
        .copied()
        .filter(|it| !(it.x0 < pw * 0.48 && it.x1 > pw * 0.52))
        .collect();

    let mut spanning: Vec<IndexedBox> = Vec::new();
    let mut regular: Vec<IndexedBox> = Vec::new();

    if narrow_items.len() >= 2 {
        for it in indexed {
            let w = it.x1 - it.x0;
            let h = it.y1 - it.y0;
            let crosses_mid = it.x0 < pw * 0.44 && it.x1 > pw * 0.56;
            if w >= pw * 0.58 && crosses_mid {
                spanning.push(it);
            } else if col_narrow_items.len() >= 2 && it.x0 < pw * 0.48 && it.x1 > pw * 0.52 {
                let mut has_col_overlap = false;
                for o in &col_narrow_items {
                    if o.orig_i == it.orig_i {
                        continue;
                    }
                    let ov_y = it.y1.min(o.y1) - it.y0.max(o.y0);
                    if ov_y > (ph * 0.004).max(h.min(o.y1 - o.y0) * 0.15) {
                        has_col_overlap = true;
                        break;
                    }
                }
                if !has_col_overlap {
                    spanning.push(it);
                } else {
                    regular.push(it);
                }
            } else {
                regular.push(it);
            }
        }
    } else {
        regular = indexed;
    }

    let ctx = XyCtx {
        pw,
        ph,
        min_x_gap,
        tight_x_gap,
        min_y_gap,
        v_rules,
    };

    if spanning.is_empty() {
        recursive_xy(&regular, 0, &ctx, &mut ordered);
        ordered.extend(bot_chrome_items.iter().map(|t| t.2));
        return ordered;
    }

    spanning.sort_by(|a, b| {
        a.y0.total_cmp(&b.y0)
            .then_with(|| a.x0.total_cmp(&b.x0))
            .then_with(|| a.orig_i.cmp(&b.orig_i))
    });

    let mut bands: Vec<Vec<IndexedBox>> = vec![Vec::new(); spanning.len() + 1];
    for it in regular {
        let y_mid = 0.5 * (it.y0 + it.y1);
        let mut placed = spanning.len();
        for (s_idx, sp) in spanning.iter().enumerate() {
            let sp_mid = 0.5 * (sp.y0 + sp.y1);
            if y_mid < sp_mid {
                placed = s_idx;
                break;
            }
        }
        bands[placed].push(it);
    }

    for (b_idx, band_items) in bands.iter().enumerate() {
        if !band_items.is_empty() {
            recursive_xy(band_items, 0, &ctx, &mut ordered);
        }
        if b_idx < spanning.len() {
            ordered.push(spanning[b_idx].orig_i);
        }
    }
    ordered.extend(bot_chrome_items.iter().map(|t| t.2));
    ordered
}

/// Convenience wrapper returning ordered `block_id` strings.
pub fn xy_cut_plus_order_ids(
    blocks: &[LayoutBlock],
    page_width: f64,
    page_height: f64,
    v_rules: &[BBox],
) -> Vec<String> {
    xy_cut_plus_order_indices(blocks, page_width, page_height, v_rules)
        .into_iter()
        .map(|i| blocks[i].block_id.clone())
        .collect()
}
