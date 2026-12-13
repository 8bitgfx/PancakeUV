//! u64 bitboard packer with single-sided gutters.
//!
//! The board is `grid x grid` cells (`grid = res / cell_px`, 1024 at 2K), one bit per cell,
//! `grid / 64` words per row. Each island is rasterized *conservatively* (every cell the
//! triangle touches) into a raw mask, and that mask dilated by `pad` cells (Chebyshev) is the
//! collision probe. The probe is tested with bitwise `&` against the board, but only the raw
//! mask is stamped, so neighbouring islands end up exactly `>= pad` cells apart, never
//! double-padded. Placement is corner first-fit with run-length skip-ahead; the largest uniform
//! scale is found by a parallel multi-start search over scales, island orderings and board
//! corners (a corner other than top-left packs mirrored masks and mirrors the result back).

use rayon::prelude::*;

pub const ROT_0: u8 = 1;
pub const ROT_90: u8 = 2;
pub const ROT_180: u8 = 4;
pub const ROT_270: u8 = 8;

#[derive(Clone, serde::Serialize, serde::Deserialize)]
pub struct PackItem {
    /// Local-vertex UVs (image space, min at 0) in 3D length units including any texel boost.
    pub uv: Vec<[f64; 2]>,
    pub faces: Vec<[usize; 3]>,
    pub w: f64,
    pub h: f64,
    /// UV area in squared 3D units (boost included).
    pub area: f64,
    /// Allowed rotations bit set (`ROT_*`).
    pub rots: u8,
    /// 0 = hero, 1 = secondary, 2 = underside (sort key in some orderings).
    pub class_rank: u8,
}

#[derive(Clone, Copy, Debug)]
pub struct Placement {
    /// Quarter turns clockwise in image space: 0, 1 (90), 2 (180), 3 (270).
    pub quarter: u8,
    pub gx: usize,
    pub gy: usize,
}

pub struct PackResult {
    /// Cells per 3D unit.
    pub scale: f64,
    pub placements: Vec<Placement>,
    pub pad: usize,
    pub tries: usize,
    pub ordering: usize,
    /// Wall time per phase in ms: coarse sweep, coarse refine, fine finalize.
    pub phase_ms: [f64; 3],
    /// Final scale over the coarse-search optimum (1.0 when the fine pass found nothing larger).
    pub fine_gain: f64,
}

#[inline]
fn rot_point(p: [f64; 2], quarter: u8, w: f64, h: f64) -> [f64; 2] {
    match quarter {
        0 => p,
        1 => [h - p[1], p[0]],
        2 => [w - p[0], h - p[1]],
        _ => [p[1], w - p[0]],
    }
}

/// Final image-space position of a local UV in board cells.
#[inline]
pub fn place_point(item: &PackItem, pl: &Placement, scale: f64, pad: usize, p: [f64; 2]) -> [f64; 2] {
    let r = rot_point(p, pl.quarter, item.w, item.h);
    [
        (pl.gx + pad) as f64 + r[0] * scale,
        (pl.gy + pad) as f64 + r[1] * scale,
    ]
}

struct Mask {
    w: usize,
    h: usize,
    stride: usize,
    raw: Vec<u64>,
    /// Non-zero dilated words `(row, word_col, word)`, densest rows first (fast early reject).
    nz: Vec<(u32, u32, u64)>,
    probe_x: usize,
    probe_y: usize,
    /// Longest run of set cells in the probe row (which starts at `probe_x`): a board row needs
    /// a free run at least this long.
    need: usize,
    /// The most demanding rows `(row, longest run)`: cheap per-row rejection before any scan.
    key_rows: Vec<(u32, u32)>,
}

/// Longest run of set bits in a row and where it starts.
fn longest_run_start(row: &[u64]) -> (usize, usize) {
    let (mut best, mut best_start) = (0usize, 0usize);
    let (mut run, mut start) = (0usize, 0usize);
    for (wi, &w) in row.iter().enumerate() {
        if w == 0 {
            run = 0;
            continue;
        }
        if w == u64::MAX {
            if run == 0 {
                start = wi * 64;
            }
            run += 64;
            if run > best {
                best = run;
                best_start = start;
            }
            continue;
        }
        for b in 0..64 {
            if (w >> b) & 1 == 1 {
                if run == 0 {
                    start = wi * 64 + b;
                }
                run += 1;
                if run > best {
                    best = run;
                    best_start = start;
                }
            } else {
                run = 0;
            }
        }
    }
    (best, best_start)
}

/// Longest run of set bits in a row of words (bit 0 of word 0 = leftmost cell); with `invert`
/// it measures runs of clear bits instead.
fn max_run(row: &[u64], invert: bool) -> usize {
    let (mut best, mut run) = (0usize, 0usize);
    for &raw in row {
        let word = if invert { !raw } else { raw };
        if word == u64::MAX {
            run += 64;
            continue;
        }
        // the current run continues through the low (left) end of this word
        let low = word.trailing_ones() as usize;
        best = best.max(run + low);
        run = 0;
        let mut pos = low;
        while pos < 64 {
            let rest = word >> pos;
            if rest == 0 {
                break;
            }
            pos += rest.trailing_zeros() as usize;
            let ones = (word >> pos).trailing_ones() as usize;
            if pos + ones >= 64 {
                run = 64 - pos; // touches the high end: carries into the next word
                break;
            }
            best = best.max(ones);
            pos += ones;
        }
    }
    best.max(run)
}

fn max_one_run(row: &[u64]) -> usize {
    max_run(row, false)
}

#[inline]
fn fill_span(row: &mut [u64], first: usize, last: usize) {
    let (fw, lw) = (first >> 6, last >> 6);
    let lo_mask = u64::MAX << (first & 63);
    let hi_mask = u64::MAX >> (63 - (last & 63));
    if fw == lw {
        row[fw] |= lo_mask & hi_mask;
        return;
    }
    row[fw] |= lo_mask;
    for word in &mut row[fw + 1..lw] {
        *word = u64::MAX;
    }
    row[lw] |= hi_mask;
}

/// Marks every cell `[cx, cx+1) x [cy, cy+1)` that the closed triangle touches.
fn raster_conservative(p: [[f64; 2]; 3], words: &mut [u64], stride: usize, wc: usize, hc: usize) {
    let minx = p[0][0].min(p[1][0]).min(p[2][0]);
    let maxx = p[0][0].max(p[1][0]).max(p[2][0]);
    let miny = p[0][1].min(p[1][1]).min(p[2][1]);
    let maxy = p[0][1].max(p[1][1]).max(p[2][1]);
    let cx0 = (minx - 1e-7).floor().max(0.0) as usize;
    let cy0 = (miny - 1e-7).floor().max(0.0) as usize;
    let cx1 = ((maxx + 1e-7).floor() as usize).min(wc - 1);
    let cy1 = ((maxy + 1e-7).floor() as usize).min(hc - 1);
    if cx0 > cx1 || cy0 > cy1 {
        return;
    }
    let area2 = (p[1][0] - p[0][0]) * (p[2][1] - p[0][1]) - (p[1][1] - p[0][1]) * (p[2][0] - p[0][0]);
    if area2.abs() < 1e-12 {
        for cy in cy0..=cy1 {
            fill_span(&mut words[cy * stride..(cy + 1) * stride], cx0, cx1);
        }
        return;
    }
    let sgn = area2.signum();
    let mut edges = [(0.0f64, 0.0f64, 0.0f64, 0.0f64); 3];
    for (k, (i, j)) in [(0usize, 1usize), (1, 2), (2, 0)].into_iter().enumerate() {
        let dx = p[j][0] - p[i][0];
        let dy = p[j][1] - p[i][1];
        let (a, b, c) = (-dy * sgn, dx * sgn, (dy * p[i][0] - dx * p[i][1]) * sgn);
        let eps = 1e-7 * (a.abs() + b.abs());
        edges[k] = (a, b, c, eps);
    }
    for cy in cy0..=cy1 {
        let mut lo = cx0 as f64;
        let mut hi = cx1 as f64;
        for &(a, b, c, eps) in &edges {
            let by = b * (cy as f64 + if b > 0.0 { 1.0 } else { 0.0 });
            let rhs = -eps - by - c;
            if a > 0.0 {
                lo = lo.max((rhs / a - 1.0).ceil());
            } else if a < 0.0 {
                hi = hi.min((rhs / a).floor());
            } else if rhs > 0.0 {
                hi = -1.0;
            }
        }
        if lo <= hi && hi >= 0.0 {
            let first = lo.max(0.0) as usize;
            let last = (hi as usize).min(wc - 1);
            if first <= last {
                fill_span(&mut words[cy * stride..(cy + 1) * stride], first, last);
            }
        }
    }
}

fn build_mask(item: &PackItem, quarter: u8, scale: f64, pad: usize, grid: usize, pts: &mut Vec<[f64; 2]>) -> Option<Mask> {
    let (rw, rh) = if quarter & 1 == 1 { (item.h, item.w) } else { (item.w, item.h) };
    let inner_w = (rw * scale).ceil() as usize + 1;
    let inner_h = (rh * scale).ceil() as usize + 1;
    let w = inner_w + 2 * pad;
    let h = inner_h + 2 * pad;
    if w > grid || h > grid {
        return None;
    }
    let stride = w.div_ceil(64);
    let mut raw = vec![0u64; stride * h];
    pts.clear();
    pts.extend(item.uv.iter().map(|&p| {
        let r = rot_point(p, quarter, item.w, item.h);
        [pad as f64 + r[0] * scale, pad as f64 + r[1] * scale]
    }));
    for f in &item.faces {
        raster_conservative([pts[f[0]], pts[f[1]], pts[f[2]]], &mut raw, stride, w, h);
    }
    finish_mask(raw, w, h, stride, pad)
}

/// Mirrors a raw mask horizontally (`mx`) and / or vertically (`my`) within its box.
fn mirror_raw(raw: &[u64], w: usize, h: usize, stride: usize, mx: bool, my: bool) -> Vec<u64> {
    let mut out = vec![0u64; raw.len()];
    for r in 0..h {
        let src = &raw[r * stride..(r + 1) * stride];
        let dr = if my { h - 1 - r } else { r };
        let dst = &mut out[dr * stride..(dr + 1) * stride];
        if !mx {
            dst.copy_from_slice(src);
            continue;
        }
        for (wc, &word) in src.iter().enumerate() {
            let mut bits = word;
            while bits != 0 {
                let b = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let x = wc * 64 + b;
                let nx = w - 1 - x;
                dst[nx >> 6] |= 1u64 << (nx & 63);
            }
        }
    }
    out
}

/// The collision mask of an island packed toward another board corner: the island's raw cells
/// mirrored. Packing mirrored masks top-left and mirroring the resulting positions back gives an
/// exact, gutter-preserving layout of the original (unmirrored) islands.
fn mirrored_mask(m: &Mask, pad: usize, mx: bool, my: bool) -> Option<Mask> {
    finish_mask(mirror_raw(&m.raw, m.w, m.h, m.stride, mx, my), m.w, m.h, m.stride, pad)
}

/// Dilation, probe rows and key rows of a raw mask.
fn finish_mask(raw: Vec<u64>, w: usize, h: usize, stride: usize, pad: usize) -> Option<Mask> {
    // Chebyshev dilation by `pad`: horizontal then vertical.
    let rem = w & 63;
    let last_mask = if rem == 0 { u64::MAX } else { (1u64 << rem) - 1 };
    let mut hor = raw.clone();
    for _ in 0..pad {
        for row in 0..h {
            let off = row * stride;
            let mut carry = 0u64;
            for wc in 0..stride {
                let cur = hor[off + wc];
                let borrow = if wc + 1 < stride { (hor[off + wc + 1] & 1) << 63 } else { 0 };
                let d = cur | (cur << 1) | (cur >> 1) | carry | borrow;
                carry = cur >> 63;
                hor[off + wc] = if wc + 1 == stride { d & last_mask } else { d };
            }
        }
    }
    let mut dil = vec![0u64; stride * h];
    for row in 0..h {
        let r0 = row.saturating_sub(pad);
        let r1 = (row + pad).min(h - 1);
        for wc in 0..stride {
            let mut acc = 0u64;
            for r in r0..=r1 {
                acc |= hor[r * stride + wc];
            }
            dil[row * stride + wc] = acc;
        }
    }
    let mut rows: Vec<(u32, u32)> = Vec::with_capacity(h);
    let mut runs: Vec<(u32, u32)> = Vec::with_capacity(h);
    let (mut probe_y, mut need) = (0usize, 0usize);
    for row in 0..h {
        let rw = &dil[row * stride..(row + 1) * stride];
        let pop: u32 = rw.iter().map(|x| x.count_ones()).sum();
        if pop > 0 {
            rows.push((row as u32, pop));
            let run = max_one_run(rw);
            runs.push((row as u32, run as u32));
            if run > need {
                need = run;
                probe_y = row;
            }
        }
    }
    if need == 0 {
        return None;
    }
    let (_, probe_x) = longest_run_start(&dil[probe_y * stride..(probe_y + 1) * stride]);
    runs.sort_unstable_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    // spread the key rows: the longest, then the longest among rows far from those already taken
    let mut key_rows: Vec<(u32, u32)> = Vec::with_capacity(6);
    for &(r, run) in &runs {
        if key_rows.len() >= 6 {
            break;
        }
        if key_rows.iter().all(|&(kr, _)| (kr as i64 - r as i64).unsigned_abs() as usize >= h / 8 + 1) {
            key_rows.push((r, run));
        }
    }
    rows.sort_unstable_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    let mut nz = Vec::with_capacity(rows.len() * stride);
    for (row, _) in rows {
        for wc in 0..stride {
            let word = dil[row as usize * stride + wc];
            if word != 0 {
                nz.push((row, wc as u32, word));
            }
        }
    }
    Some(Mask { w, h, stride, raw, nz, probe_x, probe_y, need, key_rows })
}

/// Length of the run of set bits in `word` that ends at `bit` and extends toward bit 0.
#[inline]
fn set_run_below(word: u64, bit: usize) -> usize {
    (!(word << (63 - bit))).leading_zeros() as usize
}

struct Board {
    grid: usize,
    wpr: usize,
    rows: Vec<u64>,
    row_full: Vec<bool>,
    /// Longest run of free cells per row.
    free_run: Vec<usize>,
    free_cells: usize,
    first_open: usize,
}

impl Board {
    fn new(grid: usize) -> Self {
        let wpr = grid / 64;
        Self {
            grid,
            wpr,
            rows: vec![0; grid * wpr],
            row_full: vec![false; grid],
            free_run: vec![grid; grid],
            free_cells: grid * grid,
            first_open: 0,
        }
    }

    fn stamp(&mut self, m: &Mask, gx: usize, gy: usize) {
        let (ws, bs) = (gx >> 6, gx & 63);
        for r in 0..m.h {
            let py = gy + r;
            let br = py * self.wpr;
            for wc in 0..m.stride {
                let word = m.raw[r * m.stride + wc];
                if word == 0 {
                    continue;
                }
                let bc = ws + wc;
                let before = self.rows[br + bc].count_ones();
                self.rows[br + bc] |= word << bs;
                self.free_cells -= (self.rows[br + bc].count_ones() - before) as usize;
                if bs != 0 && bc + 1 < self.wpr {
                    let before = self.rows[br + bc + 1].count_ones();
                    self.rows[br + bc + 1] |= word >> (64 - bs);
                    self.free_cells -= (self.rows[br + bc + 1].count_ones() - before) as usize;
                }
            }
            self.free_run[py] = max_run(&self.rows[br..br + self.wpr], true);
            if !self.row_full[py] && self.free_run[py] == 0 {
                self.row_full[py] = true;
            }
        }
        while self.first_open < self.grid && self.row_full[self.first_open] {
            self.first_open += 1;
        }
    }

    /// 0 when the probe fits at `(gx, gy)`; otherwise how many cells right are sure to collide.
    #[inline]
    fn blocked_advance(&self, m: &Mask, gx: usize, gy: usize) -> usize {
        let (ws, bs) = (gx >> 6, gx & 63);
        let wpr = self.wpr;
        if bs == 0 {
            for &(row, wc, word) in &m.nz {
                let hit = self.rows[(gy + row as usize) * wpr + ws + wc as usize] & word;
                if hit != 0 {
                    return set_run_below(word, 63 - hit.leading_zeros() as usize);
                }
            }
        } else {
            let inv = 64 - bs;
            for &(row, wc, word) in &m.nz {
                let br = (gy + row as usize) * wpr;
                let bc = ws + wc as usize;
                let lower = self.rows[br + bc] & (word << bs);
                if lower != 0 {
                    return set_run_below(word, 63 - lower.leading_zeros() as usize - bs);
                }
                let upper = word >> inv;
                if upper != 0 && bc + 1 < wpr {
                    let uh = self.rows[br + bc + 1] & upper;
                    if uh != 0 {
                        return set_run_below(word, 63 - uh.leading_zeros() as usize + inv);
                    }
                }
            }
        }
        0
    }

    /// Number of consecutive free cells starting at cell `bx` of the row at `row_off` (capped at `cap`).
    #[inline]
    fn free_len_from(&self, row_off: usize, bx: usize, cap: usize) -> usize {
        let mut len = 0usize;
        let mut x = bx;
        while len < cap && x < self.grid {
            let word = !self.rows[row_off + (x >> 6)] >> (x & 63);
            let ones = word.trailing_ones() as usize;
            let avail = 64 - (x & 63);
            if ones < avail {
                return len + ones;
            }
            len += avail;
            x += avail;
        }
        len
    }

    /// Top-left first fit with rows `<= y_end`.
    fn find_fit(&self, m: &Mask, y_end: usize) -> Option<(usize, usize)> {
        if m.w > self.grid || m.h > self.grid {
            return None;
        }
        let max_x = self.grid - m.w;
        let max_y = (self.grid - m.h).min(y_end);
        let mut gy = self.first_open;
        'rows: while gy <= max_y {
            for &(r, run) in &m.key_rows {
                if self.free_run[gy + r as usize] < run as usize {
                    gy += 1;
                    continue 'rows;
                }
            }
            let py = gy + m.probe_y;
            let probe_off = py * self.wpr;
            let mut gx = 0usize;
            while gx <= max_x {
                let bx = gx + m.probe_x;
                let shifted = self.rows[probe_off + (bx >> 6)] >> (bx & 63);
                if shifted & 1 != 0 {
                    gx += (!shifted).trailing_zeros() as usize;
                    continue;
                }
                // free run starting at bx must hold the probe row's longest set run
                let free = self.free_len_from(probe_off, bx, m.need);
                if free < m.need {
                    gx += free + 1;
                    continue;
                }
                let blocked = self.blocked_advance(m, gx, gy);
                if blocked == 0 {
                    return Some((gx, gy));
                }
                gx += blocked;
            }
            gy += 1;
        }
        None
    }
}

/// Priority-promotion restarts per try in the refinement round.
const PROMOTION_RETRIES: usize = 4;

/// Orderings carried from the coarse search into the full-resolution pass.
const TOP_ORDERS: usize = 3;
/// Restarts per try in the fine (full-resolution) finalize pass.
const FINE_RETRIES: usize = 1;
/// Scale grid of the coarse refinement round (searched by bisection per strategy).
const REFINE_SCALES: usize = 24;
/// Scale steps of 0.6% tried above the coarse optimum on the full-resolution board.
const FINE_SCALES: usize = 10;

const QUARTERS: [(u8, u8, f64); 4] = [(ROT_0, 0, 0.0), (ROT_180, 2, 1.0), (ROT_90, 1, 2.0), (ROT_270, 3, 2.0)];

/// Every island's masks at one scale, indexed by quarter turn (`None`: rotation not allowed or
/// the island does not fit the board).
type MaskSet = Vec<[Option<Mask>; 4]>;

fn build_masks(items: &[PackItem], scale: f64, pad: usize, grid: usize) -> MaskSet {
    items
        .par_iter()
        .map(|item| {
            let mut pts = Vec::new();
            let mut set: [Option<Mask>; 4] = Default::default();
            for &(bit, quarter, _) in &QUARTERS {
                if item.rots & bit != 0 {
                    set[quarter as usize] = build_mask(item, quarter, scale, pad, grid, &mut pts);
                }
            }
            set
        })
        .collect()
}

/// Corner variants: bit 0 mirrors x (pack toward the right edge), bit 1 mirrors y (bottom).
const VARIANTS: usize = 4;

/// Mask sets of every corner variant in `need` (the rest stay `None`), all built from one raster.
fn build_variant_masks(items: &[PackItem], scale: f64, pad: usize, grid: usize, need: [bool; VARIANTS]) -> [Option<MaskSet>; VARIANTS] {
    let base = build_masks(items, scale, pad, grid);
    let mut out: [Option<MaskSet>; VARIANTS] = Default::default();
    for v in 1..VARIANTS {
        if need[v] {
            let (mx, my) = (v & 1 == 1, v & 2 == 2);
            out[v] = Some(
                base.par_iter()
                    .map(|set| {
                        let mut ms: [Option<Mask>; 4] = Default::default();
                        for q in 0..4 {
                            if let Some(m) = &set[q] {
                                ms[q] = mirrored_mask(m, pad, mx, my);
                            }
                        }
                        ms
                    })
                    .collect(),
            );
        }
    }
    if need[0] {
        out[0] = Some(base);
    }
    out
}

/// A packing strategy: an island ordering and the board corner it packs toward.
#[derive(Clone)]
struct Strat {
    order: Vec<usize>,
    var: u8,
}

fn needed_variants(orders: &[Strat], ords: &[usize]) -> [bool; VARIANTS] {
    let mut need = [false; VARIANTS];
    for &o in ords {
        need[orders[o].var as usize] = true;
    }
    need
}

/// Maps placements found on a mirrored board back to the real board (exact: cell mirroring).
fn unmirror(pl: &mut [Placement], masks: &MaskSet, var: u8, grid: usize) {
    if var == 0 {
        return;
    }
    for (i, p) in pl.iter_mut().enumerate() {
        let m = masks[i][p.quarter as usize].as_ref().expect("placed island has a mask");
        if var & 1 == 1 {
            p.gx = grid - p.gx - m.w;
        }
        if var & 2 == 2 {
            p.gy = grid - p.gy - m.h;
        }
    }
}

/// One greedy pass. `Err(Some(pos))`: the island at order position `pos` found no spot;
/// `Err(None)`: the free-area bound proves the rest cannot fit (no reordering can help).
fn try_pack_once<'a>(
    items: &[PackItem],
    masks: &'a MaskSet,
    order: &[usize],
    scale: f64,
    grid: usize,
    abort: &dyn Fn() -> bool,
) -> Result<Vec<Placement>, Option<usize>> {
    let mut board = Board::new(grid);
    let mut out = vec![Placement { quarter: 0, gx: 0, gy: 0 }; items.len()];
    // Necessary condition: every remaining island needs at least its area in free cells.
    let s2 = scale * scale;
    let mut remaining: f64 = order.iter().map(|&i| items[i].area * s2).sum();
    for (pos, &i) in order.iter().enumerate() {
        if remaining > board.free_cells as f64 || abort() {
            return Err(None);
        }
        remaining -= items[i].area * s2;
        let item = &items[i];
        let mut best: Option<(f64, Placement, &Mask)> = None;
        for &(bit, quarter, penalty) in &QUARTERS {
            if item.rots & bit == 0 {
                continue;
            }
            let Some(mask) = masks[i][quarter as usize].as_ref() else {
                continue;
            };
            let half_h = 0.5 * mask.h as f64;
            // a candidate scores its centre row plus the rotation penalty: only rows that can
            // still beat the best are searched
            let y_end = match &best {
                Some((score, _, _)) => {
                    let lim = score - half_h - penalty;
                    if lim < 0.0 {
                        continue;
                    }
                    lim.floor() as usize
                }
                None => usize::MAX,
            };
            let Some((gx, gy)) = board.find_fit(mask, y_end) else {
                continue;
            };
            let score = gy as f64 + half_h + penalty;
            if best.as_ref().is_none_or(|b| score < b.0) {
                best = Some((score, Placement { quarter, gx, gy }, mask));
            }
        }
        let Some((_, pl, mask)) = best else {
            return Err(Some(pos));
        };
        board.stamp(mask, pl.gx, pl.gy);
        out[i] = pl;
    }
    Ok(out)
}

/// Greedy pass with failure-driven priority promotion: an island that found no spot is moved to
/// the front of the order and the pass restarts (at most `retries` times).
fn try_pack(items: &[PackItem], masks: &MaskSet, order: &[usize], scale: f64, grid: usize, retries: usize, abort: &dyn Fn() -> bool) -> Option<Vec<Placement>> {
    let mut ord = order.to_vec();
    for _ in 0..=retries {
        match try_pack_once(items, masks, &ord, scale, grid, abort) {
            Ok(pl) => return Some(pl),
            Err(None) => return None,
            Err(Some(pos)) => {
                if pos == 0 {
                    return None;
                }
                let it = ord.remove(pos);
                ord.insert(0, it);
            }
        }
    }
    None
}

fn orderings(items: &[PackItem]) -> Vec<Vec<usize>> {
    let n = items.len();
    let key_sort = |key: &dyn Fn(&PackItem) -> f64| -> Vec<usize> {
        let mut o: Vec<usize> = (0..n).collect();
        o.sort_by(|&a, &b| {
            key(&items[a])
                .partial_cmp(&key(&items[b]))
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(a.cmp(&b))
        });
        o
    };
    let v = vec![
        // legacy: undersides last, then long & big first
        key_sort(&|it| it.class_rank.min(2) as f64 / 2.0 * 1e9 - it.w.max(it.h) * it.area.sqrt()),
        // tallest first (shelf-friendly, upright heights)
        key_sort(&|it| -(it.h + 1e-9 * it.area)),
        // largest dimension first
        key_sort(&|it| -it.w.max(it.h)),
        // largest area first
        key_sort(&|it| -it.area),
        // largest bounding box first
        key_sort(&|it| -(it.w * it.h)),
        // widest first
        key_sort(&|it| -(it.w + 1e-9 * it.area)),
        // half-perimeter first
        key_sort(&|it| -(it.w + it.h)),
        // most bounding-box waste first (concave islands claim their space early)
        key_sort(&|it| -(it.w * it.h - it.area)),
    ];
    v
}

/// Board corners tried by the multi-start search: top-left and top-right (mirrored x). Islands
/// are placed in the same order but hug the other side, which changes how the big early islands
/// leave room for the rest.
const CORNERS: [u8; 2] = [0, 1];

/// Every ordering toward every corner in [`CORNERS`].
fn strategies(items: &[PackItem]) -> Vec<Strat> {
    let ords = orderings(items);
    CORNERS.iter().flat_map(|&var| ords.iter().map(move |o| Strat { order: o.clone(), var })).collect()
}

type Job = (usize, usize, Option<Vec<Placement>>);

fn eval_jobs(items: &[PackItem], orders: &[Strat], scales: &[f64], ords: &[usize], grid: usize, pad: usize, retries: usize, early_abort: bool) -> Vec<Job> {
    let jobs: Vec<(usize, usize)> = (0..scales.len())
        .flat_map(|si| ords.iter().map(move |&oi| (si, oi)))
        .collect();
    // With `early_abort`, once some scale index succeeded, tries at smaller indices are pointless
    // and stop. The largest succeeding index is never aborted, so `pick` stays deterministic;
    // callers that look at every job's result (order ranking) must not abort.
    let best_ok = std::sync::atomic::AtomicIsize::new(-1);
    // masks depend only on the scale: build each scale's set once for all orderings and retries
    let need = needed_variants(orders, ords);
    let mask_sets: Vec<[Option<MaskSet>; VARIANTS]> = scales.par_iter().map(|&s| build_variant_masks(items, s, pad, grid, need)).collect();
    let res = jobs.par_iter()
        .map(|&(si, oi)| {
            let abort = || early_abort && best_ok.load(std::sync::atomic::Ordering::Relaxed) > si as isize;
            let st = &orders[oi];
            let masks = mask_sets[si][st.var as usize].as_ref().expect("variant masks built");
            let mut res = try_pack(items, masks, &st.order, scales[si], grid, retries, &abort);
            if let Some(pl) = res.as_mut() {
                unmirror(pl, masks, st.var, grid);
            }
            if res.is_some() {
                best_ok.fetch_max(si as isize, std::sync::atomic::Ordering::Relaxed);
            }
            (si, oi, res)
        })
        .collect::<Vec<_>>();
    res
}

/// Tries one bisection over `n` scales makes.
fn bisect_steps(n: usize) -> usize {
    (usize::BITS - n.leading_zeros()) as usize
}

/// Per-strategy bisection over a shared scale grid: each strategy climbs independently (about
/// log2(n) tries instead of n), and mask sets are built once per (scale, corner) on first use.
/// Returns, per strategy, its best fitting index (if any) as a job.
fn eval_bisect(items: &[PackItem], orders: &[Strat], scales: &[f64], ords: &[usize], grid: usize, pad: usize, retries: usize) -> Vec<Job> {
    use std::sync::OnceLock;
    let cache: Vec<Vec<OnceLock<MaskSet>>> = (0..scales.len()).map(|_| (0..VARIANTS).map(|_| OnceLock::new()).collect()).collect();
    let masks_at = |si: usize, var: u8| -> &MaskSet {
        // sequential build: a nested rayon join inside `get_or_init` can deadlock (a worker that
        // steals another strategy's task would block on this same cell)
        cache[si][var as usize].get_or_init(|| {
            let (mx, my) = (var & 1 == 1, var & 2 == 2);
            let mut pts = Vec::new();
            items
                .iter()
                .map(|item| {
                    let mut set: [Option<Mask>; 4] = Default::default();
                    for &(bit, quarter, _) in &QUARTERS {
                        if item.rots & bit != 0 {
                            let m = build_mask(item, quarter, scales[si], pad, grid, &mut pts);
                            set[quarter as usize] = if var == 0 { m } else { m.and_then(|m| mirrored_mask(&m, pad, mx, my)) };
                        }
                    }
                    set
                })
                .collect()
        })
    };
    ords.par_iter()
        .map(|&oi| {
            let st = &orders[oi];
            let never = || false;
            // invariant: indices < lo are assumed to fit, indices > hi failed
            let (mut lo, mut hi) = (0isize, scales.len() as isize - 1);
            let mut best: Option<(usize, Vec<Placement>)> = None;
            while lo <= hi {
                let mid = ((lo + hi) / 2) as usize;
                let masks = masks_at(mid, st.var);
                match try_pack(items, masks, &st.order, scales[mid], grid, retries, &never) {
                    Some(mut pl) => {
                        unmirror(&mut pl, masks, st.var, grid);
                        best = Some((mid, pl));
                        lo = mid as isize + 1;
                    }
                    None => hi = mid as isize - 1,
                }
            }
            match best {
                Some((si, pl)) => (si, oi, Some(pl)),
                None => (0, oi, None),
            }
        })
        .collect()
}

/// Largest scale index that fitted (ties: lowest ordering index).
fn pick(res: Vec<Job>) -> Option<(usize, usize, Vec<Placement>)> {
    let mut best: Option<(usize, usize, Vec<Placement>)> = None;
    for (si, oi, pl) in res {
        if let Some(pl) = pl {
            if best.as_ref().is_none_or(|b| si > b.0 || (si == b.0 && oi < b.1)) {
                best = Some((si, oi, pl));
            }
        }
    }
    best
}

/// Scale search on one board: a geometric sweep over the top-left orderings, then a
/// promotion-enabled refinement in which every strategy (ordering x corner) bisects its own best
/// scale. Returns (scale, strategy, placements, best strategies).
fn search(items: &[PackItem], orders: &[Strat], grid: usize, pad: usize, tries: &mut usize, phase_ms: &mut [f64; 3]) -> Option<(f64, usize, Vec<Placement>, Vec<usize>)> {
    let t0 = std::time::Instant::now();
    let total_area: f64 = items.iter().map(|it| it.area.max(1e-30)).sum();
    let max_dim = items.iter().map(|it| it.w.max(it.h)).fold(1e-30, f64::max);
    let g = grid as f64;
    let s_hi_cap = (g - 2.0 * pad as f64 - 2.0) / max_dim;
    let mut s_hi = (0.95 * g * g / total_area).sqrt().min(s_hi_cap);
    let mut s_lo = 0.35 * s_hi;
    let n_scales = 7usize;
    // corner variants tie with their top-left twins on the coarse sweep; only refine tells them apart
    let all: Vec<usize> = (0..orders.len()).filter(|&o| orders[o].var == 0).collect();
    let mut round1 = None;
    let mut top_orders: Vec<usize> = Vec::new();
    let mut scales: Vec<f64> = Vec::new();
    for _ in 0..12 {
        scales = (0..n_scales)
            .map(|k| s_lo * (s_hi / s_lo).powf(k as f64 / (n_scales - 1) as f64))
            .collect();
        *tries += scales.len() * all.len();
        let res = eval_jobs(items, orders, &scales, &all, grid, pad, 0, false);
        let mut best_per_order = vec![None::<usize>; orders.len()];
        for (si, oi, pl) in &res {
            if pl.is_some() && best_per_order[*oi].is_none_or(|b| *si > b) {
                best_per_order[*oi] = Some(*si);
            }
        }
        let mut ranked: Vec<usize> = (0..orders.len()).filter(|&o| best_per_order[o].is_some()).collect();
        ranked.sort_by_key(|&o| (std::cmp::Reverse(best_per_order[o].unwrap()), o));
        top_orders = ranked.into_iter().take(2).collect();
        round1 = pick(res);
        if round1.is_some() {
            break;
        }
        s_hi = s_lo;
        s_lo *= 0.35;
    }
    let (si, oi, pl) = round1?;
    phase_ms[0] += t0.elapsed().as_secs_f64() * 1000.0;
    let t1 = std::time::Instant::now();
    let mut best = (scales[si], oi, pl);
    if si + 1 < scales.len() {
        // Multi-start refinement: every strategy bisects its own way up a fine scale grid just
        // past the first plain-pass failure (promotion can succeed beyond it). Strategies tie on
        // the coarse sweep, so only this round tells them apart.
        let (a, b) = (scales[si], (scales[si + 1] * 1.12).min(s_hi_cap));
        let n_fine = REFINE_SCALES;
        let fine: Vec<f64> = (1..=n_fine)
            .map(|k| a * (b / a).powf(k as f64 / (n_fine + 1) as f64))
            .collect();
        let ords: Vec<usize> = (0..orders.len()).collect();
        *tries += bisect_steps(fine.len()) * ords.len();
        let res = eval_bisect(items, orders, &fine, &ords, grid, pad, PROMOTION_RETRIES);
        let mut per_order = vec![None::<usize>; orders.len()];
        for (fsi, foi, pl) in &res {
            if pl.is_some() && per_order[*foi].is_none_or(|b| *fsi > b) {
                per_order[*foi] = Some(*fsi);
            }
        }
        let mut ranked: Vec<usize> = (0..orders.len()).filter(|&o| per_order[o].is_some()).collect();
        ranked.sort_by_key(|&o| (std::cmp::Reverse(per_order[o].unwrap()), o));
        if !ranked.is_empty() {
            let mut ranked_full = ranked.clone();
            for o in top_orders.iter() {
                if !ranked_full.contains(o) {
                    ranked_full.push(*o);
                }
            }
            top_orders = ranked_full.into_iter().take(TOP_ORDERS).collect();
        }
        if let Some((fsi, foi, fpl)) = pick(res) {
            best = (fine[fsi], foi, fpl);
        }
    }
    phase_ms[1] += t1.elapsed().as_secs_f64() * 1000.0;
    Some((best.0, best.1, best.2, top_orders))
}

/// Packs all items at the largest uniform scale that fits (scale in board cells per 3D unit).
///
/// Coarse-to-fine: the scale search runs on a half-resolution board (4x fewer cells, gutter
/// rounded up to whole coarse cells, so it is never thinner), then one parallel pass on the full
/// board tries scales just above the coarse optimum and keeps the largest that fits.
pub fn pack(items: &[PackItem], grid: usize, pad: usize) -> Result<PackResult, String> {
    if items.is_empty() {
        return Ok(PackResult { scale: 1.0, placements: vec![], pad, tries: 0, ordering: 0, phase_ms: [0.0; 3], fine_gain: 1.0 });
    }
    let orders = strategies(items);
    let mut fine_gain = 1.0f64;
    let mut tries = 0usize;
    let mut phase_ms = [0.0f64; 3];
    let coarse = if grid >= 256 && grid.is_multiple_of(128) { grid / 2 } else { grid };
    if coarse == grid {
        let (scale, oi, pl, _) = search(items, &orders, grid, pad, &mut tries, &mut phase_ms)
            .ok_or_else(|| format!("packer could not place {} islands at any scale", items.len()))?;
        return Ok(PackResult { scale, placements: pl, pad, tries, ordering: oi, phase_ms, fine_gain });
    }
    let pad_c = pad.div_ceil(2);
    let (s_c, oi_c, pl_c, top) = search(items, &orders, coarse, pad_c, &mut tries, &mut phase_ms)
        .ok_or_else(|| format!("packer could not place {} islands at any scale", items.len()))?;
    let s0 = s_c * (grid as f64 / coarse as f64);
    let mut ords = top.clone();
    if !ords.contains(&oi_c) {
        ords.insert(0, oi_c);
    }
    ords.truncate(TOP_ORDERS);
    let factors: Vec<f64> = (1..=FINE_SCALES).map(|k| 1.0 + 0.006 * k as f64).collect();
    let scales: Vec<f64> = factors.iter().map(|f| s0 * f).collect();
    tries += bisect_steps(scales.len()) * ords.len();
    let t2 = std::time::Instant::now();
    let fine_res = pick(eval_bisect(items, &orders, &scales, &ords, grid, pad, FINE_RETRIES));
    phase_ms[2] += t2.elapsed().as_secs_f64() * 1000.0;
    if let Some((si, oi, pl)) = fine_res {
        fine_gain = factors[si];
        return Ok(PackResult { scale: scales[si], placements: pl, pad, tries, ordering: oi, phase_ms, fine_gain });
    }
    // The coarse layout mapped x2 is always valid on the fine board: each fine conservative cell
    // lies inside its coarse parent cell, and the coarse gutter (pad_c cells = 2 * pad_c fine
    // cells) is at least `pad` fine cells.
    let k = grid / coarse;
    let mapped: Vec<Placement> = pl_c
        .iter()
        .map(|p| Placement { quarter: p.quarter, gx: k * (p.gx + pad_c) - pad, gy: k * (p.gy + pad_c) - pad })
        .collect();
    Ok(PackResult { scale: s0, placements: mapped, pad, tries, ordering: oi_c, phase_ms, fine_gain })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn naive_run(row: &[u64], invert: bool) -> usize {
        let (mut best, mut run) = (0, 0);
        for &w in row {
            for b in 0..64 {
                let set = ((w >> b) & 1 == 1) != invert;
                if set {
                    run += 1;
                    best = best.max(run);
                } else {
                    run = 0;
                }
            }
        }
        best
    }

    #[test]
    fn max_run_matches_naive_bit_scan() {
        let mut x: u64 = 0x9E37_79B9_7F4A_7C15;
        for case in 0..4000 {
            let mut row = [0u64; 4];
            for w in &mut row {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                *w = match case % 5 {
                    0 => x,
                    1 => x | (x >> 3) | (x << 5),
                    2 => x & (x >> 1),
                    3 => if x & 1 == 0 { u64::MAX } else { x },
                    _ => if x & 2 == 0 { 0 } else { x },
                };
            }
            for inv in [false, true] {
                assert_eq!(max_run(&row, inv), naive_run(&row, inv), "row {row:x?} inv {inv}");
            }
        }
    }

    #[test]
    fn conservative_raster_covers_every_touched_cell() {
        // Sample many points inside random triangles; each point's cell must be marked.
        let mut x: u64 = 12345;
        let mut rnd = || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 11) as f64 / (1u64 << 53) as f64
        };
        let (wc, hc) = (70usize, 50usize);
        let stride = wc.div_ceil(64);
        for _ in 0..300 {
            let p = [
                [1.0 + rnd() * 66.0, 1.0 + rnd() * 46.0],
                [1.0 + rnd() * 66.0, 1.0 + rnd() * 46.0],
                [1.0 + rnd() * 66.0, 1.0 + rnd() * 46.0],
            ];
            let mut words = vec![0u64; stride * hc];
            raster_conservative(p, &mut words, stride, wc, hc);
            for _ in 0..400 {
                let (mut a, mut b) = (rnd(), rnd());
                if a + b > 1.0 {
                    a = 1.0 - a;
                    b = 1.0 - b;
                }
                let q = [
                    p[0][0] + a * (p[1][0] - p[0][0]) + b * (p[2][0] - p[0][0]),
                    p[0][1] + a * (p[1][1] - p[0][1]) + b * (p[2][1] - p[0][1]),
                ];
                let (cx, cy) = (q[0].floor() as usize, q[1].floor() as usize);
                assert!(words[cy * stride + (cx >> 6)] >> (cx & 63) & 1 == 1, "cell {cx},{cy} of {p:?} not marked");
            }
        }
    }

    #[test]
    fn quarter_turns_are_proper_rotations() {
        let (w, h) = (3.0, 2.0);
        for q in 0..4u8 {
            let a = rot_point([0.0, 0.0], q, w, h);
            let b = rot_point([1.0, 0.0], q, w, h);
            let c = rot_point([0.0, 1.0], q, w, h);
            let det = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
            assert!((det - 1.0).abs() < 1e-12, "quarter {q} det {det}");
            for p in [[0.0, 0.0], [w, 0.0], [0.0, h], [w, h]] {
                let r = rot_point(p, q, w, h);
                assert!(r[0] >= -1e-12 && r[1] >= -1e-12, "quarter {q} leaves the box");
            }
        }
    }

    /// L-shaped island of `a x b` (3D units) with a missing quadrant, triangulated.
    fn l_item(a: f64, b: f64, rots: u8) -> PackItem {
        let (ha, hb) = (0.5 * a, 0.5 * b);
        let uv = vec![[0.0, 0.0], [a, 0.0], [a, hb], [ha, hb], [ha, b], [0.0, b], [ha, 0.0], [0.0, hb]];
        let faces = vec![[0, 6, 3], [0, 3, 7], [6, 1, 2], [6, 2, 3], [7, 3, 4], [7, 4, 5]];
        PackItem { uv, faces, w: a, h: b, area: 0.75 * a * b, rots, class_rank: 1 }
    }

    #[test]
    fn every_corner_keeps_the_gutter_after_unmirroring() {
        let (grid, pad, scale) = (128usize, 3usize, 1.0f64);
        let mut items = Vec::new();
        for k in 0..14 {
            let rots = if k % 3 == 0 { ROT_0 } else { ROT_0 | ROT_90 | ROT_180 | ROT_270 };
            items.push(l_item(10.0 + (k * 7 % 19) as f64, 8.0 + (k * 5 % 13) as f64, rots));
        }
        let all = build_variant_masks(&items, scale, pad, grid, [true; VARIANTS]);
        let base = all[0].as_ref().unwrap();
        let order: Vec<usize> = (0..items.len()).collect();
        let mut layouts = Vec::new();
        for var in 0..VARIANTS as u8 {
            let masks = all[var as usize].as_ref().unwrap();
            let mut pl = try_pack(&items, masks, &order, scale, grid, 2, &|| false).expect("test set fits");
            unmirror(&mut pl, masks, var, grid);
            // owner grid of raw cells; raw cells of different islands must be >= `pad` apart
            // (Chebyshev). The conservative raster may touch a zero-area boundary cell, so this is
            // the guarantee the bitboard gives (the continuous gap is wider).
            let mut owner = vec![usize::MAX; grid * grid];
            let mut raw_cells: Vec<Vec<(usize, usize)>> = Vec::new();
            for i in 0..items.len() {
                let m = base[i][pl[i].quarter as usize].as_ref().unwrap();
                let mut cells = Vec::new();
                for r in 0..m.h {
                    for x in 0..m.w {
                        if (m.raw[r * m.stride + (x >> 6)] >> (x & 63)) & 1 == 1 {
                            let (gx, gy) = (pl[i].gx + x, pl[i].gy + r);
                            assert!(gx < grid && gy < grid, "corner {var}: island {i} leaves the board");
                            assert_eq!(owner[gy * grid + gx], usize::MAX, "corner {var}: raw overlap");
                            owner[gy * grid + gx] = i;
                            cells.push((gx, gy));
                        }
                    }
                }
                raw_cells.push(cells);
            }
            let reach = pad as isize - 1;
            for (i, cells) in raw_cells.iter().enumerate() {
                for &(x, y) in cells {
                    for dy in -reach..=reach {
                        for dx in -reach..=reach {
                            let (nx, ny) = (x as isize + dx, y as isize + dy);
                            if nx < 0 || ny < 0 || nx >= grid as isize || ny >= grid as isize {
                                continue;
                            }
                            let o = owner[ny as usize * grid + nx as usize];
                            assert!(o == usize::MAX || o == i, "corner {var}: islands {i} and {o} closer than the gutter");
                        }
                    }
                }
            }
            layouts.push(pl.iter().map(|p| (p.gx, p.gy, p.quarter)).collect::<Vec<_>>());
        }
        // the corners really are different starts
        assert_ne!(layouts[0], layouts[1]);
        assert_ne!(layouts[0], layouts[2]);
    }
}
