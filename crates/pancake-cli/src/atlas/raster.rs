//! Exact strict-interior rasterization at `res x res` and every pixel-level strict check.
//!
//! Matches the reference numpy rasterizer: pixel centres at integer coordinates of
//! `uv * res - 0.5`, strict interior when all barycentrics `> 1e-6`, padding band
//! `>= -0.02` (first writer wins), later primary faces overwrite earlier ones. Barycentrics are
//! evaluated with the triangle's corners in a canonical (lexicographic) order, so a stacked twin
//! whose UV corners are bitwise copies of its primary rasterizes to the exact same pixel set.
//! The image is split into row bands processed in parallel; faces are binned per band and
//! visited in ascending face id, so results are identical to the sequential loop.

use rayon::prelude::*;

const BAND: usize = 16;

pub struct RasterMaps {
    pub strict: Vec<i32>,
    pub fmap: Vec<i32>,
    pub b1: Vec<f32>,
    pub b2: Vec<f32>,
    pub overlap_px: u64,
    pub covered_px: u64,
}

struct Tri {
    face: u32,
    /// canonical corner order -> original corner index
    perm: [usize; 3],
    p: [[f64; 2]; 3],
    d: f64,
    x0: usize,
    x1: usize,
    y0: usize,
    y1: usize,
}

fn prep_tri(face: u32, uv: &[[f32; 2]; 3], res: usize) -> Option<Tri> {
    let mut perm = [0usize, 1, 2];
    perm.sort_by(|&a, &b| {
        (uv[a][0], uv[a][1])
            .partial_cmp(&(uv[b][0], uv[b][1]))
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let r = res as f64;
    let p = [
        [uv[perm[0]][0] as f64 * r - 0.5, uv[perm[0]][1] as f64 * r - 0.5],
        [uv[perm[1]][0] as f64 * r - 0.5, uv[perm[1]][1] as f64 * r - 0.5],
        [uv[perm[2]][0] as f64 * r - 0.5, uv[perm[2]][1] as f64 * r - 0.5],
    ];
    let minx = p[0][0].min(p[1][0]).min(p[2][0]);
    let maxx = p[0][0].max(p[1][0]).max(p[2][0]);
    let miny = p[0][1].min(p[1][1]).min(p[2][1]);
    let maxy = p[0][1].max(p[1][1]).max(p[2][1]);
    let x0 = minx.floor().max(0.0);
    let y0 = miny.floor().max(0.0);
    let x1 = maxx.ceil().min((res - 1) as f64);
    let y1 = maxy.ceil().min((res - 1) as f64);
    if !(x1 >= x0 && y1 >= y0) {
        return None;
    }
    let [a, b, c] = p;
    let d = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1]);
    if d.abs() < 1e-12 {
        return None;
    }
    Some(Tri { face, perm, p, d, x0: x0 as usize, x1: x1 as usize, y0: y0 as usize, y1: y1 as usize })
}

/// Barycentrics of pixel (x, y) in ORIGINAL corner order.
#[inline]
fn bary(t: &Tri, x: f64, y: f64) -> [f64; 3] {
    let [a, b, c] = t.p;
    let l0 = ((b[1] - c[1]) * (x - c[0]) + (c[0] - b[0]) * (y - c[1])) / t.d;
    let l1 = ((c[1] - a[1]) * (x - c[0]) + (a[0] - c[0]) * (y - c[1])) / t.d;
    let l2 = 1.0 - l0 - l1;
    let mut out = [0.0f64; 3];
    out[t.perm[0]] = l0;
    out[t.perm[1]] = l1;
    out[t.perm[2]] = l2;
    out
}

fn bin_tris(faces: &[u32], uv: &[[[f32; 2]; 3]], res: usize) -> (Vec<Tri>, Vec<Vec<u32>>) {
    let tris: Vec<Tri> = faces
        .par_iter()
        .filter_map(|&f| prep_tri(f, &uv[f as usize], res))
        .collect();
    let n_bands = res.div_ceil(BAND);
    let mut bins: Vec<Vec<u32>> = vec![Vec::new(); n_bands];
    for (ti, t) in tris.iter().enumerate() {
        for band in (t.y0 / BAND)..=(t.y1 / BAND) {
            bins[band].push(ti as u32);
        }
    }
    (tris, bins)
}

/// Rasterizes primary faces (`faces` ascending) and builds strict / padded maps.
pub fn raster_primary(faces: &[u32], uv: &[[[f32; 2]; 3]], res: usize, emit_b: bool) -> RasterMaps {
    let (tris, bins) = bin_tris(faces, uv, res);
    let npx = res * res;
    let mut strict = vec![-1i32; npx];
    let mut fmap = vec![-1i32; npx];
    let mut b1 = vec![0f32; if emit_b { npx } else { 0 }];
    let mut b2 = vec![0f32; if emit_b { npx } else { 0 }];
    let chunk = BAND * res;
    let b1_chunks: Vec<&mut [f32]> = if emit_b { b1.chunks_mut(chunk).collect() } else { Vec::new() };
    let b2_chunks: Vec<&mut [f32]> = if emit_b { b2.chunks_mut(chunk).collect() } else { Vec::new() };
    let mut b1_opt: Vec<Option<&mut [f32]>> = b1_chunks.into_iter().map(Some).collect();
    let mut b2_opt: Vec<Option<&mut [f32]>> = b2_chunks.into_iter().map(Some).collect();
    let n_bands = bins.len();
    b1_opt.resize_with(n_bands, || None);
    b2_opt.resize_with(n_bands, || None);

    let counts: Vec<(u64, u64)> = strict
        .par_chunks_mut(chunk)
        .zip(fmap.par_chunks_mut(chunk))
        .zip(b1_opt.par_iter_mut().zip(b2_opt.par_iter_mut()))
        .enumerate()
        .map(|(band, ((s_band, f_band), (b1o, b2o)))| {
            let row0 = band * BAND;
            let rows = s_band.len() / res;
            let mut hit = vec![0u8; rows * res];
            let mut pad_f = vec![-1i32; rows * res];
            let mut pad_b = vec![[0f32; 2]; if emit_b { rows * res } else { 0 }];
            let mut b1l = b1o.take();
            let mut b2l = b2o.take();
            for &ti in &bins[band] {
                let t = &tris[ti as usize];
                let ys = t.y0.max(row0);
                let ye = t.y1.min(row0 + rows - 1);
                for y in ys..=ye {
                    let off = (y - row0) * res;
                    for x in t.x0..=t.x1 {
                        let l = bary(t, x as f64, y as f64);
                        let i = off + x;
                        if l[0] > 1e-6 && l[1] > 1e-6 && l[2] > 1e-6 {
                            hit[i] = hit[i].saturating_add(1);
                            s_band[i] = t.face as i32;
                            if let (Some(b1s), Some(b2s)) = (b1l.as_deref_mut(), b2l.as_deref_mut()) {
                                b1s[i] = l[1] as f32;
                                b2s[i] = l[2] as f32;
                            }
                        } else if l[0] >= -0.02 && l[1] >= -0.02 && l[2] >= -0.02 && pad_f[i] < 0 {
                            pad_f[i] = t.face as i32;
                            if emit_b {
                                pad_b[i] = [l[1].clamp(0.0, 1.0) as f32, l[2].clamp(0.0, 1.0) as f32];
                            }
                        }
                    }
                }
            }
            let (mut ov, mut cov) = (0u64, 0u64);
            for i in 0..rows * res {
                if hit[i] > 1 {
                    ov += 1;
                }
                if hit[i] >= 1 {
                    cov += 1;
                    f_band[i] = s_band[i];
                } else if pad_f[i] >= 0 {
                    f_band[i] = pad_f[i];
                    if let (Some(b1s), Some(b2s)) = (b1l.as_deref_mut(), b2l.as_deref_mut()) {
                        b1s[i] = pad_b[i][0];
                        b2s[i] = pad_b[i][1];
                    }
                }
            }
            (ov, cov)
        })
        .collect();
    let overlap_px = counts.iter().map(|c| c.0).sum();
    let covered_px = counts.iter().map(|c| c.1).sum();
    RasterMaps { strict, fmap, b1, b2, overlap_px, covered_px }
}

/// Counts strict-interior pixels of stacked faces that fall outside their primary island
/// (`spill`) and those that land on ANOTHER island (`cross`).
pub fn stacked_spillover(
    stacked_faces: &[u32],
    uv: &[[[f32; 2]; 3]],
    chart_of_face: &[i32],
    strict: &[i32],
    res: usize,
) -> (u64, u64) {
    if stacked_faces.is_empty() {
        return (0, 0);
    }
    let (tris, bins) = bin_tris(stacked_faces, uv, res);
    bins.par_iter()
        .enumerate()
        .map(|(band, list)| {
            let row0 = band * BAND;
            let row1 = (row0 + BAND).min(res) - 1;
            let (mut spill, mut cross) = (0u64, 0u64);
            for &ti in list {
                let t = &tris[ti as usize];
                let my = chart_of_face[t.face as usize];
                for y in t.y0.max(row0)..=t.y1.min(row1) {
                    for x in t.x0..=t.x1 {
                        let l = bary(t, x as f64, y as f64);
                        if l[0] > 1e-6 && l[1] > 1e-6 && l[2] > 1e-6 {
                            let sf = strict[y * res + x];
                            let sub = if sf >= 0 { chart_of_face[sf as usize] } else { -1 };
                            if sub != my {
                                spill += 1;
                                if sub >= 0 {
                                    cross += 1;
                                }
                            }
                        }
                    }
                }
            }
            (spill, cross)
        })
        .reduce(|| (0, 0), |a, b| (a.0 + b.0, a.1 + b.1))
}

/// Share of occupied pixels within the 7x7 elliptical erosion border (cv2 MORPH_ELLIPSE,
/// out-of-image never erodes).
pub fn border_3px_pct(strict: &[i32], res: usize) -> f64 {
    // cv2.getStructuringElement(MORPH_ELLIPSE, (7, 7)) half-widths per row offset -3..=3
    const HALF: [i64; 7] = [0, 2, 3, 3, 3, 2, 0];
    let r = res as i64;
    let (border, occ): (u64, u64) = (0..res)
        .into_par_iter()
        .map(|y| {
            let (mut b, mut o) = (0u64, 0u64);
            for x in 0..res {
                if strict[y * res + x] < 0 {
                    continue;
                }
                o += 1;
                let mut is_border = false;
                'k: for (k, &hw) in HALF.iter().enumerate() {
                    let yy = y as i64 + k as i64 - 3;
                    if yy < 0 || yy >= r {
                        continue;
                    }
                    for dx in -hw..=hw {
                        let xx = x as i64 + dx;
                        if xx < 0 || xx >= r {
                            continue;
                        }
                        if strict[(yy * r + xx) as usize] < 0 {
                            is_border = true;
                            break 'k;
                        }
                    }
                }
                if is_border {
                    b += 1;
                }
            }
            (b, o)
        })
        .reduce(|| (0, 0), |a, b| (a.0 + b.0, a.1 + b.1));
    100.0 * border as f64 / occ.max(1) as f64
}
