//! Dead-level upright orientation by pure 2D orthogonal Procrustes.
//!
//! Every chart is rigidly rotated (det = +1, never reflected) to best match the orthographic
//! view an artist would paint it from:
//! - side / front / rear panels (|n.y| <= 0.62): `up3 = +Y`, viewed along their horizontal normal;
//! - top / bottom panels: `up3 = +Z` (front of the model points up), viewed from above / below.
//!
//! With `out` the viewing normal, the screen axes are `right3 = up3 x out` and `up3`; target
//! image coordinates are `(p . right3, -(p . up3))` (v grows downward). There is no PCA snap: a
//! door, a hull side or a torso keeps its world horizontal exactly horizontal. A chart whose
//! surface winding is mirrored relative to that view (inverted normals) is fitted against the
//! mirrored view instead, which keeps it upright without ever flipping its UVs.

pub struct OrientedChart {
    /// UV per local vertex, image space (v down), min corner at 0, length units = 3D units.
    pub uv: Vec<[f64; 2]>,
    pub w: f64,
    pub h: f64,
    pub area3: f64,
    pub is_under: bool,
    pub is_top_bottom: bool,
    pub mirrored_view: bool,
    /// Residual-free fit quality in [0, 1]: |sum w R(src).tgt| / sqrt(|src|^2 |tgt|^2).
    pub fit: f64,
}

#[derive(Clone, Copy)]
struct ViewFit {
    cos: f64,
    sin: f64,
    mirrored: bool,
    fit: f64,
}

/// Best proper rotation of the image-space chart onto the orthographic view `(up3, out)`
/// (or its mirror for inverted winding), with normalized fit quality in [0, 1].
#[allow(clippy::too_many_arguments)]
fn procrustes_view(
    global_faces: &[u32],
    local_faces: &[[usize; 3]],
    src_v: &[[f64; 2]],
    vw: &[[f64; 3]],
    fw: &[[u32; 3]],
    face_area: &[f64],
    up3: [f64; 3],
    out: [f64; 3],
) -> ViewFit {
    let right3 = cross(up3, out);
    let mut wsum = 0.0f64;
    let mut sc = [0.0f64; 2];
    let mut tc = [0.0f64; 2];
    for (lf, &gf) in local_faces.iter().zip(global_faces) {
        let a = face_area[gf as usize];
        let t = fw[gf as usize];
        for k in 0..3 {
            let s = src_v[lf[k]];
            let p = vw[t[k] as usize];
            sc[0] += a * s[0];
            sc[1] += a * s[1];
            tc[0] += a * dot(p, right3);
            tc[1] -= a * dot(p, up3);
            wsum += a;
        }
    }
    let wsum = wsum.max(1e-300);
    sc = [sc[0] / wsum, sc[1] / wsum];
    tc = [tc[0] / wsum, tc[1] / wsum];
    let (mut c_num, mut s_num, mut cm_num, mut sm_num, mut ss, mut tt) = (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for (lf, &gf) in local_faces.iter().zip(global_faces) {
        let a = face_area[gf as usize];
        let t = fw[gf as usize];
        for k in 0..3 {
            let s = src_v[lf[k]];
            let p = vw[t[k] as usize];
            let (sx, sy) = (s[0] - sc[0], s[1] - sc[1]);
            let (tx, ty) = (dot(p, right3) - tc[0], -dot(p, up3) - tc[1]);
            c_num += a * (sx * tx + sy * ty);
            s_num += a * (sx * ty - sy * tx);
            cm_num += a * (-sx * tx + sy * ty);
            sm_num += a * (sx * ty + sy * tx);
            ss += a * (sx * sx + sy * sy);
            tt += a * (tx * tx + ty * ty);
        }
    }
    let direct = c_num.hypot(s_num);
    let mirrored = cm_num.hypot(sm_num);
    let mirrored_view = mirrored > direct * 1.0001;
    let (c, s, best) = if mirrored_view { (cm_num, sm_num, mirrored) } else { (c_num, s_num, direct) };
    let fit = if ss > 0.0 && tt > 0.0 { best / (ss * tt).sqrt() } else { 0.0 };
    let (cos, sin) = if best > 1e-300 { (c / best, s / best) } else { (1.0, 0.0) };
    ViewFit { cos, sin, mirrored: mirrored_view, fit }
}

/// Dominant-region rotation: per-face 2D Procrustes angles onto the view, weighted by area and
/// how squarely the face looks at the view, then the circular mode (0.5 deg bins, +-2 deg
/// smoothing) refined by the weighted mean within +-4 deg of the peak. A chart spanning two
/// planes (an L roof, a door plus a sill) gets its dominant region exactly level instead of a
/// least-squares compromise that tilts both.
#[allow(clippy::too_many_arguments)]
fn dominant_angle(
    global_faces: &[u32],
    local_faces: &[[usize; 3]],
    src_v: &[[f64; 2]],
    vw: &[[f64; 3]],
    fw: &[[u32; 3]],
    fnrm: &[[f64; 3]],
    face_area: &[f64],
    up3: [f64; 3],
    out: [f64; 3],
    mirrored: bool,
) -> Option<f64> {
    const BINS: usize = 720;
    let right3 = cross(up3, out);
    let mx = if mirrored { -1.0 } else { 1.0 };
    let mut angles: Vec<(f64, f64)> = Vec::with_capacity(local_faces.len());
    let mut hist = vec![0.0f64; BINS];
    for (lf, &gf) in local_faces.iter().zip(global_faces) {
        let facing = dot(fnrm[gf as usize], out).abs();
        if facing < 0.2 {
            continue;
        }
        let t = fw[gf as usize];
        let s: [[f64; 2]; 3] = [src_v[lf[0]], src_v[lf[1]], src_v[lf[2]]];
        let tg: [[f64; 2]; 3] = [0, 1, 2].map(|k| {
            let p = vw[t[k] as usize];
            [mx * dot(p, right3), -dot(p, up3)]
        });
        let sc = [(s[0][0] + s[1][0] + s[2][0]) / 3.0, (s[0][1] + s[1][1] + s[2][1]) / 3.0];
        let tc = [(tg[0][0] + tg[1][0] + tg[2][0]) / 3.0, (tg[0][1] + tg[1][1] + tg[2][1]) / 3.0];
        let (mut c, mut sn) = (0.0f64, 0.0f64);
        for k in 0..3 {
            let (sx, sy) = (s[k][0] - sc[0], s[k][1] - sc[1]);
            let (tx, ty) = (tg[k][0] - tc[0], tg[k][1] - tc[1]);
            c += sx * tx + sy * ty;
            sn += sx * ty - sy * tx;
        }
        if c.hypot(sn) < 1e-300 {
            continue;
        }
        let th = sn.atan2(c);
        let w = face_area[gf as usize] * facing * facing;
        angles.push((th, w));
        let bin = (((th + std::f64::consts::PI) / std::f64::consts::TAU) * BINS as f64) as isize;
        hist[bin.rem_euclid(BINS as isize) as usize] += w;
    }
    if angles.is_empty() {
        return None;
    }
    let mut best = (0usize, -1.0f64);
    for b in 0..BINS {
        let mut acc = 0.0;
        for d in -4isize..=4 {
            acc += hist[(b as isize + d).rem_euclid(BINS as isize) as usize];
        }
        if acc > best.1 {
            best = (b, acc);
        }
    }
    let peak = (best.0 as f64 + 0.5) / BINS as f64 * std::f64::consts::TAU - std::f64::consts::PI;
    let (mut sx, mut sy) = (0.0f64, 0.0f64);
    for &(th, w) in &angles {
        let mut d = th - peak;
        d = (d + std::f64::consts::PI).rem_euclid(std::f64::consts::TAU) - std::f64::consts::PI;
        if d.abs() <= 4.0f64.to_radians() {
            sx += w * th.cos();
            sy += w * th.sin();
        }
    }
    Some(if sx == 0.0 && sy == 0.0 { peak } else { sy.atan2(sx) })
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// `global_faces[i]` is the mesh face of local face `local_faces[i]`; `uvs_raw` come straight
/// from PancakeUV (v up, any rotation).
/// Dominant horizontal yaw of the model (radians, in (-pi/4, pi/4]) from length-weighted
/// horizontal edge directions folded mod 90 deg, plus its concentration in [0, 1]. Top / bottom
/// panels have no gravity "level", so they align to the model's own frame: for an
/// axis-aligned car this is 0 (front = +Z), for a house modelled at 25 deg it is 25 deg.
pub fn model_yaw(vw: &[[f64; 3]], fw: &[[u32; 3]]) -> (f64, f64) {
    let (mut c4, mut s4, mut wsum) = (0.0f64, 0.0f64, 0.0f64);
    for t in fw {
        for k in 0..3 {
            let (a, b) = (t[k], t[(k + 1) % 3]);
            if a > b {
                continue; // each undirected edge of a manifold mesh once (approximately)
            }
            let (p, q) = (vw[a as usize], vw[b as usize]);
            let d = [q[0] - p[0], q[1] - p[1], q[2] - p[2]];
            let len = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
            let hl = (d[0] * d[0] + d[2] * d[2]).sqrt();
            if len < 1e-12 || hl < 1e-12 {
                continue;
            }
            let horiz = hl / len;
            let w = len * horiz.powi(4);
            let th = d[2].atan2(d[0]);
            c4 += w * (4.0 * th).cos();
            s4 += w * (4.0 * th).sin();
            wsum += w;
        }
    }
    if wsum <= 0.0 {
        return (0.0, 0.0);
    }
    (s4.atan2(c4) / 4.0, (c4 * c4 + s4 * s4).sqrt() / wsum)
}

#[allow(clippy::too_many_arguments)]
pub fn orient_chart(
    global_faces: &[u32],
    local_faces: &[[usize; 3]],
    uvs_raw: &[[f64; 2]],
    vw: &[[f64; 3]],
    fw: &[[u32; 3]],
    fnrm: &[[f64; 3]],
    face_area: &[f64],
    yaw: f64,
) -> OrientedChart {
    // Image-space source (v down) keeps PancakeUV's orientation-preserving map consistent with the
    // (right, -up) view target.
    let src_v: Vec<[f64; 2]> = uvs_raw.iter().map(|p| [p[0], -p[1]]).collect();

    let mut avg_n = [0.0f64; 3];
    let mut area3 = 0.0f64;
    let mut ny_mean = 0.0f64;
    let mut ctr = [0.0f64; 3];
    for &gf in global_faces {
        let a = face_area[gf as usize];
        let n = fnrm[gf as usize];
        for k in 0..3 {
            avg_n[k] += n[k] * a;
        }
        area3 += a;
        ny_mean += n[1];
        for &v in &fw[gf as usize] {
            for k in 0..3 {
                ctr[k] += vw[v as usize][k];
            }
        }
    }
    let nfc = global_faces.len().max(1) as f64;
    ny_mean /= nfc;
    for c in &mut ctr {
        *c /= 3.0 * nfc;
    }
    let nl = dot(avg_n, avg_n).sqrt();
    if nl > 1e-12 {
        for c in &mut avg_n {
            *c /= nl;
        }
    }
    // Candidate artist views: side/front/rear (up = +Y, viewed along the horizontal normal) and
    // top/bottom (up = +Z, viewed from above / below). The normal-based class is the default; the
    // other view wins only when its Procrustes fit is clearly better (e.g. a side strip that
    // wraps onto the roof, whose mixed normal crosses the threshold).
    let default_top = avg_n[1].abs() > 0.62;
    let side_view = {
        let h = [avg_n[0], 0.0, avg_n[2]];
        let hl = dot(h, h).sqrt();
        let out = if hl > 1e-6 { [h[0] / hl, 0.0, h[2] / hl] } else { [0.0, 0.0, 1.0] };
        ([0.0, 1.0, 0.0], out)
    };
    // Model front axis: +Z rotated by the model yaw about +Y (yaw = 0 for axis-aligned models).
    let front = [-yaw.sin(), 0.0, yaw.cos()];
    let front = if yaw == 0.0 { [0.0, 0.0, 1.0] } else { front };
    let top_view = (front, [0.0, if avg_n[1] >= 0.0 { 1.0 } else { -1.0 }, 0.0]);
    let fit_side = procrustes_view(global_faces, local_faces, &src_v, vw, fw, face_area, side_view.0, side_view.1);
    let fit_top = procrustes_view(global_faces, local_faces, &src_v, vw, fw, face_area, top_view.0, top_view.1);
    let (default_fit, other_fit) = if default_top { (fit_top, fit_side) } else { (fit_side, fit_top) };
    let use_other = other_fit.fit > default_fit.fit + 0.08;
    let is_top_bottom = default_top != use_other;
    let chosen = if use_other { other_fit } else { default_fit };
    let (mut ct, mut st, mirrored_view, fit) = (chosen.cos, chosen.sin, chosen.mirrored, chosen.fit);
    let view = if is_top_bottom { top_view } else { side_view };
    if let Some(th) = dominant_angle(global_faces, local_faces, &src_v, vw, fw, fnrm, face_area, view.0, view.1, mirrored_view) {
        ct = th.cos();
        st = th.sin();
    }

    let mut uv: Vec<[f64; 2]> = src_v
        .iter()
        .map(|p| [ct * p[0] - st * p[1], st * p[0] + ct * p[1]])
        .collect();

    // Scale to 3D units so all charts share one texel density.
    let mut area2 = 0.0f64;
    for lf in local_faces {
        let (p0, p1, p2) = (uv[lf[0]], uv[lf[1]], uv[lf[2]]);
        area2 += 0.5 * ((p1[0] - p0[0]) * (p2[1] - p0[1]) - (p1[1] - p0[1]) * (p2[0] - p0[0])).abs();
    }
    if area2 > 1e-300 && area3 > 1e-300 {
        let k = (area3 / area2).sqrt();
        for p in &mut uv {
            p[0] *= k;
            p[1] *= k;
        }
    }
    let mut lo = [f64::INFINITY; 2];
    let mut hi = [f64::NEG_INFINITY; 2];
    for p in &uv {
        lo[0] = lo[0].min(p[0]);
        lo[1] = lo[1].min(p[1]);
        hi[0] = hi[0].max(p[0]);
        hi[1] = hi[1].max(p[1]);
    }
    for p in &mut uv {
        p[0] -= lo[0];
        p[1] -= lo[1];
    }
    OrientedChart {
        uv,
        w: (hi[0] - lo[0]).max(0.0),
        h: (hi[1] - lo[1]).max(0.0),
        area3,
        is_under: ny_mean < -0.50 && ctr[1] < -0.02,
        is_top_bottom,
        mirrored_view,
        fit,
    }
}
