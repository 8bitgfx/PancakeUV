//! Auto-panel seams: split giant body components (> `split_pct` of all faces) into clean
//! 6-axis panels plus a concave interior-pocket label, snapped to real 3D creases.

use rayon::prelude::*;

/// `(neighbour face, shared edge length, dihedral angle in degrees)`.
pub type FaceAdj = Vec<Vec<(u32, f64, f64)>>;

/// Edge adjacency over undirected edges shared by exactly two faces.
pub fn build_face_adjacency(vw: &[[f64; 3]], fw: &[[u32; 3]], fnrm: &[[f64; 3]]) -> FaceAdj {
    let mut keyed: Vec<(u64, u32)> = Vec::with_capacity(fw.len() * 3);
    for (fi, t) in fw.iter().enumerate() {
        for k in 0..3 {
            let (u, w) = (t[k], t[(k + 1) % 3]);
            let (lo, hi) = if u < w { (u, w) } else { (w, u) };
            keyed.push((((lo as u64) << 32) | hi as u64, fi as u32));
        }
    }
    keyed.par_sort_unstable();
    let mut adj: FaceAdj = vec![Vec::new(); fw.len()];
    let mut i = 0usize;
    while i < keyed.len() {
        let mut j = i + 1;
        while j < keyed.len() && keyed[j].0 == keyed[i].0 {
            j += 1;
        }
        if j - i == 2 {
            let (f1, f2) = (keyed[i].1 as usize, keyed[i + 1].1 as usize);
            let key = keyed[i].0;
            let (u, w) = ((key >> 32) as usize, (key & 0xFFFF_FFFF) as usize);
            let elen = ((vw[u][0] - vw[w][0]).powi(2) + (vw[u][1] - vw[w][1]).powi(2) + (vw[u][2] - vw[w][2]).powi(2)).sqrt();
            let n1 = fnrm[f1];
            let n2 = fnrm[f2];
            let dot = (n1[0] * n2[0] + n1[1] * n2[1] + n1[2] * n2[2]).clamp(-1.0, 1.0);
            let dih = dot.acos().to_degrees();
            adj[f1].push((f2 as u32, elen, dih));
            adj[f2].push((f1 as u32, elen, dih));
        }
        i = j;
    }
    adj
}

const AXES: [[f64; 3]; 6] = [
    [1.0, 0.0, 0.0],
    [-1.0, 0.0, 0.0],
    [0.0, 1.0, 0.0],
    [0.0, -1.0, 0.0],
    [0.0, 0.0, 1.0],
    [0.0, 0.0, -1.0],
];

/// Picks the max score label; ties go to the label first inserted (self label first).
#[inline]
fn argmax_ordered(scores: &[f64; 7], order: &[u8], n_order: usize) -> u8 {
    let mut best = order[0];
    for &l in &order[1..n_order] {
        if scores[l as usize] > scores[best as usize] {
            best = l;
        }
    }
    best
}

fn panel_labels(
    faces: &[u32],
    vw: &[[f64; 3]],
    fw: &[[u32; 3]],
    fnrm: &[[f64; 3]],
    adj: &FaceAdj,
    in_comp: &dyn Fn(u32) -> bool,
) -> Vec<(u32, u8)> {
    let n = faces.len();
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for &f in faces {
        for &v in &fw[f as usize] {
            for a in 0..3 {
                lo[a] = lo[a].min(vw[v as usize][a]);
                hi[a] = hi[a].max(vw[v as usize][a]);
            }
        }
    }
    let ctr = [0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1]), 0.5 * (lo[2] + hi[2])];
    // local index lookup
    let mut local_of = crate::atlas::hash::FxMap::<u32, u32>::default();
    local_of.reserve(n);
    for (i, &f) in faces.iter().enumerate() {
        local_of.insert(f, i as u32);
    }
    // local adjacency restricted to the component
    let ladj: Vec<Vec<(u32, f64, f64)>> = faces
        .iter()
        .map(|&f| {
            adj[f as usize]
                .iter()
                .filter(|(nb, _, _)| in_comp(*nb))
                .map(|&(nb, el, dh)| (local_of[&nb], el, dh))
                .collect()
        })
        .collect();

    let mut lbl: Vec<u8> = faces
        .iter()
        .map(|&f| {
            let t = fw[f as usize];
            let c = [
                (vw[t[0] as usize][0] + vw[t[1] as usize][0] + vw[t[2] as usize][0]) / 3.0,
                (vw[t[0] as usize][1] + vw[t[1] as usize][1] + vw[t[2] as usize][1]) / 3.0,
                (vw[t[0] as usize][2] + vw[t[1] as usize][2] + vw[t[2] as usize][2]) / 3.0,
            ];
            let od = [c[0] - ctr[0], c[1] - ctr[1], c[2] - ctr[2]];
            let ol = (od[0] * od[0] + od[1] * od[1] + od[2] * od[2]).sqrt().max(1e-6);
            let n = fnrm[f as usize];
            let dot_out = (n[0] * od[0] + n[1] * od[1] + n[2] * od[2]) / ol;
            if dot_out < -0.25 && n[1] < 0.25 {
                6u8
            } else {
                let mut best = 0usize;
                let mut best_v = f64::NEG_INFINITY;
                for (k, ax) in AXES.iter().enumerate() {
                    let v = ax[0] * n[0] + ax[1] * n[1] + ax[2] * n[2];
                    if v > best_v {
                        best_v = v;
                        best = k;
                    }
                }
                best as u8
            }
        })
        .collect();

    // 10 Jacobi smoothing sweeps weighted by edge length and crease sharpness.
    for _ in 0..10 {
        let nxt: Vec<u8> = (0..n)
            .into_par_iter()
            .map(|i| {
                let mut scores = [0.0f64; 7];
                let mut order = [0u8; 7];
                let mut seen = [false; 7];
                let mut n_order = 0usize;
                let mut push = |l: u8, w: f64, scores: &mut [f64; 7]| {
                    if !seen[l as usize] {
                        seen[l as usize] = true;
                        order[n_order] = l;
                        n_order += 1;
                    }
                    scores[l as usize] += w;
                };
                push(lbl[i], 0.35, &mut scores);
                for &(nb, el, dh) in &ladj[i] {
                    let w = el * if dh < 28.0 { 4.0 } else if dh < 45.0 { 1.0 } else { 0.02 };
                    push(lbl[nb as usize], w, &mut scores);
                }
                argmax_ordered(&scores, &order, n_order)
            })
            .collect();
        lbl = nxt;
    }

    // Absorb tiny sub-patches (< 35 faces) into their longest-boundary neighbour label.
    let mut stack: Vec<u32> = Vec::new();
    let mut patch: Vec<u32> = Vec::new();
    for _ in 0..4 {
        let mut seen = vec![false; n];
        for start in 0..n {
            if seen[start] {
                continue;
            }
            let l0 = lbl[start];
            stack.clear();
            patch.clear();
            stack.push(start as u32);
            seen[start] = true;
            while let Some(cur) = stack.pop() {
                patch.push(cur);
                for &(nb, _, _) in &ladj[cur as usize] {
                    if !seen[nb as usize] && lbl[nb as usize] == l0 {
                        seen[nb as usize] = true;
                        stack.push(nb);
                    }
                }
            }
            if patch.len() < 35 {
                let mut nb_len = [0.0f64; 7];
                let mut order = [0u8; 7];
                let mut in_order = [false; 7];
                let mut n_order = 0usize;
                for &pf in &patch {
                    for &(nb, el, _) in &ladj[pf as usize] {
                        let l = lbl[nb as usize];
                        if l != l0 {
                            if !in_order[l as usize] {
                                in_order[l as usize] = true;
                                order[n_order] = l;
                                n_order += 1;
                            }
                            nb_len[l as usize] += el;
                        }
                    }
                }
                if n_order > 0 {
                    let best = argmax_ordered(&nb_len, &order, n_order);
                    for &pf in &patch {
                        lbl[pf as usize] = best;
                    }
                }
            }
        }
    }
    faces.iter().zip(lbl).map(|(&f, l)| (f, l)).collect()
}

/// Hard-surface vs organic evidence for one giant shell.
#[derive(Clone, Copy, Debug, Default)]
pub struct ShellStats {
    /// Share of the panel-seam length that runs along a real crease (dihedral >= 25 deg).
    pub seam_on_crease: f64,
    /// Share of all edge length that is near-flat (dihedral < 3 deg): large planar panels.
    pub flat_share: f64,
    /// Share of all edge length on hard creases (dihedral >= 35 deg).
    pub crease_share: f64,
    /// Share of all edge length in the organic mid band (8 deg <= dihedral < 35 deg).
    pub mid_share: f64,
    /// Smooth regions (flood fill across edges with dihedral < 25 deg) per face: faceted
    /// organic shells break into many small facets, hard-surface shells into few large panels.
    pub regions_per_face: f64,
    /// Area share of smooth regions that each hold at least 2% of the shell's area.
    pub big_region_share: f64,
    /// Hard-surface score (> 0 = hard surface).
    pub hard_score: f64,
}

/// Auto-panel seams of one giant shell plus its hard-surface / organic classification.
pub struct ShellPanels {
    pub comp: usize,
    pub faces: usize,
    pub seams: Vec<(u32, u32)>,
    pub stats: ShellStats,
    pub hard: bool,
}

/// Smooth-region dihedral threshold (degrees) for the fragmentation statistics.
const REGION_DIHEDRAL_DEG: f64 = 25.0;
/// A shell is organic only when it is this fragmented into smooth regions...
const ORGANIC_MIN_REGIONS_PER_FACE: f64 = 0.12;
/// ...and its large smooth regions cover at most this share of its area.
const ORGANIC_MAX_BIG_REGION_SHARE: f64 = 0.70;

/// Classifies a giant shell as hard surface (true) or organic (false).
///
/// Hard-surface shells (car bodies, hulls, walls) are a few large smooth panels separated by
/// sharp feature lines: flood-filling across edges below 25 deg gives few regions, and the big
/// ones cover most of the area. Organic creatures and characters (smooth or faceted low-poly)
/// bend everywhere: the same flood fill shatters into many small facets. Both signals must agree
/// before a shell counts as organic, so an uncertain shell keeps its (safe) forced panel seams.
fn classify_shell(stats: &mut ShellStats) -> bool {
    let frag = (stats.regions_per_face - ORGANIC_MIN_REGIONS_PER_FACE) / ORGANIC_MIN_REGIONS_PER_FACE;
    let spread = (ORGANIC_MAX_BIG_REGION_SHARE - stats.big_region_share) / ORGANIC_MAX_BIG_REGION_SHARE;
    // Positive when either signal says "hard surface".
    stats.hard_score = -(frag.min(spread));
    stats.hard_score >= 0.0
}

/// Smooth-region fragmentation of a shell: (regions per face, area share of regions >= 2%).
fn smooth_region_stats(faces: &[u32], vw: &[[f64; 3]], fw: &[[u32; 3]], adj: &FaceAdj, in_comp: &dyn Fn(u32) -> bool) -> (f64, f64) {
    let area = |f: u32| -> f64 {
        let t = fw[f as usize];
        let (p0, p1, p2) = (vw[t[0] as usize], vw[t[1] as usize], vw[t[2] as usize]);
        let e1 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
        let e2 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
        let c = [e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]];
        0.5 * (c[0] * c[0] + c[1] * c[1] + c[2] * c[2]).sqrt()
    };
    let mut seen = crate::atlas::hash::FxMap::<u32, ()>::default();
    seen.reserve(faces.len());
    let total: f64 = faces.iter().map(|&f| area(f)).sum::<f64>().max(1e-300);
    let mut region_areas: Vec<f64> = Vec::new();
    let mut stack = Vec::new();
    for &f0 in faces {
        if seen.contains_key(&f0) {
            continue;
        }
        seen.insert(f0, ());
        stack.push(f0);
        let mut acc = 0.0f64;
        while let Some(f) = stack.pop() {
            acc += area(f);
            for &(nb, _, dh) in &adj[f as usize] {
                if dh < REGION_DIHEDRAL_DEG && in_comp(nb) && !seen.contains_key(&nb) {
                    seen.insert(nb, ());
                    stack.push(nb);
                }
            }
        }
        region_areas.push(acc / total);
    }
    let big: f64 = region_areas.iter().filter(|&&a| a >= 0.02).sum();
    (region_areas.len() as f64 / faces.len().max(1) as f64, big)
}

/// Auto-panel seams per giant shell (> `split_pct` of all faces), each with its classification.
pub fn compute_auto_panel_seams(
    vw: &[[f64; 3]],
    fw: &[[u32; 3]],
    fnrm: &[[f64; 3]],
    comp_faces: &[Vec<u32>],
    comp_id: &[u32],
    candidate_comps: &[usize],
    adj: &FaceAdj,
    split_pct: f64,
) -> Vec<ShellPanels> {
    let n_f = fw.len();
    let threshold = 400usize.max((n_f as f64 * split_pct) as usize);
    let big: Vec<usize> = candidate_comps
        .iter()
        .copied()
        .filter(|&c| comp_faces[c].len() > threshold)
        .collect();
    let mut out = Vec::new();
    for cid in big {
        let faces = &comp_faces[cid];
        let in_comp = |f: u32| comp_id[f as usize] as usize == cid;
        let labels = panel_labels(faces, vw, fw, fnrm, adj, &in_comp);
        let mut lbl_of = crate::atlas::hash::FxMap::<u32, u8>::default();
        lbl_of.reserve(labels.len());
        for &(f, l) in &labels {
            lbl_of.insert(f, l);
        }
        let mut seams: Vec<(u32, u32)> = Vec::new();
        let (mut seam_len, mut seam_crease_len) = (0.0f64, 0.0f64);
        let (mut all_len, mut flat_len, mut crease_len, mut mid_len) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        for &(f, l) in &labels {
            let t = fw[f as usize];
            for &(nb, el, dh) in &adj[f as usize] {
                if nb <= f || !in_comp(nb) {
                    continue;
                }
                all_len += el;
                if dh < 3.0 {
                    flat_len += el;
                } else if dh >= 35.0 {
                    crease_len += el;
                }
                if (8.0..35.0).contains(&dh) {
                    mid_len += el;
                }
                if lbl_of[&nb] != l {
                    let tn = fw[nb as usize];
                    let shared: Vec<u32> = t.iter().copied().filter(|v| tn.contains(v)).collect();
                    if shared.len() == 2 {
                        let (u, v) = (shared[0].min(shared[1]), shared[0].max(shared[1]));
                        seams.push((u, v));
                        seam_len += el;
                        if dh >= 25.0 {
                            seam_crease_len += el;
                        }
                    }
                }
            }
        }
        let all_len = all_len.max(1e-300);
        let (regions_per_face, big_region_share) = smooth_region_stats(faces, vw, fw, adj, &in_comp);
        let mut stats = ShellStats {
            regions_per_face,
            big_region_share,
            seam_on_crease: seam_crease_len / seam_len.max(1e-300),
            flat_share: flat_len / all_len,
            crease_share: crease_len / all_len,
            mid_share: mid_len / all_len,
            hard_score: 0.0,
        };
        let hard = classify_shell(&mut stats);
        if std::env::var_os("PANCAKE_DEBUG").is_some() {
            let patches = count_label_patches(&labels, &lbl_of, adj, &in_comp);
            eprintln!("[panels] comp={cid} faces={} patches={patches} {stats:?} hard={hard}", faces.len());
        }
        seams.sort_unstable();
        seams.dedup();
        out.push(ShellPanels { comp: cid, faces: faces.len(), seams, stats, hard });
    }
    out
}

/// Number of edge-connected same-label patches of a labelled component.
fn count_label_patches(
    labels: &[(u32, u8)],
    lbl_of: &crate::atlas::hash::FxMap<u32, u8>,
    adj: &FaceAdj,
    in_comp: &dyn Fn(u32) -> bool,
) -> usize {
    let mut seen = crate::atlas::hash::FxMap::<u32, ()>::default();
    let mut patches = 0usize;
    let mut stack = Vec::new();
    for &(f, l) in labels {
        if seen.contains_key(&f) {
            continue;
        }
        patches += 1;
        seen.insert(f, ());
        stack.push(f);
        while let Some(cur) = stack.pop() {
            for &(nb, _, _) in &adj[cur as usize] {
                if in_comp(nb) && !seen.contains_key(&nb) && lbl_of[&nb] == l {
                    seen.insert(nb, ());
                    stack.push(nb);
                }
            }
        }
    }
    patches
}
