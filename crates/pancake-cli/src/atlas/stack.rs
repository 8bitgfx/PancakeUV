//! Exact directed-halfedge BFS mesh isomorphism between disconnected parts.
//!
//! Two parts stack (share one UV island) only when a vertex bijection maps every directed
//! halfedge of one onto the other (or onto its reversal for L/R mirrors), vertex degrees agree,
//! and the edge-length ratios stay inside the organic-variation band
//! (`scale` median in `[lo, hi]`, p95/p05 anisotropy <= `max_aniso`). Stacked twins then copy
//! the primary's UV corners bit for bit, so their rasterization is identical (0 px spillover).

use rayon::prelude::*;

use super::hash::{edge_key, FxMap};

pub struct CompGraph {
    /// Global face ids, ascending.
    pub f_idx: Vec<u32>,
    /// Global vertex ids, ascending.
    pub u_verts: Vec<u32>,
    /// Faces in local vertex ids.
    pub lf: Vec<[u32; 3]>,
    pub pts: Vec<[f64; 3]>,
    /// Directed halfedge (u, v) -> (face, opposite vertex).
    pub he: FxMap<u64, (u32, u32)>,
    /// Halfedges in insertion order (faces ascending, corners ab, bc, ca).
    pub he_order: Vec<(u32, u32)>,
    pub he_multi: bool,
    pub v_deg: Vec<u32>,
    pub deg_sig: Vec<u32>,
    pub edges_u: Vec<(u32, u32)>,
    pub sig_hash: u64,
}

impl CompGraph {
    pub fn nv(&self) -> usize {
        self.u_verts.len()
    }
    pub fn nf(&self) -> usize {
        self.f_idx.len()
    }
}

pub fn build_comp_graph(f_idx: Vec<u32>, vw: &[[f64; 3]], fw: &[[u32; 3]]) -> CompGraph {
    let mut u_verts: Vec<u32> = f_idx.iter().flat_map(|&f| fw[f as usize]).collect();
    u_verts.sort_unstable();
    u_verts.dedup();
    let local = |gv: u32| -> u32 { u_verts.binary_search(&gv).unwrap() as u32 };
    let lf: Vec<[u32; 3]> = f_idx
        .iter()
        .map(|&f| {
            let t = fw[f as usize];
            [local(t[0]), local(t[1]), local(t[2])]
        })
        .collect();
    let pts: Vec<[f64; 3]> = u_verts.iter().map(|&g| vw[g as usize]).collect();
    let nv = u_verts.len();

    let mut he: FxMap<u64, (u32, u32)> = FxMap::default();
    he.reserve(lf.len() * 3);
    let mut he_order = Vec::with_capacity(lf.len() * 3);
    let mut he_multi = false;
    for (fi, &[a, b, c]) in lf.iter().enumerate() {
        for (u, v, w) in [(a, b, c), (b, c, a), (c, a, b)] {
            if he.insert(edge_key(u, v), (fi as u32, w)).is_some() {
                he_multi = true;
            } else {
                he_order.push((u, v));
            }
        }
    }
    let mut edges_u: Vec<(u32, u32)> = he_order
        .iter()
        .map(|&(u, v)| if u < v { (u, v) } else { (v, u) })
        .collect();
    edges_u.sort_unstable();
    edges_u.dedup();
    let mut v_deg = vec![0u32; nv];
    for &(u, v) in &edges_u {
        v_deg[u as usize] += 1;
        v_deg[v as usize] += 1;
    }
    let mut deg_sig = v_deg.clone();
    deg_sig.sort_unstable();
    let mut sig_hash = (nv as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (lf.len() as u64);
    for &d in &deg_sig {
        sig_hash = (sig_hash.rotate_left(7) ^ d as u64).wrapping_mul(0x100_0000_01B3);
    }
    CompGraph {
        f_idx,
        u_verts,
        lf,
        pts,
        he,
        he_order,
        he_multi,
        v_deg,
        deg_sig,
        edges_u,
        sig_hash,
    }
}

pub struct MatchResult {
    pub score: f64,
    /// A local vertex -> B local vertex.
    pub vmap: Vec<u32>,
    /// A local face -> B local face.
    pub fmap: Vec<u32>,
    #[cfg(test)]
    pub mirror: bool,
}

/// numpy-compatible linear-interpolated percentile of sorted data.
fn percentile_sorted(sorted: &[f64], q: f64) -> f64 {
    let n = sorted.len();
    if n == 1 {
        return sorted[0];
    }
    let pos = q / 100.0 * (n - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = (lo + 1).min(n - 1);
    let frac = pos - lo as f64;
    sorted[lo] + (sorted[hi] - sorted[lo]) * frac
}

fn dist(a: [f64; 3], b: [f64; 3]) -> f64 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
}

const UNSET: u32 = u32::MAX;

pub fn match_isomorphism(
    a: &CompGraph,
    b: &CompGraph,
    scale_lo: f64,
    scale_hi: f64,
    max_aniso: f64,
) -> Option<MatchResult> {
    if a.nv() != b.nv() || a.nf() != b.nf() || a.deg_sig != b.deg_sig || a.he_multi || b.he_multi {
        return None;
    }
    // Seed: the rarest (deg u, deg v) halfedge class of A, first in insertion order.
    let mut deg_cnt: FxMap<u64, usize> = FxMap::default();
    for &(u, v) in &a.he_order {
        *deg_cnt
            .entry(edge_key(a.v_deg[u as usize], a.v_deg[v as usize]))
            .or_insert(0) += 1;
    }
    let mut seed = a.he_order[0];
    let mut seed_cnt = usize::MAX;
    for &(u, v) in &a.he_order {
        let c = deg_cnt[&edge_key(a.v_deg[u as usize], a.v_deg[v as usize])];
        if c < seed_cnt {
            seed_cnt = c;
            seed = (u, v);
        }
    }
    let (su, sv) = seed;
    let du = a.v_deg[su as usize];
    let dv = a.v_deg[sv as usize];
    let (f0a, w0a) = a.he[&edge_key(su, sv)];
    let dw = a.v_deg[w0a as usize];

    let nv = a.nv();
    let nf = a.nf();
    let mut vmap = vec![UNSET; nv];
    let mut vrev = vec![UNSET; nv];
    let mut fmap = vec![UNSET; nf];
    let mut touched_v: Vec<u32> = Vec::with_capacity(nv);
    let mut touched_f: Vec<u32> = Vec::with_capacity(nf);
    let mut queue: Vec<u32> = Vec::with_capacity(nf);
    let mut ratios: Vec<f64> = Vec::with_capacity(a.edges_u.len());
    let mut best: Option<MatchResult> = None;

    for mirror in [false, true] {
        for &(bu, bv) in &b.he_order {
            let (f0b, bw) = b.he[&edge_key(bu, bv)];
            let init = if !mirror {
                if b.v_deg[bu as usize] != du || b.v_deg[bv as usize] != dv || b.v_deg[bw as usize] != dw {
                    continue;
                }
                [(su, bu), (sv, bv), (w0a, bw)]
            } else {
                if b.v_deg[bv as usize] != du || b.v_deg[bu as usize] != dv || b.v_deg[bw as usize] != dw {
                    continue;
                }
                [(su, bv), (sv, bu), (w0a, bw)]
            };
            // reset previous attempt
            for &v in &touched_v {
                let bvv = vmap[v as usize];
                vmap[v as usize] = UNSET;
                if bvv != UNSET {
                    vrev[bvv as usize] = UNSET;
                }
            }
            for &f in &touched_f {
                fmap[f as usize] = UNSET;
            }
            touched_v.clear();
            touched_f.clear();
            queue.clear();

            for (av, bvv) in init {
                vmap[av as usize] = bvv;
                vrev[bvv as usize] = av;
                touched_v.push(av);
            }
            fmap[f0a as usize] = f0b;
            touched_f.push(f0a);
            queue.push(f0a);
            let mut head = 0usize;
            let mut ok = true;
            'bfs: while head < queue.len() {
                let fa = queue[head] as usize;
                head += 1;
                let [x, y, z] = a.lf[fa];
                for (u, v) in [(x, y), (y, z), (z, x)] {
                    let Some(&(nb_fa, nb_wa)) = a.he.get(&edge_key(v, u)) else {
                        continue;
                    };
                    let (mu, mv) = (vmap[u as usize], vmap[v as usize]);
                    let key_b = if !mirror { edge_key(mv, mu) } else { edge_key(mu, mv) };
                    let Some(&(nb_fb, nb_wb)) = b.he.get(&key_b) else {
                        ok = false;
                        break 'bfs;
                    };
                    let cur = fmap[nb_fa as usize];
                    if cur != UNSET {
                        if cur != nb_fb {
                            ok = false;
                            break 'bfs;
                        }
                    } else {
                        let mw = vmap[nb_wa as usize];
                        if mw != UNSET {
                            if mw != nb_wb {
                                ok = false;
                                break 'bfs;
                            }
                        } else {
                            if vrev[nb_wb as usize] != UNSET
                                || a.v_deg[nb_wa as usize] != b.v_deg[nb_wb as usize]
                            {
                                ok = false;
                                break 'bfs;
                            }
                            vmap[nb_wa as usize] = nb_wb;
                            vrev[nb_wb as usize] = nb_wa;
                            touched_v.push(nb_wa);
                        }
                        fmap[nb_fa as usize] = nb_fb;
                        touched_f.push(nb_fa);
                        queue.push(nb_fa);
                    }
                }
            }
            if !ok || touched_v.len() != nv || touched_f.len() != nf {
                continue;
            }

            ratios.clear();
            for &(eu, ev) in &a.edges_u {
                let la = dist(a.pts[eu as usize], a.pts[ev as usize]);
                if la < 1e-7 {
                    continue;
                }
                let lb = dist(b.pts[vmap[eu as usize] as usize], b.pts[vmap[ev as usize] as usize]);
                ratios.push(lb / la);
            }
            if ratios.is_empty() {
                continue;
            }
            ratios.sort_unstable_by(|p, q| p.partial_cmp(q).unwrap_or(std::cmp::Ordering::Equal));
            let med = percentile_sorted(&ratios, 50.0);
            let aniso = percentile_sorted(&ratios, 95.0) / percentile_sorted(&ratios, 5.0).max(1e-8);
            if med >= scale_lo && med <= scale_hi && aniso <= max_aniso {
                let score = med.ln().abs() + (aniso - 1.0);
                if best.as_ref().is_none_or(|bst| score < bst.score) {
                    best = Some(MatchResult {
                        score,
                        vmap: vmap.clone(),
                        fmap: fmap.clone(),
                        #[cfg(test)]
                        mirror,
                    });
                    if score < 0.03 {
                        return best;
                    }
                }
            }
        }
    }
    best
}

pub struct StackLink {
    pub a: usize,
    pub b: usize,
    pub m: MatchResult,
}

fn locks_compatible(locks: &[i32], i: usize, j: usize) -> bool {
    if locks.is_empty() {
        return true;
    }
    let (li, lj) = (
        locks.get(i).copied().unwrap_or(-1),
        locks.get(j).copied().unwrap_or(-1),
    );
    li == lj && li >= -1
}

/// Greedy grouping (largest parts first): every unused part becomes a primary and absorbs all
/// remaining isomorphic parts.
///
/// Parts can only match inside their topology-signature bucket, and the greedy scan of one bucket
/// never looks at another, so buckets run in parallel (large candidate lists are also matched in
/// parallel). Primaries and links come out in exactly the order of the sequential greedy scan.
pub fn find_instance_groups(
    comps: &[CompGraph],
    locks: &[i32],
    scale_lo: f64,
    scale_hi: f64,
    max_aniso: f64,
) -> (Vec<usize>, Vec<StackLink>) {
    let n = comps.len();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by_key(|&i| (std::cmp::Reverse(comps[i].nf()), i));
    let mut rank = vec![0usize; n];
    for (r, &i) in order.iter().enumerate() {
        rank[i] = r;
    }
    let mut bucket_of: FxMap<u64, usize> = FxMap::default();
    let mut buckets: Vec<Vec<usize>> = Vec::new();
    for &i in &order {
        let k = *bucket_of.entry(comps[i].sig_hash).or_insert_with(|| {
            buckets.push(Vec::new());
            buckets.len() - 1
        });
        buckets[k].push(i);
    }
    // per bucket, in greedy order: (primary, its links)
    let per_bucket: Vec<Vec<(usize, Vec<StackLink>)>> = buckets
        .par_iter()
        .map(|members| {
            let mut used = vec![false; members.len()];
            let mut out = Vec::new();
            for p in 0..members.len() {
                if used[p] {
                    continue;
                }
                used[p] = true;
                let i = members[p];
                let cands: Vec<usize> = (p + 1..members.len())
                    .filter(|&q| !used[q] && locks_compatible(locks, i, members[q]))
                    .collect();
                let run = |&q: &usize| match_isomorphism(&comps[i], &comps[members[q]], scale_lo, scale_hi, max_aniso);
                let results: Vec<Option<MatchResult>> = if cands.len() >= 16 {
                    cands.par_iter().map(run).collect()
                } else {
                    cands.iter().map(run).collect()
                };
                let mut lk = Vec::new();
                for (&q, res) in cands.iter().zip(results) {
                    if let Some(m) = res {
                        used[q] = true;
                        lk.push(StackLink { a: i, b: members[q], m });
                    }
                }
                out.push((i, lk));
            }
            out
        })
        .collect();
    let mut groups: Vec<(usize, Vec<StackLink>)> = per_bucket.into_iter().flatten().collect();
    groups.sort_by_key(|g| rank[g.0]);
    let mut primaries = Vec::with_capacity(groups.len());
    let mut links = Vec::new();
    for (i, lk) in groups {
        primaries.push(i);
        links.extend(lk);
    }
    (primaries, links)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Closed tetra-like 4-face part, its translated copy, and its x-mirror (winding flipped so
    /// normals stay outward, as a real mirrored instance would be authored).
    fn parts() -> (Vec<[f64; 3]>, Vec<[u32; 3]>) {
        let base = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.2, 1.3, 0.0], [0.3, 0.4, 0.9]];
        let faces = [[0u32, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]];
        let mut vw = Vec::new();
        let mut fw = Vec::new();
        for (k, (dx, mirror)) in [(0.0, false), (5.0, false), (10.0, true)].into_iter().enumerate() {
            for p in base {
                vw.push([if mirror { -p[0] } else { p[0] } + dx, p[1], p[2]]);
            }
            let o = 4 * k as u32;
            for f in faces {
                fw.push(if mirror { [f[0] + o, f[2] + o, f[1] + o] } else { [f[0] + o, f[1] + o, f[2] + o] });
            }
        }
        (vw, fw)
    }

    #[test]
    fn translated_and_mirrored_copies_stack_exactly() {
        let (vw, fw) = parts();
        let comps: Vec<CompGraph> = (0..3).map(|k| build_comp_graph(((4 * k)..(4 * k + 4)).collect(), &vw, &fw)).collect();
        let (prims, links) = find_instance_groups(&comps, &[], 0.65, 1.55, 1.65);
        assert_eq!(prims, vec![0]);
        assert_eq!(links.len(), 2);
        assert!(!links[0].m.mirror);
        assert!(links[1].m.mirror);
        for l in &links {
            // vertex map must preserve every edge length exactly
            let (a, b) = (&comps[l.a], &comps[l.b]);
            for &(u, v) in &a.edges_u {
                let la = dist(a.pts[u as usize], a.pts[v as usize]);
                let lb = dist(b.pts[l.m.vmap[u as usize] as usize], b.pts[l.m.vmap[v as usize] as usize]);
                assert!((la - lb).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn stack_locks_keep_groups_apart() {
        let (vw, fw) = parts();
        let comps: Vec<CompGraph> = (0..3).map(|k| build_comp_graph(((4 * k)..(4 * k + 4)).collect(), &vw, &fw)).collect();
        let (prims, links) = find_instance_groups(&comps, &[0, 1, -2], 0.65, 1.55, 1.65);
        assert_eq!(prims.len(), 3);
        assert!(links.is_empty());
    }
}
