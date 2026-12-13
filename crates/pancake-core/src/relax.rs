//! Distortion relaxation that keeps charts whole.
//!
//! Two clean-room techniques in the spirit of joint cut / parameterization optimization:
//!
//! 1. **Slit-first relaxation** ([`slit_relax_chart`]): when a chart is too distorted, open a
//!    slit (dart) inside the same disk instead of chopping it in two. The slit starts at the
//!    interior vertex with the worst local distortion and follows the cheapest path (short,
//!    on creases, hidden) to the nearest boundary vertex. A slit from an interior vertex that
//!    stops at the first boundary vertex keeps the chart one topological disk: every vertex
//!    along it is duplicated except the interior tip, so V and E grow by the same amount and
//!    the Euler characteristic stays 1. Each slit is kept only if it lowers distortion clearly.
//!
//! 2. **Border smoothing** ([`smooth_chart_borders`]): after splitting and merging, polygons
//!    that stick out of one chart into a neighbour (sawtooth teeth) move to the neighbour when
//!    that shortens the seam and both charts still unfold cleanly.

use crate::fast_hash::{HashMap, HashSet};
use std::collections::BinaryHeap;

#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::mesh::{norm_sq3, sub3, PreparedMesh};
use crate::parameterize::{
    build_tri_frames, chart_is_relaxed, parameterize_single_disk,
    parameterize_single_disk_guarded, parameterize_single_disk_warm, seam_weight, signed_uv_area, triangle_svd_and_sd,
    ParameterizedChart, SD_MEAN_CAP, TD_SPREAD_TRIGGER,
};
use crate::segment::{cut_group_to_disks_ex, ChartDisk};
use crate::UnwrapConfig;

/// Charts smaller than this are never slit (splitting / merging handles them).
pub(crate) const SLIT_MIN_FACES: usize = 24;
/// Most slits opened in one chart.
const MAX_SLITS: usize = 8;
/// Most rejected slit attempts per chart before giving up (each tries another seed region).
const MAX_FAILED_SLITS: usize = 2;
/// A slit must lower the chart's distortion score by at least this fraction.
const MIN_SLIT_GAIN: f64 = 0.04;
/// Internal texel-density spread a slit-relaxed chart aims for.
pub(crate) const TD_SPREAD_TARGET: f64 = 1.70;

/// Combined distortion score (0 when everything sits at the ideal, 1 per metric at its cap).
fn distortion_score(chart: &ParameterizedChart, config: &UnwrapConfig) -> f64 {
    let p95 = (chart.sym_dirichlet_p95.max(2.0) / 2.0).ln() / (config.sd_limit.max(2.05) / 2.0).ln();
    let mean = (chart.sym_dirichlet_mean.max(2.0) / 2.0).ln() / (SD_MEAN_CAP / 2.0).ln();
    let td = chart.td_spread.max(1.0).ln() / TD_SPREAD_TARGET.ln();
    p95 + mean + td
}

/// True when a slit-relaxed chart is good enough to stop slitting.
fn slit_target_met(chart: &ParameterizedChart, config: &UnwrapConfig) -> bool {
    !chart.has_defects
        && chart.sym_dirichlet_p95 <= config.sd_limit
        && chart.sym_dirichlet_mean <= SD_MEAN_CAP
        && chart.td_spread <= TD_SPREAD_TARGET
}

/// Opens up to [`MAX_SLITS`] interior slits in a distorted chart, keeping it one disk.
/// Returns the best chart found (the input when no slit helps).
pub(crate) fn slit_relax_chart(chart: ParameterizedChart, config: &UnwrapConfig) -> ParameterizedChart {
    slit_relax_chart_n(chart, config, MAX_SLITS, MAX_FAILED_SLITS)
}

/// [`slit_relax_chart`] with explicit limits on accepted slits and rejected attempts.
pub(crate) fn slit_relax_chart_n(
    chart: ParameterizedChart,
    config: &UnwrapConfig,
    max_slits: usize,
    max_failed: usize,
) -> ParameterizedChart {
    let mut best = chart;
    let mut best_score = distortion_score(&best, config);
    let mut banned: HashSet<usize> = HashSet::default();
    let mut failures = 0usize;
    let mut accepted = 0usize;
    while accepted < max_slits && failures < max_failed {
        if slit_target_met(&best, config) {
            break;
        }
        let Some((disk, new_to_old, seed_region)) = open_worst_slit(&best, &banned) else {
            break;
        };
        // Warm start: the current UVs, with each slit vertex copy at its old place.
        let warm: Vec<[f64; 2]> = new_to_old.iter().map(|&o| best.uvs[o]).collect();
        let mut cand = parameterize_single_disk_warm(&disk, warm);
        if cand.has_defects {
            cand = parameterize_single_disk(&disk);
        }
        if cand.has_defects {
            cand = parameterize_single_disk_guarded(&disk);
        }
        let cand_score = distortion_score(&cand, config);
        if crate::parameterize::debug_enabled() {
            eprintln!(
                "[pancake]   slit try: faces={} boundary {}->{} | p95 {:.2}->{:.2} mean {:.2}->{:.2} td {:.3}->{:.3} defects={} score {:.3}->{:.3}",
                disk.local_faces.len(), best.disk.boundary_loop.len(), disk.boundary_loop.len(),
                best.sym_dirichlet_p95, cand.sym_dirichlet_p95, best.sym_dirichlet_mean, cand.sym_dirichlet_mean,
                best.td_spread, cand.td_spread, cand.has_defects, best_score, cand_score
            );
        }
        let improves = if best.has_defects {
            !cand.has_defects
        } else {
            !cand.has_defects && cand_score <= (1.0 - MIN_SLIT_GAIN) * best_score
        };
        if improves {
            cand.slits = best.slits + 1;
            best = cand;
            best_score = cand_score;
            accepted += 1;
            banned.clear();
        } else {
            // Try a different region next time (the seed and its 1-ring, in 3D positions).
            banned.extend(seed_region);
            failures += 1;
        }
    }
    best
}

/// Per-local-edge incidence of a disk: undirected (min, max) vertex pair -> faces using it.
fn disk_edge_faces(disk: &ChartDisk) -> HashMap<(usize, usize), Vec<(usize, usize)>> {
    let mut edge_faces: HashMap<(usize, usize), Vec<(usize, usize)>> =
        HashMap::with_capacity_and_hasher(disk.local_faces.len() * 2, Default::default());
    for (fi, face) in disk.local_faces.iter().enumerate() {
        for corner in 0..3 {
            let va = face[corner];
            let vb = face[(corner + 1) % 3];
            let key = if va <= vb { (va, vb) } else { (vb, va) };
            edge_faces.entry(key).or_default().push((fi, corner));
        }
    }
    edge_faces
}

#[derive(Clone, Copy, PartialEq)]
struct VertDist {
    dist: f64,
    vert: usize,
}
impl Eq for VertDist {}
impl Ord for VertDist {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        other.dist.total_cmp(&self.dist).then_with(|| other.vert.cmp(&self.vert))
    }
}
impl PartialOrd for VertDist {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

/// Builds the chart with one more slit, from the worst interior vertex to the nearest boundary
/// vertex. Returns the new disk and the global vertices around the seed (to ban on failure).
fn open_worst_slit(
    chart: &ParameterizedChart,
    banned: &HashSet<usize>,
) -> Option<(ChartDisk, Vec<usize>, Vec<usize>)> {
    let disk = &chart.disk;
    let vert_count = disk.local_positions.len();
    let frames = build_tri_frames(&disk.local_positions, &disk.local_faces);

    // Per-face distortion: isometric excess of the symmetric Dirichlet energy plus a log
    // area-scale term (the texel-density distortion), area-weighted onto vertices.
    let mut vert_num = vec![0.0f64; vert_count];
    let mut vert_den = vec![0.0f64; vert_count];
    for (fi, face) in disk.local_faces.iter().enumerate() {
        let frame = &frames[fi];
        if frame.area_3d <= 1e-12 {
            continue;
        }
        let (_, sd) = triangle_svd_and_sd(&chart.uvs, face, frame);
        let scale = (signed_uv_area(&chart.uvs, *face).abs().max(1e-300) / frame.area_3d).sqrt();
        let log_scale = scale.ln();
        let energy = (sd.min(1e4) - 2.0).max(0.0) + 4.0 * log_scale * log_scale;
        for &v in face {
            vert_num[v] += frame.area_3d * energy;
            vert_den[v] += frame.area_3d;
        }
    }

    let mut is_boundary = vec![false; vert_count];
    for &bv in &disk.boundary_loop {
        is_boundary[bv] = true;
    }
    let edge_faces = disk_edge_faces(disk);

    // Vertex graph over interior, cuttable edges. Weight = length * (0.25 + 0.75 * normalized
    // cut cost): slits follow creases / hidden areas and stay short and straight.
    let mut adj: Vec<Vec<(usize, f64, f64)>> = vec![Vec::new(); vert_count];
    let mut max_ratio = 0.0f64;
    let mut cuttable: Vec<((usize, usize), f64, f64)> = Vec::new();
    for (&(va, vb), inc) in &edge_faces {
        if inc.len() != 2 {
            continue;
        }
        let len = norm_sq3(sub3(disk.local_positions[va], disk.local_positions[vb])).sqrt().max(1e-12);
        let cost = disk.local_edge_cut_costs.get(&(va, vb)).copied().unwrap_or(len);
        let ratio = cost / len;
        if ratio > 1e3 {
            continue; // locked polygon diagonal: never slit
        }
        max_ratio = max_ratio.max(ratio);
        cuttable.push(((va, vb), len, ratio));
    }
    let max_ratio = max_ratio.max(1e-12);
    for &((va, vb), len, ratio) in &cuttable {
        let w = len * (0.25 + 0.75 * (ratio / max_ratio));
        adj[va].push((vb, w, len));
        adj[vb].push((va, w, len));
    }

    // Cheapest-path tree grown from the whole border: every vertex's tree path is its cheapest
    // slit to the border, and it only passes through interior vertices.
    let score: Vec<f64> = (0..vert_count)
        .map(|v| if vert_den[v] > 0.0 { vert_num[v] / vert_den[v] } else { 0.0 })
        .collect();
    let total_den: f64 = vert_den.iter().sum::<f64>().max(1e-300);
    let mean_score: f64 = vert_num.iter().sum::<f64>() / total_den;
    let mut dist = vec![f64::INFINITY; vert_count];
    let mut prev = vec![usize::MAX; vert_count];
    // Accumulated benefit along the tree path: sum of (distortion - mean) * edge length, and
    // the path length (for the fallback seed rule).
    let mut benefit = vec![0.0f64; vert_count];
    let mut depth = vec![0.0f64; vert_count];
    let mut heap = BinaryHeap::new();
    for &bv in &disk.boundary_loop {
        dist[bv] = 0.0;
        heap.push(VertDist { dist: 0.0, vert: bv });
    }
    let mut order: Vec<usize> = Vec::with_capacity(vert_count);
    while let Some(VertDist { dist: d, vert }) = heap.pop() {
        if d > dist[vert] {
            continue;
        }
        if !is_boundary[vert] {
            order.push(vert);
        }
        for &(nb, w, _) in &adj[vert] {
            if is_boundary[nb] {
                continue;
            }
            let nd = d + w;
            if nd < dist[nb] {
                dist[nb] = nd;
                prev[nb] = vert;
                heap.push(VertDist { dist: nd, vert: nb });
            }
        }
    }
    // Pop order is a topological order of the final tree, so parents are done first.
    let mut parent_len = vec![0.0f64; vert_count];
    for &v in &order {
        let p = prev[v];
        if p == usize::MAX {
            continue;
        }
        let len = adj[v].iter().find(|e| e.0 == p).map(|e| e.2).unwrap_or(0.0);
        parent_len[v] = len;
    }
    for &v in &order {
        let p = prev[v];
        if p == usize::MAX {
            continue;
        }
        benefit[v] = benefit[p] + (score[v] - mean_score) * parent_len[v];
        depth[v] = depth[p] + parent_len[v];
    }
    let mean_edge = (cuttable.iter().map(|c| c.1).sum::<f64>() / cuttable.len().max(1) as f64).max(1e-12);

    // Tip of the dart: the interior vertex with the largest accumulated benefit, so the dart
    // runs through the distorted band and stops where distortion falls below average. When no
    // path gains (evenly distorted chart), fall back to the most distorted vertex, weighted by
    // sqrt(1 + depth) so the dart still reaches into the chart.
    let eligible = |v: usize| -> bool {
        !is_boundary[v] && prev[v] != usize::MAX && !banned.contains(&disk.local_to_global_vert[v])
    };
    let mut tip: Option<(usize, f64)> = None;
    for &v in &order {
        if eligible(v) && benefit[v] > 0.0 && tip.is_none_or(|(_, best)| benefit[v] > best) {
            tip = Some((v, benefit[v]));
        }
    }
    if tip.is_none() {
        for &v in &order {
            if !eligible(v) {
                continue;
            }
            let value = score[v] * (1.0 + depth[v] / mean_edge).sqrt();
            if tip.is_none_or(|(_, best)| value > best) {
                tip = Some((v, value));
            }
        }
    }
    let (seed, _) = tip?;
    // Slit: the tree path from the tip to the border (interior vertices only, then the first
    // border vertex), so the chart stays one disk.
    let mut slit: HashSet<(usize, usize)> = HashSet::default();
    let mut cur = seed;
    while !is_boundary[cur] {
        let p = prev[cur];
        if p == usize::MAX {
            return None;
        }
        slit.insert(if p <= cur { (p, cur) } else { (cur, p) });
        cur = p;
    }
    if slit.is_empty() {
        return None;
    }

    let mut seed_region: Vec<usize> = vec![disk.local_to_global_vert[seed]];
    for &(nb, _, _) in &adj[seed] {
        seed_region.push(disk.local_to_global_vert[nb]);
    }
    let (new_disk, new_to_old) = recut_disk(disk, &edge_faces, &slit)?;
    Some((new_disk, new_to_old, seed_region))
}

/// Re-materializes a disk with extra cut edges (local vertex pairs): corners are merged only
/// across interior edges that are not cut. Returns `None` unless the result is still one disk
/// with a single, pinch-free boundary loop. Also returns the old vertex of every new vertex.
fn recut_disk(
    disk: &ChartDisk,
    edge_faces: &HashMap<(usize, usize), Vec<(usize, usize)>>,
    cut: &HashSet<(usize, usize)>,
) -> Option<(ChartDisk, Vec<usize>)> {
    let face_count = disk.local_faces.len();
    let mut parent: Vec<usize> = (0..face_count * 3).collect();
    fn find(parent: &mut [usize], mut x: usize) -> usize {
        while parent[x] != x {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        x
    }
    // Corners of one old vertex that share a non-cut interior edge are the same new vertex.
    for (key, inc) in edge_faces {
        if inc.len() != 2 || cut.contains(key) {
            continue;
        }
        let (f0, _) = inc[0];
        let (f1, _) = inc[1];
        for &v in &[key.0, key.1] {
            let k0 = (0..3).find(|&k| disk.local_faces[f0][k] == v)?;
            let k1 = (0..3).find(|&k| disk.local_faces[f1][k] == v)?;
            let (ra, rb) = (find(&mut parent, f0 * 3 + k0), find(&mut parent, f1 * 3 + k1));
            if ra != rb {
                parent[rb] = ra;
            }
        }
    }

    let mut root_to_new: HashMap<usize, usize> = HashMap::default();
    let mut new_to_old: Vec<usize> = Vec::with_capacity(disk.local_positions.len() + cut.len() + 1);
    let mut local_faces = Vec::with_capacity(face_count);
    for (fi, face) in disk.local_faces.iter().enumerate() {
        let mut tri = [0usize; 3];
        for k in 0..3 {
            let root = find(&mut parent, fi * 3 + k);
            let next = new_to_old.len();
            let nv = *root_to_new.entry(root).or_insert(next);
            if nv == next {
                new_to_old.push(face[k]);
            }
            tri[k] = nv;
        }
        local_faces.push(tri);
    }

    // Edge counts, boundary half-edges and Euler characteristic of the new chart.
    let mut edge_count: HashMap<(usize, usize), usize> = HashMap::default();
    for tri in &local_faces {
        for k in 0..3 {
            let (va, vb) = (tri[k], tri[(k + 1) % 3]);
            *edge_count.entry(if va <= vb { (va, vb) } else { (vb, va) }).or_default() += 1;
        }
    }
    let vert_count = new_to_old.len();
    let euler = vert_count as isize - edge_count.len() as isize + face_count as isize;
    if euler != 1 {
        return None;
    }
    let mut boundary_next: Vec<usize> = vec![usize::MAX; vert_count];
    let mut boundary_edges = 0usize;
    for tri in &local_faces {
        for k in 0..3 {
            let (va, vb) = (tri[k], tri[(k + 1) % 3]);
            let key = if va <= vb { (va, vb) } else { (vb, va) };
            if edge_count[&key] == 1 {
                if boundary_next[va] != usize::MAX {
                    return None; // pinch vertex
                }
                boundary_next[va] = vb;
                boundary_edges += 1;
            }
        }
    }
    let start = (0..vert_count).find(|&v| boundary_next[v] != usize::MAX)?;
    let mut boundary_loop = Vec::with_capacity(boundary_edges);
    let mut cur = start;
    loop {
        boundary_loop.push(cur);
        cur = boundary_next[cur];
        if cur == usize::MAX || boundary_loop.len() > boundary_edges {
            return None;
        }
        if cur == start {
            break;
        }
    }
    if boundary_loop.len() != boundary_edges || boundary_loop.len() < 3 {
        return None; // more than one boundary loop
    }

    let local_positions: Vec<[f64; 3]> = new_to_old.iter().map(|&o| disk.local_positions[o]).collect();
    let local_to_global_vert: Vec<usize> = new_to_old.iter().map(|&o| disk.local_to_global_vert[o]).collect();
    let mut local_edge_cut_costs: HashMap<(usize, usize), f64> =
        HashMap::with_capacity_and_hasher(edge_count.len(), Default::default());
    for &(va, vb) in edge_count.keys() {
        let (oa, ob) = (new_to_old[va], new_to_old[vb]);
        let old_key = if oa <= ob { (oa, ob) } else { (ob, oa) };
        if let Some(&cost) = disk.local_edge_cut_costs.get(&old_key) {
            local_edge_cut_costs.insert((va, vb), cost);
        }
    }

    let new_disk = ChartDisk {
        global_faces: disk.global_faces.clone(),
        local_positions,
        local_faces,
        local_to_global_vert,
        boundary_loop,
        local_edge_cut_costs,
    };
    Some((new_disk, new_to_old))
}

/// Re-unfolds a face set as one chart. `None` unless the faces form exactly one disk. (No
/// slits here: a border move that would need a slit to unfold is simply not taken.)
fn unfold_face_set(
    mesh: &PreparedMesh,
    faces: &[usize],
    cut_costs: &[f64],
    config: &UnwrapConfig,
) -> Option<ParameterizedChart> {
    let disks = cut_group_to_disks_ex(mesh, faces, cut_costs, 0, config.cone_pin_deg);
    if disks.len() != 1 {
        return None;
    }
    Some(parameterize_single_disk(&disks[0]))
}

/// True when `new` is an acceptable replacement for `old` (no defects, no cap newly broken,
/// no metric clearly worse than before).
fn chart_still_good(mesh: &PreparedMesh, old: &ParameterizedChart, new: &ParameterizedChart, config: &UnwrapConfig) -> bool {
    if new.has_defects {
        return false;
    }
    if chart_is_relaxed(mesh, &new.disk.global_faces) {
        return true;
    }
    new.sym_dirichlet_p95 <= config.sd_limit.max(old.sym_dirichlet_p95 * 1.02)
        && new.sym_dirichlet_mean <= SD_MEAN_CAP.max(old.sym_dirichlet_mean * 1.02)
        && new.td_spread <= TD_SPREAD_TRIGGER.max(old.td_spread * 1.02)
}

/// Total seam gain of a chart pair and its unit moves `(from chart, polygon group, to chart)`.
type PairMoves = (f64, Vec<(usize, u32, usize)>);

/// Moves sawtooth polygons between adjacent charts when that shortens the shared seam and
/// both charts still unfold cleanly. Pairs are processed in disjoint, parallel batches.
pub(crate) fn smooth_chart_borders(
    mesh: &PreparedMesh,
    mut charts: Vec<ParameterizedChart>,
    cut_costs: &[f64],
    config: &UnwrapConfig,
) -> Vec<ParameterizedChart> {
    let face_count = mesh.faces.len();
    let mut rejected: HashSet<(usize, usize)> = HashSet::default();
    for _round in 0..2 {
        let mut owner = vec![usize::MAX; face_count];
        for (ci, chart) in charts.iter().enumerate() {
            for &gf in &chart.disk.global_faces {
                owner[gf] = ci;
            }
        }

        // Polygon units per chart: (chart, polygon group) -> faces.
        let mut unit_faces: HashMap<(usize, u32), Vec<usize>> = HashMap::default();
        for (ci, chart) in charts.iter().enumerate() {
            for &gf in &chart.disk.global_faces {
                unit_faces.entry((ci, mesh.face_groups[gf])).or_default().push(gf);
            }
        }

        // Tooth candidates: a unit whose seam with one neighbouring chart is longer than its
        // border with its own chart (crease-aware lengths, forced seams excluded).
        let mut pair_moves: HashMap<(usize, usize), PairMoves> = HashMap::default();
        for (&(ci, group), faces) in &unit_faces {
            if charts[ci].slits > 0 || charts[ci].disk.global_faces.len() < 2 * faces.len() + 4 {
                continue;
            }
            let mut to_same = 0.0f64;
            let mut to_other: Vec<(usize, f64, usize)> = Vec::new();
            let mut blocked = false;
            for &gf in faces {
                for corner in 0..3 {
                    let Some(nb) = mesh.face_neighbors[gf][corner] else {
                        continue;
                    };
                    let eid = mesh.face_edge_indices[gf][corner];
                    let oc = owner[nb];
                    if oc == ci {
                        if mesh.face_groups[nb] != group {
                            to_same += seam_weight(mesh, cut_costs, eid);
                        }
                        continue;
                    }
                    if oc == usize::MAX {
                        continue;
                    }
                    if mesh.edges[eid].is_forced_seam {
                        continue;
                    }
                    if mesh.edges[eid].is_locked_interior {
                        blocked = true; // the polygon is already split across charts
                    }
                    let w = seam_weight(mesh, cut_costs, eid);
                    match to_other.iter_mut().find(|e| e.0 == oc) {
                        Some(e) => {
                            e.1 += w;
                            e.2 += 1;
                        }
                        None => to_other.push((oc, w, 1)),
                    }
                }
            }
            if blocked || to_other.is_empty() {
                continue;
            }
            let (target, w_other, n_other) = to_other
                .iter()
                .copied()
                .fold((usize::MAX, 0.0f64, 0usize), |b, e| if e.1 > b.1 { e } else { b });
            let tooth = faces.len() == 1 && n_other >= 2;
            if !(w_other > to_same * 1.03 || tooth) {
                continue;
            }
            let pair = if ci < target { (ci, target) } else { (target, ci) };
            if charts[target].slits > 0 || rejected.contains(&pair) {
                continue;
            }
            let entry = pair_moves.entry(pair).or_insert((0.0, Vec::new()));
            entry.0 += w_other - to_same;
            entry.1.push((ci, group, target));
        }
        if pair_moves.is_empty() {
            break;
        }

        // Disjoint pairs, best total gain first.
        let mut pairs: Vec<((usize, usize), f64)> = pair_moves.iter().map(|(&k, v)| (k, v.0)).collect();
        pairs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let mut used = vec![false; charts.len()];
        let mut picks: Vec<(usize, usize, Vec<usize>, Vec<usize>)> = Vec::new();
        for (pair, _) in pairs {
            let (ca, cb) = pair;
            if used[ca] || used[cb] {
                continue;
            }
            let mut moves = pair_moves[&pair].1.clone();
            moves.sort_unstable();
            let mut side: HashMap<usize, usize> = HashMap::default();
            for &gf in charts[ca].disk.global_faces.iter().chain(charts[cb].disk.global_faces.iter()) {
                side.insert(gf, owner[gf]);
            }
            let mut moved_any = false;
            for &(from, group, to) in &moves {
                let faces = &unit_faces[&(from, group)];
                for &gf in faces {
                    side.insert(gf, to);
                }
                if !side_connected(mesh, &side, from) {
                    for &gf in faces {
                        side.insert(gf, from);
                    }
                } else {
                    moved_any = true;
                }
            }
            if !moved_any {
                continue;
            }
            let mut faces_a: Vec<usize> = side.iter().filter(|(_, &o)| o == ca).map(|(&f, _)| f).collect();
            let mut faces_b: Vec<usize> = side.iter().filter(|(_, &o)| o == cb).map(|(&f, _)| f).collect();
            faces_a.sort_unstable();
            faces_b.sort_unstable();
            if faces_a.is_empty() || faces_b.is_empty() {
                continue;
            }
            used[ca] = true;
            used[cb] = true;
            picks.push((ca, cb, faces_a, faces_b));
        }
        if picks.is_empty() {
            break;
        }

        let eval = |(ca, cb, fa, fb): &(usize, usize, Vec<usize>, Vec<usize>)| -> Option<(ParameterizedChart, ParameterizedChart)> {
            let new_a = unfold_face_set(mesh, fa, cut_costs, config)?;
            if !chart_still_good(mesh, &charts[*ca], &new_a, config) {
                return None;
            }
            let new_b = unfold_face_set(mesh, fb, cut_costs, config)?;
            if !chart_still_good(mesh, &charts[*cb], &new_b, config) {
                return None;
            }
            Some((new_a, new_b))
        };
        #[cfg(feature = "parallel")]
        let results: Vec<Option<(ParameterizedChart, ParameterizedChart)>> = picks.par_iter().map(eval).collect();
        #[cfg(not(feature = "parallel"))]
        let results: Vec<Option<(ParameterizedChart, ParameterizedChart)>> = picks.iter().map(eval).collect();

        let mut changed = false;
        for ((ca, cb, _, _), res) in picks.iter().zip(results) {
            match res {
                Some((new_a, new_b)) => {
                    charts[*ca] = new_a;
                    charts[*cb] = new_b;
                    changed = true;
                }
                None => {
                    rejected.insert((*ca, *cb));
                }
            }
        }
        if !changed {
            break;
        }
    }
    charts
}

/// True when the faces assigned to `chart` in `side` form one edge-connected piece.
fn side_connected(mesh: &PreparedMesh, side: &HashMap<usize, usize>, chart: usize) -> bool {
    let members: Vec<usize> = side.iter().filter(|(_, &o)| o == chart).map(|(&f, _)| f).collect();
    let Some(&start) = members.iter().min() else {
        return false;
    };
    let mut seen: HashSet<usize> = HashSet::default();
    seen.insert(start);
    let mut stack = vec![start];
    while let Some(f) = stack.pop() {
        for &nb in mesh.face_neighbors[f].iter().flatten() {
            if side.get(&nb) == Some(&chart) && seen.insert(nb) {
                stack.push(nb);
            }
        }
    }
    seen.len() == members.len()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Flat `n x n` grid of unit quads (two triangles each) as one disk.
    fn grid_disk(n: usize) -> ChartDisk {
        let idx = |i: usize, j: usize| i * (n + 1) + j;
        let mut local_positions = Vec::new();
        for i in 0..=n {
            for j in 0..=n {
                local_positions.push([j as f64, i as f64, 0.0]);
            }
        }
        let mut local_faces = Vec::new();
        for i in 0..n {
            for j in 0..n {
                local_faces.push([idx(i, j), idx(i, j + 1), idx(i + 1, j + 1)]);
                local_faces.push([idx(i, j), idx(i + 1, j + 1), idx(i + 1, j)]);
            }
        }
        let mut boundary_loop = Vec::new();
        for j in 0..n {
            boundary_loop.push(idx(0, j));
        }
        for i in 0..n {
            boundary_loop.push(idx(i, n));
        }
        for j in (1..=n).rev() {
            boundary_loop.push(idx(n, j));
        }
        for i in (1..=n).rev() {
            boundary_loop.push(idx(i, 0));
        }
        let vert_count = local_positions.len();
        ChartDisk {
            global_faces: (0..local_faces.len()).collect(),
            local_to_global_vert: (0..vert_count).collect(),
            local_positions,
            local_faces,
            boundary_loop,
            local_edge_cut_costs: HashMap::default(),
        }
    }

    #[test]
    fn slit_from_interior_vertex_to_border_keeps_one_disk() {
        let n = 6;
        let disk = grid_disk(n);
        let edge_faces = disk_edge_faces(&disk);
        let idx = |i: usize, j: usize| i * (n + 1) + j;
        // Straight slit from the centre (3,3) down to the border vertex (0,3): 3 edges.
        let mut slit: HashSet<(usize, usize)> = HashSet::default();
        for i in 0..3 {
            let (a, b) = (idx(i, 3), idx(i + 1, 3));
            slit.insert((a.min(b), a.max(b)));
        }
        let (cut, new_to_old) = recut_disk(&disk, &edge_faces, &slit).expect("still one disk");
        // Every slit vertex except the interior tip is duplicated: 3 new vertices.
        assert_eq!(cut.local_positions.len(), disk.local_positions.len() + 3);
        assert_eq!(new_to_old.len(), cut.local_positions.len());
        // The border gains both sides of the slit.
        assert_eq!(cut.boundary_loop.len(), disk.boundary_loop.len() + 2 * 3);
        assert_eq!(cut.local_faces.len(), disk.local_faces.len());
    }

    #[test]
    fn cut_across_the_disk_is_rejected() {
        let n = 4;
        let disk = grid_disk(n);
        let edge_faces = disk_edge_faces(&disk);
        let idx = |i: usize, j: usize| i * (n + 1) + j;
        // Border to border: this would split the chart in two, so it is not a slit.
        let mut cut: HashSet<(usize, usize)> = HashSet::default();
        for i in 0..n {
            let (a, b) = (idx(i, 2), idx(i + 1, 2));
            cut.insert((a.min(b), a.max(b)));
        }
        assert!(recut_disk(&disk, &edge_faces, &cut).is_none());
    }
}
