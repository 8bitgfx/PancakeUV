//! Seam zipping: merge adjacent charts of any size when the merged chart still unfolds cleanly.
//!
//! Splitting, defect recovery and the global texel-density guard cut a smooth organic shell into
//! more pieces than it needs: many seams end up separating two charts that would unfold fine as
//! one. This pass looks at every pair of adjacent charts (same shell, no forced seam between
//! them), re-cuts their union to a disk, unfolds it, and allows a few interior darts (slits) when
//! the plain unfold is too distorted. The pair is merged only when the result has no defects and
//! meets the regular distortion and texel-density caps.
//!
//! Rounds of disjoint pairs are evaluated in parallel, best candidates first (the pair whose
//! shared seam is the largest share of the smaller chart's border, then smaller merged size), so
//! the result does not depend on the thread count.

use crate::fast_hash::{HashMap, HashSet};

#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::mesh::PreparedMesh;
use crate::parameterize::{
    chart_is_relaxed, debug_enabled, parameterize_single_disk, parameterize_single_disk_warm, ParameterizedChart,
    SD_MEAN_CAP,
};
use crate::segment::{cut_group_to_disks_ex, ChartDisk};
use crate::UnwrapConfig;

/// Rounds of the zipping pass (each round merges a set of disjoint pairs).
const MAX_ROUNDS: usize = 10;
/// A pair is a candidate only when its shared seam is at least this share of the smaller
/// chart's border length.
const MIN_SHARED_SHARE: f64 = 0.04;
/// Most pairs evaluated per round (the best-ranked first).
const MAX_PAIRS_PER_ROUND: usize = 64;

/// Rejected dart attempts per zipped pair before the pair is given up.
const ZIP_FAILED_DARTS: usize = 2;

/// True when a zipped chart is acceptable as a final island.
fn zip_gate(chart: &ParameterizedChart, config: &UnwrapConfig) -> bool {
    !chart.has_defects
        && chart.sym_dirichlet_p95 <= config.sd_limit
        && chart.sym_dirichlet_mean <= SD_MEAN_CAP
        && chart.td_spread <= config.zip_td_cap
}

/// Glues two adjacent chart disks along their shared seam into one disk, keeping every slit
/// either chart already has. Returns the disk and a warm-start UV layout (the second chart
/// rigidly aligned onto the first over the seam, seam vertices averaged), or `None` when the
/// union is not a single disk with one boundary loop (e.g. the charts touch along two seams).
fn glue_charts(
    mesh: &PreparedMesh,
    a: &ParameterizedChart,
    b: &ParameterizedChart,
    cut_costs: &[f64],
) -> Option<(ChartDisk, Vec<[f64; 2]>)> {
    let (da, db) = (&a.disk, &b.disk);
    let na = da.local_positions.len();
    let total = na + db.local_positions.len();
    // Local corner order must follow the mesh face's corner order.
    let corners_ok = |d: &ChartDisk| {
        d.global_faces.iter().zip(&d.local_faces).all(|(&gf, lf)| {
            (0..3).all(|k| d.local_to_global_vert[lf[k]] == mesh.faces[gf][k])
        })
    };
    if !corners_ok(da) || !corners_ok(db) {
        return None;
    }
    let mut b_index: HashMap<usize, usize> = HashMap::with_capacity_and_hasher(db.global_faces.len(), Default::default());
    for (j, &gf) in db.global_faces.iter().enumerate() {
        b_index.insert(gf, j);
    }
    let mut parent: Vec<usize> = (0..total).collect();
    fn find(parent: &mut [usize], mut x: usize) -> usize {
        while parent[x] != x {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        x
    }
    let mut pairs: Vec<([f64; 2], [f64; 2])> = Vec::new();
    for (i, &gf) in da.global_faces.iter().enumerate() {
        for k in 0..3 {
            let Some(nf) = mesh.face_neighbors[gf][k] else { continue };
            let Some(&j) = b_index.get(&nf) else { continue };
            if mesh.edges[mesh.face_edge_indices[gf][k]].is_forced_seam {
                return None;
            }
            for c in [k, (k + 1) % 3] {
                let g = mesh.faces[gf][c];
                let c2 = (0..3).find(|&c2| mesh.faces[nf][c2] == g)?;
                let (la, lb) = (da.local_faces[i][c], db.local_faces[j][c2]);
                let (ra, rb) = (find(&mut parent, la), find(&mut parent, na + lb));
                if ra != rb {
                    parent[rb] = ra;
                }
                pairs.push((a.uvs[la], b.uvs[lb]));
            }
        }
    }
    if pairs.len() < 2 {
        return None;
    }
    // Rigid 2D Procrustes of chart b's seam points onto chart a's.
    let n = pairs.len() as f64;
    let (mut ca, mut cb) = ([0.0f64; 2], [0.0f64; 2]);
    for (pa, pb) in &pairs {
        ca[0] += pa[0] / n;
        ca[1] += pa[1] / n;
        cb[0] += pb[0] / n;
        cb[1] += pb[1] / n;
    }
    let (mut sdot, mut scross) = (0.0f64, 0.0f64);
    for (pa, pb) in &pairs {
        let (x, y) = ([pa[0] - ca[0], pa[1] - ca[1]], [pb[0] - cb[0], pb[1] - cb[1]]);
        sdot += y[0] * x[0] + y[1] * x[1];
        scross += y[0] * x[1] - y[1] * x[0];
    }
    let theta = scross.atan2(sdot);
    let (cs, sn) = (theta.cos(), theta.sin());
    let map_b = |p: [f64; 2]| -> [f64; 2] {
        let d = [p[0] - cb[0], p[1] - cb[1]];
        [ca[0] + cs * d[0] - sn * d[1], ca[1] + sn * d[0] + cs * d[1]]
    };

    let mut root_to_new: HashMap<usize, usize> = HashMap::default();
    let mut local_positions: Vec<[f64; 3]> = Vec::with_capacity(total);
    let mut local_to_global_vert: Vec<usize> = Vec::with_capacity(total);
    let mut uv_sum: Vec<[f64; 3]> = Vec::with_capacity(total);
    let mut new_of = vec![0usize; total];
    for old in 0..total {
        let root = find(&mut parent, old);
        let next = local_positions.len();
        let nv = *root_to_new.entry(root).or_insert(next);
        if nv == next {
            let (pos, gv) = if old < na {
                (da.local_positions[old], da.local_to_global_vert[old])
            } else {
                (db.local_positions[old - na], db.local_to_global_vert[old - na])
            };
            local_positions.push(pos);
            local_to_global_vert.push(gv);
            uv_sum.push([0.0; 3]);
        }
        new_of[old] = nv;
        let uv = if old < na { a.uvs[old] } else { map_b(b.uvs[old - na]) };
        uv_sum[nv][0] += uv[0];
        uv_sum[nv][1] += uv[1];
        uv_sum[nv][2] += 1.0;
    }
    let init: Vec<[f64; 2]> = uv_sum.iter().map(|s| [s[0] / s[2], s[1] / s[2]]).collect();
    let mut global_faces = Vec::with_capacity(da.global_faces.len() + db.global_faces.len());
    let mut local_faces = Vec::with_capacity(global_faces.capacity());
    for (gf, lf) in da.global_faces.iter().zip(&da.local_faces) {
        global_faces.push(*gf);
        local_faces.push([new_of[lf[0]], new_of[lf[1]], new_of[lf[2]]]);
    }
    for (gf, lf) in db.global_faces.iter().zip(&db.local_faces) {
        global_faces.push(*gf);
        local_faces.push([new_of[na + lf[0]], new_of[na + lf[1]], new_of[na + lf[2]]]);
    }

    // Topology: one disk with a single pinch-free boundary loop.
    let vert_count = local_positions.len();
    let mut edge_count: HashMap<(usize, usize), usize> = HashMap::default();
    let mut local_edge_cut_costs: HashMap<(usize, usize), f64> = HashMap::default();
    for (tri, &gf) in local_faces.iter().zip(&global_faces) {
        for k in 0..3 {
            let (va, vb) = (tri[k], tri[(k + 1) % 3]);
            let key = if va <= vb { (va, vb) } else { (vb, va) };
            *edge_count.entry(key).or_default() += 1;
            local_edge_cut_costs.insert(key, cut_costs[mesh.face_edge_indices[gf][k]]);
        }
    }
    let euler = vert_count as isize - edge_count.len() as isize + local_faces.len() as isize;
    if euler != 1 || edge_count.values().any(|&c| c > 2) {
        return None;
    }
    let mut boundary_next = vec![usize::MAX; vert_count];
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
        return None;
    }
    let disk = ChartDisk {
        global_faces,
        local_positions,
        local_faces,
        local_to_global_vert,
        boundary_loop,
        local_edge_cut_costs,
    };
    Some((disk, init))
}

/// Unfolds the union of two charts as one disk, with up to `zip_darts` new slits when needed.
///
/// The two disks are glued along their shared seam (keeping their slits) and SLIM starts from
/// their current layouts; when gluing is impossible the union is re-cut and unfolded from scratch.
fn try_zip(
    mesh: &PreparedMesh,
    a: &ParameterizedChart,
    b: &ParameterizedChart,
    cut_costs: &[f64],
    config: &UnwrapConfig,
) -> Option<ParameterizedChart> {
    let (chart, prior_slits) = match glue_charts(mesh, a, b, cut_costs) {
        Some((disk, init)) => (parameterize_single_disk_warm(&disk, init), a.slits + b.slits),
        None => {
            let mut faces = Vec::with_capacity(a.disk.global_faces.len() + b.disk.global_faces.len());
            faces.extend_from_slice(&a.disk.global_faces);
            faces.extend_from_slice(&b.disk.global_faces);
            let disks = cut_group_to_disks_ex(mesh, &faces, cut_costs, 0, config.cone_pin_deg);
            if disks.len() != 1 {
                return None;
            }
            (parameterize_single_disk(&disks[0]), 0)
        }
    };
    let mut chart = chart;
    chart.slits = prior_slits;
    if zip_gate(&chart, config) {
        return Some(chart);
    }
    // A crushed start (huge distortion) is not rescued by a handful of darts.
    if config.zip_darts == 0
        || chart.disk.local_faces.len() < crate::relax::SLIT_MIN_FACES
        || chart.sym_dirichlet_p95 > 1e3
    {
        return None;
    }
    let relaxed = crate::relax::slit_relax_chart_n(chart, config, config.zip_darts, ZIP_FAILED_DARTS);
    zip_gate(&relaxed, config).then_some(relaxed)
}

/// Merges adjacent chart pairs whose union unfolds cleanly (see module docs).
///
/// Each round evaluates every candidate pair (not only a disjoint matching) in parallel, caches
/// the outcome by the pair's stable chart ids, and then applies the best-ranked disjoint subset
/// of the successful ones. A pair whose charts did not change is never unfolded twice, so later
/// rounds only pay for pairs that involve freshly merged charts.
pub(crate) fn zip_charts(
    mesh_in: &PreparedMesh,
    charts_in: Vec<ParameterizedChart>,
    cut_costs: &[f64],
    config: &UnwrapConfig,
) -> Vec<ParameterizedChart> {
    if config.zip_max_faces == 0 || charts_in.len() < 2 {
        return charts_in;
    }
    // Soft seams (panel seams on organic shells) may be zipped: unfold on a view where they are
    // ordinary edges.
    let soft_view;
    let mesh: &PreparedMesh = if mesh_in.edges.iter().any(|e| e.is_soft_seam) {
        let mut view = mesh_in.clone();
        for edge in &mut view.edges {
            if edge.is_soft_seam {
                edge.is_forced_seam = false;
            }
        }
        soft_view = view;
        &soft_view
    } else {
        mesh_in
    };
    // Stable ids so cached outcomes stay valid after other charts merge.
    let mut charts: Vec<(usize, ParameterizedChart)> = charts_in.into_iter().enumerate().collect();
    let mut next_id = charts.len();
    let mut cache: HashMap<(usize, usize), Option<ParameterizedChart>> = HashMap::default();
    let mut owner = vec![usize::MAX; mesh.faces.len()];
    let mut merged_total = 0usize;
    let mut evaluated_total = 0usize;

    for round in 0..MAX_ROUNDS {
        let t_round = debug_enabled().then(std::time::Instant::now);
        owner.iter_mut().for_each(|o| *o = usize::MAX);
        for (slot, (_, ch)) in charts.iter().enumerate() {
            for &gf in &ch.disk.global_faces {
                owner[gf] = slot;
            }
        }
        // Per chart: border length, and shared seam length with each neighbouring chart
        // (pairs that share any forced seam are never merged).
        let mut border = vec![0.0f64; charts.len()];
        let mut shared: HashMap<(usize, usize), f64> = HashMap::default();
        let mut forced_pair: HashSet<(usize, usize)> = HashSet::default();
        for (slot, (_, ch)) in charts.iter().enumerate() {
            for &gf in &ch.disk.global_faces {
                for corner in 0..3 {
                    let eid = mesh.face_edge_indices[gf][corner];
                    let edge = &mesh.edges[eid];
                    let nb_slot = mesh.face_neighbors[gf][corner].map(|nb| owner[nb]).unwrap_or(usize::MAX);
                    if nb_slot == slot {
                        continue;
                    }
                    border[slot] += edge.length;
                    if nb_slot == usize::MAX || nb_slot < slot {
                        continue; // each pair counted once (from its lower slot)
                    }
                    let key = (slot, nb_slot);
                    if edge.is_forced_seam {
                        forced_pair.insert(key);
                    } else {
                        *shared.entry(key).or_default() += edge.length;
                    }
                }
            }
        }
        // (share, merged faces, slot a, slot b, id key)
        let mut cands: Vec<(f64, usize, usize, usize, (usize, usize))> = Vec::new();
        for (&(sa, sb), &len) in &shared {
            if forced_pair.contains(&(sa, sb)) {
                continue;
            }
            let (ia, ib) = (charts[sa].0, charts[sb].0);
            let key = (ia.min(ib), ia.max(ib));
            if matches!(cache.get(&key), Some(None)) {
                continue;
            }
            let (fa, fb) = (&charts[sa].1.disk.global_faces, &charts[sb].1.disk.global_faces);
            let merged = fa.len() + fb.len();
            if merged > config.zip_max_faces {
                continue;
            }
            if chart_is_relaxed(mesh, fa) || chart_is_relaxed(mesh, fb) {
                continue;
            }
            let share = len / border[sa].min(border[sb]).max(1e-300);
            if share < MIN_SHARED_SHARE {
                continue;
            }
            cands.push((share, merged, sa, sb, key));
        }
        if cands.is_empty() {
            break;
        }
        cands.sort_by(|a, b| {
            b.0.total_cmp(&a.0)
                .then(a.1.cmp(&b.1))
                .then(a.4.cmp(&b.4))
        });
        let todo: Vec<(usize, usize, (usize, usize))> = cands
            .iter()
            .filter(|c| !cache.contains_key(&c.4))
            .take(MAX_PAIRS_PER_ROUND)
            .map(|c| (c.2, c.3, c.4))
            .collect();
        let eval = |&(sa, sb, _): &(usize, usize, (usize, usize))| -> Option<ParameterizedChart> {
            try_zip(mesh, &charts[sa].1, &charts[sb].1, cut_costs, config)
        };
        #[cfg(feature = "parallel")]
        let results: Vec<Option<ParameterizedChart>> = todo.par_iter().map(eval).collect();
        #[cfg(not(feature = "parallel"))]
        let results: Vec<Option<ParameterizedChart>> = todo.iter().map(eval).collect();
        evaluated_total += todo.len();
        for (t, res) in todo.iter().zip(results) {
            cache.insert(t.2, res);
        }

        // Apply the best-ranked disjoint set of successful merges.
        let mut used = vec![false; charts.len()];
        let mut slots: Vec<Option<(usize, ParameterizedChart)>> = charts.into_iter().map(Some).collect();
        let mut merged_round = 0usize;
        for &(_, _, sa, sb, key) in &cands {
            if used[sa] || used[sb] {
                continue;
            }
            let Some(Some(_)) = cache.get(&key) else {
                continue;
            };
            let merged = cache.remove(&key).flatten().expect("checked above");
            used[sa] = true;
            used[sb] = true;
            let (keep, drop_slot) = (sa.min(sb), sa.max(sb));
            slots[keep] = Some((next_id, merged));
            slots[drop_slot] = None;
            next_id += 1;
            merged_round += 1;
        }
        charts = slots.into_iter().flatten().collect();
        merged_total += merged_round;
        if debug_enabled() {
            eprintln!(
                "[pancake] zip round {round}: evaluated {} merged {merged_round} charts={} {:.1} ms",
                todo.len(),
                charts.len(),
                t_round.map(|t| t.elapsed().as_secs_f64() * 1e3).unwrap_or(0.0)
            );
        }
        if merged_round == 0 && todo.len() < MAX_PAIRS_PER_ROUND {
            break;
        }
    }
    if debug_enabled() {
        eprintln!("[pancake] zip merged {merged_total} pairs ({evaluated_total} unfolds), charts={}", charts.len());
    }
    charts.into_iter().map(|(_, ch)| ch).collect()
}
