use crate::fast_hash::{HashMap, HashSet};
use std::collections::{BinaryHeap, VecDeque};

#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::mesh::{cross3, dot3, norm_sq3, sub3, PreparedMesh};
use crate::segment::{cut_group_to_disks_ex, ChartDisk};
use crate::UnwrapConfig;

#[derive(Debug, Clone)]
pub struct ParameterizedChart {
    pub disk: ChartDisk,
    pub uvs: Vec<[f64; 2]>,
    pub sym_dirichlet_mean: f64,
    pub sym_dirichlet_p95: f64,
    pub area_3d: f64,
    pub has_defects: bool,
    /// Area-weighted p95 / p05 of the per-face texel density `sqrt(area_2d / area_3d)` inside
    /// the chart (1.0 = perfectly even). High values mean some faces get far more texels than
    /// others, which shows up as blurry / over-sharp patches after baking.
    pub td_spread: f64,
    /// Number of interior slits (darts) opened inside this chart by distortion relaxation.
    pub slits: usize,
}

#[derive(Clone, Copy)]
pub(crate) struct TriFrame {
    dm_inv: [[f64; 2]; 2],
    pub(crate) area_3d: f64,
    grad: [[f64; 2]; 3],
}

pub fn parameterize_charts(
    mesh: &PreparedMesh,
    initial_disks: Vec<ChartDisk>,
    cut_costs: &[f64],
    config: &UnwrapConfig,
) -> (Vec<ParameterizedChart>, usize) {
    let mut split_count = 0usize;
    let mut batch: Vec<Job> = initial_disks
        .into_iter()
        .map(|disk| Job { disk, depth: 0, forced: false, done: None })
        .collect();
    let mut finished: Vec<ParameterizedChart> = Vec::new();

    for guard_round in 0..=GLOBAL_TD_ROUNDS {
        let mut done: Vec<(ParameterizedChart, usize)> = Vec::new();
        relax_and_split(mesh, batch, cut_costs, config, &mut done, &mut split_count);
        // Later guard rounds only merge the charts they just re-split.
        let mut fresh = vec![guard_round == 0; finished.len()];
        fresh.resize(finished.len() + done.len(), true);
        finished.extend(done.into_iter().map(|(chart, _)| chart));
        if debug_enabled() {
            eprintln!("[pancake] round {guard_round} pre-merge charts={}", finished.len());
        }
        // Timing only when debugging (Instant is unavailable on wasm32).
        let dbg_t0 = debug_enabled().then(std::time::Instant::now);
        if config.merge_below > 0 && finished.len() > 1 {
            finished = merge_small_charts(mesh, finished, &fresh, cut_costs, config);
        }
        if let Some(t0) = dbg_t0 {
            eprintln!("[pancake] merge {:.1} ms, charts={}", t0.elapsed().as_secs_f64() * 1e3, finished.len());
        }
        if guard_round == GLOBAL_TD_ROUNDS {
            break;
        }
        // Global texel-density guard: when the whole mesh is too uneven, send back only the
        // charts that put the most area into the tails (slits first, then splits).
        let picked = pick_td_offenders(mesh, &finished);
        if picked.is_empty() {
            break;
        }
        let mut keep = Vec::with_capacity(finished.len());
        batch = Vec::new();
        for (index, chart) in finished.into_iter().enumerate() {
            if picked.contains(&index) {
                // Up to two more split levels for charts the guard sends back.
                batch.push(Job { disk: chart.disk.clone(), depth: config.max_split_depth, forced: true, done: Some(chart) });
            } else {
                keep.push(chart);
            }
        }
        finished = keep;
    }

    // Seam zipping: merge adjacent charts of any size whose union still unfolds cleanly.
    let dbg_tz = debug_enabled().then(std::time::Instant::now);
    if config.zip_max_faces > 0 && finished.len() > 1 {
        finished = crate::zip::zip_charts(mesh, finished, cut_costs, config);
    }
    if let Some(tz) = dbg_tz {
        eprintln!("[pancake] zip {:.1} ms, charts={}", tz.elapsed().as_secs_f64() * 1e3, finished.len());
    }

    // Seam smoothing between neighbouring charts (sawtooth teeth), once at the end.
    let dbg_t1 = debug_enabled().then(std::time::Instant::now);
    if finished.len() > 1 {
        finished = crate::relax::smooth_chart_borders(mesh, finished, cut_costs, config);
    }
    if let Some(t1) = dbg_t1 {
        eprintln!("[pancake] border smoothing {:.1} ms, charts={}", t1.elapsed().as_secs_f64() * 1e3, finished.len());
    }

    (finished, split_count)
}

/// `PANCAKE_DEBUG=1` prints one line per final chart to stderr.
pub(crate) fn debug_enabled() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| std::env::var_os("PANCAKE_DEBUG").is_some_and(|v| v != "0"))
}

/// Mean symmetric-Dirichlet cap for a regular chart.
pub(crate) const SD_MEAN_CAP: f64 = 3.2;
/// Per-chart backstop: a chart whose internal texel-density spread exceeds this is relaxed
/// (slits, then splits) even when the whole mesh is within [`GLOBAL_TD_TARGET`]. The tighter
/// whole-mesh target is enforced by the global guard, which only sends back the charts that
/// actually put area into the tails (a strict per-chart cap here would over-chop organic
/// meshes whose spread is already fine overall).
pub(crate) const TD_SPREAD_TRIGGER: f64 = 2.4;

/// True when a chart is not acceptable as a final island: defects, or distortion /
/// internal texel-density spread above the caps.
#[inline]
pub(crate) fn chart_fails_gate(chart: &ParameterizedChart, config: &UnwrapConfig) -> bool {
    chart.has_defects
        || chart.sym_dirichlet_p95 > config.sd_limit
        || chart.sym_dirichlet_mean > SD_MEAN_CAP
        || chart.td_spread > TD_SPREAD_TRIGGER
}

/// One chart waiting to be (re)parameterized.
struct Job {
    disk: ChartDisk,
    depth: usize,
    /// Sent back by the global texel-density guard: relax its spread even if it passes the
    /// per-chart caps.
    forced: bool,
    /// Already parameterized (forced jobs keep their slits and UVs).
    done: Option<ParameterizedChart>,
}

/// A start this distorted on a chart this big means the Tutte start crushed it (long limbs):
/// slits do not rescue it, so it goes straight to splitting.
const HOPELESS_P95: f64 = 1e3;
const HOPELESS_MIN_FACES: usize = 1000;

/// Rounds of the global texel-density guard.
const GLOBAL_TD_ROUNDS: usize = 3;
/// Whole-mesh area-weighted texel-density spread (p95 / p05) the guard aims for.
pub(crate) const GLOBAL_TD_TARGET: f64 = 1.72;
/// Most charts the guard sends back per round.
const GLOBAL_TD_MAX_PICKS: usize = 8;

/// Parameterizes every job (in parallel), opens slits where a chart fails its caps, and splits
/// what slits cannot fix, until every chart is final.
fn relax_and_split(
    mesh: &PreparedMesh,
    mut batch: Vec<Job>,
    cut_costs: &[f64],
    config: &UnwrapConfig,
    finished: &mut Vec<(ParameterizedChart, usize)>,
    split_count: &mut usize,
) {
    while !batch.is_empty() {
        // Parameterize, then try slit-first relaxation (interior darts inside the same disk)
        // before the chart is ever considered for splitting. Runs in parallel per chart.
        let eval_one = |job: Job| -> (ParameterizedChart, usize, bool) {
            let chart = match job.done {
                Some(chart) => chart,
                None => parameterize_single_disk(&job.disk),
            };
            let relaxed = chart_is_relaxed(mesh, &chart.disk.global_faces);
            let wants_relax = chart_fails_gate(&chart, config)
                || (job.forced && chart.td_spread > crate::relax::TD_SPREAD_TARGET);
            let hopeless = chart.sym_dirichlet_p95 >= HOPELESS_P95 && chart.disk.local_faces.len() >= HOPELESS_MIN_FACES;
            if !relaxed && !hopeless && chart.disk.local_faces.len() >= crate::relax::SLIT_MIN_FACES && wants_relax {
                (crate::relax::slit_relax_chart(chart, config), job.depth, job.forced)
            } else {
                (chart, job.depth, job.forced)
            }
        };

        #[cfg(feature = "parallel")]
        let evaluated: Vec<(ParameterizedChart, usize, bool)> = batch.into_par_iter().map(eval_one).collect();
        #[cfg(not(feature = "parallel"))]
        let evaluated: Vec<(ParameterizedChart, usize, bool)> = batch.into_iter().map(eval_one).collect();

        let mut next_batch = Vec::new();
        for (chart, depth, forced) in evaluated {
            let has_defects = chart.has_defects;
            let max_depth = config.max_split_depth
                + if has_defects {
                    if chart.disk.local_faces.len() >= 12 { 8 } else { 4 }
                } else if forced {
                    2
                } else {
                    0
                };
            let relaxed = chart_is_relaxed(mesh, &chart.disk.global_faces);
            let needs_split = depth < max_depth
                && chart.disk.local_faces.len() >= 4
                && (has_defects
                    || (!relaxed
                        && chart.disk.local_faces.len() >= 24
                        && (chart_fails_gate(&chart, config)
                            || (forced && chart.td_spread > crate::relax::TD_SPREAD_TARGET))));

            if needs_split && debug_enabled() {
                eprintln!(
                    "[pancake] split faces={} depth={} p95={:.2} mean={:.2} td={:.3} slits={} defects={} forced={}",
                    chart.disk.local_faces.len(), depth, chart.sym_dirichlet_p95, chart.sym_dirichlet_mean,
                    chart.td_spread, chart.slits, has_defects, forced
                );
            }
            if needs_split {
                if let Some((part_a, part_b)) = split_distorted_chart(mesh, &chart, cut_costs) {
                    if !part_a.is_empty() && !part_b.is_empty() {
                        *split_count += 1;
                        let disks_a = cut_group_to_disks_ex(mesh, &part_a, cut_costs, depth + 1, config.cone_pin_deg);
                        let disks_b = cut_group_to_disks_ex(mesh, &part_b, cut_costs, depth + 1, config.cone_pin_deg);
                        for sub_disk in disks_a.into_iter().chain(disks_b.into_iter()) {
                            next_batch.push(Job { disk: sub_disk, depth: depth + 1, forced: false, done: None });
                        }
                        continue;
                    }
                }
            }
            // Final bijectivity fallback if a boundary-intersecting chart reached max split depth.
            let final_chart = if has_defects {
                parameterize_single_disk_guarded(&chart.disk)
            } else {
                chart
            };
            if debug_enabled() {
                eprintln!(
                    "[pancake] final chart faces={} depth={} p95={:.2} mean={:.2} td={:.3} slits={} defects={}->{} relaxed={}",
                    final_chart.disk.local_faces.len(), depth, final_chart.sym_dirichlet_p95,
                    final_chart.sym_dirichlet_mean, final_chart.td_spread, final_chart.slits,
                    has_defects, final_chart.has_defects, relaxed
                );
            }
            finished.push((final_chart, depth));
        }
        batch = next_batch;
    }
}

/// Indices of the charts the global texel-density guard sends back, or none when the whole
/// mesh's area-weighted texel-density spread is within [`GLOBAL_TD_TARGET`].
///
/// Every chart is scaled to its 3D area, so texel density is comparable across charts. Faces
/// outside the band `[c / sqrt(T), c * sqrt(T)]` around the geometric centre `c` of p05 / p95
/// are the offenders; the charts holding most of the offending area are picked.
fn pick_td_offenders(mesh: &PreparedMesh, finished: &[ParameterizedChart]) -> Vec<usize> {
    let mut faces: Vec<(f64, f64, usize)> = Vec::new(); // (density, 3D area, chart)
    for (index, chart) in finished.iter().enumerate() {
        let frames = build_tri_frames(&chart.disk.local_positions, &chart.disk.local_faces);
        for (face, frame) in chart.disk.local_faces.iter().zip(frames.iter()) {
            if frame.area_3d > 1e-12 {
                let td = (signed_uv_area(&chart.uvs, *face).abs().max(1e-300) / frame.area_3d).sqrt();
                faces.push((td, frame.area_3d, index));
            }
        }
    }
    if faces.len() < 2 {
        return Vec::new();
    }
    let mut sorted: Vec<(f64, f64)> = faces.iter().map(|f| (f.0, f.1)).collect();
    sorted.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    let total: f64 = sorted.iter().map(|f| f.1).sum::<f64>().max(1e-300);
    let (mut p05, mut p95, mut acc) = (None, None, 0.0f64);
    for &(td, area) in &sorted {
        acc += area / total;
        if p05.is_none() && acc >= 0.05 {
            p05 = Some(td);
        }
        if p95.is_none() && acc >= 0.95 {
            p95 = Some(td);
            break;
        }
    }
    let last = sorted[sorted.len() - 1].0;
    let (p05, p95) = (p05.unwrap_or(last).max(1e-300), p95.unwrap_or(last));
    let spread = p95 / p05;
    if debug_enabled() {
        eprintln!("[pancake] global td spread {spread:.3}");
    }
    if spread <= GLOBAL_TD_TARGET {
        return Vec::new();
    }
    let centre = (p05 * p95).sqrt();
    let half = GLOBAL_TD_TARGET.sqrt();
    let (lo, hi) = (centre / half, centre * half);
    let mut offending = vec![0.0f64; finished.len()];
    for &(td, area, index) in &faces {
        if td < lo || td > hi {
            offending[index] += area;
        }
    }
    let total_off: f64 = offending.iter().sum();
    let mut order: Vec<usize> = (0..finished.len())
        .filter(|&i| offending[i] > 0.0)
        .filter(|&i| {
            let chart = &finished[i];
            chart.disk.local_faces.len() >= crate::relax::SLIT_MIN_FACES
                && !chart_is_relaxed(mesh, &chart.disk.global_faces)
        })
        .collect();
    order.sort_by(|&a, &b| offending[b].total_cmp(&offending[a]).then_with(|| a.cmp(&b)));
    let mut picked = Vec::new();
    let mut covered = 0.0f64;
    for index in order {
        if picked.len() >= GLOBAL_TD_MAX_PICKS || covered >= 0.6 * total_off {
            break;
        }
        covered += offending[index];
        picked.push(index);
    }
    picked
}

/// True when every face of the chart is flagged relaxed (tiny detail part).
#[inline]
pub(crate) fn chart_is_relaxed(mesh: &PreparedMesh, global_faces: &[usize]) -> bool {
    !mesh.face_relaxed.is_empty()
        && !global_faces.is_empty()
        && global_faces.iter().all(|&face| mesh.face_relaxed[face])
}

/// Greedy merging of small charts into an adjacent chart, as long as the merged chart unfolds
/// without defects and within the distortion caps.
///
/// Works in rounds: each round takes the candidates (each small chart paired with the neighbour
/// it shares the longest non-seam boundary with) in greedy order (smallest chart first) and keeps a
/// set in which no chart appears twice. Those merges are independent, so they are evaluated in
/// parallel and then applied together. The result is deterministic and independent of the thread
/// count; it differs from a strictly one-at-a-time greedy only in tie order.
fn merge_small_charts(
    mesh: &PreparedMesh,
    charts_in: Vec<ParameterizedChart>,
    fresh_in: &[bool],
    cut_costs: &[f64],
    config: &UnwrapConfig,
) -> Vec<ParameterizedChart> {
    let mut charts: Vec<(usize, ParameterizedChart)> = charts_in
        .into_iter()
        .enumerate()
        .collect();
    // Only fresh charts (and the charts they merge into) may start a merge.
    let mut fresh: HashSet<usize> = (0..charts.len()).filter(|&i| fresh_in.get(i).copied().unwrap_or(true)).collect();
    let mut next_id = charts.len();
    let mut rejected: HashSet<(usize, usize)> = HashSet::default();
    let mut face_owner = vec![usize::MAX; mesh.faces.len()];

    loop {
        for (slot, (_, ch)) in charts.iter().enumerate() {
            for &gf in &ch.disk.global_faces {
                face_owner[gf] = slot;
            }
        }
        // Each eligible chart (< merge_below faces, or relaxed) with an un-rejected neighbour
        // proposes merging into the neighbour it shares the longest boundary with.
        let mut cands: Vec<(usize, usize, usize)> = Vec::new(); // (face_count, slot_a, slot_b)
        for slot_a in 0..charts.len() {
            let n_faces = charts[slot_a].1.disk.global_faces.len();
            if !fresh.contains(&charts[slot_a].0) {
                continue;
            }
            if n_faces >= config.merge_below && !chart_is_relaxed(mesh, &charts[slot_a].1.disk.global_faces) {
                continue;
            }
            let id_a = charts[slot_a].0;
            let mut shared_len: Vec<(usize, f64)> = Vec::new();
            for &gf in &charts[slot_a].1.disk.global_faces {
                for corner in 0..3 {
                    let eid = mesh.face_edge_indices[gf][corner];
                    if mesh.edges[eid].is_forced_seam {
                        continue;
                    }
                    if let Some(nb) = mesh.face_neighbors[gf][corner] {
                        let slot_b = face_owner[nb];
                        if slot_b != usize::MAX && slot_b != slot_a {
                            let id_b = charts[slot_b].0;
                            let pair = if id_a < id_b { (id_a, id_b) } else { (id_b, id_a) };
                            if !rejected.contains(&pair) {
                                match shared_len.iter_mut().find(|e| e.0 == slot_b) {
                                    Some(e) => e.1 += mesh.edges[eid].length,
                                    None => shared_len.push((slot_b, mesh.edges[eid].length)),
                                }
                            }
                        }
                    }
                }
            }
            // longest shared boundary; ties go to the lowest slot
            let best = shared_len.iter().copied().fold(None::<(usize, f64)>, |acc, e| match acc {
                Some(b) if b.1 > e.1 || (b.1 == e.1 && b.0 < e.0) => Some(b),
                _ => Some(e),
            });
            if let Some((slot_b, _)) = best {
                cands.push((n_faces, slot_a, slot_b));
            }
        }
        if cands.is_empty() {
            break;
        }
        cands.sort_unstable_by_key(|&(n, sa, _)| (n, sa));
        let mut used = vec![false; charts.len()];
        let mut picks: Vec<(usize, usize)> = Vec::new();
        for &(_, sa, sb) in &cands {
            if !used[sa] && !used[sb] {
                used[sa] = true;
                used[sb] = true;
                picks.push((sa, sb));
            }
        }

        let eval_merge = |&(sa, sb): &(usize, usize)| -> Option<ParameterizedChart> {
            let mut merged_faces = Vec::with_capacity(
                charts[sa].1.disk.global_faces.len() + charts[sb].1.disk.global_faces.len(),
            );
            merged_faces.extend_from_slice(&charts[sa].1.disk.global_faces);
            merged_faces.extend_from_slice(&charts[sb].1.disk.global_faces);
            let disks = cut_group_to_disks_ex(mesh, &merged_faces, cut_costs, 0, config.cone_pin_deg);
            if disks.len() != 1 {
                return None;
            }
            let cand = parameterize_single_disk(&disks[0]);
            let tiny_merge = charts[sa].1.disk.global_faces.len() <= 36;
            let relaxed_merge = chart_is_relaxed(mesh, &merged_faces);
            let p95_cap = if relaxed_merge {
                f64::INFINITY
            } else if tiny_merge {
                config.sd_limit * 1.55
            } else {
                config.sd_limit
            };
            let mean_cap = if relaxed_merge { f64::INFINITY } else if tiny_merge { 4.2 } else { 3.2 };
            let td_cap = if relaxed_merge { f64::INFINITY } else { TD_SPREAD_TRIGGER };
            (!cand.has_defects
                && cand.sym_dirichlet_p95 <= p95_cap
                && cand.sym_dirichlet_mean <= mean_cap
                && cand.td_spread <= td_cap)
                .then_some(cand)
        };
        #[cfg(feature = "parallel")]
        let results: Vec<Option<ParameterizedChart>> = picks.par_iter().map(eval_merge).collect();
        #[cfg(not(feature = "parallel"))]
        let results: Vec<Option<ParameterizedChart>> = picks.iter().map(eval_merge).collect();

        let mut slots: Vec<Option<(usize, ParameterizedChart)>> = charts.into_iter().map(Some).collect();
        for (&(sa, sb), res) in picks.iter().zip(results) {
            match res {
                Some(merged) => {
                    // the merged chart takes the lower slot so slot order stays stable
                    let (keep, drop_slot) = (sa.min(sb), sa.max(sb));
                    slots[keep] = Some((next_id, merged));
                    slots[drop_slot] = None;
                    fresh.insert(next_id);
                    next_id += 1;
                }
                None => {
                    let (id_a, id_b) = (slots[sa].as_ref().unwrap().0, slots[sb].as_ref().unwrap().0);
                    rejected.insert(if id_a < id_b { (id_a, id_b) } else { (id_b, id_a) });
                }
            }
        }
        charts = slots.into_iter().flatten().collect();
    }

    charts.into_iter().map(|(_, ch)| ch).collect()
}

fn split_distorted_chart(
    mesh: &PreparedMesh,
    chart: &ParameterizedChart,
    cut_costs: &[f64],
) -> Option<(Vec<usize>, Vec<usize>)> {
    let frames = build_tri_frames(&chart.disk.local_positions, &chart.disk.local_faces);
    let mut worst_face = 0usize;
    let mut worst_sd = -1.0f64;

    for (fi, face) in chart.disk.local_faces.iter().enumerate() {
        if frames[fi].area_3d <= 1e-12 {
            continue;
        }
        let (_, sd) = triangle_svd_and_sd(&chart.uvs, face, &frames[fi]);
        if sd > worst_sd {
            worst_sd = sd;
            worst_face = fi;
        }
    }

    let face_count = chart.disk.global_faces.len();
    let mut global_to_local: HashMap<usize, usize> = HashMap::with_capacity_and_hasher(face_count, Default::default());
    for (local_f, &global_f) in chart.disk.global_faces.iter().enumerate() {
        global_to_local.insert(global_f, local_f);
    }

    let mut dual_adj: Vec<Vec<(usize, f64)>> = vec![Vec::new(); face_count];
    for (local_f, &global_f) in chart.disk.global_faces.iter().enumerate() {
        for corner in 0..3 {
            if let Some(neighbor) = mesh.face_neighbors[global_f][corner] {
                if let Some(&n_local) = global_to_local.get(&neighbor) {
                    let eid = mesh.face_edge_indices[global_f][corner];
                    let dual_step_weight = cut_costs[eid].max(1e-6);
                    dual_adj[local_f].push((n_local, dual_step_weight));
                }
            }
        }
    }

    let dist_seed = dijkstra_faces(&dual_adj, &[worst_face]);
    let end_a = dist_seed
        .iter()
        .enumerate()
        .filter(|(_, &dist)| dist.is_finite())
        .max_by(|(_, a_dist), (_, b_dist)| a_dist.partial_cmp(b_dist).unwrap())
        .map(|(face_idx, _)| face_idx)
        .unwrap_or(worst_face);

    let dist_from_a = dijkstra_faces(&dual_adj, &[end_a]);
    let end_b = dist_from_a
        .iter()
        .enumerate()
        .filter(|(_, &dist)| dist.is_finite())
        .max_by(|(_, a_dist), (_, b_dist)| a_dist.partial_cmp(b_dist).unwrap())
        .map(|(face_idx, _)| face_idx)
        .unwrap_or((end_a + face_count / 2) % face_count);

    if end_b == end_a {
        return None;
    }
    let dist_from_b = dijkstra_faces(&dual_adj, &[end_b]);

    let mut poly_slot_map: HashMap<u32, usize> = HashMap::with_capacity_and_hasher(face_count, Default::default());
    let mut poly_members: Vec<Vec<usize>> = Vec::with_capacity(face_count);
    for (local_f, &global_f) in chart.disk.global_faces.iter().enumerate() {
        let poly_id = mesh.face_groups[global_f];
        if let Some(&slot) = poly_slot_map.get(&poly_id) {
            poly_members[slot].push(local_f);
        } else {
            let slot = poly_members.len();
            poly_slot_map.insert(poly_id, slot);
            poly_members.push(vec![local_f]);
        }
    }
    if poly_members.len() < 2 {
        return None;
    }

    let mut poly_dists: Vec<(usize, f64, f64)> = Vec::with_capacity(poly_members.len());
    for (slot, members) in poly_members.iter().enumerate() {
        let count_f64 = members.len() as f64;
        let mean_da = members.iter().map(|&local_f| dist_from_a[local_f]).sum::<f64>() / count_f64;
        let mean_db = members.iter().map(|&local_f| dist_from_b[local_f]).sum::<f64>() / count_f64;
        poly_dists.push((slot, mean_da, mean_db));
    }

    // Side of every polygon slot: true = part A (Voronoi by mean crease-weighted distance).
    let mut side_a: Vec<bool> = vec![false; poly_members.len()];
    for &(slot, mean_da, mean_db) in &poly_dists {
        side_a[slot] = mean_da <= mean_db;
    }
    let count_a: usize = (0..poly_members.len()).filter(|&s| side_a[s]).map(|s| poly_members[s].len()).sum();

    // Balance guard: if Voronoi split is skewed (<20% on smaller side), bisect complete polygons by median distance.
    if count_a.min(face_count - count_a) < face_count / 5 {
        poly_dists.sort_by(|first, second| {
            first
                .1
                .partial_cmp(&second.1)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        let half_faces = face_count / 2;
        let total_polys = poly_dists.len();
        let mut filled_a = 0usize;
        for (poly_rank, &(slot, _, _)) in poly_dists.iter().enumerate() {
            let put_in_first = poly_rank == 0 || (filled_a < half_faces && poly_rank + 1 < total_polys);
            side_a[slot] = put_in_first;
            if put_in_first {
                filled_a += poly_members[slot].len();
            }
        }
    }

    // Perimeter-shortening seam smoothing: flip sawtooth teeth across the A/B border.
    smooth_partition_border(mesh, chart, cut_costs, &global_to_local, &poly_slot_map, &poly_members, &mut side_a);

    let mut part_a = Vec::new();
    let mut part_b = Vec::new();
    for (slot, members) in poly_members.iter().enumerate() {
        let target_vec = if side_a[slot] { &mut part_a } else { &mut part_b };
        for &local_f in members {
            target_vec.push(chart.disk.global_faces[local_f]);
        }
    }

    if part_a.is_empty() || part_b.is_empty() {
        return None;
    }
    Some((part_a, part_b))
}

/// Crease-aware seam weight of an edge: its 3D length, discounted on creases / hidden edges
/// (low cut cost per unit length), so a border that runs along a crease counts as shorter.
#[inline]
pub(crate) fn seam_weight(mesh: &PreparedMesh, cut_costs: &[f64], eid: usize) -> f64 {
    let len = mesh.edges[eid].length.max(1e-12);
    let ratio = (cut_costs[eid] / len / 1.2).clamp(0.0, 1.0);
    len * (0.3 + 0.7 * ratio)
}

/// Shortens the border between the two sides of a 2-way chart partition by flipping whole
/// polygon slots whose border with the other side is longer than with their own side
/// (classic 1-triangle sawtooth teeth have 2 of 3 edges on the other side). Forced seams are
/// already seams, so they never count. A flip is only taken when the side it leaves stays one
/// connected, non-trivial piece.
fn smooth_partition_border(
    mesh: &PreparedMesh,
    chart: &ParameterizedChart,
    cut_costs: &[f64],
    global_to_local: &HashMap<usize, usize>,
    poly_slot_map: &HashMap<u32, usize>,
    poly_members: &[Vec<usize>],
    side_a: &mut [bool],
) {
    let slot_count = poly_members.len();
    if slot_count < 3 {
        return;
    }
    // Slot adjacency with crease-aware seam weights and edge counts (forced seams excluded).
    let mut slot_adj: Vec<Vec<(usize, f64)>> = vec![Vec::new(); slot_count];
    let mut slot_conn: Vec<Vec<usize>> = vec![Vec::new(); slot_count];
    for &global_f in &chart.disk.global_faces {
        let slot_f = poly_slot_map[&mesh.face_groups[global_f]];
        for corner in 0..3 {
            let Some(neighbor) = mesh.face_neighbors[global_f][corner] else {
                continue;
            };
            let Some(&n_local) = global_to_local.get(&neighbor) else {
                continue;
            };
            let slot_n = poly_slot_map[&mesh.face_groups[chart.disk.global_faces[n_local]]];
            if slot_n == slot_f {
                continue;
            }
            if !slot_conn[slot_f].contains(&slot_n) {
                slot_conn[slot_f].push(slot_n);
            }
            let eid = mesh.face_edge_indices[global_f][corner];
            if mesh.edges[eid].is_forced_seam {
                continue;
            }
            slot_adj[slot_f].push((slot_n, seam_weight(mesh, cut_costs, eid)));
        }
    }
    let slot_faces: Vec<usize> = poly_members.iter().map(|m| m.len()).collect();
    let total_faces: usize = slot_faces.iter().sum();
    let min_side_faces = (total_faces / 10).max(1);
    let mut faces_a: usize = (0..slot_count).filter(|&s| side_a[s]).map(|s| slot_faces[s]).sum();

    let mut mark = vec![0u32; slot_count];
    let mut stamp = 0u32;
    let mut queue: Vec<usize> = Vec::with_capacity(slot_count);
    for _round in 0..10 {
        let mut flips = 0usize;
        for slot in 0..slot_count {
            let my_side = side_a[slot];
            let (mut to_same, mut to_other, mut n_other) = (0.0f64, 0.0f64, 0usize);
            for &(nb, w) in &slot_adj[slot] {
                if side_a[nb] == my_side {
                    to_same += w;
                } else {
                    to_other += w;
                    n_other += 1;
                }
            }
            let tooth = slot_faces[slot] == 1 && n_other >= 2;
            if !(to_other > 0.0 && (to_other > to_same * 1.03 || tooth)) {
                continue;
            }
            let side_faces = if my_side { faces_a } else { total_faces - faces_a };
            if side_faces < slot_faces[slot] + min_side_faces {
                continue;
            }
            // The side we leave must stay connected without this slot.
            let Some(&start) = slot_conn[slot].iter().find(|&&nb| side_a[nb] == my_side) else {
                continue;
            };
            stamp += 1;
            mark[slot] = stamp;
            mark[start] = stamp;
            queue.clear();
            queue.push(start);
            let mut reached_faces = slot_faces[start];
            while let Some(cur) = queue.pop() {
                for &nb in &slot_conn[cur] {
                    if mark[nb] != stamp && side_a[nb] == my_side {
                        mark[nb] = stamp;
                        reached_faces += slot_faces[nb];
                        queue.push(nb);
                    }
                }
            }
            if reached_faces + slot_faces[slot] != side_faces {
                continue;
            }
            side_a[slot] = !my_side;
            if my_side {
                faces_a -= slot_faces[slot];
            } else {
                faces_a += slot_faces[slot];
            }
            flips += 1;
        }
        if flips == 0 {
            break;
        }
    }
}

#[derive(Clone, Copy, PartialEq)]
struct FaceDistance {
    distance: f64,
    face: usize,
}

impl Eq for FaceDistance {}

impl Ord for FaceDistance {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        // Reversed so `BinaryHeap` pops the nearest face first.
        other
            .distance
            .total_cmp(&self.distance)
            .then_with(|| other.face.cmp(&self.face))
    }
}

impl PartialOrd for FaceDistance {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

pub(crate) fn dijkstra_faces(adj: &[Vec<(usize, f64)>], seeds: &[usize]) -> Vec<f64> {
    let mut dist = vec![f64::INFINITY; adj.len()];
    let mut heap = BinaryHeap::with_capacity(adj.len());
    for &seed in seeds {
        dist[seed] = 0.0;
        heap.push(FaceDistance { distance: 0.0, face: seed });
    }
    while let Some(FaceDistance { distance, face }) = heap.pop() {
        if distance > dist[face] {
            continue;
        }
        for &(next_face, weight) in &adj[face] {
            let candidate = distance + weight;
            if candidate < dist[next_face] {
                dist[next_face] = candidate;
                heap.push(FaceDistance { distance: candidate, face: next_face });
            }
        }
    }
    dist
}

pub fn parameterize_single_disk(disk: &ChartDisk) -> ParameterizedChart {
    parameterize_single_disk_inner(disk, false)
}

pub(crate) fn parameterize_single_disk_guarded(disk: &ChartDisk) -> ParameterizedChart {
    parameterize_single_disk_inner(disk, true)
}

/// Parameterizes a disk starting from given UVs (one per local vertex) instead of a Tutte
/// embedding: used after a slit, where the previous chart's UVs are a flip-free start with the
/// two sides of the slit still closed. SLIM then opens the slit. Falls back to the Tutte path
/// when the start is not flip-free.
pub(crate) fn parameterize_single_disk_warm(disk: &ChartDisk, init_uvs: Vec<[f64; 2]>) -> ParameterizedChart {
    if disk.local_faces.len() < 2 || init_uvs.len() != disk.local_positions.len() {
        return parameterize_single_disk(disk);
    }
    let frames = build_tri_frames(&disk.local_positions, &disk.local_faces);
    let total_3d_area: f64 = frames.iter().map(|frame| frame.area_3d).sum();
    let mut uvs = init_uvs;
    let flipped = disk
        .local_faces
        .iter()
        .zip(frames.iter())
        .any(|(face, frame)| frame.area_3d > 1e-12 && signed_uv_area(&uvs, *face) <= 0.0);
    if flipped || total_3d_area <= 1e-12 {
        return parameterize_single_disk(disk);
    }
    slim_optimize_iters(disk, &frames, total_3d_area, &mut uvs, false, warm_base_iters());
    finalize_chart_metrics(disk, uvs, &frames, total_3d_area)
}

/// SLIM iterations every warm-started chart gets (it starts close to its optimum).
const SLIM_WARM_BASE_ITERS: usize = 6;

fn warm_base_iters() -> usize {
    SLIM_WARM_BASE_ITERS
}

fn parameterize_single_disk_inner(disk: &ChartDisk, guard_boundary: bool) -> ParameterizedChart {
    let vert_count = disk.local_positions.len();
    let face_count = disk.local_faces.len();

    if face_count == 1 {
        let face = disk.local_faces[0];
        let p0 = disk.local_positions[face[0]];
        let p1 = disk.local_positions[face[1]];
        let p2 = disk.local_positions[face[2]];
        let e1 = sub3(p1, p0);
        let e2 = sub3(p2, p0);
        let len1 = norm_sq3(e1).sqrt();
        let mut uvs = vec![[0.0, 0.0]; vert_count];
        if len1 > 1e-12 {
            let x_hat = [e1[0] / len1, e1[1] / len1, e1[2] / len1];
            let cross = cross3(e1, e2);
            let area2 = norm_sq3(cross).sqrt();
            let y2 = area2 / len1;
            let x2 = dot3(e2, x_hat);
            uvs[face[0]] = [0.0, 0.0];
            uvs[face[1]] = [len1, 0.0];
            uvs[face[2]] = [x2, y2.max(1e-6)];
        } else {
            uvs[face[0]] = [0.0, 0.0];
            uvs[face[1]] = [1e-4, 0.0];
            uvs[face[2]] = [0.0, 1e-4];
        }
        return ParameterizedChart {
            disk: disk.clone(),
            uvs,
            sym_dirichlet_mean: 2.0,
            sym_dirichlet_p95: 2.0,
            area_3d: 0.5 * norm_sq3(cross3(e1, e2)).sqrt(),
            has_defects: false,
            td_spread: 1.0,
            slits: 0,
        };
    }

    let frames = build_tri_frames(&disk.local_positions, &disk.local_faces);
    let total_3d_area: f64 = frames.iter().map(|frame| frame.area_3d).sum();

    let mut is_bnd_vert = vec![false; vert_count];
    for &bv in &disk.boundary_loop {
        is_bnd_vert[bv] = true;
    }
    let interior_count = is_bnd_vert.iter().filter(|&&flag| !flag).count();
    if interior_count == 0 && face_count <= 32 {
        if let Some(strip_uvs) = try_isometric_strip_unfold(disk, &frames) {
            return finalize_chart_metrics(disk, strip_uvs, &frames, total_3d_area);
        }
    }

    // Step 1: Jacobi-PCG Tutte convex-boundary warm-start (guaranteed flip-free disk embedding).
    let mut uvs = tutte_initialize_pcg(disk);

    // Ensure positive global 2D orientation.
    let total_signed: f64 = disk
        .local_faces
        .iter()
        .zip(frames.iter())
        .filter(|(_, frame)| frame.area_3d > 1e-12)
        .map(|(face, _)| signed_uv_area(&uvs, *face))
        .sum();
    if total_signed < 0.0 {
        for uv in &mut uvs {
            uv[1] = -uv[1];
        }
    }

    // Normalize Tutte scale to match 3D area before running Symmetric Dirichlet SLIM.
    let init_2d_area: f64 = disk
        .local_faces
        .iter()
        .zip(frames.iter())
        .filter(|(_, frame)| frame.area_3d > 1e-12)
        .map(|(face, _)| signed_uv_area(&uvs, *face).abs())
        .sum();
    if init_2d_area > 1e-14 && total_3d_area > 1e-14 {
        let scale = (total_3d_area / init_2d_area).sqrt();
        for uv in &mut uvs {
            uv[0] *= scale;
            uv[1] *= scale;
        }
    }

    // Step 2: Free-boundary SLIM (Rabinovich et al. 2017) with 2x2 Block-Jacobi PCG
    // and exact quadratic flip-free step-cap line search.
    let has_initial_flips = disk
        .local_faces
        .iter()
        .zip(frames.iter())
        .any(|(face, frame)| frame.area_3d > 1e-12 && signed_uv_area(&uvs, *face) <= 0.0);

    if !has_initial_flips && total_3d_area > 1e-12 {
        slim_optimize(disk, &frames, total_3d_area, &mut uvs, guard_boundary);
    }

    finalize_chart_metrics(disk, uvs, &frames, total_3d_area)
}

const NO_SLOT: usize = usize::MAX;
/// SLIM iterations every chart gets.
const SLIM_BASE_ITERS: usize = 14;
/// Hard cap on SLIM iterations for charts that start far from isometric.
const SLIM_MAX_ITERS: usize = 60;
/// Area-weighted mean symmetric Dirichlet above which SLIM keeps iterating past the base count.
const SLIM_EXTEND_ENERGY: f64 = 2.6;
/// Past the base count, SLIM stops once an iteration gains less than this fraction of energy.
const SLIM_EXTEND_MIN_GAIN: f64 = 0.004;

struct SlimPcgScratch {
    inv_diag: Vec<[[f64; 2]; 2]>,
    matrix_vec: Vec<[f64; 2]>,
    residual: Vec<[f64; 2]>,
    precond_vec: Vec<[f64; 2]>,
    direction_vec: Vec<[f64; 2]>,
    matrix_dir_vec: Vec<[f64; 2]>,
    solution: Vec<[f64; 2]>,
}

impl SlimPcgScratch {
    fn new(vert_count: usize) -> Self {
        Self {
            inv_diag: vec![[[0.0, 0.0], [0.0, 0.0]]; vert_count],
            matrix_vec: vec![[0.0, 0.0]; vert_count],
            residual: vec![[0.0, 0.0]; vert_count],
            precond_vec: vec![[0.0, 0.0]; vert_count],
            direction_vec: vec![[0.0, 0.0]; vert_count],
            matrix_dir_vec: vec![[0.0, 0.0]; vert_count],
            solution: vec![[0.0, 0.0]; vert_count],
        }
    }
}

fn slim_optimize(
    disk: &ChartDisk,
    frames: &[TriFrame],
    total_3d_area: f64,
    uvs: &mut Vec<[f64; 2]>,
    guard_boundary: bool,
) {
    slim_optimize_iters(disk, frames, total_3d_area, uvs, guard_boundary, SLIM_BASE_ITERS)
}

/// SLIM with an explicit minimum iteration count (`base_iters`; warm starts need fewer).
fn slim_optimize_iters(
    disk: &ChartDisk,
    frames: &[TriFrame],
    total_3d_area: f64,
    uvs: &mut Vec<[f64; 2]>,
    guard_boundary: bool,
    base_iters: usize,
) {
    let vert_count = disk.local_positions.len();
    let valid_faces: Vec<usize> = (0..disk.local_faces.len())
        .filter(|&face_index| frames[face_index].area_3d > 1e-12)
        .collect();
    if valid_faces.is_empty() || vert_count < 3 {
        return;
    }

    let avg_area = total_3d_area / valid_faces.len() as f64;
    let reg = 1e-7 * avg_area;

    // Pre-build flat CSR off-diagonal slots once across all SLIM iterations.
    let mut neighbor_sets: Vec<Vec<usize>> = vec![Vec::new(); vert_count];
    for &face_index in &valid_faces {
        let face = disk.local_faces[face_index];
        for corner_a in 0..3 {
            let vertex_a = face[corner_a];
            for corner_b in 0..3 {
                if corner_a == corner_b {
                    continue;
                }
                let vertex_b = face[corner_b];
                if vertex_a != 0 && vertex_b != 0 && !neighbor_sets[vertex_a].contains(&vertex_b) {
                    neighbor_sets[vertex_a].push(vertex_b);
                }
            }
        }
    }

    let mut row_offsets = Vec::with_capacity(vert_count + 1);
    let mut total_off_slots = 0usize;
    row_offsets.push(0usize);
    for neighbors in &mut neighbor_sets {
        neighbors.sort_unstable();
        total_off_slots += neighbors.len();
        row_offsets.push(total_off_slots);
    }
    let mut col_indices = Vec::with_capacity(total_off_slots);
    for neighbors in &neighbor_sets {
        col_indices.extend_from_slice(neighbors);
    }
    drop(neighbor_sets);

    // Where each off-diagonal block of a face lands in `off_blocks`, resolved once instead of
    // with a binary search per corner pair on every SLIM iteration.
    let mut face_off_slots: Vec<[[usize; 3]; 3]> = Vec::with_capacity(valid_faces.len());
    for &face_index in &valid_faces {
        let face = disk.local_faces[face_index];
        let mut slots = [[NO_SLOT; 3]; 3];
        for corner_first in 0..3 {
            let vert_first = face[corner_first];
            if vert_first == 0 {
                continue;
            }
            let row_start = row_offsets[vert_first];
            let row_cols = &col_indices[row_start..row_offsets[vert_first + 1]];
            for corner_second in 0..3 {
                let vert_second = face[corner_second];
                if vert_second == vert_first || vert_second == 0 {
                    continue;
                }
                if let Ok(slot) = row_cols.binary_search(&vert_second) {
                    slots[corner_first][corner_second] = row_start + slot;
                }
            }
        }
        face_off_slots.push(slots);
    }

    let mut diag_blocks = vec![[[0.0, 0.0], [0.0, 0.0]]; vert_count];
    let mut off_blocks = vec![[[0.0, 0.0], [0.0, 0.0]]; total_off_slots];
    let mut rhs = vec![[0.0, 0.0]; vert_count];
    let mut delta = vec![[0.0, 0.0]; vert_count];
    let mut candidate = vec![[0.0, 0.0]; vert_count];
    let mut scratch = SlimPcgScratch::new(vert_count);

    let mut current_energy = total_sd_energy(uvs, &disk.local_faces, frames, &valid_faces);

    // 14 iterations settle a well-initialized chart; a chart that is still far from isometric
    // (strongly curved disks whose Tutte start is crushed) keeps going while it improves.
    let mut slim_iter = 0usize;
    while slim_iter < SLIM_MAX_ITERS {
        if slim_iter >= base_iters && current_energy / total_3d_area < SLIM_EXTEND_ENERGY {
            break;
        }
        slim_iter += 1;
        diag_blocks.fill([[reg, 0.0], [0.0, reg]]);
        diag_blocks[0] = [[1.0, 0.0], [0.0, 1.0]];
        off_blocks.fill([[0.0, 0.0], [0.0, 0.0]]);
        rhs[0] = uvs[0];

        // Proximal term pulls slightly toward previous solution for strict SPD conditioning.
        for vert_i in 1..vert_count {
            rhs[vert_i][0] = reg * uvs[vert_i][0];
            rhs[vert_i][1] = reg * uvs[vert_i][1];
        }

        for (&face_index, off_slots) in valid_faces.iter().zip(face_off_slots.iter()) {
            let face = disk.local_faces[face_index];
            let frame = &frames[face_index];
            let jac = compute_jacobian(uvs, &face, frame);
            let (rot, weight_mat) = slim_local_step(jac);
            let area = frame.area_3d;

            for corner_first in 0..3 {
                let vert_first = face[corner_first];
                if vert_first == 0 {
                    continue;
                }
                let grad_first = frame.grad[corner_first];
                let rot_grad = [
                    rot[0][0] * grad_first[0] + rot[0][1] * grad_first[1],
                    rot[1][0] * grad_first[0] + rot[1][1] * grad_first[1],
                ];
                rhs[vert_first][0] +=
                    area * (weight_mat[0][0] * rot_grad[0] + weight_mat[0][1] * rot_grad[1]);
                rhs[vert_first][1] +=
                    area * (weight_mat[0][1] * rot_grad[0] + weight_mat[1][1] * rot_grad[1]);

                for corner_second in 0..3 {
                    let vert_second = face[corner_second];
                    let grad_second = frame.grad[corner_second];
                    let coeff =
                        area * (grad_first[0] * grad_second[0] + grad_first[1] * grad_second[1]);
                    let block = [
                        [coeff * weight_mat[0][0], coeff * weight_mat[0][1]],
                        [coeff * weight_mat[0][1], coeff * weight_mat[1][1]],
                    ];
                    if vert_second == vert_first {
                        diag_blocks[vert_first][0][0] += block[0][0];
                        diag_blocks[vert_first][0][1] += block[0][1];
                        diag_blocks[vert_first][1][0] += block[1][0];
                        diag_blocks[vert_first][1][1] += block[1][1];
                    } else if vert_second == 0 {
                        // Pin vertex 0 cleanly into RHS while preserving SPD symmetry.
                        rhs[vert_first][0] -= block[0][0] * uvs[0][0] + block[0][1] * uvs[0][1];
                        rhs[vert_first][1] -= block[1][0] * uvs[0][0] + block[1][1] * uvs[0][1];
                    } else if off_slots[corner_first][corner_second] != NO_SLOT {
                        let off_slot = &mut off_blocks[off_slots[corner_first][corner_second]];
                        off_slot[0][0] += block[0][0];
                        off_slot[0][1] += block[0][1];
                        off_slot[1][0] += block[1][0];
                        off_slot[1][1] += block[1][1];
                    }
                }
            }
        }

        solve_block_jacobi_pcg_csr(
            &diag_blocks,
            &row_offsets,
            &col_indices,
            &off_blocks,
            &rhs,
            uvs,
            pcg_cap(),
            1e-6,
            &mut scratch,
        );

        let mut step_norm_sq = 0.0f64;
        for vert_i in 0..vert_count {
            let step_x = scratch.solution[vert_i][0] - uvs[vert_i][0];
            let step_y = scratch.solution[vert_i][1] - uvs[vert_i][1];
            delta[vert_i] = [step_x, step_y];
            step_norm_sq += step_x * step_x + step_y * step_y;
        }
        if step_norm_sq <= 1e-16 * total_3d_area {
            break;
        }

        // Exact quadratic flip-free step cap across all valid triangles.
        let max_alpha = max_flip_free_step(uvs, &delta, &disk.local_faces, frames, &valid_faces);
        let mut alpha = (0.85 * max_alpha).min(1.0);
        let mut improved = false;

        let max_backtrack = if guard_boundary { 18 } else { 14 };
        let min_alpha = if guard_boundary { 1e-6 } else { 1e-5 };
        for _bt in 0..max_backtrack {
            if alpha < min_alpha {
                break;
            }
            for vert_i in 0..vert_count {
                candidate[vert_i] = [
                    uvs[vert_i][0] + alpha * delta[vert_i][0],
                    uvs[vert_i][1] + alpha * delta[vert_i][1],
                ];
            }

            let any_flip = valid_faces
                .iter()
                .any(|&face_index| signed_uv_area(&candidate, disk.local_faces[face_index]) <= 1e-15);
            let boundary_hit = guard_boundary && boundary_self_intersects(&candidate, &disk.boundary_loop);
            if !any_flip && !boundary_hit {
                let cand_energy = total_sd_energy(&candidate, &disk.local_faces, frames, &valid_faces);
                if cand_energy < current_energy {
                    uvs.copy_from_slice(&candidate);
                    let rel_gain = (current_energy - cand_energy) / current_energy.max(1.0);
                    current_energy = cand_energy;
                    improved = true;
                    if rel_gain < 1e-5 || (slim_iter > base_iters && rel_gain < SLIM_EXTEND_MIN_GAIN) {
                        return;
                    }
                    break;
                }
            }
            alpha *= 0.5;
        }

        if !improved {
            break;
        }
    }
}

#[inline]
fn slim_local_step(jac: [[f64; 2]; 2]) -> ([[f64; 2]; 2], [[f64; 2]; 2]) {
    // 1. Polar decomposition J = R * S with det(R) = +1
    let r = closest_rotation_2x2(jac);
    // 2. Symmetric factor S = R^T * J
    let s00 = r[0][0] * jac[0][0] + r[1][0] * jac[1][0];
    let s01_raw = r[0][0] * jac[0][1] + r[1][0] * jac[1][1];
    let s10_raw = r[0][1] * jac[0][0] + r[1][1] * jac[1][0];
    let s11 = r[0][1] * jac[0][1] + r[1][1] * jac[1][1];
    let s01 = 0.5 * (s01_raw + s10_raw);

    // 3. Eigendecompose 2x2 symmetric S = V * diag(sigma1, sigma2) * V^T
    let phi = 0.5 * (2.0 * s01).atan2(s00 - s11);
    let cos_p = phi.cos();
    let sin_p = phi.sin();
    let v_mat = [[cos_p, -sin_p], [sin_p, cos_p]];

    // U = R * V
    let u_mat = [
        [
            r[0][0] * v_mat[0][0] + r[0][1] * v_mat[1][0],
            r[0][0] * v_mat[0][1] + r[0][1] * v_mat[1][1],
        ],
        [
            r[1][0] * v_mat[0][0] + r[1][1] * v_mat[1][0],
            r[1][0] * v_mat[0][1] + r[1][1] * v_mat[1][1],
        ],
    ];

    let trace = s00 + s11;
    let diff = s00 - s11;
    let rad = (diff * diff + 4.0 * s01 * s01).sqrt();
    let sigma1 = (0.5 * (trace + rad)).clamp(1e-4, 1e4);
    let sigma2 = (0.5 * (trace - rad)).clamp(1e-4, 1e4);

    // Singularity-free SLIM squared weights: w_i^2 = (s^3 + s^2 + s + 1) / (2 * s^3)
    let w1_sq = ((sigma1 * sigma1 * sigma1 + sigma1 * sigma1 + sigma1 + 1.0)
        / (2.0 * sigma1 * sigma1 * sigma1))
        .min(1e5);
    let w2_sq = ((sigma2 * sigma2 * sigma2 + sigma2 * sigma2 + sigma2 + 1.0)
        / (2.0 * sigma2 * sigma2 * sigma2))
        .min(1e5);

    // M = U * diag(w1_sq, w2_sq) * U^T
    let m00 = w1_sq * u_mat[0][0] * u_mat[0][0] + w2_sq * u_mat[0][1] * u_mat[0][1];
    let m01 = w1_sq * u_mat[0][0] * u_mat[1][0] + w2_sq * u_mat[0][1] * u_mat[1][1];
    let m11 = w1_sq * u_mat[1][0] * u_mat[1][0] + w2_sq * u_mat[1][1] * u_mat[1][1];

    (r, [[m00, m01], [m01, m11]])
}

/// Most PCG iterations per SLIM global step.
const PCG_MAX_ITERS: usize = 100;
/// Inexact-Newton forcing term: a SLIM global step only needs a descent direction for the
/// line search, so PCG stops once the residual fell to this fraction of its starting value.
const PCG_FORCING: f64 = 0.03;

fn pcg_cap() -> usize {
    PCG_MAX_ITERS
}
fn pcg_eta() -> f64 {
    PCG_FORCING
}
fn solve_block_jacobi_pcg_csr(
    diag_blocks: &[[[f64; 2]; 2]],
    row_offsets: &[usize],
    col_indices: &[usize],
    off_blocks: &[[[f64; 2]; 2]],
    rhs: &[[f64; 2]],
    init: &[[f64; 2]],
    max_iters: usize,
    tol: f64,
    scratch: &mut SlimPcgScratch,
) {
    let vert_count = diag_blocks.len();
    scratch.solution.copy_from_slice(init);

    // Inverse 2x2 diagonal blocks as Jacobi preconditioner.
    for row in 0..vert_count {
        let block = diag_blocks[row];
        let det = block[0][0] * block[1][1] - block[0][1] * block[1][0];
        scratch.inv_diag[row] = if det.abs() <= 1e-18 {
            [[1.0, 0.0], [0.0, 1.0]]
        } else {
            let inv_det = 1.0 / det;
            [
                [block[1][1] * inv_det, -block[0][1] * inv_det],
                [-block[1][0] * inv_det, block[0][0] * inv_det],
            ]
        };
    }

    // Writes `matrix * vec_in` to `vec_out` and returns `vec_in . vec_out`. Every sum keeps the
    // row order of the separate loops it replaced, so results stay bit-identical.
    let mat_vec = |vec_in: &[[f64; 2]], vec_out: &mut [[f64; 2]]| -> f64 {
        let mut dot = 0.0f64;
        let rows = vec_out.iter_mut().zip(diag_blocks).zip(vec_in).zip(row_offsets.windows(2));
        for (((out, diag_block), own), row_range) in rows {
            let mut acc_x = diag_block[0][0] * own[0] + diag_block[0][1] * own[1];
            let mut acc_y = diag_block[1][0] * own[0] + diag_block[1][1] * own[1];
            let row_cols = &col_indices[row_range[0]..row_range[1]];
            let row_blocks = &off_blocks[row_range[0]..row_range[1]];
            for (&col, off) in row_cols.iter().zip(row_blocks) {
                let other = vec_in[col];
                acc_x += off[0][0] * other[0] + off[0][1] * other[1];
                acc_y += off[1][0] * other[0] + off[1][1] * other[1];
            }
            *out = [acc_x, acc_y];
            dot += own[0] * acc_x + own[1] * acc_y;
        }
        dot
    };

    mat_vec(&scratch.solution, &mut scratch.matrix_vec);

    let mut rhs_norm_sq = 0.0f64;
    let mut rz_old = 0.0f64;
    let mut res_norm_sq = 0.0f64;
    for row in 0..vert_count {
        let res_x = rhs[row][0] - scratch.matrix_vec[row][0];
        let res_y = rhs[row][1] - scratch.matrix_vec[row][1];
        scratch.residual[row] = [res_x, res_y];
        res_norm_sq += res_x * res_x + res_y * res_y;
        rhs_norm_sq += rhs[row][0] * rhs[row][0] + rhs[row][1] * rhs[row][1];
        let inv = scratch.inv_diag[row];
        let pre_x = inv[0][0] * res_x + inv[0][1] * res_y;
        let pre_y = inv[1][0] * res_x + inv[1][1] * res_y;
        scratch.precond_vec[row] = [pre_x, pre_y];
        scratch.direction_vec[row] = [pre_x, pre_y];
        rz_old += res_x * pre_x + res_y * pre_y;
    }

    let eta = pcg_eta();
    let stop_sq = (tol * tol * rhs_norm_sq.max(1e-16)).max(eta * eta * res_norm_sq);

    for _iter in 0..max_iters {
        if res_norm_sq <= stop_sq || !rz_old.is_finite() || rz_old.abs() <= 1e-30 {
            break;
        }
        let dir_ap = mat_vec(&scratch.direction_vec, &mut scratch.matrix_dir_vec);
        if dir_ap <= 1e-30 || !dir_ap.is_finite() {
            break;
        }
        let alpha = rz_old / dir_ap;
        let mut rz_new = 0.0f64;
        res_norm_sq = 0.0;
        for row in 0..vert_count {
            scratch.solution[row][0] += alpha * scratch.direction_vec[row][0];
            scratch.solution[row][1] += alpha * scratch.direction_vec[row][1];
            let res_x = scratch.residual[row][0] - alpha * scratch.matrix_dir_vec[row][0];
            let res_y = scratch.residual[row][1] - alpha * scratch.matrix_dir_vec[row][1];
            scratch.residual[row] = [res_x, res_y];
            res_norm_sq += res_x * res_x + res_y * res_y;
            let inv = scratch.inv_diag[row];
            let pre_x = inv[0][0] * res_x + inv[0][1] * res_y;
            let pre_y = inv[1][0] * res_x + inv[1][1] * res_y;
            scratch.precond_vec[row] = [pre_x, pre_y];
            rz_new += res_x * pre_x + res_y * pre_y;
        }
        if !rz_new.is_finite() {
            break;
        }
        let beta = rz_new / rz_old;
        for row in 0..vert_count {
            scratch.direction_vec[row][0] =
                scratch.precond_vec[row][0] + beta * scratch.direction_vec[row][0];
            scratch.direction_vec[row][1] =
                scratch.precond_vec[row][1] + beta * scratch.direction_vec[row][1];
        }
        rz_old = rz_new;
    }
}

fn max_flip_free_step(
    uvs: &[[f64; 2]],
    delta: &[[f64; 2]],
    faces: &[[usize; 3]],
    frames: &[TriFrame],
    valid_faces: &[usize],
) -> f64 {
    let mut min_root = 1.0f64;
    for &fi in valid_faces {
        let face = faces[fi];
        let jac = compute_jacobian(uvs, &face, &frames[fi]);
        let d_jac = compute_jacobian(delta, &face, &frames[fi]);
        let c_coeff = jac[0][0] * jac[1][1] - jac[0][1] * jac[1][0];
        if c_coeff <= 0.0 {
            continue;
        }
        let b_coeff = jac[0][0] * d_jac[1][1] + d_jac[0][0] * jac[1][1]
            - jac[0][1] * d_jac[1][0]
            - d_jac[0][1] * jac[1][0];
        let a_coeff = d_jac[0][0] * d_jac[1][1] - d_jac[0][1] * d_jac[1][0];

        if a_coeff.abs() < 1e-15 {
            if b_coeff < -1e-15 {
                let root = -c_coeff / b_coeff;
                if root > 0.0 {
                    min_root = min_root.min(root);
                }
            }
        } else {
            let disc = b_coeff * b_coeff - 4.0 * a_coeff * c_coeff;
            if disc >= 0.0 {
                let sqrt_d = disc.sqrt();
                let r1 = (-b_coeff - sqrt_d) / (2.0 * a_coeff);
                let r2 = (-b_coeff + sqrt_d) / (2.0 * a_coeff);
                if r1 > 0.0 {
                    min_root = min_root.min(r1);
                }
                if r2 > 0.0 {
                    min_root = min_root.min(r2);
                }
            }
        }
    }
    min_root.max(1e-6)
}

fn total_sd_energy(
    uvs: &[[f64; 2]],
    faces: &[[usize; 3]],
    frames: &[TriFrame],
    valid_faces: &[usize],
) -> f64 {
    let mut sum = 0.0f64;
    for &fi in valid_faces {
        let (_, sd) = triangle_svd_and_sd(uvs, &faces[fi], &frames[fi]);
        sum += frames[fi].area_3d * sd;
    }
    sum
}

fn tutte_initialize_pcg(disk: &ChartDisk) -> Vec<[f64; 2]> {
    let vert_count = disk.local_positions.len();
    let mut uvs = vec![[0.0, 0.0]; vert_count];
    let boundary = &disk.boundary_loop;
    let bnd_len = boundary.len();
    if bnd_len < 3 {
        return uvs;
    }

    let mut is_boundary = vec![false; vert_count];
    let mut arc_lengths = Vec::with_capacity(bnd_len);
    let mut total_perim = 0.0f64;
    for i in 0..bnd_len {
        let va = boundary[i];
        let vb = boundary[(i + 1) % bnd_len];
        is_boundary[va] = true;
        arc_lengths.push(total_perim);
        let seg_len = norm_sq3(sub3(disk.local_positions[vb], disk.local_positions[va]))
            .sqrt()
            .max(1e-6);
        total_perim += seg_len;
    }
    let radius = (total_perim / (2.0 * std::f64::consts::PI)).max(1e-3);
    for (i, &vert) in boundary.iter().enumerate() {
        let theta = 2.0 * std::f64::consts::PI * (arc_lengths[i] / total_perim.max(1e-8));
        uvs[vert] = [radius * theta.cos(), radius * theta.sin()];
    }

    let mut adj: Vec<Vec<(usize, f64)>> = vec![Vec::new(); vert_count];
    let mut seen_edges: HashSet<(usize, usize)> = HashSet::default();
    for face in &disk.local_faces {
        for corner in 0..3 {
            let va = face[corner];
            let vb = face[(corner + 1) % 3];
            let key = if va <= vb { (va, vb) } else { (vb, va) };
            if seen_edges.insert(key) {
                let edge_len = norm_sq3(sub3(disk.local_positions[vb], disk.local_positions[va]))
                    .sqrt()
                    .max(1e-5);
                let weight = 1.0 / edge_len;
                adj[va].push((vb, weight));
                adj[vb].push((va, weight));
            }
        }
    }

    let mut interior_index = vec![usize::MAX; vert_count];
    let mut interior_verts = Vec::new();
    for vert in 0..vert_count {
        if !is_boundary[vert] && !adj[vert].is_empty() {
            interior_index[vert] = interior_verts.len();
            interior_verts.push(vert);
        }
    }

    let int_count = interior_verts.len();
    if int_count > 0 {
        let mut diag = vec![0.0f64; int_count];
        let mut int_neighbors: Vec<Vec<(usize, f64)>> = vec![Vec::new(); int_count];
        let mut rhs_x = vec![0.0f64; int_count];
        let mut rhs_y = vec![0.0f64; int_count];

        for (row, &vert) in interior_verts.iter().enumerate() {
            let mut sum_w = 0.0f64;
            for &(nbr, w) in &adj[vert] {
                sum_w += w;
                let nbr_row = interior_index[nbr];
                if nbr_row != usize::MAX {
                    int_neighbors[row].push((nbr_row, w));
                } else {
                    rhs_x[row] += w * uvs[nbr][0];
                    rhs_y[row] += w * uvs[nbr][1];
                }
            }
            diag[row] = sum_w.max(1e-12);
        }

        let sol_x = solve_scalar_jacobi_pcg(&diag, &int_neighbors, &rhs_x, 400, 1e-9);
        let sol_y = solve_scalar_jacobi_pcg(&diag, &int_neighbors, &rhs_y, 400, 1e-9);

        for (row, &vert) in interior_verts.iter().enumerate() {
            uvs[vert] = [sol_x[row], sol_y[row]];
        }

        // 5 pure convex Gauss-Seidel passes after PCG to guarantee exact interior inclusion.
        for _gs in 0..5 {
            for &vert in &interior_verts {
                let mut sum_w = 0.0f64;
                let mut acc_x = 0.0f64;
                let mut acc_y = 0.0f64;
                for &(nbr, w) in &adj[vert] {
                    acc_x += w * uvs[nbr][0];
                    acc_y += w * uvs[nbr][1];
                    sum_w += w;
                }
                if sum_w > 1e-12 {
                    uvs[vert] = [acc_x / sum_w, acc_y / sum_w];
                }
            }
        }
    }

    uvs
}

fn solve_scalar_jacobi_pcg(
    diag: &[f64],
    neighbors: &[Vec<(usize, f64)>],
    rhs: &[f64],
    max_iters: usize,
    tol: f64,
) -> Vec<f64> {
    let size = diag.len();
    let mut solution = vec![0.0f64; size];
    let mut residual = rhs.to_vec();
    let mut z_vec: Vec<f64> = residual
        .iter()
        .zip(diag.iter())
        .map(|(&r, &d)| r / d)
        .collect();
    let mut p_vec = z_vec.clone();
    let mut rz_old: f64 = residual.iter().zip(z_vec.iter()).map(|(&r, &z)| r * z).sum();
    let rhs_norm_sq: f64 = rhs.iter().map(|&b| b * b).sum();
    let stop_sq = tol * tol * rhs_norm_sq.max(1e-16);
    let mut ap = vec![0.0f64; size];

    for _iter in 0..max_iters {
        let res_sq: f64 = residual.iter().map(|&r| r * r).sum();
        if res_sq <= stop_sq || !rz_old.is_finite() || rz_old <= 1e-30 {
            break;
        }
        for i in 0..size {
            let mut row_acc = diag[i] * p_vec[i];
            for &(nbr, w) in &neighbors[i] {
                row_acc -= w * p_vec[nbr];
            }
            ap[i] = row_acc;
        }
        let p_ap: f64 = p_vec.iter().zip(ap.iter()).map(|(&p_val, &ap_val)| p_val * ap_val).sum();
        if p_ap <= 1e-30 || !p_ap.is_finite() {
            break;
        }
        let alpha = rz_old / p_ap;
        for i in 0..size {
            solution[i] += alpha * p_vec[i];
            residual[i] -= alpha * ap[i];
            z_vec[i] = residual[i] / diag[i];
        }
        let rz_new: f64 = residual.iter().zip(z_vec.iter()).map(|(&r, &z)| r * z).sum();
        if !rz_new.is_finite() {
            break;
        }
        let beta = rz_new / rz_old;
        for i in 0..size {
            p_vec[i] = z_vec[i] + beta * p_vec[i];
        }
        rz_old = rz_new;
    }
    solution
}

fn boundary_self_intersects(uvs: &[[f64; 2]], boundary_loop: &[usize]) -> bool {
    let count = boundary_loop.len();
    if count < 4 {
        return false;
    }
    let mut segments = Vec::with_capacity(count);
    for segment_index in 0..count {
        let vert_a = boundary_loop[segment_index];
        let vert_b = boundary_loop[(segment_index + 1) % count];
        let point_a = uvs[vert_a];
        let point_b = uvs[vert_b];
        let min_xy = [point_a[0].min(point_b[0]), point_a[1].min(point_b[1])];
        let max_xy = [point_a[0].max(point_b[0]), point_a[1].max(point_b[1])];
        segments.push((point_a, point_b, min_xy, max_xy, vert_a, vert_b));
    }

    segments.sort_unstable_by(|left, right| left.2[0].total_cmp(&right.2[0]));

    for first in 0..count {
        let (seg_a1, seg_a2, min_a, max_a, vert_a1, vert_a2) = segments[first];
        for second in (first + 1)..count {
            let (seg_b1, seg_b2, min_b, max_b, vert_b1, vert_b2) = segments[second];
            if min_b[0] > max_a[0] {
                break;
            }
            if vert_a1 == vert_b1
                || vert_a1 == vert_b2
                || vert_a2 == vert_b1
                || vert_a2 == vert_b2
            {
                continue;
            }
            if max_a[1] < min_b[1] || max_b[1] < min_a[1] {
                continue;
            }
            if segments_intersect_2d(seg_a1, seg_a2, seg_b1, seg_b2) {
                return true;
            }
        }
    }
    false
}

#[inline]
fn orient2d(pt_a: [f64; 2], pt_b: [f64; 2], pt_c: [f64; 2]) -> f64 {
    (pt_b[0] - pt_a[0]) * (pt_c[1] - pt_a[1]) - (pt_b[1] - pt_a[1]) * (pt_c[0] - pt_a[0])
}

#[inline]
fn segments_intersect_2d(a1: [f64; 2], a2: [f64; 2], b1: [f64; 2], b2: [f64; 2]) -> bool {
    let len_a = ((a2[0] - a1[0]).powi(2) + (a2[1] - a1[1]).powi(2)).sqrt();
    let len_b = ((b2[0] - b1[0]).powi(2) + (b2[1] - b1[1]).powi(2)).sqrt();
    if len_a <= 1e-12 || len_b <= 1e-12 {
        return false;
    }
    let d1 = orient2d(b1, b2, a1);
    let d2 = orient2d(b1, b2, a2);
    let d3 = orient2d(a1, a2, b1);
    let d4 = orient2d(a1, a2, b2);
    let eps = 1e-9 * len_a * len_b;

    ((d1 > eps && d2 < -eps) || (d1 < -eps && d2 > eps))
        && ((d3 > eps && d4 < -eps) || (d3 < -eps && d4 > eps))
}

fn finalize_chart_metrics(
    disk: &ChartDisk,
    mut uvs: Vec<[f64; 2]>,
    frames: &[TriFrame],
    total_3d_area: f64,
) -> ParameterizedChart {
    let face_count = disk.local_faces.len();
    let final_2d_area: f64 = disk
        .local_faces
        .iter()
        .zip(frames.iter())
        .filter(|(_, frame)| frame.area_3d > 1e-12)
        .map(|(face, _)| signed_uv_area(&uvs, *face).abs())
        .sum();
    if final_2d_area > 1e-14 && total_3d_area > 1e-14 {
        let scale = (total_3d_area / final_2d_area).sqrt();
        for uv in &mut uvs {
            uv[0] *= scale;
            uv[1] *= scale;
        }
    }

    let mut sd_values = Vec::with_capacity(face_count);
    let mut weighted_sd = 0.0f64;
    let mut valid_weight = 0.0f64;
    for (fi, face) in disk.local_faces.iter().enumerate() {
        if frames[fi].area_3d <= 1e-12 {
            continue;
        }
        let (_, sd) = triangle_svd_and_sd(&uvs, face, &frames[fi]);
        let capped = sd.min(1e4);
        sd_values.push(capped);
        weighted_sd += capped * frames[fi].area_3d;
        valid_weight += frames[fi].area_3d;
    }

    let sym_dirichlet_mean = if valid_weight > 1e-12 {
        weighted_sd / valid_weight
    } else {
        2.0
    };
    sd_values.sort_by(|a_val, b_val| a_val.partial_cmp(b_val).unwrap());
    let sym_dirichlet_p95 = if sd_values.is_empty() {
        2.0
    } else {
        let p95_index = ((sd_values.len() - 1) as f64 * 0.95).round() as usize;
        sd_values[p95_index.min(sd_values.len() - 1)]
    };

    let has_flipped = disk
        .local_faces
        .iter()
        .zip(frames.iter())
        .any(|(face, frame)| frame.area_3d > 1e-12 && signed_uv_area(&uvs, *face) <= 1e-10);
    let has_defects = has_flipped || boundary_self_intersects(&uvs, &disk.boundary_loop);
    let td_spread = chart_td_spread(&uvs, &disk.local_faces, frames);

    ParameterizedChart {
        disk: disk.clone(),
        uvs,
        sym_dirichlet_mean,
        sym_dirichlet_p95,
        area_3d: total_3d_area,
        has_defects,
        td_spread,
        slits: 0,
    }
}

/// Area-weighted p95 / p05 of `sqrt(area_2d / area_3d)` over the chart's faces.
fn chart_td_spread(uvs: &[[f64; 2]], faces: &[[usize; 3]], frames: &[TriFrame]) -> f64 {
    let mut td: Vec<(f64, f64)> = faces
        .iter()
        .zip(frames.iter())
        .filter(|(_, frame)| frame.area_3d > 1e-12)
        .map(|(face, frame)| {
            ((signed_uv_area(uvs, *face).abs().max(1e-300) / frame.area_3d).sqrt(), frame.area_3d)
        })
        .collect();
    if td.len() < 2 {
        return 1.0;
    }
    td.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    let total: f64 = td.iter().map(|x| x.1).sum::<f64>().max(1e-300);
    let (mut p05, mut p95) = (None, None);
    let mut acc = 0.0f64;
    for &(value, weight) in &td {
        acc += weight / total;
        if p05.is_none() && acc >= 0.05 {
            p05 = Some(value);
        }
        if p95.is_none() && acc >= 0.95 {
            p95 = Some(value);
            break;
        }
    }
    let last = td[td.len() - 1].0;
    p95.unwrap_or(last) / p05.unwrap_or(last).max(1e-300)
}

fn try_isometric_strip_unfold(disk: &ChartDisk, frames: &[TriFrame]) -> Option<Vec<[f64; 2]>> {
    let vert_count = disk.local_positions.len();
    let face_count = disk.local_faces.len();
    if face_count < 2 {
        return None;
    }

    let mut edge_faces: HashMap<(usize, usize), Vec<usize>> = HashMap::default();
    for (fi, face) in disk.local_faces.iter().enumerate() {
        for corner in 0..3 {
            let va = face[corner];
            let vb = face[(corner + 1) % 3];
            let key = if va <= vb { (va, vb) } else { (vb, va) };
            edge_faces.entry(key).or_default().push(fi);
        }
    }

    let mut uvs = vec![[0.0, 0.0]; vert_count];
    let mut placed_vert = vec![false; vert_count];
    let mut placed_face = vec![false; face_count];

    let seed = 0usize;
    let f0 = disk.local_faces[seed];
    let flat0 = flatten_triangle_2d(
        disk.local_positions[f0[0]],
        disk.local_positions[f0[1]],
        disk.local_positions[f0[2]],
    );
    uvs[f0[0]] = flat0[0];
    uvs[f0[1]] = flat0[1];
    uvs[f0[2]] = flat0[2];
    placed_vert[f0[0]] = true;
    placed_vert[f0[1]] = true;
    placed_vert[f0[2]] = true;
    placed_face[seed] = true;

    let mut queue = VecDeque::new();
    queue.push_back(seed);

    while let Some(cur_f) = queue.pop_front() {
        let face = disk.local_faces[cur_f];
        for corner in 0..3 {
            let va = face[corner];
            let vb = face[(corner + 1) % 3];
            let key = if va <= vb { (va, vb) } else { (vb, va) };
            let Some(inc) = edge_faces.get(&key) else {
                continue;
            };
            for &nxt_f in inc {
                if placed_face[nxt_f] {
                    continue;
                }
                let nface = disk.local_faces[nxt_f];
                let mut vc_opt = None;
                for &v in &nface {
                    if v != va && v != vb {
                        vc_opt = Some(v);
                        break;
                    }
                }
                let Some(vc) = vc_opt else {
                    continue;
                };
                if placed_vert[vc] {
                    return None;
                }
                let p_a = disk.local_positions[va];
                let p_b = disk.local_positions[vb];
                let p_c = disk.local_positions[vc];
                let edge_vec = sub3(p_b, p_a);
                let edge_len = norm_sq3(edge_vec).sqrt();
                if edge_len <= 1e-12 {
                    return None;
                }
                let ac_vec = sub3(p_c, p_a);
                let proj = dot3(ac_vec, edge_vec) / edge_len;
                let perp_sq = (norm_sq3(ac_vec) - proj * proj).max(0.0);
                let perp = perp_sq.sqrt();

                let ua = uvs[va];
                let ub = uvs[vb];
                let u_edge = [ub[0] - ua[0], ub[1] - ua[1]];
                let u_len = (u_edge[0] * u_edge[0] + u_edge[1] * u_edge[1]).sqrt();
                if u_len <= 1e-12 {
                    return None;
                }
                let ux = [u_edge[0] / u_len, u_edge[1] / u_len];
                let uy = [-ux[1], ux[0]];

                let mut sign = 1.0f64;
                for k in 0..3 {
                    if nface[k] == va && nface[(k + 1) % 3] == vb {
                        sign = 1.0;
                        break;
                    }
                    if nface[k] == vb && nface[(k + 1) % 3] == va {
                        sign = -1.0;
                        break;
                    }
                }
                uvs[vc] = [
                    ua[0] + ux[0] * proj + uy[0] * (perp * sign),
                    ua[1] + ux[1] * proj + uy[1] * (perp * sign),
                ];
                if frames[nxt_f].area_3d > 1e-12 && signed_uv_area(&uvs, nface) <= 1e-12 {
                    return None;
                }
                placed_vert[vc] = true;
                placed_face[nxt_f] = true;
                queue.push_back(nxt_f);
            }
        }
    }

    if !placed_face.iter().all(|&p_flag| p_flag) {
        return None;
    }

    for i in 0..face_count {
        for j in (i + 1)..face_count {
            let fa = disk.local_faces[i];
            let fb = disk.local_faces[j];
            if fa.iter().any(|va| fb.contains(va)) {
                continue;
            }
            if triangles_overlap_2d(
                [uvs[fa[0]], uvs[fa[1]], uvs[fa[2]]],
                [uvs[fb[0]], uvs[fb[1]], uvs[fb[2]]],
            ) {
                return None;
            }
        }
    }
    Some(uvs)
}

fn triangles_overlap_2d(tri_a: [[f64; 2]; 3], tri_b: [[f64; 2]; 3]) -> bool {
    let min_ax = tri_a[0][0].min(tri_a[1][0]).min(tri_a[2][0]);
    let max_ax = tri_a[0][0].max(tri_a[1][0]).max(tri_a[2][0]);
    let min_ay = tri_a[0][1].min(tri_a[1][1]).min(tri_a[2][1]);
    let max_ay = tri_a[0][1].max(tri_a[1][1]).max(tri_a[2][1]);
    let min_bx = tri_b[0][0].min(tri_b[1][0]).min(tri_b[2][0]);
    let max_bx = tri_b[0][0].max(tri_b[1][0]).max(tri_b[2][0]);
    let min_by = tri_b[0][1].min(tri_b[1][1]).min(tri_b[2][1]);
    let max_by = tri_b[0][1].max(tri_b[1][1]).max(tri_b[2][1]);
    if max_ax < min_bx || max_bx < min_ax || max_ay < min_by || max_by < min_ay {
        return false;
    }
    let cent_a = [
        (tri_a[0][0] + tri_a[1][0] + tri_a[2][0]) / 3.0,
        (tri_a[0][1] + tri_a[1][1] + tri_a[2][1]) / 3.0,
    ];
    let cent_b = [
        (tri_b[0][0] + tri_b[1][0] + tri_b[2][0]) / 3.0,
        (tri_b[0][1] + tri_b[1][1] + tri_b[2][1]) / 3.0,
    ];
    point_in_tri_2d(cent_a, tri_b)
        || point_in_tri_2d(cent_b, tri_a)
        || tri_a.iter().any(|&pt| point_in_tri_2d(pt, tri_b))
        || tri_b.iter().any(|&pt| point_in_tri_2d(pt, tri_a))
}

fn point_in_tri_2d(pt: [f64; 2], tri: [[f64; 2]; 3]) -> bool {
    let sign = |p1: [f64; 2], p2: [f64; 2], p3: [f64; 2]| -> f64 {
        (p1[0] - p3[0]) * (p2[1] - p3[1]) - (p2[0] - p3[0]) * (p1[1] - p3[1])
    };
    let d1 = sign(pt, tri[0], tri[1]);
    let d2 = sign(pt, tri[1], tri[2]);
    let d3 = sign(pt, tri[2], tri[0]);
    let has_neg = (d1 < 0.0) || (d2 < 0.0) || (d3 < 0.0);
    let has_pos = (d1 > 0.0) || (d2 > 0.0) || (d3 > 0.0);
    !(has_neg && has_pos)
}

fn flatten_triangle_2d(p0: [f64; 3], p1: [f64; 3], p2: [f64; 3]) -> [[f64; 2]; 3] {
    let e1 = sub3(p1, p0);
    let e2 = sub3(p2, p0);
    let l1 = norm_sq3(e1).sqrt();
    if l1 <= 1e-12 {
        return [[0.0, 0.0], [1e-6, 0.0], [0.0, 1e-6]];
    }
    let x_hat = [e1[0] / l1, e1[1] / l1, e1[2] / l1];
    let cross = cross3(e1, e2);
    let twice_area = norm_sq3(cross).sqrt();
    let x2 = dot3(e2, x_hat);
    let y2 = twice_area / l1;
    [[0.0, 0.0], [l1, 0.0], [x2, y2]]
}

pub(crate) fn build_tri_frames(positions: &[[f64; 3]], faces: &[[usize; 3]]) -> Vec<TriFrame> {
    faces
        .iter()
        .map(|face| {
            let p0 = positions[face[0]];
            let p1 = positions[face[1]];
            let p2 = positions[face[2]];
            let pts2 = flatten_triangle_2d(p0, p1, p2);
            let m00 = pts2[1][0];
            let m01 = pts2[2][0];
            let m11 = pts2[2][1];
            let det = m00 * m11;
            let area_3d = 0.5 * det.abs();
            if area_3d <= 1e-12 {
                TriFrame {
                    dm_inv: [[0.0, 0.0], [0.0, 0.0]],
                    area_3d: 0.0,
                    grad: [[0.0, 0.0]; 3],
                }
            } else {
                let dm_inv = [[1.0 / m00, -m01 / det], [0.0, 1.0 / m11]];
                let g1 = [dm_inv[0][0], dm_inv[0][1]];
                let g2 = [dm_inv[1][0], dm_inv[1][1]];
                let g0 = [-(g1[0] + g2[0]), -(g1[1] + g2[1])];
                TriFrame {
                    dm_inv,
                    area_3d,
                    grad: [g0, g1, g2],
                }
            }
        })
        .collect()
}

#[inline]
pub(crate) fn signed_uv_area(uvs: &[[f64; 2]], face: [usize; 3]) -> f64 {
    let q0 = uvs[face[0]];
    let q1 = uvs[face[1]];
    let q2 = uvs[face[2]];
    0.5 * ((q1[0] - q0[0]) * (q2[1] - q0[1]) - (q2[0] - q0[0]) * (q1[1] - q0[1]))
}

#[inline]
fn compute_jacobian(uvs: &[[f64; 2]], face: &[usize; 3], frame: &TriFrame) -> [[f64; 2]; 2] {
    let q0 = uvs[face[0]];
    let q1 = uvs[face[1]];
    let q2 = uvs[face[2]];
    let ds = [[q1[0] - q0[0], q2[0] - q0[0]], [q1[1] - q0[1], q2[1] - q0[1]]];
    [
        [
            ds[0][0] * frame.dm_inv[0][0] + ds[0][1] * frame.dm_inv[1][0],
            ds[0][0] * frame.dm_inv[0][1] + ds[0][1] * frame.dm_inv[1][1],
        ],
        [
            ds[1][0] * frame.dm_inv[0][0] + ds[1][1] * frame.dm_inv[1][0],
            ds[1][0] * frame.dm_inv[0][1] + ds[1][1] * frame.dm_inv[1][1],
        ],
    ]
}

#[inline]
fn closest_rotation_2x2(mat: [[f64; 2]; 2]) -> [[f64; 2]; 2] {
    let a00 = mat[0][0] + mat[1][1];
    let a10 = mat[1][0] - mat[0][1];
    let norm = (a00 * a00 + a10 * a10).sqrt();
    if norm <= 1e-12 {
        return [[1.0, 0.0], [0.0, 1.0]];
    }
    let cos_t = a00 / norm;
    let sin_t = a10 / norm;
    [[cos_t, -sin_t], [sin_t, cos_t]]
}

#[inline]
pub(crate) fn triangle_svd_and_sd(uvs: &[[f64; 2]], face: &[usize; 3], frame: &TriFrame) -> ([f64; 2], f64) {
    let jac = compute_jacobian(uvs, face, frame);
    let frob_sq =
        jac[0][0] * jac[0][0] + jac[0][1] * jac[0][1] + jac[1][0] * jac[1][0] + jac[1][1] * jac[1][1];
    let det = (jac[0][0] * jac[1][1] - jac[0][1] * jac[1][0]).abs().max(1e-10);
    let disc = (frob_sq * frob_sq - 4.0 * det * det).max(0.0).sqrt();
    let s1_sq = 0.5 * (frob_sq + disc);
    let s2_sq = (det * det / s1_sq.max(1e-14)).max(1e-12);
    let sd = 0.5 * (s1_sq + 1.0 / s1_sq.max(1e-12) + s2_sq + 1.0 / s2_sq.max(1e-12));
    ([s1_sq.sqrt(), s2_sq.sqrt()], sd)
}
