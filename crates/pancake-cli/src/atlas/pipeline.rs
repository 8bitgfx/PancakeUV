//! Orchestrates the full atlas pipeline and builds the strict receipt.

use std::time::Instant;

use rayon::prelude::*;
use serde_json::{json, Map, Value};

use pancake_core::{MeshInput, UnwrapConfig};

use super::hash::FxMap;
use super::io::{AtlasInput, AtlasMaps, AtlasOutput};
use super::orient::{orient_chart, OrientedChart};
use super::pack::{pack, place_point, PackItem, ROT_0, ROT_180, ROT_270, ROT_90};
use super::panels::{build_face_adjacency, compute_auto_panel_seams};
use super::raster::{border_3px_pct, raster_primary, stacked_spillover};
use super::stack::{build_comp_graph, find_instance_groups, CompGraph, StackLink};

struct Laps {
    last: Instant,
    ms: Map<String, Value>,
}

impl Laps {
    fn lap(&mut self, name: &str) -> f64 {
        let now = Instant::now();
        let dt = (now - self.last).as_secs_f64() * 1000.0;
        self.last = now;
        self.ms.insert(name.to_string(), json!(round(dt, 2)));
        dt
    }
}

fn round(x: f64, digits: i32) -> f64 {
    let k = 10f64.powi(digits);
    (x * k).round() / k
}

fn tri_area(vw: &[[f64; 3]], t: &[u32; 3]) -> f64 {
    let (p0, p1, p2) = (vw[t[0] as usize], vw[t[1] as usize], vw[t[2] as usize]);
    let e1 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
    let e2 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
    let c = [e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]];
    0.5 * (c[0] * c[0] + c[1] * c[1] + c[2] * c[2]).sqrt()
}

/// numpy-reference area-weighted p95/p05 texel-density ratio.
fn td_spread(faces: impl Iterator<Item = usize>, a2_abs: &[f64], area3: &[f64]) -> f64 {
    let mut td: Vec<(f64, f64)> = faces
        .filter(|&f| area3[f] > 1e-8)
        .map(|f| ((a2_abs[f].max(1e-16) / area3[f]).sqrt(), area3[f]))
        .collect();
    if td.is_empty() {
        return 1.0;
    }
    td.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    let total: f64 = td.iter().map(|x| x.1).sum::<f64>().max(1e-12);
    let mut cw = 0.0f64;
    let (mut p05, mut p95) = (None, None);
    for &(t, w) in &td {
        cw += w / total;
        if p05.is_none() && cw >= 0.05 {
            p05 = Some(t);
        }
        if p95.is_none() && cw >= 0.95 {
            p95 = Some(t);
        }
    }
    let p05 = p05.unwrap_or(td[td.len() - 1].0);
    let p95 = p95.unwrap_or(td[td.len() - 1].0);
    round(p95 / p05.max(1e-9), 3)
}

/// Whole-set area-weighted p95 / p05 texel density of PancakeUV charts (each scaled to its 3D area).
fn charts_td_spread(charts: &[pancake_core::parameterize::ParameterizedChart]) -> f64 {
    let mut a2 = Vec::new();
    let mut a3 = Vec::new();
    for chart in charts {
        for face in &chart.disk.local_faces {
            let p = [chart.disk.local_positions[face[0]], chart.disk.local_positions[face[1]], chart.disk.local_positions[face[2]]];
            let e1 = [p[1][0] - p[0][0], p[1][1] - p[0][1], p[1][2] - p[0][2]];
            let e2 = [p[2][0] - p[0][0], p[2][1] - p[0][1], p[2][2] - p[0][2]];
            let c = [e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]];
            a3.push(0.5 * (c[0] * c[0] + c[1] * c[1] + c[2] * c[2]).sqrt());
            let (q0, q1, q2) = (chart.uvs[face[0]], chart.uvs[face[1]], chart.uvs[face[2]]);
            a2.push((0.5 * ((q1[0] - q0[0]) * (q2[1] - q0[1]) - (q2[0] - q0[0]) * (q1[1] - q0[1]))).abs());
        }
    }
    td_spread(0..a2.len(), &a2, &a3)
}

/// The panel-free unwrap wins when it needs clearly fewer islands (at most `keep_ratio` of the
/// panel layout's), has no defects, and its texel density is no more uneven than the cap (or
/// than the panel layout's).
fn pelt_beats_panels(
    free: &[pancake_core::parameterize::ParameterizedChart],
    panels: &[pancake_core::parameterize::ParameterizedChart],
    keep_ratio: f64,
) -> bool {
    const PELT_TD_CAP: f64 = 1.72;
    if free.is_empty() || free.iter().any(|c| c.has_defects) {
        return false;
    }
    if free.len() as f64 > keep_ratio * panels.len() as f64 {
        return false;
    }
    let free_td = charts_td_spread(free);
    free_td <= PELT_TD_CAP.max(charts_td_spread(panels))
}

/// True when any ray from either side of a sampled face escapes the mesh.
fn chart_visible(faces: &[u32], vw: &[[f64; 3]], fw: &[[u32; 3]], fnrm: &[[f64; 3]], bvh: &pancake_core::bvh::TriangleBvh, dirs: &[[f64; 3]]) -> bool {
    let step = (faces.len() / 24).max(1);
    for &f in faces.iter().step_by(step) {
        let t = fw[f as usize];
        let c = [
            (vw[t[0] as usize][0] + vw[t[1] as usize][0] + vw[t[2] as usize][0]) / 3.0,
            (vw[t[0] as usize][1] + vw[t[1] as usize][1] + vw[t[2] as usize][1]) / 3.0,
            (vw[t[0] as usize][2] + vw[t[1] as usize][2] + vw[t[2] as usize][2]) / 3.0,
        ];
        let n0 = fnrm[f as usize];
        for sign in [1.0f64, -1.0] {
            let n = [n0[0] * sign, n0[1] * sign, n0[2] * sign];
            let refv = if n[0].abs() < 0.8 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
            let t1 = {
                let c1 = [n[1] * refv[2] - n[2] * refv[1], n[2] * refv[0] - n[0] * refv[2], n[0] * refv[1] - n[1] * refv[0]];
                let l = (c1[0] * c1[0] + c1[1] * c1[1] + c1[2] * c1[2]).sqrt().max(1e-12);
                [c1[0] / l, c1[1] / l, c1[2] / l]
            };
            let t2 = [n[1] * t1[2] - n[2] * t1[1], n[2] * t1[0] - n[0] * t1[2], n[0] * t1[1] - n[1] * t1[0]];
            let o = [(c[0] + n[0] * 1e-5) as f32, (c[1] + n[1] * 1e-5) as f32, (c[2] + n[2] * 1e-5) as f32];
            for d in dirs {
                let w = [
                    (t1[0] * d[0] + t2[0] * d[1] + n[0] * d[2]) as f32,
                    (t1[1] * d[0] + t2[1] * d[1] + n[1] * d[2]) as f32,
                    (t1[2] * d[0] + t2[2] * d[1] + n[2] * d[2]) as f32,
                ];
                if !bvh.intersects_any(o, w, 1e-6, 4.0) {
                    return true;
                }
            }
        }
    }
    false
}

pub fn run(input: &AtlasInput, read_ms: f64) -> Result<AtlasOutput, String> {
    let t_start = Instant::now();
    let cfg = &input.cfg;
    let (vw, fw, fnrm, comp_id) = (&input.vw, &input.fw, &input.fnrm, &input.comp_id);
    let nf = fw.len();
    let nv = vw.len();
    let res = cfg.res.max(64);
    let mut laps = Laps { last: t_start, ms: Map::new() };
    laps.ms.insert("read".into(), json!(round(read_ms, 2)));

    // ---------------- prep
    let face_area: Vec<f64> = fw.par_iter().map(|t| tri_area(vw, t)).collect();
    let n_comp = comp_id.iter().copied().max().unwrap_or(0) as usize + 1;
    let mut comp_faces: Vec<Vec<u32>> = vec![Vec::new(); n_comp];
    for (f, &c) in comp_id.iter().enumerate() {
        comp_faces[c as usize].push(f as u32);
    }
    let mut comp_area = vec![0.0f64; n_comp];
    for (f, &c) in comp_id.iter().enumerate() {
        comp_area[c as usize] += face_area[f];
    }
    let total_area: f64 = comp_area.iter().sum::<f64>().max(1e-300);
    laps.lap("prep");

    // ---------------- exact isomorphism stacking
    let mut is_primary = vec![true; nf];
    let mut primary_of_face: Vec<i32> = (0..nf as i32).collect();
    let mut comps: Vec<CompGraph> = Vec::new();
    let mut links: Vec<StackLink> = Vec::new();
    let mut primary_comps: Vec<usize> = (0..n_comp).filter(|&c| !comp_faces[c].is_empty()).collect();
    if cfg.stack_instances && n_comp > 1 {
        comps = comp_faces.par_iter().map(|fl| build_comp_graph(fl.clone(), vw, fw)).collect();
        let (prims, lk) = find_instance_groups(
            &comps,
            &input.stack_lock,
            cfg.stack_scale_lo,
            cfg.stack_scale_hi,
            cfg.stack_max_aniso,
        );
        primary_comps = prims.into_iter().filter(|&c| !comp_faces[c].is_empty()).collect();
        links = lk;
        let mut prim_mask = vec![false; n_comp];
        for &c in &primary_comps {
            prim_mask[c] = true;
        }
        for f in 0..nf {
            is_primary[f] = prim_mask[comp_id[f] as usize];
        }
    }
    let stack_ms = laps.lap("stack");

    // ---------------- auto-panel seams on giant primary body components
    // Hard-surface shells keep their 6-axis panel seams as forced seams (dead-level, readable
    // panels). Smooth organic shells get them as soft seams: they seed the segmentation, and
    // seam zipping closes every one whose merged chart unfolds cleanly.
    let panel_threshold = 400usize.max((nf as f64 * cfg.auto_panel_split_pct) as usize);
    let shells = if cfg.panel_mode != "off" && primary_comps.iter().any(|&c| comp_faces[c].len() > panel_threshold) {
        let adj = build_face_adjacency(vw, fw, fnrm);
        compute_auto_panel_seams(vw, fw, fnrm, &comp_faces, comp_id, &primary_comps, &adj, cfg.auto_panel_split_pct)
    } else {
        Vec::new()
    };
    let mut seams_global: Vec<(u32, u32)> = Vec::new();
    let mut soft_global: Vec<(u32, u32)> = Vec::new();
    let mut shell_report: Vec<Value> = Vec::new();
    for sh in &shells {
        let hard = match cfg.panel_mode.as_str() {
            "hard" => true,
            "soft" => false,
            _ => sh.hard,
        };
        if hard {
            seams_global.extend_from_slice(&sh.seams);
        } else {
            soft_global.extend_from_slice(&sh.seams);
        }
        shell_report.push(json!({
            "comp": sh.comp,
            "faces": sh.faces,
            "class": if hard { "hard_surface" } else { "organic" },
            "hard_score": round(sh.stats.hard_score, 3),
            "seam_on_crease": round(sh.stats.seam_on_crease, 3),
            "flat_share": round(sh.stats.flat_share, 3),
            "crease_share": round(sh.stats.crease_share, 3),
            "mid_share": round(sh.stats.mid_share, 3),
            "regions_per_face": round(sh.stats.regions_per_face, 4),
            "big_region_share": round(sh.stats.big_region_share, 3),
        }));
    }
    laps.lap("panels");

    // ---------------- primary sub-mesh for pancake-core
    let prim_faces: Vec<u32> = (0..nf as u32).filter(|&f| is_primary[f as usize]).collect();
    let mut g2l = vec![u32::MAX; nv];
    for &f in &prim_faces {
        for &v in &fw[f as usize] {
            g2l[v as usize] = 0;
        }
    }
    let mut positions = Vec::new();
    for v in 0..nv {
        if g2l[v] == 0 {
            g2l[v] = positions.len() as u32;
            positions.push(vw[v]);
        }
    }
    let faces_local: Vec<[usize; 3]> = prim_faces
        .iter()
        .map(|&f| {
            let t = fw[f as usize];
            [g2l[t[0] as usize] as usize, g2l[t[1] as usize] as usize, g2l[t[2] as usize] as usize]
        })
        .collect();
    let mut forced_seams: Vec<[usize; 2]> = seams_global
        .iter()
        .filter(|&&(u, v)| g2l[u as usize] != u32::MAX && g2l[v as usize] != u32::MAX)
        .map(|&(u, v)| {
            let (a, b) = (g2l[u as usize] as usize, g2l[v as usize] as usize);
            [a.min(b), a.max(b)]
        })
        .collect();
    forced_seams.sort_unstable();
    forced_seams.dedup();
    let mut soft_seams: Vec<[usize; 2]> = soft_global
        .iter()
        .filter(|&&(u, v)| g2l[u as usize] != u32::MAX && g2l[v as usize] != u32::MAX)
        .map(|&(u, v)| {
            let (a, b) = (g2l[u as usize] as usize, g2l[v as usize] as usize);
            [a.min(b), a.max(b)]
        })
        .collect();
    soft_seams.sort_unstable();
    soft_seams.dedup();
    let n_soft = soft_seams.len();
    let n_forced = forced_seams.len();
    // Panel-free twin of the input (only built when panels fired), unwrapped in parallel below.
    let mut free_input = (n_forced > 0 && cfg.panel_keep_ratio > 0.0).then(|| MeshInput {
        positions: positions.clone(),
        faces: faces_local.clone(),
        forced_seams: Vec::new(),
        soft_seams: Vec::new(),
        face_groups: Vec::new(),
    });
    let mut mesh_input = MeshInput { positions, faces: faces_local, forced_seams, soft_seams, face_groups: Vec::new() };
    crate::quads::pair_coplanar_quads(&mut mesh_input);
    if let Some(free) = free_input.as_mut() {
        crate::quads::pair_coplanar_quads(free);
    }

    let comp_tiny: Vec<bool> = (0..n_comp)
        .map(|c| {
            let share = comp_area[c] / total_area;
            share < cfg.tiny_part_area_share
                || (comp_faces[c].len() < cfg.tiny_part_faces && share < cfg.tiny_part_faces_max_share)
        })
        .collect();
    let relaxed: Vec<bool> = prim_faces.iter().map(|&f| comp_tiny[comp_id[f as usize] as usize]).collect();
    let relaxed_parts = primary_comps.iter().filter(|&&c| comp_tiny[c]).count();
    let relaxed_tris = relaxed.iter().filter(|&&r| r).count();
    laps.lap("submesh");

    // ---------------- PancakeUV segmentation + parameterization (no PancakeUV packing)
    let fcfg = UnwrapConfig {
        margin_px: cfg.margin_px.round() as usize,
        resolution: res,
        sd_limit: cfg.sd_limit,
        rays_per_edge: cfg.rays_per_edge,
        crease_deg: cfg.crease_deg,
        cone_pin_deg: cfg.cone_pin_deg,
        merge_below: cfg.merge_below,
        zip_max_faces: cfg.zip_max_faces,
        zip_darts: cfg.zip_darts,
        zip_td_cap: cfg.zip_td_cap,
        ..UnwrapConfig::default()
    };
    let (charts, fstats, panel_choice) = match free_input.as_ref() {
        None => {
            let (charts, fstats) = pancake_core::unwrap_charts_ex(&mesh_input, &fcfg, &relaxed)?;
            (charts, fstats, if n_forced > 0 { "panels" } else if n_soft > 0 { "soft_panels" } else { "none" })
        }
        Some(free) => {
            let (with_panels, without_panels) = rayon::join(
                || pancake_core::unwrap_charts_ex(&mesh_input, &fcfg, &relaxed),
                || pancake_core::unwrap_charts_ex(free, &fcfg, &relaxed),
            );
            let (panel_charts, panel_stats) = with_panels?;
            match without_panels {
                Ok((free_charts, free_stats))
                    if pelt_beats_panels(&free_charts, &panel_charts, cfg.panel_keep_ratio) =>
                {
                    (free_charts, free_stats, "pelt")
                }
                _ => (panel_charts, panel_stats, "panels"),
            }
        }
    };
    let n_forced = if panel_choice == "pelt" { 0 } else { n_forced };
    let core_ms = laps.lap("core");
    let core_detail = json!({
        "prep": round(fstats.prep_ms, 2),
        "visibility": round(fstats.visibility_ms, 2),
        "segment": round(fstats.segment_ms, 2),
        "parameterize": round(fstats.parameterize_ms, 2),
        "splits": fstats.split_count,
        "slits": fstats.slit_count,
        "panel_choice": panel_choice,
    });

    // Charts sorted by face count (desc), ties by first face for determinism.
    let mut order: Vec<usize> = (0..charts.len()).collect();
    let chart_gfaces: Vec<Vec<u32>> = charts
        .iter()
        .map(|c| c.disk.global_faces.iter().map(|&lf| prim_faces[lf]).collect())
        .collect();
    order.sort_by_key(|&i| (std::cmp::Reverse(chart_gfaces[i].len()), chart_gfaces[i].iter().copied().min().unwrap_or(0)));

    // ---------------- dead-level Procrustes orientation
    let (yaw_raw, yaw_conc) = super::orient::model_yaw(vw, fw);
    // Only trust a clearly dominant frame; otherwise keep world +Z as the front axis.
    let yaw = if yaw_conc >= 0.25 && yaw_raw.abs() > 1.0f64.to_radians() { yaw_raw } else { 0.0 };
    let oriented: Vec<OrientedChart> = order
        .par_iter()
        .map(|&ci| orient_chart(&chart_gfaces[ci], &charts[ci].disk.local_faces, &charts[ci].uvs, vw, fw, fnrm, &face_area, yaw))
        .collect();
    laps.lap("orient");

    // ---------------- texel floor (visible tiny charts) + rotation classes
    let sum_a3: f64 = oriented.iter().map(|o| o.area3).sum::<f64>().max(1e-300);
    let res2 = (res * res) as f64;
    let px_per_area = 0.68 * res2 / sum_a3;
    let needs: Vec<usize> = (0..oriented.len())
        .filter(|&k| oriented[k].area3 * px_per_area < cfg.min_chart_px)
        .collect();
    let mut boost = vec![1.0f64; oriented.len()];
    let mut n_boosted = 0usize;
    let mut n_hidden_tiny = 0usize;
    if !needs.is_empty() && cfg.min_chart_px > 0.0 {
        let faces_usize: Vec<[usize; 3]> = fw.iter().map(|t| [t[0] as usize, t[1] as usize, t[2] as usize]).collect();
        let bvh = pancake_core::bvh::TriangleBvh::build(vw, &faces_usize);
        let dirs = pancake_core::visibility::fibonacci_hemisphere(16);
        let visible: Vec<bool> = needs
            .par_iter()
            .map(|&k| chart_visible(&chart_gfaces[order[k]], vw, fw, fnrm, &bvh, &dirs))
            .collect();
        n_hidden_tiny = visible.iter().filter(|&&v| !v).count();
        let n_vis = needs.len() - n_hidden_tiny;
        let budget = cfg.floor_budget_frac * res2;
        let floor_vis = cfg.min_chart_px.min(budget / n_vis.max(1) as f64);
        let floor_hidden = cfg.hidden_chart_px.min(floor_vis);
        for (&k, &vis) in needs.iter().zip(&visible) {
            let floor = if vis { floor_vis } else { floor_hidden };
            let px = oriented[k].area3 * px_per_area;
            boost[k] = (floor / px.max(1e-12)).sqrt().clamp(1.0, cfg.max_floor_boost);
            if boost[k] > 1.0 {
                n_boosted += 1;
            }
        }
    }
    let mut items: Vec<PackItem> = Vec::with_capacity(oriented.len());
    for (k, o) in oriented.iter().enumerate() {
        let share = o.area3 / sum_a3;
        let b = boost[k];
        let (rots, class_rank) = if !o.is_under && share > cfg.hero_area_share {
            (ROT_0, 0u8)
        } else if !o.is_under && share > cfg.medium_area_share {
            (ROT_0 | ROT_90, 1u8)
        } else {
            (ROT_0 | ROT_90 | ROT_180 | ROT_270, if o.is_under { 2u8 } else { 1u8 })
        };
        items.push(PackItem {
            uv: o.uv.iter().map(|p| [p[0] * b, p[1] * b]).collect(),
            faces: charts[order[k]].disk.local_faces.clone(),
            w: o.w * b,
            h: o.h * b,
            area: o.area3 * b * b,
            rots,
            class_rank,
        });
    }
    laps.lap("classify");

    // ---------------- bitboard packing
    let cell = cfg.pack_cell_px.max(1);
    let grid = ((res / cell) / 64).max(1) * 64;
    let cell_px = res as f64 / grid as f64;
    let pad = (cfg.margin_px / cell_px).ceil().max(0.0) as usize;
    let pr = pack(&items, grid, pad)?;
    laps.lap("pack");

    // ---------------- final UVs for primary faces
    let mut uv_img = vec![[[0f32; 2]; 3]; nf];
    let mut chart_of_face = vec![-1i32; nf];
    let lo = 1.0 / res as f64;
    let hi = 1.0 - lo;
    let mut rot_hist = [0usize; 4];
    for (k, item) in items.iter().enumerate() {
        let pl = &pr.placements[k];
        rot_hist[pl.quarter as usize] += 1;
        let ci = order[k];
        for (lf, &gf) in charts[ci].disk.local_faces.iter().zip(&chart_gfaces[ci]) {
            chart_of_face[gf as usize] = k as i32;
            for c in 0..3 {
                let p = place_point(item, pl, pr.scale, pr.pad, item.uv[lf[c]]);
                uv_img[gf as usize][c] = [
                    (p[0] / grid as f64).clamp(lo, hi) as f32,
                    (p[1] / grid as f64).clamp(lo, hi) as f32,
                ];
            }
        }
    }
    laps.lap("place");

    // ---------------- bit-exact stacked twin copies
    let mut stacked_groups: Vec<Vec<u32>> = Vec::new();
    for link in &links {
        let (ca, cb) = (&comps[link.a], &comps[link.b]);
        let mut by_chart: FxMap<i32, Vec<u32>> = FxMap::default();
        for fa_loc in 0..ca.nf() {
            let fb_loc = link.m.fmap[fa_loc] as usize;
            let g_fa = ca.f_idx[fa_loc] as usize;
            let g_fb = cb.f_idx[fb_loc] as usize;
            primary_of_face[g_fb] = g_fa as i32;
            chart_of_face[g_fb] = chart_of_face[g_fa];
            by_chart.entry(chart_of_face[g_fa]).or_default().push(g_fb as u32);
            let a_c = ca.lf[fa_loc];
            let b_c = cb.lf[fb_loc];
            for k in 0..3 {
                let j = (0..3)
                    .find(|&j| link.m.vmap[a_c[j] as usize] == b_c[k])
                    .ok_or("corner bijection failed during stacked UV copy")?;
                uv_img[g_fb][k] = uv_img[g_fa][j];
            }
        }
        let mut keys: Vec<i32> = by_chart.keys().copied().collect();
        keys.sort_unstable();
        for key in keys {
            stacked_groups.push(by_chart.remove(&key).unwrap());
        }
    }
    let unassigned = chart_of_face.iter().filter(|&&c| c < 0).count();
    if unassigned > 0 {
        return Err(format!("{unassigned} faces have no chart after stacking"));
    }
    laps.lap("stack_copy");

    // ---------------- validation: flips, raster, overlap, spillover, density
    let a2_signed: Vec<f64> = uv_img
        .par_iter()
        .map(|t| {
            let (p0, p1, p2) = (t[0], t[1], t[2]);
            let e1 = [(p1[0] as f64) - p0[0] as f64, (p1[1] as f64) - p0[1] as f64];
            let e2 = [(p2[0] as f64) - p0[0] as f64, (p2[1] as f64) - p0[1] as f64];
            0.5 * (e1[0] * e2[1] - e1[1] * e2[0])
        })
        .collect();
    let a2_abs: Vec<f64> = a2_signed.iter().map(|a| a.abs()).collect();
    let flips_of = |faces: &[u32]| -> usize {
        let pos = faces.iter().filter(|&&f| a2_signed[f as usize] > 1e-11).count();
        let neg = faces.iter().filter(|&&f| a2_signed[f as usize] < -1e-11).count();
        pos.min(neg)
    };
    let prim_flips: usize = order.iter().map(|&ci| flips_of(&chart_gfaces[ci])).sum();
    let stacked_flips: usize = stacked_groups.iter().map(|g| flips_of(g)).sum();
    laps.lap("flips");

    let maps = raster_primary(&prim_faces, &uv_img, res, cfg.emit_maps);
    laps.lap("raster");
    let stacked_faces: Vec<u32> = (0..nf as u32).filter(|&f| !is_primary[f as usize]).collect();
    let (spill, cross) = stacked_spillover(&stacked_faces, &uv_img, &chart_of_face, &maps.strict, res);
    laps.lap("spillover");
    let border = border_3px_pct(&maps.strict, res);
    laps.lap("border");

    let n_charts = items.len();
    let mut chart_px = vec![0.0f64; n_charts];
    for &f in &prim_faces {
        chart_px[chart_of_face[f as usize] as usize] += a2_abs[f as usize] * res2;
    }
    let lt_2k = chart_px.iter().filter(|&&p| p < 2000.0).count();
    let lt_50 = chart_px.iter().filter(|&&p| p < 50.0).count();
    let px_sum: f64 = chart_px.iter().sum::<f64>().max(1.0);
    let px_max = chart_px.iter().copied().fold(0.0, f64::max);
    let px_min = chart_px.iter().copied().fold(f64::INFINITY, f64::min);
    let td_p = td_spread(prim_faces.iter().map(|&f| f as usize), &a2_abs, &face_area);
    let td_all = td_spread(0..nf, &a2_abs, &face_area);
    let mirrored_views = oriented.iter().filter(|o| o.mirrored_view).count();
    let hero_report: Vec<Value> = oriented
        .iter()
        .enumerate()
        .filter(|(_, o)| o.area3 / sum_a3 > cfg.medium_area_share)
        .map(|(k, o)| {
            let rot_deg = 90 * pr.placements[k].quarter as u32;
            json!({
                "chart": k,
                "area_pct": round(100.0 * o.area3 / sum_a3, 2),
                "view": if o.is_top_bottom { "top_bottom" } else { "side" },
                "fit": round(o.fit, 3),
                "mirrored_view": o.mirrored_view,
                "under": o.is_under,
                "rot": rot_deg,
            })
        })
        .collect();
    let mean_fit = oriented.iter().map(|o| o.fit * o.area3).sum::<f64>() / sum_a3;
    laps.lap("metrics");
    let total_ms = (Instant::now() - t_start).as_secs_f64() * 1000.0 + read_ms;
    laps.ms.insert("total".into(), json!(round(total_ms, 2)));

    let n_stacked_comps = links.len();
    let receipt = json!({
        "engine": "pancake-uv",
        "charts": n_charts,
        "total_components": n_comp,
        "unique_components": primary_comps.len(),
        "stacked_components": n_stacked_comps,
        "primary_tris": prim_faces.len(),
        "stacked_tris": nf - prim_faces.len(),
        "forced_panel_seams": n_forced,
        "soft_panel_seams": n_soft,
        "panel_shells": shell_report,
        "relaxed_tiny_parts": relaxed_parts,
        "relaxed_tiny_tris": relaxed_tris,
        "floor_boosted_charts": n_boosted,
        "hidden_tiny_charts": n_hidden_tiny,
        "charts_lt_2000px": lt_2k,
        "charts_lt_2000px_pct": round(100.0 * lt_2k as f64 / n_charts.max(1) as f64, 1),
        "charts_lt_50px": lt_50,
        "min_chart_px": round(if px_min.is_finite() { px_min } else { 0.0 }, 2),
        "largest_island_pct": round(100.0 * px_max / px_sum, 2),
        "border_3px_pct": round(border, 2),
        "flipped_tris": prim_flips + stacked_flips,
        "overlap_px_2048": maps.overlap_px,
        "stacked_spillover_px": spill,
        "stacked_cross_island_px": cross,
        "coverage_pct": round(100.0 * maps.covered_px as f64 / res2, 2),
        "area_weighted_td_spread": td_p,
        "area_weighted_td_spread_all": td_all,
        "stack_time_s": round(stack_ms / 1000.0, 4),
        "core_time_s": round(core_ms / 1000.0, 4),
        "upright_packed": true,
        "stack_instances": cfg.stack_instances,
        "pack_grid": grid,
        "pack_pad_cells": pr.pad,
        "gutter_px": round(pr.pad as f64 * cell_px, 2),
        "pack_scale_cells_per_unit": round(pr.scale, 4),
        "pack_tries": pr.tries,
        "pack_fine_gain": round(pr.fine_gain, 4),
        "pack_ordering": pr.ordering,
        "pack_phase_ms": {"coarse_sweep": round(pr.phase_ms[0], 2), "coarse_refine": round(pr.phase_ms[1], 2), "fine": round(pr.phase_ms[2], 2)},
        "rotation_hist": {"0": rot_hist[0], "90": rot_hist[1], "180": rot_hist[2], "270": rot_hist[3]},
        "mirrored_view_charts": mirrored_views,
        "procrustes_fit_area_weighted": round(mean_fit, 4),
        "major_charts": hero_report,
        "model_yaw_deg": round(yaw.to_degrees(), 2),
        "model_yaw_raw_deg": round(yaw_raw.to_degrees(), 2),
        "model_yaw_concentration": round(yaw_conc, 3),
        "res": res,
        "rust_ms": Value::Object(laps.ms.clone()),
        "core_ms": core_detail,
    });

    let out_maps = if cfg.emit_maps {
        Some(AtlasMaps { strict: maps.strict, fmap: maps.fmap, b1: maps.b1, b2: maps.b2 })
    } else {
        None
    };
    Ok(AtlasOutput {
        receipt,
        uv_img,
        chart_of_face,
        primary_of_face,
        is_primary: is_primary.iter().map(|&p| p as u8).collect(),
        maps: out_maps,
    })
}
