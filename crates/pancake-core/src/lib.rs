#![forbid(unsafe_code)]

mod fast_hash;
pub mod bvh;
pub mod mesh;
pub mod pack;
pub mod parameterize;
mod relax;
pub mod segment;
pub mod visibility;
mod zip;

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MeshInput {
    pub positions: Vec<[f64; 3]>,
    pub faces: Vec<[usize; 3]>,
    #[serde(default)]
    pub forced_seams: Vec<[usize; 2]>,
    /// Seams cut like forced seams at first, but which seam zipping may close again when the
    /// merged chart unfolds cleanly (e.g. auto-panel seams on smooth organic shells).
    #[serde(default)]
    pub soft_seams: Vec<[usize; 2]>,
    #[serde(default)]
    pub face_groups: Vec<u32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UvOutput {
    pub positions: Vec<[f64; 3]>,
    pub uvs: Vec<[f64; 2]>,
    pub face_positions: Vec<[usize; 3]>,
    pub face_uvs: Vec<[usize; 3]>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UnwrapConfig {
    /// Gutter between islands, in texels of `resolution`. The packer caps it at 16 cells of
    /// its 1024 grid, which is 16 texels at 1024 and 2 texels at 128.
    pub margin_px: usize,
    /// Texture size the atlas is meant for. Packing always runs on a 1024 grid; this only
    /// converts `margin_px` so the gutter holds at the size you bake at.
    pub resolution: usize,
    pub sd_limit: f64,
    pub rays_per_edge: usize,
    pub max_split_depth: usize,
    #[serde(default)]
    pub fast_mode: bool,
    /// Treat vertices at exactly the same place as one vertex. Turn it off to keep every
    /// repeated vertex as a border.
    #[serde(default = "default_weld_positions")]
    pub weld_positions: bool,
    /// Hard-crease pre-split threshold in degrees (180.0 disables Step-1 crease shattering).
    #[serde(default = "default_crease_deg")]
    pub crease_deg: f64,
    /// Pin cone vertices with |angle defect| >= this angle (degrees) on CLOSED parts only.
    #[serde(default = "default_cone_pin_deg")]
    pub cone_pin_deg: f64,
    /// Merge small charts below this face count with their longest-shared-edge neighbor when safe.
    #[serde(default = "default_merge_below")]
    pub merge_below: usize,
    /// Seam zipping: merge adjacent charts (any size) whose union, at most this many faces,
    /// unfolds cleanly. 0 turns the pass off.
    #[serde(default)]
    pub zip_max_faces: usize,
    /// Most interior darts (slits) a zipped chart may open to meet the caps.
    #[serde(default = "default_zip_darts")]
    pub zip_darts: usize,
    /// Internal texel-density spread (p95 / p05) cap for a zipped chart.
    #[serde(default = "default_zip_td_cap")]
    pub zip_td_cap: f64,
}

fn default_weld_positions() -> bool {
    true
}
fn default_crease_deg() -> f64 {
    180.0
}
fn default_cone_pin_deg() -> f64 {
    50.0
}
fn default_merge_below() -> usize {
    60
}
fn default_zip_darts() -> usize {
    4
}
fn default_zip_td_cap() -> f64 {
    1.70
}

impl Default for UnwrapConfig {
    fn default() -> Self {
        Self {
            margin_px: 4,
            resolution: 1024,
            sd_limit: 4.2,
            rays_per_edge: 24,
            max_split_depth: 4,
            fast_mode: false,
            weld_positions: true,
            crease_deg: default_crease_deg(),
            cone_pin_deg: default_cone_pin_deg(),
            merge_below: default_merge_below(),
            zip_max_faces: 0,
            zip_darts: default_zip_darts(),
            zip_td_cap: default_zip_td_cap(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UnwrapStats {
    pub chart_count: usize,
    pub pack_scale: f64,
    pub runtime_ms: f64,
    pub edge_count: usize,
    pub split_count: usize,
    /// Interior slits (darts) opened inside final charts by slit-first relaxation.
    #[serde(default)]
    pub slit_count: usize,
    #[serde(default)]
    pub prep_ms: f64,
    #[serde(default)]
    pub visibility_ms: f64,
    #[serde(default)]
    pub segment_ms: f64,
    #[serde(default)]
    pub parameterize_ms: f64,
    #[serde(default)]
    pub pack_ms: f64,
}

#[cfg(not(target_arch = "wasm32"))]
struct StageTimer(std::time::Instant);

#[cfg(not(target_arch = "wasm32"))]
impl StageTimer {
    fn start() -> Self {
        Self(std::time::Instant::now())
    }
    fn elapsed_ms_and_reset(&mut self) -> f64 {
        let now = std::time::Instant::now();
        let elapsed = (now - self.0).as_secs_f64() * 1000.0;
        self.0 = now;
        elapsed
    }
}

#[cfg(target_arch = "wasm32")]
struct StageTimer;

#[cfg(target_arch = "wasm32")]
impl StageTimer {
    fn start() -> Self {
        Self
    }
    fn elapsed_ms_and_reset(&mut self) -> f64 {
        0.0
    }
}

/// Rejects input the pipeline cannot handle, with a message that names the offending element.
fn validate_input(input: &MeshInput) -> Result<(), String> {
    let vertex_count = input.positions.len();
    for (vertex_index, position) in input.positions.iter().enumerate() {
        if !position.iter().all(|coordinate| coordinate.is_finite()) {
            return Err(format!(
                "Vertex {vertex_index} has a NaN or infinite coordinate; pass finite positions"
            ));
        }
    }
    for (face_index, face) in input.faces.iter().enumerate() {
        if face.iter().any(|&vertex_index| vertex_index >= vertex_count) {
            return Err(format!(
                "Face {face_index} references a vertex outside 0..{vertex_count}"
            ));
        }
    }
    for (seam_index, seam) in input.forced_seams.iter().chain(input.soft_seams.iter()).enumerate() {
        if seam.iter().any(|&vertex_index| vertex_index >= vertex_count) {
            return Err(format!(
                "Forced seam {seam_index} references a vertex outside 0..{vertex_count}"
            ));
        }
    }
    Ok(())
}

/// Returns a copy of the input moved to the origin and scaled so the farthest used vertex sits
/// at distance 1 from the bounding-box centre.
///
/// The pipeline has absolute tolerances (ray offsets, degenerate-area cutoffs), so without this
/// the same shape in millimetres and in metres gets different seams. UVs do not depend on the
/// size of the mesh, so the caller's positions go back into the output unchanged.
fn normalize_to_unit_size(input: &MeshInput) -> MeshInput {
    let mut lowest = [f64::INFINITY; 3];
    let mut highest = [f64::NEG_INFINITY; 3];
    for face in &input.faces {
        for &vertex_index in face {
            let position = input.positions[vertex_index];
            for axis in 0..3 {
                lowest[axis] = lowest[axis].min(position[axis]);
                highest[axis] = highest[axis].max(position[axis]);
            }
        }
    }
    let centre = [
        0.5 * lowest[0] + 0.5 * highest[0],
        0.5 * lowest[1] + 0.5 * highest[1],
        0.5 * lowest[2] + 0.5 * highest[2],
    ];
    let half_extent = (0..3)
        .map(|axis| 0.5 * highest[axis] - 0.5 * lowest[axis])
        .fold(0.0_f64, f64::max);
    if !(half_extent > 0.0 && half_extent.is_finite()) {
        return input.clone();
    }

    // Dividing by the half extent first keeps the distance below sqrt(3), so it cannot overflow.
    let to_box = |position: [f64; 3]| -> [f64; 3] {
        [
            (position[0] - centre[0]) / half_extent,
            (position[1] - centre[1]) / half_extent,
            (position[2] - centre[2]) / half_extent,
        ]
    };
    let mut farthest_sq = 0.0_f64;
    for face in &input.faces {
        for &vertex_index in face {
            farthest_sq = farthest_sq.max(mesh::norm_sq3(to_box(input.positions[vertex_index])));
        }
    }
    let farthest = farthest_sq.sqrt();
    if !(farthest > 0.0 && farthest.is_finite()) {
        return input.clone();
    }

    let mut normalized = input.clone();
    for position in &mut normalized.positions {
        let boxed = to_box(*position);
        *position = [boxed[0] / farthest, boxed[1] / farthest, boxed[2] / farthest];
    }
    normalized
}

/// Returns a copy of the input where vertices at exactly the same place share one index.
///
/// Exported meshes often repeat a vertex once per normal or per old UV island. Without welding
/// every repeat reads as an open border, so a model can fall apart into one chart per polygon.
/// A face that would collapse (two corners at one place) keeps its own vertices.
fn weld_coincident_positions(input: &MeshInput) -> MeshInput {
    let mut index_by_position: std::collections::HashMap<[u64; 3], usize> =
        std::collections::HashMap::with_capacity(input.positions.len());
    let mut welded_positions: Vec<[f64; 3]> = Vec::with_capacity(input.positions.len());
    let mut welded_index = Vec::with_capacity(input.positions.len());
    for position in &input.positions {
        // Adding 0.0 turns -0.0 into 0.0, so the two compare as one place.
        let key = [
            (position[0] + 0.0).to_bits(),
            (position[1] + 0.0).to_bits(),
            (position[2] + 0.0).to_bits(),
        ];
        let next_index = welded_positions.len();
        let index = *index_by_position.entry(key).or_insert(next_index);
        if index == next_index {
            welded_positions.push(*position);
        }
        welded_index.push(index);
    }
    if welded_positions.len() == input.positions.len() {
        return input.clone();
    }

    let mut welded_faces = Vec::with_capacity(input.faces.len());
    for face in &input.faces {
        let welded_face = [welded_index[face[0]], welded_index[face[1]], welded_index[face[2]]];
        let collapses = welded_face[0] == welded_face[1]
            || welded_face[1] == welded_face[2]
            || welded_face[0] == welded_face[2];
        if collapses {
            let first_private = welded_positions.len();
            for &vertex_index in face {
                welded_positions.push(input.positions[vertex_index]);
            }
            welded_faces.push([first_private, first_private + 1, first_private + 2]);
        } else {
            welded_faces.push(welded_face);
        }
    }
    let welded_seams = input
        .forced_seams
        .iter()
        .map(|seam| [welded_index[seam[0]], welded_index[seam[1]]])
        .collect();
    let welded_soft = input
        .soft_seams
        .iter()
        .map(|seam| [welded_index[seam[0]], welded_index[seam[1]]])
        .collect();

    MeshInput {
        positions: welded_positions,
        faces: welded_faces,
        forced_seams: welded_seams,
        soft_seams: welded_soft,
        face_groups: input.face_groups.clone(),
    }
}

/// Segments and parameterizes the mesh into charts without packing them.
///
/// Each returned chart lists its input face indices (`disk.global_faces`), their local corner
/// indices (`disk.local_faces`) and one UV per local vertex (`uvs`, in 3D length units). Callers
/// that run their own orientation and packing use this to skip PancakeUV's packer.
///
/// `relaxed_faces` (empty or one flag per face) marks faces of tiny detail parts: their charts
/// skip distortion splitting (defect splits still apply) and merge with any neighbour, so a
/// small part unfolds as one chart instead of shattering into sub-pixel dust.
pub fn unwrap_charts_ex(
    input: &MeshInput,
    config: &UnwrapConfig,
    relaxed_faces: &[bool],
) -> Result<(Vec<parameterize::ParameterizedChart>, UnwrapStats), String> {
    let (charts, _prepared, stats) = unwrap_charts_inner(input, config, relaxed_faces)?;
    Ok((charts, stats))
}

fn unwrap_charts_inner(
    input: &MeshInput,
    config: &UnwrapConfig,
    relaxed_faces: &[bool],
) -> Result<(Vec<parameterize::ParameterizedChart>, mesh::PreparedMesh, UnwrapStats), String> {
    if input.positions.is_empty() || input.faces.is_empty() {
        return Err("Input mesh has no vertices or faces".to_string());
    }
    validate_input(input)?;
    if !relaxed_faces.is_empty() && relaxed_faces.len() != input.faces.len() {
        return Err(format!(
            "relaxed_faces has {} flags for {} faces",
            relaxed_faces.len(),
            input.faces.len()
        ));
    }

    let mut timer = StageTimer::start();
    // Weld on the input coordinates: scaling can round two distinct places to one.
    let pipeline_input = if config.weld_positions {
        normalize_to_unit_size(&weld_coincident_positions(input))
    } else {
        normalize_to_unit_size(input)
    };
    let mut prepared = mesh::PreparedMesh::from_input(&pipeline_input);
    prepared.face_relaxed = relaxed_faces.to_vec();
    let prep_ms = timer.elapsed_ms_and_reset();

    let effective_rays = if config.fast_mode {
        config.rays_per_edge.min(12)
    } else {
        config.rays_per_edge
    };
    let edge_visibilities = visibility::compute_edge_visibility(&prepared, effective_rays);
    let cut_costs = visibility::compute_cut_costs(&prepared, &edge_visibilities);
    let visibility_ms = timer.elapsed_ms_and_reset();

    let initial_charts = segment::build_disk_charts(&prepared, &cut_costs, config);
    let segment_ms = timer.elapsed_ms_and_reset();

    let (parameterized_charts, split_count) =
        parameterize::parameterize_charts(&prepared, initial_charts, &cut_costs, config);
    let parameterize_ms = timer.elapsed_ms_and_reset();

    let stats = UnwrapStats {
        chart_count: parameterized_charts.len(),
        pack_scale: 0.0,
        runtime_ms: 0.0,
        edge_count: prepared.edges.len(),
        split_count,
        slit_count: parameterized_charts.iter().map(|chart| chart.slits).sum(),
        prep_ms,
        visibility_ms,
        segment_ms,
        parameterize_ms,
        pack_ms: 0.0,
    };
    Ok((parameterized_charts, prepared, stats))
}

pub fn unwrap_and_pack(
    input: &MeshInput,
    config: &UnwrapConfig,
) -> Result<(UvOutput, UnwrapStats), String> {
    let (parameterized_charts, prepared, mut stats) = unwrap_charts_inner(input, config, &[])?;
    let mut timer = StageTimer::start();
    let (mut uv_output, pack_scale) = pack::pack_charts(&prepared, parameterized_charts, config);
    uv_output.positions.clone_from(&input.positions);
    uv_output.face_positions.clone_from(&input.faces);
    stats.pack_scale = pack_scale;
    stats.pack_ms = timer.elapsed_ms_and_reset();
    Ok((uv_output, stats))
}
