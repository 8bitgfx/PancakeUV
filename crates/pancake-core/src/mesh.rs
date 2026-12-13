use crate::fast_hash::{HashMap, HashSet};

use crate::MeshInput;

#[derive(Debug, Clone)]
pub struct UndirectedEdge {
    pub vertex_a: usize,
    pub vertex_b: usize,
    pub length: f64,
    pub midpoint: [f64; 3],
    pub normal: [f64; 3],
    pub signed_dihedral_deg: f64,
    pub is_boundary: bool,
    pub is_non_manifold: bool,
    pub is_forced_seam: bool,
    /// A forced seam the seam-zipping pass may close again (soft panel seam).
    pub is_soft_seam: bool,
    pub is_locked_interior: bool,
    /// Manifold dual pair: (face_0, face_1) when smoothly paired, else None.
    pub face_pair: Option<(usize, usize)>,
}

#[derive(Debug, Clone)]
pub struct PreparedMesh {
    /// Original vertex positions indexed by face_positions.
    pub original_positions: Vec<[f64; 3]>,
    /// Original triangle indices referencing original_positions.
    pub original_faces: Vec<[usize; 3]>,
    /// Manifold vertex positions (pinch vertices split for clean disk topology).
    pub positions: Vec<[f64; 3]>,
    /// Manifold triangle vertex indices (referencing `positions`).
    pub faces: Vec<[usize; 3]>,
    /// Mapping from manifold vertex index back to original position index.
    pub manifold_to_original: Vec<usize>,
    /// Mapping from (face_index, corner 0..3) to undirected edge index in `edges`.
    pub face_edge_indices: Vec<[usize; 3]>,
    /// Adjacent face across each corner edge `(face_index, corner)` if manifold interior.
    pub face_neighbors: Vec<[Option<usize>; 3]>,
    pub face_normals: Vec<[f64; 3]>,
    pub face_areas: Vec<f64>,
    pub face_groups: Vec<u32>,
    pub edges: Vec<UndirectedEdge>,
    /// Per-face flag (empty = none): faces of tiny parts whose charts skip distortion splitting
    /// and merge freely, so a small detail part unfolds as one readable chart instead of dust.
    pub face_relaxed: Vec<bool>,
}

#[inline]
pub fn sub3(point_a: [f64; 3], point_b: [f64; 3]) -> [f64; 3] {
    [
        point_a[0] - point_b[0],
        point_a[1] - point_b[1],
        point_a[2] - point_b[2],
    ]
}

#[inline]
pub fn add3(point_a: [f64; 3], point_b: [f64; 3]) -> [f64; 3] {
    [
        point_a[0] + point_b[0],
        point_a[1] + point_b[1],
        point_a[2] + point_b[2],
    ]
}

#[inline]
pub fn scale3(vector: [f64; 3], factor: f64) -> [f64; 3] {
    [vector[0] * factor, vector[1] * factor, vector[2] * factor]
}

#[inline]
pub fn dot3(vec_a: [f64; 3], vec_b: [f64; 3]) -> f64 {
    vec_a[0] * vec_b[0] + vec_a[1] * vec_b[1] + vec_a[2] * vec_b[2]
}

#[inline]
pub fn cross3(vec_a: [f64; 3], vec_b: [f64; 3]) -> [f64; 3] {
    [
        vec_a[1] * vec_b[2] - vec_a[2] * vec_b[1],
        vec_a[2] * vec_b[0] - vec_a[0] * vec_b[2],
        vec_a[0] * vec_b[1] - vec_a[1] * vec_b[0],
    ]
}

#[inline]
pub fn norm_sq3(vector: [f64; 3]) -> f64 {
    dot3(vector, vector)
}

#[inline]
pub fn normalize3(vector: [f64; 3]) -> ([f64; 3], f64) {
    let length = norm_sq3(vector).sqrt();
    if length > 1e-12 {
        (scale3(vector, 1.0 / length), length)
    } else {
        ([0.0, 1.0, 0.0], 0.0)
    }
}

impl PreparedMesh {
    pub fn from_input(input: &MeshInput) -> Self {
        let original_positions = input.positions.clone();
        let original_faces = input.faces.clone();
        let face_count = original_faces.len();

        let mut face_normals = Vec::with_capacity(face_count);
        let mut face_areas = Vec::with_capacity(face_count);
        for face in &original_faces {
            let p0 = original_positions[face[0]];
            let p1 = original_positions[face[1]];
            let p2 = original_positions[face[2]];
            let cross = cross3(sub3(p1, p0), sub3(p2, p0));
            let (normal, twice_area) = normalize3(cross);
            face_normals.push(normal);
            face_areas.push(0.5 * twice_area);
        }

        // Collect all half-edges on original vertex indices to resolve non-manifold edges.
        let mut raw_edge_incidents: HashMap<(usize, usize), Vec<(usize, usize, bool)>> =
            HashMap::with_capacity_and_hasher(face_count * 2, Default::default());
        for (face_index, face) in original_faces.iter().enumerate() {
            for corner in 0..3 {
                let va = face[corner];
                let vb = face[(corner + 1) % 3];
                let key = if va <= vb { (va, vb) } else { (vb, va) };
                let forward = va <= vb;
                raw_edge_incidents
                    .entry(key)
                    .or_default()
                    .push((face_index, corner, forward));
            }
        }

        // Pair at most 2 faces per original edge, ONLY when half-edges are consistently opposite-oriented
        // so non-orientable / winding-flipped soup faces stay cleanly separated as boundary seams.
        let mut paired_neighbors: Vec<[Option<usize>; 3]> = vec![[None; 3]; face_count];
        for incidents in raw_edge_incidents.values() {
            if incidents.len() == 2 {
                let (face_0, corner_0, fwd_0) = incidents[0];
                let (face_1, corner_1, fwd_1) = incidents[1];
                if face_0 != face_1 && fwd_0 != fwd_1 {
                    paired_neighbors[face_0][corner_0] = Some(face_1);
                    paired_neighbors[face_1][corner_1] = Some(face_0);
                }
            } else if incidents.len() > 2 {
                // Stacked copies of one face all run the same way: no pair can match, so skip the search.
                let first_direction = incidents[0].2;
                if incidents.iter().all(|incident| incident.2 == first_direction) {
                    continue;
                }
                let mut best_score = f64::NEG_INFINITY;
                let mut best_pair: Option<((usize, usize), (usize, usize))> = None;
                for i in 0..incidents.len() {
                    for j in (i + 1)..incidents.len() {
                        let (face_0, corner_0, fwd_0) = incidents[i];
                        let (face_1, corner_1, fwd_1) = incidents[j];
                        if face_0 == face_1 || fwd_0 == fwd_1 {
                            continue;
                        }
                        let dot_n = dot3(face_normals[face_0], face_normals[face_1]);
                        let area_score = (face_areas[face_0] * face_areas[face_1]).sqrt();
                        let score = dot_n + 0.1 * area_score;
                        if score > best_score {
                            best_score = score;
                            best_pair = Some(((face_0, corner_0), (face_1, corner_1)));
                        }
                    }
                }
                if let Some(((face_0, corner_0), (face_1, corner_1))) = best_pair {
                    paired_neighbors[face_0][corner_0] = Some(face_1);
                    paired_neighbors[face_1][corner_1] = Some(face_0);
                }
            }
        }

        // Split non-manifold (pinch) vertices so every vertex has exactly 1 manifold fan.
        let mut vertex_faces: Vec<Vec<usize>> = vec![Vec::new(); original_positions.len()];
        for (face_index, face) in original_faces.iter().enumerate() {
            for &vert in face {
                vertex_faces[vert].push(face_index);
            }
        }

        let mut manifold_faces = original_faces.clone();
        let mut manifold_positions: Vec<[f64; 3]> = Vec::new();
        let mut manifold_to_original: Vec<usize> = Vec::new();

        for (orig_v, incident_faces) in vertex_faces.iter().enumerate() {
            if incident_faces.is_empty() {
                continue;
            }
            let incident_set: HashSet<usize> = incident_faces.iter().copied().collect();
            let mut visited: HashSet<usize> = HashSet::with_capacity_and_hasher(incident_faces.len(), Default::default());
            for &seed_face in incident_faces {
                if visited.contains(&seed_face) {
                    continue;
                }
                let new_v = manifold_positions.len();
                manifold_positions.push(original_positions[orig_v]);
                manifold_to_original.push(orig_v);

                let mut stack = vec![seed_face];
                visited.insert(seed_face);
                while let Some(current_face) = stack.pop() {
                    for corner in 0..3 {
                        if original_faces[current_face][corner] == orig_v {
                            manifold_faces[current_face][corner] = new_v;
                        }
                        if let Some(neighbor) = paired_neighbors[current_face][corner] {
                            let touches_orig = original_faces[neighbor].contains(&orig_v);
                            if touches_orig
                                && incident_set.contains(&neighbor)
                                && !visited.contains(&neighbor)
                            {
                                visited.insert(neighbor);
                                stack.push(neighbor);
                            }
                        }
                    }
                }
            }
        }

        // Recompute clean manifold edges & dihedral angles on manifold_faces.
        let mut edge_map: HashMap<(usize, usize), usize> = HashMap::with_capacity_and_hasher(face_count * 2, Default::default());
        let mut edge_incidents: Vec<Vec<(usize, usize)>> = Vec::new();
        let mut face_edge_indices = vec![[0usize; 3]; face_count];

        for (face_index, face) in manifold_faces.iter().enumerate() {
            for corner in 0..3 {
                let va = face[corner];
                let vb = face[(corner + 1) % 3];
                let key = if va <= vb { (va, vb) } else { (vb, va) };
                let edge_index = if let Some(&existing) = edge_map.get(&key) {
                    existing
                } else {
                    let next_index = edge_incidents.len();
                    edge_map.insert(key, next_index);
                    edge_incidents.push(Vec::new());
                    next_index
                };
                edge_incidents[edge_index].push((face_index, corner));
                face_edge_indices[face_index][corner] = edge_index;
            }
        }

        let face_groups: Vec<u32> = if input.face_groups.len() == face_count {
            input.face_groups.clone()
        } else {
            (0..face_count as u32).collect()
        };

        let mut forced_seam_set: HashSet<(usize, usize)> =
            HashSet::with_capacity_and_hasher(input.forced_seams.len(), Default::default());
        for &[vert_a, vert_b] in &input.forced_seams {
            if vert_a != vert_b {
                let key = if vert_a <= vert_b {
                    (vert_a, vert_b)
                } else {
                    (vert_b, vert_a)
                };
                forced_seam_set.insert(key);
            }
        }
        let mut soft_seam_set: HashSet<(usize, usize)> =
            HashSet::with_capacity_and_hasher(input.soft_seams.len(), Default::default());
        for &[vert_a, vert_b] in &input.soft_seams {
            if vert_a != vert_b {
                let key = if vert_a <= vert_b { (vert_a, vert_b) } else { (vert_b, vert_a) };
                forced_seam_set.insert(key);
                soft_seam_set.insert(key);
            }
        }

        let mut face_neighbors = vec![[None; 3]; face_count];
        let mut edges = Vec::with_capacity(edge_incidents.len());
        let mut ordered_keys: Vec<(usize, usize)> = vec![(0, 0); edge_incidents.len()];
        for (key, &edge_index) in &edge_map {
            ordered_keys[edge_index] = *key;
        }

        for (edge_index, key) in ordered_keys.iter().enumerate() {
            let (va, vb) = *key;
            let pa = manifold_positions[va];
            let pb = manifold_positions[vb];
            let midpoint = scale3(add3(pa, pb), 0.5);
            let length = norm_sq3(sub3(pb, pa)).sqrt();
            let incidents = &edge_incidents[edge_index];
            let orig_key = {
                let orig_a = manifold_to_original[va];
                let orig_b = manifold_to_original[vb];
                if orig_a <= orig_b {
                    (orig_a, orig_b)
                } else {
                    (orig_b, orig_a)
                }
            };
            let is_forced_seam = forced_seam_set.contains(&orig_key);
            let is_soft_seam = soft_seam_set.contains(&orig_key);

            // Note: Only pair 2 incidents if they also have opposite half-edge direction (consistent orientation).
            if incidents.len() == 2 {
                let (face_0, corner_0) = incidents[0];
                let (face_1, corner_1) = incidents[1];
                let f0_a = manifold_faces[face_0][corner_0];
                let f0_b = manifold_faces[face_0][(corner_0 + 1) % 3];
                let f1_a = manifold_faces[face_1][corner_1];
                let f1_b = manifold_faces[face_1][(corner_1 + 1) % 3];
                if f0_a == f1_b && f0_b == f1_a {
                    let n0 = face_normals[face_0];
                    let n1 = face_normals[face_1];
                    let (normal, _) = normalize3(add3(n0, n1));
                    let (edge_dir, _) = normalize3(sub3(manifold_positions[f0_b], manifold_positions[f0_a]));
                    let sin_val = dot3(cross3(n0, n1), edge_dir);
                    let cos_val = dot3(n0, n1).clamp(-1.0, 1.0);
                    let signed_dihedral_deg = sin_val.atan2(cos_val).to_degrees();

                    let is_locked_interior =
                        !is_forced_seam && face_groups[face_0] == face_groups[face_1];

                    face_neighbors[face_0][corner_0] = Some(face_1);
                    face_neighbors[face_1][corner_1] = Some(face_0);

                    edges.push(UndirectedEdge {
                        vertex_a: va,
                        vertex_b: vb,
                        length,
                        midpoint,
                        normal,
                        signed_dihedral_deg,
                        is_boundary: false,
                        is_non_manifold: false,
                        is_forced_seam,
                        is_soft_seam,
                        is_locked_interior,
                        face_pair: Some((face_0, face_1)),
                    });
                    continue;
                }
            }
            {
                let (face_0, _) = incidents[0];
                let normal = face_normals[face_0];
                let orig_count = raw_edge_incidents.get(&orig_key).map_or(1, |vec| vec.len());
                edges.push(UndirectedEdge {
                    vertex_a: va,
                    vertex_b: vb,
                    length,
                    midpoint,
                    normal,
                    signed_dihedral_deg: 0.0,
                    is_boundary: true,
                    is_non_manifold: orig_count > 2,
                    is_forced_seam,
                    is_soft_seam,
                    is_locked_interior: false,
                    face_pair: None,
                });
            }
        }

        Self {
            original_positions,
            original_faces,
            positions: manifold_positions,
            faces: manifold_faces,
            manifold_to_original,
            face_edge_indices,
            face_neighbors,
            face_normals,
            face_areas,
            face_groups,
            edges,
            face_relaxed: Vec::new(),
        }
    }
}

pub fn parse_obj_str(contents: &str) -> Result<MeshInput, String> {
    let mut positions = Vec::new();
    let mut faces = Vec::new();
    for line in contents.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("v ") {
            let mut coords = [0.0f64; 3];
            let mut count = 0usize;
            for token in rest.split_whitespace() {
                if count < 3 {
                    coords[count] = token
                        .parse::<f64>()
                        .map_err(|err| format!("Bad vertex coordinate '{token}': {err}"))?;
                    count += 1;
                }
            }
            if count == 3 {
                positions.push(coords);
            }
        } else if let Some(rest) = trimmed.strip_prefix("f ") {
            let mut poly = Vec::new();
            for token in rest.split_whitespace() {
                let first = token.split('/').next().unwrap_or("");
                if first.is_empty() {
                    continue;
                }
                let raw_idx = first
                    .parse::<isize>()
                    .map_err(|err| format!("Bad face index '{token}': {err}"))?;
                let vert_idx = if raw_idx > 0 {
                    (raw_idx - 1) as usize
                } else {
                    (positions.len() as isize + raw_idx) as usize
                };
                poly.push(vert_idx);
            }
            if poly.len() >= 3 {
                for k in 1..(poly.len() - 1) {
                    faces.push([poly[0], poly[k], poly[k + 1]]);
                }
            }
        }
    }
    Ok(MeshInput {
        positions,
        faces,
        forced_seams: Vec::new(),
        soft_seams: Vec::new(),
        face_groups: Vec::new(),
    })
}

pub fn format_uv_obj(output: &crate::UvOutput) -> String {
    let mut text = String::with_capacity(output.positions.len() * 32 + output.face_positions.len() * 36);
    for pos in &output.positions {
        text.push_str(&format!("v {:.6} {:.6} {:.6}\n", pos[0], pos[1], pos[2]));
    }
    for uv in &output.uvs {
        text.push_str(&format!("vt {:.7} {:.7}\n", uv[0], uv[1]));
    }
    for (fv, ft) in output.face_positions.iter().zip(output.face_uvs.iter()) {
        text.push_str(&format!(
            "f {}/{} {}/{} {}/{}\n",
            fv[0] + 1,
            ft[0] + 1,
            fv[1] + 1,
            ft[1] + 1,
            fv[2] + 1,
            ft[2] + 1
        ));
    }
    text
}
