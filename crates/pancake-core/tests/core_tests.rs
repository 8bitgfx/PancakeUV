use pancake_core::{unwrap_and_pack, MeshInput, UnwrapConfig};

fn signed_area_2d(p0: [f64; 2], p1: [f64; 2], p2: [f64; 2]) -> f64 {
    0.5 * ((p1[0] - p0[0]) * (p2[1] - p0[1]) - (p2[0] - p0[0]) * (p1[1] - p0[1]))
}

fn assert_valid_uv_output(mesh: &MeshInput, max_charts: Option<usize>) {
    let config = UnwrapConfig::default();
    let (out, stats) = unwrap_and_pack(mesh, &config).expect("unwrap_and_pack should succeed");
    assert_eq!(out.face_positions.len(), mesh.faces.len());
    assert_eq!(out.face_uvs.len(), mesh.faces.len());
    assert!(stats.chart_count >= 1);
    if let Some(limit) = max_charts {
        assert!(
            stats.chart_count <= limit,
            "expected <= {limit} charts, got {}",
            stats.chart_count
        );
    }
    for uv in &out.uvs {
        assert!(uv[0].is_finite() && uv[1].is_finite());
        assert!(
            uv[0] >= -1e-6 && uv[0] <= 1.0 + 1e-6 && uv[1] >= -1e-6 && uv[1] <= 1.0 + 1e-6,
            "UV out of bounds: {uv:?}"
        );
    }
    for tri in &out.face_uvs {
        let area = signed_area_2d(out.uvs[tri[0]], out.uvs[tri[1]], out.uvs[tri[2]]);
        assert!(area > 1e-12, "Flipped or zero-area UV triangle: area={area}");
    }
}

#[test]
fn cube_unwraps_cleanly() {
    let positions = vec![
        [-1.0, -1.0, -1.0],
        [1.0, -1.0, -1.0],
        [1.0, 1.0, -1.0],
        [-1.0, 1.0, -1.0],
        [-1.0, -1.0, 1.0],
        [1.0, -1.0, 1.0],
        [1.0, 1.0, 1.0],
        [-1.0, 1.0, 1.0],
    ];
    let faces = vec![
        [0, 2, 1], [0, 3, 2],
        [4, 5, 6], [4, 6, 7],
        [0, 1, 5], [0, 5, 4],
        [2, 3, 7], [2, 7, 6],
        [0, 4, 7], [0, 7, 3],
        [1, 2, 6], [1, 6, 5],
    ];
    assert_valid_uv_output(
        &MeshInput {
            positions,
            faces,
            forced_seams: Vec::new(),
            soft_seams: Vec::new(),
            face_groups: Vec::new(),
        },
        Some(6),
    );
}

#[test]
fn torus_genus_1_unwraps_flip_free() {
    let major_steps = 16usize;
    let minor_steps = 12usize;
    let major_r = 0.7;
    let minor_r = 0.25;
    let mut positions = Vec::new();
    for i in 0..major_steps {
        let theta = 2.0 * std::f64::consts::PI * (i as f64) / (major_steps as f64);
        for j in 0..minor_steps {
            let phi = 2.0 * std::f64::consts::PI * (j as f64) / (minor_steps as f64);
            let radial = major_r + minor_r * phi.cos();
            positions.push([radial * theta.cos(), radial * theta.sin(), minor_r * phi.sin()]);
        }
    }
    let mut faces = Vec::new();
    for i in 0..major_steps {
        let next_i = (i + 1) % major_steps;
        for j in 0..minor_steps {
            let next_j = (j + 1) % minor_steps;
            let v00 = i * minor_steps + j;
            let v10 = next_i * minor_steps + j;
            let v11 = next_i * minor_steps + next_j;
            let v01 = i * minor_steps + next_j;
            faces.push([v00, v10, v11]);
            faces.push([v00, v11, v01]);
        }
    }
    assert_valid_uv_output(
        &MeshInput {
            positions,
            faces,
            forced_seams: Vec::new(),
            soft_seams: Vec::new(),
            face_groups: Vec::new(),
        },
        Some(8),
    );
}

#[test]
fn closed_octahedron_and_non_manifold_fin() {
    let positions = vec![
        [1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, -1.0],
        [0.5, 0.9, 0.5], // non-manifold fin apex
    ];
    let faces = vec![
        [0, 2, 4], [2, 1, 4], [1, 3, 4], [3, 0, 4],
        [2, 0, 5], [1, 2, 5], [3, 1, 5], [0, 3, 5],
        [0, 2, 6], // non-manifold fin attached to edge (0, 2)
    ];
    assert_valid_uv_output(
        &MeshInput {
            positions,
            faces,
            forced_seams: Vec::new(),
            soft_seams: Vec::new(),
            face_groups: Vec::new(),
        },
        None,
    );
}

#[test]
fn forced_seams_splits_smooth_mesh_along_requested_edges() {
    // Coplanar 2x2 quad grid (8 triangles, 0 deg dihedral angle everywhere).
    let mut positions = Vec::new();
    for row in 0..=2 {
        for col in 0..=2 {
            positions.push([col as f64, row as f64, 0.0]);
        }
    }
    let mut faces = Vec::new();
    for row in 0..2 {
        for col in 0..2 {
            let v00 = row * 3 + col;
            let v10 = row * 3 + col + 1;
            let v11 = (row + 1) * 3 + col + 1;
            let v01 = (row + 1) * 3 + col;
            faces.push([v00, v10, v11]);
            faces.push([v00, v11, v01]);
        }
    }
    // Force a seam strictly down the middle column x=1: edges (1, 4) and (4, 7).
    let mesh = MeshInput {
        positions,
        faces,
        forced_seams: vec![[1, 4], [4, 7]],
        soft_seams: Vec::new(),
        face_groups: Vec::new(),
    };
    let (out, stats) =
        unwrap_and_pack(&mesh, &UnwrapConfig::default()).expect("forced_seams unwrap should succeed");
    assert!(
        stats.chart_count >= 2,
        "expected forced center seam to split plane into >= 2 charts, got {}",
        stats.chart_count
    );
    for tri in &out.face_uvs {
        let area = signed_area_2d(out.uvs[tri[0]], out.uvs[tri[1]], out.uvs[tri[2]]);
        assert!(area > 1e-12, "Flipped triangle on forced_seams test: area={area}");
    }
}

#[test]
fn fast_mode_unwraps_flip_free() {
    let major_steps = 16usize;
    let minor_steps = 12usize;
    let major_r = 0.7;
    let minor_r = 0.25;
    let mut positions = Vec::new();
    for i in 0..major_steps {
        let theta = 2.0 * std::f64::consts::PI * (i as f64) / (major_steps as f64);
        for j in 0..minor_steps {
            let phi = 2.0 * std::f64::consts::PI * (j as f64) / (minor_steps as f64);
            let radial = major_r + minor_r * phi.cos();
            positions.push([radial * theta.cos(), radial * theta.sin(), minor_r * phi.sin()]);
        }
    }
    let mut faces = Vec::new();
    for i in 0..major_steps {
        let next_i = (i + 1) % major_steps;
        for j in 0..minor_steps {
            let next_j = (j + 1) % minor_steps;
            let v00 = i * minor_steps + j;
            let v10 = next_i * minor_steps + j;
            let v11 = next_i * minor_steps + next_j;
            let v01 = i * minor_steps + next_j;
            faces.push([v00, v10, v11]);
            faces.push([v00, v11, v01]);
        }
    }
    let mesh = MeshInput {
        positions,
        faces,
        forced_seams: Vec::new(),
        soft_seams: Vec::new(),
        face_groups: Vec::new(),
    };
    let config = UnwrapConfig {
        fast_mode: true,
        ..UnwrapConfig::default()
    };
    let (out, stats) = unwrap_and_pack(&mesh, &config).expect("fast_mode should succeed");
    assert!(stats.chart_count >= 1);
    for uv in &out.uvs {
        assert!(uv[0].is_finite() && uv[1].is_finite());
        assert!(uv[0] >= -1e-6 && uv[0] <= 1.0 + 1e-6 && uv[1] >= -1e-6 && uv[1] <= 1.0 + 1e-6);
    }
    for tri in &out.face_uvs {
        let area = signed_area_2d(out.uvs[tri[0]], out.uvs[tri[1]], out.uvs[tri[2]]);
        assert!(area > 1e-12, "Flipped triangle in fast_mode: area={area}");
    }
}

#[test]
fn face_groups_prevent_quad_diagonal_cuts() {
    let major_steps = 16usize;
    let minor_steps = 12usize;
    let major_r = 0.7;
    let minor_r = 0.25;
    let mut positions = Vec::new();
    for i in 0..major_steps {
        let theta = 2.0 * std::f64::consts::PI * (i as f64) / (major_steps as f64);
        for j in 0..minor_steps {
            let phi = 2.0 * std::f64::consts::PI * (j as f64) / (minor_steps as f64);
            let radial = major_r + minor_r * phi.cos();
            positions.push([radial * theta.cos(), radial * theta.sin(), minor_r * phi.sin()]);
        }
    }
    let mut faces = Vec::new();
    let mut face_groups = Vec::new();
    let mut quad_id = 0u32;
    for i in 0..major_steps {
        let next_i = (i + 1) % major_steps;
        for j in 0..minor_steps {
            let next_j = (j + 1) % minor_steps;
            let v00 = i * minor_steps + j;
            let v10 = next_i * minor_steps + j;
            let v11 = next_i * minor_steps + next_j;
            let v01 = i * minor_steps + next_j;
            faces.push([v00, v10, v11]);
            faces.push([v00, v11, v01]);
            face_groups.push(quad_id);
            face_groups.push(quad_id);
            quad_id += 1;
        }
    }
    let mesh = MeshInput {
        positions,
        faces: faces.clone(),
        forced_seams: Vec::new(),
        soft_seams: Vec::new(),
        face_groups: face_groups.clone(),
    };
    let (out, _) = unwrap_and_pack(&mesh, &UnwrapConfig::default())
        .expect("face_groups unwrap should succeed");

    for tri in &out.face_uvs {
        let area = signed_area_2d(out.uvs[tri[0]], out.uvs[tri[1]], out.uvs[tri[2]]);
        assert!(area > 1e-12, "Flipped triangle in face_groups test: area={area}");
    }
    for quad_index in 0..(faces.len() / 2) {
        let tri_a = quad_index * 2;
        let tri_b = quad_index * 2 + 1;
        // Shared diagonal vertices are v00 (tri_a[0] vs tri_b[0]) and v11 (tri_a[2] vs tri_b[1]).
        for (corner_a, corner_b) in [(0, 0), (2, 1)] {
            let uv_a = out.uvs[out.face_uvs[tri_a][corner_a]];
            let uv_b = out.uvs[out.face_uvs[tri_b][corner_b]];
            let dist = ((uv_a[0] - uv_b[0]).powi(2) + (uv_a[1] - uv_b[1]).powi(2)).sqrt();
            assert!(
                dist < 1e-6,
                "Quad {quad_index} diagonal split across UV charts: dist={dist}"
            );
        }
    }
}

fn cube_mesh() -> MeshInput {
    MeshInput {
        positions: vec![
            [-1.0, -1.0, -1.0],
            [1.0, -1.0, -1.0],
            [1.0, 1.0, -1.0],
            [-1.0, 1.0, -1.0],
            [-1.0, -1.0, 1.0],
            [1.0, -1.0, 1.0],
            [1.0, 1.0, 1.0],
            [-1.0, 1.0, 1.0],
        ],
        faces: vec![
            [0, 2, 1], [0, 3, 2],
            [4, 5, 6], [4, 6, 7],
            [0, 1, 5], [0, 5, 4],
            [2, 3, 7], [2, 7, 6],
            [0, 4, 7], [0, 7, 3],
            [1, 2, 6], [1, 6, 5],
        ],
        forced_seams: Vec::new(),
        soft_seams: Vec::new(),
        face_groups: Vec::new(),
    }
}

fn assert_uvs_finite_and_in_unit_square(uvs: &[[f64; 2]]) {
    for uv in uvs {
        assert!(uv[0].is_finite() && uv[1].is_finite(), "non-finite UV: {uv:?}");
        assert!(
            uv[0] >= -1e-6 && uv[0] <= 1.0 + 1e-6 && uv[1] >= -1e-6 && uv[1] <= 1.0 + 1e-6,
            "UV out of bounds: {uv:?}"
        );
    }
}

#[test]
fn non_finite_vertex_is_rejected_with_its_index() {
    for bad_coordinate in [f64::NAN, f64::INFINITY] {
        let mut mesh = cube_mesh();
        mesh.positions[5][1] = bad_coordinate;
        let error = unwrap_and_pack(&mesh, &UnwrapConfig::default()).unwrap_err();
        assert!(error.contains("Vertex 5"), "unexpected message: {error}");
    }
}

#[test]
fn out_of_range_indices_are_rejected() {
    let mut bad_face = cube_mesh();
    bad_face.faces[3] = [4, 6, 8];
    let error = unwrap_and_pack(&bad_face, &UnwrapConfig::default()).unwrap_err();
    assert!(error.contains("Face 3"), "unexpected message: {error}");

    let mut bad_seam = cube_mesh();
    bad_seam.forced_seams = vec![[0, 1], [2, 99]];
    let error = unwrap_and_pack(&bad_seam, &UnwrapConfig::default()).unwrap_err();
    assert!(error.contains("Forced seam 1"), "unexpected message: {error}");
}

#[test]
fn zero_area_faces_do_not_panic() {
    // Zero-size charts cannot be placed, so this is the case that reaches the grid fallback.
    let mesh = MeshInput {
        positions: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [3.0, 0.0, 0.0]],
        faces: vec![[0, 1, 2], [1, 2, 3]],
        forced_seams: Vec::new(),
        soft_seams: Vec::new(),
        face_groups: Vec::new(),
    };
    let (out, _) = unwrap_and_pack(&mesh, &UnwrapConfig::default())
        .expect("collinear faces should still return");
    assert_eq!(out.face_uvs.len(), 2);
    assert_uvs_finite_and_in_unit_square(&out.uvs);
}

#[test]
fn oversized_margin_still_returns_uvs_in_the_unit_square() {
    let config = UnwrapConfig {
        margin_px: 600,
        ..UnwrapConfig::default()
    };
    let (out, stats) = unwrap_and_pack(&cube_mesh(), &config)
        .expect("an oversized margin should not fail");
    assert_eq!(out.face_uvs.len(), 12);
    assert!(stats.chart_count >= 1);
    assert_uvs_finite_and_in_unit_square(&out.uvs);
}

#[test]
fn margin_scales_with_resolution() {
    let at_1024 = UnwrapConfig {
        margin_px: 16,
        ..UnwrapConfig::default()
    };
    let at_256 = UnwrapConfig {
        margin_px: 4,
        resolution: 256,
        ..UnwrapConfig::default()
    };
    let (wide, _) = unwrap_and_pack(&cube_mesh(), &at_1024).unwrap();
    let (scaled, _) = unwrap_and_pack(&cube_mesh(), &at_256).unwrap();
    assert_eq!(wide.uvs, scaled.uvs);
    let (narrow, _) = unwrap_and_pack(&cube_mesh(), &UnwrapConfig::default()).unwrap();
    assert_ne!(narrow.uvs, wide.uvs);
}

fn torus_mesh(major_steps: usize, minor_steps: usize) -> MeshInput {
    let major_radius = 0.7;
    let minor_radius = 0.25;
    let mut positions = Vec::new();
    for major_index in 0..major_steps {
        let theta = 2.0 * std::f64::consts::PI * (major_index as f64) / (major_steps as f64);
        for minor_index in 0..minor_steps {
            let phi = 2.0 * std::f64::consts::PI * (minor_index as f64) / (minor_steps as f64);
            let radial = major_radius + minor_radius * phi.cos();
            positions.push([radial * theta.cos(), radial * theta.sin(), minor_radius * phi.sin()]);
        }
    }
    let mut faces = Vec::new();
    for major_index in 0..major_steps {
        let next_major = (major_index + 1) % major_steps;
        for minor_index in 0..minor_steps {
            let next_minor = (minor_index + 1) % minor_steps;
            let corner_00 = major_index * minor_steps + minor_index;
            let corner_10 = next_major * minor_steps + minor_index;
            let corner_11 = next_major * minor_steps + next_minor;
            let corner_01 = major_index * minor_steps + next_minor;
            faces.push([corner_00, corner_10, corner_11]);
            faces.push([corner_00, corner_11, corner_01]);
        }
    }
    MeshInput {
        positions,
        faces,
        forced_seams: Vec::new(),
        soft_seams: Vec::new(),
        face_groups: Vec::new(),
    }
}

fn scaled_and_moved(mesh: &MeshInput, factor: f64, offset: f64) -> MeshInput {
    let mut moved = mesh.clone();
    for position in &mut moved.positions {
        for coordinate in position.iter_mut() {
            *coordinate = *coordinate * factor + offset;
        }
    }
    moved
}

#[test]
fn size_and_place_of_the_mesh_do_not_change_the_charts() {
    let reference_mesh = torus_mesh(48, 24);
    let config = UnwrapConfig::default();
    let (_, reference_stats) = unwrap_and_pack(&reference_mesh, &config).unwrap();

    for (factor, offset) in [(0.001, 0.0), (1000.0, 0.0), (1.0, 50.0), (0.001, 50.0)] {
        let variant_mesh = scaled_and_moved(&reference_mesh, factor, offset);
        let (variant_output, variant_stats) = unwrap_and_pack(&variant_mesh, &config).unwrap();
        // Rounding in the scale step can move a seam by a few edges on a mesh this regular, so
        // the count may differ by a chart or two. Before normalization the 0.001 case went
        // from 14 charts to 25.
        let allowed_drift = (reference_stats.chart_count / 4).max(2);
        assert!(
            variant_stats.chart_count.abs_diff(reference_stats.chart_count) <= allowed_drift,
            "chart count went from {} to {} at scale {factor}, offset {offset}",
            reference_stats.chart_count,
            variant_stats.chart_count
        );
        assert_eq!(
            variant_output.positions, variant_mesh.positions,
            "the output must carry the caller's positions, not the normalized ones"
        );
    }
}

#[test]
fn mesh_with_no_extent_does_not_panic() {
    let mesh = MeshInput {
        positions: vec![[2.0, 2.0, 2.0]; 3],
        faces: vec![[0, 1, 2]],
        forced_seams: Vec::new(),
        soft_seams: Vec::new(),
        face_groups: Vec::new(),
    };
    let (output, _) = unwrap_and_pack(&mesh, &UnwrapConfig::default()).unwrap();
    assert!(output.uvs.iter().flatten().all(|coordinate| coordinate.is_finite()));
}

/// A flat sheet of quads where every quad owns its four vertices, the way exporters write a
/// mesh that has one normal or one UV island per polygon.
fn sheet_with_private_vertices(quads_per_side: usize) -> MeshInput {
    let mut positions = Vec::new();
    let mut faces = Vec::new();
    for row in 0..quads_per_side {
        for column in 0..quads_per_side {
            let first_vertex = positions.len();
            let left = column as f64;
            let bottom = row as f64;
            positions.push([left, bottom, 0.0]);
            positions.push([left + 1.0, bottom, 0.0]);
            positions.push([left + 1.0, bottom + 1.0, 0.0]);
            positions.push([left, bottom + 1.0, 0.0]);
            faces.push([first_vertex, first_vertex + 1, first_vertex + 2]);
            faces.push([first_vertex, first_vertex + 2, first_vertex + 3]);
        }
    }
    MeshInput {
        positions,
        faces,
        forced_seams: Vec::new(),
        soft_seams: Vec::new(),
        face_groups: Vec::new(),
    }
}

#[test]
fn repeated_vertices_at_one_place_are_welded_into_one_chart() {
    let mesh = sheet_with_private_vertices(6);
    let (output, stats) = unwrap_and_pack(&mesh, &UnwrapConfig::default()).unwrap();
    assert_eq!(stats.chart_count, 1, "a flat welded sheet is one chart");
    assert_eq!(output.positions, mesh.positions);
    assert_eq!(output.face_positions, mesh.faces);
    assert_eq!(output.face_uvs.len(), mesh.faces.len());

    let unwelded_config = UnwrapConfig {
        weld_positions: false,
        ..UnwrapConfig::default()
    };
    let (_, unwelded_stats) = unwrap_and_pack(&mesh, &unwelded_config).unwrap();
    assert_eq!(unwelded_stats.chart_count, 36, "without welding every quad is its own chart");
}

#[test]
fn welding_keeps_a_face_whose_corners_share_one_place() {
    let mut mesh = sheet_with_private_vertices(2);
    let first_vertex = mesh.positions.len();
    mesh.positions.push([0.0, 0.0, 0.0]);
    mesh.positions.push([0.0, 0.0, 0.0]);
    mesh.positions.push([1.0, 0.0, 0.0]);
    mesh.faces.push([first_vertex, first_vertex + 1, first_vertex + 2]);
    let (output, _) = unwrap_and_pack(&mesh, &UnwrapConfig::default()).unwrap();
    assert_eq!(output.face_uvs.len(), mesh.faces.len());
    assert!(output.uvs.iter().flatten().all(|coordinate| coordinate.is_finite()));
}

#[test]
fn stacked_copies_of_one_face_unwrap_without_pairing() {
    let copy_count = 3000;
    let mut positions = Vec::with_capacity(copy_count * 3);
    let mut faces = Vec::with_capacity(copy_count);
    for copy_index in 0..copy_count {
        positions.push([0.0, 0.0, 0.0]);
        positions.push([1.0, 0.0, 0.0]);
        positions.push([0.0, 1.0, 0.0]);
        let first_vertex = copy_index * 3;
        faces.push([first_vertex, first_vertex + 1, first_vertex + 2]);
    }
    let mesh = MeshInput {
        positions,
        faces,
        forced_seams: Vec::new(),
        soft_seams: Vec::new(),
        face_groups: Vec::new(),
    };
    let (uv_output, stats) = unwrap_and_pack(&mesh, &UnwrapConfig::default()).expect("stacked copies unwrap");
    assert_eq!(stats.chart_count, copy_count);
    assert_eq!(uv_output.face_uvs.len(), copy_count);
}

/// Open spherical cap reaching `max_polar_deg` from the pole (a deep bowl), triangulated in
/// `rings` x `segments`.
fn spherical_cap(rings: usize, segments: usize, max_polar_deg: f64) -> MeshInput {
    let mut positions = vec![[0.0, 0.0, 1.0]];
    for ring in 1..=rings {
        let theta = max_polar_deg.to_radians() * ring as f64 / rings as f64;
        for seg in 0..segments {
            let phi = std::f64::consts::TAU * seg as f64 / segments as f64;
            positions.push([theta.sin() * phi.cos(), theta.sin() * phi.sin(), theta.cos()]);
        }
    }
    let at = |ring: usize, seg: usize| 1 + (ring - 1) * segments + seg % segments;
    let mut faces = Vec::new();
    for seg in 0..segments {
        faces.push([0, at(1, seg), at(1, seg + 1)]);
    }
    for ring in 1..rings {
        for seg in 0..segments {
            faces.push([at(ring, seg), at(ring + 1, seg), at(ring + 1, seg + 1)]);
            faces.push([at(ring, seg), at(ring + 1, seg + 1), at(ring, seg + 1)]);
        }
    }
    MeshInput { positions, faces, forced_seams: Vec::new(), soft_seams: Vec::new(), face_groups: Vec::new() }
}

#[test]
fn deep_bowl_unwraps_flip_free_with_even_texel_density() {
    // A bowl reaching 150 degrees from the pole cannot flatten without stretching: darts cut
    // in from the rim must bring it within the caps while it stays one chart.
    let mesh = spherical_cap(14, 40, 150.0);
    let config = UnwrapConfig::default();
    let (charts, stats) = pancake_core::unwrap_charts_ex(&mesh, &config, &[]).expect("unwrap");
    // Slit-first relaxation keeps the bowl one pelt: darts from the rim, no split.
    assert_eq!(stats.chart_count, 1, "the bowl should stay one chart");
    assert!(stats.slit_count >= 1, "the bowl should get darts");
    for chart in &charts {
        assert!(!chart.has_defects, "chart with flips or a self-overlapping border");
        assert!(chart.td_spread <= 2.4 + 1e-9, "uneven texel density {}", chart.td_spread);
        for face in &chart.disk.local_faces {
            let area = signed_area_2d(chart.uvs[face[0]], chart.uvs[face[1]], chart.uvs[face[2]]);
            assert!(area > 0.0, "flipped UV triangle");
        }
    }
    let covered: usize = charts.iter().map(|chart| chart.disk.global_faces.len()).sum();
    assert_eq!(covered, mesh.faces.len());
}

#[test]
fn flat_sheet_has_even_texel_density() {
    let mesh = sheet_with_private_vertices(6);
    let (charts, _) = pancake_core::unwrap_charts_ex(&mesh, &UnwrapConfig::default(), &[]).expect("unwrap");
    assert_eq!(charts.len(), 1);
    assert!((charts[0].td_spread - 1.0).abs() < 1e-2, "td_spread {}", charts[0].td_spread);
    assert_eq!(charts[0].slits, 0);
}
