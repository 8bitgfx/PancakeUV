use std::collections::HashMap;
use std::f64::consts::PI;
use std::hint::black_box;

use criterion::{criterion_group, criterion_main, Criterion};
use pancake_core::{unwrap_and_pack, MeshInput, UnwrapConfig};

fn unit_cube() -> MeshInput {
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
        [0, 2, 1],
        [0, 3, 2],
        [4, 5, 6],
        [4, 6, 7],
        [0, 1, 5],
        [0, 5, 4],
        [2, 3, 7],
        [2, 7, 6],
        [0, 4, 7],
        [0, 7, 3],
        [1, 2, 6],
        [1, 6, 5],
    ];
    MeshInput {
        positions,
        faces,
        forced_seams: Vec::new(),
        soft_seams: Vec::new(),
        face_groups: Vec::new(),
    }
}

fn torus(major_steps: usize, minor_steps: usize) -> MeshInput {
    let major_r = 0.7;
    let minor_r = 0.25;
    let mut positions = Vec::with_capacity(major_steps * minor_steps);
    for i in 0..major_steps {
        let theta = 2.0 * PI * (i as f64) / (major_steps as f64);
        for j in 0..minor_steps {
            let phi = 2.0 * PI * (j as f64) / (minor_steps as f64);
            let radial = major_r + minor_r * phi.cos();
            positions.push([radial * theta.cos(), radial * theta.sin(), minor_r * phi.sin()]);
        }
    }
    let mut faces = Vec::with_capacity(major_steps * minor_steps * 2);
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
    MeshInput {
        positions,
        faces,
        forced_seams: Vec::new(),
        soft_seams: Vec::new(),
        face_groups: Vec::new(),
    }
}

fn subdivided_octahedron(levels: usize) -> MeshInput {
    let mut positions = vec![
        [1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, -1.0],
    ];
    let mut faces = vec![
        [0, 2, 4],
        [2, 1, 4],
        [1, 3, 4],
        [3, 0, 4],
        [2, 0, 5],
        [1, 2, 5],
        [3, 1, 5],
        [0, 3, 5],
    ];

    for _ in 0..levels {
        let mut midpoints: HashMap<(usize, usize), usize> = HashMap::new();
        let mut next_faces = Vec::with_capacity(faces.len() * 4);
        let mut midpoint = |first: usize, second: usize, vertex_positions: &mut Vec<[f64; 3]>| -> usize {
            let edge_key = if first < second { (first, second) } else { (second, first) };
            if let Some(&vertex_index) = midpoints.get(&edge_key) {
                return vertex_index;
            }
            let pos_first = vertex_positions[first];
            let pos_second = vertex_positions[second];
            let mid_x = 0.5 * (pos_first[0] + pos_second[0]);
            let mid_y = 0.5 * (pos_first[1] + pos_second[1]);
            let mid_z = 0.5 * (pos_first[2] + pos_second[2]);
            let length = (mid_x * mid_x + mid_y * mid_y + mid_z * mid_z).sqrt();
            let vertex_index = vertex_positions.len();
            vertex_positions.push([mid_x / length, mid_y / length, mid_z / length]);
            midpoints.insert(edge_key, vertex_index);
            vertex_index
        };

        for [vertex_a, vertex_b, vertex_c] in faces {
            let edge_ab = midpoint(vertex_a, vertex_b, &mut positions);
            let edge_bc = midpoint(vertex_b, vertex_c, &mut positions);
            let edge_ca = midpoint(vertex_c, vertex_a, &mut positions);
            next_faces.push([vertex_a, edge_ab, edge_ca]);
            next_faces.push([edge_ab, vertex_b, edge_bc]);
            next_faces.push([edge_ca, edge_bc, vertex_c]);
            next_faces.push([edge_ab, edge_bc, edge_ca]);
        }
        faces = next_faces;
    }

    MeshInput {
        positions,
        faces,
        forced_seams: Vec::new(),
        soft_seams: Vec::new(),
        face_groups: Vec::new(),
    }
}

fn bench_unwrap(criterion: &mut Criterion) {
    let cube = unit_cube();
    let torus_16x12 = torus(16, 12);
    let torus_24x16 = torus(24, 16);
    let oct_subdiv2 = subdivided_octahedron(2);

    let default_config = UnwrapConfig::default();
    let fast_config = UnwrapConfig {
        fast_mode: true,
        ..Default::default()
    };

    criterion.bench_function("cube_unwrap", |bencher| {
        bencher.iter(|| {
            unwrap_and_pack(black_box(&cube), black_box(&default_config)).expect("cube unwrap")
        })
    });

    criterion.bench_function("torus_unwrap_16x12", |bencher| {
        bencher.iter(|| {
            unwrap_and_pack(black_box(&torus_16x12), black_box(&default_config))
                .expect("torus 16x12 unwrap")
        })
    });

    criterion.bench_function("torus_fast_24x16", |bencher| {
        bencher.iter(|| {
            unwrap_and_pack(black_box(&torus_24x16), black_box(&fast_config))
                .expect("torus 24x16 fast unwrap")
        })
    });

    criterion.bench_function("octahedron_subdiv2", |bencher| {
        bencher.iter(|| {
            unwrap_and_pack(black_box(&oct_subdiv2), black_box(&default_config))
                .expect("octahedron subdiv2 unwrap")
        })
    });
}

criterion_group!(benches, bench_unwrap);
criterion_main!(benches);
