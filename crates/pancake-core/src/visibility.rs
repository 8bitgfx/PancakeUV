#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::bvh::TriangleBvh;
use crate::mesh::{add3, cross3, normalize3, scale3, PreparedMesh};

pub fn fibonacci_hemisphere(ray_count: usize) -> Vec<[f64; 3]> {
    let golden_angle = std::f64::consts::PI * (3.0 - 5.0f64.sqrt());
    (0..ray_count)
        .map(|ray_index| {
            let offset = ray_index as f64 + 0.5;
            let u_frac = offset / ray_count as f64;
            let z_coord = (1.0 - u_frac).clamp(1e-6, 1.0).sqrt();
            let radius = u_frac.clamp(0.0, 1.0).sqrt();
            let phi = offset * golden_angle;
            [radius * phi.cos(), radius * phi.sin(), z_coord]
        })
        .collect()
}

pub fn compute_edge_visibility(mesh: &PreparedMesh, ray_count: usize) -> Vec<f64> {
    let bvh = TriangleBvh::build(&mesh.original_positions, &mesh.original_faces);
    let hemisphere = fibonacci_hemisphere(ray_count.max(1));

    let eval_edge = |edge: &crate::mesh::UndirectedEdge| -> f64 {
        let (normal, _) = normalize3(edge.normal);
        let reference = if normal[0].abs() < 0.8 {
            [1.0, 0.0, 0.0]
        } else {
            [0.0, 1.0, 0.0]
        };
        let (tangent_1, _) = normalize3(cross3(normal, reference));
        let tangent_2 = cross3(normal, tangent_1);
        let origin = add3(edge.midpoint, scale3(normal, 1e-4));
        let origin_f32 = [origin[0] as f32, origin[1] as f32, origin[2] as f32];

        let mut unoccluded = 0usize;
        for sample_dir in &hemisphere {
            let world_dir = add3(
                add3(scale3(tangent_1, sample_dir[0]), scale3(tangent_2, sample_dir[1])),
                scale3(normal, sample_dir[2]),
            );
            let dir_f32 = [world_dir[0] as f32, world_dir[1] as f32, world_dir[2] as f32];
            if !bvh.intersects_any(origin_f32, dir_f32, 1e-4_f32, 4.0_f32) {
                unoccluded += 1;
            }
        }
        unoccluded as f64 / hemisphere.len() as f64
    };

    #[cfg(feature = "parallel")]
    {
        mesh.edges.par_iter().map(eval_edge).collect()
    }
    #[cfg(not(feature = "parallel"))]
    {
        mesh.edges.iter().map(eval_edge).collect()
    }
}

pub fn compute_cut_costs(mesh: &PreparedMesh, visibilities: &[f64]) -> Vec<f64> {
    mesh.edges
        .iter()
        .zip(visibilities.iter())
        .map(|(edge, &visibility)| {
            let base_len = edge.length.max(1e-6);
            if edge.is_locked_interior {
                return 1e6 * base_len;
            }
            let vis_factor = 0.30 + 0.70 * visibility.clamp(0.0, 1.0);
            let abs_angle = edge.signed_dihedral_deg.abs();
            let crease_factor = if edge.is_boundary || edge.is_forced_seam {
                0.05
            } else if abs_angle >= 32.0 {
                0.14
            } else if edge.signed_dihedral_deg <= -12.0 {
                0.24
            } else if abs_angle >= 18.0 {
                0.48
            } else {
                1.20
            };
            base_len * vis_factor * crease_factor
        })
        .collect()
}
