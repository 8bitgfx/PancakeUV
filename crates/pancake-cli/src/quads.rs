use pancake_core::MeshInput;

/// Pairs coplanar triangles that share their longest edge (quad diagonals) into `face_groups`,
/// so PancakeUV's distortion splits never sawtooth across a quad. Forced seams are never paired.
pub fn pair_coplanar_quads(mesh_input: &mut MeshInput) {
    if mesh_input.face_groups.is_empty() && !mesh_input.faces.is_empty() {
        let n_f = mesh_input.faces.len();
        let mut normals = vec![[0.0_f64; 3]; n_f];
        let mut edge_faces: std::collections::HashMap<(usize, usize), Vec<usize>> = std::collections::HashMap::new();
        for (fi, f) in mesh_input.faces.iter().enumerate() {
            let p0 = mesh_input.positions[f[0]];
            let p1 = mesh_input.positions[f[1]];
            let p2 = mesh_input.positions[f[2]];
            let e1 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
            let e2 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
            let n = [
                e1[1] * e2[2] - e1[2] * e2[1],
                e1[2] * e2[0] - e1[0] * e2[2],
                e1[0] * e2[1] - e1[1] * e2[0],
            ];
            let l = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
            if l > 1e-12 {
                normals[fi] = [n[0] / l, n[1] / l, n[2] / l];
            }
            for k in 0..3 {
                let a = f[k];
                let b = f[(k + 1) % 3];
                let key = if a < b { (a, b) } else { (b, a) };
                edge_faces.entry(key).or_default().push(fi);
            }
        }
        let mut forced_set: std::collections::HashSet<(usize, usize)> = std::collections::HashSet::new();
        for &[a, b] in mesh_input.forced_seams.iter().chain(mesh_input.soft_seams.iter()) {
            forced_set.insert(if a < b { (a, b) } else { (b, a) });
        }
        let mut pairs: Vec<(f64, usize, usize)> = Vec::new();
        let cos_coplanar = 8.0_f64.to_radians().cos();
        for (&(a, b), fs) in &edge_faces {
            if fs.len() == 2 && !forced_set.contains(&(a, b)) {
                let (fa, fb) = (fs[0], fs[1]);
                let d = normals[fa][0] * normals[fb][0] + normals[fa][1] * normals[fb][1] + normals[fa][2] * normals[fb][2];
                if d >= cos_coplanar {
                    let pa = mesh_input.positions[a];
                    let pb = mesh_input.positions[b];
                    let len = ((pa[0] - pb[0]).powi(2) + (pa[1] - pb[1]).powi(2) + (pa[2] - pb[2]).powi(2)).sqrt();
                    pairs.push((len, fa, fb));
                }
            }
        }
        // Prefer longest shared edge (quad diagonal!)
        // Ties break on face ids so the grouping never depends on HashMap iteration order.
        pairs.sort_by(|x, y| {
            y.0.partial_cmp(&x.0)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(x.1.cmp(&y.1))
                .then(x.2.cmp(&y.2))
        });
        let mut groups = vec![u32::MAX; n_f];
        let mut gid = 0u32;
        for (_, fa, fb) in pairs {
            if groups[fa] == u32::MAX && groups[fb] == u32::MAX {
                groups[fa] = gid;
                groups[fb] = gid;
                gid += 1;
            }
        }
        for fi in 0..n_f {
            if groups[fi] == u32::MAX {
                groups[fi] = gid;
                gid += 1;
            }
        }
        mesh_input.face_groups = groups;
    }
}
