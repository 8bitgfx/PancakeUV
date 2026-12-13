use std::cmp::Ordering;

#[derive(Debug, Clone, Copy)]
struct BvhNode {
    bounds_min: [f32; 3],
    bounds_max: [f32; 3],
    left: u32,
    right: u32,
    start: u32,
    count: u32,
}

#[derive(Debug, Clone, Copy)]
struct BvhTriangle {
    vertex_a: [f32; 3],
    edge_ab: [f32; 3],
    edge_ac: [f32; 3],
}

#[derive(Debug, Clone)]
pub struct TriangleBvh {
    nodes: Vec<BvhNode>,
    triangles: Vec<BvhTriangle>,
}

impl TriangleBvh {
    pub fn build(positions: &[[f64; 3]], faces: &[[usize; 3]]) -> Self {
        let mut raw_triangles = Vec::with_capacity(faces.len());
        let mut centroids = Vec::with_capacity(faces.len());
        let mut bounds = Vec::with_capacity(faces.len());
        let mut tri_order: Vec<usize> = (0..faces.len()).collect();

        for face in faces {
            let point_a = to_f32_point(positions[face[0]]);
            let point_b = to_f32_point(positions[face[1]]);
            let point_c = to_f32_point(positions[face[2]]);
            let box_min = [
                point_a[0].min(point_b[0]).min(point_c[0]),
                point_a[1].min(point_b[1]).min(point_c[1]),
                point_a[2].min(point_b[2]).min(point_c[2]),
            ];
            let box_max = [
                point_a[0].max(point_b[0]).max(point_c[0]),
                point_a[1].max(point_b[1]).max(point_c[1]),
                point_a[2].max(point_b[2]).max(point_c[2]),
            ];
            let centroid = [
                (point_a[0] + point_b[0] + point_c[0]) / 3.0,
                (point_a[1] + point_b[1] + point_c[1]) / 3.0,
                (point_a[2] + point_b[2] + point_c[2]) / 3.0,
            ];
            raw_triangles.push(BvhTriangle {
                vertex_a: point_a,
                edge_ab: sub3_f32(point_b, point_a),
                edge_ac: sub3_f32(point_c, point_a),
            });
            centroids.push(centroid);
            bounds.push((box_min, box_max));
        }

        let mut nodes = Vec::with_capacity(faces.len().max(1) * 2);
        if !faces.is_empty() {
            Self::build_node(&mut nodes, &mut tri_order, &centroids, &bounds, 0, faces.len());
        }

        let mut triangles = Vec::with_capacity(faces.len());
        for &tri_index in &tri_order {
            triangles.push(raw_triangles[tri_index]);
        }

        Self { nodes, triangles }
    }

    fn build_node(
        nodes: &mut Vec<BvhNode>,
        tri_order: &mut [usize],
        centroids: &[[f32; 3]],
        bounds: &[([f32; 3], [f32; 3])],
        start: usize,
        end: usize,
    ) -> usize {
        let mut bounds_min = [f32::INFINITY; 3];
        let mut bounds_max = [f32::NEG_INFINITY; 3];
        let mut centroid_min = [f32::INFINITY; 3];
        let mut centroid_max = [f32::NEG_INFINITY; 3];

        for &tri_index in &tri_order[start..end] {
            let (tri_min, tri_max) = bounds[tri_index];
            let centroid = centroids[tri_index];
            for axis in 0..3 {
                bounds_min[axis] = bounds_min[axis].min(tri_min[axis]);
                bounds_max[axis] = bounds_max[axis].max(tri_max[axis]);
                centroid_min[axis] = centroid_min[axis].min(centroid[axis]);
                centroid_max[axis] = centroid_max[axis].max(centroid[axis]);
            }
        }

        let node_index = nodes.len();
        let count = end - start;
        nodes.push(BvhNode {
            bounds_min,
            bounds_max,
            left: 0,
            right: 0,
            start: start as u32,
            count: count as u32,
        });

        if count <= 4 {
            return node_index;
        }

        let extents = [
            centroid_max[0] - centroid_min[0],
            centroid_max[1] - centroid_min[1],
            centroid_max[2] - centroid_min[2],
        ];
        let split_axis = if extents[0] >= extents[1] && extents[0] >= extents[2] {
            0
        } else if extents[1] >= extents[2] {
            1
        } else {
            2
        };

        if extents[split_axis] <= 1e-8 {
            return node_index;
        }

        let midpoint = start + count / 2;
        tri_order[start..end].select_nth_unstable_by(midpoint - start, |&left_tri, &right_tri| {
            centroids[left_tri][split_axis]
                .partial_cmp(&centroids[right_tri][split_axis])
                .unwrap_or(Ordering::Equal)
        });

        let left_child = Self::build_node(nodes, tri_order, centroids, bounds, start, midpoint);
        let right_child = Self::build_node(nodes, tri_order, centroids, bounds, midpoint, end);
        nodes[node_index].left = left_child as u32;
        nodes[node_index].right = right_child as u32;
        nodes[node_index].count = 0;
        node_index
    }

    pub fn intersects_any(
        &self,
        origin: [f32; 3],
        direction: [f32; 3],
        t_min: f32,
        t_max: f32,
    ) -> bool {
        if self.nodes.is_empty() {
            return false;
        }
        let inv_direction = [
            if direction[0].abs() > 1e-8 {
                1.0 / direction[0]
            } else {
                1e8_f32.copysign(direction[0])
            },
            if direction[1].abs() > 1e-8 {
                1.0 / direction[1]
            } else {
                1e8_f32.copysign(direction[1])
            },
            if direction[2].abs() > 1e-8 {
                1.0 / direction[2]
            } else {
                1e8_f32.copysign(direction[2])
            },
        ];

        let root = &self.nodes[0];
        if ray_hits_aabb_dist(origin, inv_direction, root.bounds_min, root.bounds_max, t_min, t_max)
            .is_none()
        {
            return false;
        }

        let mut stack = [0usize; 64];
        let mut stack_depth = 1usize;
        stack[0] = 0;

        while stack_depth > 0 {
            stack_depth -= 1;
            let node = &self.nodes[stack[stack_depth]];
            if node.count > 0 {
                let start = node.start as usize;
                let end = start + node.count as usize;
                for triangle in &self.triangles[start..end] {
                    if ray_hits_triangle_f32(origin, direction, *triangle, t_min, t_max) {
                        return true;
                    }
                }
            } else if stack_depth + 2 <= stack.len() {
                let left_index = node.left as usize;
                let right_index = node.right as usize;
                let left_node = &self.nodes[left_index];
                let right_node = &self.nodes[right_index];
                let left_t = ray_hits_aabb_dist(
                    origin,
                    inv_direction,
                    left_node.bounds_min,
                    left_node.bounds_max,
                    t_min,
                    t_max,
                );
                let right_t = ray_hits_aabb_dist(
                    origin,
                    inv_direction,
                    right_node.bounds_min,
                    right_node.bounds_max,
                    t_min,
                    t_max,
                );
                match (left_t, right_t) {
                    (Some(dist_left), Some(dist_right)) => {
                        if dist_left <= dist_right {
                            stack[stack_depth] = right_index;
                            stack[stack_depth + 1] = left_index;
                        } else {
                            stack[stack_depth] = left_index;
                            stack[stack_depth + 1] = right_index;
                        }
                        stack_depth += 2;
                    }
                    (Some(_), None) => {
                        stack[stack_depth] = left_index;
                        stack_depth += 1;
                    }
                    (None, Some(_)) => {
                        stack[stack_depth] = right_index;
                        stack_depth += 1;
                    }
                    (None, None) => {}
                }
            }
        }
        false
    }
}

#[inline]
fn to_f32_point(point: [f64; 3]) -> [f32; 3] {
    [point[0] as f32, point[1] as f32, point[2] as f32]
}

#[inline]
fn sub3_f32(point_a: [f32; 3], point_b: [f32; 3]) -> [f32; 3] {
    [
        point_a[0] - point_b[0],
        point_a[1] - point_b[1],
        point_a[2] - point_b[2],
    ]
}

#[inline]
fn dot3_f32(vec_a: [f32; 3], vec_b: [f32; 3]) -> f32 {
    vec_a[0] * vec_b[0] + vec_a[1] * vec_b[1] + vec_a[2] * vec_b[2]
}

#[inline]
fn cross3_f32(vec_a: [f32; 3], vec_b: [f32; 3]) -> [f32; 3] {
    [
        vec_a[1] * vec_b[2] - vec_a[2] * vec_b[1],
        vec_a[2] * vec_b[0] - vec_a[0] * vec_b[2],
        vec_a[0] * vec_b[1] - vec_a[1] * vec_b[0],
    ]
}

#[inline]
fn ray_hits_aabb_dist(
    origin: [f32; 3],
    inv_direction: [f32; 3],
    box_min: [f32; 3],
    box_max: [f32; 3],
    t_min: f32,
    t_max: f32,
) -> Option<f32> {
    let mut low = t_min;
    let mut high = t_max;
    for axis in 0..3 {
        let slab_a = (box_min[axis] - origin[axis]) * inv_direction[axis];
        let slab_b = (box_max[axis] - origin[axis]) * inv_direction[axis];
        let near = slab_a.min(slab_b);
        let far = slab_a.max(slab_b);
        low = low.max(near);
        high = high.min(far);
        if high < low {
            return None;
        }
    }
    Some(low)
}

#[inline]
fn ray_hits_triangle_f32(
    origin: [f32; 3],
    direction: [f32; 3],
    triangle: BvhTriangle,
    t_min: f32,
    t_max: f32,
) -> bool {
    let p_vec = cross3_f32(direction, triangle.edge_ac);
    let determinant = dot3_f32(triangle.edge_ab, p_vec);
    if determinant.abs() < 1e-8 {
        return false;
    }
    let inv_det = 1.0 / determinant;
    let t_vec = sub3_f32(origin, triangle.vertex_a);
    let bary_u = dot3_f32(t_vec, p_vec) * inv_det;
    if !(0.0..=1.0).contains(&bary_u) {
        return false;
    }
    let q_vec = cross3_f32(t_vec, triangle.edge_ab);
    let bary_v = dot3_f32(direction, q_vec) * inv_det;
    if bary_v < 0.0 || bary_u + bary_v > 1.0 {
        return false;
    }
    let hit_t = dot3_f32(triangle.edge_ac, q_vec) * inv_det;
    hit_t > t_min && hit_t < t_max
}
