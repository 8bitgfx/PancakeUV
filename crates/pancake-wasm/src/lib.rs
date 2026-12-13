use std::alloc::{alloc, dealloc, Layout};
use std::slice;

use pancake_core::{unwrap_and_pack, MeshInput, UnwrapConfig};

const HEADER_BYTES: usize = 20;

#[no_mangle]
pub extern "C" fn alloc_bytes(byte_len: usize) -> *mut u8 {
    let aligned_len = byte_len.max(1);
    let Ok(layout) = Layout::from_size_align(aligned_len, 8) else {
        return std::ptr::null_mut();
    };
    unsafe { alloc(layout) }
}

/// Frees a buffer previously allocated by [`alloc_bytes`].
///
/// # Safety
/// `buffer_pointer` must be either null or a pointer returned by [`alloc_bytes`] with the same `byte_len`.
#[no_mangle]
pub unsafe extern "C" fn free_bytes(buffer_pointer: *mut u8, byte_len: usize) {
    if buffer_pointer.is_null() {
        return;
    }
    let aligned_len = byte_len.max(1);
    if let Ok(layout) = Layout::from_size_align(aligned_len, 8) {
        unsafe { dealloc(buffer_pointer, layout) };
    }
}

fn write_error_buffer(message: &str) -> *mut u8 {
    let message_bytes = message.as_bytes();
    let total_byte_len = HEADER_BYTES + message_bytes.len();
    let output_pointer = alloc_bytes(total_byte_len);
    if output_pointer.is_null() {
        return std::ptr::null_mut();
    }
    let output_slice = unsafe { slice::from_raw_parts_mut(output_pointer, total_byte_len) };
    output_slice[0..4].copy_from_slice(&(total_byte_len as u32).to_le_bytes());
    output_slice[4..8].copy_from_slice(&1u32.to_le_bytes());
    output_slice[8..12].copy_from_slice(&0u32.to_le_bytes());
    output_slice[12..16].copy_from_slice(&0u32.to_le_bytes());
    output_slice[16..20].copy_from_slice(&(message_bytes.len() as u32).to_le_bytes());
    output_slice[HEADER_BYTES..].copy_from_slice(message_bytes);
    output_pointer
}

fn unwrap_pack_inner(
    positions_pointer: *const f32,
    vertex_count: usize,
    faces_pointer: *const u32,
    face_count: usize,
    forced_seams_pointer: *const u32,
    forced_seam_count: usize,
    face_groups_pointer: *const u32,
    face_group_count: usize,
    margin_px: u32,
    resolution: u32,
    sd_limit: f32,
    rays_per_edge: u32,
    fast_mode: u32,
) -> *mut u8 {
    if positions_pointer.is_null()
        || faces_pointer.is_null()
        || vertex_count == 0
        || face_count == 0
    {
        return write_error_buffer("Empty or null input mesh buffers");
    }

    let raw_positions = unsafe { slice::from_raw_parts(positions_pointer, vertex_count * 3) };
    let raw_faces = unsafe { slice::from_raw_parts(faces_pointer, face_count * 3) };

    let mut positions = Vec::with_capacity(vertex_count);
    for vertex_index in 0..vertex_count {
        let base = vertex_index * 3;
        positions.push([
            raw_positions[base] as f64,
            raw_positions[base + 1] as f64,
            raw_positions[base + 2] as f64,
        ]);
    }

    let mut faces = Vec::with_capacity(face_count);
    for face_index in 0..face_count {
        let base = face_index * 3;
        let vertex_a = raw_faces[base] as usize;
        let vertex_b = raw_faces[base + 1] as usize;
        let vertex_c = raw_faces[base + 2] as usize;
        if vertex_a >= vertex_count || vertex_b >= vertex_count || vertex_c >= vertex_count {
            return write_error_buffer(&format!(
                "Face {face_index} references a vertex outside 0..{vertex_count}"
            ));
        }
        faces.push([vertex_a, vertex_b, vertex_c]);
    }

    let mut forced_seams = Vec::with_capacity(forced_seam_count);
    if forced_seam_count > 0 && !forced_seams_pointer.is_null() {
        let raw_seams = unsafe { slice::from_raw_parts(forced_seams_pointer, forced_seam_count * 2) };
        for seam_index in 0..forced_seam_count {
            let base = seam_index * 2;
            let vertex_a = raw_seams[base] as usize;
            let vertex_b = raw_seams[base + 1] as usize;
            if vertex_a >= vertex_count || vertex_b >= vertex_count {
                return write_error_buffer(&format!(
                    "Forced seam {seam_index} references a vertex outside 0..{vertex_count}"
                ));
            }
            forced_seams.push([vertex_a, vertex_b]);
        }
    }

    let face_groups = if face_group_count == face_count && !face_groups_pointer.is_null() {
        let raw_groups = unsafe { slice::from_raw_parts(face_groups_pointer, face_group_count) };
        raw_groups.to_vec()
    } else {
        Vec::new()
    };

    let input = MeshInput {
        positions,
        faces,
        forced_seams,
        soft_seams: Vec::new(),
        face_groups,
    };
    let mut config = UnwrapConfig::default();
    if margin_px > 0 {
        config.margin_px = margin_px as usize;
    }
    if resolution >= 64 {
        config.resolution = resolution as usize;
    }
    if sd_limit > 1.0 && sd_limit.is_finite() {
        config.sd_limit = sd_limit as f64;
    }
    if rays_per_edge > 0 {
        config.rays_per_edge = rays_per_edge as usize;
    }
    config.fast_mode = fast_mode != 0;

    let (uv_output, stats) = match unwrap_and_pack(&input, &config) {
        Ok(outcome) => outcome,
        Err(error_message) => return write_error_buffer(&error_message),
    };

    let stats_json = serde_json::to_vec(&stats).unwrap_or_default();
    let uv_count = uv_output.uvs.len();
    let out_face_count = uv_output.face_uvs.len();
    let uvs_byte_len = uv_count * 2 * 4;
    let face_uvs_byte_len = out_face_count * 3 * 4;
    let total_byte_len = HEADER_BYTES + uvs_byte_len + face_uvs_byte_len + stats_json.len();

    let output_pointer = alloc_bytes(total_byte_len);
    if output_pointer.is_null() {
        return std::ptr::null_mut();
    }
    let output_slice = unsafe { slice::from_raw_parts_mut(output_pointer, total_byte_len) };

    output_slice[0..4].copy_from_slice(&(total_byte_len as u32).to_le_bytes());
    output_slice[4..8].copy_from_slice(&0u32.to_le_bytes());
    output_slice[8..12].copy_from_slice(&(uv_count as u32).to_le_bytes());
    output_slice[12..16].copy_from_slice(&(out_face_count as u32).to_le_bytes());
    output_slice[16..20].copy_from_slice(&(stats_json.len() as u32).to_le_bytes());

    let mut offset = HEADER_BYTES;
    for uv_coord in &uv_output.uvs {
        output_slice[offset..offset + 4].copy_from_slice(&(uv_coord[0] as f32).to_le_bytes());
        output_slice[offset + 4..offset + 8].copy_from_slice(&(uv_coord[1] as f32).to_le_bytes());
        offset += 8;
    }

    for triangle_uvs in &uv_output.face_uvs {
        output_slice[offset..offset + 4].copy_from_slice(&(triangle_uvs[0] as u32).to_le_bytes());
        output_slice[offset + 4..offset + 8]
            .copy_from_slice(&(triangle_uvs[1] as u32).to_le_bytes());
        output_slice[offset + 8..offset + 12]
            .copy_from_slice(&(triangle_uvs[2] as u32).to_le_bytes());
        offset += 12;
    }

    output_slice[offset..offset + stats_json.len()].copy_from_slice(&stats_json);
    output_pointer
}

#[no_mangle]
pub extern "C" fn unwrap_pack_f32(
    positions_pointer: *const f32,
    vertex_count: usize,
    faces_pointer: *const u32,
    face_count: usize,
    margin_px: u32,
    resolution: u32,
    sd_limit: f32,
) -> *mut u8 {
    unwrap_pack_inner(
        positions_pointer,
        vertex_count,
        faces_pointer,
        face_count,
        std::ptr::null(),
        0,
        std::ptr::null(),
        0,
        margin_px,
        resolution,
        sd_limit,
        0,
        0,
    )
}

#[no_mangle]
pub extern "C" fn unwrap_pack_v2_f32(
    positions_pointer: *const f32,
    vertex_count: usize,
    faces_pointer: *const u32,
    face_count: usize,
    forced_seams_pointer: *const u32,
    forced_seam_count: usize,
    face_groups_pointer: *const u32,
    face_group_count: usize,
    margin_px: u32,
    resolution: u32,
    sd_limit: f32,
    rays_per_edge: u32,
    fast_mode: u32,
) -> *mut u8 {
    unwrap_pack_inner(
        positions_pointer,
        vertex_count,
        faces_pointer,
        face_count,
        forced_seams_pointer,
        forced_seam_count,
        face_groups_pointer,
        face_group_count,
        margin_px,
        resolution,
        sd_limit,
        rays_per_edge,
        fast_mode,
    )
}
