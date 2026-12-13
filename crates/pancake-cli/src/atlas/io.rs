//! Binary atlas I/O (little-endian, no text parsing).
//!
//! Input:  `b"FATL"`, u32 version (1), u32 json_len, JSON `AtlasConfig`, then
//!         `vw` f64[nv*3], `fw` i32[nf*3], `fn` f32[nf*3], `comp_id` i32[nf],
//!         and `stack_lock` i32[n_comp] when `has_stack_lock`.
//! Output: `b"FATO"`, u32 version (1), u32 json_len, JSON receipt, then
//!         `uv_img` f32[nf*6], `chart_of_face` i32[nf], `primary_of_face` i32[nf],
//!         `is_primary_face` u8[nf], and when `emit_maps`: `strict_fmap` i32[res*res],
//!         `fmap` i32[res*res], `b1_map` f32[res*res], `b2_map` f32[res*res].

use serde::{Deserialize, Serialize};
use std::io::Write;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct AtlasConfig {
    pub nv: usize,
    pub nf: usize,
    pub n_comp: usize,
    pub has_stack_lock: bool,
    /// Atlas resolution for rasterization and every pixel metric.
    pub res: usize,
    /// Single-sided gutter between islands, in texels of `res`.
    pub margin_px: f64,
    /// Bitboard cell size in texels (2 at 2K = 1024x1024 board, 16 u64 per row).
    pub pack_cell_px: usize,
    pub sd_limit: f64,
    pub crease_deg: f64,
    pub cone_pin_deg: f64,
    pub merge_below: usize,
    pub rays_per_edge: usize,
    pub auto_panel_split_pct: f64,
    /// Opt-in: when auto-panels fire, PancakeUV also unwraps the mesh without them (in parallel) and
    /// keeps that panel-free pelt when it needs at most this fraction of the panel layout's
    /// islands and stays within the texel-density and defect gates. Costs a second PancakeUV run on
    /// panel meshes. 0 (default) = always keep the panels; 0.75 is a sensible "clear win" bar.
    pub panel_keep_ratio: f64,
    pub stack_instances: bool,
    pub stack_scale_lo: f64,
    pub stack_scale_hi: f64,
    pub stack_max_aniso: f64,
    /// A part below this share of total 3D area is "tiny": unfolds as one relaxed chart.
    pub tiny_part_area_share: f64,
    /// A part with fewer faces than this is tiny when also below `tiny_part_faces_max_share`.
    pub tiny_part_faces: usize,
    pub tiny_part_faces_max_share: f64,
    /// Minimum on-atlas pixel area of any visible chart (texel floor for small details).
    pub min_chart_px: f64,
    /// Floor for tiny charts no outside ray can see (still no sub-pixel dust, near-zero cost).
    pub hidden_chart_px: f64,
    pub max_floor_boost: f64,
    /// Total atlas share the floor may spend; the floor shrinks when the sum would exceed it.
    pub floor_budget_frac: f64,
    /// Charts above this area share (and not underside) stay strictly 0 deg.
    pub hero_area_share: f64,
    /// Charts above this area share (and not underside) may use 0 / 90 deg.
    pub medium_area_share: f64,
    /// Seam zipping: merge adjacent charts whose union (at most this many faces) unfolds
    /// cleanly with at most `zip_darts` interior darts. 0 turns zipping off.
    pub zip_max_faces: usize,
    /// Auto-panel seam mode for giant shells: "auto" (hard-surface shells get forced panel
    /// seams, organic shells soft ones that zipping may close), "hard", "soft" or "off".
    pub panel_mode: String,
    pub zip_darts: usize,
    /// Internal texel-density spread cap of a zipped chart.
    pub zip_td_cap: f64,
    pub emit_maps: bool,
}

impl Default for AtlasConfig {
    fn default() -> Self {
        Self {
            nv: 0,
            nf: 0,
            n_comp: 0,
            has_stack_lock: false,
            res: 2048,
            margin_px: 10.0,
            pack_cell_px: 2,
            sd_limit: 5.5,
            crease_deg: 180.0,
            cone_pin_deg: 50.0,
            merge_below: 75,
            rays_per_edge: 24,
            auto_panel_split_pct: 0.28,
            panel_keep_ratio: 0.0,
            stack_instances: true,
            stack_scale_lo: 0.72,
            stack_scale_hi: 1.38,
            stack_max_aniso: 1.65,
            tiny_part_area_share: 0.0025,
            tiny_part_faces: 60,
            tiny_part_faces_max_share: 0.02,
            min_chart_px: 400.0,
            hidden_chart_px: 64.0,
            max_floor_boost: 48.0,
            floor_budget_frac: 0.08,
            hero_area_share: 0.02,
            medium_area_share: 0.004,
            zip_max_faces: 1200,
            panel_mode: "auto".to_string(),
            zip_darts: 4,
            zip_td_cap: 1.70,
            emit_maps: true,
        }
    }
}

pub struct AtlasInput {
    pub cfg: AtlasConfig,
    pub vw: Vec<[f64; 3]>,
    pub fw: Vec<[u32; 3]>,
    pub fnrm: Vec<[f64; 3]>,
    pub comp_id: Vec<u32>,
    /// Per-component stack-group lock (empty = all free). Parts stack only with equal locks;
    /// a lock below -1 never stacks.
    pub stack_lock: Vec<i32>,
}

struct Cursor<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn take(&mut self, len: usize, what: &str) -> Result<&'a [u8], String> {
        if self.pos + len > self.bytes.len() {
            return Err(format!(
                "truncated input reading {what}: need {len} bytes at {}, have {}",
                self.pos,
                self.bytes.len()
            ));
        }
        let out = &self.bytes[self.pos..self.pos + len];
        self.pos += len;
        Ok(out)
    }
    fn u32(&mut self, what: &str) -> Result<u32, String> {
        let b = self.take(4, what)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }
}

pub fn parse_input(bytes: &[u8]) -> Result<AtlasInput, String> {
    let mut cur = Cursor { bytes, pos: 0 };
    if cur.take(4, "magic")? != b"FATL" {
        return Err("bad magic (expected FATL)".into());
    }
    let version = cur.u32("version")?;
    if version != 1 {
        return Err(format!("unsupported version {version}"));
    }
    let json_len = cur.u32("json_len")? as usize;
    let json = cur.take(json_len, "json")?;
    let cfg: AtlasConfig =
        serde_json::from_slice(json).map_err(|err| format!("bad config JSON: {err}"))?;
    let (nv, nf) = (cfg.nv, cfg.nf);
    if nv == 0 || nf == 0 {
        return Err("mesh has no vertices or faces".into());
    }

    let vw_b = cur.take(nv * 24, "vw")?;
    let vw: Vec<[f64; 3]> = vw_b
        .chunks_exact(24)
        .map(|c| {
            let f = |o: usize| f64::from_le_bytes(c[o..o + 8].try_into().unwrap());
            [f(0), f(8), f(16)]
        })
        .collect();
    let fw_b = cur.take(nf * 12, "fw")?;
    let mut fw = Vec::with_capacity(nf);
    for c in fw_b.chunks_exact(12) {
        let g = |o: usize| i32::from_le_bytes(c[o..o + 4].try_into().unwrap());
        let tri = [g(0), g(4), g(8)];
        if tri.iter().any(|&v| v < 0 || v as usize >= nv) {
            return Err(format!("face {} references a vertex outside 0..{nv}", fw.len()));
        }
        fw.push([tri[0] as u32, tri[1] as u32, tri[2] as u32]);
    }
    let fn_b = cur.take(nf * 12, "fn")?;
    let fnrm: Vec<[f64; 3]> = fn_b
        .chunks_exact(12)
        .map(|c| {
            let g = |o: usize| f32::from_le_bytes(c[o..o + 4].try_into().unwrap()) as f64;
            [g(0), g(4), g(8)]
        })
        .collect();
    let cid_b = cur.take(nf * 4, "comp_id")?;
    let mut comp_id = Vec::with_capacity(nf);
    for c in cid_b.chunks_exact(4) {
        let v = i32::from_le_bytes(c.try_into().unwrap());
        if v < 0 {
            return Err("negative comp_id".into());
        }
        comp_id.push(v as u32);
    }
    let n_comp_seen = comp_id.iter().copied().max().unwrap_or(0) as usize + 1;
    let mut stack_lock = Vec::new();
    if cfg.has_stack_lock {
        let n_comp = cfg.n_comp.max(n_comp_seen);
        let lb = cur.take(n_comp * 4, "stack_lock")?;
        stack_lock = lb
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
            .collect();
    }
    Ok(AtlasInput {
        cfg,
        vw,
        fw,
        fnrm,
        comp_id,
        stack_lock,
    })
}

pub struct AtlasMaps {
    pub strict: Vec<i32>,
    pub fmap: Vec<i32>,
    pub b1: Vec<f32>,
    pub b2: Vec<f32>,
}

pub struct AtlasOutput {
    pub receipt: serde_json::Value,
    pub uv_img: Vec<[[f32; 2]; 3]>,
    pub chart_of_face: Vec<i32>,
    pub primary_of_face: Vec<i32>,
    pub is_primary: Vec<u8>,
    pub maps: Option<AtlasMaps>,
}

/// Plain-old-data element types that may be written as raw little-endian bytes.
trait Pod: Copy {}
impl Pod for i32 {}
impl Pod for f32 {}
impl Pod for u8 {}
impl Pod for [[f32; 2]; 3] {}

#[cfg(target_endian = "little")]
fn pod_bytes<T: Pod>(values: &[T]) -> &[u8] {
    // SAFETY: `T` is restricted to padding-free plain-old-data (`i32`, `f32`, `u8` and arrays of
    // `f32`) whose in-memory bytes on a little-endian target are exactly their LE encoding.
    unsafe { std::slice::from_raw_parts(values.as_ptr() as *const u8, std::mem::size_of_val(values)) }
}

pub fn write_output<W: Write>(writer: &mut W, output: &mut AtlasOutput) -> std::io::Result<()> {
    let json = serde_json::to_vec(&output.receipt).map_err(std::io::Error::other)?;
    writer.write_all(b"FATO")?;
    writer.write_all(&1u32.to_le_bytes())?;
    writer.write_all(&(json.len() as u32).to_le_bytes())?;
    writer.write_all(&json)?;
    writer.write_all(pod_bytes(&output.uv_img))?;
    writer.write_all(pod_bytes(&output.chart_of_face))?;
    writer.write_all(pod_bytes(&output.primary_of_face))?;
    writer.write_all(pod_bytes(&output.is_primary))?;
    if let Some(maps) = &output.maps {
        writer.write_all(pod_bytes(&maps.strict))?;
        writer.write_all(pod_bytes(&maps.fmap))?;
        writer.write_all(pod_bytes(&maps.b1))?;
        writer.write_all(pod_bytes(&maps.b2))?;
    }
    Ok(())
}
