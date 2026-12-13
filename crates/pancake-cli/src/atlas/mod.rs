//! PancakeUV atlas engine: the complete "3D mesh in, validated upright UV atlas out" pipeline.
//!
//! Pipeline stages (all timed in the output JSON receipt):
//! 1. Exact directed-halfedge isomorphism stacking of repeated / mirrored parts (`stack`),
//! 2. Automatic hard-surface vs. organic shell classification & panel seams (`panels`),
//! 3. Slit-first relaxation, distortion-bounded SLIM, and parallel seam zipping (`pancake_core`),
//! 4. Dead-level Procrustes upright island orientation (`orient`),
//! 5. Multi-start `u64` bitboard packing with 0/90/180/270 orientation classes (`pack`),
//! 6. Exact strict-interior rasterization and geometric validity verification (`raster`).

mod hash;
pub mod io;
pub mod orient;
pub mod pack;
pub mod panels;
pub mod pipeline;
pub mod raster;
pub mod stack;

use std::collections::{HashMap, VecDeque};
use std::fmt::Write as FmtWrite;
use std::io::{Read, Write};

use pancake_core::MeshInput;

/// Converts a parsed triangle mesh (`MeshInput`) into an `AtlasInput`, welding coincident
/// positions (e.g. split UV/normal seams in exported OBJs), filtering degenerate/duplicate
/// faces, and computing edge-connected component IDs + unit face normals automatically.
pub fn atlas_input_from_mesh(mesh: &MeshInput, mut cfg: io::AtlasConfig) -> io::AtlasInput {
    // Weld coincident vertices by quantized coordinates (~1e-5 of bounding diagonal) so OBJs
    // exported with split UV seams stay watertight for component grouping and stacking.
    let mut bmin = [f64::INFINITY; 3];
    let mut bmax = [f64::NEG_INFINITY; 3];
    for p in &mesh.positions {
        for a in 0..3 {
            bmin[a] = bmin[a].min(p[a]);
            bmax[a] = bmax[a].max(p[a]);
        }
    }
    let diag = ((bmax[0] - bmin[0]).powi(2)
        + (bmax[1] - bmin[1]).powi(2)
        + (bmax[2] - bmin[2]).powi(2))
    .sqrt()
    .max(1e-6);
    let inv_tol = 1e5 / diag;

    let mut vert_map: HashMap<(i64, i64, i64), u32> = HashMap::with_capacity(mesh.positions.len());
    let mut old_to_new: Vec<u32> = Vec::with_capacity(mesh.positions.len());
    let mut vw: Vec<[f64; 3]> = Vec::with_capacity(mesh.positions.len());
    for &p in &mesh.positions {
        let key = (
            (p[0] * inv_tol).round() as i64,
            (p[1] * inv_tol).round() as i64,
            (p[2] * inv_tol).round() as i64,
        );
        let idx = *vert_map.entry(key).or_insert_with(|| {
            let next = vw.len() as u32;
            vw.push(p);
            next
        });
        old_to_new.push(idx);
    }

    // Remap faces, dropping collapsed triangles and exact duplicate face triples.
    let mut seen_faces: HashMap<[u32; 3], ()> = HashMap::with_capacity(mesh.faces.len());
    let mut fw: Vec<[u32; 3]> = Vec::with_capacity(mesh.faces.len());
    let mut fnrm: Vec<[f64; 3]> = Vec::with_capacity(mesh.faces.len());
    for f in &mesh.faces {
        let a = old_to_new[f[0]];
        let b = old_to_new[f[1]];
        let c = old_to_new[f[2]];
        if a == b || b == c || c == a {
            continue;
        }
        let mut sorted = [a, b, c];
        sorted.sort_unstable();
        if seen_faces.insert(sorted, ()).is_some() {
            continue;
        }
        let p0 = vw[a as usize];
        let p1 = vw[b as usize];
        let p2 = vw[c as usize];
        let e1 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
        let e2 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
        let n = [
            e1[1] * e2[2] - e1[2] * e2[1],
            e1[2] * e2[0] - e1[0] * e2[2],
            e1[0] * e2[1] - e1[1] * e2[0],
        ];
        let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
        if len <= 1e-12 {
            continue;
        }
        fw.push([a, b, c]);
        fnrm.push([n[0] / len, n[1] / len, n[2] / len]);
    }
    let nv = vw.len();
    let nf = fw.len();

    // Group faces into edge-connected components so symmetry/instance stacking operates per part.
    let mut edge_to_faces: HashMap<(u32, u32), Vec<usize>> = HashMap::with_capacity(nf * 2);
    for (fi, f) in fw.iter().enumerate() {
        for k in 0..3 {
            let a = f[k];
            let b = f[(k + 1) % 3];
            let key = if a < b { (a, b) } else { (b, a) };
            edge_to_faces.entry(key).or_default().push(fi);
        }
    }

    let mut comp_id = vec![u32::MAX; nf];
    let mut n_comp = 0u32;
    let mut queue = VecDeque::new();
    for start in 0..nf {
        if comp_id[start] != u32::MAX {
            continue;
        }
        let cid = n_comp;
        n_comp += 1;
        comp_id[start] = cid;
        queue.push_back(start);
        while let Some(fi) = queue.pop_front() {
            let f = fw[fi];
            for k in 0..3 {
                let a = f[k];
                let b = f[(k + 1) % 3];
                let key = if a < b { (a, b) } else { (b, a) };
                if let Some(adj) = edge_to_faces.get(&key) {
                    for &nb in adj {
                        if comp_id[nb] == u32::MAX {
                            comp_id[nb] = cid;
                            queue.push_back(nb);
                        }
                    }
                }
            }
        }
    }

    cfg.nv = nv;
    cfg.nf = nf;
    cfg.n_comp = n_comp as usize;
    cfg.has_stack_lock = false;

    io::AtlasInput {
        cfg,
        vw,
        fw,
        fnrm,
        comp_id,
        stack_lock: Vec::new(),
    }
}

/// Formats an `AtlasOutput` back into a clean Wavefront OBJ with deduplicated UV coordinates.
pub fn format_atlas_obj(input: &io::AtlasInput, output: &io::AtlasOutput) -> String {
    let mut out = String::with_capacity(input.vw.len() * 32 + input.fw.len() * 48);
    out.push_str("# Unwrapped by PancakeUV (https://github.com/8bitgfx/PancakeUV)\n");
    for p in &input.vw {
        let _ = writeln!(out, "v {:.6} {:.6} {:.6}", p[0], p[1], p[2]);
    }
    // Deduplicate UV corners (converting image-space V-down to OBJ V-up).
    let mut uv_map: HashMap<(u32, u32), usize> = HashMap::with_capacity(input.fw.len() * 2);
    let mut uvs: Vec<[f32; 2]> = Vec::with_capacity(input.fw.len() * 2);
    let mut face_vt: Vec<[usize; 3]> = Vec::with_capacity(input.fw.len());

    for fi in 0..input.fw.len() {
        let mut vt_idx = [0usize; 3];
        for c in 0..3 {
            let [u, v_img] = output.uv_img[fi][c];
            let v = 1.0_f32 - v_img;
            let key = (u.to_bits(), v.to_bits());
            let idx = *uv_map.entry(key).or_insert_with(|| {
                let next = uvs.len() + 1;
                uvs.push([u, v]);
                next
            });
            vt_idx[c] = idx;
        }
        face_vt.push(vt_idx);
    }

    for uv in &uvs {
        let _ = writeln!(out, "vt {:.6} {:.6}", uv[0], uv[1]);
    }
    for (f, vt) in input.fw.iter().zip(face_vt.iter()) {
        let _ = writeln!(
            out,
            "f {}/{} {}/{} {}/{}",
            f[0] + 1,
            vt[0],
            f[1] + 1,
            vt[1],
            f[2] + 1,
            vt[2]
        );
    }
    out
}

/// Binary IPC mode: `pancake --atlas-in <file|-> --atlas-out <file|-|fd:N> [--threads N]`
pub fn run_cli(args: &[String]) -> i32 {
    let mut in_path: Option<String> = None;
    let mut out_path: Option<String> = None;
    let mut threads = 0usize;
    let mut index = 1usize;
    while index < args.len() {
        match args[index].as_str() {
            "--atlas-in" => {
                index += 1;
                in_path = args.get(index).cloned();
            }
            "--atlas-out" => {
                index += 1;
                out_path = args.get(index).cloned();
            }
            "--threads" => {
                index += 1;
                threads = args.get(index).and_then(|v| v.parse().ok()).unwrap_or(0);
            }
            other => {
                eprintln!("Unknown argument in atlas mode: {other}");
                return 2;
            }
        }
        index += 1;
    }
    let (Some(in_path), Some(out_path)) = (in_path, out_path) else {
        eprintln!("Atlas mode needs --atlas-in <file|-> and --atlas-out <file|->");
        return 2;
    };
    if threads > 0 {
        let _ = rayon::ThreadPoolBuilder::new().num_threads(threads).build_global();
    }

    let t_read = std::time::Instant::now();
    let mut bytes = Vec::new();
    let read_result = if in_path == "-" {
        std::io::stdin().lock().read_to_end(&mut bytes).map(|_| ())
    } else {
        std::fs::read(&in_path).map(|data| bytes = data)
    };
    if let Err(err) = read_result {
        eprintln!("Failed to read atlas input {in_path}: {err}");
        return 1;
    }
    let input = match io::parse_input(&bytes) {
        Ok(input) => input,
        Err(err) => {
            eprintln!("Bad atlas input: {err}");
            return 1;
        }
    };
    drop(bytes);
    let read_ms = t_read.elapsed().as_secs_f64() * 1000.0;

    let mut output = match pipeline::run(&input, read_ms) {
        Ok(output) => output,
        Err(err) => {
            eprintln!("Atlas pipeline failed: {err}");
            return 1;
        }
    };

    let write_result = if let Some(fd_text) = out_path.strip_prefix("fd:") {
        write_to_fd(fd_text, &mut output)
    } else if out_path == "-" {
        let stdout = std::io::stdout();
        let mut lock = stdout.lock();
        io::write_output(&mut lock, &mut output).and_then(|_| lock.flush())
    } else {
        std::fs::File::create(&out_path).and_then(|file| {
            let mut writer = std::io::BufWriter::with_capacity(1 << 22, file);
            io::write_output(&mut writer, &mut output)?;
            writer.flush()
        })
    };
    if let Err(err) = write_result {
        eprintln!("Failed to write atlas output {out_path}: {err}");
        return 1;
    }
    0
}

/// Writes into an inherited file descriptor (e.g. a Linux memfd the caller maps zero-copy).
#[cfg(unix)]
fn write_to_fd(fd_text: &str, output: &mut io::AtlasOutput) -> std::io::Result<()> {
    use std::os::unix::io::FromRawFd;
    let fd: i32 = fd_text
        .parse()
        .map_err(|_| std::io::Error::other(format!("bad fd '{fd_text}'")))?;
    if fd < 3 {
        return Err(std::io::Error::other("refusing to write atlas output to a std stream fd"));
    }
    // SAFETY: the caller passed us ownership of an open, writable descriptor via `pass_fds`;
    // nothing else in this process uses it, and the File closes it exactly once on drop.
    let mut file = unsafe { std::fs::File::from_raw_fd(fd) };
    io::write_output(&mut file, output)?;
    file.flush()
}

#[cfg(not(unix))]
fn write_to_fd(_fd_text: &str, _output: &mut io::AtlasOutput) -> std::io::Result<()> {
    Err(std::io::Error::other("fd: output is only supported on unix"))
}
