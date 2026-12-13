#![recursion_limit = "256"]

use std::fs;
use std::path::PathBuf;
use std::time::Instant;

use pancake_core::mesh::{format_uv_obj, parse_obj_str};
use pancake_core::{unwrap_and_pack, UnwrapConfig};

mod atlas;
mod quads;

const VERSION: &str = env!("CARGO_PKG_VERSION");

fn print_help() {
    println!(
        "PancakeUV {VERSION} — Flatten any 3D mesh into clean, upright, stacked UV sheets.\n\
         \n\
         USAGE:\n\
         \tpancake <input.obj> -o <output.obj> [OPTIONS]\n\
         \tpancake --input <in.obj> --output <out.obj> [OPTIONS]\n\
         \tpancake --atlas-in <file|-> --atlas-out <file|-|fd:N> [--threads N]\n\
         \n\
         OPTIONS:\n\
         \t-o, --output <path>        Output UV-mapped OBJ path\n\
         \t-i, --input <path>         Input OBJ path\n\
         \t--res <px>                 Target atlas resolution (default: 2048)\n\
         \t--margin-px <px>           Single-sided gutter between islands (default: 10)\n\
         \t--panel-mode <mode>        auto | hard | soft | off (default: auto)\n\
         \t--no-stack                 Disable symmetry & repeated-instance UV stacking\n\
         \t--sd-limit <val>           Max symmetric Dirichlet distortion (default: 5.5)\n\
         \t--zip-max-faces <n>        Max face count for parallel seam zipping (default: 1200)\n\
         \t--stats <path.json>        Write detailed JSON receipt & timing metrics\n\
         \t--threads <n>              Override Rayon worker thread count\n\
         \t--raw                      Run core unwrapper only (skip stacking & upright atlas pack)\n\
         \t-h, --help                 Show this help message\n\
         \t-V, --version              Show version"
    );
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() <= 1 || args.iter().any(|a| a == "-h" || a == "--help") {
        print_help();
        return;
    }
    if args.iter().any(|a| a == "-V" || a == "--version") {
        println!("pancake {VERSION}");
        return;
    }
    if args.iter().any(|arg| arg == "--atlas-in") {
        std::process::exit(atlas::run_cli(&args));
    }

    let mut input_path: Option<PathBuf> = None;
    let mut output_path: Option<PathBuf> = None;
    let mut stats_path: Option<PathBuf> = None;
    let mut seams_path: Option<PathBuf> = None;
    let mut raw_mode = false;
    let mut threads = 0usize;
    let mut atlas_cfg = atlas::io::AtlasConfig {
        emit_maps: false,
        ..atlas::io::AtlasConfig::default()
    };
    let mut core_cfg = UnwrapConfig::default();

    let mut index = 1usize;
    while index < args.len() {
        match args[index].as_str() {
            "-i" | "--input" => {
                index += 1;
                input_path = args.get(index).map(PathBuf::from);
            }
            "-o" | "--output" => {
                index += 1;
                output_path = args.get(index).map(PathBuf::from);
            }
            "--stats" => {
                index += 1;
                stats_path = args.get(index).map(PathBuf::from);
            }
            "--seams" => {
                index += 1;
                seams_path = args.get(index).map(PathBuf::from);
            }
            "--margin-px" => {
                index += 1;
                if let Some(val) = args.get(index) {
                    if let Ok(v) = val.parse::<f64>() {
                        atlas_cfg.margin_px = v;
                        core_cfg.margin_px = v.round().max(0.0) as usize;
                    }
                }
            }
            "--res" => {
                index += 1;
                if let Some(val) = args.get(index) {
                    if let Ok(v) = val.parse::<usize>() {
                        atlas_cfg.res = v;
                        core_cfg.resolution = v;
                    }
                }
            }
            "--panel-mode" => {
                index += 1;
                if let Some(val) = args.get(index) {
                    atlas_cfg.panel_mode = val.clone();
                }
            }
            "--no-stack" => {
                atlas_cfg.stack_instances = false;
            }
            "--sd-limit" => {
                index += 1;
                if let Some(val) = args.get(index) {
                    if let Ok(v) = val.parse::<f64>() {
                        atlas_cfg.sd_limit = v;
                        core_cfg.sd_limit = v;
                    }
                }
            }
            "--zip-max-faces" => {
                index += 1;
                if let Some(val) = args.get(index) {
                    if let Ok(v) = val.parse::<usize>() {
                        atlas_cfg.zip_max_faces = v;
                    }
                }
            }
            "--crease-deg" => {
                index += 1;
                if let Some(val) = args.get(index) {
                    if let Ok(v) = val.parse::<f64>() {
                        atlas_cfg.crease_deg = v;
                        core_cfg.crease_deg = v;
                    }
                }
            }
            "--cone-pin-deg" => {
                index += 1;
                if let Some(val) = args.get(index) {
                    if let Ok(v) = val.parse::<f64>() {
                        atlas_cfg.cone_pin_deg = v;
                        core_cfg.cone_pin_deg = v;
                    }
                }
            }
            "--merge-below" => {
                index += 1;
                if let Some(val) = args.get(index) {
                    if let Ok(v) = val.parse::<usize>() {
                        atlas_cfg.merge_below = v;
                        core_cfg.merge_below = v;
                    }
                }
            }
            "--no-weld" => {
                core_cfg.weld_positions = false;
            }
            "--threads" => {
                index += 1;
                threads = args.get(index).and_then(|v| v.parse().ok()).unwrap_or(0);
            }
            "--raw" => {
                raw_mode = true;
            }
            other if !other.starts_with('-') && input_path.is_none() => {
                input_path = Some(PathBuf::from(other));
            }
            other => {
                eprintln!("Unknown argument: {other}\nRun `pancake --help` for usage.");
                std::process::exit(2);
            }
        }
        index += 1;
    }

    if threads > 0 {
        let _ = rayon::ThreadPoolBuilder::new().num_threads(threads).build_global();
    }

    let in_path = input_path.unwrap_or_else(|| {
        eprintln!("Missing input OBJ file. Run `pancake --help` for usage.");
        std::process::exit(2);
    });
    let out_path = output_path.unwrap_or_else(|| {
        let stem = in_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("output");
        in_path.with_file_name(format!("{stem}_uv.obj"))
    });

    let t_start = Instant::now();
    let obj_text = fs::read_to_string(&in_path).unwrap_or_else(|err| {
        eprintln!("Failed to read {}: {err}", in_path.display());
        std::process::exit(1);
    });
    let mut mesh_input = parse_obj_str(&obj_text).unwrap_or_else(|err| {
        eprintln!("Failed to parse {}: {err}", in_path.display());
        std::process::exit(1);
    });

    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            let _ = fs::create_dir_all(parent);
        }
    }

    if raw_mode || seams_path.is_some() {
        if let Some(sp) = seams_path {
            let txt = fs::read_to_string(&sp).unwrap_or_else(|err| {
                eprintln!("Failed to read seams {}: {err}", sp.display());
                std::process::exit(1);
            });
            for line in txt.lines() {
                let parts: Vec<&str> = line.split_whitespace().collect();
                if parts.len() >= 2 {
                    if let (Ok(a), Ok(b)) = (parts[0].parse::<usize>(), parts[1].parse::<usize>()) {
                        mesh_input.forced_seams.push([a, b]);
                    }
                }
            }
        }
        quads::pair_coplanar_quads(&mut mesh_input);
        let (uv_output, mut stats) = unwrap_and_pack(&mesh_input, &core_cfg).unwrap_or_else(|err| {
            eprintln!("Unwrap failed on {}: {err}", in_path.display());
            std::process::exit(1);
        });
        stats.runtime_ms = t_start.elapsed().as_secs_f64() * 1000.0;
        fs::write(&out_path, format_uv_obj(&uv_output)).unwrap_or_else(|err| {
            eprintln!("Failed to write {}: {err}", out_path.display());
            std::process::exit(1);
        });
        if let Some(s_path) = stats_path {
            if let Some(parent) = s_path.parent() {
                if !parent.as_os_str().is_empty() {
                    let _ = fs::create_dir_all(parent);
                }
            }
            let _ = fs::write(&s_path, serde_json::to_string_pretty(&stats).unwrap());
        }
        eprintln!(
            "PancakeUV (raw): {} charts | pack scale {:.3} | {:.1} ms -> {}",
            stats.chart_count,
            stats.pack_scale,
            stats.runtime_ms,
            out_path.display()
        );
        return;
    }

    // Default: Full PancakeUV atlas pipeline (stacking + auto-panels + seam zipping + upright pack).
    let read_ms = t_start.elapsed().as_secs_f64() * 1000.0;
    let atlas_in = atlas::atlas_input_from_mesh(&mesh_input, atlas_cfg);
    let output = atlas::pipeline::run(&atlas_in, read_ms).unwrap_or_else(|err| {
        eprintln!("PancakeUV failed on {}: {err}", in_path.display());
        std::process::exit(1);
    });
    let obj_out = atlas::format_atlas_obj(&atlas_in, &output);
    fs::write(&out_path, obj_out).unwrap_or_else(|err| {
        eprintln!("Failed to write {}: {err}", out_path.display());
        std::process::exit(1);
    });
    if let Some(s_path) = stats_path {
        if let Some(parent) = s_path.parent() {
            if !parent.as_os_str().is_empty() {
                let _ = fs::create_dir_all(parent);
            }
        }
        let _ = fs::write(
            &s_path,
            serde_json::to_string_pretty(&output.receipt).unwrap(),
        );
    }
    let charts = output.receipt["charts"].as_u64().unwrap_or(0);
    let cov = output.receipt["coverage_pct"].as_f64().unwrap_or(0.0);
    let flips = output.receipt["flipped_tris"].as_u64().unwrap_or(0);
    let ov = output.receipt["overlap_px_2048"].as_u64().unwrap_or(0);
    let wall_ms = t_start.elapsed().as_secs_f64() * 1000.0;
    eprintln!(
        "PancakeUV: {charts} islands | {cov:.1}% cov | {flips} flips | {ov}px overlap | {wall_ms:.1} ms -> {}",
        out_path.display()
    );
}
