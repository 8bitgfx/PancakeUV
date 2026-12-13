<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/brand/wordmark-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/brand/wordmark-light.svg">
    <img alt="PancakeUV" src="assets/brand/wordmark-light.svg" height="68">
  </picture>
</p>

<p align="center">
  <strong>Flatten any 3D mesh into clean, upright, stacked UV sheets — in ~200 ms.</strong>
</p>

<p align="center">
  <a href="LICENSE"><img alt="License: AGPL-3.0 / Commercial" src="https://img.shields.io/badge/license-AGPL--3.0%20%7C%20Commercial-E89B2D?style=flat-square&labelColor=181411"></a>
  <img alt="Language: Rust" src="https://img.shields.io/badge/rust-2021-F6EFE2?style=flat-square&labelColor=181411">
  <img alt="Zero Overlap & Zero Flips" src="https://img.shields.io/badge/overlap%20%26%20flips-0-6CDA91?style=flat-square&labelColor=181411">
  <img alt="Speed: ~200ms" src="https://img.shields.io/badge/speed-~200%20ms-FFD866?style=flat-square&labelColor=181411">
</p>

<p align="center">
  <img src="assets/media/hero-flatten.gif" alt="PancakeUV flattening a 3D Ferrari mesh from 306 shredded islands into 27 clean upright islands in 223ms" width="880">
</p>

Automatic UV unwrappers usually force an ugly trade-off: **fast unwrappers** (Blender Smart UV, xatlas) shred your mesh into 300–6,000 tiny unpaintable shards, while **research optimizers** (UVgami / OptCuts) take 12–80 seconds per mesh and still tilt islands diagonally or time out.

**PancakeUV** is a standalone Rust UV engine that gives you artist-readable, upright, symmetry-stacked UV islands with **zero overlap, zero flipped triangles, and zero hand-marked seams** — at interactive speed.

---

## Visual Comparison

<p align="center">
  <img src="assets/media/compare-4way.png" alt="Side-by-side UV atlas comparison: PancakeUV vs Blender 5.1 Smart UV, UVgami (OptCuts), and xatlas" width="960">
</p>

| Mesh | **PancakeUV** | Blender 5.1 Smart UV | UVgami (OptCuts) | xatlas 0.0.11 |
|---|---:|---:|---:|---:|
| **Ferrari** (5.2K tris) | **27 isl** · 223 ms · **60.1%** | 630 isl · 41 ms · 16.9K px ov | 37 isl · 12.8 s · 55.5% | 306 isl · 479 ms · 42 px ov |
| **Spider** (6.8K tris) | **48 isl** · 185 ms · **68.6%** | 1,234 isl · 124 ms · 20 px ov | 86 isl · 80.3 s · 68.1% | 528 isl · 537 ms · 42.6% |
| **Soldier** (3.1K tris) | **60 isl** · 178 ms · **0 flips** | 1,489 isl · 126 ms · 35.4% | 74 isl · 11.6 s · 12 flips | 386 isl · 436 ms · 10.1K px ov |
| **Well** (8.5K tris) | **47 isl** · 215 ms · **74.4%** | 6,089 isl · 124 ms · 10.4% | TIMEOUT (>90 s) | 1,106 isl · 679 ms · 42.7% |
| **Barbarian** (6.5K tris) | **25 isl** · 208 ms · 64.4% | 998 isl · 110 ms · 38.1% | 32 isl · 13.8 s · 64.9% | 332 isl · 459 ms · 48.1% |
| **Stegosaurus** (1-shell) | **14 isl** · 314 ms · **0 err** | 1,186 isl · 121 ms · 37.4% | 15 isl · 15.8 s · 49.5% | 224 isl · 440 ms · 51.3% |

See [docs/benchmarks.md](docs/benchmarks.md) for the full 10-mesh suite (both 10 px safe margin and 4 px studio margin).

---

## Quick Start

Install from source (Rust 1.80+):

```bash
cargo install --path crates/pancake-cli
```

Flatten any `.obj` mesh into a clean upright UV atlas:

```bash
pancake model.obj -o model_uv.obj
```

### Common Flags

```bash
# Tighter 4px studio margin + JSON metrics receipt
pancake model.obj -o model_uv.obj --res 2048 --margin-px 4 --stats receipt.json

# Disable symmetry/instance stacking (unique UVs for baking lightmaps)
pancake model.obj -o model_uv.obj --no-stack

# Control shell panel mode: auto (default) | hard | soft | off
pancake model.obj -o model_uv.obj --panel-mode auto
```

For zero-copy DCC/engine bridges (Blender add-ons, Python, C++), `pancake` also exposes a little-endian binary IPC mode via `--atlas-in <file|-> --atlas-out <file|-|fd:N>`.

---

## Works Across Every Genre

<p align="center">
  <img src="assets/media/gallery-uvs.png" alt="PancakeUV UV atlases across vehicles, mechanical creatures, characters, and organic single-shell meshes" width="960">
</p>

- **Exact Symmetry & Instance Stacking** — Directed-halfedge BFS mesh isomorphism stacks identical and mirrored parts onto bit-identical UV footprints with `0 px` spillover.
- **Auto Hard-Surface vs. Organic Routing** — Hard-surface vehicles and props keep clean planar panels; welded organic meshes get soft seams closed by parallel seam zipping.
- **Slit-First Relaxation & SLIM** — Opens local distortion peaks with minimal darts instead of shattering meshes into hundreds of charts, while capping whole-mesh texel-density spread.
- **Dead-Level Upright Packing** — Procrustes 3D-to-2D alignment keeps hero islands upright and level, packed by a parallel multi-start `u64` bitboard packer with guaranteed gutters.

---

## Pipeline Overview

```mermaid
flowchart TD
    A["Raw 3D Mesh"] --> B["Exact Symmetry & Instance Stacking"]
    B --> C["Hard-Surface vs. Organic Classifier"]
    C --> D["Slit-First Relaxation, SLIM & Parallel Seam Zipping"]
    D --> E["Procrustes Upright Alignment"]
    E --> F["Multi-Start u64 Bitboard Packer"]
    F --> G["Strict-Interior Validation (0 Flips, 0 Overlap)"]
```

Read [ARCHITECTURE.md](ARCHITECTURE.md) for the crate layout and module-by-module guide.

---

## License

PancakeUV is dual-licensed under **AGPL-3.0-only** and a **Commercial License**:

- **Personal, indie, research & open-source use:** Free under [AGPL-3.0-only](LICENSE) (including open-source Blender plugins and local artist workflows).
- **Proprietary software & closed-source SaaS:** Requires a commercial license — see [COMMERCIAL-LICENSE.md](COMMERCIAL-LICENSE.md).

Third-party notices and attributions are listed in [THIRD_PARTY_NOTICES.txt](THIRD_PARTY_NOTICES.txt).
