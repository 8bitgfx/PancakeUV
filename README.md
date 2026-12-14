<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/brand/wordmark-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/brand/wordmark-light.svg">
    <img alt="PancakeUV" src="assets/brand/wordmark-light.svg" width="340">
  </picture>
</p>

<p align="center">
  Automatic UV unwrapping that an artist can actually paint on.<br>
  Upright, stacked, overlap-free islands in about 200 ms. No seams to mark.
</p>

<p align="center">
  <a href="LICENSE"><img alt="License: AGPL-3.0 or commercial" src="https://img.shields.io/badge/license-AGPL--3.0%20%7C%20commercial-E89B2D?style=flat-square"></a>
  <img alt="Rust 1.80+" src="https://img.shields.io/badge/rust-1.80%2B-57606a?style=flat-square">
  <img alt="Version 0.1.0" src="https://img.shields.io/badge/version-0.1.0-57606a?style=flat-square">
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="#how-it-compares">How it compares</a> ·
  <a href="#how-it-works">How it works</a> ·
  <a href="docs/benchmarks.md">Benchmarks</a> ·
  <a href="ARCHITECTURE.md">Architecture</a>
</p>

<p align="center">
  <img src="assets/media/hero-flatten.gif" alt="PancakeUV flattening a Ferrari mesh from 306 shredded islands into 27 clean upright islands in 223 ms" width="880">
</p>

## Quick start

```bash
cargo install --path crates/pancake-cli
pancake model.obj -o model_uv.obj
```

That's it. `pancake` reads an `.obj`, finds the seams itself and writes the mesh back with a packed 0–1 UV atlas.

| Flag | What it does |
|---|---|
| `--res 2048` | Atlas resolution the margins are measured against |
| `--margin-px 4` | Gutter between islands, in pixels (default 10) |
| `--stats receipt.json` | Write a JSON report: islands, coverage, timing, checks |
| `--no-stack` | Give every part its own UVs instead of stacking twins (for lightmap baking) |
| `--panel-mode auto` | Shell handling: `auto` (default), `hard`, `soft` or `off` |

Building a Blender add-on or engine bridge? `--atlas-in <file\|-> --atlas-out <file\|-\|fd:N>` switches to a little-endian binary IPC mode, so no `.obj` round trip.

## How it compares

Fast unwrappers shred a mesh into hundreds of unpaintable shards. Research optimizers make clean charts but take 10–80 seconds and still leave islands tilted. PancakeUV aims for the clean result at the fast speed.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/media/compare-dark.png">
    <source media="(prefers-color-scheme: light)" srcset="assets/media/compare-light.png">
    <img alt="UV atlases for the same Ferrari and Spider meshes from PancakeUV, Blender 5.1 Smart UV, UVgami and xatlas, with island counts and times" src="assets/media/compare-light.png" width="960">
  </picture>
</p>

<details>
<summary><b>All six meshes</b>: islands and wall time, 2048² atlas, 10 px margin</summary>
<br>

| Mesh | PancakeUV | Blender 5.1 Smart UV | UVgami (OptCuts) | xatlas 0.0.11 |
|---|---|---|---|---|
| Ferrari · 5.2K tris | **27** · 223 ms | 630 · 41 ms · *overlaps* | 37 · 12.8 s | 306 · 479 ms · *overlaps* |
| Spider · 6.8K tris | **48** · 185 ms | 1,234 · 124 ms · *overlaps* | 86 · 80.3 s | 528 · 537 ms |
| Soldier · 3.1K tris | **60** · 178 ms | 1,489 · 126 ms | 74 · 11.6 s · *12 flips* | 386 · 436 ms · *overlaps* |
| Well · 8.5K tris | **47** · 215 ms | 6,089 · 124 ms | *timed out at 90 s* | 1,106 · 679 ms |
| Barbarian · 6.5K tris | **25** · 208 ms | 998 · 110 ms | 32 · 13.8 s | 332 · 459 ms |
| Stegosaurus · 1 shell | **14** · 314 ms | 1,186 · 121 ms | 15 · 15.8 s | 224 · 440 ms |

</details>

Every PancakeUV result has zero flipped triangles and zero overlapping pixels, checked by an independent rasterizer. Coverage, texel density and the full 10-mesh suite are in [docs/benchmarks.md](docs/benchmarks.md).

## How it works

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/media/gallery-dark.png">
    <source media="(prefers-color-scheme: light)" srcset="assets/media/gallery-light.png">
    <img alt="PancakeUV atlases for a vehicle, a mechanical creature, a character and a single-shell organic mesh" src="assets/media/gallery-light.png" width="960">
  </picture>
</p>

```mermaid
flowchart TD
    A[".obj mesh"] --> B["Stack mirrored and repeated parts"]
    B --> C["Route shells: hard-surface or organic"]
    C --> D["Slit-first relax + SLIM"]
    D --> E["Turn islands upright"]
    E --> F["Pack with exact gutters"]
    F --> G["Raster check: 0 flips, 0 overlap"]
    G --> H["UV atlas + JSON receipt"]
```

**Symmetry and instance stacking.** Mirrored and repeated parts are matched by mesh isomorphism and stacked onto identical UV footprints, so you paint a wheel once.

**Hard-surface and organic routing.** Vehicles and props keep clean planar panels. Welded organic meshes get soft seams, closed again by parallel seam zipping.

**Slit-first relaxation.** Distortion peaks are opened with small darts instead of cutting the mesh into hundreds of charts, then relaxed with SLIM while keeping texel density even across the mesh.

**Upright packing.** Hero islands are aligned to their 3D orientation so they sit level, then packed by a parallel multi-start bitboard packer with guaranteed gutters.

The crate layout and a module-by-module guide are in [ARCHITECTURE.md](ARCHITECTURE.md).

## License

PancakeUV is dual-licensed.

- **[AGPL-3.0-only](LICENSE)**, free for personal, indie, research and open-source use, including open-source Blender add-ons and local artist workflows.
- **[Commercial license](COMMERCIAL-LICENSE.md)** for proprietary software and closed-source SaaS.

Third-party notices are in [THIRD_PARTY_NOTICES.txt](THIRD_PARTY_NOTICES.txt). Contributions are welcome, see [CONTRIBUTING.md](CONTRIBUTING.md).
