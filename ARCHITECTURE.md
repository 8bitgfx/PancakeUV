# Architecture

PancakeUV is organized as a lean, three-crate Rust workspace with a strict separation between low-level UV math (`pancake-core`) and the high-level studio atlas pipeline (`pancake-cli`).

```mermaid
flowchart TD
    IN["Input Mesh (OBJ or Binary IPC)"] --> STACK["1. Symmetry & Instance Stacking (atlas/stack.rs)"]
    STACK --> PANELS["2. Hard-Surface vs. Organic Classifier (atlas/panels.rs)"]
    PANELS --> CORE["3. Slit-First Relaxation, SLIM & Seam Zipping (pancake-core)"]
    CORE --> ORIENT["4. Dead-Level Procrustes Orientation (atlas/orient.rs)"]
    ORIENT --> PACK["5. Multi-Start u64 Bitboard Packer (atlas/pack.rs)"]
    PACK --> VERIFY["6. Strict-Interior Raster & Validity Gate (atlas/raster.rs)"]
    VERIFY --> OUT["Clean Upright UV Atlas (OBJ / Binary + JSON Receipt)"]
```

## Workspace Layout

```text
crates/
├── pancake-core/          # Pure Rust UV parameterization library (optional Rayon parallelism)
│   └── src/
│       ├── lib.rs         # Public API: UnwrapConfig, unwrap_and_pack, unwrap_charts_ex
│       ├── mesh.rs        # OBJ parser/writer, position welding, half-edge topology
│       ├── bvh.rs         # Fast BVH for seam visibility raycasting
│       ├── visibility.rs  # Ambient edge visibility scoring (hides seams in creases/occlusions)
│       ├── segment.rs     # Cone-pinning, disk cutting, and small-chart merging
│       ├── relax.rs       # Slit-first relaxation (opens distortion peaks without splitting)
│       ├── parameterize.rs# Distortion-bounded SLIM solver with warm starts & border smoothing
│       ├── zip.rs         # Parallel seam zipping for organic pelts
│       ├── pack.rs        # Core skyline/box packer (used in --raw & WASM mode)
│       └── fast_hash.rs   # Deterministic fast hashing
├── pancake-cli/           # Standalone `pancake` binary & studio atlas pipeline
│   └── src/
│       ├── main.rs        # CLI flags, OBJ I/O, and binary IPC dispatcher
│       ├── quads.rs       # Coplanar quad-diagonal pairing (prevents sawtooth splits)
│       └── atlas/
│           ├── mod.rs     # Mesh-to-atlas conversion, OBJ formatting, binary IPC runner
│           ├── io.rs      # AtlasConfig defaults & zero-copy little-endian binary protocol
│           ├── stack.rs   # Directed-halfedge BFS mesh isomorphism (0px spillover twin stacking)
│           ├── panels.rs  # Hard-surface vs. organic classifier & auto-panel seams
│           ├── pipeline.rs# End-to-end orchestrator, texel-density guards, JSON timing receipt
│           ├── orient.rs  # Procrustes upright island alignment (0/90/180/270 classes)
│           ├── pack.rs    # Parallel multi-start u64 bitboard packer with exact gutters
│           ├── raster.rs  # Strict-interior triangle rasterizer & overlap/flip/spillover checks
│           └── hash.rs    # Geometric signature hashing for fast twin bucketing
└── pancake-wasm/          # Single-threaded WebAssembly bindings for browsers & Node.js
```

## Where to Edit Common Behaviors

| Want to change... | Edit this file |
|---|---|
| Default margin, resolution, distortion limit, or zip budget | [`crates/pancake-cli/src/atlas/io.rs`](crates/pancake-cli/src/atlas/io.rs) (`AtlasConfig::default`) |
| How repeated/mirrored parts stack (scale bounds, anisotropy) | [`crates/pancake-cli/src/atlas/stack.rs`](crates/pancake-cli/src/atlas/stack.rs) |
| Hard-surface vs. organic shell detection | [`crates/pancake-cli/src/atlas/panels.rs`](crates/pancake-cli/src/atlas/panels.rs) |
| Slit-first relaxation & distortion limits | [`crates/pancake-core/src/relax.rs`](crates/pancake-core/src/relax.rs) & [`parameterize.rs`](crates/pancake-core/src/parameterize.rs) |
| Parallel seam zipping on organic meshes | [`crates/pancake-core/src/zip.rs`](crates/pancake-core/src/zip.rs) |
| Upright orientation rules (hero / medium / underside classes) | [`crates/pancake-cli/src/atlas/orient.rs`](crates/pancake-cli/src/atlas/orient.rs) |
| Multi-start bitboard packing orderings & corner sweeps | [`crates/pancake-cli/src/atlas/pack.rs`](crates/pancake-cli/src/atlas/pack.rs) |

## Design Invariants

Every run enforces these invariants before emitting output:

- **Zero flipped UV triangles** (`signed_area > 0` across all islands).
- **Zero overlapping texels** at strict-interior 2048² pixel centers.
- **Zero stacked twin spillover** (mirrored/instanced parts share bit-identical UV footprints).
- **Deterministic output** — no `HashMap` iteration order leaks into seam placement, chart IDs, or packing.
