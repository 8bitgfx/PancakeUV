# Contributing to PancakeUV

Contributions, bug reports, benchmark meshes, and DCC integrations (Blender, Godot, Unity, Unreal, Roblox Studio) are welcome.

## Development Setup

You only need a standard Rust toolchain (`rustup` stable, Rust 1.80+):

```bash
git clone https://github.com/8bitgfx/PancakeUV.git
cd PancakeUV
cargo test --workspace
cargo clippy --workspace --all-targets -- -D dead_code -D unused_imports
```

## Guidelines

- **Keep it clean and deterministic:** Avoid non-deterministic `HashMap` iteration order when assigning chart IDs, seams, or pack orderings.
- **No dead code or silent fallbacks:** Run `cargo clippy --workspace --all-targets` before opening a PR.
- **Verify geometric gates:** Any change to segmentation, parameterization, stacking, or packing must preserve `0` flipped triangles, `0 px` strict-interior overlap, and `0 px` stacked spillover across the test suite.
- **License:** Contributions are submitted under the repository's AGPL-3.0-only license (see [LICENSE](LICENSE)).
