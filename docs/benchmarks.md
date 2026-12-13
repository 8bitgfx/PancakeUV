# Benchmarks

All measurements below were verified with an independent strict-interior 2048² UV rasterizer checking every triangle for flipped winding, strict-interior pixel overlap, stacked twin spillover, minimum gutter clearance, and area-weighted texel-density spread (`p95 / p05` across all faces).

## Head-to-Head vs. Blender 5.1, UVgami & xatlas (6 Meshes)

Settings:
- **PancakeUV:** default studio atlas (`--res 2048 --margin-px 10`), end-to-end wall time including stacking, orientation, packing, and validation.
- **Blender 5.1 Smart UV:** `bpy.ops.uv.smart_project(angle_limit=66°, margin_method='SCALED', island_margin=0.002)` timed inside Blender 5.1.2.
- **UVgami (OptCuts):** OptCuts 1.27 + packing at 10 px / 2K margin, 90 s timeout.
- **xatlas 0.0.11:** default pack at 10 px / 2K margin.

| Mesh | PancakeUV | Blender 5.1 Smart UV | UVgami (OptCuts) | xatlas 0.0.11 |
|---|---:|---:|---:|---:|
| **Ferrari** (5.2K tris) | **27 isl** · 223 ms · **60.1%** · 0 err | 630 isl · 41 ms · 45.3% · **16,871px ov** | 37 isl · 12.8 s · 55.5% · 0 err | 306 isl · 479 ms · 52.0% · **42px ov** |
| **Spider** (6.8K tris) | **48 isl** · 185 ms · **68.6%** · 0 err | 1,234 isl · 124 ms · 33.0% · **20px ov** | 86 isl · 80.3 s · 68.1% · 0 err | 528 isl · 537 ms · 42.6% · 0 err |
| **Soldier** (3.1K tris) | **60 isl** · 178 ms · 65.4% · **0 flips** | 1,489 isl · 126 ms · 35.4% · 0 err | 74 isl · 11.6 s · 67.3% · **12 flips** | 386 isl · 436 ms · 52.1% · **10,070px ov** |
| **Well** (8.5K tris) | **47 isl** · 215 ms · **74.4%** · 0 err | 6,089 isl · 124 ms · 10.4% · 0 err | **TIMEOUT (>90 s)** | 1,106 isl · 679 ms · 42.7% · 0 err |
| **Barbarian** (6.5K tris) | **25 isl** · 208 ms · 64.4% · 0 err | 998 isl · 110 ms · 38.1% · 0 err | 32 isl · 13.8 s · 64.9% · 0 err | 332 isl · 459 ms · 48.1% · 0 err |
| **Stegosaurus** (1-shell) | **14 isl** · 314 ms · 46.5% · 0 err | 1,186 isl · 121 ms · 37.4% · 0 err | 15 isl · 15.8 s · 49.5% · 0 err | 224 isl · 440 ms · 51.3% · 0 err |

## Full 10-Mesh Suite (10 px Safe Margin vs. 4 px Studio Margin)

Every mesh passes **10/10 hard geometric gates**: `0` flips, `0 px` overlap, `0 px` stacked twin spillover, `0` sub-50px dust shards, and whole-mesh texel-density spread `<= 1.70×`.

| Mesh | Type | Islands | 10 px Cov | 4 px Cov | TD Spread | Median Wall Time | Gates |
|---|---|---:|---:|---:|---:|---:|:---:|
| Ferrari | Hard-surface vehicle | 27 | 60.1% | 61.5% | 1.26× | 227 ms | PASS |
| Spider | Multi-part creature | 48 | 68.6% | 72.6% | 1.38× | 177 ms | PASS |
| Soldier | Character + gear | 60 | 65.4% | 67.4% | 1.45× | 176 ms | PASS |
| Well | Modular architecture | 47 | 74.4% | 77.0% | 1.68× | 210 ms | PASS |
| Barbarian | Stylized character | 25 | 64.4% | 67.5% | 1.65× | 196 ms | PASS |
| Stegosaurus | 1-shell organic dino | 14 | 46.5% | 48.3% | 1.29× | 309 ms | PASS |
| Mech | Hard-surface robot | 35 | 66.7% | 69.3% | 1.56× | 208 ms | PASS |
| Spaceship | Hard-surface craft | 22 | 67.5% | 69.3% | 1.26× | 144 ms | PASS |
| Tank | Multi-part military | 58 | 65.5% | 68.6% | 1.25× | 225 ms | PASS |
| Bell Tower | 990-part architecture | 120 | 65.2% | 66.7% | 1.70× | 229 ms | PASS |
