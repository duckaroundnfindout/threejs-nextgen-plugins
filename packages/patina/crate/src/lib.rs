#![allow(dead_code)]
//! Patina: procedural PBR surface generator, raw WebAssembly (no wasm-bindgen).
//!
//! Exports (all buffers live in linear memory; JS copies results out and frees them):
//!   * `pt_material(kind, size, seed, params_ptr, n_params) -> ptr` — one tileable material,
//!     packed as header + 3 RGBA8 mip chains (see `img::finish`). Length via `pt_out_len()`.
//!   * `pt_noise3d(size, seed) -> ptr` — RGBA8 periodic macro-variation volume.
//!   * `pt_grime(...)` — weathering volume from world-space triangles (see `grime.rs`).
//!   * `pt_curvature(...)` — per-vertex convexity / cavity for indexed meshes.
//!   * `pt_decal_slot(slot, size, seed) -> ptr` — one slot of the procedural decal atlas.

mod decals;
mod geom;
mod grime;
mod img;
mod mats;
mod mats2;
mod mats3;
mod noise;

use noise::*;

static mut OUT_LEN: usize = 0;

#[no_mangle]
pub extern "C" fn alloc(size: usize) -> *mut u8 {
    let mut v = Vec::<u8>::with_capacity(size.max(1));
    let p = v.as_mut_ptr();
    core::mem::forget(v);
    p
}

#[no_mangle]
pub unsafe extern "C" fn dealloc(ptr: *mut u8, size: usize) {
    drop(Vec::from_raw_parts(ptr, 0, size.max(1)));
}

/// Length in bytes of the last buffer returned by a `pt_*` generator.
#[no_mangle]
pub extern "C" fn pt_out_len() -> usize {
    unsafe { OUT_LEN }
}

pub(crate) fn hand_out(v: Vec<u8>) -> *mut u8 {
    let mut v = v.into_boxed_slice();
    unsafe {
        OUT_LEN = v.len();
    }
    let p = v.as_mut_ptr();
    core::mem::forget(v);
    p
}

fn run_recipe(kind: u32, b: img::Band, p: &mats::P, seed: u32) -> img::Mat {
    match kind {
        0 => mats::asphalt(b, p, seed),
        1 => mats::concrete(b, p, seed),
        2 => mats::pavers(b, p, seed),
        3 => mats::brick(b, p, seed),
        4 => mats2::plaster(b, p, seed),
        5 => mats2::painted_metal(b, p, seed),
        6 => mats2::corrugated(b, p, seed),
        7 => mats2::rust(b, p, seed),
        8 => mats2::planks(b, p, seed),
        9 => mats2::tiles(b, p, seed),
        10 => mats2::gravel(b, p, seed),
        11 => mats2::grass(b, p, seed),
        12 => mats3::sand(b, p, seed),
        13 => mats3::dirt(b, p, seed),
        14 => mats3::rock(b, p, seed),
        15 => mats3::snow(b, p, seed),
        16 => mats3::mud(b, p, seed),
        _ => img::Mat::new(b, 1.0),
    }
}

/// Whole material in one call (single thread): header + 3 packed mip chains.
#[no_mangle]
pub unsafe extern "C" fn pt_material(kind: u32, size: u32, seed: u32, params: *const f32, n_params: u32) -> *mut u8 {
    let p = mats::P(core::slice::from_raw_parts(params, n_params as usize));
    let n = size as usize;
    hand_out(img::finish(run_recipe(kind, img::Band { n, y0: 0, y1: n }, &p, seed)))
}

/// Rows [y0, y1) of a material as raw float planes (see `img::band_bytes`), for parallel
/// generation across workers. Assemble the bands and call `pt_finish`.
#[no_mangle]
pub unsafe extern "C" fn pt_material_band(kind: u32, size: u32, seed: u32, params: *const f32, n_params: u32, y0: u32, y1: u32) -> *mut u8 {
    let p = mats::P(core::slice::from_raw_parts(params, n_params as usize));
    let b = img::Band { n: size as usize, y0: y0 as usize, y1: y1 as usize };
    hand_out(img::band_bytes(&run_recipe(kind, b, &p, seed)))
}

/// `planes`: 9 full n×n f32 planes (plane-major), `scalars`: 8 f32. Returns the packed blob.
#[no_mangle]
pub unsafe extern "C" fn pt_finish(size: u32, planes: *const f32, scalars: *const f32) -> *mut u8 {
    let n = size as usize;
    let pl = core::slice::from_raw_parts(planes, n * n * img::N_PLANES);
    let sc = core::slice::from_raw_parts(scalars, img::N_SCALARS);
    hand_out(img::finish(img::mat_from_planes(n, pl, sc)))
}

/// RGBA8 periodic volume, `size`³:
///   R = fBm with ~4 features per tile, G = fBm ~16, B = fBm ~64, A = Worley F1 ~8 cells.
/// Sampled in world space at a low frequency for macro variation (one fetch, no projection).
#[no_mangle]
pub extern "C" fn pt_noise3d(size: u32, seed: u32) -> *mut u8 {
    let n = size as usize;
    let mut out = vec![0u8; n * n * n * 4];
    let inv = 1.0 / n as f32;
    let fbm3 = |x: f32, y: f32, z: f32, p: i32, oct: u32, s: u32| {
        let mut sum = 0.0;
        let mut amp = 1.0;
        let mut norm = 0.0;
        let mut pp = p;
        for o in 0..oct {
            let f = pp as f32;
            sum += perlin3(x * f, y * f, z * f, pp, s.wrapping_add(o * 977)) * amp;
            norm += amp;
            amp *= 0.5;
            pp *= 2;
        }
        sum / norm
    };
    for z in 0..n {
        for y in 0..n {
            for x in 0..n {
                let (u, v, w) = ((x as f32 + 0.5) * inv, (y as f32 + 0.5) * inv, (z as f32 + 0.5) * inv);
                let r = fbm3(u, v, w, 4, 4, seed ^ 1);
                let g = fbm3(u, v, w, 8, 3, seed ^ 2);
                let b = fbm3(u, v, w, 16, 2, seed ^ 3);
                // 3D Worley F1 at 8 cells
                let c = 8i32;
                let (fx, fy, fz) = (u * c as f32, v * c as f32, w * c as f32);
                let (ix, iy, iz) = (fx.floor() as i32, fy.floor() as i32, fz.floor() as i32);
                let mut f1 = 9.0f32;
                for k in -1..=1 {
                    for j in -1..=1 {
                        for i in -1..=1 {
                            let h = h3(wrap(ix + i, c), wrap(iy + j, c), wrap(iz + k, c), seed ^ 4);
                            let px = (ix + i) as f32 + unit(h);
                            let py = (iy + j) as f32 + unit(hash(h ^ 1));
                            let pz = (iz + k) as f32 + unit(hash(h ^ 2));
                            let d = (px - fx) * (px - fx) + (py - fy) * (py - fy) + (pz - fz) * (pz - fz);
                            f1 = f1.min(d);
                        }
                    }
                }
                let o = ((z * n + y) * n + x) * 4;
                out[o] = img::u8n(r * 1.1 + 0.5);
                out[o + 1] = img::u8n(g * 1.2 + 0.5);
                out[o + 2] = img::u8n(b * 1.3 + 0.5);
                out[o + 3] = img::u8n(f1.sqrt());
            }
        }
    }
    hand_out(out)
}

/// Weathering volume. `tris`: world-space triangles (9 f32 each). `box`: minX minY minZ voxel
/// dims (nx ny nz as f32), voxel size, and options. Returns RGBA8 nx×ny×nz followed by 8 f32
/// calibration values (see grime.rs).
#[no_mangle]
pub unsafe extern "C" fn pt_grime(tris: *const f32, n_tris: u32, cfg: *const f32) -> *mut u8 {
    let t = core::slice::from_raw_parts(tris, n_tris as usize * 9);
    let c = core::slice::from_raw_parts(cfg, 16);
    hand_out(grime::bake(t, c))
}

/// Per-vertex convexity (+) / concavity (−) and local occlusion for an indexed mesh.
/// `pos`: n_verts × 3 f32, `nrm`: n_verts × 3, `idx`: n_idx u32. Writes 2 f32 per vertex to `out`.
#[no_mangle]
pub unsafe extern "C" fn pt_curvature(pos: *const f32, nrm: *const f32, n_verts: u32, idx: *const u32, n_idx: u32, radius: f32, out: *mut f32) {
    let p = core::slice::from_raw_parts(pos, n_verts as usize * 3);
    let nn = core::slice::from_raw_parts(nrm, n_verts as usize * 3);
    let ix = core::slice::from_raw_parts(idx, n_idx as usize);
    let o = core::slice::from_raw_parts_mut(out, n_verts as usize * 2);
    geom::curvature(p, nn, ix, radius, o);
}

/// One decal atlas slot (`size`²): RGBA8 albedo+alpha, then RGBA8 normal.xy+roughness+metal.
#[no_mangle]
pub extern "C" fn pt_decal_slot(slot: u32, size: u32, seed: u32) -> *mut u8 {
    hand_out(decals::slot(slot, size as usize, seed))
}
