#![allow(dead_code)]
//! Verdant: terrain + vegetation placement, raw WebAssembly (no wasm-bindgen).
//!
//! Exports (JS copies results out of linear memory):
//!   * `vd_terrain(n, size, seed, params, np, carve, nc, user, nu, rules, nr) -> 0` builds and keeps
//!     the terrain; fetch its buffers with `vd_buf(kind)` / `vd_buf_len(kind)`:
//!       0 heights f32 n², 1 normal RGBA8 n², 2 control RGBA8 n², 3 height mips f32,
//!       4 leaf min/max f32, 5 rule noise RGBA8 256².
//!   * `vd_scatter(params, np, cell) -> ptr` places one species on the kept terrain (occupancy is
//!     shared between calls until `vd_scatter_reset`). Layout: [count, cells] u32, cell starts
//!     u32 × (cells² + 1), then 8 f32 per instance (x, y, z, rotY, scale, nx, nz, rand).
//!   * `vd_layers(res, seed) -> ptr` tileable ground material layers.

mod noise;
mod rules;
mod scatter;
mod terrain;
mod texgen;

static mut OUT_LEN: usize = 0;
static mut TERRAIN: Option<terrain::Terrain> = None;
static mut NOISE: Vec<u8> = Vec::new();
static mut RULES: Option<rules::Rules> = None;
static mut OCC: Option<scatter::Occupancy> = None;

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

#[no_mangle]
pub extern "C" fn vd_out_len() -> usize {
    unsafe { OUT_LEN }
}

fn hand_out(v: Vec<u8>) -> *mut u8 {
    let mut v = v.into_boxed_slice();
    unsafe { OUT_LEN = v.len() };
    let p = v.as_mut_ptr();
    core::mem::forget(v);
    p
}

unsafe fn slice<'a>(p: *const f32, n: u32) -> &'a [f32] {
    if n == 0 || p.is_null() { &[] } else { core::slice::from_raw_parts(p, n as usize) }
}

#[no_mangle]
pub unsafe extern "C" fn vd_terrain(
    n: u32, size: f32, seed: u32,
    params: *const f32, np: u32,
    carve: *const f32, nc: u32,
    user: *const f32, nu: u32,
    rules_p: *const f32, nr: u32,
) -> u32 {
    let p = terrain::Params(slice(params, np));
    let t = terrain::generate(n as usize, size, seed, &p, slice(carve, nc), slice(user, nu));
    NOISE = rules::noise_tex(seed ^ 0x5eed);
    RULES = Some(rules::Rules::from(slice(rules_p, nr)));
    OCC = Some(scatter::Occupancy::new(size, 1.0));
    TERRAIN = Some(t);
    0
}

#[no_mangle]
pub unsafe extern "C" fn vd_buf(kind: u32) -> *const u8 {
    let t = match &*core::ptr::addr_of!(TERRAIN) { Some(t) => t, None => return core::ptr::null() };
    match kind {
        0 => t.h.as_ptr() as *const u8,
        1 => t.normal.as_ptr(),
        2 => t.control.as_ptr(),
        3 => t.mips.as_ptr() as *const u8,
        4 => t.leaf.as_ptr() as *const u8,
        _ => (*core::ptr::addr_of!(NOISE)).as_ptr(),
    }
}

#[no_mangle]
pub unsafe extern "C" fn vd_buf_len(kind: u32) -> usize {
    let t = match &*core::ptr::addr_of!(TERRAIN) { Some(t) => t, None => return 0 };
    match kind {
        0 => t.h.len() * 4,
        1 => t.normal.len(),
        2 => t.control.len(),
        3 => t.mips.len() * 4,
        4 => t.leaf.len() * 4,
        _ => (*core::ptr::addr_of!(NOISE)).len(),
    }
}

#[no_mangle]
pub unsafe extern "C" fn vd_scatter_reset() {
    if let Some(t) = &*core::ptr::addr_of!(TERRAIN) {
        OCC = Some(scatter::Occupancy::new(t.size, 1.0));
    }
}

#[no_mangle]
pub unsafe extern "C" fn vd_scatter(params: *const f32, np: u32, cell: f32) -> *mut u8 {
    let t = match &*core::ptr::addr_of!(TERRAIN) { Some(t) => t, None => return core::ptr::null_mut() };
    let r = RULES.unwrap();
    let occ = (*core::ptr::addr_of_mut!(OCC)).as_mut().unwrap();
    let (starts, data, cells) = scatter::scatter(t, &*core::ptr::addr_of!(NOISE), &r, slice(params, np), cell, occ);
    let mut out = Vec::with_capacity(8 + starts.len() * 4 + data.len() * 4);
    out.extend_from_slice(&((data.len() / 8) as u32).to_le_bytes());
    out.extend_from_slice(&(cells as u32).to_le_bytes());
    for s in starts {
        out.extend_from_slice(&s.to_le_bytes());
    }
    for f in data {
        out.extend_from_slice(&f.to_le_bytes());
    }
    hand_out(out)
}

#[no_mangle]
pub extern "C" fn vd_layers(res: u32, seed: u32) -> *mut u8 {
    hand_out(texgen::layers(res as usize, seed))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn write_ppm(path: &str, n: usize, rgb: &[u8]) {
        let mut f = std::fs::File::create(path).unwrap();
        write!(f, "P6\n{} {}\n255\n", n, n).unwrap();
        f.write_all(rgb).unwrap();
    }

    #[test]
    fn hillshade() {
        let n: usize = std::env::var("VD_N").ok().map(|v| v.parse().unwrap()).unwrap_or(1024);
        let size = 4096.0;
        let params = std::env::var("VD_PARAMS").ok().map(|s| s.split(',').map(|v| v.parse::<f32>().unwrap()).collect::<Vec<_>>())
            .unwrap_or(vec![950.0, 2200.0, 9.0, 0.55, 0.45, 0.6, 1.0, 10.0, 38.0, 500.0, 500.0, 512.0, 2.0, 0.0, 16.0, 1.0, 30.0, 0.3, 0.3]);
        let carve = vec![1.0, 6.0, 1100.0, 0.18, -1800.0, 1500.0, 190.0, -900.0, 600.0, 128.0, -350.0, 250.0, 86.0, 250.0, -250.0, 90.0, 900.0, -900.0, 118.0, 1700.0, -1800.0, 210.0];
        let t0 = std::time::Instant::now();
        let t = terrain::generate(n, size, 7, &terrain::Params(&params), &carve, &[]);
        println!("terrain {} ms", t0.elapsed().as_millis());
        let dir = std::env::var("VD_OUT").unwrap_or("/tmp".into());
        let mut rgb = vec![0u8; n * n * 3];
        let (mut lo, mut hi) = (f32::MAX, f32::MIN);
        for &v in &t.h { lo = lo.min(v); hi = hi.max(v); }
        println!("height range {lo} .. {hi}");
        let noise = rules::noise_tex(1);
        let r = rules::Rules::from(&[100.0, 700.0, 40.0, 0.32, 450.0, 300.0, 1024.0]);
        for i in 0..n * n {
            let nx = t.normal[i * 4] as f32 / 127.5 - 1.0;
            let nz = t.normal[i * 4 + 1] as f32 / 127.5 - 1.0;
            let ny = t.normal[i * 4 + 2] as f32 / 255.0;
            let l = (nx * -0.75 + ny * 0.35 + nz * -0.55).max(0.0) / 0.95;
            let x = -size * 0.5 + (i % n) as f32 * t.d;
            let z = -size * 0.5 + (i / n) as f32 * t.d;
            let ctrl = [t.control[i * 4] as f32 / 255.0, t.control[i * 4 + 1] as f32 / 255.0, t.control[i * 4 + 2] as f32 / 255.0, t.control[i * 4 + 3] as f32 / 255.0];
            let w = rules::weights(t.h[i], ny, ctrl, rules::sample_noise(&noise, x, z, 1024.0), &r);
            let cols = [[0.25, 0.4, 0.12], [0.4, 0.3, 0.2], [0.5, 0.5, 0.5], [0.8, 0.75, 0.6], [1.0, 1.0, 1.0]];
            let mut c = [0.0f32; 3];
            for k in 0..5 { for j in 0..3 { c[j] += cols[k][j] * w[k]; } }
            if t.h[i] < 100.0 { c = [0.1, 0.2, 0.35]; }
            if std::env::var("VD_GRAY").is_ok() { c = [0.6, 0.6, 0.6]; }
            for j in 0..3 { rgb[i * 3 + j] = ((c[j] * (0.25 + 0.9 * l)).min(1.0) * 255.0) as u8; }
        }
        write_ppm(&format!("{dir}/vd_shade.ppm"), n, &rgb);
        let t1 = std::time::Instant::now();
        let lay = texgen::layers(256, 3);
        println!("layers {} ms", t1.elapsed().as_millis());
        let px = 256 * 256;
        for l in 0..5 {
            let mut rgb = vec![0u8; px * 3];
            for i in 0..px { for j in 0..3 { rgb[i * 3 + j] = lay[l * px * 4 + i * 4 + j]; } }
            write_ppm(&format!("{dir}/vd_layer{l}.ppm"), 256, &rgb);
        }
    }
}
