//! Atmos noise baker: raw WebAssembly module (no wasm-bindgen). JS talks to it through exported
//! `extern "C"` functions and views into linear memory.
//!
//! Everything here is *tileable* (periodic) so the GPU can wrap-sample the volumes without seams:
//!   * `cloud_shape`  — RGBA8 3D volume (Nubis / Schneider 2015 layout):
//!                      R = Perlin-Worley, G/B/A = Worley fBm at increasing frequency.
//!   * `cloud_detail` — RGBA8 3D volume: R/G/B = Worley fBm at increasing frequency (erosion).
//!   * `noise2d`      — RGBA8 2D: R = Perlin fBm, G = inverted Worley fBm, B = Perlin fBm (other
//!                      seed, higher frequency), A = Worley (used for weather map and puddle mask).
//!   * `ripples`      — RGBA8 2D rain-ripple texture (Lagarde 2013 layout): R = 1-dist/radius,
//!                      GB = radial direction, A = random time offset.
//!
//! Volumes can be generated slab-by-slab (`z0..z1`) so several workers can fill one volume in
//! parallel. The Worley inner loop uses wasm SIMD (4 voxels along x per vector).

#[cfg(target_arch = "wasm32")]
use core::arch::wasm32::*;

/// Allocate `size` bytes inside wasm linear memory; JS writes inputs here.
#[no_mangle]
pub extern "C" fn alloc(size: usize) -> *mut u8 {
    let mut v = Vec::<u8>::with_capacity(size.max(1));
    let p = v.as_mut_ptr();
    core::mem::forget(v);
    p
}

/// Free a block previously returned by `alloc` (same `size`).
#[no_mangle]
pub unsafe extern "C" fn dealloc(ptr: *mut u8, size: usize) {
    drop(Vec::from_raw_parts(ptr, 0, size.max(1)));
}

// ------------------------------------------------------------------------------------------------
// hashing
// ------------------------------------------------------------------------------------------------

#[inline(always)]
fn hash(mut h: u32) -> u32 {
    h ^= h >> 16;
    h = h.wrapping_mul(0x7feb352d);
    h ^= h >> 15;
    h = h.wrapping_mul(0x846ca68b);
    h ^= h >> 16;
    h
}
#[inline(always)]
fn hash3(x: u32, y: u32, z: u32, seed: u32) -> u32 {
    hash(x.wrapping_mul(0x8da6b343) ^ hash(y.wrapping_mul(0xd8163841) ^ hash(z.wrapping_mul(0xcb1ab31f) ^ seed)))
}
#[inline(always)]
fn unit(h: u32) -> f32 {
    (h >> 8) as f32 * (1.0 / 16777216.0)
}

// ------------------------------------------------------------------------------------------------
// Worley (cellular) noise, periodic. Feature points are precomputed per cell count.
// ------------------------------------------------------------------------------------------------

struct Cells {
    c: i32,
    /// feature point (absolute, in [0,c) units) per cell, xyz interleaved (+pad)
    pts: Vec<[f32; 4]>,
}

impl Cells {
    fn new(c: i32, seed: u32, dims: i32) -> Cells {
        let n = if dims == 3 { (c * c * c) as usize } else { (c * c) as usize };
        let mut pts = Vec::with_capacity(n);
        for i in 0..n as u32 {
            let h = hash(i ^ seed.wrapping_mul(0x9e3779b9));
            let x = unit(hash(h ^ 0x1234567));
            let y = unit(hash(h ^ 0x2345678));
            let z = unit(hash(h ^ 0x3456789));
            pts.push([x, y, z, 0.0]);
        }
        Cells { c, pts }
    }
    #[inline(always)]
    fn idx3(&self, x: i32, y: i32, z: i32) -> usize {
        let c = self.c;
        ((z.rem_euclid(c) * c + y.rem_euclid(c)) * c + x.rem_euclid(c)) as usize
    }
}

/// F1 Worley distance (in cell units) for 4 voxels that share y,z and are consecutive in x.
/// `px` = x coordinates (in [0,1) domain), `py`,`pz` scalars. Returns 1 - clamp(F1).
#[cfg(target_arch = "wasm32")]
#[inline(always)]
fn worley3_x4(cells: &Cells, px: [f32; 4], py: f32, pz: f32) -> [f32; 4] {
    let c = cells.c as f32;
    let sx = [px[0] * c, px[1] * c, px[2] * c, px[3] * c];
    let sy = py * c;
    let sz = pz * c;
    let cx0 = sx[0].floor() as i32;
    let cx1 = sx[3].floor() as i32;
    let cy = sy.floor() as i32;
    let cz = sz.floor() as i32;
    let vx = f32x4(sx[0], sx[1], sx[2], sx[3]);
    let mut best = f32x4_splat(1e9);
    for dz in -1..=1 {
        let z = cz + dz;
        for dy in -1..=1 {
            let y = cy + dy;
            let ddy = y as f32 - sy;
            let ddz = z as f32 - sz;
            for x in (cx0 - 1)..=(cx1 + 1) {
                let p = cells.pts[cells.idx3(x, y, z)];
                let fy = ddy + p[1];
                let fz = ddz + p[2];
                let yz = fy * fy + fz * fz;
                let fx = f32x4_sub(f32x4_splat(x as f32 + p[0]), vx);
                let d = f32x4_add(f32x4_mul(fx, fx), f32x4_splat(yz));
                best = f32x4_pmin(best, d);
            }
        }
    }
    let d = f32x4_sqrt(best);
    let one = f32x4_splat(1.0);
    let r = f32x4_sub(one, f32x4_min(d, one));
    [
        f32x4_extract_lane::<0>(r),
        f32x4_extract_lane::<1>(r),
        f32x4_extract_lane::<2>(r),
        f32x4_extract_lane::<3>(r),
    ]
}

#[cfg(not(target_arch = "wasm32"))]
fn worley3_x4(cells: &Cells, px: [f32; 4], py: f32, pz: f32) -> [f32; 4] {
    let mut out = [0.0; 4];
    for l in 0..4 {
        out[l] = worley3(cells, px[l], py, pz);
    }
    out
}

#[allow(dead_code)]
fn worley3(cells: &Cells, px: f32, py: f32, pz: f32) -> f32 {
    let c = cells.c as f32;
    let (sx, sy, sz) = (px * c, py * c, pz * c);
    let (cx, cy, cz) = (sx.floor() as i32, sy.floor() as i32, sz.floor() as i32);
    let mut best = 1e9f32;
    for dz in -1..=1 {
        for dy in -1..=1 {
            for dx in -1..=1 {
                let (x, y, z) = (cx + dx, cy + dy, cz + dz);
                let p = cells.pts[cells.idx3(x, y, z)];
                let fx = x as f32 + p[0] - sx;
                let fy = y as f32 + p[1] - sy;
                let fz = z as f32 + p[2] - sz;
                best = best.min(fx * fx + fy * fy + fz * fz);
            }
        }
    }
    1.0 - best.sqrt().min(1.0)
}

fn worley2(cells: &Cells, px: f32, py: f32) -> f32 {
    let c = cells.c;
    let cf = c as f32;
    let (sx, sy) = (px * cf, py * cf);
    let (cx, cy) = (sx.floor() as i32, sy.floor() as i32);
    let mut best = 1e9f32;
    for dy in -1..=1 {
        for dx in -1..=1 {
            let (x, y) = (cx + dx, cy + dy);
            let p = cells.pts[(y.rem_euclid(c) * c + x.rem_euclid(c)) as usize];
            let fx = x as f32 + p[0] - sx;
            let fy = y as f32 + p[1] - sy;
            best = best.min(fx * fx + fy * fy);
        }
    }
    1.0 - best.sqrt().min(1.0)
}

// ------------------------------------------------------------------------------------------------
// Periodic gradient (Perlin) noise
// ------------------------------------------------------------------------------------------------

#[inline(always)]
fn fade(t: f32) -> f32 {
    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
}
#[inline(always)]
fn grad3(h: u32, x: f32, y: f32, z: f32) -> f32 {
    // 12 edge gradients
    match h % 12 {
        0 => x + y,
        1 => -x + y,
        2 => x - y,
        3 => -x - y,
        4 => x + z,
        5 => -x + z,
        6 => x - z,
        7 => -x - z,
        8 => y + z,
        9 => -y + z,
        10 => y - z,
        _ => -y - z,
    }
}
fn perlin3(px: f32, py: f32, pz: f32, period: i32, seed: u32) -> f32 {
    let (x, y, z) = (px * period as f32, py * period as f32, pz * period as f32);
    let (xi, yi, zi) = (x.floor() as i32, y.floor() as i32, z.floor() as i32);
    let (xf, yf, zf) = (x - xi as f32, y - yi as f32, z - zi as f32);
    let (u, v, w) = (fade(xf), fade(yf), fade(zf));
    let p = period;
    let h = |a: i32, b: i32, c: i32| hash3(a.rem_euclid(p) as u32, b.rem_euclid(p) as u32, c.rem_euclid(p) as u32, seed);
    let lerp = |a: f32, b: f32, t: f32| a + (b - a) * t;
    let x00 = lerp(grad3(h(xi, yi, zi), xf, yf, zf), grad3(h(xi + 1, yi, zi), xf - 1.0, yf, zf), u);
    let x10 = lerp(grad3(h(xi, yi + 1, zi), xf, yf - 1.0, zf), grad3(h(xi + 1, yi + 1, zi), xf - 1.0, yf - 1.0, zf), u);
    let x01 = lerp(grad3(h(xi, yi, zi + 1), xf, yf, zf - 1.0), grad3(h(xi + 1, yi, zi + 1), xf - 1.0, yf, zf - 1.0), u);
    let x11 = lerp(
        grad3(h(xi, yi + 1, zi + 1), xf, yf - 1.0, zf - 1.0),
        grad3(h(xi + 1, yi + 1, zi + 1), xf - 1.0, yf - 1.0, zf - 1.0),
        u,
    );
    lerp(lerp(x00, x10, v), lerp(x01, x11, v), w)
}
fn perlin2(px: f32, py: f32, period: i32, seed: u32) -> f32 {
    perlin3(px, py, 0.37, period, seed)
}

fn perlin_fbm3(x: f32, y: f32, z: f32, period: i32, octaves: i32, seed: u32) -> f32 {
    let (mut sum, mut amp, mut norm, mut p) = (0.0, 1.0, 0.0, period);
    for o in 0..octaves {
        sum += perlin3(x, y, z, p, seed.wrapping_add(o as u32 * 1013)) * amp;
        norm += amp;
        amp *= 0.5;
        p *= 2;
    }
    sum / norm
}
fn perlin_fbm2(x: f32, y: f32, period: i32, octaves: i32, seed: u32) -> f32 {
    let (mut sum, mut amp, mut norm, mut p) = (0.0, 1.0, 0.0, period);
    for o in 0..octaves {
        sum += perlin2(x, y, p, seed.wrapping_add(o as u32 * 1013)) * amp;
        norm += amp;
        amp *= 0.5;
        p *= 2;
    }
    sum / norm
}

#[inline(always)]
fn remap(v: f32, lo: f32, hi: f32, nlo: f32, nhi: f32) -> f32 {
    nlo + (v - lo) / (hi - lo).max(1e-6) * (nhi - nlo)
}
#[inline(always)]
fn to_u8(v: f32) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
}

// ------------------------------------------------------------------------------------------------
// exports
// ------------------------------------------------------------------------------------------------

/// Cloud base-shape volume, RGBA8, `size`^3 (size multiple of 4, >= 32), slices [z0, z1).
/// `out` must hold (z1-z0)*size*size*4 bytes.
#[no_mangle]
pub unsafe extern "C" fn cloud_shape(out: *mut u8, size: i32, z0: i32, z1: i32, seed: u32) {
    let w = [
        Cells::new(4, seed ^ 0xa1, 3),
        Cells::new(8, seed ^ 0xa2, 3),
        Cells::new(16, seed ^ 0xa3, 3),
        Cells::new(32, seed ^ 0xa4, 3),
        Cells::new(64, seed ^ 0xa5, 3),
    ];
    let inv = 1.0 / size as f32;
    let buf = core::slice::from_raw_parts_mut(out, ((z1 - z0) * size * size * 4) as usize);
    let mut o = 0usize;
    for z in z0..z1 {
        let pz = (z as f32 + 0.5) * inv;
        for y in 0..size {
            let py = (y as f32 + 0.5) * inv;
            let mut x = 0;
            while x < size {
                let px = [
                    (x as f32 + 0.5) * inv,
                    (x as f32 + 1.5) * inv,
                    (x as f32 + 2.5) * inv,
                    (x as f32 + 3.5) * inv,
                ];
                let mut wv = [[0.0f32; 4]; 5];
                for k in 0..5 {
                    wv[k] = worley3_x4(&w[k], px, py, pz);
                }
                for l in 0..4 {
                    let g = wv[0][l] * 0.625 + wv[1][l] * 0.25 + wv[2][l] * 0.125;
                    let b = wv[1][l] * 0.625 + wv[2][l] * 0.25 + wv[3][l] * 0.125;
                    let a = wv[2][l] * 0.625 + wv[3][l] * 0.25 + wv[4][l] * 0.125;
                    // Perlin fBm in [0,1], "billowy" variant, dilated by the low-frequency Worley fBm
                    let p = perlin_fbm3(px[l], py, pz, 4, 4, seed ^ 0x77);
                    let p = (p * 1.1 + 0.5).clamp(0.0, 1.0);
                    let pw = remap(p, g - 1.0, 1.0, 0.0, 1.0);
                    buf[o] = to_u8(pw);
                    buf[o + 1] = to_u8(g);
                    buf[o + 2] = to_u8(b);
                    buf[o + 3] = to_u8(a);
                    o += 4;
                }
                x += 4;
            }
        }
    }
}

/// Cloud detail (erosion) volume, RGBA8, `size`^3, slices [z0, z1).
#[no_mangle]
pub unsafe extern "C" fn cloud_detail(out: *mut u8, size: i32, z0: i32, z1: i32, seed: u32) {
    let w = [
        Cells::new(2, seed ^ 0xb1, 3),
        Cells::new(4, seed ^ 0xb2, 3),
        Cells::new(8, seed ^ 0xb3, 3),
        Cells::new(16, seed ^ 0xb4, 3),
    ];
    let inv = 1.0 / size as f32;
    let buf = core::slice::from_raw_parts_mut(out, ((z1 - z0) * size * size * 4) as usize);
    let mut o = 0usize;
    for z in z0..z1 {
        let pz = (z as f32 + 0.5) * inv;
        for y in 0..size {
            let py = (y as f32 + 0.5) * inv;
            let mut x = 0;
            while x < size {
                let px = [
                    (x as f32 + 0.5) * inv,
                    (x as f32 + 1.5) * inv,
                    (x as f32 + 2.5) * inv,
                    (x as f32 + 3.5) * inv,
                ];
                let mut wv = [[0.0f32; 4]; 4];
                for k in 0..4 {
                    wv[k] = worley3_x4(&w[k], px, py, pz);
                }
                for l in 0..4 {
                    let r = wv[0][l] * 0.625 + wv[1][l] * 0.25 + wv[2][l] * 0.125;
                    let g = wv[1][l] * 0.625 + wv[2][l] * 0.25 + wv[3][l] * 0.125;
                    let b = wv[2][l] * 0.75 + wv[3][l] * 0.25;
                    buf[o] = to_u8(r);
                    buf[o + 1] = to_u8(g);
                    buf[o + 2] = to_u8(b);
                    buf[o + 3] = 255;
                    o += 4;
                }
                x += 4;
            }
        }
    }
}

/// Tileable 2D noise, RGBA8, `size`^2, rows [y0, y1).
///   R = Perlin fBm (period 4, 6 octaves) in [0,1]
///   G = inverted Worley fBm (cells 4/8/16)
///   B = Perlin fBm (period 8, 5 octaves, different seed)
///   A = inverted Worley (cells 12)
#[no_mangle]
pub unsafe extern "C" fn noise2d(out: *mut u8, size: i32, y0: i32, y1: i32, seed: u32) {
    let w = [
        Cells::new(4, seed ^ 0xc1, 2),
        Cells::new(8, seed ^ 0xc2, 2),
        Cells::new(16, seed ^ 0xc3, 2),
        Cells::new(12, seed ^ 0xc4, 2),
    ];
    let inv = 1.0 / size as f32;
    let buf = core::slice::from_raw_parts_mut(out, ((y1 - y0) * size * 4) as usize);
    let mut o = 0usize;
    for y in y0..y1 {
        let py = (y as f32 + 0.5) * inv;
        for x in 0..size {
            let px = (x as f32 + 0.5) * inv;
            let r = perlin_fbm2(px, py, 4, 6, seed ^ 0x51) * 0.75 + 0.5;
            let g = worley2(&w[0], px, py) * 0.625 + worley2(&w[1], px, py) * 0.25 + worley2(&w[2], px, py) * 0.125;
            let b = perlin_fbm2(px, py, 8, 5, seed ^ 0x93) * 0.75 + 0.5;
            let a = worley2(&w[3], px, py);
            buf[o] = to_u8(r);
            buf[o + 1] = to_u8(g);
            buf[o + 2] = to_u8(b);
            buf[o + 3] = to_u8(a);
            o += 4;
        }
    }
}

/// Rain ripple texture (Lagarde, "Water drop 3b", 2013 layout), RGBA8 `size`^2.
/// One drop per grid cell (`cells` per side), jittered, radius < half a cell so drops never
/// overlap and the texture tiles. R = 1 - d/radius (0 outside), GB = direction*0.5+0.5,
/// A = random time offset.
#[no_mangle]
pub unsafe extern "C" fn ripples(out: *mut u8, size: i32, cells: i32, seed: u32) {
    let buf = core::slice::from_raw_parts_mut(out, (size * size * 4) as usize);
    let cs = size as f32 / cells as f32;
    for i in 0..(size * size) as usize {
        buf[i * 4] = 0;
        buf[i * 4 + 1] = 128;
        buf[i * 4 + 2] = 128;
        buf[i * 4 + 3] = 0;
    }
    for cy in 0..cells {
        for cx in 0..cells {
            let h = hash3(cx as u32, cy as u32, 7, seed);
            let radius = cs * (0.28 + 0.2 * unit(hash(h ^ 0x11)));
            let margin = radius + 1.0;
            let jx = margin + unit(hash(h ^ 0x22)) * (cs - 2.0 * margin).max(0.0);
            let jy = margin + unit(hash(h ^ 0x33)) * (cs - 2.0 * margin).max(0.0);
            let ox = cx as f32 * cs + jx;
            let oy = cy as f32 * cs + jy;
            let t = unit(hash(h ^ 0x44));
            let r = radius.ceil() as i32 + 1;
            for dy in -r..=r {
                for dx in -r..=r {
                    let px = ox.floor() as i32 + dx;
                    let py = oy.floor() as i32 + dy;
                    let fx = px as f32 + 0.5 - ox;
                    let fy = py as f32 + 0.5 - oy;
                    let d = (fx * fx + fy * fy).sqrt();
                    if d >= radius {
                        continue;
                    }
                    let ix = px.rem_euclid(size);
                    let iy = py.rem_euclid(size);
                    let o = ((iy * size + ix) * 4) as usize;
                    let inv = if d > 1e-4 { 1.0 / d } else { 0.0 };
                    buf[o] = to_u8(1.0 - d / radius);
                    buf[o + 1] = to_u8(fx * inv * 0.5 + 0.5);
                    buf[o + 2] = to_u8(fy * inv * 0.5 + 0.5);
                    buf[o + 3] = to_u8(t);
                }
            }
        }
    }
}
