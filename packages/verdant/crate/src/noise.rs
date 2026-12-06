//! Hashes and gradient noise. `noised` returns value + analytic derivatives (Quilez), which the
//! terrain generator uses for derivative-damped ("erosion-like") fBm.

#[inline(always)]
pub fn hash2(x: i32, y: i32, seed: u32) -> u32 {
    let mut h = (x as u32).wrapping_mul(0x8da6_b343) ^ (y as u32).wrapping_mul(0xd816_3841) ^ seed.wrapping_mul(0xcb1a_b31f);
    h ^= h >> 15;
    h = h.wrapping_mul(0x2c1b_3c6d);
    h ^= h >> 12;
    h = h.wrapping_mul(0x297a_2d39);
    h ^= h >> 15;
    h
}

#[inline(always)]
pub fn hash1(x: u32, seed: u32) -> u32 {
    hash2(x as i32, 0x5bd1_e995u32 as i32, seed)
}

#[inline(always)]
pub fn u01(h: u32) -> f32 {
    (h >> 8) as f32 * (1.0 / 16_777_216.0)
}

/// Small deterministic PRNG (xorshift32), used for droplets and texture splats.
pub struct Rng(pub u32);
impl Rng {
    #[inline(always)]
    pub fn next(&mut self) -> u32 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.0 = x;
        x
    }
    #[inline(always)]
    pub fn f(&mut self) -> f32 {
        u01(self.next())
    }
}

static mut GRADS: [(f32, f32); 64] = [(0.0, 0.0); 64];
static mut GRADS_INIT: bool = false;

#[inline(always)]
fn grads() -> &'static [(f32, f32); 64] {
    unsafe {
        if !GRADS_INIT {
            for i in 0..64 {
                let a = (i as f32 + 0.5) * core::f32::consts::TAU / 64.0;
                GRADS[i] = (a.cos(), a.sin());
            }
            GRADS_INIT = true;
        }
        &*core::ptr::addr_of!(GRADS)
    }
}

#[inline(always)]
pub fn floorf(x: f32) -> f32 {
    let i = x as i32 as f32;
    if i > x { i - 1.0 } else { i }
}

/// Gradient noise, value in about [-0.7, 0.7], with analytic derivatives (v, dv/dx, dv/dy).
/// `period` > 0 makes it tile with that many lattice cells.
#[inline(always)]
pub fn noised_p(x: f32, y: f32, seed: u32, period: i32) -> (f32, f32, f32) {
    let g = grads();
    let fx0 = floorf(x);
    let fy0 = floorf(y);
    let (mut ix, mut iy) = (fx0 as i32, fy0 as i32);
    let fx = x - fx0;
    let fy = y - fy0;
    let (mut ix1, mut iy1) = (ix + 1, iy + 1);
    if period > 0 {
        ix = ix.rem_euclid(period);
        iy = iy.rem_euclid(period);
        ix1 = ix1.rem_euclid(period);
        iy1 = iy1.rem_euclid(period);
    }
    let ux = fx * fx * fx * (fx * (fx * 6.0 - 15.0) + 10.0);
    let uy = fy * fy * fy * (fy * (fy * 6.0 - 15.0) + 10.0);
    let dux = 30.0 * fx * fx * (fx * (fx - 2.0) + 1.0);
    let duy = 30.0 * fy * fy * (fy * (fy - 2.0) + 1.0);
    let ga = g[(hash2(ix, iy, seed) & 63) as usize];
    let gb = g[(hash2(ix1, iy, seed) & 63) as usize];
    let gc = g[(hash2(ix, iy1, seed) & 63) as usize];
    let gd = g[(hash2(ix1, iy1, seed) & 63) as usize];
    let va = ga.0 * fx + ga.1 * fy;
    let vb = gb.0 * (fx - 1.0) + gb.1 * fy;
    let vc = gc.0 * fx + gc.1 * (fy - 1.0);
    let vd = gd.0 * (fx - 1.0) + gd.1 * (fy - 1.0);
    let k = va - vb - vc + vd;
    let v = va + ux * (vb - va) + uy * (vc - va) + ux * uy * k;
    let dx = ga.0 + ux * (gb.0 - ga.0) + uy * (gc.0 - ga.0) + ux * uy * (ga.0 - gb.0 - gc.0 + gd.0) + dux * (uy * k + vb - va);
    let dy = ga.1 + ux * (gb.1 - ga.1) + uy * (gc.1 - ga.1) + ux * uy * (ga.1 - gb.1 - gc.1 + gd.1) + duy * (ux * k + vc - va);
    (v, dx, dy)
}

#[inline(always)]
pub fn noised(x: f32, y: f32, seed: u32) -> (f32, f32, f32) {
    noised_p(x, y, seed, 0)
}

/// Plain fBm of gradient noise, roughly [-1, 1].
pub fn fbm(mut x: f32, mut y: f32, oct: u32, seed: u32) -> f32 {
    let (mut a, mut b, mut norm) = (0.0, 1.0, 0.0);
    for i in 0..oct {
        a += b * noised(x, y, seed.wrapping_add(i * 1013)).0;
        norm += b;
        b *= 0.5;
        let nx = 1.6 * x - 1.2 * y;
        let ny = 1.2 * x + 1.6 * y;
        x = nx + 17.3;
        y = ny - 9.1;
    }
    1.4 * a / norm
}

/// Periodic fBm on a `period`-cell lattice (octave i uses period << i), roughly [-1, 1].
pub fn fbm_p(x: f32, y: f32, oct: u32, seed: u32, period: i32, gain: f32) -> f32 {
    let (mut a, mut b, mut norm, mut f) = (0.0, 1.0, 0.0, 1.0);
    for i in 0..oct {
        let p = period << i;
        a += b * noised_p(x * f, y * f, seed.wrapping_add(i * 1013), p).0;
        norm += b;
        b *= gain;
        f *= 2.0;
    }
    1.4 * a / norm
}

/// Periodic cellular noise: (F1, F2 - F1, cell hash) with `period` cells.
pub fn cells_p(x: f32, y: f32, seed: u32, period: i32, jitter: f32) -> (f32, f32, u32) {
    let ix = floorf(x) as i32;
    let iy = floorf(y) as i32;
    let (mut f1, mut f2, mut id) = (9.0f32, 9.0f32, 0u32);
    for j in -1..=1 {
        for i in -1..=1 {
            let cx = ix + i;
            let cy = iy + j;
            let h = hash2(cx.rem_euclid(period), cy.rem_euclid(period), seed);
            let px = cx as f32 + 0.5 + (u01(h) - 0.5) * jitter;
            let py = cy as f32 + 0.5 + (u01(hash1(h, 7)) - 0.5) * jitter;
            let d = ((px - x) * (px - x) + (py - y) * (py - y)).sqrt();
            if d < f1 {
                f2 = f1;
                f1 = d;
                id = h;
            } else if d < f2 {
                f2 = d;
            }
        }
    }
    (f1, f2 - f1, id)
}

#[inline(always)]
pub fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline(always)]
pub fn mix(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}
