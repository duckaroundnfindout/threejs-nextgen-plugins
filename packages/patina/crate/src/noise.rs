//! Periodic (tileable) noise toolkit. Every function takes coordinates in *lattice units* and an
//! integer period `p` (in lattice cells): evaluating at `u * p` for `u` in [0,1) gives a field that
//! wraps exactly at the tile border. Hashes are integer-only so results are bit-identical on every
//! machine (the IndexedDB cache relies on that).

pub const TAU: f32 = 6.283_185_5;

#[inline(always)]
pub fn hash(mut h: u32) -> u32 {
    h ^= h >> 16;
    h = h.wrapping_mul(0x7feb_352d);
    h ^= h >> 15;
    h = h.wrapping_mul(0x846c_a68b);
    h ^= h >> 16;
    h
}
#[inline(always)]
pub fn h2(x: i32, y: i32, s: u32) -> u32 {
    // single mixing round: cheap enough for Worley / Perlin inner loops
    hash((x as u32).wrapping_mul(0x8da6_b343) ^ (y as u32).wrapping_mul(0xd816_3841).rotate_left(13) ^ s.wrapping_mul(0x9e37_79b9))
}
#[inline(always)]
fn jit(h: u32) -> (f32, f32) {
    ((h & 0xffff) as f32 * (1.0 / 65536.0), (h >> 16) as f32 * (1.0 / 65536.0))
}
#[inline(always)]
pub fn h3(x: i32, y: i32, z: i32, s: u32) -> u32 {
    hash((x as u32).wrapping_mul(0x8da6_b343) ^ hash((y as u32).wrapping_mul(0xd816_3841) ^ hash((z as u32).wrapping_mul(0xcb1a_b31f) ^ s)))
}
/// [0,1)
#[inline(always)]
pub fn unit(h: u32) -> f32 {
    (h >> 8) as f32 * (1.0 / 16_777_216.0)
}
#[inline(always)]
pub fn wrap(i: i32, p: i32) -> i32 {
    let r = i % p;
    if r < 0 { r + p } else { r }
}
#[inline(always)]
pub fn fract(x: f32) -> f32 {
    x - x.floor()
}
#[inline(always)]
pub fn clamp01(x: f32) -> f32 {
    x.max(0.0).min(1.0)
}
#[inline(always)]
pub fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}
#[inline(always)]
pub fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = clamp01((x - e0) / (e1 - e0));
    t * t * (3.0 - 2.0 * t)
}

/// Small deterministic RNG for scatter passes.
pub struct Rng(pub u32);
impl Rng {
    #[inline(always)]
    pub fn next(&mut self) -> u32 {
        self.0 = self.0.wrapping_add(0x9e37_79b9);
        hash(self.0)
    }
    #[inline(always)]
    pub fn f(&mut self) -> f32 {
        unit(self.next())
    }
    #[inline(always)]
    pub fn range(&mut self, a: f32, b: f32) -> f32 {
        a + (b - a) * self.f()
    }
}

// 16 unit gradients
const GX: [f32; 16] = [1.0, 0.92388, 0.70711, 0.38268, 0.0, -0.38268, -0.70711, -0.92388, -1.0, -0.92388, -0.70711, -0.38268, 0.0, 0.38268, 0.70711, 0.92388];
const GY: [f32; 16] = [0.0, 0.38268, 0.70711, 0.92388, 1.0, 0.92388, 0.70711, 0.38268, 0.0, -0.38268, -0.70711, -0.92388, -1.0, -0.92388, -0.70711, -0.38268];

#[inline(always)]
fn fade(t: f32) -> f32 {
    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
}

/// Periodic 2D gradient noise, roughly in [-1, 1].
#[inline(always)]
pub fn perlin(x: f32, y: f32, p: i32, s: u32) -> f32 {
    let xf = x.floor();
    let yf = y.floor();
    let fx = x - xf;
    let fy = y - yf;
    let ix = wrap(xf as i32, p);
    let iy = wrap(yf as i32, p);
    let ix1 = if ix + 1 == p { 0 } else { ix + 1 };
    let iy1 = if iy + 1 == p { 0 } else { iy + 1 };
    let g = |i: i32, j: i32, dx: f32, dy: f32| {
        let k = (h2(i, j, s) & 15) as usize;
        GX[k] * dx + GY[k] * dy
    };
    let a = g(ix, iy, fx, fy);
    let b = g(ix1, iy, fx - 1.0, fy);
    let c = g(ix, iy1, fx, fy - 1.0);
    let d = g(ix1, iy1, fx - 1.0, fy - 1.0);
    let u = fade(fx);
    let v = fade(fy);
    1.41 * lerp(lerp(a, b, u), lerp(c, d, u), v)
}

/// Periodic value noise in [0,1].
#[inline(always)]
pub fn vnoise(x: f32, y: f32, p: i32, s: u32) -> f32 {
    let xf = x.floor();
    let yf = y.floor();
    let fx = x - xf;
    let fy = y - yf;
    let ix = wrap(xf as i32, p);
    let iy = wrap(yf as i32, p);
    let ix1 = if ix + 1 == p { 0 } else { ix + 1 };
    let iy1 = if iy + 1 == p { 0 } else { iy + 1 };
    let u = fx * fx * (3.0 - 2.0 * fx);
    let v = fy * fy * (3.0 - 2.0 * fy);
    let a = unit(h2(ix, iy, s));
    let b = unit(h2(ix1, iy, s));
    let c = unit(h2(ix, iy1, s));
    let d = unit(h2(ix1, iy1, s));
    lerp(lerp(a, b, u), lerp(c, d, u), v)
}

/// Periodic fBm of gradient noise. `u,v` in [0,1) tile units, base period `p` cells per tile.
#[inline(always)]
pub fn fbm(u: f32, v: f32, p: i32, oct: u32, gain: f32, s: u32) -> f32 {
    let mut sum = 0.0;
    let mut amp = 1.0;
    let mut norm = 0.0;
    let mut pp = p;
    for o in 0..oct {
        sum += perlin(u * pp as f32, v * pp as f32, pp, s.wrapping_add(o * 0x51a3)) * amp;
        norm += amp;
        amp *= gain;
        pp *= 2;
    }
    sum / norm
}

/// Anisotropic fBm: separate integer periods in u and v (e.g. wood grain, brushed metal).
#[inline(always)]
pub fn fbm2(u: f32, v: f32, pu: i32, pv: i32, oct: u32, gain: f32, s: u32) -> f32 {
    let mut sum = 0.0;
    let mut amp = 1.0;
    let mut norm = 0.0;
    let mut a = pu;
    let mut b = pv;
    for o in 0..oct {
        sum += perlin2(u * a as f32, v * b as f32, a, b, s.wrapping_add(o * 0x51a3)) * amp;
        norm += amp;
        amp *= gain;
        a *= 2;
        b *= 2;
    }
    sum / norm
}

/// Gradient noise with different periods per axis.
#[inline(always)]
pub fn perlin2(x: f32, y: f32, px: i32, py: i32, s: u32) -> f32 {
    let xf = x.floor();
    let yf = y.floor();
    let fx = x - xf;
    let fy = y - yf;
    let ix = wrap(xf as i32, px);
    let iy = wrap(yf as i32, py);
    let ix1 = if ix + 1 == px { 0 } else { ix + 1 };
    let iy1 = if iy + 1 == py { 0 } else { iy + 1 };
    let g = |i: i32, j: i32, dx: f32, dy: f32| {
        let k = (h2(i, j, s) & 15) as usize;
        GX[k] * dx + GY[k] * dy
    };
    let a = g(ix, iy, fx, fy);
    let b = g(ix1, iy, fx - 1.0, fy);
    let c = g(ix, iy1, fx, fy - 1.0);
    let d = g(ix1, iy1, fx - 1.0, fy - 1.0);
    let u = fade(fx);
    let v = fade(fy);
    1.41 * lerp(lerp(a, b, u), lerp(c, d, u), v)
}

/// Ridged multifractal-ish fBm in [0,1] (sharp crests).
#[inline(always)]
pub fn ridged(u: f32, v: f32, p: i32, oct: u32, gain: f32, s: u32) -> f32 {
    let mut sum = 0.0;
    let mut amp = 1.0;
    let mut norm = 0.0;
    let mut pp = p;
    for o in 0..oct {
        let n = 1.0 - perlin(u * pp as f32, v * pp as f32, pp, s.wrapping_add(o * 0x7f1)).abs();
        sum += n * n * amp;
        norm += amp;
        amp *= gain;
        pp *= 2;
    }
    sum / norm
}

#[derive(Clone, Copy, Default)]
pub struct Cell {
    /// distance to nearest feature point (cell units)
    pub f1: f32,
    pub f2: f32,
    /// hash id of the nearest cell (wrapped coordinates, so ids tile too)
    pub id: u32,
    pub id2: u32,
    /// vector from the sample to the nearest feature point
    pub dx: f32,
    pub dy: f32,
}

/// Periodic Worley / cellular noise. x,y in cell units, period p cells.
#[inline(always)]
pub fn worley(x: f32, y: f32, p: i32, jitter: f32, s: u32) -> Cell {
    let xf = x.floor();
    let yf = y.floor();
    let fx = x - xf;
    let fy = y - yf;
    let ix = xf as i32;
    let iy = yf as i32;
    let mut c = Cell { f1: 99.0, f2: 99.0, ..Default::default() };
    for j in -1..=1 {
        for i in -1..=1 {
            let cx = wrap(ix + i, p);
            let cy = wrap(iy + j, p);
            let h = h2(cx, cy, s);
            let (jx, jy) = jit(h);
            let dx = i as f32 + 0.5 + (jx - 0.5) * jitter - fx;
            let dy = j as f32 + 0.5 + (jy - 0.5) * jitter - fy;
            let d = dx * dx + dy * dy;
            if d < c.f1 {
                c.f2 = c.f1;
                c.id2 = c.id;
                c.f1 = d;
                c.id = h;
                c.dx = dx;
                c.dy = dy;
            } else if d < c.f2 {
                c.f2 = d;
                c.id2 = h;
            }
        }
    }
    c.f1 = c.f1.sqrt();
    c.f2 = c.f2.sqrt();
    c
}

/// Exact distance to the Voronoi cell border (Quilez' two-pass method), periodic.
/// Returns (border distance in cell units, id of own cell, id of the cell across the nearest border).
#[inline(always)]
pub fn voronoi_border(x: f32, y: f32, p: i32, jitter: f32, s: u32) -> (f32, u32, u32) {
    let xf = x.floor();
    let yf = y.floor();
    let fx = x - xf;
    let fy = y - yf;
    let ix = xf as i32;
    let iy = yf as i32;
    let pt = |i: i32, j: i32| -> (f32, f32, u32) {
        let h = h2(wrap(ix + i, p), wrap(iy + j, p), s);
        let (jx, jy) = jit(h);
        (i as f32 + 0.5 + (jx - 0.5) * jitter - fx, j as f32 + 0.5 + (jy - 0.5) * jitter - fy, h)
    };
    let mut md = 9.0f32;
    let (mut mx, mut my, mut mi, mut mj, mut mid) = (0.0, 0.0, 0, 0, 0u32);
    for j in -1..=1 {
        for i in -1..=1 {
            let (rx, ry, h) = pt(i, j);
            let d = rx * rx + ry * ry;
            if d < md {
                md = d;
                mx = rx;
                my = ry;
                mi = i;
                mj = j;
                mid = h;
            }
        }
    }
    let mut bd = 9.0f32;
    let mut other = mid;
    for j in -2..=2 {
        for i in -2..=2 {
            let (rx, ry, h) = pt(mi + i, mj + j);
            let ex = rx - mx;
            let ey = ry - my;
            let l2 = ex * ex + ey * ey;
            if l2 > 1e-5 {
                let l = l2.sqrt();
                let d = (0.5 * (mx + rx)) * ex / l + (0.5 * (my + ry)) * ey / l;
                if d < bd {
                    bd = d;
                    other = h;
                }
            }
        }
    }
    (bd, mid, other)
}

/// Stable id for an unordered cell pair (an edge of the Voronoi diagram).
#[inline(always)]
pub fn pair_id(a: u32, b: u32) -> u32 {
    let (lo, hi) = if a < b { (a, b) } else { (b, a) };
    hash(lo.wrapping_mul(0x9e37_79b9) ^ hash(hi))
}

/// Periodic 3D value-gradient noise for the macro-variation volume.
#[inline(always)]
pub fn perlin3(x: f32, y: f32, z: f32, p: i32, s: u32) -> f32 {
    let xf = x.floor();
    let yf = y.floor();
    let zf = z.floor();
    let fx = x - xf;
    let fy = y - yf;
    let fz = z - zf;
    let ix = wrap(xf as i32, p);
    let iy = wrap(yf as i32, p);
    let iz = wrap(zf as i32, p);
    let n = |a: i32| if a + 1 == p { 0 } else { a + 1 };
    let (ix1, iy1, iz1) = (n(ix), n(iy), n(iz));
    let g = |i: i32, j: i32, k: i32, dx: f32, dy: f32, dz: f32| {
        let h = h3(i, j, k, s);
        // 12 edge gradients of a cube
        match h % 12 {
            0 => dx + dy,
            1 => -dx + dy,
            2 => dx - dy,
            3 => -dx - dy,
            4 => dx + dz,
            5 => -dx + dz,
            6 => dx - dz,
            7 => -dx - dz,
            8 => dy + dz,
            9 => -dy + dz,
            10 => dy - dz,
            _ => -dy - dz,
        }
    };
    let u = fade(fx);
    let v = fade(fy);
    let w = fade(fz);
    let x00 = lerp(g(ix, iy, iz, fx, fy, fz), g(ix1, iy, iz, fx - 1.0, fy, fz), u);
    let x10 = lerp(g(ix, iy1, iz, fx, fy - 1.0, fz), g(ix1, iy1, iz, fx - 1.0, fy - 1.0, fz), u);
    let x01 = lerp(g(ix, iy, iz1, fx, fy, fz - 1.0), g(ix1, iy, iz1, fx - 1.0, fy, fz - 1.0), u);
    let x11 = lerp(g(ix, iy1, iz1, fx, fy - 1.0, fz - 1.0), g(ix1, iy1, iz1, fx - 1.0, fy - 1.0, fz - 1.0), u);
    lerp(lerp(x00, x10, v), lerp(x01, x11, v), w)
}
