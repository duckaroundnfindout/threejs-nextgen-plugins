//! Material rules shared by the terrain shader (GLSL twin in src/glsl.ts `vdRules`) and the
//! scatter system, so trees never stand on cliffs the shader paints as rock.

use crate::noise::*;

pub const NOISE_N: usize = 256;

/// 256^2 RGBA8 periodic rule noise. R: ~1/8 tile blobs, G: ~1/32 tile detail,
/// B: ~1/2 tile macro, A: ~1/64 tile fine.
pub fn noise_tex(seed: u32) -> Vec<u8> {
    let n = NOISE_N;
    let mut out = vec![0u8; n * n * 4];
    let chans: [(i32, u32, f32); 4] = [(8, 4, 0.5), (32, 3, 0.5), (2, 4, 0.55), (64, 2, 0.5)];
    for y in 0..n {
        for x in 0..n {
            for (c, &(period, oct, gain)) in chans.iter().enumerate() {
                let s = period as f32 / n as f32;
                let v = fbm_p(x as f32 * s, y as f32 * s, oct, seed.wrapping_add(c as u32 * 101), period, gain);
                out[(y * n + x) * 4 + c] = ((v * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
            }
        }
    }
    out
}

pub fn sample_noise(tex: &[u8], x: f32, z: f32, tile: f32) -> [f32; 4] {
    let n = NOISE_N as f32;
    // GL linear filtering with REPEAT: texel centres at (i + 0.5) / n
    let u = x / tile * n - 0.5;
    let v = z / tile * n - 0.5;
    let fu = floorf(u);
    let fv = floorf(v);
    let (tx, ty) = (u - fu, v - fv);
    let m = NOISE_N as i32;
    let (x0, y0) = ((fu as i32).rem_euclid(m) as usize, (fv as i32).rem_euclid(m) as usize);
    let (x1, y1) = ((x0 + 1) % NOISE_N, (y0 + 1) % NOISE_N);
    let mut out = [0.0f32; 4];
    for c in 0..4 {
        let a = tex[(y0 * NOISE_N + x0) * 4 + c] as f32;
        let b = tex[(y0 * NOISE_N + x1) * 4 + c] as f32;
        let cc = tex[(y1 * NOISE_N + x0) * 4 + c] as f32;
        let d = tex[(y1 * NOISE_N + x1) * 4 + c] as f32;
        out[c] = ((a + (b - a) * tx) * (1.0 - ty) + (cc + (d - cc) * tx) * ty) / 255.0;
    }
    out
}

#[derive(Clone, Copy)]
pub struct Rules {
    pub water: f32,
    pub snow_line: f32,
    pub snow_blend: f32,
    pub rock_slope: f32,
    pub alpine: f32,
    pub alpine_range: f32,
    pub noise_tile: f32,
}

impl Rules {
    pub fn from(p: &[f32]) -> Rules {
        let g = |i: usize, d: f32| if i < p.len() { p[i] } else { d };
        Rules {
            water: g(0, -1e9),
            snow_line: g(1, 1e9),
            snow_blend: g(2, 40.0),
            rock_slope: g(3, 0.32),
            alpine: g(4, 1e9),
            alpine_range: g(5, 300.0),
            noise_tile: g(6, 1024.0),
        }
    }
}

/// Layer weights [grass, dirt, rock, sand, snow] (sum 1). Mirror of GLSL `vdRules`.
pub fn weights(y: f32, ny: f32, ctrl: [f32; 4], nz: [f32; 4], r: &Rules) -> [f32; 5] {
    let slope = 1.0 - ny;
    let alt = ((y - r.alpine) / r.alpine_range).clamp(0.0, 1.0);
    let convex = 0.5 - ctrl[3];
    let rock_t = r.rock_slope - 0.1 * alt + (nz[1] - 0.5) * 0.12 - convex * 0.35 - (ctrl[2] - 0.5) * 0.1;
    let rock = smoothstep(rock_t - 0.03, rock_t + 0.06, slope);
    let gully = smoothstep(0.02, 0.12, slope);
    let dirt = ((ctrl[0] * 1.4 * gully + ctrl[1] * 1.1 * (0.3 + 0.7 * gully) - 0.3 + (nz[0] - 0.5) * 0.5 + alt * 0.25).clamp(0.0, 1.0)) * (1.0 - rock);
    let sand = (1.0 - smoothstep(r.water + 0.4, r.water + 2.0 + nz[3] * 2.5, y)) * (1.0 - rock);
    let sl = r.snow_line + (nz[0] - 0.5) * 140.0 - (ctrl[2] - 0.5) * 160.0;
    let snow = smoothstep(sl - r.snow_blend, sl + r.snow_blend, y) * (1.0 - smoothstep(0.5, 0.78, slope + (nz[1] - 0.5) * 0.2 - (ctrl[2] - 0.5) * 0.3));
    let dirt = dirt * (1.0 - sand);
    let grass = (1.0 - rock - dirt - sand).max(0.0);
    let s = (grass + dirt + rock + sand).max(1e-4);
    let k = (1.0 - snow) / s;
    [grass * k, dirt * k, rock * k, sand * k, snow]
}
