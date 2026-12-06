//! Tileable ground layers: grass, dirt, rock, sand/gravel, snow. Each layer is two RGBA8 images:
//! (sRGB albedo, height) and (normal.xy, roughness, ao). Everything is periodic noise, so the
//! layers tile seamlessly; the shader hides repetition with two-scale sampling.

use crate::noise::*;

pub const LAYERS: usize = 5;

struct Px {
    c: [f32; 3],
    h: f32,
    r: f32,
}

fn lerp3(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    [mix(a[0], b[0], t), mix(a[1], b[1], t), mix(a[2], b[2], t)]
}

fn grass(u: f32, v: f32, s: u32) -> Px {
    let base = fbm_p(u * 4.0, v * 4.0, 5, s, 4, 0.55) * 0.5 + 0.5;
    let fine = fbm_p(u * 32.0, v * 32.0, 3, s + 9, 32, 0.6) * 0.5 + 0.5;
    let (f1, _, id) = cells_p(u * 48.0, v * 48.0, s + 3, 48, 0.9);
    let tuft = (1.0 - f1 * 1.6).max(0.0);
    let dark = [0.035, 0.06, 0.018];
    let green = [0.075, 0.115, 0.03];
    let yellow = [0.16, 0.15, 0.055];
    let soil = [0.075, 0.055, 0.035];
    let mut c = lerp3(dark, green, smoothstep(0.25, 0.75, base * 0.6 + tuft * 0.5));
    c = lerp3(c, yellow, smoothstep(0.55, 0.85, fine * 0.7 + u01(id) * 0.3) * 0.6);
    let bare = smoothstep(0.62, 0.75, 1.0 - base + (fine - 0.5) * 0.3);
    c = lerp3(c, soil, bare * 0.7);
    Px { c, h: (0.35 + tuft * 0.45 + fine * 0.2) * (1.0 - bare * 0.5), r: 0.92 }
}

fn dirt(u: f32, v: f32, s: u32) -> Px {
    let base = fbm_p(u * 6.0, v * 6.0, 5, s, 6, 0.5) * 0.5 + 0.5;
    let (f1, _, id) = cells_p(u * 24.0, v * 24.0, s + 5, 24, 0.95);
    let (g1, _, gid) = cells_p(u * 64.0, v * 64.0, s + 7, 64, 0.95);
    let peb = smoothstep(0.42, 0.22, f1) * (u01(id) > 0.45) as i32 as f32;
    let grit = smoothstep(0.4, 0.15, g1) * (u01(gid) > 0.3) as i32 as f32;
    let soil = lerp3([0.06, 0.042, 0.028], [0.13, 0.095, 0.062], base);
    let stone = lerp3([0.12, 0.115, 0.105], [0.26, 0.24, 0.21], u01(id >> 3));
    let mut c = lerp3(soil, stone, peb);
    c = lerp3(c, [0.17, 0.15, 0.12], grit * 0.5);
    Px { c, h: base * 0.35 + peb * (0.45 + 0.25 * (0.42 - f1).max(0.0) * 4.0) + grit * 0.15, r: mix(0.95, 0.75, peb) }
}

fn rock(u: f32, v: f32, s: u32) -> Px {
    let warp = fbm_p(u * 3.0, v * 3.0, 4, s + 1, 3, 0.5);
    let strata = ((v * 9.0 + warp * 1.4) * core::f32::consts::TAU).sin() * 0.5 + 0.5;
    let mut ridged = 0.0;
    let mut amp = 0.5;
    for o in 0..5 {
        let p = 4 << o;
        let n = noised_p(u * p as f32, v * p as f32, s + 20 + o, p).0;
        ridged += amp * (1.0 - (n * 1.7).abs());
        amp *= 0.5;
    }
    let (f1, f2, id) = cells_p(u * 6.0 + warp * 0.3, v * 6.0, s + 4, 6, 1.0);
    let _ = f1;
    let crack = smoothstep(0.06, 0.0, f2);
    let (_, g2, _) = cells_p(u * 20.0, v * 20.0, s + 8, 20, 1.0);
    let crack2 = smoothstep(0.05, 0.0, g2) * 0.6;
    let lich = fbm_p(u * 16.0, v * 16.0, 3, s + 30, 16, 0.6) * 0.5 + 0.5;
    let tone = u01(id) * 0.25 + strata * 0.15 + ridged * 0.3;
    let mut c = lerp3([0.06, 0.058, 0.055], [0.2, 0.19, 0.175], tone);
    c = lerp3(c, [0.24, 0.2, 0.15], smoothstep(0.55, 0.9, strata) * 0.35);
    let l = smoothstep(0.68, 0.76, lich);
    c = lerp3(c, [0.2, 0.2, 0.09], l * 0.55);
    let l2 = smoothstep(0.7, 0.78, 1.0 - lich) * 0.6;
    c = lerp3(c, [0.05, 0.05, 0.045], l2);
    let cr = crack.max(crack2);
    c = lerp3(c, [0.03, 0.03, 0.028], cr * 0.8);
    let h = ridged * 0.6 + strata * 0.15 + u01(id) * 0.2 - cr * 0.45 + 0.2;
    Px { c, h: h.clamp(0.0, 1.0), r: mix(0.78, 0.6, l) }
}

fn sand(u: f32, v: f32, s: u32) -> Px {
    let base = fbm_p(u * 8.0, v * 8.0, 4, s, 8, 0.5) * 0.5 + 0.5;
    let fine = noised_p(u * 128.0, v * 128.0, s + 2, 128).0 * 0.5 + 0.5;
    let (f1, _, id) = cells_p(u * 40.0, v * 40.0, s + 6, 40, 0.95);
    let peb = smoothstep(0.38, 0.2, f1) * (u01(id) > 0.55) as i32 as f32;
    let mut c = lerp3([0.2, 0.18, 0.15], [0.32, 0.29, 0.24], base * 0.7 + fine * 0.3);
    c = lerp3(c, lerp3([0.1, 0.1, 0.1], [0.36, 0.34, 0.31], u01(id >> 5)), peb);
    Px { c, h: base * 0.3 + fine * 0.15 + peb * 0.5, r: mix(0.95, 0.7, peb) }
}

fn snow(u: f32, v: f32, s: u32) -> Px {
    let base = fbm_p(u * 3.0, v * 3.0, 5, s, 3, 0.55) * 0.5 + 0.5;
    let drift = fbm_p(u * 2.0 + base * 0.6, v * 10.0, 3, s + 4, 2, 0.5) * 0.5 + 0.5;
    let fine = noised_p(u * 96.0, v * 96.0, s + 9, 96).0 * 0.5 + 0.5;
    let c = lerp3([0.62, 0.68, 0.76], [0.86, 0.88, 0.9], smoothstep(0.2, 0.8, base * 0.6 + drift * 0.4));
    Px { c, h: base * 0.55 + drift * 0.35 + fine * 0.1, r: mix(0.55, 0.38, fine) }
}

fn srgb(x: f32) -> u8 {
    let x = x.clamp(0.0, 1.0);
    let s = if x <= 0.0031308 { x * 12.92 } else { 1.055 * x.powf(1.0 / 2.4) - 0.055 };
    (s * 255.0 + 0.5) as u8
}

/// Returns [albedoHeight layers..., normalRough layers...], each res*res*4 bytes.
pub fn layers(res: usize, seed: u32) -> Vec<u8> {
    let px = res * res;
    let mut out = vec![0u8; px * 4 * LAYERS * 2];
    let strength = [1.5f32, 3.0, 6.0, 2.0, 1.2];
    let mut h = vec![0.0f32; px];
    let mut ao = vec![0.0f32; px];
    for l in 0..LAYERS {
        let s = seed.wrapping_add(l as u32 * 977);
        let base_a = l * px * 4;
        let base_n = (LAYERS + l) * px * 4;
        for y in 0..res {
            for x in 0..res {
                let u = x as f32 / res as f32;
                let v = y as f32 / res as f32;
                let p = match l {
                    0 => grass(u, v, s),
                    1 => dirt(u, v, s),
                    2 => rock(u, v, s),
                    3 => sand(u, v, s),
                    _ => snow(u, v, s),
                };
                let i = y * res + x;
                h[i] = p.h;
                out[base_a + i * 4] = srgb(p.c[0]);
                out[base_a + i * 4 + 1] = srgb(p.c[1]);
                out[base_a + i * 4 + 2] = srgb(p.c[2]);
                out[base_a + i * 4 + 3] = (p.h.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                out[base_n + i * 4 + 2] = (p.r.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
            }
        }
        // cheap cavity AO: height relative to a small neighbourhood mean
        let k = (strength[l] * res as f32 / 512.0) * 6.0;
        for y in 0..res {
            for x in 0..res {
                let at = |dx: i32, dy: i32| h[((y as i32 + dy).rem_euclid(res as i32) as usize) * res + (x as i32 + dx).rem_euclid(res as i32) as usize];
                let mut m = 0.0;
                for (dx, dy) in [(-3, 0), (3, 0), (0, -3), (0, 3), (-2, -2), (2, 2), (-2, 2), (2, -2)] {
                    m += at(dx, dy);
                }
                ao[y * res + x] = (1.0 - ((m / 8.0 - at(0, 0)) * 3.0).max(0.0)).clamp(0.3, 1.0);
                let nx = -(at(1, 0) - at(-1, 0)) * k;
                let ny = -(at(0, 1) - at(0, -1)) * k;
                let inv = 1.0 / (nx * nx + ny * ny + 1.0).sqrt();
                let i = (y * res + x) * 4;
                out[base_n + i] = ((nx * inv * 0.5 + 0.5) * 255.0 + 0.5) as u8;
                out[base_n + i + 1] = ((ny * inv * 0.5 + 0.5) * 255.0 + 0.5) as u8;
            }
        }
        for i in 0..px {
            out[base_n + i * 4 + 3] = (ao[i] * 255.0 + 0.5) as u8;
        }
    }
    out
}
