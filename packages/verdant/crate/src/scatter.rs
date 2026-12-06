//! Deterministic rule-based scattering on a jittered grid, output sorted by square cells so the
//! renderer can cull and LOD whole cells at a time.

use crate::noise::*;
use crate::rules::*;
use crate::terrain::Terrain;

pub struct Occupancy {
    pub n: usize,
    pub cell: f32,
    pub half: f32,
    pub bits: Vec<u8>,
}

impl Occupancy {
    pub fn new(size: f32, cell: f32) -> Occupancy {
        let n = (size / cell).ceil() as usize;
        Occupancy { n, cell, half: size * 0.5, bits: vec![0u8; n * n] }
    }
    fn idx(&self, x: f32, z: f32) -> (i32, i32) {
        (((x + self.half) / self.cell) as i32, ((z + self.half) / self.cell) as i32)
    }
    pub fn free(&self, x: f32, z: f32, r: f32) -> bool {
        let (cx, cz) = self.idx(x, z);
        let k = (r / self.cell).ceil() as i32;
        for j in -k..=k {
            for i in -k..=k {
                let (a, b) = (cx + i, cz + j);
                if a < 0 || b < 0 || a >= self.n as i32 || b >= self.n as i32 {
                    continue;
                }
                if (i * i + j * j) as f32 * self.cell * self.cell > r * r + self.cell * self.cell {
                    continue;
                }
                if self.bits[b as usize * self.n + a as usize] != 0 {
                    return false;
                }
            }
        }
        true
    }
    pub fn mark(&mut self, x: f32, z: f32, r: f32) {
        let (cx, cz) = self.idx(x, z);
        let k = (r / self.cell).floor() as i32;
        for j in -k..=k {
            for i in -k..=k {
                let (a, b) = (cx + i, cz + j);
                if a < 0 || b < 0 || a >= self.n as i32 || b >= self.n as i32 {
                    continue;
                }
                if (i * i + j * j) as f32 * self.cell * self.cell > r * r {
                    continue;
                }
                self.bits[b as usize * self.n + a as usize] = 1;
            }
        }
    }
}

/// Species parameter slots (mirrored in src/scatter.ts).
pub fn scatter(t: &Terrain, noise: &[u8], rules: &Rules, sp: &[f32], cell: f32, occ: &mut Occupancy) -> (Vec<u32>, Vec<f32>, usize) {
    let g = |i: usize, d: f32| if i < sp.len() { sp[i] } else { d };
    let density = g(0, 100.0).max(0.01); // per hectare
    let (min_y, max_y, y_fade) = (g(1, -1e9), g(2, 1e9), g(3, 20.0).max(0.1));
    let (max_slope, slope_fade) = (g(4, 0.3), g(5, 0.05).max(0.001));
    let grass_min = g(6, 0.5);
    let rock_aff = g(7, 0.0);
    let (cl_scale, cl_cover, cl_sharp) = (g(8, 300.0).max(1.0), g(9, 1.0), g(10, 4.0));
    let (s_min, s_max) = (g(11, 1.0), g(12, 1.0));
    let radius = g(13, 1.0);
    let water_margin = g(14, 1.0);
    let seed = g(15, 1.0) as u32;
    let snow_max = g(17, 0.3);
    let flow_max = g(18, 1.0);
    let min_slope = g(19, -1.0);
    let dep_max = g(20, 2.0);
    let spacing = (10000.0 / density).sqrt();
    let half = t.size * 0.5;
    let cells = (t.size / cell).ceil() as usize;
    let mut starts = vec![0u32; cells * cells + 1];
    let mut data: Vec<f32> = Vec::new();
    let mut count = 0usize;
    for cz in 0..cells {
        for cx in 0..cells {
            starts[cz * cells + cx] = count as u32;
            let x0 = -half + cx as f32 * cell;
            let z0 = -half + cz as f32 * cell;
            let gi0 = (x0 / spacing).ceil() as i32;
            let gj0 = (z0 / spacing).ceil() as i32;
            let gi1 = ((x0 + cell) / spacing).ceil() as i32;
            let gj1 = ((z0 + cell) / spacing).ceil() as i32;
            for gj in gj0..gj1 {
                for gi in gi0..gi1 {
                    let h = hash2(gi, gj, seed);
                    let x = (gi as f32 + u01(h)) * spacing;
                    let z = (gj as f32 + u01(hash1(h, 1))) * spacing;
                    if x < -half + 2.0 || z < -half + 2.0 || x > half - 4.0 || z > half - 4.0 {
                        continue;
                    }
                    let y = t.height(x, z);
                    let nrm = t.rgba(&t.normal, x, z);
                    let ctrl = t.rgba(&t.control, x, z);
                    let nz = sample_noise(noise, x, z, rules.noise_tile);
                    let w = weights(y, nrm[2], ctrl, nz, rules);
                    let slope = 1.0 - nrm[2];
                    let mut p = 1.0f32;
                    p *= smoothstep(min_y - y_fade, min_y + y_fade, y) * (1.0 - smoothstep(max_y - y_fade, max_y + y_fade, y));
                    p *= 1.0 - smoothstep(max_slope - slope_fade, max_slope + slope_fade, slope);
                    let ground = if rock_aff > 0.0 { mix(w[0] + w[1], w[2] + w[1] * 0.7, rock_aff) } else { w[0] + w[1] * 0.6 };
                    p *= smoothstep(grass_min - 0.15, grass_min + 0.15, ground);
                    p *= 1.0 - smoothstep(snow_max - 0.1, snow_max + 0.1, w[4]);
                    p *= 1.0 - smoothstep(flow_max - 0.1, flow_max + 0.1, ctrl[0]);
                    p *= smoothstep(min_slope - 0.04, min_slope + 0.04, slope);
                    p *= 1.0 - smoothstep(dep_max - 0.15, dep_max + 0.15, ctrl[1]);
                    if y < rules.water + water_margin {
                        continue;
                    }
                    if cl_cover < 1.0 {
                        let c = fbm(x / cl_scale, z / cl_scale, 4, seed ^ 0xc1u32) * 0.5 + 0.5;
                        p *= ((c - (1.0 - cl_cover)) * cl_sharp + 0.5).clamp(0.0, 1.0);
                    }
                    if u01(hash1(h, 2)) >= p {
                        continue;
                    }
                    if radius > 0.0 {
                        if !occ.free(x, z, radius) {
                            continue;
                        }
                        occ.mark(x, z, radius);
                    }
                    let s = mix(s_min, s_max, u01(hash1(h, 3)).powf(1.5));
                    let nx = nrm[0] * 2.0 - 1.0;
                    let nzz = nrm[1] * 2.0 - 1.0;
                    data.extend_from_slice(&[x, y, z, u01(hash1(h, 4)) * core::f32::consts::TAU, s, nx, nzz, u01(hash1(h, 5))]);
                    count += 1;
                }
            }
        }
    }
    starts[cells * cells] = count as u32;
    (starts, data, cells)
}
