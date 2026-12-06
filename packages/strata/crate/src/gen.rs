//! Procedural test / demo geometry: very dense displaced rocks, monoliths, rings and terrain
//! tiles with sediment-layer erosion and vertex colours. Deterministic for a given seed.
//! (Lives in the crate because it is ~20x faster than JS and doubles as a test-mesh source.)

pub struct GenMesh {
    pub positions: Vec<f32>,
    pub normals: Vec<f32>,
    pub colors: Vec<u8>,
    pub uvs: Option<Vec<f32>>,
    pub indices: Vec<u32>,
}

struct Noise {
    p: [u8; 512],
}

impl Noise {
    fn new(seed: u32) -> Self {
        let mut perm: [u8; 256] = core::array::from_fn(|i| i as u8);
        let mut s = seed.wrapping_mul(747796405).wrapping_add(2891336453) | 1;
        for i in (1..256).rev() {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            let j = (s % (i as u32 + 1)) as usize;
            perm.swap(i, j);
        }
        let mut p = [0u8; 512];
        for i in 0..512 {
            p[i] = perm[i & 255];
        }
        Noise { p }
    }
    #[inline]
    fn grad(h: u8, x: f32, y: f32, z: f32) -> f32 {
        let h = h & 15;
        let u = if h < 8 { x } else { y };
        let v = if h < 4 {
            y
        } else if h == 12 || h == 14 {
            x
        } else {
            z
        };
        (if h & 1 == 0 { u } else { -u }) + (if h & 2 == 0 { v } else { -v })
    }
    /// Improved Perlin noise, roughly in [-1, 1].
    fn noise(&self, x: f32, y: f32, z: f32) -> f32 {
        let fx = x.floor();
        let fy = y.floor();
        let fz = z.floor();
        let xi = (fx as i32 & 255) as usize;
        let yi = (fy as i32 & 255) as usize;
        let zi = (fz as i32 & 255) as usize;
        let (x, y, z) = (x - fx, y - fy, z - fz);
        let fade = |t: f32| t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
        let (u, v, w) = (fade(x), fade(y), fade(z));
        let p = &self.p;
        let a = p[xi] as usize + yi;
        let aa = p[a] as usize + zi;
        let ab = p[a + 1] as usize + zi;
        let b = p[xi + 1] as usize + yi;
        let ba = p[b] as usize + zi;
        let bb = p[b + 1] as usize + zi;
        let lerp = |t: f32, a: f32, b: f32| a + t * (b - a);
        lerp(
            w,
            lerp(
                v,
                lerp(u, Self::grad(p[aa], x, y, z), Self::grad(p[ba], x - 1.0, y, z)),
                lerp(u, Self::grad(p[ab], x, y - 1.0, z), Self::grad(p[bb], x - 1.0, y - 1.0, z)),
            ),
            lerp(
                v,
                lerp(u, Self::grad(p[aa + 1], x, y, z - 1.0), Self::grad(p[ba + 1], x - 1.0, y, z - 1.0)),
                lerp(u, Self::grad(p[ab + 1], x, y - 1.0, z - 1.0), Self::grad(p[bb + 1], x - 1.0, y - 1.0, z - 1.0)),
            ),
        )
    }
    fn fbm(&self, p: [f32; 3], oct: u32, lac: f32, gain: f32) -> f32 {
        let mut a = 0.5;
        let mut f = 1.0;
        let mut s = 0.0;
        for i in 0..oct {
            let o = i as f32 * 17.13;
            s += a * self.noise(p[0] * f + o, p[1] * f - o, p[2] * f + o * 0.5);
            f *= lac;
            a *= gain;
        }
        s
    }
    fn ridged(&self, p: [f32; 3], oct: u32) -> f32 {
        let mut a = 0.5;
        let mut f = 1.0;
        let mut s = 0.0;
        let mut wgt = 1.0f32;
        for i in 0..oct {
            let o = i as f32 * 31.7;
            let n = 1.0 - self.noise(p[0] * f + o, p[1] * f + o, p[2] * f - o).abs();
            let n = n * n * wgt;
            wgt = (n * 2.0).clamp(0.0, 1.0);
            s += n * a;
            f *= 2.03;
            a *= 0.5;
        }
        s
    }
}

fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn mix3(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t]
}

/// Sediment palette (linear RGB) indexed by a layer coordinate.
fn strata_color(n: &Noise, layer: f32, p: [f32; 3], kind: u32) -> [f32; 3] {
    let pal: [[f32; 3]; 5] = if kind == 3 {
        [[0.16, 0.13, 0.10], [0.30, 0.24, 0.17], [0.22, 0.19, 0.15], [0.42, 0.36, 0.28], [0.12, 0.11, 0.10]]
    } else {
        [[0.46, 0.25, 0.14], [0.62, 0.42, 0.26], [0.38, 0.21, 0.13], [0.68, 0.52, 0.36], [0.54, 0.33, 0.19]]
    };
    let l = layer.rem_euclid(5.0);
    let i = l.floor() as usize % 5;
    let j = (i + 1) % 5;
    let t = smoothstep(0.45, 1.0, l.fract());
    let c = mix3(pal[i], pal[j], t);
    // pull the bands towards a common base colour, more in some places than others, so the
    // layering reads as weathered sediment rather than stripes
    let base = if kind == 3 { [0.24, 0.20, 0.15] } else { [0.56, 0.36, 0.22] };
    let patch = smoothstep(-0.35, 0.45, n.fbm([p[0] * 1.3 + 5.0, p[1] * 0.9, p[2] * 1.3], 3, 2.0, 0.5));
    let c = mix3(base, c, 0.25 + 0.4 * patch);
    let v = 0.86 + 0.28 * n.fbm([p[0] * 7.0, p[1] * 7.0, p[2] * 7.0], 3, 2.1, 0.5);
    // desert varnish: darker streaks running down the surface
    let streak = smoothstep(0.15, 0.6, n.fbm([p[0] * 9.0, p[1] * 0.8, p[2] * 9.0], 3, 2.0, 0.5));
    let v = v * (1.0 - 0.28 * streak);
    [c[0] * v, c[1] * v, c[2] * v]
}

struct Builder {
    pos: Vec<f32>,
    col: Vec<u8>,
    idx: Vec<u32>,
}

impl Builder {
    fn push(&mut self, p: [f32; 3], c: [f32; 3]) {
        self.pos.extend_from_slice(&p);
        for k in 0..3 {
            self.col.push((c[k].clamp(0.0, 1.0) * 255.0).round() as u8);
        }
        self.col.push(255);
    }
    fn finish(self, uvs: Option<Vec<f32>>) -> GenMesh {
        let nv = self.pos.len() / 3;
        let mut nrm = vec![0f32; nv * 3];
        for t in self.idx.chunks_exact(3) {
            let (a, b, c) = (t[0] as usize, t[1] as usize, t[2] as usize);
            let pa = [self.pos[a * 3], self.pos[a * 3 + 1], self.pos[a * 3 + 2]];
            let pb = [self.pos[b * 3], self.pos[b * 3 + 1], self.pos[b * 3 + 2]];
            let pc = [self.pos[c * 3], self.pos[c * 3 + 1], self.pos[c * 3 + 2]];
            let n = crate::math::cross(crate::math::sub(pb, pa), crate::math::sub(pc, pa));
            for &v in &[a, b, c] {
                nrm[v * 3] += n[0];
                nrm[v * 3 + 1] += n[1];
                nrm[v * 3 + 2] += n[2];
            }
        }
        for v in 0..nv {
            let n = crate::math::normalize([nrm[v * 3], nrm[v * 3 + 1], nrm[v * 3 + 2]]);
            nrm[v * 3..v * 3 + 3].copy_from_slice(&n);
        }
        GenMesh { positions: self.pos, normals: nrm, colors: self.col, uvs, indices: self.idx }
    }
}

/// Generate a procedural mesh with roughly `target_tris` triangles.
/// kind: 0 boulder, 1 monolith/spire, 2 ring, 3 terrain tile (open borders).
pub fn generate(kind: u32, seed: u32, target_tris: u32) -> GenMesh {
    let n = Noise::new(seed);
    let fs = seed as f32 * 0.6180339;
    let off = [fs * 13.1 % 97.0, fs * 7.7 % 89.0, fs * 3.3 % 83.0];
    let target = target_tris.max(64) as f32;
    let mut b = Builder { pos: Vec::new(), col: Vec::new(), idx: Vec::new() };
    match kind {
        2 => {
            // natural arch: an upright torus (closed genus-1 manifold) half sunk into the
            // ground, with a tube that thins towards the top and erodes unevenly
            let m = ((target / 2.0 / 3.0).sqrt()).max(4.0) as usize; // tube segments
            let nn = m * 3; // ring segments
            let (rr, r0) = (1.0f32, 0.36f32);
            let cy = 0.72f32;
            for i in 0..nn {
                let u = i as f32 / nn as f32 * core::f32::consts::TAU;
                // ring in the xy plane (upright); s = 1 at the crown, -1 at the buried bottom
                let cu = [u.cos(), u.sin(), 0.0];
                let crown = cu[1];
                let thin = 1.0 - 0.28 * smoothstep(0.0, 1.0, crown) + 0.25 * smoothstep(0.2, -0.6, crown);
                let wob = 1.0 + 0.22 * n.fbm([cu[0] * 1.7 + off[0], cu[1] * 1.7 + off[1], off[2]], 3, 2.0, 0.5);
                let ru = r0 * thin * wob;
                for j in 0..m {
                    let v = j as f32 / m as f32 * core::f32::consts::TAU;
                    let dir = [cu[0] * v.cos(), cu[1] * v.cos(), -v.sin()]; // proper rotation of the flat torus: winding stays outward
                    let base = [cu[0] * rr, cu[1] * rr, 0.0];
                    let p0 = [base[0] + dir[0] * ru, base[1] + dir[1] * ru + cy, base[2] + dir[2] * ru * 1.15];
                    let q = [p0[0] * 1.3 + off[0], p0[1] * 1.3 + off[1], p0[2] * 1.3 + off[2]];
                    let layer = p0[1] * 6.0 + 0.9 * n.fbm([q[0] * 0.8, q[1] * 0.8, q[2] * 0.8], 3, 2.0, 0.5);
                    let gmask = smoothstep(-0.15, 0.35, n.fbm([q[0] * 0.9 + 3.0, q[1] * 0.5, q[2] * 0.9], 2, 2.0, 0.5));
                    let groove = smoothstep(0.78, 0.97, layer.fract()) * gmask;
                    let disp = 0.07 * n.ridged([q[0] * 2.0, q[1] * 2.0, q[2] * 2.0], 6) - 0.035 * groove
                        + 0.012 * n.fbm([q[0] * 30.0, q[1] * 30.0, q[2] * 30.0], 5, 2.0, 0.55)
                        + 0.08 * n.fbm([q[0] * 0.7, q[1] * 0.7, q[2] * 0.7], 2, 2.0, 0.5);
                    let r = (ru + disp).max(0.05);
                    let p = [base[0] + dir[0] * r, base[1] + dir[1] * r + cy, base[2] + dir[2] * r * 1.15];
                    b.push(p, strata_color(&n, layer, q, kind));
                }
            }
            for i in 0..nn {
                for j in 0..m {
                    let a = (i * m + j) as u32;
                    let bb = (((i + 1) % nn) * m + j) as u32;
                    let c = (((i + 1) % nn) * m + (j + 1) % m) as u32;
                    let d = (i * m + (j + 1) % m) as u32;
                    b.idx.extend_from_slice(&[a, c, bb, a, d, c]);
                }
            }
            b.finish(None)
        }
        3 => {
            // terrain tile: heightfield on [-1,1]^2, open borders
            let g = ((target / 2.0).sqrt()).max(2.0) as usize;
            let mut uvs = Vec::with_capacity((g + 1) * (g + 1) * 2);
            for j in 0..=g {
                for i in 0..=g {
                    let x = i as f32 / g as f32 * 2.0 - 1.0;
                    let z = j as f32 / g as f32 * 2.0 - 1.0;
                    let q = [x * 1.6 + off[0], 0.0, z * 1.6 + off[2]];
                    let ridge = n.ridged([q[0] * 1.2, 0.3, q[2] * 1.2], 8);
                    let hills = n.fbm([q[0] * 0.6, 1.7, q[2] * 0.6], 4, 2.0, 0.5);
                    let mut h = 0.22 * ridge + 0.18 * hills;
                    let layer = h * 22.0 + 0.5 * n.fbm([q[0] * 3.0, 0.0, q[2] * 3.0], 3, 2.0, 0.5);
                    h -= 0.008 * smoothstep(0.75, 0.97, layer.fract());
                    h += 0.004 * n.fbm([q[0] * 40.0, 5.0, q[2] * 40.0], 5, 2.0, 0.55);
                    // fade to 0 at the rim so tiles sit on the ground plane
                    let rim = smoothstep(1.0, 0.75, x.abs().max(z.abs()));
                    h *= rim;
                    b.push([x, h, z], strata_color(&n, layer, q, kind));
                    uvs.push(i as f32 / g as f32);
                    uvs.push(j as f32 / g as f32);
                }
            }
            let row = g + 1;
            for j in 0..g {
                for i in 0..g {
                    let a = (j * row + i) as u32;
                    let bb = a + 1;
                    let c = a + row as u32 + 1;
                    let d = a + row as u32;
                    b.idx.extend_from_slice(&[a, d, c, a, c, bb]);
                }
            }
            b.finish(Some(uvs))
        }
        _ => {
            // spherified cube with exactly shared edge vertices (integer lattice keys)
            let res = ((target / 12.0).sqrt()).max(2.0) as i32;
            let mut map = std::collections::HashMap::<u64, u32>::with_capacity((6 * (res + 1) * (res + 1)) as usize);
            let spire = kind == 1;
            let mut vid = |b: &mut Builder, ix: i32, iy: i32, iz: i32| -> u32 {
                let key = ((ix as u64) << 42) | ((iy as u64) << 21) | iz as u64;
                if let Some(&v) = map.get(&key) {
                    return v;
                }
                let c = [ix as f32 / res as f32 * 2.0 - 1.0, iy as f32 / res as f32 * 2.0 - 1.0, iz as f32 / res as f32 * 2.0 - 1.0];
                let (x2, y2, z2) = (c[0] * c[0], c[1] * c[1], c[2] * c[2]);
                let d = [
                    c[0] * (1.0 - y2 / 2.0 - z2 / 2.0 + y2 * z2 / 3.0).max(0.0).sqrt(),
                    c[1] * (1.0 - z2 / 2.0 - x2 / 2.0 + z2 * x2 / 3.0).max(0.0).sqrt(),
                    c[2] * (1.0 - x2 / 2.0 - y2 / 2.0 + x2 * y2 / 3.0).max(0.0).sqrt(),
                ];
                let q = [d[0] + off[0], d[1] + off[1], d[2] + off[2]];
                let (p, layer) = if spire {
                    let lump = 0.42 * n.fbm([q[0] * 1.1, q[1] * 1.1, q[2] * 1.1], 4, 2.0, 0.5);
                    // blunt lower half (broad foot instead of an ellipsoid tip): sigma -> sigma^0.35
                    let sig = (d[0] * d[0] + d[2] * d[2]).sqrt();
                    let foot = if d[1] < 0.0 && sig > 1e-6 { sig.powf(0.35) / sig } else { 1.0 };
                    let dd = [d[0] * foot, d[1], d[2] * foot];
                    let sig2 = sig * foot;
                    let mut p = [dd[0] * 0.45 * (1.0 + lump), d[1] * 1.9, dd[2] * 0.45 * (1.0 + lump)];
                    // irregular taper (necks and bulges along the height) + slight twist
                    let h01 = (p[1] / 1.9 + 1.0) * 0.5;
                    let neck = 0.22 * n.fbm([off[0], p[1] * 0.9 + off[1], off[2]], 3, 2.0, 0.5);
                    let tap = (1.0 - 0.45 * h01 + neck).max(0.25);
                    let ang = p[1] * 0.35;
                    let (s, c2) = ang.sin_cos();
                    let (px, pz) = (p[0] * tap, p[2] * tap);
                    p[0] = px * c2 - pz * s;
                    p[2] = px * s + pz * c2;
                    // lean: the axis wanders sideways with height
                    p[0] += 0.22 * h01 * h01 + 0.08 * n.fbm([p[1] * 0.6 + off[0], 2.0, off[2]], 2, 2.0, 0.5);
                    p[2] += 0.08 * n.fbm([7.0 + off[0], p[1] * 0.6, off[2]], 2, 2.0, 0.5);
                    let layer = p[1] * 5.0 + 0.8 * n.fbm([q[0] * 1.5, q[1] * 1.5, q[2] * 1.5], 3, 2.0, 0.5);
                    let gmask = smoothstep(-0.15, 0.35, n.fbm([q[0] * 0.9 + 3.0, q[1] * 0.5, q[2] * 0.9], 2, 2.0, 0.5));
                    let groove = smoothstep(0.72, 0.96, layer.fract()) * gmask;
                    let ax = 0.22 * h01 * h01;
                    let rad = [p[0] - ax, 0.0, p[2]];
                    let rl = crate::math::len(rad).max(1e-6);
                    // vertical fluting (rain runnels) breaks up the horizontal layering
                    let flute = n.ridged([q[0] * 5.0, q[1] * 0.7, q[2] * 5.0], 4);
                    let disp = 0.10 * n.ridged([q[0] * 2.2, q[1] * 2.2, q[2] * 2.2], 7) - 0.04 * groove + 0.06 * flute
                        + 0.010 * n.fbm([q[0] * 36.0, q[1] * 36.0, q[2] * 36.0], 5, 2.0, 0.55);
                    // fade the radial displacement out at the poles (it would otherwise extrude them)
                    let disp = disp * smoothstep(0.0, 0.35, sig2);
                    let s2 = (rl + disp).max(0.02) / rl;
                    let ydisp = if d[1] > 0.9 { disp } else { 0.0 };
                    ([ax + (p[0] - ax) * s2, p[1] + 1.9 - 0.1 + ydisp, p[2] * s2], layer)
                } else {
                    let warp = n.fbm([q[0] * 0.8, q[1] * 0.8, q[2] * 0.8], 3, 2.0, 0.5);
                    let mut r = 1.0 + 0.28 * warp;
                    r += 0.11 * n.ridged([q[0] * 2.4 + warp, q[1] * 2.4, q[2] * 2.4], 7);
                    r += 0.04 * n.ridged([q[0] * 4.5, q[1] * 1.0, q[2] * 4.5], 4);
                    let sc = [1.0 + 0.25 * (fs * 3.1).sin(), 0.84, 1.0 + 0.2 * (fs * 1.7).cos()];
                    let p0 = [d[0] * r * sc[0], d[1] * r * sc[1], d[2] * r * sc[2]];
                    let layer = p0[1] * 8.0 + 0.5 * n.fbm([q[0] * 1.4, q[1] * 1.4, q[2] * 1.4], 3, 2.0, 0.5);
                    let gmask = smoothstep(-0.15, 0.35, n.fbm([q[0] * 0.9 + 3.0, q[1] * 0.5, q[2] * 0.9], 2, 2.0, 0.5));
                    let groove = smoothstep(0.74, 0.96, layer.fract()) * gmask;
                    r -= 0.035 * groove;
                    r += 0.008 * n.fbm([q[0] * 42.0, q[1] * 42.0, q[2] * 42.0], 6, 2.0, 0.55);
                    let mut p = [d[0] * r * sc[0], d[1] * r * sc[1], d[2] * r * sc[2]];
                    // flattened base so boulders sit on the ground
                    let base = -0.5;
                    if p[1] < base {
                        p[1] = base + (p[1] - base) * 0.15;
                    }
                    ([p[0], p[1] - base * 0.85, p[2]], layer)
                };
                let id = (b.pos.len() / 3) as u32;
                b.push(p, strata_color(&n, layer, q, kind));
                map.insert(key, id);
                id
            };
            // 6 faces: (fixed axis, fixed value, u axis, v axis) with outward winding
            let faces: [(usize, i32, usize, usize); 6] = [(0, res, 1, 2), (0, 0, 2, 1), (1, res, 2, 0), (1, 0, 0, 2), (2, res, 0, 1), (2, 0, 1, 0)];
            for &(ax, val, ua, va) in &faces {
                for j in 0..res {
                    for i in 0..res {
                        let mut ids = [0u32; 4];
                        for (k, (di, dj)) in [(0, 0), (1, 0), (1, 1), (0, 1)].iter().enumerate() {
                            let mut c = [0i32; 3];
                            c[ax] = val;
                            c[ua] = i + di;
                            c[va] = j + dj;
                            ids[k] = vid(&mut b, c[0], c[1], c[2]);
                        }
                        b.idx.extend_from_slice(&[ids[0], ids[1], ids[2], ids[0], ids[2], ids[3]]);
                    }
                }
            }
            b.finish(None)
        }
    }
}
