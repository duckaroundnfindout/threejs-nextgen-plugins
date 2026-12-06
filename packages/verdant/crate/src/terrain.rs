//! Heightfield generation: derivative-damped, domain-warped fBm + ridged multifractal, valley
//! carving along polylines, particle hydraulic erosion + thermal erosion at `erosion_res`,
//! Catmull-Rom upsampling with slope-aware fine detail, then the derived maps the renderer uses
//! (normals, flow / sediment / cavity control map, a height mip pyramid and per-leaf min/max).

use crate::noise::*;

pub struct Terrain {
    pub n: usize,
    pub size: f32,
    pub d: f32,
    pub h: Vec<f32>,
    /// RGBA8: normal.x*0.5+0.5, normal.z*0.5+0.5, normal.y, 255
    pub normal: Vec<u8>,
    /// RGBA8: flow, sediment, macro concavity (0.5 = flat), small-scale cavity (0.5 = flat)
    pub control: Vec<u8>,
    /// mip levels 1.. of the height pyramid, concatenated (level k is (n>>k)^2)
    pub mips: Vec<f32>,
    pub mip_count: usize,
    /// per leaf node: (min, max) heights
    pub leaf: Vec<f32>,
    pub leaf_n: usize,
    pub timings: [f32; 4],
}

pub struct Params<'a>(pub &'a [f32]);
impl<'a> Params<'a> {
    pub fn g(&self, i: usize, d: f32) -> f32 {
        if i < self.0.len() { self.0[i] } else { d }
    }
}

// parameter slots (mirrored in src/terrain-gen.ts)
const P_HEIGHT: usize = 0;
const P_SCALE: usize = 1;
const P_OCT: usize = 2;
const P_RIDGES: usize = 3;
const P_WARP: usize = 4;
const P_DROPLETS: usize = 5;
const P_STRENGTH: usize = 6;
const P_THERMAL: usize = 7;
const P_TALUS: usize = 8;
const P_EDGE_RISE: usize = 9;
const P_EDGE_WIDTH: usize = 10;
const P_ERODE_RES: usize = 11;
const P_DETAIL: usize = 12;
const P_BASE: usize = 13;
const P_LEAF: usize = 14;
const P_USER_SCALE: usize = 15;
const P_LIFE: usize = 16;
const P_DEPOSIT: usize = 17;
const P_ERODE: usize = 18;
const P_CRAG: usize = 19;
const P_DAMP: usize = 20;

fn base_height(x: f32, z: f32, p: &Params, seed: u32) -> f32 {
    let hgt = p.g(P_HEIGHT, 800.0);
    let fs = p.g(P_SCALE, 2000.0).max(1.0);
    let oct = p.g(P_OCT, 9.0) as u32;
    let ridges = p.g(P_RIDGES, 0.5);
    let warp = p.g(P_WARP, 0.4);
    let (px, pz) = (x / fs, z / fs);
    // domain warp
    let wx = px + warp * 0.6 * fbm(px * 1.3 + 3.1, pz * 1.3 - 7.7, 4, seed ^ 0x51);
    let wz = pz + warp * 0.6 * fbm(px * 1.3 - 5.3, pz * 1.3 + 1.9, 4, seed ^ 0x93);
    // derivative-damped fBm: flat valleys, sharp eroded-looking ridges
    let (mut a, mut b, mut dx, mut dz) = (0.0f32, 1.0f32, 0.0f32, 0.0f32);
    let (mut qx, mut qz) = (wx * 2.0, wz * 2.0);
    for i in 0..oct {
        let (v, ddx, ddz) = noised(qx, qz, seed.wrapping_add(i * 7919));
        dx += ddx;
        dz += ddz;
        a += b * v / (1.0 + p.g(P_DAMP, 0.35) * (dx * dx + dz * dz));
        b *= 0.5;
        let nx = 1.6 * qx - 1.2 * qz;
        let nz = 1.2 * qx + 1.6 * qz;
        qx = nx;
        qz = nz;
    }
    // ridged multifractal for the peaks
    let (mut r, mut w, mut amp, mut norm) = (0.0f32, 1.0f32, 1.0f32, 0.0f32);
    let (mut rx, mut rz) = (wx * 1.7 + 11.0, wz * 1.7 - 4.0);
    for i in 0..6u32 {
        let n = noised(rx, rz, seed.wrapping_add(0x7777 + i * 131)).0;
        let mut s = 1.0 - (n * 1.6).abs();
        s *= s;
        s *= w;
        w = (s * 1.8).clamp(0.0, 1.0);
        r += s * amp;
        norm += amp;
        amp *= 0.5;
        let nx = 1.6 * rx - 1.2 * rz;
        let nz = 1.2 * rx + 1.6 * rz;
        rx = nx;
        rz = nz;
    }
    r /= norm;
    let mask = smoothstep(-0.35, 0.55, fbm(px * 0.45 + 2.0, pz * 0.45 - 1.0, 3, seed ^ 0x1234));
    let e = (0.5 + 0.75 * a).clamp(0.0, 1.2);
    let hh = mix(e * 0.8, r * 1.1 + e * 0.15, ridges * (0.5 + 0.5 * mask));
    p.g(P_BASE, 0.0) + hgt * hh * (0.55 + 0.45 * mask)
}

/// Distance from point to a polyline, with interpolated floor height at the closest point.
fn polyline(x: f32, z: f32, pts: &[f32]) -> (f32, f32) {
    let n = pts.len() / 3;
    let mut best = (f32::MAX, 0.0);
    for i in 0..n.saturating_sub(1) {
        let (ax, az, ay) = (pts[i * 3], pts[i * 3 + 1], pts[i * 3 + 2]);
        let (bx, bz, by) = (pts[i * 3 + 3], pts[i * 3 + 4], pts[i * 3 + 5]);
        let (ex, ez) = (bx - ax, bz - az);
        let l2 = (ex * ex + ez * ez).max(1e-6);
        let t = (((x - ax) * ex + (z - az) * ez) / l2).clamp(0.0, 1.0);
        let (cx, cz) = (ax + ex * t - x, az + ez * t - z);
        let d = (cx * cx + cz * cz).sqrt();
        if d < best.0 {
            best = (d, ay + (by - ay) * t);
        }
    }
    best
}

fn carve(h: f32, x: f32, z: f32, carve: &[f32], seed: u32) -> f32 {
    if carve.is_empty() {
        return h;
    }
    let paths = carve[0] as usize;
    let mut o = 1;
    let mut out = h;
    for _ in 0..paths {
        if o + 3 > carve.len() {
            break;
        }
        let np = carve[o] as usize;
        let width = carve[o + 1].max(1.0);
        let floor = carve[o + 2].clamp(0.0, 0.95);
        let pts = &carve[o + 3..(o + 3 + np * 3).min(carve.len())];
        o += 3 + np * 3;
        // meander the profile a little so valley walls are not perfectly parallel
        let wob = 1.0 + 0.25 * fbm(x / 700.0, z / 700.0, 3, seed ^ 0xbeef);
        let (d, fy) = polyline(x, z, pts);
        // spurs and side gullies: perturb the distance with noise that grows away from the floor
        let spur = 0.3 * width * fbm(x / 260.0, z / 260.0, 4, seed ^ 0x5b0) * smoothstep(floor * width, width, d);
        let t = ((d + spur) / (width * wob)).clamp(0.0, 1.0);
        let s = smoothstep(floor, 1.0, t);
        // U-shaped (glacial) cross-section: flat floor, then walls rising with a soft shoulder
        let floor_h = fy + 2.5 * fbm(x / 90.0, z / 90.0, 3, seed ^ 0x77) * smoothstep(0.0, floor.max(0.05), t);
        // scale the relief above the floor (keeps ridges and gullies running into the valley)
        let carved = floor_h + (out - floor_h).max(0.0) * s.powf(1.3);
        out = out.min(carved);
    }
    out
}

#[inline(always)]
fn sample_bilinear(h: &[f32], n: usize, x: f32, y: f32) -> f32 {
    let x = x.clamp(0.0, (n - 1) as f32 - 0.001);
    let y = y.clamp(0.0, (n - 1) as f32 - 0.001);
    let ix = x as usize;
    let iy = y as usize;
    let fx = x - ix as f32;
    let fy = y - iy as f32;
    let i = iy * n + ix;
    let a = h[i] + (h[i + 1] - h[i]) * fx;
    let b = h[i + n] + (h[i + n + 1] - h[i + n]) * fx;
    a + (b - a) * fy
}

/// Particle hydraulic erosion (after Hans Beyer / Sebastian Lague), heights normalised to [0,1].
fn erode(h: &mut [f32], flow: &mut [f32], dep: &mut [f32], e: usize, droplets: usize, seed: u32, p: &Params) {
    let inertia = 0.05f32;
    let cap_k = 4.0 * p.g(P_STRENGTH, 1.0);
    let min_cap = 0.01f32;
    let deposit = p.g(P_DEPOSIT, 0.3);
    let erode_k = p.g(P_ERODE, 0.3);
    let evaporate = 0.015f32;
    let gravity = 4.0f32;
    let life = p.g(P_LIFE, 30.0) as usize;
    // brush
    let r = 3i32;
    let mut brush: Vec<(i32, i32, f32)> = Vec::new();
    let mut wsum = 0.0;
    for j in -r..=r {
        for i in -r..=r {
            let d = ((i * i + j * j) as f32).sqrt();
            if d < r as f32 {
                let w = 1.0 - d / r as f32;
                wsum += w;
                brush.push((i, j, w));
            }
        }
    }
    for b in brush.iter_mut() {
        b.2 /= wsum;
    }
    let mut rng = Rng(seed | 1);
    let lim = (e - 2) as f32;
    for _ in 0..droplets {
        let mut px = 1.0 + rng.f() * (lim - 1.0);
        let mut py = 1.0 + rng.f() * (lim - 1.0);
        let (mut dx, mut dy) = (0.0f32, 0.0f32);
        let (mut speed, mut water, mut sed) = (1.0f32, 1.0f32, 0.0f32);
        for _ in 0..life {
            let ix = px as usize;
            let iy = py as usize;
            let fx = px - ix as f32;
            let fy = py - iy as f32;
            let i = iy * e + ix;
            let (h00, h10, h01, h11) = (h[i], h[i + 1], h[i + e], h[i + e + 1]);
            let gx = (h10 - h00) * (1.0 - fy) + (h11 - h01) * fy;
            let gy = (h01 - h00) * (1.0 - fx) + (h11 - h10) * fx;
            let hc = h00 * (1.0 - fx) * (1.0 - fy) + h10 * fx * (1.0 - fy) + h01 * (1.0 - fx) * fy + h11 * fx * fy;
            dx = dx * inertia - gx * (1.0 - inertia);
            dy = dy * inertia - gy * (1.0 - inertia);
            let len = (dx * dx + dy * dy).sqrt();
            if len < 1e-9 {
                break;
            }
            dx /= len;
            dy /= len;
            px += dx;
            py += dy;
            if px < 1.0 || py < 1.0 || px >= lim || py >= lim {
                break;
            }
            let nh = sample_bilinear(h, e, px, py);
            let dh = nh - hc;
            let cap = (-dh).max(min_cap) * speed * water * cap_k;
            if sed > cap || dh > 0.0 {
                let amt = if dh > 0.0 { dh.min(sed) } else { (sed - cap) * deposit };
                sed -= amt;
                let w = [(1.0 - fx) * (1.0 - fy), fx * (1.0 - fy), (1.0 - fx) * fy, fx * fy];
                let id = [i, i + 1, i + e, i + e + 1];
                for k in 0..4 {
                    h[id[k]] += amt * w[k];
                    dep[id[k]] += amt * w[k];
                }
            } else {
                let amt = ((cap - sed) * erode_k).min(-dh);
                for &(bx, by, w) in brush.iter() {
                    let x = ix as i32 + bx;
                    let y = iy as i32 + by;
                    if x < 0 || y < 0 || x >= e as i32 || y >= e as i32 {
                        continue;
                    }
                    let k = y as usize * e + x as usize;
                    let take = (amt * w).min(h[k].max(0.0));
                    h[k] -= take;
                    dep[k] -= take * 0.5;
                }
                sed += amt;
            }
            flow[i] += water;
            speed = (speed * speed - dh * gravity).max(0.0).sqrt();
            water *= 1.0 - evaporate;
        }
    }
}

/// Thermal erosion: material above the talus angle slides to the lowest neighbour (scree).
fn thermal(h: &mut [f32], dep: &mut [f32], e: usize, iters: usize, talus: f32) {
    let off: [(i32, i32, f32); 8] = [
        (1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
        (1, 1, 1.414), (-1, 1, 1.414), (1, -1, 1.414), (-1, -1, 1.414),
    ];
    for _ in 0..iters {
        for y in 1..e - 1 {
            for x in 1..e - 1 {
                let i = y * e + x;
                let hc = h[i];
                let mut best = 0.0f32;
                let mut bi = i;
                for &(ox, oy, dist) in off.iter() {
                    let j = (y as i32 + oy) as usize * e + (x as i32 + ox) as usize;
                    let s = (hc - h[j]) / dist;
                    if s > best {
                        best = s;
                        bi = j;
                    }
                }
                if best > talus {
                    let mv = (best - talus) * 0.25;
                    h[i] -= mv;
                    h[bi] += mv;
                    dep[bi] += mv;
                }
            }
        }
    }
}

#[inline(always)]
fn cr(p0: f32, p1: f32, p2: f32, p3: f32, t: f32) -> f32 {
    let t2 = t * t;
    0.5 * ((2.0 * p1) + (-p0 + p2) * t + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2 + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t2 * t)
}

fn upsample(src: &[f32], e: usize, n: usize) -> Vec<f32> {
    if e == n {
        return src.to_vec();
    }
    let mut out = vec![0.0f32; n * n];
    let s = e as f32 / n as f32;
    let at = |x: i32, y: i32| src[(y.clamp(0, e as i32 - 1) as usize) * e + x.clamp(0, e as i32 - 1) as usize];
    for j in 0..n {
        let v = j as f32 * s;
        let iy = v as i32;
        let fy = v - iy as f32;
        for i in 0..n {
            let u = i as f32 * s;
            let ix = u as i32;
            let fx = u - ix as f32;
            let mut col = [0.0f32; 4];
            for k in 0..4 {
                let y = iy - 1 + k as i32;
                col[k] = cr(at(ix - 1, y), at(ix, y), at(ix + 1, y), at(ix + 2, y), fx);
            }
            out[j * n + i] = cr(col[0], col[1], col[2], col[3], fy);
        }
    }
    out
}

fn blur_sat(src: &[f32], n: usize, r: usize) -> Vec<f32> {
    // summed-area table box blur
    let w = n + 1;
    let mut sat = vec![0.0f64; w * w];
    for y in 0..n {
        let mut row = 0.0f64;
        for x in 0..n {
            row += src[y * n + x] as f64;
            sat[(y + 1) * w + x + 1] = sat[y * w + x + 1] + row;
        }
    }
    let mut out = vec![0.0f32; n * n];
    for y in 0..n {
        let y0 = y.saturating_sub(r);
        let y1 = (y + r + 1).min(n);
        for x in 0..n {
            let x0 = x.saturating_sub(r);
            let x1 = (x + r + 1).min(n);
            let s = sat[y1 * w + x1] - sat[y0 * w + x1] - sat[y1 * w + x0] + sat[y0 * w + x0];
            out[y * n + x] = (s / ((y1 - y0) * (x1 - x0)) as f64) as f32;
        }
    }
    out
}

pub fn now() -> f32 {
    0.0
}

pub fn generate(n: usize, size: f32, seed: u32, p: &Params, carve_data: &[f32], user: &[f32]) -> Terrain {
    let d = size / n as f32;
    let e = (p.g(P_ERODE_RES, 1024.0) as usize).clamp(64, n);
    let de = size / e as f32;
    let half = size * 0.5;
    let user_n = (user.len() as f32).sqrt() as usize;
    let user_scale = p.g(P_USER_SCALE, 1.0);

    // 1. base heights on the erosion grid
    let mut he = vec![0.0f32; e * e];
    let rise = p.g(P_EDGE_RISE, 0.0);
    let ew = p.g(P_EDGE_WIDTH, 600.0).max(1.0);
    for j in 0..e {
        let z = -half + j as f32 * de;
        for i in 0..e {
            let x = -half + i as f32 * de;
            let mut h = if user_n > 1 {
                let s = (user_n - 1) as f32 / (e - 1) as f32;
                sample_bilinear(user, user_n, i as f32 * s, j as f32 * s) * user_scale
            } else {
                base_height(x, z, p, seed)
            };
            if rise != 0.0 {
                let m = x.abs().max(z.abs());
                let t = smoothstep(half - ew, half, m);
                h += rise * t * (0.7 + 0.3 * fbm(x / 400.0, z / 400.0, 3, seed ^ 0xed6e));
            }
            he[j * e + i] = carve(h, x, z, carve_data, seed);
        }
    }
    // crags: ridged mid-frequency relief on steep ground only, so erosion has rock to cut into
    let crag = p.g(P_CRAG, 1.0);
    if crag > 0.0 && user_n <= 1 {
        let src = he.clone();
        for j in 1..e - 1 {
            let z = -half + j as f32 * de;
            for i in 1..e - 1 {
                let x = -half + i as f32 * de;
                let gx = (src[j * e + i + 1] - src[j * e + i - 1]) / (2.0 * de);
                let gz = (src[(j + 1) * e + i] - src[(j - 1) * e + i]) / (2.0 * de);
                let steep = smoothstep(0.25, 0.9, (gx * gx + gz * gz).sqrt());
                if steep <= 0.0 {
                    continue;
                }
                let (mut r, mut w, mut amp) = (0.0f32, 1.0f32, 1.0f32);
                let (mut qx, mut qz) = (x / 260.0, z / 260.0);
                for o in 0..5u32 {
                    let n = noised(qx, qz, seed.wrapping_add(0x3131 + o * 17)).0;
                    let mut sg = 1.0 - (n * 1.7).abs();
                    sg *= sg * w;
                    w = (sg * 2.0).clamp(0.0, 1.0);
                    r += sg * amp;
                    amp *= 0.5;
                    let nx = 1.6 * qx - 1.2 * qz;
                    let nz = 1.2 * qx + 1.6 * qz;
                    qx = nx;
                    qz = nz;
                }
                he[j * e + i] += crag * 55.0 * steep * (r - 0.45);
            }
        }
    }

    // 2. erosion in normalised units
    let mut lo = f32::MAX;
    let mut hi = f32::MIN;
    for &v in he.iter() {
        lo = lo.min(v);
        hi = hi.max(v);
    }
    let range = (hi - lo).max(1.0);
    for v in he.iter_mut() {
        *v = (*v - lo) / range;
    }
    let mut flow = vec![0.0f32; e * e];
    let mut dep = vec![0.0f32; e * e];
    let droplets = (p.g(P_DROPLETS, 0.5) * (e * e) as f32) as usize;
    erode(&mut he, &mut flow, &mut dep, e, droplets, seed ^ 0xd00d, p);
    let talus = (p.g(P_TALUS, 38.0).to_radians().tan()) * de / range;
    thermal(&mut he, &mut dep, e, p.g(P_THERMAL, 8.0) as usize, talus);
    for v in he.iter_mut() {
        *v = *v * range + lo;
    }
    // sediment in metres, flow in droplet visits
    for v in dep.iter_mut() {
        *v *= range;
    }

    // 3. upsample to the render grid + slope-aware detail
    let mut h = upsample(&he, e, n);
    let mut flow_n = upsample(&flow, e, n);
    let dep_n = upsample(&dep, e, n);
    drop(he);
    let detail = p.g(P_DETAIL, 2.0);
    if detail > 0.0 {
        let src = h.clone();
        for j in 0..n {
            let z = -half + j as f32 * d;
            let jm = j.saturating_sub(1);
            let jp = (j + 1).min(n - 1);
            for i in 0..n {
                let x = -half + i as f32 * d;
                let im = i.saturating_sub(1);
                let ip = (i + 1).min(n - 1);
                let gx = (src[j * n + ip] - src[j * n + im]) / (2.0 * d);
                let gz = (src[jp * n + i] - src[jm * n + i]) / (2.0 * d);
                let slope = (gx * gx + gz * gz).sqrt();
                // flat sediment stays smooth, steep ground gets rocky relief
                let m = 0.2 + smoothstep(0.2, 1.0, slope) * 2.2 - (dep_n[j * n + i] * 0.3).min(0.2);
                let (mut a, mut b, mut dx, mut dz) = (0.0f32, 1.0f32, 0.0f32, 0.0f32);
                let (mut qx, mut qz) = (x / 55.0, z / 55.0);
                for o in 0..4u32 {
                    let (v, ddx, ddz) = noised(qx, qz, seed.wrapping_add(0xabc + o * 31));
                    dx += ddx;
                    dz += ddz;
                    a += b * v / (1.0 + dx * dx + dz * dz);
                    b *= 0.5;
                    let nx = 1.6 * qx - 1.2 * qz;
                    let nz = 1.2 * qx + 1.6 * qz;
                    qx = nx;
                    qz = nz;
                }
                h[j * n + i] += detail * m.max(0.0) * a;
            }
        }
    }

    // 4. derived maps
    let mut normal = vec![0u8; n * n * 4];
    let mut control = vec![0u8; n * n * 4];
    let blur = blur_sat(&h, n, ((40.0 / d) as usize).max(2));
    let mut fmax = 0.0f32;
    for v in flow_n.iter_mut() {
        *v = v.max(0.0);
        fmax = fmax.max(*v);
    }
    let fk = 1.0 / (1.0 + fmax * 0.02).ln().max(1e-3);
    for j in 0..n {
        let jm = j.saturating_sub(1);
        let jp = (j + 1).min(n - 1);
        for i in 0..n {
            let im = i.saturating_sub(1);
            let ip = (i + 1).min(n - 1);
            let c = h[j * n + i];
            let (l, r, u, dn) = (h[j * n + im], h[j * n + ip], h[jm * n + i], h[jp * n + i]);
            let nx = -(r - l) / (2.0 * d);
            let nz = -(dn - u) / (2.0 * d);
            let inv = 1.0 / (nx * nx + 1.0 + nz * nz).sqrt();
            let o = (j * n + i) * 4;
            normal[o] = ((nx * inv * 0.5 + 0.5) * 255.0 + 0.5) as u8;
            normal[o + 1] = ((nz * inv * 0.5 + 0.5) * 255.0 + 0.5) as u8;
            normal[o + 2] = (inv * 255.0 + 0.5) as u8;
            normal[o + 3] = 255;
            let lap = (l + r + u + dn - 4.0 * c) / d; // m per m
            let cav = (0.5 + 0.5 * (lap * 1.5).tanh()).clamp(0.0, 1.0);
            let mac = (0.5 + (blur[j * n + i] - c) / 30.0).clamp(0.0, 1.0);
            let fl = ((1.0 + flow_n[j * n + i] * 0.02).ln() * fk).clamp(0.0, 1.0);
            let dp = (dep_n[j * n + i] / 6.0).clamp(0.0, 1.0);
            control[o] = (fl * 255.0 + 0.5) as u8;
            control[o + 1] = (dp * 255.0 + 0.5) as u8;
            control[o + 2] = (mac * 255.0 + 0.5) as u8;
            control[o + 3] = (cav * 255.0 + 0.5) as u8;
        }
    }
    drop(blur);
    flow_n.clear();

    // 5. height mip pyramid ([1 2 1] filter, level k sample j sits on level-0 sample j << k)
    let mut mips = Vec::new();
    let mut prev = h.clone();
    let mut pn = n;
    let mut mip_count = 0;
    while pn >= 16 {
        let cn = pn / 2;
        let mut cur = vec![0.0f32; cn * cn];
        let at = |x: i32, y: i32| prev[(y.clamp(0, pn as i32 - 1) as usize) * pn + x.clamp(0, pn as i32 - 1) as usize];
        for y in 0..cn as i32 {
            for x in 0..cn as i32 {
                let (sx, sy) = (x * 2, y * 2);
                let row = |yy: i32| 0.25 * at(sx - 1, yy) + 0.5 * at(sx, yy) + 0.25 * at(sx + 1, yy);
                cur[y as usize * cn + x as usize] = 0.25 * row(sy - 1) + 0.5 * row(sy) + 0.25 * row(sy + 1);
            }
        }
        mips.extend_from_slice(&cur);
        prev = cur;
        pn = cn;
        mip_count += 1;
    }

    // 6. leaf min/max (inclusive of the shared border sample)
    let ls = (p.g(P_LEAF, 32.0) as usize).max(1);
    let leaf_n = n / ls;
    let mut leaf = vec![0.0f32; leaf_n * leaf_n * 2];
    for ly in 0..leaf_n {
        for lx in 0..leaf_n {
            let (mut mn, mut mx) = (f32::MAX, f32::MIN);
            for y in ly * ls..=((ly + 1) * ls).min(n - 1) {
                for x in lx * ls..=((lx + 1) * ls).min(n - 1) {
                    let v = h[y * n + x];
                    mn = mn.min(v);
                    mx = mx.max(v);
                }
            }
            leaf[(ly * leaf_n + lx) * 2] = mn;
            leaf[(ly * leaf_n + lx) * 2 + 1] = mx;
        }
    }

    Terrain { n, size, d, h, normal, control, mips, mip_count, leaf, leaf_n, timings: [0.0; 4] }
}

impl Terrain {
    pub fn height(&self, x: f32, z: f32) -> f32 {
        let u = (x + self.size * 0.5) / self.d;
        let v = (z + self.size * 0.5) / self.d;
        sample_bilinear(&self.h, self.n, u, v)
    }
    /// Bilinear RGBA8 sample of normal or control map, as 0..1 floats.
    pub fn rgba(&self, map: &[u8], x: f32, z: f32) -> [f32; 4] {
        let n = self.n;
        let u = ((x + self.size * 0.5) / self.d).clamp(0.0, (n - 1) as f32 - 0.001);
        let v = ((z + self.size * 0.5) / self.d).clamp(0.0, (n - 1) as f32 - 0.001);
        let ix = u as usize;
        let iy = v as usize;
        let fx = u - ix as f32;
        let fy = v - iy as f32;
        let mut out = [0.0f32; 4];
        for c in 0..4 {
            let a = map[(iy * n + ix) * 4 + c] as f32;
            let b = map[(iy * n + ix + 1) * 4 + c] as f32;
            let cc = map[((iy + 1) * n + ix) * 4 + c] as f32;
            let dd = map[((iy + 1) * n + ix + 1) * 4 + c] as f32;
            out[c] = ((a + (b - a) * fx) * (1.0 - fy) + (cc + (dd - cc) * fx) * fy) / 255.0;
        }
        out
    }
}
