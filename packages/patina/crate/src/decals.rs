//! Procedural decal atlas. Each slot is generated independently (one worker job per slot):
//!   A = sRGB albedo + alpha, B = normal.xy + roughness + metal.
//! Multiply-mode decals store 0.5 as "no change" in albedo (the shader doubles it).
//!
//! Slots:  0 paint line   1 arrow   2 turn arrow   3 give-way triangle
//!         4 crack        5 long crack   6 oil stain   7 dirt/water stain
//!         8 tyre marks   9 manhole cover   10 drain grate   11 puddle
//!         12 graffiti    13 poster   14 rust/water streak   15 asphalt repair patch

use crate::img::*;
use crate::mats::*;
use crate::noise::*;

struct Slot {
    n: usize,
    r: Plane,
    g: Plane,
    b: Plane,
    a: Plane,
    h: Plane,
    rough: Plane,
    metal: Plane,
}
impl Slot {
    fn new(n: usize, base: [f32; 3], rough: f32) -> Slot {
        Slot {
            n,
            r: vec![base[0]; n * n],
            g: vec![base[1]; n * n],
            b: vec![base[2]; n * n],
            a: vec![0.0; n * n],
            h: vec![0.0; n * n],
            rough: vec![rough; n * n],
            metal: vec![0.0; n * n],
        }
    }
    fn set(&mut self, i: usize, c: [f32; 3]) {
        self.r[i] = c[0];
        self.g[i] = c[1];
        self.b[i] = c[2];
    }
    fn get(&self, i: usize) -> [f32; 3] {
        [self.r[i], self.g[i], self.b[i]]
    }
}

// non-periodic helpers (decals do not tile): use a large period
const NP: i32 = 4096;
#[inline(always)]
fn nz(x: f32, y: f32, f: f32, oct: u32, s: u32) -> f32 {
    let mut sum = 0.0;
    let mut amp = 1.0;
    let mut norm = 0.0;
    let mut ff = f;
    for o in 0..oct {
        sum += perlin(x * ff + 17.0, y * ff + 31.0, NP, s.wrapping_add(o * 131)) * amp;
        norm += amp;
        amp *= 0.5;
        ff *= 2.0;
    }
    sum / norm
}

fn fade_border(x: f32, y: f32) -> f32 {
    // keep a transparent margin so mips do not bleed into neighbouring slots
    let m = x.min(y).min(1.0 - x).min(1.0 - y);
    smoothstep(0.004, 0.02, m)
}

fn paint_shape(slot: u32, x: f32, y: f32) -> f32 {
    // x,y in [-0.5,0.5], returns signed distance (negative inside) in slot units
    match slot {
        0 => {
            let dx = x.abs() - 0.46;
            let dy = y.abs() - 0.47;
            dx.max(dy)
        }
        1 => {
            // straight arrow pointing +y
            let shaft = (x.abs() - 0.07).max((y + 0.05).abs() - 0.4);
            let hy = y - 0.2;
            let head = (hy * 0.9 + x.abs() * 1.1 - 0.22).max(-hy - 0.02).max(-(0.47 - y));
            shaft.min(head)
        }
        2 => {
            // turn-left arrow: vertical shaft, curve, head pointing -x
            let shaft = (x - 0.12).abs().max(0.0) - 0.07;
            let shaft = shaft.max((y + 0.2).abs() - 0.27);
            let cx = x + 0.05;
            let cy = y - 0.05;
            let r = (cx * cx + cy * cy).sqrt();
            let arc = ((r - 0.17).abs() - 0.07).max(-cy).max(-cx + 0.0).max(cx - 0.25);
            let hx = x + 0.12;
            let hy = y - 0.18;
            let head = (-hx * 0.9 + hy.abs() * 1.1 - 0.2).max(hx - 0.02).max(-(0.46 + x));
            shaft.min(arc).min(head)
        }
        _ => {
            // give-way triangle pointing -y
            let yy = y + 0.05;
            (yy * 0.5 - 0.22).max(-yy * 0.5 + x.abs() * 0.95 - 0.22)
        }
    }
}

pub fn slot(idx: u32, n: usize, seed: u32) -> Vec<u8> {
    let s = seed ^ idx.wrapping_mul(0x9e37_79b9);
    let mut o = Slot::new(n, [0.5, 0.5, 0.5], 0.8);
    let inv = 1.0 / n as f32;
    for i in 0..n * n {
        let u = ((i % n) as f32 + 0.5) * inv;
        let v = ((i / n) as f32 + 0.5) * inv;
        let x = u - 0.5;
        let y = v - 0.5;
        let border = fade_border(u, v);
        match idx {
            0..=3 => {
                // road paint: crisp shape with slightly ragged, sprayed edges
                let e = nz(u, v, 40.0, 3, s) * 0.006 + nz(u, v, 160.0, 2, s ^ 7) * 0.002;
                let d = paint_shape(idx, x, y) + e;
                let a = smoothstep(0.003, -0.003, d);
                o.a[i] = a * border;
                o.set(i, [1.0, 1.0, 1.0]);
                o.h[i] = a * 0.0004;
                o.rough[i] = 0.55;
            }
            4 | 5 => {
                // crack: warped voronoi edges (4) or one long meander (5); multiply-dark
                let (d, w) = if idx == 4 {
                    let wx = u + nz(u, v, 3.0, 4, s) * 0.06;
                    let wy = v + nz(u, v, 3.0, 4, s ^ 9) * 0.06;
                    let (bd, a, b) = voronoi_border(wx * 4.0 + 7.0, wy * 4.0 + 3.0, 64, 0.95, s);
                    let keep = unit(pair_id(a, b)) < 0.6;
                    let r = (x * x + y * y).sqrt();
                    (if keep { bd / 4.0 } else { 1.0 }, 0.004 * (1.0 - smoothstep(0.1, 0.48, r)))
                } else {
                    let mx = nz(v, 0.3, 3.0, 5, s) * 0.12 + nz(v, 0.7, 14.0, 3, s ^ 3) * 0.02;
                    ((x - mx).abs(), 0.0045 * (1.0 - smoothstep(0.25, 0.48, y.abs())))
                };
                let c = 1.0 - smoothstep(w, w + 0.002, d);
                let halo = 1.0 - smoothstep(w, w + 0.012, d);
                o.a[i] = halo * border * if w > 0.0001 { 1.0 } else { 0.0 };
                let k = lerp(0.42, 0.06, c);
                o.set(i, [k, k, k * 0.98]);
                o.h[i] = -c * 0.004;
                o.rough[i] = 0.95;
            }
            6 => {
                // oil: dark glossy blob with satellites and a faint rainbow rim
                let r = (x * x + y * y).sqrt();
                let blob = 0.33 + nz(u, v, 3.0, 4, s) * 0.12 - r;
                let sat = worley(u * 9.0, v * 9.0, 64, 0.9, s ^ 2);
                let drop = if unit(sat.id) < 0.35 { 0.08 - sat.f1 * 0.25 } else { -1.0 };
                let m = smoothstep(0.0, 0.05, blob.max(drop * (1.0 - r)));
                let rim = smoothstep(0.0, 0.03, blob) * (1.0 - smoothstep(0.03, 0.08, blob));
                o.a[i] = m * border;
                let k = 0.18 + 0.12 * nz(u, v, 12.0, 2, s ^ 4);
                let rainbow = [0.5 + 0.5 * (r * 90.0).sin(), 0.5 + 0.5 * (r * 90.0 + 2.1).sin(), 0.5 + 0.5 * (r * 90.0 + 4.2).sin()];
                o.set(i, mix3([k, k, k * 1.05], scale3(rainbow, 0.45), rim * 0.25));
                o.rough[i] = lerp(0.2, 0.45, r * 2.0);
            }
            7 => {
                // dried water / dirt stain: soft, darker rim (coffee ring)
                let r = (x * x + y * y).sqrt();
                let f = 0.36 + nz(u, v, 2.5, 5, s) * 0.16 - r;
                let m = smoothstep(0.0, 0.06, f);
                let rim = smoothstep(0.0, 0.015, f) * (1.0 - smoothstep(0.015, 0.06, f));
                o.a[i] = m * border * (0.6 + 0.4 * nz(u, v, 8.0, 3, s ^ 5).abs());
                let k = lerp(0.4, 0.3, rim);
                o.set(i, [k * 1.02, k * 0.97, k * 0.88]);
                o.rough[i] = 0.9;
            }
            8 => {
                // tyre marks: two parallel streaky bands along y
                let lane = (x.abs() - 0.28).abs();
                let streak = nz(x * 6.0, v * 0.3, 40.0, 3, s) * 0.5 + 0.5;
                let band = 1.0 - smoothstep(0.07, 0.1, lane);
                let along = smoothstep(0.5, 0.25, y.abs()) * (0.6 + 0.4 * nz(0.3, v, 3.0, 3, s ^ 6));
                o.a[i] = band * along * (0.4 + 0.6 * streak) * border;
                o.set(i, [0.16, 0.16, 0.16]);
                o.rough[i] = 0.55;
            }
            9 => {
                // manhole cover: cast iron, raised diamond pattern, rim, rusty edge
                let r = (x * x + y * y).sqrt() * 2.0;
                let inside = smoothstep(0.985, 0.97, r);
                let frame = smoothstep(0.86, 0.88, r) * (1.0 - smoothstep(0.93, 0.95, r));
                let ring = smoothstep(0.62, 0.64, r) * (1.0 - smoothstep(0.68, 0.7, r));
                let (gx, gy) = ((x + y) * 22.0, (x - y) * 22.0);
                let dia = (fract(gx) - 0.5).abs().max((fract(gy) - 0.5).abs());
                let boss = smoothstep(0.32, 0.26, dia) * (1.0 - smoothstep(0.6, 0.62, r));
                let pits = nz(u, v, 60.0, 2, s) * 0.5 + 0.5;
                let rust = smoothstep(0.75, 0.97, r + nz(u, v, 10.0, 3, s ^ 8) * 0.1) + (1.0 - boss) * 0.25 * pits;
                let iron = scale3([0.16, 0.16, 0.17], 0.8 + pits * 0.4);
                let polished = boss.max(frame) * 0.6;
                let c = mix3(iron, [0.2, 0.09, 0.04], clamp01(rust) * 0.8);
                o.set(i, mix3(c, [0.36, 0.36, 0.37], polished * (1.0 - clamp01(rust))));
                o.metal[i] = lerp(0.5, 0.9, polished) * (1.0 - clamp01(rust) * 0.8);
                o.rough[i] = lerp(0.75, 0.38, polished) + rust * 0.15;
                o.h[i] = boss * 0.003 + frame * 0.004 + ring * 0.003 - (1.0 - inside) * 0.004 + pits * 0.0003;
                o.a[i] = inside * border;
            }
            10 => {
                // drain grate: frame + slots
                let fx = x.abs();
                let fy = y.abs();
                let outer = smoothstep(0.47, 0.46, fx.max(fy * 0.55));
                let slots_ = (fract(x * 11.0) - 0.5).abs() < 0.28 && fy < 0.36 && fx < 0.4;
                let hole = if slots_ { 1.0 } else { 0.0 };
                let pits = nz(u, v, 50.0, 2, s) * 0.5 + 0.5;
                let c = mix3(scale3([0.17, 0.17, 0.18], 0.8 + pits * 0.4), [0.012, 0.012, 0.012], hole);
                let rust = smoothstep(0.3, 0.7, pits + (1.0 - hole) * nz(u, v, 6.0, 3, s ^ 2) * 0.4) * 0.6;
                o.set(i, mix3(c, [0.18, 0.08, 0.035], rust * (1.0 - hole)));
                o.metal[i] = (1.0 - hole) * (0.8 - rust);
                o.rough[i] = lerp(0.5, 0.9, hole.max(rust));
                o.h[i] = -hole * 0.02 + pits * 0.0003;
                o.a[i] = outer * border;
            }
            11 => {
                // puddle mask
                let r = (x * x + y * y).sqrt();
                let f = 0.32 + nz(u, v, 2.2, 5, s) * 0.18 - r;
                o.a[i] = smoothstep(0.0, 0.03, f) * border;
                o.set(i, [0.5, 0.5, 0.5]);
                o.rough[i] = 0.03;
            }
            12 => {
                // abstract graffiti: two-tone strokes with outline, overspray and drips
                let pal = [[0.85, 0.15, 0.4], [0.1, 0.55, 0.85], [0.95, 0.75, 0.1], [0.2, 0.8, 0.45], [0.6, 0.2, 0.9], [0.95, 0.4, 0.1]];
                let c1 = pal[(hash(s) % 6) as usize];
                let c2 = pal[(hash(s ^ 1) % 6) as usize];
                let mut best = 9.0f32;
                let mut core = 9.0f32;
                for k in 0..4u32 {
                    let hk = hash(s ^ (k * 77 + 3));
                    let ph = unit(hk) * TAU;
                    let fq = lerp(4.0, 9.0, unit(hash(hk ^ 1)));
                    let amp = lerp(0.06, 0.16, unit(hash(hk ^ 2)));
                    let yc = (k as f32 - 1.5) * 0.12 + nz(u, 0.2 + k as f32, 2.0, 2, hk) * 0.05;
                    let curve = yc + amp * (x * fq + ph).sin() * (1.0 - x.abs() * 1.6);
                    let w = lerp(0.03, 0.06, unit(hash(hk ^ 3))) * (1.0 - smoothstep(0.32, 0.46, x.abs()));
                    let d = (y - curve).abs() - w;
                    best = best.min(d);
                    core = core.min(d + w * 0.45);
                }
                let fill = smoothstep(0.004, -0.004, core);
                let outline = smoothstep(0.012, 0.004, best);
                let spray = (1.0 - smoothstep(0.0, 0.05, best)) * 0.35 * (0.5 + 0.5 * nz(u, v, 90.0, 2, s ^ 4));
                // drips below strokes
                let col_ = (u * 70.0).floor();
                let dh = hash(s ^ (col_ as u32) ^ 0xd1);
                let drip = if unit(dh) < 0.18 { let len = unit(hash(dh)) * 0.15; ((y - core.min(0.0)) < 0.0 && (fract(u * 70.0) - 0.5).abs() < 0.18 && best < len) as i32 as f32 } else { 0.0 };
                let a = fill.max(outline).max(spray).max(drip * outline.max(0.6));
                let c = mix3([0.03, 0.03, 0.035], mix3(c2, c1, fill), fill.max(1.0 - outline));
                o.set(i, c);
                o.a[i] = clamp01(a) * border * (0.85 + 0.15 * nz(u, v, 30.0, 2, s ^ 5));
                o.rough[i] = 0.55;
            }
            13 => {
                // poster: abstract layout, faded, torn corner, wrinkles
                let pal = [[0.9, 0.25, 0.2], [0.15, 0.35, 0.7], [0.95, 0.8, 0.2], [0.1, 0.1, 0.12], [0.85, 0.85, 0.8]];
                let bg = pal[(hash(s) % 5) as usize];
                let fg = pal[((hash(s) % 5 + 1 + hash(s ^ 3) % 3) % 5) as usize];
                let sheet = smoothstep(0.47, 0.465, x.abs()).min(smoothstep(0.47, 0.465, y.abs()));
                let tear = nz(u, v, 18.0, 3, s ^ 1) * 0.05 + (x + y - 0.62);
                let torn = smoothstep(0.0, -0.01, tear);
                let cx = x - (unit(hash(s ^ 4)) - 0.5) * 0.3;
                let cy = y - 0.1;
                let circle = smoothstep(0.2, 0.195, (cx * cx + cy * cy).sqrt());
                let line_y = y + 0.28;
                let lines: f32 = if line_y > -0.12 && line_y < 0.0 && x.abs() < 0.36 {
                    let row = (line_y * 40.0).floor();
                    let in_row = fract(line_y * 40.0) < 0.55;
                    let word = (fract((x + row * 0.37) * 9.0) < 0.8) && unit(hash(s ^ (row as i32 as u32) ^ ((x * 9.0 + row * 3.3).floor() as i32 as u32))) < 0.85;
                    if in_row && word { 1.0 } else { 0.0 }
                } else {
                    0.0
                };
                let title: f32 = if (y - 0.36).abs() < 0.035 && x.abs() < 0.38 { 1.0 } else { 0.0 };
                let mut c = mix3(bg, fg, circle);
                c = mix3(c, [0.05, 0.05, 0.06], lines.max(title) * 0.9);
                // fade + grime
                let fadeamt = 0.35 + 0.25 * nz(u, v, 3.0, 3, s ^ 6);
                c = mix3(c, [0.75, 0.73, 0.68], fadeamt * 0.5);
                c = scale3(c, 0.85 + 0.15 * nz(u, v, 20.0, 3, s ^ 7));
                o.set(i, c);
                o.a[i] = sheet * torn * border;
                o.h[i] = nz(u * 0.6, v * 2.0, 9.0, 3, s ^ 8) * 0.0015;
                o.rough[i] = 0.75;
            }
            14 => {
                // streak: rust / water runs from the top edge downwards
                let col_ = nz(x * 2.0, 0.5, 9.0, 3, s) * 0.5 + 0.5;
                let len = 0.3 + 0.7 * col_;
                let t = (0.5 - y) / len;
                let a = (1.0 - smoothstep(0.0, 1.0, t)) * smoothstep(0.42, 0.3, x.abs()) * (0.5 + 0.5 * nz(x * 30.0, y * 2.0, 4.0, 2, s ^ 3));
                o.a[i] = clamp01(a) * border;
                o.set(i, [0.42, 0.3, 0.22]);
                o.rough[i] = 0.75;
            }
            _ => {
                // asphalt repair patch: darker, smoother, sealed seam at the sawcut
                let d = (x.abs() - 0.45).max(y.abs() - 0.45) + nz(u, v, 30.0, 2, s) * 0.003;
                let inside = smoothstep(0.002, -0.002, d);
                let seam = (1.0 - smoothstep(0.006, 0.014, d.abs())) * smoothstep(0.03, -0.01, d);
                let k = lerp(0.3, 0.27, nz(u, v, 6.0, 3, s ^ 2) * 0.5 + 0.5);
                o.set(i, mix3([k, k, k], [0.1, 0.1, 0.1], seam));
                o.a[i] = inside.max(seam) * border;
                o.rough[i] = lerp(0.7, 0.35, seam);
                o.h[i] = seam * 0.0015;
            }
        }
    }
    let _ = &o.get(0);
    pack(&o)
}

fn pack(o: &Slot) -> Vec<u8> {
    let n = o.n;
    let texel = 1.0 / n as f32; // slot spans ~1 m nominally
    let lut = SrgbLut::new();
    let mut out = vec![0u8; n * n * 8];
    for y in 0..n {
        for x in 0..n {
            let i = y * n + x;
            let hx = |xx: usize, yy: usize| o.h[yy.min(n - 1) * n + xx.min(n - 1)];
            let sx = (hx(x + 1, y) - hx(x.saturating_sub(1), y)) / (2.0 * texel);
            let sy = (hx(x, y + 1) - hx(x, y.saturating_sub(1))) / (2.0 * texel);
            let l = (sx * sx + sy * sy + 1.0).sqrt();
            out[i * 4] = lut.get(o.r[i]);
            out[i * 4 + 1] = lut.get(o.g[i]);
            out[i * 4 + 2] = lut.get(o.b[i]);
            out[i * 4 + 3] = u8n(o.a[i]);
            let j = n * n * 4 + i * 4;
            out[j] = u8n(-sx / l * 0.5 + 0.5);
            out[j + 1] = u8n(-sy / l * 0.5 + 0.5);
            out[j + 2] = u8n(o.rough[i]);
            out[j + 3] = u8n(o.metal[i]);
        }
    }
    out
}
