//! Material recipes (part 1: ground & masonry). Each recipe fills a `Mat` for one horizontal
//! band of a periodic tile: linear albedo, height in metres, roughness, metal, wear threshold,
//! feature mask, tint mask.
//!
//! Common parameter layout (`P`, 32 floats, set by the TS side):
//!   0 tile size (m)      1 cols   2 rows   3 stagger K (structured materials)
//!   4 age 0..1           5..7 colour A (sRGB 0..1)   8..10 colour B (sRGB 0..1)
//!   11.. recipe-specific (see each recipe)

use crate::img::*;
use crate::noise::*;

pub struct P<'a>(pub &'a [f32]);
impl<'a> P<'a> {
    #[inline(always)]
    pub fn get(&self, i: usize, d: f32) -> f32 {
        if i < self.0.len() && self.0[i].is_finite() { self.0[i] } else { d }
    }
    pub fn col(&self, i: usize, d: [f32; 3]) -> [f32; 3] {
        [lin(self.get(i, d[0])), lin(self.get(i + 1, d[1])), lin(self.get(i + 2, d[2]))]
    }
}

#[inline(always)]
pub fn cells(tile: f32, size_m: f32) -> i32 {
    ((tile / size_m).round() as i32).max(1)
}
#[inline(always)]
pub fn scale3(c: [f32; 3], k: f32) -> [f32; 3] {
    [c[0] * k, c[1] * k, c[2] * k]
}
#[inline(always)]
pub fn mix3(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    [lerp(a[0], b[0], t), lerp(a[1], b[1], t), lerp(a[2], b[2], t)]
}
#[inline(always)]
pub fn mul3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] * b[0], a[1] * b[1], a[2] * b[2]]
}
#[inline(always)]
pub fn lum3(a: [f32; 3]) -> f32 {
    a[0] * 0.2126 + a[1] * 0.7152 + a[2] * 0.0722
}
/// Shift saturation: k < 1 desaturates.
#[inline(always)]
pub fn sat3(a: [f32; 3], k: f32) -> [f32; 3] {
    let l = lum3(a);
    [l + (a[0] - l) * k, l + (a[1] - l) * k, l + (a[2] - l) * k]
}
/// Rounded-rectangle signed distance (half extents hx, hy, corner radius r).
#[inline(always)]
pub fn sd_rrect(x: f32, y: f32, hx: f32, hy: f32, r: f32) -> f32 {
    let qx = x.abs() - hx + r;
    let qy = y.abs() - hy + r;
    (qx.max(0.0).powi(2) + qy.max(0.0).powi(2)).sqrt() + qx.max(qy).min(0.0) - r
}

/// Structured layout helper: rows along v, `cols` cells along u, row r shifted by fract(r·K).
/// Returns (cell id, local x in m centred, local y in m centred, cell w, cell h).
#[inline(always)]
pub fn cell_of(u: f32, v: f32, tile: f32, cols: f32, rows: f32, stag: f32, s: u32) -> (u32, f32, f32, f32, f32) {
    let r = (v * rows).floor();
    let cu = u * cols + fract(r * stag);
    let ci = wrap(cu.floor() as i32, cols as i32);
    let id = h2(ci, r as i32, s);
    let cw = tile / cols;
    let ch = tile / rows;
    (id, (fract(cu) - 0.5) * cw, (fract(v * rows) - 0.5) * ch, cw, ch)
}

/// Distance metric for "crushed stone" shapes: rotated, stretched, blend of L2 / L1 / Linf.
#[inline(always)]
pub fn stone_dist(dx: f32, dy: f32, h: u32, angular: f32) -> f32 {
    const C16: [f32; 16] = [1.0, 0.98079, 0.92388, 0.83147, 0.70711, 0.55557, 0.38268, 0.19509, 0.0, -0.19509, -0.38268, -0.55557, -0.70711, -0.83147, -0.92388, -0.98079];
    let k = (hash(h ^ 0x1b87) & 15) as usize;
    let c = C16[k];
    let s = C16[(k + 12) & 15];
    let rx = c * dx - s * dy;
    let ry = s * dx + c * dy;
    let e = 0.75 + 0.5 * unit(hash(h ^ 0x2c1));
    let rx = rx * e;
    let ry = ry / e;
    let l2 = (rx * rx + ry * ry).sqrt();
    if angular <= 0.0 {
        return l2;
    }
    let l1 = (rx.abs() + ry.abs()) * 0.72;
    let linf = rx.abs().max(ry.abs());
    let ang = unit(hash(h ^ 0x3d5)) * angular;
    if ang < 0.5 { lerp(l2, l1, ang * 2.0) } else { lerp(l1, linf * 0.95, (ang - 0.5) * 1.2) }
}

/// One layer of stones. Returns (height above layer base in m, stone id, coverage 0..1).
#[inline(always)]
pub fn stone_layer(u: f32, v: f32, p: i32, cell_m: f32, prob: f32, rmin: f32, rmax: f32, angular: f32, flat: f32, s: u32) -> (f32, u32, f32) {
    let c = worley(u * p as f32, v * p as f32, p, 0.85, s);
    let h = c.id;
    if unit(hash(h ^ 0x77)) > prob {
        return (0.0, 0, 0.0);
    }
    let r = lerp(rmin, rmax, unit(hash(h ^ 0x99)));
    let d = stone_dist(c.dx, c.dy, h, angular) / r;
    if d >= 1.0 {
        return (0.0, 0, 0.0);
    }
    let q = (1.0 - d * d).max(0.0);
    let prof = if flat > 0.0 { lerp(q.sqrt(), q.sqrt().sqrt(), flat) } else { q.sqrt() };
    let top = prof * r * cell_m * lerp(0.35, 0.7, unit(hash(h ^ 0x55)));
    let cov = clamp01((1.0 - d) * r * 40.0);
    (top, h, cov)
}

pub fn stone_color(h: u32, light: f32) -> [f32; 3] {
    let k = unit(hash(h ^ 0xabc));
    let b = unit(hash(h ^ 0xdef));
    let base = if k < 0.5 {
        let g = lerp(0.11, 0.24, b);
        [g * 1.02, g, g * 0.97]
    } else if k < 0.68 {
        let g = lerp(0.045, 0.09, b);
        [g, g, g * 1.04]
    } else if k < 0.84 {
        let g = lerp(0.13, 0.24, b);
        [g * 1.1, g * 0.98, g * 0.84]
    } else if k < 0.93 {
        let g = lerp(0.26, 0.38, b);
        [g, g * 0.99, g * 0.96]
    } else {
        let g = lerp(0.12, 0.22, b);
        [g * 1.3, g * 0.85, g * 0.7]
    };
    scale3(base, lerp(0.75, 1.25, light))
}

// ------------------------------------------------------------------------------------------------
// ASPHALT
//   11 crack density 0..1   12 tar seams 0..1   13 patches 0..1   14 aggregate lightness 0..1
//   15 pores 0..1
// ------------------------------------------------------------------------------------------------

/// Crack network at half resolution: per texel the distance (m) to the nearest *active* crack,
/// its reveal threshold, its width, and the sealant band width (0 = unsealed).
fn crack_field(b: &Band, tile: f32, seed: u32, age: f32, cracks: f32, seams: f32) -> [Plane; 4] {
    let s = seed;
    let nets = [
        (cells(tile, 0.75), 1.0f32, 0.004f32, 0.3f32, s ^ 0x51),
        (cells(tile, 0.3), 0.5, 0.0022, 0.55, s ^ 0x52),
        (cells(tile, 0.12), if age > 0.4 { 0.75 } else { 0.0 }, 0.0012, 0.75, s ^ 0x53),
    ];
    b.fill_low_k::<4>(2, |u, v| {
        let wu = 0.028 * fbm(u, v, 4, 3, 0.5, s ^ 0x41) + 0.006 * fbm(u, v, 20, 3, 0.55, s ^ 0x42);
        let wv = 0.028 * fbm(u, v, 4, 3, 0.5, s ^ 0x43) + 0.006 * fbm(u, v, 20, 3, 0.55, s ^ 0x44);
        let gate = fbm(u, v, 6, 3, 0.5, s ^ 0x46);
        let fat = fbm(u, v, 3, 3, 0.5, s ^ 0x47);
        let (x, y) = (u + wu, v + wv);
        let mut res = [1.0f32, 1.0, 0.0, 0.0];
        for (k, (pp, dens, wmax, tmin, ss)) in nets.iter().enumerate() {
            if *dens <= 0.0 || (k == 2 && fat < 0.05) || (k > 0 && gate < -0.05) {
                continue;
            }
            let (bd, a, bb) = voronoi_border(x * *pp as f32, y * *pp as f32, *pp, 0.95, *ss);
            let e = pair_id(a, bb);
            if unit(e) >= cracks * dens {
                continue;
            }
            // gaps: cracks fade out along their length so the network never closes
            let d = bd * tile / *pp as f32 + smoothstep(0.05, -0.25, gate + if k == 0 { 0.25 } else { 0.0 }) * 0.03;
            if d < res[0] {
                res[0] = d;
                res[1] = lerp(*tmin, 1.0, unit(hash(e ^ 0x777)));
                res[2] = *wmax * lerp(0.6, 1.25, age) * lerp(0.6, 1.2, unit(hash(e ^ 0x31)));
                res[3] = if k == 0 && unit(hash(e ^ 0x1234)) < seams { lerp(0.02, 0.045, unit(hash(e ^ 0x99))) } else { 0.0 };
            }
        }
        res
    })
}

pub fn asphalt(b: Band, p: &P, seed: u32) -> Mat {
    let tile = p.get(0, 2.0);
    let age = p.get(4, 0.6);
    let cracks = p.get(11, 0.5);
    let seams = p.get(12, 0.3);
    let patches = p.get(13, 0.0);
    let light = p.get(14, 0.5);
    let pores = p.get(15, 0.5);
    let binder_col = p.col(5, [0.36, 0.355, 0.35]); // aged binder (sRGB)
    let mut m = Mat::new(b, tile);
    let s = seed;
    let n = b.n;

    let [low, mott, patch_n] = b.fill_low_k::<3>(4, |u, v| {
        [
            fbm(u, v, 3, 4, 0.5, s ^ 0x11),
            fbm(u, v, 8, 4, 0.55, s ^ 0x12) + 0.5 * fbm(u, v, 40, 2, 0.5, s ^ 0x16),
            if patches > 0.0 { fbm(u, v, 3, 4, 0.5, s ^ 0x14) + 0.35 * fbm(u, v, 12, 2, 0.5, s ^ 0x15) } else { 0.0 },
        ]
    });
    let p02 = cells(tile, 0.02);
    let p005 = cells(tile, 0.005);
    let fine = b.fill(|u, v| pn(u, v, p02, s ^ 0x13) * 0.7 + 0.3 * pn(u, v, p005, s ^ 0x17));
    let cf = if cracks > 0.0 { Some(crack_field(&b, tile, s, age, cracks, seams)) } else { None };
    let p_coarse = cells(tile, 0.016);
    let p_med = cells(tile, 0.009);
    let p_fine = cells(tile, 0.0048);
    let p_pore = cells(tile, 0.007);
    let p_speck = cells(tile, 0.0028);
    let texel = tile / n as f32;

    for i in 0..b.len() {
        let (u, v) = b.uv(i);
        let pv = patch_n[i] - lerp(0.55, 0.12, patches);
        let in_patch = if patches > 0.0 { smoothstep(-0.004, 0.004, pv) } else { 0.0 };
        let patch_edge = if patches > 0.0 { 1.0 - smoothstep(0.0, 0.012, pv.abs()) } else { 0.0 };

        let hb = fine[i] * 0.0004 + low[i] * 0.003;
        let mut h = hb;
        let mut col = scale3(binder_col, 1.0 + mott[i] * 0.25 + fine[i] * 0.06);
        let mut rough = lerp(0.7, 0.86, age) + fine[i] * 0.05;
        let mut feat = 0.0f32;
        let mut field = 1.0f32;

        let pk = 1.0 - in_patch * 0.6;
        let layers = [
            (p_coarse, 0.016, 0.75 * pk, 0.32, 0.5, s ^ 0x21),
            (p_med, 0.009, 0.8, 0.3, 0.48, s ^ 0x22),
            (p_fine, 0.0048, 0.75, 0.3, 0.46, s ^ 0x23),
        ];
        let mut best = (0.0f32, 0u32, 0.0f32, 1.0f32);
        for (pp, cm, prob, r0, r1, ss) in layers {
            let (top, id, cov) = stone_layer(u, v, pp, cm, prob, r0, r1, 1.0, 0.0, ss);
            let t = top - cm * 0.3 * unit(hash(id ^ 0x4242));
            if cov > 0.0 && t > best.0 {
                best = (t, id, cov, cm);
            }
        }
        if best.0 > 0.0 {
            let (above, id, cov, cm) = best;
            let st = stone_color(id, light);
            let speck = 1.0 + 0.15 * fine[i] + 0.1 * pn(u, v, p_speck, id & 0xffff);
            let vis = clamp01(above / (cm * 0.06)) * cov;
            // binder film clings to the stone flanks; only tops are clean
            let film = 1.0 - smoothstep(0.1, 0.6, above / (cm * 0.25));
            let stc = mix3(scale3(st, speck), scale3(col, 1.1), film * 0.65);
            col = mix3(col, stc, vis);
            h = hb + above;
            rough = lerp(rough, lerp(0.55, 0.75, unit(hash(id ^ 0x31))), vis);
            feat = vis;
            let prot = clamp01(above / (cm * 0.3));
            let q = 1.0 - prot;
            field = clamp01(0.08 + 0.8 * q * q.sqrt() + 0.15 * (unit(hash(id ^ 0x5151)) - 0.5) - 0.25 * low[i]);
        }

        let pc = worley(u * p_pore as f32, v * p_pore as f32, p_pore, 0.9, s ^ 0x31);
        if unit(hash(pc.id ^ 0x61)) < 0.35 * pores && pc.f1 < 0.22 {
            let k = smoothstep(0.0, 0.5, 1.0 - pc.f1 / 0.22);
            h -= 0.0015 * k;
            col = scale3(col, lerp(1.0, 0.3, k));
            rough = lerp(rough, 0.95, k);
            feat = feat.max(k);
            field = field.min(lerp(0.85, 0.25, unit(hash(pc.id ^ 0x62))));
        }

        if in_patch > 0.0 {
            col = mix3(col, scale3(col, 0.6), in_patch);
            rough -= 0.1 * in_patch;
        }

        let mut seam = 0.0f32;
        if let Some(cf) = &cf {
            let d = cf[0][i] + fine[i] * 0.0006;
            let w = cf[2][i];
            if w > 0.0 {
                let c = 1.0 - smoothstep(w * 0.5, w * 0.5 + texel * 1.2, d);
                let halo = 1.0 - smoothstep(w * 0.5, w * 0.5 + texel * 3.0 + 0.005, d);
                if halo > 0.0 {
                    feat = feat.max(halo);
                    field = field.min(cf[1][i]);
                    let depth = lerp(0.004, 0.012, clamp01(w / 0.004)) * (1.0 - smoothstep(0.0, w * 0.5 + texel, d));
                    h -= depth * c.max(0.3 * halo);
                    col = mix3(col, scale3(col, 1.2), halo * (1.0 - c) * 0.45);
                    col = mix3(col, scale3(binder_col, 0.06), c);
                    rough = lerp(rough, 0.95, c);
                }
            }
            let sw = cf[3][i];
            if sw > 0.0 {
                seam = 1.0 - smoothstep(sw * 0.5 - texel, sw * 0.5 + texel, d + fine[i] * 0.004 + mott[i] * 0.004);
            }
        }
        if patch_edge > 0.0 {
            seam = seam.max(patch_edge * 0.9);
        }
        if seam > 0.0 {
            let tar = scale3([0.03, 0.029, 0.027], 1.0 + age * 0.8 + mott[i] * 0.3);
            col = mix3(col, tar, seam);
            rough = lerp(rough, lerp(0.3, 0.5, age) + fine[i] * 0.06, seam);
            h = lerp(h, hb + 0.0012 + fine[i] * 0.0002, seam);
            feat *= 1.0 - seam;
            field = lerp(field, 1.0, seam);
        }

        m.set_rgb(i, col);
        m.h[i] = h;
        m.rough[i] = clamp01(rough);
        m.feat[i] = feat;
        m.wear[i] = field;
    }
    m
}

// ------------------------------------------------------------------------------------------------
// BRICK (structured: cols × rows cells, stagger K)
//   11 colour variation 0..1   12 mortar recess (m)   13 burnt fraction   14 mortar width (m)
// ------------------------------------------------------------------------------------------------
pub fn brick(b: Band, p: &P, seed: u32) -> Mat {
    let tile = p.get(0, 0.9);
    let cols = p.get(1, 4.0);
    let rows = p.get(2, 12.0);
    let stag = p.get(3, 0.5);
    let age = p.get(4, 0.5);
    let base = p.col(5, [0.55, 0.3, 0.23]);
    let mortar_col = p.col(8, [0.56, 0.54, 0.5]);
    let var = p.get(11, 0.6);
    let recess = p.get(12, 0.006);
    let burnt = p.get(13, 0.12);
    let mw = p.get(14, 0.01);
    let mut m = Mat::new(b, tile);
    m.feat_mode = 1.0;
    m.hide_mul = [0.8, 0.83, 0.86];
    let s = seed;
    let texel = tile / b.n as f32;
    let p012 = cells(tile, 0.012);
    let p0024 = cells(tile, 0.0024);
    let p02 = cells(tile, 0.02);
    let fine = b.fill(|u, v| fbm(u, v, p012, 3, 0.55, s ^ 0x11));
    let grain = b.fill(|u, v| pn(u, v, p0024, s ^ 0x12));
    let edge_n = b.fill(|u, v| fbm(u, v, p02, 3, 0.6, s ^ 0x14));
    let [mott, low] = b.fill_low_k::<2>(2, |u, v| [fbm(u, v, cells(tile, 0.04), 3, 0.5, s ^ 0x13), fbm(u, v, 4, 3, 0.5, s ^ 0x15)]);
    let p_speck = cells(tile, 0.0055);
    let p_chip = cells(tile, 0.03);
    let p_spall = cells(tile, 0.06);

    for i in 0..b.len() {
        let (u, v) = b.uv(i);
        let (id, lx, ly, cw, ch) = cell_of(u, v, tile, cols, rows, stag, s ^ 0xb1);
        let hx = cw * 0.5 - mw * 0.5 + (unit(hash(id ^ 1)) - 0.5) * 0.002;
        let hy = ch * 0.5 - mw * 0.5 + (unit(hash(id ^ 2)) - 0.5) * 0.0015;
        let sd = sd_rrect(lx, ly, hx, hy, 0.003) + edge_n[i] * 0.0018;

        // ---- brick colour
        let k = unit(hash(id ^ 3));
        let is_burnt = unit(hash(id ^ 4)) < burnt;
        let bright = 1.0 + (k - 0.5) * 0.55 * var;
        let hue = (unit(hash(id ^ 5)) - 0.5) * var;
        let mut bc = [base[0] * (1.0 + hue * 0.22), base[1] * (1.0 - hue * 0.05), base[2] * (1.0 - hue * 0.2)];
        bc = scale3(bc, bright);
        if is_burnt {
            bc = mul3(bc, [0.45, 0.42, 0.52]);
        }
        let flash = (unit(hash(id ^ 6)) - 0.5) * 2.0;
        let fl = 1.0 - 0.3 * var * clamp01(flash * lx / hx);
        bc = scale3(bc, fl * (1.0 + mott[i] * 0.3 + fine[i] * 0.12 + low[i] * 0.1));
        bc = sat3(bc, 0.85 + mott[i] * 0.3);
        let sp = worley(u * p_speck as f32, v * p_speck as f32, p_speck, 0.9, s ^ 0x77);
        if unit(hash(sp.id)) < 0.1 && sp.f1 < 0.13 {
            bc = scale3(bc, 0.6);
        }
        if grain[i] > 0.55 {
            bc = mix3(bc, [0.5, 0.45, 0.36], 0.3 * smoothstep(0.55, 0.8, grain[i]));
        }

        // ---- heights
        let face = (unit(hash(id ^ 7)) - 0.5) * 0.0009 * lx / cw + (unit(hash(id ^ 8)) - 0.5) * 0.0009 * ly / ch
            + mott[i] * 0.0005 + fine[i] * 0.00045 + grain[i] * 0.00012;
        let inside = smoothstep(texel * 0.5, -0.0025, sd);
        let mortar_h = -recess + fine[i] * 0.0012 + grain[i] * 0.0004;
        let mut h = lerp(mortar_h, face, inside);
        let mk = 1.0 + fine[i] * 0.25 + grain[i] * 0.15 + mott[i] * 0.1;
        let mcol = scale3(mortar_col, mk);
        let mut col = mix3(mcol, bc, inside);
        let mut rough = lerp(0.95, if is_burnt { 0.62 } else { 0.84 } + fine[i] * 0.05, inside);
        let mut feat = 0.0;
        let mut field = 1.0;

        if inside > 0.0 {
            let edge = 1.0 - smoothstep(-0.01, -0.002, sd);
            let chip_n = fbm(u, v, p_chip, 3, 0.5, s ^ 0x21) + (unit(hash(id ^ 9)) - 0.5) * 0.4;
            let chip = (1.0 - edge) * smoothstep(0.08, 0.14, chip_n);
            let spall = if unit(hash(id ^ 10)) < 0.06 + 0.15 * age { smoothstep(0.12, 0.18, fbm(u, v, p_spall, 3, 0.5, s ^ 0x22)) * inside } else { 0.0 };
            let f = chip.max(spall);
            if f > 0.0 {
                h -= f * lerp(0.002, 0.005, unit(hash(id ^ 11)));
                col = mix3(col, mul3(col, [1.25, 1.2, 1.16]), f);
                rough = lerp(rough, 0.95, f);
                feat = f;
                field = lerp(0.95, 0.2, clamp01(chip_n * 2.0 + 0.3)).min(if spall > 0.0 { 0.35 + 0.6 * unit(hash(id ^ 12)) } else { 1.0 });
            }
        }
        m.set_rgb(i, col);
        m.h[i] = h;
        m.rough[i] = clamp01(rough);
        m.tint[i] = inside;
        m.feat[i] = feat;
        m.wear[i] = field;
    }
    m
}

// ------------------------------------------------------------------------------------------------
// CONCRETE (poured slab / kerb)
//   11 broom finish 0..1   12 pores (bugholes) 0..1   13 aggregate exposure 0..1   14 stains 0..1
//   15 hairline cracks 0..1
// ------------------------------------------------------------------------------------------------
pub fn concrete(b: Band, p: &P, seed: u32) -> Mat {
    let tile = p.get(0, 2.0);
    let age = p.get(4, 0.5);
    let base = p.col(5, [0.6, 0.59, 0.56]);
    let broom = p.get(11, 0.4);
    let pores = p.get(12, 0.4);
    let aggr = p.get(13, 0.5);
    let stains = p.get(14, 0.5);
    let cracks = p.get(15, 0.4);
    let mut m = Mat::new(b, tile);
    let s = seed;
    let texel = tile / b.n as f32;
    let p_sand = cells(tile, 0.0025);
    let p_bug = cells(tile, 0.016);
    let p_ag = cells(tile, 0.007);
    let p_grain = cells(tile, 0.004);
    let [low, cloud, stain, gate] = b.fill_low_k::<4>(4, |u, v| {
        [
            fbm(u, v, 3, 4, 0.5, s ^ 1),
            fbm(u, v, 12, 4, 0.55, s ^ 2),
            fbm(u, v, 5, 4, 0.6, s ^ 3),
            fbm(u, v, 4, 3, 0.5, s ^ 4),
        ]
    });
    let [crk_d, crk_th] = if cracks > 0.0 {
        b.fill_low_k::<2>(2, |u, v| {
            let wu = 0.02 * fbm(u, v, 6, 3, 0.5, s ^ 5);
            let wv = 0.02 * fbm(u, v, 6, 3, 0.5, s ^ 6);
            let pp = cells(tile, 0.5);
            let (bd, a, bb) = voronoi_border((u + wu) * pp as f32, (v + wv) * pp as f32, pp, 0.95, s ^ 7);
            let e = pair_id(a, bb);
            if unit(e) < cracks * 0.6 {
                [bd * tile / pp as f32 + smoothstep(0.0, -0.3, fbm(u, v, 8, 2, 0.5, s ^ 8)) * 0.02, lerp(0.45, 1.0, unit(hash(e ^ 3)))]
            } else {
                [1.0, 1.0]
            }
        })
    } else {
        [vec![1.0; b.len()], vec![1.0; b.len()]]
    };
    let pb = cells(tile, 0.25);
    for i in 0..b.len() {
        let (u, v) = b.uv(i);
        let sand = pn(u, v, p_sand, s ^ 10);
        let grain = pn(u, v, p_grain, s ^ 11);
        let br = fbm2(u, v, 3, pb * 12, 2, 0.5, s ^ 12) * broom;
        let mut col = scale3(base, 1.0 + low[i] * 0.1 + cloud[i] * 0.09 + sand * 0.05 + grain * 0.04 + br * 0.05);
        col = mix3(col, mul3(col, [1.02, 1.0, 0.95]), clamp01(cloud[i] + 0.5));
        let mut h = low[i] * 0.002 + cloud[i] * 0.0004 + sand * 0.00015 + grain * 0.0001 + br * 0.0005;
        let mut rough = 0.86 + sand * 0.04 - stains * 0.08 * smoothstep(0.1, 0.4, stain[i]);
        let mut feat = 0.0f32;
        let mut field = 1.0f32;
        // dark water / oil stains
        let st = smoothstep(0.05, 0.45, stain[i]) * stains;
        col = scale3(col, 1.0 - 0.22 * st);
        col = mix3(col, mul3(col, [1.0, 0.97, 0.9]), st);
        // exposed aggregate (wear feature)
        if aggr > 0.0 {
            let (top, id, cov) = stone_layer(u, v, p_ag, 0.007, 0.7, 0.3, 0.48, 0.8, 0.3, s ^ 13);
            if cov > 0.0 && top > 0.0 {
                let st = stone_color(id, 0.7);
                let vis = cov * clamp01(top / 0.0004);
                col = mix3(col, mix3(st, col, 0.55), vis);
                h += top * 0.4;
                rough = lerp(rough, 0.7, vis);
                feat = vis;
                field = clamp01(lerp(0.95, 0.15, aggr) + gate[i] * 0.5 + (unit(hash(id ^ 5)) - 0.5) * 0.2);
            }
        }
        // bugholes
        let bc = worley(u * p_bug as f32, v * p_bug as f32, p_bug, 0.9, s ^ 14);
        if unit(hash(bc.id ^ 1)) < 0.2 * pores {
            let r = lerp(0.06, 0.18, unit(hash(bc.id ^ 2)));
            let k = smoothstep(r, r * 0.6, bc.f1);
            if k > 0.0 {
                h -= 0.002 * k * lerp(0.5, 1.0, unit(hash(bc.id ^ 3)));
                col = scale3(col, lerp(1.0, 0.45, k));
                rough = lerp(rough, 0.95, k);
            }
        }
        // hairline cracks
        let d = crk_d[i];
        if d < 0.01 {
            let w = lerp(0.0005, 0.0012, age);
            let c = 1.0 - smoothstep(w * 0.5, w * 0.5 + texel, d + sand * 0.0003);
            let halo = 1.0 - smoothstep(w, w + texel * 2.0, d);
            if halo > 0.0 {
                h -= 0.002 * c;
                col = scale3(col, lerp(1.0, 0.35, c));
                feat = feat.max(halo);
                field = field.min(crk_th[i]);
            }
        }
        m.set_rgb(i, col);
        m.h[i] = h;
        m.rough[i] = clamp01(rough);
        m.feat[i] = feat;
        m.wear[i] = field;
    }
    m
}

// ------------------------------------------------------------------------------------------------
// PAVERS (structured)   11 joint width (m)  12 bevel (m)  13 tone variation  14 joint fill depth
// ------------------------------------------------------------------------------------------------
pub fn pavers(b: Band, p: &P, seed: u32) -> Mat {
    let tile = p.get(0, 1.2);
    let cols = p.get(1, 4.0);
    let rows = p.get(2, 4.0);
    let stag = p.get(3, 0.0);
    let age = p.get(4, 0.5);
    let base = p.col(5, [0.58, 0.56, 0.53]);
    let joint_col = p.col(8, [0.36, 0.33, 0.29]);
    let jw = p.get(11, 0.005);
    let bevel = p.get(12, 0.004);
    let var = p.get(13, 0.5);
    let jd = p.get(14, 0.007);
    let mut m = Mat::new(b, tile);
    m.feat_mode = 1.0;
    m.hide_mul = [0.82, 0.84, 0.86];
    let s = seed;
    let texel = tile / b.n as f32;
    let p_sand = cells(tile, 0.0022);
    let p_ag = cells(tile, 0.006);
    let p_ch = cells(tile, 0.025);
    let [mott, edge_n] = b.fill_low_k::<2>(2, |u, v| [fbm(u, v, cells(tile, 0.08), 3, 0.5, s ^ 1), fbm(u, v, cells(tile, 0.02), 2, 0.5, s ^ 2)]);
    for i in 0..b.len() {
        let (u, v) = b.uv(i);
        let (id, lx, ly, cw, ch) = cell_of(u, v, tile, cols, rows, stag, s ^ 0xa1);
        let sd = sd_rrect(lx, ly, cw * 0.5 - jw * 0.5, ch * 0.5 - jw * 0.5, 0.004) + edge_n[i] * 0.0012;
        let sand = pn(u, v, p_sand, s ^ 3);
        let tone = 1.0 + (unit(hash(id ^ 1)) - 0.5) * 0.35 * var;
        let warm = (unit(hash(id ^ 2)) - 0.5) * var;
        let mut pc = scale3(mul3(base, [1.0 + warm * 0.08, 1.0, 1.0 - warm * 0.1]), tone * (1.0 + mott[i] * 0.14 + sand * 0.06));
        let (top, sid, cov) = stone_layer(u, v, p_ag, 0.006, 0.5, 0.3, 0.45, 0.8, 0.5, s ^ 4);
        if cov > 0.0 && top > 0.0 {
            pc = mix3(pc, mix3(stone_color(sid, 0.8), pc, 0.5), cov * 0.8);
        }
        let inside = smoothstep(texel * 0.5, -texel, sd);
        let bev = smoothstep(0.0, -bevel, sd);
        let tilt = (unit(hash(id ^ 3)) - 0.5) * 0.0016 * lx / cw + (unit(hash(id ^ 4)) - 0.5) * 0.0016 * ly / ch;
        let ph = tilt + mott[i] * 0.0004 + sand * 0.00012 - (1.0 - bev) * bevel * 0.7;
        let jh = -jd + sand * 0.0008 + mott[i] * 0.001;
        let mut h = lerp(jh, ph, inside);
        let jc = scale3(joint_col, 1.0 + sand * 0.3 + mott[i] * 0.2);
        let mut col = mix3(jc, pc, inside);
        let mut rough = lerp(0.95, 0.82 + sand * 0.05, inside);
        let mut feat = 0.0;
        let mut field = 1.0;
        if inside > 0.0 {
            let edge = 1.0 - smoothstep(-0.012, -0.002, sd);
            let cn = fbm(u, v, p_ch, 3, 0.5, s ^ 5) + (unit(hash(id ^ 6)) - 0.5) * 0.4;
            let chip = (1.0 - edge) * smoothstep(0.1, 0.16, cn) * inside;
            if chip > 0.0 {
                h -= chip * 0.003;
                col = mix3(col, mul3(col, [1.22, 1.2, 1.18]), chip);
                rough = lerp(rough, 0.95, chip);
                feat = chip;
                field = lerp(0.9, 0.25, clamp01(cn * 2.0 + 0.2)) - age * 0.1;
            }
        }
        m.set_rgb(i, col);
        m.h[i] = h;
        m.rough[i] = clamp01(rough);
        m.tint[i] = inside;
        m.feat[i] = feat;
        m.wear[i] = clamp01(field);
    }
    m
}
