//! Material recipes (part 2): plaster, painted metal, corrugated sheet, rusted steel, wood planks,
//! ceramic tile, gravel/dirt, grass. Same conventions as `mats.rs`.

use crate::img::*;
use crate::mats::*;
use crate::noise::*;

/// Distance from (px,py) to the segment a→b, and the parameter t along it (0..1).
#[inline(always)]
pub(crate) fn seg_dist(px: f32, py: f32, ax: f32, ay: f32, bx: f32, by: f32) -> (f32, f32) {
    let (dx, dy) = (bx - ax, by - ay);
    let l2 = (dx * dx + dy * dy).max(1e-12);
    let t = clamp01(((px - ax) * dx + (py - ay) * dy) / l2);
    let (qx, qy) = (ax + dx * t - px, ay + dy * t - py);
    ((qx * qx + qy * qy).sqrt(), t)
}

// ------------------------------------------------------------------------------------------------
// PLASTER / STUCCO (painted render)
//   11 texture: 0 = smooth float, 1 = knockdown   12 hairline cracks 0..1   13 peel amount 0..1
//   colour A = paint (tintable), colour B = bare render
// ------------------------------------------------------------------------------------------------
pub fn plaster(b: Band, p: &P, seed: u32) -> Mat {
    let tile = p.get(0, 1.5);
    let age = p.get(4, 0.5);
    let paint = p.col(5, [0.86, 0.84, 0.8]);
    let render = p.col(8, [0.56, 0.55, 0.51]);
    let knock = p.get(11, 0.6);
    let cracks = p.get(12, 0.5);
    let peel = p.get(13, 0.6);
    let mut m = Mat::new(b, tile);
    let s = seed;
    let texel = tile / b.n as f32;
    let p_sand = cells(tile, 0.0018);
    let p_kn = cells(tile, 0.05);
    let [low, damp, gate] = b.fill_low_k::<3>(4, |u, v| [fbm(u, v, 2, 4, 0.5, s ^ 1), fbm(u, v, 4, 4, 0.5, s ^ 3), fbm(u, v, 6, 3, 0.5, s ^ 4)]);
    let [peel_n] = b.fill_low_k::<1>(2, |u, v| [fbm(u, v, 5, 6, 0.58, s ^ 2)]);
    let [crk] = if cracks > 0.0 {
        b.fill_low_k::<1>(2, |u, v| {
            let pp = cells(tile, 0.35);
            let w = 0.025 * fbm(u, v, 8, 3, 0.55, s ^ 5);
            let (bd, a, bb) = voronoi_border((u + w) * pp as f32, (v - w) * pp as f32, pp, 0.95, s ^ 6);
            if unit(pair_id(a, bb)) < cracks * 0.7 { [bd * tile / pp as f32 + smoothstep(0.0, -0.25, fbm(u, v, 10, 2, 0.5, s ^ 7)) * 0.03] } else { [1.0] }
        })
    } else {
        [vec![1.0; b.len()]]
    };
    for i in 0..b.len() {
        let (u, v) = b.uv(i);
        let sand = pn(u, v, p_sand, s ^ 10) * 0.6 + 0.4 * pn(u, v, p_sand * 2, s ^ 11);
        let kn = fbm(u, v, p_kn, 4, 0.5, s ^ 12);
        // knockdown: blobs with flattened tops
        let blob = smoothstep(-0.05, 0.12, kn);
        let tex_h = lerp(sand * 0.00025, blob * 0.0011 + sand * 0.0002, knock);
        let mut h = low[i] * 0.0025 + tex_h;
        let pk = 1.0 + sand * 0.025 + low[i] * 0.04 - (1.0 - blob) * 0.03 * knock;
        let mut col = scale3(paint, pk);
        let mut rough = 0.86 + sand * 0.03;
        let mut feat = 0.0f32;
        let mut field = 1.0f32;
        let mut tint = 1.0;
        // peeling paint: low wear threshold where the peel noise is high
        let pv = peel_n[i] + 0.3 * gate[i];
        if peel > 0.0 && pv > 0.0 {
            let thr = lerp(1.0, 0.2, clamp01(pv * 2.2)) + (1.0 - peel) * 0.5;
            let inside = smoothstep(0.0, 0.008, pv);
            let rnd = mul3(render, [1.0 + sand * 0.12, 1.0 + sand * 0.12, 1.0 + sand * 0.1]);
            let dmp = clamp01(damp[i] + 0.3);
            let rc = mix3(scale3(rnd, 1.0 + low[i] * 0.2), scale3(mul3(rnd, [0.85, 0.85, 0.8]), 0.6), dmp * 0.6);
            col = mix3(col, rc, inside);
            // lifted flake rim
            let rim = smoothstep(-0.012, 0.0, pv) * (1.0 - inside);
            h = lerp(h, h - 0.0005, inside) + rim * 0.00015;
            col = scale3(col, 1.0 - rim * 0.12);
            rough = lerp(rough, 0.93, inside);
            feat = inside;
            field = clamp01(thr);
            tint = 1.0 - inside;
        }
        let d = crk[i];
        if d < 0.01 {
            let w = lerp(0.0004, 0.001, age);
            let c = 1.0 - smoothstep(w * 0.5, w * 0.5 + texel, d + sand * 0.0002);
            let halo = 1.0 - smoothstep(w, w + 2.0 * texel, d);
            if halo > 0.0 {
                h -= 0.0012 * c;
                col = scale3(col, lerp(1.0, 0.35, c));
                feat = feat.max(halo);
                field = field.min(lerp(0.4, 1.0, clamp01(gate[i] + 0.5)));
            }
        }
        m.set_rgb(i, col);
        m.h[i] = h;
        m.rough[i] = clamp01(rough);
        m.feat[i] = feat;
        m.wear[i] = field;
        m.tint[i] = tint;
    }
    m
}

// ------------------------------------------------------------------------------------------------
// PAINTED METAL SHEET
//   11 chips 0..1   12 rust in chips 0..1 (0 = bare steel)   13 scratches 0..1
//   colour A = paint (tintable), colour B = primer
// ------------------------------------------------------------------------------------------------
pub fn painted_metal(b: Band, p: &P, seed: u32) -> Mat {
    let tile = p.get(0, 1.0);
    let paint = p.col(5, [0.8, 0.8, 0.8]);
    let primer = p.col(8, [0.55, 0.27, 0.2]);
    let chips = p.get(11, 0.6);
    let rusty = p.get(12, 0.5);
    let scratches = p.get(13, 0.5);
    let mut m = Mat::new(b, tile);
    let s = seed;
    let texel = tile / b.n as f32;
    let steel = [0.52, 0.52, 0.53];
    let rust_c = [0.24, 0.095, 0.035];
    let p_peel = cells(tile, 0.0015);
    let p_scr = cells(tile, 0.1);
    let p_chip_s = cells(tile, 0.012);
    let [low, roller, chip_n, rust_n] = b.fill_low_k::<4>(2, |u, v| {
        [fbm(u, v, 2, 4, 0.5, s ^ 1), fbm2(u, v, 2, 24, 3, 0.5, s ^ 2), fbm(u, v, cells(tile, 0.035), 4, 0.6, s ^ 3), fbm(u, v, 6, 4, 0.5, s ^ 4)]
    });
    for i in 0..b.len() {
        let (u, v) = b.uv(i);
        let peelx = pn(u, v, p_peel, s ^ 10);
        let mut col = scale3(paint, 1.0 + roller[i] * 0.025 + low[i] * 0.03);
        let mut h = low[i] * 0.0008 + peelx * 0.000015 + roller[i] * 0.00002;
        let mut rough = 0.42 + roller[i] * 0.06 + low[i] * 0.05;
        let mut metal = 0.0f32;
        let mut feat = 0.0f32;
        let mut field = 1.0f32;
        let mut tint = 1.0;
        // chips: clustered irregular blobs (big noise) + small isolated chips (worley)
        let sc = worley(u * p_chip_s as f32, v * p_chip_s as f32, p_chip_s, 0.9, s ^ 5);
        let small = if unit(hash(sc.id)) < 0.12 * chips { lerp(0.35, 0.1, sc.f1 / 0.5) } else { -1.0 };
        let cv = (chip_n[i] * 1.8 - 0.12).max(small) + peelx * 0.03;
        let thr = 1.0 - clamp01(cv * 1.5);
        if cv > -0.1 && chips > 0.0 {
            // concentric: paint edge -> primer ring -> steel / rust centre
            let core = smoothstep(0.05, 0.14, cv);
            let ring = smoothstep(-0.012, 0.0, cv);
            let rr = clamp01(rusty + rust_n[i] * 0.6);
            let under = mix3(steel, scale3(rust_c, 1.0 + peelx * 0.3), rr);
            let c2 = mix3(primer, under, core);
            col = mix3(col, c2, ring);
            rough = lerp(rough, lerp(0.6, lerp(0.35, 0.85, rr), core), ring);
            metal = ring * core * (1.0 - rr);
            h -= ring * 0.00012 + core * 0.00005 * (1.0 - rr) - core * rr * 0.0002 * (peelx + 0.5);
            feat = ring;
            field = clamp01(thr + (1.0 - chips) * 0.4);
            tint = 1.0 - ring;
        }
        // rust bloom under intact paint near chips: brownish tint, blisters
        let bloom = smoothstep(-0.25, -0.04, cv) * (1.0 - smoothstep(-0.04, 0.0, cv)) * rusty;
        if bloom > 0.0 {
            col = mix3(col, mul3(col, [0.75, 0.6, 0.45]), bloom * 0.5);
            h += bloom * 0.00008 * (peelx + 1.0);
            feat = feat.max(bloom);
            field = field.min(clamp01(thr + 0.1));
        }
        // scratches: one segment per 10cm cell
        if scratches > 0.0 {
            let (cx, cy) = ((u * p_scr as f32).floor() as i32, (v * p_scr as f32).floor() as i32);
            let (fx, fy) = (u * p_scr as f32, v * p_scr as f32);
            for j in -1..=1 {
                for k in -1..=1 {
                    let hh = h2(wrap(cx + k, p_scr), wrap(cy + j, p_scr), s ^ 6);
                    if unit(hash(hh ^ 1)) > scratches * 0.6 {
                        continue;
                    }
                    let ax = (cx + k) as f32 + unit(hh);
                    let ay = (cy + j) as f32 + unit(hash(hh ^ 2));
                    let a = unit(hash(hh ^ 3)) * TAU;
                    let l = lerp(0.2, 0.9, unit(hash(hh ^ 4)));
                    let (d, t) = seg_dist(fx, fy, ax, ay, ax + a.cos() * l, ay + a.sin() * l);
                    let w = lerp(0.0002, 0.0006, unit(hash(hh ^ 5))) * (1.0 - t * 0.7) / (tile / p_scr as f32);
                    let c = 1.0 - smoothstep(w, w + texel * 1.5 / (tile / p_scr as f32), d);
                    if c > 0.0 {
                        let deep = unit(hash(hh ^ 6)) > 0.5;
                        let sc_col = if deep { steel } else { primer };
                        col = mix3(col, sc_col, c);
                        metal = metal.max(if deep { c } else { 0.0 });
                        rough = lerp(rough, 0.5, c);
                        h -= c * 0.00006;
                        feat = feat.max(c);
                        field = field.min(lerp(0.3, 0.95, unit(hash(hh ^ 7))));
                        tint = tint.min(1.0 - c);
                    }
                }
            }
        }
        m.set_rgb(i, col);
        m.h[i] = h;
        m.rough[i] = clamp01(rough);
        m.metal[i] = clamp01(metal);
        m.feat[i] = feat;
        m.wear[i] = field;
        m.tint[i] = tint;
    }
    m
}

// ------------------------------------------------------------------------------------------------
// CORRUGATED SHEET   1 corrugations per tile (along u)
//   11 amplitude (m)  12 painted 0/1  13 rust 0..1  14 white rust 0..1
//   colour A = paint (if painted)
// ------------------------------------------------------------------------------------------------
pub fn corrugated(b: Band, p: &P, seed: u32) -> Mat {
    let tile = p.get(0, 1.0);
    let cols = p.get(1, 13.0);
    let age = p.get(4, 0.5);
    let paint = p.col(5, [0.62, 0.66, 0.62]);
    let amp = p.get(11, 0.009);
    let painted = p.get(12, 0.0) > 0.5;
    let rust = p.get(13, 0.6);
    let wrust = p.get(14, 0.5);
    let mut m = Mat::new(b, tile);
    let s = seed;
    let zinc = [0.6, 0.61, 0.62];
    let p_sp = cells(tile, 0.03);
    let p_fine = cells(tile, 0.003);
    let [low, streak, patch, white] = b.fill_low_k::<4>(2, |u, v| {
        [
            fbm(u, v, 2, 4, 0.5, s ^ 1),
            fbm2(u, v, (cols as i32) * 3, 2, 4, 0.55, s ^ 2),
            fbm(u, v, 4, 5, 0.55, s ^ 3),
            fbm(u, v, 6, 4, 0.55, s ^ 4),
        ]
    });
    for i in 0..b.len() {
        let (u, v) = b.uv(i);
        let ph = u * cols * TAU;
        let prof = ph.cos();
        let fine = pn(u, v, p_fine, s ^ 10);
        let mut h = prof * amp * 0.5 + low[i] * 0.0015 + fine * 0.00002;
        let (mut col, mut rough, mut metal);
        if painted {
            col = scale3(paint, 1.0 + low[i] * 0.05 + fine * 0.02);
            rough = 0.5 + fine * 0.05;
            metal = 0.0;
        } else {
            let sp = worley(u * p_sp as f32, v * p_sp as f32, p_sp, 0.9, s ^ 5);
            let k = unit(sp.id);
            col = scale3(zinc, 0.9 + k * 0.16 + low[i] * 0.06);
            rough = 0.32 + k * 0.16 + fine * 0.03 + age * 0.1;
            metal = 1.0;
            let wr = smoothstep(0.1, 0.35, white[i] + 0.25 * (age - 0.5)) * wrust;
            if wr > 0.0 {
                col = mix3(col, [0.55, 0.56, 0.55], wr);
                rough = lerp(rough, 0.85, wr);
                metal = 1.0 - wr;
            }
        }
        let mut feat = 0.0f32;
        let mut field = 1.0f32;
        // rust: patches plus vertical streaks, collecting in the troughs
        let trough = 0.5 - prof * 0.5;
        let rv = patch[i] * 1.2 + streak[i] * 0.6 + trough * 0.12 + fine * 0.05;
        if rust > 0.0 && rv > -0.2 {
            let k = smoothstep(-0.2, -0.05, rv);
            let dark = clamp01(streak[i] * 1.5 + 0.5);
            let rc = mix3([0.3, 0.12, 0.045], [0.12, 0.055, 0.025], dark);
            col = mix3(col, scale3(rc, 1.0 + fine * 0.3), k);
            rough = lerp(rough, 0.85, k);
            metal *= 1.0 - k;
            h += k * fine * 0.0002;
            feat = k;
            field = clamp01(1.0 - clamp01((rv + 0.2) * 1.4) + (1.0 - rust) * 0.5);
        }
        m.set_rgb(i, col);
        m.h[i] = h;
        m.rough[i] = clamp01(rough);
        m.metal[i] = clamp01(metal);
        m.feat[i] = feat;
        m.wear[i] = field;
        m.tint[i] = 1.0 - feat;
    }
    m.ao_radius = 2.0;
    m.ao_strength = 0.6;
    m
}

// ------------------------------------------------------------------------------------------------
// RUSTED STEEL   11 coverage at full wear  12 flakiness  13 pitting
// ------------------------------------------------------------------------------------------------
pub fn rust(b: Band, p: &P, seed: u32) -> Mat {
    let tile = p.get(0, 1.0);
    let cover = p.get(11, 0.9);
    let flaky = p.get(12, 0.6);
    let pits = p.get(13, 0.5);
    let mut m = Mat::new(b, tile);
    let s = seed;
    let texel = tile / b.n as f32;
    let p_fl = cells(tile, 0.02);
    let p_pit = cells(tile, 0.004);
    let p_f = cells(tile, 0.0025);
    let [low, mid, scale_n, streak] = b.fill_low_k::<4>(2, |u, v| {
        [fbm(u, v, 3, 5, 0.55, s ^ 1), fbm(u, v, 12, 4, 0.55, s ^ 2), fbm(u, v, 8, 3, 0.5, s ^ 3), fbm2(u, v, 16, 2, 4, 0.5, s ^ 4)]
    });
    for i in 0..b.len() {
        let (u, v) = b.uv(i);
        let fine = pn(u, v, p_f, s ^ 10);
        // mill scale vs bare steel
        let mill = smoothstep(-0.1, 0.1, scale_n[i]);
        let mut col = mix3([0.5, 0.5, 0.51], [0.1, 0.1, 0.11], mill);
        col = scale3(col, 1.0 + fine * 0.05 + low[i] * 0.05);
        let mut rough = lerp(0.35, 0.5, mill) + fine * 0.04;
        let mut metal = lerp(1.0, 0.6, mill);
        let mut h = low[i] * 0.001 + fine * 0.00002;
        let mut feat = 0.0f32;
        let mut field = 1.0f32;
        let rv = low[i] * 0.9 + mid[i] * 0.45 + streak[i] * 0.3 + fine * 0.04;
        let k = smoothstep(-0.55, -0.4, rv);
        if k > 0.0 {
            let fl = worley(u * p_fl as f32, v * p_fl as f32, p_fl, 0.9, s ^ 5);
            let flake = smoothstep(0.0, 0.12, fl.f2 - fl.f1);
            let fid = unit(fl.id);
            let tone = clamp01(mid[i] * 1.5 + 0.5 + (fid - 0.5) * 0.4 * flaky);
            let orange = [0.36, 0.14, 0.045];
            let brown = [0.17, 0.075, 0.03];
            let dark = [0.06, 0.035, 0.025];
            let mut rc = if tone > 0.5 { mix3(brown, orange, (tone - 0.5) * 2.0) } else { mix3(dark, brown, tone * 2.0) };
            rc = scale3(rc, 1.0 + fine * 0.25);
            let thick = clamp01((rv + 0.4) * 2.0);
            col = mix3(col, rc, k);
            rough = lerp(rough, 0.82 + fine * 0.06, k);
            metal *= 1.0 - k;
            h += k * (thick * 0.0012 + flaky * (flake * 0.0004 + fid * 0.0004) + fine * 0.00008);
            // pitting
            let pc = worley(u * p_pit as f32, v * p_pit as f32, p_pit, 0.9, s ^ 6);
            if unit(hash(pc.id)) < pits * 0.4 * thick {
                let pk = smoothstep(0.3, 0.1, pc.f1);
                h -= pk * 0.0007;
                col = scale3(col, 1.0 - pk * 0.6);
            }
            feat = k;
            field = clamp01(1.0 - clamp01((rv + 0.55) * 1.1) * cover);
            let _ = texel;
        }
        m.set_rgb(i, col);
        m.h[i] = h;
        m.rough[i] = clamp01(rough);
        m.metal[i] = clamp01(metal);
        m.feat[i] = feat;
        m.wear[i] = field;
    }
    m
}

// ------------------------------------------------------------------------------------------------
// WOOD PLANKS (structured: planks along u)
//   11 grain contrast  12 weathering (silvering) 0..1  13 knots 0..1  14 gap (m)
//   colour A = wood
// ------------------------------------------------------------------------------------------------
pub fn planks(b: Band, p: &P, seed: u32) -> Mat {
    let tile = p.get(0, 2.0);
    let cols = p.get(1, 2.0);
    let rows = p.get(2, 14.0);
    let stag = p.get(3, 0.382);
    let wood = p.col(5, [0.6, 0.43, 0.28]);
    let contrast = p.get(11, 0.6);
    let weather = p.get(12, 0.3);
    let knots = p.get(13, 0.5);
    let gap = p.get(14, 0.005);
    let mut m = Mat::new(b, tile);
    m.feat_mode = 1.0;
    m.hide_mul = [2.0, 2.0, 2.0];
    m.ao_strength = 0.8;
    let s = seed;
    let texel = tile / b.n as f32;
    let pr = rows as i32;
    let pc = cols as i32;
    let [wob, check_g] = b.fill_low_k::<2>(2, |u, v| [fbm2(u, v, pc * 3, pr * 2, 3, 0.5, s ^ 1), fbm(u, v, 6, 3, 0.5, s ^ 2)]);
    for i in 0..b.len() {
        let (u, v) = b.uv(i);
        let (id, lx, ly, cw, ch) = cell_of(u, v, tile, cols, rows, stag, s ^ 0xc1);
        let sd = sd_rrect(lx, ly, cw * 0.5 - gap * 0.4, ch * 0.5 - gap * 0.5, 0.0015);
        let inside = smoothstep(texel * 0.5, -texel * 0.75, sd);
        let edge_round = smoothstep(0.0, -0.002, sd);
        // log geometry for this board
        let cy = (unit(hash(id ^ 1)) - 0.5) * 0.3;
        let d0 = lerp(0.02, 0.22, unit(hash(id ^ 2)));
        let taper = (unit(hash(id ^ 3)) - 0.5) * 0.06;
        let spacing = lerp(0.0025, 0.006, unit(hash(id ^ 4)));
        let fib = fbm2(u, v, pc * 2, pr * 48, 3, 0.6, s ^ 5);
        let dz = d0 + taper * lx + wob[i] * 0.008 + fib * 0.0006;
        let mut r = ((ly - cy) * (ly - cy) + dz * dz).sqrt();
        // knots distort the rings
        let mut knot = 0.0f32;
        for kk in 0..2u32 {
            let kh = hash(id ^ (0x50 + kk));
            if unit(kh) > knots * 0.6 {
                continue;
            }
            let kx = (unit(hash(kh ^ 1)) - 0.5) * (cw - 0.1);
            let ky = (unit(hash(kh ^ 2)) - 0.5) * ch * 0.7;
            let rk = lerp(0.005, 0.014, unit(hash(kh ^ 3)));
            let dx = (lx - kx) * 0.6;
            let dy = ly - ky;
            let dk = (dx * dx + dy * dy).sqrt();
            let infl = (-(dk / (rk * 3.0)).powi(2)).exp();
            r += infl * rk * 1.5 * (1.0 - dk / (rk * 3.0)).max(0.0);
            knot = knot.max(smoothstep(rk, rk * 0.7, dk));
        }
        let ring = fract(r / spacing + fib * 0.15);
        let late = smoothstep(0.55, 0.85, ring) * (1.0 - smoothstep(0.92, 1.0, ring));
        let tone = 1.0 + (unit(hash(id ^ 6)) - 0.5) * 0.4;
        let hue = (unit(hash(id ^ 7)) - 0.5) * 0.3;
        let mut wc = scale3(mul3(wood, [1.0 + hue * 0.2, 1.0, 1.0 - hue * 0.3]), tone * (1.0 + fib * 0.12));
        wc = mix3(wc, sat3(scale3(wc, 0.58), 1.2), late * contrast);
        wc = mix3(wc, mul3(wc, [0.35, 0.28, 0.24]), knot);
        // weathering: UV-silvering + raised latewood
        let grey = lum3(wc) * 0.85 + 0.035;
        let wthr = clamp01(weather * (1.0 + wob[i] * 0.6));
        wc = mix3(wc, [grey * 0.97, grey * 0.96, grey * 0.94], wthr * 0.85);
        let mut h = late * 0.0002 * (0.3 + weather) + fib * 0.00015 - (1.0 - edge_round) * 0.0012 + knot * 0.0001;
        // nail holes near board ends
        let mut nail = 0.0f32;
        let mut stain = 0.0f32;
        for (sx, sy) in [(1.0f32, 1.0f32), (1.0, -1.0), (-1.0, 1.0), (-1.0, -1.0)] {
            let nx = sx * (cw * 0.5 - 0.04);
            let ny = sy * (ch * 0.5 - 0.028);
            let d = ((lx - nx).powi(2) + (ly - ny).powi(2)).sqrt();
            nail = nail.max(smoothstep(0.0025, 0.0015, d));
            stain = stain.max(smoothstep(0.009, 0.0, d + fib * 0.002));
        }
        wc = mix3(wc, mul3(wc, [0.55, 0.42, 0.33]), stain * 0.7);
        wc = mix3(wc, [0.03, 0.025, 0.02], nail);
        h -= nail * 0.002;
        let gap_c = [0.025, 0.02, 0.017];
        let mut col = mix3(gap_c, wc, inside);
        h = lerp(-0.008, h, inside);
        let mut rough = lerp(0.95, lerp(0.62, 0.85, weather) + fib * 0.05 - late * 0.05, inside);
        let mut feat = 0.0f32;
        let mut field = 1.0f32;
        // checks (splits along the grain) — overlay wear feature
        let cn = fbm2(u, v, pc * 2, pr * 6, 3, 0.5, s ^ 8 ^ (id & 0xff));
        let cw_ = 0.0007 + 0.0012 * clamp01(check_g[i] + 0.5);
        let c = (1.0 - smoothstep(cw_, cw_ + texel, cn.abs() * ch * 0.6)) * inside * smoothstep(-0.1, 0.15, check_g[i] + (unit(hash(id ^ 9)) - 0.5));
        if c > 0.0 {
            col = scale3(col, lerp(1.0, 0.45, c));
            h -= c * 0.0015;
            feat = c;
            field = lerp(0.3, 0.95, unit(hash(id ^ 10)));
            rough = lerp(rough, 0.95, c);
        }
        m.set_rgb(i, col);
        m.h[i] = h;
        m.rough[i] = clamp01(rough);
        m.feat[i] = feat;
        m.wear[i] = field;
        m.tint[i] = inside;
    }
    m
}

// ------------------------------------------------------------------------------------------------
// CERAMIC TILE (structured)  11 grout width (m)  12 glaze variation  13 crazing 0..1
//   colour A = glaze (tintable), colour B = grout
// ------------------------------------------------------------------------------------------------
pub fn tiles(b: Band, p: &P, seed: u32) -> Mat {
    let tile = p.get(0, 0.6);
    let cols = p.get(1, 4.0);
    let rows = p.get(2, 4.0);
    let stag = p.get(3, 0.0);
    let glaze = p.col(5, [0.85, 0.85, 0.83]);
    let grout = p.col(8, [0.6, 0.58, 0.55]);
    let gw = p.get(11, 0.003);
    let var = p.get(12, 0.5);
    let craze = p.get(13, 0.5);
    let mut m = Mat::new(b, tile);
    m.feat_mode = 1.0;
    m.hide_mul = [1.35, 1.35, 1.35];
    let s = seed;
    let texel = tile / b.n as f32;
    let p_sand = cells(tile, 0.0015);
    let p_cz = cells(tile, 0.02);
    let [wav, cz_g] = b.fill_low_k::<2>(2, |u, v| [fbm(u, v, cells(tile, 0.1), 3, 0.5, s ^ 1), fbm(u, v, 5, 3, 0.5, s ^ 2)]);
    for i in 0..b.len() {
        let (u, v) = b.uv(i);
        let (id, lx, ly, cw, ch) = cell_of(u, v, tile, cols, rows, stag, s ^ 0xd1);
        let sd = sd_rrect(lx, ly, cw * 0.5 - gw * 0.5, ch * 0.5 - gw * 0.5, 0.002);
        let inside = smoothstep(texel * 0.5, -texel * 0.5, sd);
        let cushion = smoothstep(0.0, -0.003, sd);
        let sand = pn(u, v, p_sand, s ^ 3);
        let tone = 1.0 + (unit(hash(id ^ 1)) - 0.5) * 0.08 * var;
        let mut gc = scale3(glaze, tone * (1.0 + wav[i] * 0.02 * var));
        gc = mix3(gc, mul3(gc, [1.0, 0.98, 0.95]), unit(hash(id ^ 2)) * var * 0.5);
        let tilt = (unit(hash(id ^ 3)) - 0.5) * 0.0008 * lx / cw + (unit(hash(id ^ 4)) - 0.5) * 0.0008 * ly / ch;
        let th = tilt + wav[i] * 0.00015 - (1.0 - cushion) * 0.001;
        let gh = -0.0018 + sand * 0.0002;
        let mut h = lerp(gh, th, inside);
        let mut col = mix3(scale3(grout, 1.0 + sand * 0.2), gc, inside);
        let mut rough = lerp(0.9, lerp(0.06, 0.14, unit(hash(id ^ 5))) + wav[i] * 0.02, inside);
        let mut feat = 0.0f32;
        let mut field = 1.0f32;
        if inside > 0.0 {
            // edge / corner chips revealing the bisque body
            let edge = 1.0 - smoothstep(-0.006, -0.0015, sd);
            let cn = fbm(u, v, cells(tile, 0.02), 3, 0.5, s ^ 5) + (unit(hash(id ^ 6)) - 0.5) * 0.5;
            let chip = (1.0 - edge) * smoothstep(0.15, 0.2, cn) * inside;
            if chip > 0.0 {
                col = mix3(col, scale3(mix3(col, [0.62, 0.55, 0.48], 0.6), 0.74), chip);
                h -= chip * 0.0015;
                rough = lerp(rough, 0.9, chip);
                feat = chip;
                field = lerp(0.85, 0.3, clamp01(cn * 2.0));
            }
            // crazing: fine crack network in the glaze
            if craze > 0.0 && cz_g[i] > 0.12 {
                let (bd, a, bb) = voronoi_border(u * p_cz as f32 + wav[i] * 1.2, v * p_cz as f32 - wav[i] * 0.8, p_cz, 0.95, s ^ 7);
                if unit(pair_id(a, bb)) < craze * 0.5 {
                    let d = bd * tile / p_cz as f32;
                    let c = (1.0 - smoothstep(0.00015, 0.00015 + texel, d)) * inside;
                    if c > 0.0 {
                        col = scale3(col, lerp(1.0, 0.6, c));
                        feat = feat.max(c);
                        field = field.min(lerp(0.5, 1.0, clamp01(0.5 - cz_g[i])));
                    }
                }
            }
        }
        m.set_rgb(i, col);
        m.h[i] = h;
        m.rough[i] = clamp01(rough);
        m.feat[i] = feat;
        m.wear[i] = field;
        m.tint[i] = inside;
    }
    m
}

// ------------------------------------------------------------------------------------------------
// GRAVEL / DIRT   11 pebble density 0..1  12 pebble size scale  13 dampness
//   colour B = soil
// ------------------------------------------------------------------------------------------------
pub fn gravel(b: Band, p: &P, seed: u32) -> Mat {
    let tile = p.get(0, 2.0);
    let soil = p.col(8, [0.42, 0.35, 0.27]);
    let dens = p.get(11, 0.8);
    let size = p.get(12, 1.0);
    let damp = p.get(13, 0.3);
    let mut m = Mat::new(b, tile);
    m.ao_strength = 1.2;
    let s = seed;
    let p_cr = cells(tile, 0.006);
    let p_f = cells(tile, 0.002);
    let [low, mid] = b.fill_low_k::<2>(4, |u, v| [fbm(u, v, 3, 4, 0.5, s ^ 1), fbm(u, v, 16, 3, 0.5, s ^ 2)]);
    let layers = [
        (cells(tile, 0.03 * size), 0.03 * size, 0.55 * dens, s ^ 0x21),
        (cells(tile, 0.017 * size), 0.017 * size, 0.75 * dens, s ^ 0x22),
        (cells(tile, 0.009 * size), 0.009 * size, 0.85 * dens, s ^ 0x23),
        (cells(tile, 0.005 * size), 0.005 * size, 0.7 * dens, s ^ 0x24),
    ];
    for i in 0..b.len() {
        let (u, v) = b.uv(i);
        let fine = pn(u, v, p_f, s ^ 10);
        let cr = worley(u * p_cr as f32, v * p_cr as f32, p_cr, 0.9, s ^ 11);
        let crumb = smoothstep(0.5, 0.1, cr.f1) * unit(cr.id);
        let hs = low[i] * 0.004 + mid[i] * 0.0012 + crumb * 0.0008 + fine * 0.0001;
        let mut col = scale3(soil, 1.0 + mid[i] * 0.2 + low[i] * 0.15 + crumb * 0.1 + fine * 0.06);
        let dm = clamp01(damp + low[i] * 0.8);
        col = scale3(col, 1.0 - dm * 0.35);
        let mut rough = 0.95 - dm * 0.15;
        let mut h = hs;
        let mut best = (0.0f32, 0u32, 0.0f32, 1.0f32);
        let mut stone = 0.0f32;
        for (pp, cm, prob, ss) in layers {
            let pr = prob * clamp01(0.75 + low[i] * 0.8);
            let (top, id, cov) = stone_layer(u, v, pp, cm, pr, 0.32, 0.5, 0.35, 0.6, ss);
            let t = top - cm * 0.2 * unit(hash(id ^ 9)) + hs * 0.5;
            if cov > 0.0 && t > best.0 {
                best = (t, id, cov, cm);
            }
        }
        if best.0 > hs {
            let (t, id, cov, cm) = best;
            let mut sc = sat3(stone_color(id, 0.85), 0.8);
            sc = scale3(sc, 1.0 + fine * 0.12);
            // soil dust on the flanks
            let film = 1.0 - smoothstep(0.0, 0.5, (t - hs) / (cm * 0.25));
            sc = mix3(sc, col, film * 0.6);
            let vis = cov * clamp01((t - hs) / (cm * 0.05));
            col = mix3(col, sc, vis);
            h = lerp(h, t, vis);
            rough = lerp(rough, lerp(0.55, 0.8, unit(hash(id ^ 3))), vis);
            stone = vis;
        }
        m.set_rgb(i, col);
        m.h[i] = h;
        m.rough[i] = clamp01(rough);
        m.tint[i] = stone; // color = stones, color2 = soil
    }
    m
}

// ------------------------------------------------------------------------------------------------
// GRASS / GROUND COVER   11 density 0..1  12 dryness 0..1  13 clover 0..1
// ------------------------------------------------------------------------------------------------
pub fn grass(b: Band, p: &P, seed: u32) -> Mat {
    let tile = p.get(0, 2.0);
    let soil = p.col(8, [0.3, 0.24, 0.18]);
    let dens = p.get(11, 0.85);
    let dry = p.get(12, 0.3);
    let clover = p.get(13, 0.3);
    let mut m = Mat::new(b, tile);
    m.ao_strength = 0.7;
    let s = seed;
    let cell = 0.022;
    let pc = cells(tile, cell);
    let cell_m = tile / pc as f32;
    let p_cl = cells(tile, 0.012);
    let [low, mid, bare] = b.fill_low_k::<3>(4, |u, v| [fbm(u, v, 3, 4, 0.5, s ^ 1), fbm(u, v, 12, 3, 0.5, s ^ 2), fbm(u, v, 4, 4, 0.55, s ^ 3)]);
    let k_blades = 10u32;
    let dirs: [(f32, f32); 32] = core::array::from_fn(|k| {
        let a = (k as f32 + 0.37) / 32.0 * TAU;
        (a.cos(), a.sin())
    });
    #[allow(non_snake_case)]
    let DIRS = dirs;
    for i in 0..b.len() {
        let (u, v) = b.uv(i);
        let (fx, fy) = (u * pc as f32, v * pc as f32);
        let (cx, cy) = (fx.floor() as i32, fy.floor() as i32);
        let soil_n = pn(u, v, cells(tile, 0.004), s ^ 4);
        let mut col = scale3(soil, 1.0 + soil_n * 0.15 + mid[i] * 0.15);
        let mut h = soil_n * 0.0005 + low[i] * 0.004;
        let mut rough = 0.95;
        let local_d = dens * clamp01(1.0 - smoothstep(0.15, 0.45, bare[i]) * 0.8);
        let dry_l = clamp01(dry + mid[i] * 0.5 + low[i] * 0.3);
        let mut top = h;
        let mut veg = 0.0f32;
        // clover leaves (under the blades)
        if clover > 0.0 && mid[i] + low[i] * 0.5 > 0.3 - clover * 0.5 {
            let c = worley(u * p_cl as f32, v * p_cl as f32, p_cl, 0.9, s ^ 5);
            if c.f1 < 0.42 {
                let k = 1.0 - c.f1 / 0.42;
                let lh = h + 0.012 + k.sqrt() * 0.002;
                if lh > top {
                    top = lh;
                    col = scale3([0.045, 0.09, 0.025], 0.8 + unit(c.id) * 0.4 + k * 0.2);
                    rough = 0.6;
                    veg = 1.0;
                }
            }
        }
        for j in -1..=1 {
            for kx in -1..=1 {
                let hc = h2(wrap(cx + kx, pc), wrap(cy + j, pc), s ^ 6);
                for k in 0..k_blades {
                    let hb = hash(hc ^ (k * 0x9e37_79b9));
                    if unit(hb) > local_d {
                        continue;
                    }
                    let ax = (cx + kx) as f32 + unit(hash(hb ^ 1));
                    let ay = (cy + j) as f32 + unit(hash(hb ^ 2));
                    let l = lerp(0.5, 1.1, unit(hash(hb ^ 4)));
                    let (ex, ey) = (fx - ax, fy - ay);
                    if ex * ex + ey * ey > (l + 0.15) * (l + 0.15) {
                        continue;
                    }
                    let (dcx, dcy) = DIRS[(hash(hb ^ 3) & 31) as usize];
                    let (bx, by) = (ax + dcx * l, ay + dcy * l);
                    let (d, t) = seg_dist(fx, fy, ax, ay, bx, by);
                    let w = lerp(0.06, 0.12, unit(hash(hb ^ 5))) * (1.0 - t).sqrt();
                    if d < w {
                        let x = d / w;
                        let bh = h + 0.01 + t * l * cell_m * 0.8 + unit(hash(hb ^ 6)) * 0.01 + (1.0 - x * x).sqrt() * w * cell_m * 0.5;
                        if bh > top {
                            top = bh;
                            let g = unit(hash(hb ^ 7));
                            let green = mix3([0.035, 0.085, 0.02], [0.1, 0.17, 0.04], g);
                            let straw = mix3([0.22, 0.17, 0.07], [0.36, 0.3, 0.15], g);
                            let isdry = unit(hash(hb ^ 8)) < dry_l;
                            let mut c = if isdry { straw } else { green };
                            c = scale3(c, 0.7 + t * 0.6);
                            col = c;
                            rough = if isdry { 0.85 } else { 0.7 };
                            veg = 1.0;
                        }
                    }
                }
            }
        }
        h = top;
        m.set_rgb(i, col);
        m.h[i] = h;
        m.rough[i] = rough;
        m.tint[i] = veg; // color = vegetation, color2 = soil
    }
    m
}
