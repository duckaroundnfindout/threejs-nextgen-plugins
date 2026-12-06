//! Material recipes (part 3): outdoor ground and rock: sand, dirt, sandstone, snow, mud.
//! Same conventions as `mats.rs`: heights in metres, colours linear, P indices 11+ per recipe.

use crate::img::*;
use crate::mats::*;
use crate::mats2::seg_dist;
use crate::noise::*;

/// Per-texel white noise (integer texel coordinates, so it tiles at any size).
#[inline(always)]
fn texel_hash(b: &Band, i: usize, s: u32) -> f32 {
    unit(h2((i % b.n) as i32, (i / b.n + b.y0) as i32, s))
}

// ------------------------------------------------------------------------------------------------
// SAND   11 wind ripples 0..1   12 pebbles / shell grit 0..1   13 damp 0..1
//   colour A = sand (tintable), pebbles take colour B's tint layer
// ------------------------------------------------------------------------------------------------
pub fn sand(b: Band, p: &P, seed: u32) -> Mat {
    let tile = p.get(0, 2.0);
    let sand = p.col(5, [0.78, 0.66, 0.48]);
    let ripples = p.get(11, 0.7);
    let pebbles = p.get(12, 0.1);
    let damp = p.get(13, 0.0);
    let mut m = Mat::new(b, tile);
    m.ao_strength = 0.7;
    m.ao_radius = 1.5;
    let s = seed;
    // ripples ~8.5 cm apart, crests along u, sinuous and bifurcating through a warped phase
    let rp = cells(tile, 0.085) as f32;
    let p_g = cells(tile, 0.0016);
    let p_pb = cells(tile, 0.018);
    let [low, warp, warp2, mid] = b.fill_low_k::<4>(4, |u, v| [fbm(u, v, 2, 4, 0.5, s ^ 1), fbm(u, v, 3, 3, 0.5, s ^ 2), fbm(u, v, 7, 3, 0.5, s ^ 3), fbm(u, v, 12, 3, 0.5, s ^ 4)]);
    for i in 0..b.len() {
        let (u, v) = b.uv(i);
        let ph = v * rp + warp[i] * 2.4 + warp2[i] * 0.7;
        let x = fract(ph);
        // gentle stoss slope, steep lee face
        let prof = if x < 0.72 { smoothstep(0.0, 0.72, x) } else { 1.0 - smoothstep(0.72, 1.0, x) };
        let amp = ripples * clamp01(0.5 + low[i] * 0.9 + mid[i] * 0.4);
        let fine = pn(u, v, p_g, s ^ 10);
        let mut h = low[i] * 0.01 + mid[i] * 0.0012 + prof * 0.006 * amp + fine * 0.00012;
        let mut col = scale3(sand, 1.0 + low[i] * 0.07 + mid[i] * 0.05 + (prof - 0.5) * 0.12 * amp + fine * 0.05);
        // heavy (dark) minerals settle in the ripple troughs
        let tr = (1.0 - prof) * (1.0 - prof) * amp;
        col = mix3(col, mul3(col, [0.6, 0.58, 0.6]), tr * 0.35);
        let mut rough = 0.93 - fine * 0.03;
        // individual grains: dark mineral specks, bright quartz glints
        let g = texel_hash(&b, i, s ^ 11);
        if g < 0.05 {
            col = scale3(col, 0.6);
        } else if g > 0.975 {
            col = scale3(col, 1.2);
            rough = 0.45;
            h += 0.00006;
        }
        // damp: low areas darker and smoother (moisture held in the hollows)
        let dm = clamp01(damp * (1.1 - low[i] * 1.2));
        col = scale3(col, 1.0 - dm * 0.4);
        rough = lerp(rough, 0.62, dm);
        let mut tint = 1.0;
        if pebbles > 0.0 {
            let (top, id, cov) = stone_layer(u, v, p_pb, tile / p_pb as f32, pebbles * 0.35, 0.18, 0.4, 0.15, 0.5, s ^ 0x31);
            let t = top * 0.6 + h;
            if cov > 0.0 && t > h {
                let sc = if unit(hash(id ^ 7)) < 0.3 { scale3([0.72, 0.68, 0.6], 0.9 + unit(id) * 0.2) } else { sat3(stone_color(id, 0.9), 0.8) };
                let vis = cov * clamp01((t - h) / 0.0004);
                col = mix3(col, sc, vis);
                h = lerp(h, t, vis);
                rough = lerp(rough, 0.6, vis);
                tint = 1.0 - vis;
            }
        }
        m.set_rgb(i, col);
        m.h[i] = h;
        m.rough[i] = clamp01(rough);
        m.tint[i] = tint;
    }
    m
}

// ------------------------------------------------------------------------------------------------
// DIRT / SOIL   11 clods 0..1   12 stones 0..1   13 drying cracks 0..1   14 leaf litter / twigs 0..1
//   colour A = soil (tintable); stones and litter are the secondary layer
// ------------------------------------------------------------------------------------------------
pub fn dirt(b: Band, p: &P, seed: u32) -> Mat {
    let tile = p.get(0, 2.0);
    let soil = p.col(5, [0.42, 0.32, 0.23]);
    let clods = p.get(11, 0.6);
    let stones = p.get(12, 0.3);
    let cracks = p.get(13, 0.3);
    let litter = p.get(14, 0.2);
    let mut m = Mat::new(b, tile);
    m.ao_strength = 1.1;
    let s = seed;
    let p_cl = cells(tile, 0.028);
    let p_cr = cells(tile, 0.007);
    let p_f = cells(tile, 0.002);
    let p_ck = cells(tile, 0.2);
    let p_tw = cells(tile, 0.07);
    let [low, mid, org, dry] = b.fill_low_k::<4>(4, |u, v| [fbm(u, v, 3, 4, 0.5, s ^ 1), fbm(u, v, 14, 3, 0.5, s ^ 2), fbm(u, v, 5, 4, 0.55, s ^ 3), fbm(u, v, 2, 3, 0.5, s ^ 4)]);
    let layers = [(cells(tile, 0.016), 0.55 * stones, s ^ 0x41), (cells(tile, 0.008), 0.7 * stones, s ^ 0x42)];
    for i in 0..b.len() {
        let (u, v) = b.uv(i);
        let fine = pn(u, v, p_f, s ^ 10);
        // clods: rounded lumps, drier (lighter) on top
        let c = worley(u * p_cl as f32, v * p_cl as f32, p_cl, 0.9, s ^ 5);
        let lump = smoothstep(0.75, 0.05, c.f1) * (0.4 + 0.6 * unit(c.id)) * clods;
        let cr = worley(u * p_cr as f32, v * p_cr as f32, p_cr, 0.9, s ^ 6);
        let crumb = smoothstep(0.55, 0.1, cr.f1) * unit(cr.id);
        let mut h = low[i] * 0.006 + mid[i] * 0.0015 + lump * 0.005 + crumb * 0.0007 + fine * 0.0001;
        let mut col = scale3(soil, 1.0 + mid[i] * 0.15 + low[i] * 0.1 + lump * 0.12 + crumb * 0.08 + fine * 0.07);
        let mut rough = 0.94 - fine * 0.03;
        let mut feat = 0.0f32;
        let mut field = 1.0f32;
        let mut tint = 1.0f32;
        // drying cracks: polygonal network, wider where the ground is drier; revealed by wear
        if cracks > 0.0 {
            let (d, _, _) = voronoi_border(u * p_ck as f32, v * p_ck as f32, p_ck, 0.85, s ^ 7);
            let dl = clamp01(cracks * (0.6 + dry[i] * 1.2));
            let w = 0.015 + 0.03 * dl;
            let k = 1.0 - smoothstep(w * 0.4, w, d);
            if k > 0.0 && dl > 0.05 {
                h -= k * 0.004 * dl;
                col = scale3(col, 1.0 - k * 0.45);
                feat = k;
                field = clamp01(1.0 - dl * 0.9 + d * 4.0);
            }
            // crust between the cracks is lighter
            col = scale3(col, 1.0 + dl * 0.12 * (1.0 - k));
        }
        // organic matter: darker humus patches, leaf bits and twigs
        let humus = smoothstep(0.05, 0.35, org[i]) * litter;
        col = mix3(col, mul3(col, [0.55, 0.5, 0.45]), humus * 0.7);
        if litter > 0.0 {
            let (cx, cy) = ((u * p_tw as f32).floor() as i32, (v * p_tw as f32).floor() as i32);
            let (fx, fy) = (u * p_tw as f32, v * p_tw as f32);
            for j in -1..=1 {
                for k in -1..=1 {
                    let hh = h2(wrap(cx + k, p_tw), wrap(cy + j, p_tw), s ^ 8);
                    if unit(hash(hh ^ 1)) > litter * 0.5 {
                        continue;
                    }
                    let ax = (cx + k) as f32 + unit(hh);
                    let ay = (cy + j) as f32 + unit(hash(hh ^ 2));
                    let leaf = unit(hash(hh ^ 9)) < 0.6;
                    if leaf {
                        // flat leaf fragment: small ellipse
                        let (dx, dy) = (fx - ax, fy - ay);
                        let a = unit(hash(hh ^ 3)) * TAU;
                        let (ca, sa) = (a.cos(), a.sin());
                        let (rx, ry) = ((ca * dx + sa * dy) / 0.32, (-sa * dx + ca * dy) / 0.16);
                        let e = rx * rx + ry * ry;
                        if e < 1.0 {
                            let lh = h + 0.0015 + (1.0 - e) * 0.0008;
                            if lh > h {
                                let t = unit(hash(hh ^ 4));
                                col = mix3([0.16, 0.08, 0.03], [0.32, 0.2, 0.07], t);
                                h = lh;
                                rough = 0.75;
                                tint = 0.0;
                            }
                        }
                    } else {
                        let a = unit(hash(hh ^ 3)) * TAU;
                        let l = lerp(0.6, 1.5, unit(hash(hh ^ 5)));
                        let (d, _) = seg_dist(fx, fy, ax, ay, ax + a.cos() * l, ay + a.sin() * l);
                        let w = 0.035;
                        if d < w {
                            let x = d / w;
                            let th = h + 0.002 + (1.0 - x * x).sqrt() * 0.0025;
                            if th > h {
                                col = scale3([0.12, 0.085, 0.055], 0.8 + 0.4 * unit(hash(hh ^ 6)));
                                h = th;
                                rough = 0.8;
                                tint = 0.0;
                            }
                        }
                    }
                }
            }
        }
        // embedded stones
        let mut best = (0.0f32, 0u32, 0.0f32, 1.0f32);
        for (pp, prob, ss) in layers {
            if prob <= 0.0 {
                continue;
            }
            let cm = tile / pp as f32;
            let (top, id, cov) = stone_layer(u, v, pp, cm, prob, 0.25, 0.5, 0.45, 0.5, ss);
            let t = top * 0.7 - cm * 0.12 + low[i] * 0.006;
            if cov > 0.0 && t > best.0 {
                best = (t, id, cov, cm);
            }
        }
        if best.2 > 0.0 && best.0 > h {
            let (t, id, cov, cm) = best;
            let sc = mix3(sat3(stone_color(id, 0.85), 0.75), col, 0.25);
            let vis = cov * clamp01((t - h) / (cm * 0.04));
            col = mix3(col, sc, vis);
            h = lerp(h, t, vis);
            rough = lerp(rough, 0.7, vis);
            tint = tint.min(1.0 - vis);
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
// ROCK / SANDSTONE (bedded)   11 strata relief 0..1   12 cross-bedding 0..1   13 joints 0..1
//   14 erosion pits (honeycomb weathering) 0..1
//   colour A = rock (tintable), colour B = iron-rich darker beds (secondary layer)
//   Beds run along u: map with 'hexu' tiling (offsets along the beds only) so they stay continuous.
// ------------------------------------------------------------------------------------------------
pub fn rock(b: Band, p: &P, seed: u32) -> Mat {
    let tile = p.get(0, 4.0);
    let base = p.col(5, [0.74, 0.58, 0.42]);
    let band = p.col(8, [0.56, 0.36, 0.24]);
    let strata = p.get(11, 0.7);
    let cross = p.get(12, 0.5);
    let joints = p.get(13, 0.5);
    let erosion = p.get(14, 0.4);
    let mut m = Mat::new(b, tile);
    m.ao_radius = 2.5;
    m.ao_strength = 1.1;
    let s = seed;
    let rows = cells(tile, 0.16);
    let p_j = cells(tile, 0.9);
    let p_pit = cells(tile, 0.05);
    let p_g = cells(tile, 0.003);
    let p_f = cells(tile, 0.012);
    let [low, warp, mid, pitm] = b.fill_low_k::<4>(4, |u, v| [fbm(u, v, 2, 4, 0.5, s ^ 1), fbm(u, v, 3, 3, 0.5, s ^ 2), fbm(u, v, 10, 4, 0.55, s ^ 3), fbm(u, v, 4, 3, 0.5, s ^ 4)]);
    for i in 0..b.len() {
        let (u, v) = b.uv(i);
        let ph = v * rows as f32 + warp[i] * 1.6;
        let k = wrap(ph.floor() as i32, rows);
        let t = fract(ph);
        let hb = h2(k, 0, s ^ 5);
        let hard = unit(hb);
        let iron = smoothstep(0.55, 0.85, unit(hash(hb ^ 1)));
        // bed relief: harder beds stand proud, rounded bed edges
        let edge = smoothstep(0.0, 0.18, t) * smoothstep(1.0, 0.82, t);
        let grain = pn(u, v, p_g, s ^ 10);
        let fl = pn(u, v, p_f, s ^ 11);
        let mut h = low[i] * 0.03 + mid[i] * 0.006 + (hard - 0.5) * 0.025 * strata * (0.35 + 0.65 * edge) + fl * 0.0015 + grain * 0.0003;
        let mut col = mix3(base, band, iron * 0.85);
        col = scale3(col, 1.0 + (hard - 0.5) * 0.12 + mid[i] * 0.08 + grain * 0.05 + fl * 0.04);
        // cross-bedding: thin inclined laminae inside each bed
        let dir = if unit(hash(hb ^ 2)) < 0.5 { 1.0 } else { -1.0 };
        let lam = (TAU * ((u * rows as f32 * 0.5 * dir + t * 2.5 + mid[i] * 0.8) * 3.0)).sin();
        col = scale3(col, 1.0 + lam * 0.05 * cross);
        h += lam * 0.0002 * cross;
        // thin dark parting at each bed boundary
        let part = 1.0 - smoothstep(0.0, 0.04, t.min(1.0 - t));
        col = scale3(col, 1.0 - part * 0.3 * strata);
        h -= part * 0.003 * strata;
        let mut rough = 0.9 - grain * 0.04;
        let mut feat = 0.0f32;
        let mut field = 1.0f32;
        // joints: big blocky fracture network, revealed progressively by wear
        if joints > 0.0 {
            let (d, _, _) = voronoi_border(u * p_j as f32, v * p_j as f32, p_j, 0.8, s ^ 6);
            let w = 0.008 + 0.012 * joints;
            let kk = 1.0 - smoothstep(w * 0.3, w, d + fl * 0.004);
            if kk > 0.0 {
                h -= kk * 0.012;
                col = scale3(col, 1.0 - kk * 0.55);
                feat = kk;
                field = clamp01(1.0 - joints * 0.8 + d * 8.0);
            }
        }
        // honeycomb (tafoni) pits in soft beds
        if erosion > 0.0 {
            let pm = smoothstep(0.2, -0.1, pitm[i] - erosion * 0.4 + hard * 0.3);
            if pm > 0.0 {
                let c = worley(u * p_pit as f32, v * p_pit as f32, p_pit, 0.9, s ^ 7);
                let cup = smoothstep(0.75, 0.15, c.f1) * pm;
                h -= cup * 0.01;
                col = mix3(col, mul3(col, [0.7, 0.64, 0.6]), cup * 0.7);
                rough = lerp(rough, 0.95, cup);
                if cup > feat {
                    feat = cup;
                    field = clamp01(1.0 - pm * 0.8 + (1.0 - unit(c.id)) * 0.3);
                }
            }
        }
        m.set_rgb(i, col);
        m.h[i] = h;
        m.rough[i] = clamp01(rough);
        m.feat[i] = feat;
        m.wear[i] = field;
        m.tint[i] = 1.0 - iron;
    }
    m
}

// ------------------------------------------------------------------------------------------------
// SNOW   11 drifts / wind ridges 0..1   12 sparkle 0..1   13 grit (dirty snow, wear feature) 0..1
//   14 icy crust 0..1        colour A = snow (tintable)
// ------------------------------------------------------------------------------------------------
pub fn snow(b: Band, p: &P, seed: u32) -> Mat {
    let tile = p.get(0, 3.0);
    let snow = p.col(5, [0.93, 0.95, 0.97]);
    let drift = p.get(11, 0.6);
    let sparkle = p.get(12, 0.6);
    let grit = p.get(13, 0.2);
    let crust = p.get(14, 0.2);
    let mut m = Mat::new(b, tile);
    m.ao_strength = 0.45;
    m.ao_radius = 2.0;
    let s = seed;
    let p_f = cells(tile, 0.006);
    let [low, sast, mid, cr, gm] = b.fill_low_k::<5>(4, |u, v| {
        [fbm(u, v, 2, 4, 0.5, s ^ 1), fbm2(u, v, 2, 9, 4, 0.5, s ^ 2), fbm(u, v, 8, 3, 0.5, s ^ 3), fbm(u, v, 4, 4, 0.5, s ^ 4), fbm(u, v, 6, 4, 0.55, s ^ 5)]
    });
    for i in 0..b.len() {
        let (u, v) = b.uv(i);
        let fine = pn(u, v, p_f, s ^ 10);
        let ridge = 1.0 - sast[i].abs() * 2.0;
        let ridge = ridge.max(0.0).powi(3);
        let icy = smoothstep(0.0, 0.25, cr[i] + crust * 0.6 - 0.45) * crust.min(1.0) ;
        let mut h = low[i] * 0.035 * (0.4 + drift) + ridge * 0.008 * drift + mid[i] * 0.003 + fine * 0.0006 * (1.0 - icy * 0.8);
        // faint blue in the hollows (light scattered through the snowpack), brighter crests
        let hol = clamp01(-low[i] * 1.5 - ridge * 0.3 + 0.3);
        let mut col = mix3(snow, mul3(snow, [0.86, 0.92, 1.0]), hol * 0.5);
        col = scale3(col, 1.0 + mid[i] * 0.025 + fine * 0.02);
        let mut rough = 0.62 + fine * 0.06 + mid[i] * 0.04;
        // icy crust: glassy, slightly greyer, smoother
        col = mix3(col, mul3(col, [0.88, 0.9, 0.93]), icy);
        rough = lerp(rough, 0.16, icy);
        // sparkle: isolated facets (single texel spikes tilt the Sobel normal) with low roughness
        let g = texel_hash(&b, i, s ^ 11);
        if g < 0.02 * sparkle {
            h += 0.0004;
            rough = 0.06;
            col = scale3(col, 1.04);
        }
        // grit: dirty patches, appear with wear (trodden / old snow)
        let mut feat = 0.0f32;
        let mut field = 1.0f32;
        if grit > 0.0 {
            let gk = smoothstep(0.0, 0.3, gm[i] + grit * 0.4 - 0.2 - hol * 0.1);
            if gk > 0.0 {
                let speck = texel_hash(&b, i, s ^ 12);
                col = mix3(col, mul3(col, [0.62, 0.58, 0.54]), gk * (0.5 + 0.5 * speck) * 0.8);
                rough = lerp(rough, 0.75, gk * 0.5);
                feat = gk;
                field = clamp01(1.0 - gm[i] * 1.2 - grit * 0.6);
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
// MUD   11 prints (boot / hoof imprints) 0..1   12 standing water 0..1   13 stones 0..1
//   colour A = wet mud (tintable), colour B = drier crust on the high spots (secondary layer)
// ------------------------------------------------------------------------------------------------
pub fn mud(b: Band, p: &P, seed: u32) -> Mat {
    let tile = p.get(0, 2.0);
    let wet = p.col(5, [0.3, 0.23, 0.17]);
    let crust = p.col(8, [0.5, 0.42, 0.33]);
    let prints = p.get(11, 0.5);
    let water = p.get(12, 0.5);
    let stones = p.get(13, 0.2);
    let mut m = Mat::new(b, tile);
    m.ao_strength = 0.9;
    let s = seed;
    let p_pr = cells(tile, 0.3);
    let p_f = cells(tile, 0.003);
    let p_sq = cells(tile, 0.012);
    let p_st = cells(tile, 0.02);
    let [low, mid, dry] = b.fill_low_k::<3>(4, |u, v| [fbm(u, v, 3, 4, 0.5, s ^ 1), fbm(u, v, 12, 3, 0.5, s ^ 2), fbm(u, v, 5, 3, 0.5, s ^ 3)]);
    let wl = lerp(-0.018, -0.002, water);
    for i in 0..b.len() {
        let (u, v) = b.uv(i);
        let fine = pn(u, v, p_f, s ^ 10);
        let sq = pn(u, v, p_sq, s ^ 11);
        let mut h = low[i] * 0.016 + mid[i] * 0.004 + sq * 0.0012 + fine * 0.00015;
        // prints: elongated imprints with a squeezed-up rim
        if prints > 0.0 {
            let c = worley(u * p_pr as f32, v * p_pr as f32, p_pr, 0.8, s ^ 5);
            if unit(hash(c.id ^ 1)) < prints * 0.8 {
                let a = unit(hash(c.id ^ 2)) * TAU;
                let (ca, sa) = (a.cos(), a.sin());
                let (rx, ry) = ((ca * c.dx + sa * c.dy) / 0.17, (-sa * c.dx + ca * c.dy) / 0.4);
                let e = (rx * rx + ry * ry).sqrt();
                let dep = 0.012 * (0.6 + 0.4 * unit(hash(c.id ^ 3)));
                h -= dep * smoothstep(1.0, 0.75, e);
                h += dep * 0.35 * smoothstep(0.85, 1.0, e) * smoothstep(1.3, 1.0, e);
                // heel / toe split for boot-like prints
                h += dep * 0.4 * smoothstep(0.12, 0.0, (ry - 0.15).abs()) * smoothstep(1.0, 0.7, e);
            }
        }
        let dl = smoothstep(-0.004, 0.012, h + dry[i] * 0.01);
        let mut col = mix3(scale3(wet, 1.0 + mid[i] * 0.1 + sq * 0.06), scale3(crust, 1.0 + fine * 0.05 + mid[i] * 0.08), dl);
        let mut rough = lerp(0.42 + sq * 0.08, 0.82, dl);
        let mut tint = 1.0 - dl;
        // standing water: flat film in the low spots
        if h < wl {
            let d = clamp01((wl - h) / 0.004);
            h = wl;
            col = scale3(col, 1.0 - 0.45 * d);
            rough = lerp(rough, 0.04, d);
        }
        if stones > 0.0 {
            let cm = tile / p_st as f32;
            let (top, id, cov) = stone_layer(u, v, p_st, cm, stones * 0.5, 0.2, 0.45, 0.4, 0.4, s ^ 0x51);
            let t = top * 0.6 + low[i] * 0.016 - cm * 0.05;
            if cov > 0.0 && t > h {
                let vis = cov * clamp01((t - h) / (cm * 0.03));
                col = mix3(col, mix3(sat3(stone_color(id, 0.8), 0.7), col, 0.3), vis);
                h = lerp(h, t, vis);
                rough = lerp(rough, 0.55, vis);
                tint = tint.min(1.0 - vis);
            }
        }
        m.set_rgb(i, col);
        m.h[i] = h;
        m.rough[i] = clamp01(rough);
        m.tint[i] = tint;
    }
    m
}
