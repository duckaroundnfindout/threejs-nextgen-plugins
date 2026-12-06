//! Weathering volume: a coarse voxel field around static geometry that tells the surface shader
//! where dirt collects, where water runs and how high above the ground a point is. Baked once.
//!
//!   R  occupancy blurred at a small radius  (> flat baseline = crevice / corner, < = convex edge)
//!   G  occupancy blurred at a large radius  (large-scale occlusion: alleys, under ledges)
//!   B  drip: exp(-d / L), d = distance below the nearest water-shedding top surface above
//!   A  height above the first solid below, / max height
//!
//! cfg: minX minY minZ voxel  nx ny nz  rNear(vox) rFar(vox) dripLen(m) maxH(m)  0...
//! Output: RGBA8 nx*ny*nz (x fastest, then y, then z) followed by 4 f32 calibration values
//! (flat baseline near, flat baseline far, maxH, voxel).

pub fn bake(tris: &[f32], cfg: &[f32]) -> Vec<u8> {
    let (ox, oy, oz, vox) = (cfg[0], cfg[1], cfg[2], cfg[3]);
    let (nx, ny, nz) = (cfg[4] as usize, cfg[5] as usize, cfg[6] as usize);
    let r_near = cfg[7].max(1.0) as usize;
    let r_far = cfg[8].max(1.0) as usize;
    let drip_len = cfg[9].max(0.1);
    let max_h = cfg[10].max(0.5);
    let n = nx * ny * nz;
    let idx = |x: usize, y: usize, z: usize| (z * ny + y) * nx + x;

    // --- 1. conservative surface voxelisation (triangle / box SAT) -------------------------------
    let mut occ = vec![0u8; n];
    let ntri = tris.len() / 9;
    let half = 0.5 * vox;
    for t in 0..ntri {
        let p = &tris[t * 9..t * 9 + 9];
        let v = [[p[0], p[1], p[2]], [p[3], p[4], p[5]], [p[6], p[7], p[8]]];
        let mut lo = [f32::MAX; 3];
        let mut hi = [f32::MIN; 3];
        for c in v.iter() {
            for k in 0..3 {
                lo[k] = lo[k].min(c[k]);
                hi[k] = hi[k].max(c[k]);
            }
        }
        let org = [ox, oy, oz];
        let dims = [nx, ny, nz];
        let mut a = [0usize; 3];
        let mut b = [0usize; 3];
        let mut skip = false;
        for k in 0..3 {
            let l = ((lo[k] - org[k]) / vox).floor() as i64;
            let h = ((hi[k] - org[k]) / vox).floor() as i64;
            if h < 0 || l >= dims[k] as i64 {
                skip = true;
            }
            a[k] = l.max(0) as usize;
            b[k] = (h.min(dims[k] as i64 - 1)).max(0) as usize;
        }
        if skip {
            continue;
        }
        for z in a[2]..=b[2] {
            for y in a[1]..=b[1] {
                for x in a[0]..=b[0] {
                    let i = idx(x, y, z);
                    if occ[i] != 0 {
                        continue;
                    }
                    let c = [ox + (x as f32 + 0.5) * vox, oy + (y as f32 + 0.5) * vox, oz + (z as f32 + 0.5) * vox];
                    if tri_box(&c, half, &v) {
                        occ[i] = 1;
                    }
                }
            }
        }
    }

    // --- 2. solid fill: everything not reachable from the sky is solid ----------------------------
    let mut ext = vec![0u8; n];
    let mut stack: Vec<u32> = Vec::with_capacity(nx * nz * 4);
    for z in 0..nz {
        for x in 0..nx {
            let i = idx(x, ny - 1, z);
            if occ[i] == 0 {
                ext[i] = 1;
                stack.push(i as u32);
            }
        }
    }
    while let Some(i) = stack.pop() {
        let i = i as usize;
        let x = i % nx;
        let y = (i / nx) % ny;
        let z = i / (nx * ny);
        let mut visit = |j: usize, st: &mut Vec<u32>| {
            if occ[j] == 0 && ext[j] == 0 {
                ext[j] = 1;
                st.push(j as u32);
            }
        };
        if x > 0 { visit(i - 1, &mut stack); }
        if x + 1 < nx { visit(i + 1, &mut stack); }
        if y > 0 { visit(i - nx, &mut stack); }
        if y + 1 < ny { visit(i + nx, &mut stack); }
        if z > 0 { visit(i - nx * ny, &mut stack); }
        if z + 1 < nz { visit(i + nx * ny, &mut stack); }
    }
    let solid: Vec<f32> = (0..n).map(|i| if ext[i] == 0 { 1.0 } else { 0.0 }).collect();

    // --- 3. blurred occupancy at two radii ---------------------------------------------------------
    let near = blur3(&solid, nx, ny, nz, r_near);
    let far = blur3(&solid, nx, ny, nz, r_far);

    // --- 4. drip + height above ground, per column --------------------------------------------------
    let mut drip = vec![0f32; n];
    let mut hgt = vec![0f32; n];
    let big = 1e6f32;
    for z in 0..nz {
        for x in 0..nx {
            let mut d = big;
            for y in (0..ny).rev() {
                let i = idx(x, y, z);
                if solid[i] > 0.5 {
                    let top = y + 1 >= ny || solid[idx(x, y + 1, z)] < 0.5;
                    d = if top { 0.0 } else { d + vox };
                } else if d < big {
                    d += vox;
                }
                drip[i] = if d < big { (-d / drip_len).exp() } else { 0.0 };
            }
            let mut last: i64 = -1;
            for y in 0..ny {
                let i = idx(x, y, z);
                if solid[i] > 0.5 {
                    last = y as i64;
                    hgt[i] = 0.0;
                } else {
                    hgt[i] = if last >= 0 { (y as i64 - last) as f32 * vox } else { max_h };
                }
            }
        }
    }
    // wall faces sample just outside the wall: let air voxels see the drip of adjacent solids
    let mut drip2 = drip.clone();
    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                let i = idx(x, y, z);
                if solid[i] > 0.5 {
                    continue;
                }
                let mut m = drip[i];
                if x > 0 && solid[i - 1] > 0.5 { m = m.max(drip[i - 1] * 0.8); }
                if x + 1 < nx && solid[i + 1] > 0.5 { m = m.max(drip[i + 1] * 0.8); }
                if z > 0 && solid[i - nx * ny] > 0.5 { m = m.max(drip[i - nx * ny] * 0.8); }
                if z + 1 < nz && solid[i + nx * ny] > 0.5 { m = m.max(drip[i + nx * ny] * 0.8); }
                drip2[i] = m;
            }
        }
    }

    // --- 5. calibration: what a flat, open, up-facing surface reads ---------------------------------
    let sample = |f: &[f32], p: [f32; 3]| -> f32 {
        let gx = (p[0] - ox) / vox - 0.5;
        let gy = (p[1] - oy) / vox - 0.5;
        let gz = (p[2] - oz) / vox - 0.5;
        let (x0, y0, z0) = (gx.floor(), gy.floor(), gz.floor());
        let (tx, ty, tz) = (gx - x0, gy - y0, gz - z0);
        let cl = |v: f32, m: usize| (v.max(0.0) as usize).min(m - 1);
        let (x0i, y0i, z0i) = (cl(x0, nx), cl(y0, ny), cl(z0, nz));
        let (x1i, y1i, z1i) = (cl(x0 + 1.0, nx), cl(y0 + 1.0, ny), cl(z0 + 1.0, nz));
        let l = |a: f32, b: f32, t: f32| a + (b - a) * t;
        let c00 = l(f[idx(x0i, y0i, z0i)], f[idx(x1i, y0i, z0i)], tx);
        let c10 = l(f[idx(x0i, y1i, z0i)], f[idx(x1i, y1i, z0i)], tx);
        let c01 = l(f[idx(x0i, y0i, z1i)], f[idx(x1i, y0i, z1i)], tx);
        let c11 = l(f[idx(x0i, y1i, z1i)], f[idx(x1i, y1i, z1i)], tx);
        l(l(c00, c10, ty), l(c01, c11, ty), tz)
    };
    let mut sn: Vec<f32> = Vec::new();
    let mut sf: Vec<f32> = Vec::new();
    let mut rng = 0x1234_5678u32;
    let mut rnd = || {
        rng ^= rng << 13;
        rng ^= rng >> 17;
        rng ^= rng << 5;
        (rng >> 8) as f32 / 16_777_216.0
    };
    for t in 0..ntri {
        let p = &tris[t * 9..t * 9 + 9];
        let e1 = [p[3] - p[0], p[4] - p[1], p[5] - p[2]];
        let e2 = [p[6] - p[0], p[7] - p[1], p[8] - p[2]];
        let nn = [e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]];
        let len = (nn[0] * nn[0] + nn[1] * nn[1] + nn[2] * nn[2]).sqrt();
        if len < 1e-9 || nn[1] / len < 0.95 {
            continue;
        }
        let area = 0.5 * len;
        let k = ((area / (vox * vox) * 0.05) as usize).clamp(1, 64);
        for _ in 0..k {
            let (mut a, mut b) = (rnd(), rnd());
            if a + b > 1.0 {
                a = 1.0 - a;
                b = 1.0 - b;
            }
            let q = [p[0] + e1[0] * a + e2[0] * b, p[1] + e1[1] * a + e2[1] * b + vox * 0.6, p[2] + e1[2] * a + e2[2] * b];
            if q[0] < ox || q[2] < oz || q[0] > ox + nx as f32 * vox || q[2] > oz + nz as f32 * vox || q[1] > oy + ny as f32 * vox {
                continue;
            }
            sn.push(sample(&near, q));
            sf.push(sample(&far, q));
        }
    }
    let median = |v: &mut Vec<f32>, d: f32| -> f32 {
        if v.is_empty() {
            return d;
        }
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        v[v.len() / 2]
    };
    let base_n = median(&mut sn, 0.4);
    let base_f = median(&mut sf, 0.45);

    let mut out = Vec::with_capacity(n * 4 + 16);
    for i in 0..n {
        out.push(crate::img::u8n(near[i]));
        out.push(crate::img::u8n(far[i]));
        out.push(crate::img::u8n(drip2[i]));
        out.push(crate::img::u8n(hgt[i] / max_h));
    }
    for f in [base_n, base_f, max_h, vox] {
        out.extend_from_slice(&f.to_le_bytes());
    }
    out
}

/// Separable 3D box blur (two passes per axis), clamped borders.
fn blur3(src: &[f32], nx: usize, ny: usize, nz: usize, r: usize) -> Vec<f32> {
    let mut a = src.to_vec();
    let mut b = vec![0f32; a.len()];
    for _ in 0..2 {
        // x
        for z in 0..nz {
            for y in 0..ny {
                let row = (z * ny + y) * nx;
                box1(&a[row..row + nx], &mut b[row..row + nx], 1, r);
            }
        }
        std::mem::swap(&mut a, &mut b);
        // y
        let mut line = vec![0f32; ny];
        let mut outl = vec![0f32; ny];
        for z in 0..nz {
            for x in 0..nx {
                for y in 0..ny {
                    line[y] = a[(z * ny + y) * nx + x];
                }
                box1(&line, &mut outl, 1, r);
                for y in 0..ny {
                    b[(z * ny + y) * nx + x] = outl[y];
                }
            }
        }
        std::mem::swap(&mut a, &mut b);
        // z
        let mut line = vec![0f32; nz];
        let mut outl = vec![0f32; nz];
        for y in 0..ny {
            for x in 0..nx {
                for z in 0..nz {
                    line[z] = a[(z * ny + y) * nx + x];
                }
                box1(&line, &mut outl, 1, r);
                for z in 0..nz {
                    b[(z * ny + y) * nx + x] = outl[z];
                }
            }
        }
        std::mem::swap(&mut a, &mut b);
    }
    a
}

fn box1(src: &[f32], dst: &mut [f32], _stride: usize, r: usize) {
    let n = src.len();
    let w = (2 * r + 1) as f32;
    let at = |i: i64| src[i.clamp(0, n as i64 - 1) as usize];
    let mut acc = 0.0;
    for k in -(r as i64)..=(r as i64) {
        acc += at(k);
    }
    for i in 0..n {
        dst[i] = acc / w;
        acc += at(i as i64 + r as i64 + 1) - at(i as i64 - r as i64);
    }
}

/// Akenine-Möller triangle / AABB overlap test.
fn tri_box(c: &[f32; 3], h: f32, v: &[[f32; 3]; 3]) -> bool {
    let sub = |a: [f32; 3], b: &[f32; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    let v0 = sub(v[0], c);
    let v1 = sub(v[1], c);
    let v2 = sub(v[2], c);
    let e = [sub(v1, &v0), sub(v2, &v1), sub(v0, &v2)];
    // 9 edge axes
    for ei in e.iter() {
        for k in 0..3 {
            // axis = unit_k x edge
            let a: [f32; 3] = match k {
                0 => [0.0, -ei[2], ei[1]],
                1 => [ei[2], 0.0, -ei[0]],
                _ => [-ei[1], ei[0], 0.0],
            };
            let p0 = a[0] * v0[0] + a[1] * v0[1] + a[2] * v0[2];
            let p1 = a[0] * v1[0] + a[1] * v1[1] + a[2] * v1[2];
            let p2 = a[0] * v2[0] + a[1] * v2[1] + a[2] * v2[2];
            let r = h * (a[0].abs() + a[1].abs() + a[2].abs());
            let mn = p0.min(p1).min(p2);
            let mx = p0.max(p1).max(p2);
            if mn > r || mx < -r {
                return false;
            }
        }
    }
    // box face axes
    for k in 0..3 {
        let mn = v0[k].min(v1[k]).min(v2[k]);
        let mx = v0[k].max(v1[k]).max(v2[k]);
        if mn > h || mx < -h {
            return false;
        }
    }
    // triangle plane
    let nrm = [e[0][1] * e[1][2] - e[0][2] * e[1][1], e[0][2] * e[1][0] - e[0][0] * e[1][2], e[0][0] * e[1][1] - e[0][1] * e[1][0]];
    let d = nrm[0] * v0[0] + nrm[1] * v0[1] + nrm[2] * v0[2];
    let r = h * (nrm[0].abs() + nrm[1].abs() + nrm[2].abs());
    d.abs() <= r
}
