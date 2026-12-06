//! nextgen-lumina: scene voxeliser for Lumina's world-space representation.
//!
//! Raw WebAssembly module (no wasm-bindgen). JS talks to it through exported `extern "C"`
//! functions and views into linear memory. It runs inside a Web Worker.
//!
//! What it computes, per requested axis-aligned region of a clipmap cascade:
//!   * a *truncated, unsigned, exact* distance field: for every voxel centre, the Euclidean
//!     distance to the nearest scene triangle, clamped to `trunc` voxels and quantised to u8;
//!   * the nearest surface's material: linear albedo (rgb8) + a code byte
//!       0        no surface in range, or the voxel centre lies *behind* a closed surface
//!                (inside a wall). Lumina uses this to kill light leaking through thick walls.
//!       1        diffuse surface, rgb = albedo
//!       2..255   emissive surface, rgb = normalised emission colour, code = log2 intensity
//!
//! Algorithm: triangles are bucketed in a uniform grid. For a region we gather the triangles
//! whose (bbox + trunc) overlaps it, then splat each triangle into the voxels of its expanded
//! bbox, iterating only the slab where the *plane* distance is < trunc (inner loop along the
//! normal's dominant axis, so cost ~ area x 2*trunc instead of bbox volume). Each voxel keeps
//! the min exact point-triangle distance (Ericson, RTCD 5.1.5) and the triangle id.

use std::f32;

#[no_mangle]
pub extern "C" fn alloc(size: usize) -> *mut u8 {
    let mut v = Vec::<u8>::with_capacity(size.max(1));
    let p = v.as_mut_ptr();
    core::mem::forget(v);
    p
}

#[no_mangle]
pub unsafe extern "C" fn dealloc(ptr: *mut u8, size: usize) {
    drop(Vec::from_raw_parts(ptr, 0, size.max(1)));
}

#[derive(Clone, Copy, Default)]
struct Tri {
    a: [f32; 3],
    b: [f32; 3],
    c: [f32; 3],
    n: [f32; 3],
    bmin: [f32; 3],
    bmax: [f32; 3],
    mat: u32,
}

#[derive(Clone, Copy, Default)]
struct Mat {
    albedo: [f32; 3],
    emissive: [f32; 3],
    double_sided: bool,
    /// Emissive group (0 = static). Lumina scales group k's emission by a runtime uniform.
    group: u8,
    /// Approximate thickness of the emitting object (metres). Thin emitters (neon tubes)
    /// get their voxel emission scaled down so a 2 cm tube does not glow like a 1-voxel bar.
    thickness: f32,
}

struct Grid {
    min: [f32; 3],
    inv_cell: f32,
    dims: [i32; 3],
    start: Vec<u32>,
    items: Vec<u32>,
}

struct State {
    tris: Vec<Tri>,
    mats: Vec<Mat>,
    grid: Grid,
    stamp: Vec<u32>,
    stamp_id: u32,
    // staging
    in_pos: Vec<f32>,
    in_tri_mat: Vec<u32>,
    in_mats: Vec<f32>,
    // scratch
    dist2: Vec<f32>,
    nearest: Vec<i32>,
    cand: Vec<u32>,
    out: Vec<u8>,
}

static mut STATE: Option<State> = None;

#[allow(static_mut_refs)]
fn st() -> &'static mut State {
    unsafe {
        if STATE.is_none() {
            STATE = Some(State {
                tris: Vec::new(),
                mats: Vec::new(),
                grid: Grid { min: [0.0; 3], inv_cell: 1.0, dims: [0; 3], start: Vec::new(), items: Vec::new() },
                stamp: Vec::new(),
                stamp_id: 0,
                in_pos: Vec::new(),
                in_tri_mat: Vec::new(),
                in_mats: Vec::new(),
                dist2: Vec::new(),
                nearest: Vec::new(),
                cand: Vec::new(),
                out: Vec::new(),
            });
        }
        STATE.as_mut().unwrap()
    }
}

#[inline(always)]
fn sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
#[inline(always)]
fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
#[inline(always)]
fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
#[inline(always)]
fn madd(a: [f32; 3], b: [f32; 3], s: f32) -> [f32; 3] {
    [a[0] + b[0] * s, a[1] + b[1] * s, a[2] + b[2] * s]
}

/// Closest point on triangle abc to p (Ericson, Real-Time Collision Detection 5.1.5).
#[inline(always)]
fn closest_pt_tri(p: [f32; 3], a: [f32; 3], b: [f32; 3], c: [f32; 3]) -> [f32; 3] {
    let ab = sub(b, a);
    let ac = sub(c, a);
    let ap = sub(p, a);
    let d1 = dot(ab, ap);
    let d2 = dot(ac, ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return a;
    }
    let bp = sub(p, b);
    let d3 = dot(ab, bp);
    let d4 = dot(ac, bp);
    if d3 >= 0.0 && d4 <= d3 {
        return b;
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        return madd(a, ab, v);
    }
    let cp = sub(p, c);
    let d5 = dot(ab, cp);
    let d6 = dot(ac, cp);
    if d6 >= 0.0 && d5 <= d6 {
        return c;
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        return madd(a, ac, w);
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return madd(b, sub(c, b), w);
    }
    let denom = 1.0 / (va + vb + vc);
    let v = vb * denom;
    let w = vc * denom;
    [a[0] + ab[0] * v + ac[0] * w, a[1] + ab[1] * v + ac[1] * w, a[2] + ab[2] * v + ac[2] * w]
}

// ------------------------------------------------------------------------------------------
// Scene upload
// ------------------------------------------------------------------------------------------

/// Reserve staging space: `ntri` triangles (9 f32 each), their material ids (u32), and
/// `nmat` materials (8 f32 each: albedo rgb, emissive rgb, flags, thickness).
/// Returns nothing; query pointers with `scene_pos_ptr` etc.
#[no_mangle]
pub extern "C" fn scene_reserve(ntri: u32, nmat: u32) {
    let s = st();
    s.in_pos.clear();
    s.in_pos.resize(ntri as usize * 9, 0.0);
    s.in_tri_mat.clear();
    s.in_tri_mat.resize(ntri as usize, 0);
    s.in_mats.clear();
    s.in_mats.resize(nmat as usize * 8, 0.0);
}
#[no_mangle]
pub extern "C" fn scene_pos_ptr() -> *mut f32 {
    st().in_pos.as_mut_ptr()
}
#[no_mangle]
pub extern "C" fn scene_tri_mat_ptr() -> *mut u32 {
    st().in_tri_mat.as_mut_ptr()
}
#[no_mangle]
pub extern "C" fn scene_mats_ptr() -> *mut f32 {
    st().in_mats.as_mut_ptr()
}

/// Build triangles + acceleration grid from the staged arrays. Returns triangle count kept.
#[no_mangle]
pub extern "C" fn scene_commit() -> u32 {
    let s = st();
    let ntri = s.in_tri_mat.len();
    s.mats.clear();
    for m in s.in_mats.chunks_exact(8) {
        s.mats.push(Mat {
            albedo: [m[0], m[1], m[2]],
            emissive: [m[3], m[4], m[5]],
            double_sided: (m[6] as u32) & 1 != 0,
            group: (((m[6] as u32) >> 1) & 15) as u8,
            thickness: m[7],
        });
    }
    if s.mats.is_empty() {
        s.mats.push(Mat::default());
    }
    let nm = s.mats.len() as u32;
    s.tris.clear();
    s.tris.reserve(ntri);
    let mut smin = [f32::MAX; 3];
    let mut smax = [f32::MIN; 3];
    for i in 0..ntri {
        let p = &s.in_pos[i * 9..i * 9 + 9];
        let a = [p[0], p[1], p[2]];
        let b = [p[3], p[4], p[5]];
        let c = [p[6], p[7], p[8]];
        let n = cross(sub(b, a), sub(c, a));
        let len = dot(n, n).sqrt();
        if !(len > 1e-12) {
            continue; // degenerate
        }
        let n = [n[0] / len, n[1] / len, n[2] / len];
        let mut bmin = a;
        let mut bmax = a;
        for v in [b, c] {
            for k in 0..3 {
                bmin[k] = bmin[k].min(v[k]);
                bmax[k] = bmax[k].max(v[k]);
            }
        }
        for k in 0..3 {
            smin[k] = smin[k].min(bmin[k]);
            smax[k] = smax[k].max(bmax[k]);
        }
        let mat = s.in_tri_mat[i].min(nm - 1);
        s.tris.push(Tri { a, b, c, n, bmin, bmax, mat });
    }
    // uniform grid over the scene bounds
    let g = &mut s.grid;
    if s.tris.is_empty() {
        g.dims = [0; 3];
        g.start.clear();
        g.items.clear();
        return 0;
    }
    let ext = [smax[0] - smin[0], smax[1] - smin[1], smax[2] - smin[2]];
    let maxe = ext[0].max(ext[1]).max(ext[2]).max(1e-3);
    // aim for ~48 cells on the longest axis, but never smaller than 0.5 m
    let cell = (maxe / 48.0).max(0.5);
    g.min = smin;
    g.inv_cell = 1.0 / cell;
    for k in 0..3 {
        g.dims[k] = ((ext[k] / cell).floor() as i32 + 1).max(1);
    }
    let ncell = (g.dims[0] * g.dims[1] * g.dims[2]) as usize;
    let mut counts = vec![0u32; ncell + 1];
    let cell_range = |t: &Tri, g: &Grid| -> ([i32; 3], [i32; 3]) {
        let mut lo = [0; 3];
        let mut hi = [0; 3];
        for k in 0..3 {
            lo[k] = (((t.bmin[k] - g.min[k]) * g.inv_cell).floor() as i32).clamp(0, g.dims[k] - 1);
            hi[k] = (((t.bmax[k] - g.min[k]) * g.inv_cell).floor() as i32).clamp(0, g.dims[k] - 1);
        }
        (lo, hi)
    };
    for t in &s.tris {
        let (lo, hi) = cell_range(t, g);
        for z in lo[2]..=hi[2] {
            for y in lo[1]..=hi[1] {
                for x in lo[0]..=hi[0] {
                    counts[((z * g.dims[1] + y) * g.dims[0] + x) as usize] += 1;
                }
            }
        }
    }
    let mut start = vec![0u32; ncell + 1];
    let mut acc = 0u32;
    for i in 0..ncell {
        start[i] = acc;
        acc += counts[i];
    }
    start[ncell] = acc;
    let mut fill = start.clone();
    let mut items = vec![0u32; acc as usize];
    for (ti, t) in s.tris.iter().enumerate() {
        let (lo, hi) = cell_range(t, g);
        for z in lo[2]..=hi[2] {
            for y in lo[1]..=hi[1] {
                for x in lo[0]..=hi[0] {
                    let ci = ((z * g.dims[1] + y) * g.dims[0] + x) as usize;
                    items[fill[ci] as usize] = ti as u32;
                    fill[ci] += 1;
                }
            }
        }
    }
    g.start = start;
    g.items = items;
    s.stamp.clear();
    s.stamp.resize(s.tris.len(), 0);
    s.stamp_id = 0;
    s.tris.len() as u32
}

// ------------------------------------------------------------------------------------------
// Region build
// ------------------------------------------------------------------------------------------

/// Voxelise region [o, o+size) (absolute voxel indices; voxel i spans [i*voxel, (i+1)*voxel))
/// with truncation `trunc` (in voxels). Output layout (x fastest, then y, then z):
///   [n bytes DF (d / (trunc*voxel) * 255)] [4n bytes surface rgba8] [n bytes emissive group]
/// Returns a pointer to the output (valid until the next call).
#[no_mangle]
pub extern "C" fn build_region(voxel: f32, ox: i32, oy: i32, oz: i32, sx: i32, sy: i32, sz: i32, trunc: f32) -> *const u8 {
    let s = st();
    let n = (sx.max(0) * sy.max(0) * sz.max(0)) as usize;
    s.out.clear();
    s.out.resize(n * 6, 0);
    if n == 0 {
        return s.out.as_ptr();
    }
    let tw = trunc * voxel; // truncation, world units
    let tw2 = tw * tw;
    s.dist2.clear();
    s.dist2.resize(n, tw2);
    s.nearest.clear();
    s.nearest.resize(n, -1);

    let o = [ox, oy, oz];
    let sz3 = [sx, sy, sz];
    let rmin = [ox as f32 * voxel - tw, oy as f32 * voxel - tw, oz as f32 * voxel - tw];
    let rmax = [
        (ox + sx) as f32 * voxel + tw,
        (oy + sy) as f32 * voxel + tw,
        (oz + sz) as f32 * voxel + tw,
    ];

    // gather candidate triangles from grid
    s.cand.clear();
    let g = &s.grid;
    if g.dims[0] > 0 {
        s.stamp_id = s.stamp_id.wrapping_add(1);
        if s.stamp_id == 0 {
            s.stamp.iter_mut().for_each(|v| *v = 0);
            s.stamp_id = 1;
        }
        let mut lo = [0; 3];
        let mut hi = [0; 3];
        let mut empty = false;
        for k in 0..3 {
            let l = ((rmin[k] - g.min[k]) * g.inv_cell).floor() as i32;
            let h = ((rmax[k] - g.min[k]) * g.inv_cell).floor() as i32;
            if h < 0 || l >= g.dims[k] {
                empty = true;
            }
            lo[k] = l.clamp(0, g.dims[k] - 1);
            hi[k] = h.clamp(0, g.dims[k] - 1);
        }
        if !empty {
            for z in lo[2]..=hi[2] {
                for y in lo[1]..=hi[1] {
                    for x in lo[0]..=hi[0] {
                        let ci = ((z * g.dims[1] + y) * g.dims[0] + x) as usize;
                        for &ti in &g.items[g.start[ci] as usize..g.start[ci + 1] as usize] {
                            if s.stamp[ti as usize] != s.stamp_id {
                                s.stamp[ti as usize] = s.stamp_id;
                                let t = &s.tris[ti as usize];
                                if t.bmax[0] >= rmin[0] && t.bmin[0] <= rmax[0]
                                    && t.bmax[1] >= rmin[1] && t.bmin[1] <= rmax[1]
                                    && t.bmax[2] >= rmin[2] && t.bmin[2] <= rmax[2]
                                {
                                    s.cand.push(ti);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    let inv_v = 1.0 / voxel;
    let stride = [1usize, sx as usize, (sx * sy) as usize];
    for &ti in &s.cand {
        let t = s.tris[ti as usize];
        // voxel index range (region-local) of the triangle bbox expanded by trunc
        let mut lo = [0i32; 3];
        let mut hi = [0i32; 3];
        let mut skip = false;
        for k in 0..3 {
            let l = (((t.bmin[k] - tw) * inv_v - 0.5).ceil() as i32) - o[k];
            let h = (((t.bmax[k] + tw) * inv_v - 0.5).floor() as i32) - o[k];
            lo[k] = l.max(0);
            hi[k] = h.min(sz3[k] - 1);
            if lo[k] > hi[k] {
                skip = true;
            }
        }
        if skip {
            continue;
        }
        // dominant axis of the normal -> inner loop
        let an = [t.n[0].abs(), t.n[1].abs(), t.n[2].abs()];
        let k = if an[0] >= an[1] && an[0] >= an[2] { 0 } else if an[1] >= an[2] { 1 } else { 2 };
        let u = (k + 1) % 3;
        let w = (k + 2) % 3;
        let nd = dot(t.n, t.a);
        let nk = t.n[k];
        for iw in lo[w]..=hi[w] {
            let cw = (o[w] + iw) as f32 * voxel + 0.5 * voxel;
            for iu in lo[u]..=hi[u] {
                let cu = (o[u] + iu) as f32 * voxel + 0.5 * voxel;
                // plane: n.c - nd in [-tw, tw] -> interval on axis k
                let rest = nd - t.n[u] * cu - t.n[w] * cw;
                let mut c0 = (rest - tw) / nk;
                let mut c1 = (rest + tw) / nk;
                if c0 > c1 {
                    core::mem::swap(&mut c0, &mut c1);
                }
                let k0 = ((c0 * inv_v - 0.5).ceil() as i32 - o[k]).max(lo[k]);
                let k1 = ((c1 * inv_v - 0.5).floor() as i32 - o[k]).min(hi[k]);
                if k0 > k1 {
                    continue;
                }
                let mut idx3 = [0usize; 3];
                idx3[u] = iu as usize;
                idx3[w] = iw as usize;
                let mut p = [0.0f32; 3];
                p[u] = cu;
                p[w] = cw;
                let base = idx3[u] * stride[u] + idx3[w] * stride[w];
                for ik in k0..=k1 {
                    p[k] = (o[k] + ik) as f32 * voxel + 0.5 * voxel;
                    let vi = base + ik as usize * stride[k];
                    let best = s.dist2[vi];
                    // cheap plane-distance reject
                    let pd = dot(t.n, p) - nd;
                    if pd * pd >= best {
                        continue;
                    }
                    let cp = closest_pt_tri(p, t.a, t.b, t.c);
                    let d = sub(p, cp);
                    let d2 = dot(d, d);
                    if d2 < best {
                        s.dist2[vi] = d2;
                        s.nearest[vi] = ti as i32;
                    }
                }
            }
        }
    }

    // encode
    let (df, rest) = s.out.split_at_mut(n);
    let (surf, groups) = rest.split_at_mut(n * 4);
    let inv_tw = 1.0 / tw;
    for z in 0..sz {
        for y in 0..sy {
            for x in 0..sx {
                let vi = (z as usize * sy as usize + y as usize) * sx as usize + x as usize;
                let d = s.dist2[vi].sqrt();
                df[vi] = ((d * inv_tw).min(1.0) * 255.0 + 0.5) as u8;
                let ti = s.nearest[vi];
                if ti < 0 {
                    continue;
                }
                let t = &s.tris[ti as usize];
                let m = &s.mats[t.mat as usize];
                let p = [
                    (ox + x) as f32 * voxel + 0.5 * voxel,
                    (oy + y) as f32 * voxel + 0.5 * voxel,
                    (oz + z) as f32 * voxel + 0.5 * voxel,
                ];
                if !m.double_sided && d > 0.05 * voxel {
                    let cp = closest_pt_tri(p, t.a, t.b, t.c);
                    if dot(sub(p, cp), t.n) < 0.0 {
                        continue; // behind a closed surface: inside geometry
                    }
                }
                let o4 = vi * 4;
                let emax = m.emissive[0].max(m.emissive[1]).max(m.emissive[2]);
                if emax > 1e-4 {
                    // thin emitters: scale emission by thickness / apparent (voxel) thickness
                    let scale = (m.thickness / (1.5 * voxel)).clamp(0.02, 1.0);
                    let e = emax * scale;
                    // log2 code: [2^-6, 2^8] -> [2, 255]
                    let code = (((e.log2() + 6.0) / 14.0).clamp(0.0, 1.0) * 253.0 + 0.5) as u32;
                    let decoded = ((code as f32 / 253.0) * 14.0 - 6.0).exp2();
                    let sc = scale / decoded;
                    for c in 0..3 {
                        surf[o4 + c] = ((m.emissive[c] * sc).clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                    }
                    surf[o4 + 3] = (2 + code).min(255) as u8;
                    groups[vi] = m.group;
                } else {
                    for c in 0..3 {
                        surf[o4 + c] = (m.albedo[c].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                    }
                    surf[o4 + 3] = 1;
                }
            }
        }
    }
    s.out.as_ptr()
}

/// Number of triangles considered by the last build (for stats).
#[no_mangle]
pub extern "C" fn last_candidates() -> u32 {
    st().cand.len() as u32
}
