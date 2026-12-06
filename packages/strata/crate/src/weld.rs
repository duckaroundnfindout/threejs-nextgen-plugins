//! Vertex welding.
//!
//! Two levels of identity:
//! * a **render vertex** ("wedge") = unique (position, normal, uv, colour) tuple — what the GPU sees;
//! * a **position id** (pid) = unique position — what topology (adjacency, boundaries, collapses)
//!   is computed on. Render vertices that share a pid but differ in attributes form an
//!   attribute seam; the simplifier keeps seams consistent (see `simplify.rs`).

pub struct SourceMesh<'a> {
    pub positions: &'a [f32],
    pub normals: Option<&'a [f32]>,
    pub uvs: Option<&'a [f32]>,
    pub colors: Option<&'a [u8]>,
    pub indices: &'a [u32],
}

impl<'a> SourceMesh<'a> {
    pub fn vertex_count(&self) -> usize {
        self.positions.len() / 3
    }
}

pub struct Welded {
    /// render vertex -> source vertex (to fetch attributes later)
    pub src_of_vert: Vec<u32>,
    /// render vertex -> position id
    pub vert_pid: Vec<u32>,
    /// pid -> position
    pub pid_pos: Vec<[f32; 3]>,
    /// triangles as render vertex ids (degenerates and exact duplicates removed)
    pub tris: Vec<[u32; 3]>,
    pub removed_degenerate: u32,
    pub removed_duplicate: u32,
}

#[inline]
fn canon(f: f32) -> u32 {
    if f == 0.0 || f.is_nan() {
        0
    } else {
        f.to_bits()
    }
}

#[inline]
fn mix(h: u64, v: u32) -> u64 {
    (h ^ v as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(29)
}

struct Table {
    slots: Vec<u32>,
    mask: usize,
}
impl Table {
    fn new(n: usize) -> Self {
        let cap = (n.max(4) * 2).next_power_of_two();
        Table { slots: vec![u32::MAX; cap], mask: cap - 1 }
    }
}

pub fn weld(m: &SourceMesh) -> Welded {
    let n = m.vertex_count();
    let pos = m.positions;
    let key_len = 3 + if m.normals.is_some() { 3 } else { 0 } + if m.uvs.is_some() { 2 } else { 0 } + if m.colors.is_some() { 1 } else { 0 };
    let key = |i: usize, out: &mut [u32; 9]| {
        let mut k = 0;
        for c in 0..3 {
            out[k] = canon(pos[i * 3 + c]);
            k += 1;
        }
        if let Some(nr) = m.normals {
            for c in 0..3 {
                // quantise normals a little so float noise from exporters does not split vertices
                out[k] = canon((nr[i * 3 + c] * 32767.0).round());
                k += 1;
            }
        }
        if let Some(uv) = m.uvs {
            for c in 0..2 {
                out[k] = canon(uv[i * 2 + c]);
                k += 1;
            }
        }
        if let Some(col) = m.colors {
            out[k] = u32::from_le_bytes([col[i * 4], col[i * 4 + 1], col[i * 4 + 2], col[i * 4 + 3]]);
        }
    };
    let hash_of = |k: &[u32; 9], len: usize| -> u64 {
        let mut h = 0x243F_6A88_85A3_08D3u64;
        for &w in &k[..len] {
            h = mix(h, w);
        }
        h ^ (h >> 31)
    };

    // --- render vertices
    let mut vt = Table::new(n);
    let mut vert_of_src = vec![u32::MAX; n];
    let mut src_of_vert: Vec<u32> = Vec::with_capacity(n);
    let mut ka = [0u32; 9];
    let mut kb = [0u32; 9];
    // only weld vertices that are referenced
    let mut used = vec![false; n];
    for &i in m.indices {
        if (i as usize) < n {
            used[i as usize] = true;
        }
    }
    for i in 0..n {
        if !used[i] {
            continue;
        }
        key(i, &mut ka);
        let mut s = hash_of(&ka, key_len) as usize & vt.mask;
        loop {
            let e = vt.slots[s];
            if e == u32::MAX {
                vt.slots[s] = src_of_vert.len() as u32;
                vert_of_src[i] = src_of_vert.len() as u32;
                src_of_vert.push(i as u32);
                break;
            }
            key(src_of_vert[e as usize] as usize, &mut kb);
            if ka[..key_len] == kb[..key_len] {
                vert_of_src[i] = e;
                break;
            }
            s = (s + 1) & vt.mask;
        }
    }
    drop(vt);
    drop(used);

    // --- position ids
    let nv = src_of_vert.len();
    let mut pt = Table::new(nv);
    let mut vert_pid = vec![0u32; nv];
    let mut pid_pos: Vec<[f32; 3]> = Vec::with_capacity(nv);
    for v in 0..nv {
        let s0 = src_of_vert[v] as usize;
        let p = [pos[s0 * 3], pos[s0 * 3 + 1], pos[s0 * 3 + 2]];
        let p = [
            if p[0].is_finite() { p[0] } else { 0.0 },
            if p[1].is_finite() { p[1] } else { 0.0 },
            if p[2].is_finite() { p[2] } else { 0.0 },
        ];
        let k = [canon(p[0]), canon(p[1]), canon(p[2]), 0, 0, 0, 0, 0, 0];
        let mut s = hash_of(&k, 3) as usize & pt.mask;
        loop {
            let e = pt.slots[s];
            if e == u32::MAX {
                pt.slots[s] = pid_pos.len() as u32;
                vert_pid[v] = pid_pos.len() as u32;
                pid_pos.push(p);
                break;
            }
            let q = pid_pos[e as usize];
            if canon(q[0]) == k[0] && canon(q[1]) == k[1] && canon(q[2]) == k[2] {
                vert_pid[v] = e;
                break;
            }
            s = (s + 1) & pt.mask;
        }
    }
    drop(pt);

    // --- triangles
    let mut tris: Vec<[u32; 3]> = Vec::with_capacity(m.indices.len() / 3);
    let mut removed_degenerate = 0;
    for t in m.indices.chunks_exact(3) {
        if t.iter().any(|&i| i as usize >= n) {
            removed_degenerate += 1;
            continue;
        }
        let v = [vert_of_src[t[0] as usize], vert_of_src[t[1] as usize], vert_of_src[t[2] as usize]];
        let p = [vert_pid[v[0] as usize], vert_pid[v[1] as usize], vert_pid[v[2] as usize]];
        if p[0] == p[1] || p[1] == p[2] || p[0] == p[2] {
            removed_degenerate += 1;
            continue;
        }
        tris.push(v);
    }

    // --- exact duplicate triangles (same pid triple, same winding): keep the first
    let mut removed_duplicate = 0;
    {
        let mut tt = Table::new(tris.len());
        let canon_tri = |t: &[u32; 3]| -> [u32; 3] {
            let p = [vert_pid[t[0] as usize], vert_pid[t[1] as usize], vert_pid[t[2] as usize]];
            // rotate so the smallest pid is first (keeps winding)
            if p[0] < p[1] && p[0] < p[2] {
                p
            } else if p[1] < p[2] {
                [p[1], p[2], p[0]]
            } else {
                [p[2], p[0], p[1]]
            }
        };
        let mut keep = vec![true; tris.len()];
        for i in 0..tris.len() {
            let c = canon_tri(&tris[i]);
            let k = [c[0], c[1], c[2], 0, 0, 0, 0, 0, 0];
            let mut s = hash_of(&k, 3) as usize & tt.mask;
            loop {
                let e = tt.slots[s];
                if e == u32::MAX {
                    tt.slots[s] = i as u32;
                    break;
                }
                if canon_tri(&tris[e as usize]) == c {
                    keep[i] = false;
                    removed_duplicate += 1;
                    break;
                }
                s = (s + 1) & tt.mask;
            }
        }
        if removed_duplicate > 0 {
            let mut j = 0;
            for i in 0..tris.len() {
                if keep[i] {
                    tris[j] = tris[i];
                    j += 1;
                }
            }
            tris.truncate(j);
        }
    }

    Welded { src_of_vert, vert_pid, pid_pos, tris, removed_degenerate, removed_duplicate }
}
