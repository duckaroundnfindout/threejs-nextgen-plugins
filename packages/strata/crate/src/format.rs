//! `.strata` blob format (little endian, every section 16-byte aligned). See README for the table.
//!
//! ```text
//! [0   .. 256)   header: 64 x u32 (words listed below)
//! [selection]    clusters SoA, groups SoA, BVH nodes        <- all the runtime needs (small)
//! [geometry]     positions snorm16x4, normals snorm8x4, uvs f32x2?, colors unorm8x4?, indices u32
//! ```
//! The selection part comes first so a runtime can copy just `[0, sel_end)` into its memory
//! while the (large) geometry part is uploaded to the GPU straight from the blob.

use crate::dag::{Built, BuildStats, Node};

pub const MAGIC: u32 = 0x4152_5453; // "STRA"
pub const VERSION: u32 = 1;
pub const HEADER_BYTES: usize = 256;

pub mod w {
    pub const MAGIC: usize = 0;
    pub const VERSION: usize = 1;
    pub const FLAGS: usize = 2;
    pub const VERTEX_COUNT: usize = 3;
    pub const INDEX_COUNT: usize = 4;
    pub const CLUSTER_COUNT: usize = 5;
    pub const GROUP_COUNT: usize = 6;
    pub const NODE_COUNT: usize = 7;
    pub const ROOT: usize = 8;
    pub const SOURCE_TRIS: usize = 9;
    pub const MAX_LEVEL: usize = 10;
    pub const ROUNDS: usize = 11;
    pub const QUANT: usize = 12; // 4 x f32
    pub const BOUNDS: usize = 16; // 4 x f32
    pub const WELDED_TRIS: usize = 20;
    pub const ROOT_TRIS: usize = 21;
    pub const DAG_TRIS: usize = 22;
    pub const FAILED_GROUPS: usize = 23;
    pub const SEL_END: usize = 24;
    pub const OFF_CLUSTERS: usize = 32;
    pub const OFF_GROUPS: usize = 33;
    pub const OFF_NODES: usize = 34;
    pub const OFF_POSITIONS: usize = 35;
    pub const OFF_NORMALS: usize = 36;
    pub const OFF_UVS: usize = 37;
    pub const OFF_COLORS: usize = 38;
    pub const OFF_INDICES: usize = 39;
    pub const TOTAL: usize = 40;
}
pub const FLAG_UVS: u32 = 2;
pub const FLAG_COLORS: u32 = 4;

#[inline]
pub fn pad4(n: usize) -> usize {
    (n + 3) & !3
}

struct W {
    buf: Vec<u8>,
}
impl W {
    fn align(&mut self) {
        while self.buf.len() % 16 != 0 {
            self.buf.push(0);
        }
    }
    fn f32s(&mut self, it: impl Iterator<Item = f32>, n: usize) {
        let mut k = 0;
        for v in it {
            self.buf.extend_from_slice(&v.to_le_bytes());
            k += 1;
        }
        for _ in k..pad4(n) {
            self.buf.extend_from_slice(&0f32.to_le_bytes());
        }
    }
    fn u32s(&mut self, it: impl Iterator<Item = u32>, n: usize) {
        let mut k = 0;
        for v in it {
            self.buf.extend_from_slice(&v.to_le_bytes());
            k += 1;
        }
        for _ in k..pad4(n) {
            self.buf.extend_from_slice(&0u32.to_le_bytes());
        }
    }
}

pub fn serialize(b: &Built) -> Vec<u8> {
    let nc = b.c_bounds.len();
    let ng = b.g_err.len();
    let nv = b.vertex_count as usize;
    let mut est = HEADER_BYTES + nc * 48 + ng * 32 + b.nodes.len() * 96 + nv * 24 + b.indices.len() * 4 + 256;
    if b.uvs.is_none() {
        est -= nv * 8;
    }
    let mut wr = W { buf: Vec::with_capacity(est) };
    wr.buf.resize(HEADER_BYTES, 0);
    let mut hdr = [0u32; 64];
    hdr[w::MAGIC] = MAGIC;
    hdr[w::VERSION] = VERSION;
    hdr[w::FLAGS] = 1 | if b.uvs.is_some() { FLAG_UVS } else { 0 } | if b.colors.is_some() { FLAG_COLORS } else { 0 };
    hdr[w::VERTEX_COUNT] = b.vertex_count;
    hdr[w::INDEX_COUNT] = b.indices.len() as u32;
    hdr[w::CLUSTER_COUNT] = nc as u32;
    hdr[w::GROUP_COUNT] = ng as u32;
    hdr[w::NODE_COUNT] = b.nodes.len() as u32;
    hdr[w::ROOT] = b.root;
    hdr[w::SOURCE_TRIS] = b.stats.source_triangles;
    hdr[w::MAX_LEVEL] = b.stats.max_level;
    hdr[w::ROUNDS] = b.stats.rounds;
    for k in 0..4 {
        hdr[w::QUANT + k] = b.quant[k].to_bits();
        hdr[w::BOUNDS + k] = b.bounds[k].to_bits();
    }
    hdr[w::WELDED_TRIS] = b.stats.welded_triangles;
    hdr[w::ROOT_TRIS] = b.stats.root_triangles;
    hdr[w::DAG_TRIS] = b.stats.dag_triangles;
    hdr[w::FAILED_GROUPS] = b.stats.failed_groups;

    // clusters SoA
    hdr[w::OFF_CLUSTERS] = wr.buf.len() as u32;
    for k in 0..4 {
        wr.f32s(b.c_bounds.iter().map(|s| s[k]), nc);
    }
    for k in 0..4 {
        wr.f32s(b.c_cone.iter().map(|s| s[k]), nc);
    }
    wr.u32s(b.c_self.iter().copied(), nc);
    wr.u32s(b.c_istart.iter().copied(), nc);
    wr.u32s(b.c_icount.iter().copied(), nc);
    wr.u32s(b.c_level.iter().copied(), nc);
    wr.align();
    // groups SoA
    hdr[w::OFF_GROUPS] = wr.buf.len() as u32;
    for k in 0..4 {
        wr.f32s(b.g_sphere.iter().map(|s| s[k]), ng);
    }
    wr.f32s(b.g_err.iter().copied(), ng);
    wr.u32s(b.g_mstart.iter().copied(), ng);
    wr.u32s(b.g_mcount.iter().copied(), ng);
    wr.u32s(b.g_round.iter().copied(), ng);
    wr.align();
    // nodes
    hdr[w::OFF_NODES] = wr.buf.len() as u32;
    for n in &b.nodes {
        for a in [&n.cx, &n.cy, &n.cz, &n.r, &n.err] {
            for v in a {
                wr.buf.extend_from_slice(&v.to_le_bytes());
            }
        }
        for v in &n.child {
            wr.buf.extend_from_slice(&v.to_le_bytes());
        }
    }
    wr.align();
    hdr[w::SEL_END] = wr.buf.len() as u32;
    // geometry
    hdr[w::OFF_POSITIONS] = wr.buf.len() as u32;
    for p in &b.positions {
        for v in p {
            wr.buf.extend_from_slice(&v.to_le_bytes());
        }
    }
    wr.align();
    hdr[w::OFF_NORMALS] = wr.buf.len() as u32;
    for n in &b.normals {
        for v in n {
            wr.buf.push(*v as u8);
        }
    }
    wr.align();
    if let Some(uvs) = &b.uvs {
        hdr[w::OFF_UVS] = wr.buf.len() as u32;
        for t in uvs {
            wr.buf.extend_from_slice(&t[0].to_le_bytes());
            wr.buf.extend_from_slice(&t[1].to_le_bytes());
        }
        wr.align();
    }
    if let Some(cols) = &b.colors {
        hdr[w::OFF_COLORS] = wr.buf.len() as u32;
        for c in cols {
            wr.buf.extend_from_slice(c);
        }
        wr.align();
    }
    hdr[w::OFF_INDICES] = wr.buf.len() as u32;
    for i in &b.indices {
        wr.buf.extend_from_slice(&i.to_le_bytes());
    }
    wr.align();
    hdr[w::TOTAL] = wr.buf.len() as u32;
    for (i, v) in hdr.iter().enumerate() {
        wr.buf[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
    }
    wr.buf
}

pub struct Reader<'a> {
    pub bytes: &'a [u8],
    pub hdr: [u32; 64],
}

impl<'a> Reader<'a> {
    pub fn new(bytes: &'a [u8]) -> Option<Self> {
        if bytes.len() < HEADER_BYTES {
            return None;
        }
        let mut hdr = [0u32; 64];
        for i in 0..64 {
            hdr[i] = u32::from_le_bytes([bytes[i * 4], bytes[i * 4 + 1], bytes[i * 4 + 2], bytes[i * 4 + 3]]);
        }
        if hdr[w::MAGIC] != MAGIC || hdr[w::VERSION] != VERSION || (hdr[w::SEL_END] as usize) > bytes.len() {
            return None;
        }
        Some(Reader { bytes, hdr })
    }
    pub fn f32_at(&self, off: usize) -> f32 {
        f32::from_le_bytes([self.bytes[off], self.bytes[off + 1], self.bytes[off + 2], self.bytes[off + 3]])
    }
    pub fn u32_at(&self, off: usize) -> u32 {
        u32::from_le_bytes([self.bytes[off], self.bytes[off + 1], self.bytes[off + 2], self.bytes[off + 3]])
    }
    /// `idx`-th SoA array (each padded to a multiple of 4 elements) starting at `base`.
    pub fn f32_array(&self, base: usize, idx: usize, n: usize) -> Vec<f32> {
        let s = base + idx * pad4(n) * 4;
        let mut v = Vec::with_capacity(pad4(n) + 4);
        for i in 0..n {
            v.push(self.f32_at(s + i * 4));
        }
        v.resize(pad4(n) + 4, 0.0);
        v
    }
    pub fn u32_array(&self, base: usize, idx: usize, n: usize) -> Vec<u32> {
        let s = base + idx * pad4(n) * 4;
        let mut v = Vec::with_capacity(pad4(n) + 4);
        for i in 0..n {
            v.push(self.u32_at(s + i * 4));
        }
        v.resize(pad4(n) + 4, 0);
        v
    }
    pub fn nodes(&self) -> Vec<Node> {
        let n = self.hdr[w::NODE_COUNT] as usize;
        let base = self.hdr[w::OFF_NODES] as usize;
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            let o = base + i * 96;
            let mut nd = Node::default();
            for k in 0..4 {
                nd.cx[k] = self.f32_at(o + k * 4);
                nd.cy[k] = self.f32_at(o + 16 + k * 4);
                nd.cz[k] = self.f32_at(o + 32 + k * 4);
                nd.r[k] = self.f32_at(o + 48 + k * 4);
                nd.err[k] = self.f32_at(o + 64 + k * 4);
                nd.child[k] = self.u32_at(o + 80 + k * 4) as i32;
            }
            out.push(nd);
        }
        out
    }
    pub fn stats(&self) -> BuildStats {
        BuildStats {
            source_triangles: self.hdr[w::SOURCE_TRIS],
            welded_triangles: self.hdr[w::WELDED_TRIS],
            dag_triangles: self.hdr[w::DAG_TRIS],
            root_triangles: self.hdr[w::ROOT_TRIS],
            clusters: self.hdr[w::CLUSTER_COUNT],
            groups: self.hdr[w::GROUP_COUNT],
            rounds: self.hdr[w::ROUNDS],
            max_level: self.hdr[w::MAX_LEVEL],
            vertices: self.hdr[w::VERTEX_COUNT],
            failed_groups: self.hdr[w::FAILED_GROUPS],
        }
    }
}
