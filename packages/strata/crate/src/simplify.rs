//! Group simplifier: vertex-restricted quadric edge collapse with locked boundaries.
//!
//! * **Vertex-restricted**: a collapse u->w moves u onto the *existing* vertex w. No new vertices
//!   are ever created, so every LOD level indexes the one shared vertex buffer and all vertex
//!   attributes (normals, uvs, colours) are carried through for free.
//! * **Locked boundaries**: vertices shared with another group (passed in `locked`) never move,
//!   so the boundary edges between groups are bit-identical at every LOD -> no cracks.
//! * **Open borders** of the mesh (edges used by one triangle, not shared with another group)
//!   may only collapse along the border, onto another border vertex.
//! * **Non-manifold** vertices (edges with >2 triangles, bow-ties) are locked.
//! * **Attribute seams**: topology is computed on position ids; a collapse is only allowed if
//!   every attribute wedge of u maps to exactly one wedge of w through the triangles on edge
//!   (u,w). For a non-seam vertex that means "both sides agree"; for a seam vertex it means "only
//!   along the seam" — the seam line simplifies like a border and never tears.
//! * **Link condition** + **normal flip** tests prevent topology changes and fold-overs.
//!
//! Collapses are applied greedily in global cost order from a priority queue (lazy deletion
//! with per-vertex version stamps) over dynamic vertex->triangle lists; every candidate is
//! re-validated against the current topology right before it is applied.
//!
//! The returned error is *measured*, not estimated: for every removed vertex we take its
//! distance to the final triangles around the vertex it was merged into (a one-sided
//! Hausdorff sample of input surface -> output surface).

use crate::math::{d, point_tri_dist2, D3};

#[derive(Clone, Copy, Default)]
struct Quadric {
    a00: f64,
    a01: f64,
    a02: f64,
    a11: f64,
    a12: f64,
    a22: f64,
    b0: f64,
    b1: f64,
    b2: f64,
    c: f64,
}

impl Quadric {
    fn plane(n: D3, dd: f64, w: f64) -> Self {
        Quadric {
            a00: w * n[0] * n[0],
            a01: w * n[0] * n[1],
            a02: w * n[0] * n[2],
            a11: w * n[1] * n[1],
            a12: w * n[1] * n[2],
            a22: w * n[2] * n[2],
            b0: w * n[0] * dd,
            b1: w * n[1] * dd,
            b2: w * n[2] * dd,
            c: w * dd * dd,
        }
    }
    fn add(&mut self, o: &Quadric) {
        self.a00 += o.a00;
        self.a01 += o.a01;
        self.a02 += o.a02;
        self.a11 += o.a11;
        self.a12 += o.a12;
        self.a22 += o.a22;
        self.b0 += o.b0;
        self.b1 += o.b1;
        self.b2 += o.b2;
        self.c += o.c;
    }
    fn eval2(&self, o: &Quadric, p: D3) -> f64 {
        let (x, y, z) = (p[0], p[1], p[2]);
        let a00 = self.a00 + o.a00;
        let a01 = self.a01 + o.a01;
        let a02 = self.a02 + o.a02;
        let a11 = self.a11 + o.a11;
        let a12 = self.a12 + o.a12;
        let a22 = self.a22 + o.a22;
        let b0 = self.b0 + o.b0;
        let b1 = self.b1 + o.b1;
        let b2 = self.b2 + o.b2;
        let c = self.c + o.c;
        let r = a00 * x * x + 2.0 * a01 * x * y + 2.0 * a02 * x * z + a11 * y * y + 2.0 * a12 * y * z + a22 * z * z
            + 2.0 * (b0 * x + b1 * y + b2 * z)
            + c;
        r.max(0.0)
    }
}

const KIND_INTERIOR: u8 = 0;
const KIND_BORDER: u8 = 1;
const KIND_LOCKED: u8 = 2;
const NONE: u32 = u32::MAX;

pub struct GroupResult {
    pub tris: Vec<[u32; 3]>,
    pub error: f32,
}

#[derive(Clone, Copy)]
struct Cand {
    cost: f64,
    u: u32,
    w: u32,
    ver: u32,
}
impl PartialEq for Cand {
    fn eq(&self, o: &Self) -> bool {
        self.cost == o.cost && self.u == o.u
    }
}
impl Eq for Cand {}
impl PartialOrd for Cand {
    fn partial_cmp(&self, o: &Self) -> Option<core::cmp::Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for Cand {
    // BinaryHeap is a max-heap: invert so the cheapest collapse pops first
    fn cmp(&self, o: &Self) -> core::cmp::Ordering {
        o.cost.total_cmp(&self.cost).then(o.u.cmp(&self.u))
    }
}

#[derive(Default)]
struct Scratch {
    nu: Vec<u32>,
    nw: Vec<u32>,
    opp: Vec<u32>,
    wmap: Vec<(u32, u32)>,
    order: Vec<(f64, u32)>,
    tmp: Vec<u32>,
}

/// Reusable simplifier (scratch buffers sized to the whole mesh are allocated once).
pub struct Simplifier {
    local_of_pid: Vec<u32>,
    local_of_vert: Vec<u32>,
    lp: Vec<u32>,
    lw: Vec<u32>,
    wpid: Vec<u32>,
    pos: Vec<D3>,
    q: Vec<Quadric>,
    kind: Vec<u8>,
    border_cnt: Vec<u8>,
    alive: Vec<bool>,
    into: Vec<u32>,
    version: Vec<u32>,
    best_cost: Vec<f64>,
    best_w: Vec<u32>,
    tris: Vec<[u32; 3]>,
    tp: Vec<[u32; 3]>,
    tdead: Vec<bool>,
    vt: Vec<Vec<u32>>,
    heap: std::collections::BinaryHeap<Cand>,
    sc: Scratch,
}

impl Simplifier {
    pub fn new(num_pids: usize, num_verts: usize) -> Self {
        Simplifier {
            local_of_pid: vec![NONE; num_pids],
            local_of_vert: vec![NONE; num_verts],
            lp: Vec::new(),
            lw: Vec::new(),
            wpid: Vec::new(),
            pos: Vec::new(),
            q: Vec::new(),
            kind: Vec::new(),
            border_cnt: Vec::new(),
            alive: Vec::new(),
            into: Vec::new(),
            version: Vec::new(),
            best_cost: Vec::new(),
            best_w: Vec::new(),
            tris: Vec::new(),
            tp: Vec::new(),
            tdead: Vec::new(),
            vt: Vec::new(),
            heap: std::collections::BinaryHeap::new(),
            sc: Scratch::default(),
        }
    }

    #[inline]
    fn edge_count(&self, a: u32, b: u32) -> u32 {
        let mut n = 0;
        for &t in &self.vt[a as usize] {
            let p = self.tp[t as usize];
            if p[0] == b || p[1] == b || p[2] == b {
                n += 1;
            }
        }
        n
    }

    fn neighbors(&self, v: u32, out: &mut Vec<u32>) {
        out.clear();
        for &t in &self.vt[v as usize] {
            for &p in &self.tp[t as usize] {
                if p != v && !out.contains(&p) {
                    out.push(p);
                }
            }
        }
    }

    /// Full validity test of collapsing u onto w against the *current* topology. On success
    /// `sc.wmap` holds the wedge mapping and `sc.nu` the neighbours of u.
    fn can_collapse(&self, sc: &mut Scratch, u: u32, w: u32) -> bool {
        let ku = self.kind[u as usize];
        if ku == KIND_LOCKED || !self.alive[w as usize] {
            return false;
        }
        if ku == KIND_BORDER && self.edge_count(u, w) != 1 {
            return false;
        }
        // -- link condition: common neighbours == opposite vertices of the shared triangles
        self.neighbors(u, &mut sc.nu);
        self.neighbors(w, &mut sc.nw);
        sc.opp.clear();
        let mut shared = 0usize;
        for &t in &self.vt[u as usize] {
            let p = self.tp[t as usize];
            if p[0] == w || p[1] == w || p[2] == w {
                shared += 1;
                let o = if p[0] != u && p[0] != w {
                    p[0]
                } else if p[1] != u && p[1] != w {
                    p[1]
                } else {
                    p[2]
                };
                if !sc.opp.contains(&o) {
                    sc.opp.push(o);
                }
            }
        }
        if shared == 0 || sc.opp.len() != shared {
            return false;
        }
        let common = sc.nu.iter().filter(|x| sc.nw.contains(x)).count();
        if common != shared {
            return false;
        }
        // -- no ears on locked vertices: two neighbouring groups could otherwise both reduce a
        // shared boundary vertex to a single triangle and form a zero-area fin
        for &o in &sc.opp {
            if self.kind[o as usize] == KIND_LOCKED && self.vt[o as usize].len() <= 2 {
                return false;
            }
        }
        if self.kind[w as usize] == KIND_LOCKED && self.vt[w as usize].len() + self.vt[u as usize].len() < 2 * shared + 2 {
            return false;
        }
        // -- wedge (attribute seam) mapping through the shared triangles
        sc.wmap.clear();
        for &t in &self.vt[u as usize] {
            let p = self.tp[t as usize];
            if !(p[0] == w || p[1] == w || p[2] == w) {
                continue;
            }
            let tw = self.tris[t as usize];
            let mut wu = NONE;
            let mut ww = NONE;
            for k in 0..3 {
                if p[k] == u {
                    wu = tw[k];
                }
                if p[k] == w {
                    ww = tw[k];
                }
            }
            if let Some(e) = sc.wmap.iter().find(|e| e.0 == wu) {
                if e.1 != ww {
                    return false;
                }
            } else {
                sc.wmap.push((wu, ww));
            }
        }
        for &t in &self.vt[u as usize] {
            let p = self.tp[t as usize];
            let tw = self.tris[t as usize];
            for k in 0..3 {
                if p[k] == u && !sc.wmap.iter().any(|e| e.0 == tw[k]) {
                    return false;
                }
            }
        }
        // -- normal flip / degeneracy test on the triangles that survive
        let pw = self.pos[w as usize];
        for &t in &self.vt[u as usize] {
            let p = self.tp[t as usize];
            if p[0] == w || p[1] == w || p[2] == w {
                continue;
            }
            let mut a = [self.pos[p[0] as usize], self.pos[p[1] as usize], self.pos[p[2] as usize]];
            let n0 = crate::math::dcross(crate::math::dsub(a[1], a[0]), crate::math::dsub(a[2], a[0]));
            for k in 0..3 {
                if p[k] == u {
                    a[k] = pw;
                }
            }
            let n1 = crate::math::dcross(crate::math::dsub(a[1], a[0]), crate::math::dsub(a[2], a[0]));
            let l0 = crate::math::ddot(n0, n0);
            let l1 = crate::math::ddot(n1, n1);
            if l1 <= l0 * 1e-12 || crate::math::ddot(n0, n1) <= 0.0 {
                return false;
            }
        }
        true
    }

    /// Cheapest valid collapse of u (if any).
    fn best_candidate(&self, sc: &mut Scratch, u: u32) -> Option<(f64, u32)> {
        if !self.alive[u as usize] || self.kind[u as usize] == KIND_LOCKED || self.vt[u as usize].is_empty() {
            return None;
        }
        let mut order = core::mem::take(&mut sc.order);
        order.clear();
        for &t in &self.vt[u as usize] {
            for &w in &self.tp[t as usize] {
                if w == u || order.iter().any(|e| e.1 == w) {
                    continue;
                }
                let c = self.cost(u, w);
                if c < f64::MAX {
                    order.push((c, w));
                }
            }
        }
        order.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        let mut res = None;
        for &(c, w) in &order {
            if self.can_collapse(sc, u, w) {
                res = Some((c, w));
                break;
            }
        }
        sc.order = order;
        res
    }

    #[inline]
    fn cost(&self, u: u32, w: u32) -> f64 {
        if self.kind[u as usize] == KIND_BORDER && self.edge_count(u, w) != 1 {
            return f64::MAX;
        }
        self.q[u as usize].eval2(&self.q[w as usize], self.pos[w as usize])
    }

    fn set_best(&mut self, u: u32, cost: f64, w: u32) {
        self.version[u as usize] = self.version[u as usize].wrapping_add(1);
        self.best_cost[u as usize] = cost;
        self.best_w[u as usize] = w;
        if w != NONE {
            self.heap.push(Cand { cost, u, w, ver: self.version[u as usize] });
        }
    }

    /// Cheapest collapse of u by cost only (validated lazily when popped).
    fn push_fast(&mut self, u: u32) {
        if !self.alive[u as usize] || self.kind[u as usize] == KIND_LOCKED {
            self.set_best(u, f64::MAX, NONE);
            return;
        }
        let mut best = (f64::MAX, NONE);
        let mut seen = [NONE; 24];
        let mut ns = 0;
        for &t in &self.vt[u as usize] {
            for &w in &self.tp[t as usize] {
                if w == u || seen[..ns].contains(&w) {
                    continue;
                }
                if ns < seen.len() {
                    seen[ns] = w;
                    ns += 1;
                }
                let c = self.cost(u, w);
                if c < best.0 {
                    best = (c, w);
                }
            }
        }
        self.set_best(u, best.0, best.1);
    }

    /// Cheapest *valid* collapse of u (used after a lazily validated candidate failed).
    fn push_candidate(&mut self, sc: &mut Scratch, u: u32) {
        match self.best_candidate(sc, u) {
            Some((cost, w)) => self.set_best(u, cost, w),
            None => self.set_best(u, f64::MAX, NONE),
        }
    }

    /// Simplify `tris` (global render-vertex ids) towards `target` triangles.
    /// `locked[pid] != 0` marks position ids that must not move (group boundary).
    pub fn simplify(
        &mut self,
        tris: &[[u32; 3]],
        vert_pid: &[u32],
        pid_pos: &[[f32; 3]],
        locked: &[u8],
        target: usize,
    ) -> GroupResult {
        // ---- localise
        self.lp.clear();
        self.lw.clear();
        self.wpid.clear();
        self.pos.clear();
        self.tris.clear();
        for t in tris {
            let mut lt = [0u32; 3];
            for k in 0..3 {
                let v = t[k] as usize;
                if self.local_of_vert[v] == NONE {
                    self.local_of_vert[v] = self.lw.len() as u32;
                    self.lw.push(v as u32);
                    let p = vert_pid[v] as usize;
                    if self.local_of_pid[p] == NONE {
                        self.local_of_pid[p] = self.lp.len() as u32;
                        self.lp.push(p as u32);
                        self.pos.push(d(pid_pos[p]));
                    }
                    self.wpid.push(self.local_of_pid[p]);
                }
                lt[k] = self.local_of_vert[v];
            }
            self.tris.push(lt);
        }
        for &v in &self.lw {
            self.local_of_vert[v as usize] = NONE;
        }
        for &p in &self.lp {
            self.local_of_pid[p as usize] = NONE;
        }
        let nl = self.lp.len();
        let nt = self.tris.len();
        let mut cen = [0.0f64; 3];
        for p in &self.pos {
            for k in 0..3 {
                cen[k] += p[k];
            }
        }
        for k in 0..3 {
            cen[k] /= nl.max(1) as f64;
        }
        for p in &mut self.pos {
            for k in 0..3 {
                p[k] -= cen[k];
            }
        }
        self.alive.clear();
        self.alive.resize(nl, true);
        self.into.clear();
        self.into.resize(nl, NONE);
        self.version.clear();
        self.version.resize(nl, 0);
        self.best_cost.clear();
        self.best_cost.resize(nl, f64::MAX);
        self.best_w.clear();
        self.best_w.resize(nl, NONE);
        self.kind.clear();
        self.kind.resize(nl, KIND_INTERIOR);
        self.border_cnt.clear();
        self.border_cnt.resize(nl, 0);
        self.q.clear();
        self.q.resize(nl, Quadric::default());
        self.tdead.clear();
        self.tdead.resize(nt, false);
        self.tp.clear();
        for t in &self.tris {
            self.tp.push([self.wpid[t[0] as usize], self.wpid[t[1] as usize], self.wpid[t[2] as usize]]);
        }
        if self.vt.len() < nl {
            self.vt.resize_with(nl, Vec::new);
        }
        for l in &mut self.vt[..nl] {
            l.clear();
        }
        for (ti, t) in self.tp.iter().enumerate() {
            for &p in t {
                self.vt[p as usize].push(ti as u32);
            }
        }

        // ---- quadrics (area weighted planes)
        for t in &self.tp {
            let (a, b, c) = (self.pos[t[0] as usize], self.pos[t[1] as usize], self.pos[t[2] as usize]);
            let n = crate::math::dcross(crate::math::dsub(b, a), crate::math::dsub(c, a));
            let l = crate::math::ddot(n, n).sqrt();
            if l <= 0.0 {
                continue;
            }
            let nn = [n[0] / l, n[1] / l, n[2] / l];
            let dd = -crate::math::ddot(nn, a);
            let qq = Quadric::plane(nn, dd, l * 0.5);
            for &p in t {
                self.q[p as usize].add(&qq);
            }
        }

        // ---- classify once (collapses that pass `can_collapse` preserve manifoldness and
        // border membership, so kinds never change during the run)
        for v in 0..nl {
            if locked[self.lp[v] as usize] != 0 {
                self.kind[v] = KIND_LOCKED;
            }
        }
        for ti in 0..nt {
            let t = self.tp[ti];
            for e in 0..3 {
                let a = t[e];
                let b = t[(e + 1) % 3];
                let ec = self.edge_count(a, b);
                if ec == 1 {
                    self.border_cnt[a as usize] = self.border_cnt[a as usize].saturating_add(1);
                    self.border_cnt[b as usize] = self.border_cnt[b as usize].saturating_add(1);
                    // border constraint plane (perpendicular to the face through the edge)
                    let (pa, pb, pc) = (self.pos[a as usize], self.pos[b as usize], self.pos[t[(e + 2) % 3] as usize]);
                    let dir = crate::math::dsub(pb, pa);
                    let fnrm = crate::math::dcross(dir, crate::math::dsub(pc, pa));
                    let pn = crate::math::dcross(dir, fnrm);
                    let l = crate::math::ddot(pn, pn).sqrt();
                    if l > 0.0 {
                        let nn = [pn[0] / l, pn[1] / l, pn[2] / l];
                        let dd = -crate::math::ddot(nn, pa);
                        let qq = Quadric::plane(nn, dd, crate::math::ddot(dir, dir) * 2.0);
                        self.q[a as usize].add(&qq);
                        self.q[b as usize].add(&qq);
                    }
                } else if ec > 2 {
                    self.kind[a as usize] = KIND_LOCKED;
                    self.kind[b as usize] = KIND_LOCKED;
                } else {
                    // ec == 2 with inconsistent winding = treat as non-manifold
                    let mut same_dir = 0;
                    for &u in &self.vt[a as usize] {
                        let p = self.tp[u as usize];
                        for k in 0..3 {
                            if p[k] == a && p[(k + 1) % 3] == b {
                                same_dir += 1;
                            }
                        }
                    }
                    if same_dir > 1 {
                        self.kind[a as usize] = KIND_LOCKED;
                        self.kind[b as usize] = KIND_LOCKED;
                    }
                }
            }
        }
        for v in 0..nl {
            if self.kind[v] != KIND_LOCKED && self.border_cnt[v] > 0 {
                self.kind[v] = if self.border_cnt[v] == 2 { KIND_BORDER } else { KIND_LOCKED };
            }
        }

        // ---- greedy collapse from a priority queue
        let mut sc = core::mem::take(&mut self.sc);
        self.heap.clear();
        for u in 0..nl as u32 {
            self.push_fast(u);
        }
        let mut live = nt;
        let mut guard = nt * 40 + 1000;
        while live > target && guard > 0 {
            guard -= 1;
            let Some(c) = self.heap.pop() else { break };
            let (u, w) = (c.u, c.w);
            if !self.alive[u as usize] || c.ver != self.version[u as usize] {
                continue;
            }
            if !self.can_collapse(&mut sc, u, w) {
                self.push_candidate(&mut sc, u);
                continue;
            }
            // ---- apply u -> w
            sc.tmp.clear();
            sc.tmp.extend_from_slice(&self.vt[u as usize]);
            for i in 0..sc.tmp.len() {
                let t = sc.tmp[i] as usize;
                let p = self.tp[t];
                if p[0] == w || p[1] == w || p[2] == w {
                    self.tdead[t] = true;
                    live -= 1;
                    for &x in &p {
                        if x != u {
                            self.vt[x as usize].retain(|&y| y as usize != t);
                        }
                    }
                } else {
                    for k in 0..3 {
                        if p[k] == u {
                            let wu = self.tris[t][k];
                            let ww = sc.wmap.iter().find(|e| e.0 == wu).map(|e| e.1).unwrap_or(wu);
                            self.tris[t][k] = ww;
                            self.tp[t][k] = w;
                        }
                    }
                    self.vt[w as usize].push(t as u32);
                }
            }
            self.vt[u as usize].clear();
            self.alive[u as usize] = false;
            self.into[u as usize] = w;
            let qu = self.q[u as usize];
            self.q[w as usize].add(&qu);
            // refresh candidates around the merged vertex: w fully; ring vertices only need
            // their cost towards w re-evaluated (Q_w changed) unless their target vanished
            let mut ring = core::mem::take(&mut sc.nw);
            self.neighbors(w, &mut ring);
            self.push_fast(w);
            for i in 0..ring.len() {
                let v = ring[i];
                if !self.alive[v as usize] || self.kind[v as usize] == KIND_LOCKED {
                    continue;
                }
                let bw = self.best_w[v as usize];
                if bw == u || bw == w || bw == NONE {
                    self.push_fast(v);
                } else {
                    let c = self.cost(v, w);
                    if c < self.best_cost[v as usize] {
                        self.set_best(v, c, w);
                    }
                }
            }
            sc.nw = ring;
        }

        // ---- measure error: removed vertices vs. final surface around their survivor
        let mut err2 = 0.0f64;
        for u in 0..nl {
            if self.alive[u] {
                continue;
            }
            let mut s = self.into[u];
            while !self.alive[s as usize] {
                s = self.into[s as usize];
            }
            let pu = self.pos[u];
            let mut best = f64::MAX;
            for &t in &self.vt[s as usize] {
                let p = self.tp[t as usize];
                let dd = point_tri_dist2(pu, self.pos[p[0] as usize], self.pos[p[1] as usize], self.pos[p[2] as usize]);
                if dd < best {
                    best = dd;
                }
            }
            if best == f64::MAX {
                let e = crate::math::dsub(pu, self.pos[s as usize]);
                best = crate::math::ddot(e, e);
            }
            if best > err2 {
                err2 = best;
            }
        }
        self.sc = sc;
        let mut out = Vec::with_capacity(live);
        for (t, tri) in self.tris.iter().enumerate() {
            if !self.tdead[t] {
                out.push([self.lw[tri[0] as usize], self.lw[tri[1] as usize], self.lw[tri[2] as usize]]);
            }
        }
        GroupResult { tris: out, error: err2.sqrt() as f32 }
    }
}
