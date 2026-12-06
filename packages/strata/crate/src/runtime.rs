//! Per-frame cut selection.
//!
//! The DAG predicate (Nanite-style, order independent): with `collapsed(G)` meaning "the
//! simplified output of group G is accurate enough from here", draw cluster c iff
//!     collapsed(selfGroup(c))  &&  !collapsed(parentGroup(c)).
//! `collapsed(G) = err(G) * K <= tau * dist(camera, sphere(G))`, which is monotone up the DAG
//! because errors grow strictly and spheres nest. That makes the cut exact-once / crack-free.
//!
//! On top of that:
//! * **BVH4 per build round** over groups, tested 4 children at a time with SIMD: a subtree is
//!   skipped when its *upper bound* projected error says every group in it is collapsed (all too
//!   fine to draw) or when it is outside the frustum. Typical cost ~ O(drawn clusters).
//! * **Hysteresis with a provably consistent cut**: a group that was collapsed last frame stays
//!   collapsed until its error exceeds `tau`; a refined group only collapses below `tau / h`.
//!   Per-group thresholds can break monotonicity, so in the hysteresis band a group may only
//!   stay collapsed if all of its child groups are collapsed (monotone closure, evaluated lazily
//!   with a per-frame memo). Outside the band no recursion happens.
//! * Per-cluster **frustum** and **normal-cone backface** tests, 4 clusters per SIMD op.
//! * Two draw lists per batch: `main` (frustum + cone culled) and `shadow` (casters outside the
//!   camera frustum must still reach the shadow map, so it is culled only against an optional
//!   shadow-camera frustum, never backfaces). LOD always comes from the main camera. The shadow
//!   cut is either the main cut or an independent coarser one (`shadow_tau > tau`, stateless,
//!   still exact-once because the same monotone predicate is used with a larger threshold).
//! * Adjacent clusters of the same instance are merged into one (start,count) range.

use crate::dag::{Node, EMPTY_CHILD};
use crate::format::{w, Reader};
use crate::simd::{F4, M4};

pub const NONE: u32 = u32::MAX;

pub struct RtAsset {
    pub nc: usize,
    pub ng: usize,
    pub bx: Vec<f32>,
    pub by: Vec<f32>,
    pub bz: Vec<f32>,
    pub br: Vec<f32>,
    pub ax: Vec<f32>,
    pub ay: Vec<f32>,
    pub az: Vec<f32>,
    pub cut: Vec<f32>,
    pub cself: Vec<u32>,
    pub istart: Vec<u32>,
    pub icount: Vec<u32>,
    pub level: Vec<u32>,
    pub gx: Vec<f32>,
    pub gy: Vec<f32>,
    pub gz: Vec<f32>,
    pub gr: Vec<f32>,
    pub gerr: Vec<f32>,
    pub gmstart: Vec<u32>,
    pub gmcount: Vec<u32>,
    pub nodes: Vec<Node>,
    pub root: u32,
    pub bounds: [f32; 4],
    /// merged index ranges (byte start, count) covering all level-0 clusters (brute force mode)
    pub level0: Vec<(i32, i32)>,
    pub level0_tris: u64,
    pub source_tris: u32,
}

impl RtAsset {
    pub fn parse(bytes: &[u8]) -> Option<RtAsset> {
        let r = Reader::new(bytes)?;
        let nc = r.hdr[w::CLUSTER_COUNT] as usize;
        let ng = r.hdr[w::GROUP_COUNT] as usize;
        let cb = r.hdr[w::OFF_CLUSTERS] as usize;
        let gb = r.hdr[w::OFF_GROUPS] as usize;
        let a = RtAsset {
            nc,
            ng,
            bx: r.f32_array(cb, 0, nc),
            by: r.f32_array(cb, 1, nc),
            bz: r.f32_array(cb, 2, nc),
            br: r.f32_array(cb, 3, nc),
            ax: r.f32_array(cb, 4, nc),
            ay: r.f32_array(cb, 5, nc),
            az: r.f32_array(cb, 6, nc),
            cut: r.f32_array(cb, 7, nc),
            cself: r.u32_array(cb, 8, nc),
            istart: r.u32_array(cb, 9, nc),
            icount: r.u32_array(cb, 10, nc),
            level: r.u32_array(cb, 11, nc),
            gx: r.f32_array(gb, 0, ng),
            gy: r.f32_array(gb, 1, ng),
            gz: r.f32_array(gb, 2, ng),
            gr: r.f32_array(gb, 3, ng),
            gerr: r.f32_array(gb, 4, ng),
            gmstart: r.u32_array(gb, 5, ng),
            gmcount: r.u32_array(gb, 6, ng),
            nodes: r.nodes(),
            root: r.hdr[w::ROOT],
            bounds: [
                f32::from_bits(r.hdr[w::BOUNDS]),
                f32::from_bits(r.hdr[w::BOUNDS + 1]),
                f32::from_bits(r.hdr[w::BOUNDS + 2]),
                f32::from_bits(r.hdr[w::BOUNDS + 3]),
            ],
            level0: Vec::new(),
            level0_tris: 0,
            source_tris: r.hdr[w::SOURCE_TRIS],
        };
        if a.nodes.is_empty() || a.root as usize >= a.nodes.len() {
            return None;
        }
        let mut a = a;
        let mut l0: Vec<(i32, i32)> = Vec::new();
        let mut t = 0u64;
        for c in 0..nc {
            if a.level[c] != 0 {
                continue;
            }
            let s = (a.istart[c] * 4) as i32;
            let n = a.icount[c] as i32;
            t += n as u64 / 3;
            if let Some(last) = l0.last_mut() {
                if last.0 + last.1 * 4 == s {
                    last.1 += n;
                    continue;
                }
            }
            l0.push((s, n));
        }
        a.level0 = l0;
        a.level0_tris = t;
        Some(a)
    }
}

#[derive(Default)]
pub struct DrawList {
    pub starts: Vec<i32>,
    pub counts: Vec<i32>,
    pub inst: Vec<u32>,
    pub cluster: Vec<u32>,
    pub tris: u64,
    pub clusters: u32,
}

impl DrawList {
    fn clear(&mut self) {
        self.starts.clear();
        self.counts.clear();
        self.inst.clear();
        self.cluster.clear();
        self.tris = 0;
        self.clusters = 0;
    }
    #[inline]
    fn emit(&mut self, start: i32, count: i32, inst: u32, cluster: u32, merge: bool) {
        self.tris += count as u64 / 3;
        self.clusters += 1;
        if merge {
            if let Some(&ls) = self.starts.last() {
                let li = self.starts.len() - 1;
                if self.inst[li] == inst && ls + self.counts[li] * 4 == start {
                    self.counts[li] += count;
                    return;
                }
            }
        }
        self.starts.push(start);
        self.counts.push(count);
        self.inst.push(inst);
        self.cluster.push(cluster);
    }
}

pub struct RtBatch {
    pub asset: u32,
    pub count: usize,
    /// per-instance local matrices (column major, 16 floats each), written by JS
    pub local: Vec<f32>,
    pub state: Vec<u32>,
    pub frame: u32,
    pub main: DrawList,
    pub shadow: DrawList,
    pub nodes_visited: u32,
    pub instances_visible: u32,
    /// traversal stack, kept across frames so selection does not allocate
    pub stack: Vec<(u32, u8)>,
}

impl RtBatch {
    pub fn new(asset: u32, ng: usize, count: usize) -> Self {
        let mut b = RtBatch {
            asset,
            count: 0,
            local: Vec::new(),
            state: Vec::new(),
            frame: 1,
            main: DrawList::default(),
            shadow: DrawList::default(),
            nodes_visited: 0,
            instances_visible: 0,
            stack: Vec::with_capacity(256),
        };
        b.resize(ng, count);
        b
    }
    pub fn resize(&mut self, ng: usize, count: usize) {
        let old = self.count;
        self.local.resize(count * 16, 0.0);
        for i in old..count {
            let m = &mut self.local[i * 16..i * 16 + 16];
            m.fill(0.0);
            m[0] = 1.0;
            m[5] = 1.0;
            m[10] = 1.0;
            m[15] = 1.0;
        }
        self.state.resize(ng * count, 0);
        self.count = count;
    }
}

/// Per-frame camera parameters (world space).
#[derive(Clone, Copy)]
pub struct Frame {
    pub view_proj: [f32; 16],
    pub cam: [f32; 3],
    /// pixels per unit of (error / distance): projectionMatrix[5] * viewportHeight / 2
    pub k: f32,
    pub tau: f32,
    /// hysteresis ratio h >= 1 (1 = off)
    pub hyst: f32,
    pub ortho: bool,
    pub object: [f32; 16],
    /// optional shadow-camera view-projection: shadow lists are culled against it
    pub shadow_vp: Option<[f32; 16]>,
    /// pixel threshold for the shadow cut (still measured from the main camera). Values
    /// <= tau share the main cut; larger values select an independent, coarser cut
    /// (stateless, no hysteresis).
    pub shadow_tau: f32,
    /// conservative camera-motion slack in world units (asynchronous selection: the cut is
    /// displayed from a camera up to this far from `cam`): inflates frustum and cone tests
    pub slack: f32,
}

pub const SEL_SHADOW: u32 = 1;
pub const SEL_CONE: u32 = 2;
pub const SEL_MERGE: u32 = 4;
pub const SEL_FRUSTUM: u32 = 8;
pub const SEL_MAIN: u32 = 16;

fn mat_mul(a: &[f32], b: &[f32]) -> [f32; 16] {
    let mut o = [0f32; 16];
    for c in 0..4 {
        for r in 0..4 {
            let mut s = 0.0;
            for k in 0..4 {
                s += a[k * 4 + r] * b[c * 4 + k];
            }
            o[c * 4 + r] = s;
        }
    }
    o
}

fn frustum_planes(m: &[f32; 16]) -> [[f32; 4]; 6] {
    // rows of the column-major matrix
    let row = |r: usize| [m[r], m[4 + r], m[8 + r], m[12 + r]];
    let (r0, r1, r2, r3) = (row(0), row(1), row(2), row(3));
    let mut p = [
        [r3[0] + r0[0], r3[1] + r0[1], r3[2] + r0[2], r3[3] + r0[3]],
        [r3[0] - r0[0], r3[1] - r0[1], r3[2] - r0[2], r3[3] - r0[3]],
        [r3[0] + r1[0], r3[1] + r1[1], r3[2] + r1[2], r3[3] + r1[3]],
        [r3[0] - r1[0], r3[1] - r1[1], r3[2] - r1[2], r3[3] - r1[3]],
        [r3[0] + r2[0], r3[1] + r2[1], r3[2] + r2[2], r3[3] + r2[3]],
        [r3[0] - r2[0], r3[1] - r2[1], r3[2] - r2[2], r3[3] - r2[3]],
    ];
    for q in p.iter_mut() {
        let l = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2]).sqrt();
        if l > 0.0 {
            for v in q.iter_mut() {
                *v /= l;
            }
        }
    }
    p
}

struct Sel<'a> {
    a: &'a RtAsset,
    st: &'a mut [u32],
    cx: f32,
    cy: f32,
    cz: f32,
    k: f32,
    tau: f32,
    tau_lo: f32,
    tau_s: f32,
    aniso: f32,
    frame: u32,
    ortho: bool,
}

impl<'a> Sel<'a> {
    #[inline]
    fn dist(&self, g: usize) -> f32 {
        if self.ortho {
            return 1.0;
        }
        let a = self.a;
        let dx = a.gx[g] - self.cx;
        let dy = a.gy[g] - self.cy;
        let dz = a.gz[g] - self.cz;
        ((dx * dx + dy * dy + dz * dz).sqrt() - a.gr[g] * self.aniso).max(0.0)
    }

    /// Memoised, monotone `collapsed(g)` (see module docs).
    fn collapsed(&mut self, g: u32) -> bool {
        if g == NONE {
            return true;
        }
        let gi = g as usize;
        let st = self.st[gi];
        if st >> 1 == self.frame {
            return st & 1 != 0;
        }
        let lhs = self.a.gerr[gi] * self.k;
        let d = self.dist(gi);
        let res = if lhs <= self.tau_lo * d {
            true
        } else if lhs <= self.tau * d && st >> 1 == self.frame - 1 && st & 1 == 1 {
            let s = self.a.gmstart[gi] as usize;
            let n = self.a.gmcount[gi] as usize;
            let mut all = true;
            for c in s..s + n {
                let sg = self.a.cself[c];
                if !self.collapsed(sg) {
                    all = false;
                    break;
                }
            }
            all
        } else {
            false
        };
        self.st[gi] = (self.frame << 1) | res as u32;
        res
    }

    /// Stateless predicate of the (coarser) shadow cut. Monotone up the DAG for the same reason
    /// as the main one; `collapsed(g)` implies `collapsed_s(g)` because tau_s >= tau.
    #[inline]
    fn collapsed_s(&self, g: u32) -> bool {
        if g == NONE {
            return true;
        }
        let gi = g as usize;
        self.a.gerr[gi] * self.k <= self.tau_s * self.dist(gi)
    }
}

pub struct SelectStats {
    pub nodes: u32,
}

/// Select draw lists for every instance of a batch.
pub fn select(a: &RtAsset, b: &mut RtBatch, f: &Frame, flags: u32) {
    b.main.clear();
    b.shadow.clear();
    b.frame = b.frame.wrapping_add(1).max(2);
    if b.frame >= 0x7fff_fff0 {
        // stamp space exhausted (after ~2^31 frames): reset all hysteresis state
        b.state.fill(0);
        b.frame = 2;
    }
    b.nodes_visited = 0;
    b.instances_visible = 0;
    let want_shadow = flags & SEL_SHADOW != 0;
    let want_main = flags & SEL_MAIN != 0;
    let do_cone = flags & SEL_CONE != 0;
    let merge = flags & SEL_MERGE != 0;
    let do_frustum = flags & SEL_FRUSTUM != 0;
    let planes_w = frustum_planes(&f.view_proj);
    let planes_sw = f.shadow_vp.map(|m| frustum_planes(&m));
    let shadow_cull = do_frustum && planes_sw.is_some();
    // independent, coarser shadow cut?
    let split = want_shadow && f.shadow_tau > f.tau;
    let ng = a.ng;
    let mut stack = core::mem::take(&mut b.stack);
    let hyst = f.hyst.max(1.0);
    for inst in 0..b.count {
        let m = mat_mul(&f.object, &b.local[inst * 16..inst * 16 + 16]);
        let c0 = [m[0], m[1], m[2]];
        let c1 = [m[4], m[5], m[6]];
        let c2 = [m[8], m[9], m[10]];
        let t = [m[12], m[13], m[14]];
        let l = |v: [f32; 3]| (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        let (sx, sy, sz) = (l(c0), l(c1), l(c2));
        let max_s = sx.max(sy).max(sz);
        let min_s = sx.min(sy).min(sz);
        if !(min_s > 1e-30) || !max_s.is_finite() {
            continue;
        }
        let aniso = max_s / min_s;
        // inverse of the 3x3 part (columns c0 c1 c2)
        let det = c0[0] * (c1[1] * c2[2] - c2[1] * c1[2]) - c1[0] * (c0[1] * c2[2] - c2[1] * c0[2]) + c2[0] * (c0[1] * c1[2] - c1[1] * c0[2]);
        if det.abs() < 1e-30 {
            continue;
        }
        let id = 1.0 / det;
        let inv = [
            [(c1[1] * c2[2] - c2[1] * c1[2]) * id, (c2[0] * c1[2] - c1[0] * c2[2]) * id, (c1[0] * c2[1] - c2[0] * c1[1]) * id],
            [(c2[1] * c0[2] - c0[1] * c2[2]) * id, (c0[0] * c2[2] - c2[0] * c0[2]) * id, (c2[0] * c0[1] - c0[0] * c2[1]) * id],
            [(c0[1] * c1[2] - c1[1] * c0[2]) * id, (c1[0] * c0[2] - c0[0] * c1[2]) * id, (c0[0] * c1[1] - c1[0] * c0[1]) * id],
        ];
        let rel = [f.cam[0] - t[0], f.cam[1] - t[1], f.cam[2] - t[2]];
        let co = [
            inv[0][0] * rel[0] + inv[0][1] * rel[1] + inv[0][2] * rel[2],
            inv[1][0] * rel[0] + inv[1][1] * rel[1] + inv[1][2] * rel[2],
            inv[2][0] * rel[0] + inv[2][1] * rel[1] + inv[2][2] * rel[2],
        ];
        // object-space planes evaluating to world-space signed distance
        let mut pl = [[0f32; 4]; 6];
        for (i, p) in planes_w.iter().enumerate() {
            pl[i] = [
                c0[0] * p[0] + c0[1] * p[1] + c0[2] * p[2],
                c1[0] * p[0] + c1[1] * p[1] + c1[2] * p[2],
                c2[0] * p[0] + c2[1] * p[1] + c2[2] * p[2],
                t[0] * p[0] + t[1] * p[1] + t[2] * p[2] + p[3],
            ];
        }
        let mut pls = [[0f32; 4]; 6];
        if let Some(ps) = &planes_sw {
            for (i, p) in ps.iter().enumerate() {
                pls[i] = [
                    c0[0] * p[0] + c0[1] * p[1] + c0[2] * p[2],
                    c1[0] * p[0] + c1[1] * p[1] + c1[2] * p[2],
                    c2[0] * p[0] + c2[1] * p[1] + c2[2] * p[2],
                    t[0] * p[0] + t[1] * p[1] + t[2] * p[2] + p[3],
                ];
            }
        }
        let slack = f.slack.max(0.0);
        let sphere_in = |planes: &[[f32; 4]; 6], c: [f32; 4]| -> bool {
            for p in planes {
                if p[0] * c[0] + p[1] * c[1] + p[2] * c[2] + p[3] < -(c[3] * max_s + slack) {
                    return false;
                }
            }
            true
        };
        let inst_vis = want_main && (!do_frustum || sphere_in(&pl, a.bounds));
        let inst_svis = want_shadow && (!shadow_cull || sphere_in(&pls, a.bounds));
        if !inst_vis && !inst_svis {
            continue;
        }
        if inst_vis {
            b.instances_visible += 1;
        }
        let k = if f.ortho { f.k * max_s } else { f.k * aniso };
        let mut sel = Sel {
            a,
            st: &mut b.state[inst * ng..inst * ng + ng],
            cx: co[0],
            cy: co[1],
            cz: co[2],
            k,
            tau: f.tau,
            tau_lo: f.tau / hyst,
            tau_s: f.shadow_tau.max(f.tau),
            aniso: if f.ortho { 1.0 } else { aniso },
            frame: b.frame,
            ortho: f.ortho,
        };
        // SIMD constants
        let (vcx, vcy, vcz) = (F4::splat(co[0]), F4::splat(co[1]), F4::splat(co[2]));
        let vk = F4::splat(k);
        let vtau_cull = F4::splat(sel.tau_lo * 0.99);
        // shadow-only subtrees can stop at the (coarser) shadow threshold
        let vtau_cull_s = F4::splat(if split { sel.tau_s * 0.99 } else { sel.tau_lo * 0.99 });
        let vaniso = F4::splat(sel.aniso);
        let vrs = F4::splat(max_s);
        let vslack = F4::splat(slack);
        // cone test in object units: the camera may be up to slack/min_s away, which moves
        // dot(v, axis) and cut*|v| by at most that much each
        let vslack_cone = F4::splat(2.0 * slack / min_s);
        let zero = F4::splat(0.0);
        let one = F4::splat(1.0);
        let vpl: [[F4; 4]; 6] = core::array::from_fn(|i| {
            [F4::splat(pl[i][0]), F4::splat(pl[i][1]), F4::splat(pl[i][2]), F4::splat(pl[i][3])]
        });
        let vpls: [[F4; 4]; 6] = core::array::from_fn(|i| {
            [F4::splat(pls[i][0]), F4::splat(pls[i][1]), F4::splat(pls[i][2]), F4::splat(pls[i][3])]
        });
        let planes4 = |planes: &[[F4; 4]; 6], x: F4, y: F4, z: F4, r: F4| -> M4 {
            let nr = zero.sub(r.mul(vrs).add(vslack));
            let mut m = M4::all();
            for p in planes {
                let s = p[0].mul(x).add(p[1].mul(y)).add(p[2].mul(z)).add(p[3]);
                m = m.and(s.ge(nr));
            }
            m
        };
        let sphere_vis4 = |x: F4, y: F4, z: F4, r: F4| -> M4 {
            if !do_frustum {
                return M4::all();
            }
            planes4(&vpl, x, y, z, r)
        };
        let shadow_vis4 = |x: F4, y: F4, z: F4, r: F4| -> M4 {
            if !shadow_cull {
                return M4::all();
            }
            planes4(&vpls, x, y, z, r)
        };

        stack.clear();
        stack.push((a.root, inst_vis as u8 | (inst_svis as u8) << 1));
        while let Some((ni, pflags)) = stack.pop() {
            let pvis = pflags & 1 != 0;
            let psvis = pflags & 2 != 0;
            b.nodes_visited += 1;
            let n = &a.nodes[ni as usize];
            let (x, y, z, r) = (F4::load(&n.cx), F4::load(&n.cy), F4::load(&n.cz), F4::load(&n.r));
            let d = if f.ortho {
                one
            } else {
                let dx = x.sub(vcx);
                let dy = y.sub(vcy);
                let dz = z.sub(vcz);
                dx.mul(dx).add(dy.mul(dy)).add(dz.mul(dz)).sqrt().sub(r.mul(vaniso)).max(zero)
            };
            // every group below is collapsed (too fine to be drawn) -> skip subtree
            let e = F4::load(&n.err).mul(vk);
            let lod_cull = e.le(vtau_cull.mul(d)).bits();
            let lod_cull_s = if split { e.le(vtau_cull_s.mul(d)).bits() } else { lod_cull };
            let vis = if pvis { sphere_vis4(x, y, z, r).bits() & !lod_cull } else { 0 };
            let svis = if psvis { shadow_vis4(x, y, z, r).bits() & !lod_cull_s } else { 0 };
            for lane in 0..4 {
                let child = n.child[lane];
                if child == EMPTY_CHILD {
                    continue;
                }
                let v = vis & (1 << lane) != 0;
                let sv = svis & (1 << lane) != 0;
                if !v && !sv {
                    continue;
                }
                if child >= 0 {
                    stack.push((child as u32, v as u8 | (sv as u8) << 1));
                    continue;
                }
                // ---- leaf: group
                let g = (-(child + 1)) as u32;
                // main-collapsed implies shadow-collapsed (tau_s >= tau): nothing to draw.
                // Shadow-only leaves of a split cut skip the stateful main predicate entirely.
                let s_open = sv && (!split || !sel.collapsed_s(g));
                if !v && split {
                    if !s_open {
                        continue;
                    }
                } else if sel.collapsed(g) {
                    continue;
                }
                let gs = a.gmstart[g as usize] as usize;
                let gn = a.gmcount[g as usize] as usize;
                let mut c = gs;
                while c < gs + gn {
                    let mut vm = 0u32;
                    let mut sm = 0u32;
                    if v || sv {
                        let bx = F4::load_slice(&a.bx, c);
                        let by = F4::load_slice(&a.by, c);
                        let bz = F4::load_slice(&a.bz, c);
                        let br = F4::load_slice(&a.br, c);
                        if sv {
                            sm = shadow_vis4(bx, by, bz, br).bits();
                        }
                        let mut m = if v { sphere_vis4(bx, by, bz, br) } else { M4::all().not() };
                        if do_cone {
                            let vx = bx.sub(vcx);
                            let vy = by.sub(vcy);
                            let vz = bz.sub(vcz);
                            let vl = vx.mul(vx).add(vy.mul(vy)).add(vz.mul(vz)).sqrt();
                            let dp = vx.mul(F4::load_slice(&a.ax, c)).add(vy.mul(F4::load_slice(&a.ay, c))).add(vz.mul(F4::load_slice(&a.az, c)));
                            let back = dp.ge(F4::load_slice(&a.cut, c).mul(vl).add(br).add(vslack_cone));
                            m = m.and(back.not());
                        }
                        vm = m.bits();
                    }
                    let end = (c + 4).min(gs + gn);
                    for (j, ci) in (c..end).enumerate() {
                        let cs = a.cself[ci];
                        let start = (a.istart[ci] * 4) as i32;
                        let cnt = a.icount[ci] as i32;
                        let main_in = (vm & (1 << j) != 0 || !split) && sel.collapsed(cs);
                        if s_open && sm & (1 << j) != 0 && (if split { sel.collapsed_s(cs) } else { main_in }) {
                            b.shadow.emit(start, cnt, inst as u32, ci as u32, merge);
                        }
                        if main_in && vm & (1 << j) != 0 {
                            b.main.emit(start, cnt, inst as u32, ci as u32, merge);
                        }
                    }
                    c += 4;
                }
            }
        }
    }
    b.stack = stack;
}

/// Brute force: every instance draws the full-resolution level-0 mesh.
pub fn select_bruteforce(a: &RtAsset, b: &mut RtBatch, flags: u32) {
    b.main.clear();
    b.shadow.clear();
    for inst in 0..b.count as u32 {
        for &(s, n) in &a.level0 {
            if flags & SEL_MAIN != 0 {
                b.main.starts.push(s);
                b.main.counts.push(n);
                b.main.inst.push(inst);
                b.main.cluster.push(0);
            }
            if flags & SEL_SHADOW != 0 {
                b.shadow.starts.push(s);
                b.shadow.counts.push(n);
                b.shadow.inst.push(inst);
                b.shadow.cluster.push(0);
            }
        }
        if flags & SEL_MAIN != 0 {
            b.main.tris += a.level0_tris;
        }
        if flags & SEL_SHADOW != 0 {
            b.shadow.tris += a.level0_tris;
        }
    }
    b.instances_visible = b.count as u32;
}
