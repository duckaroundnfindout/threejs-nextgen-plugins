//! Cluster-DAG builder.
//!
//! ```text
//!  weld -> quantise -> level-0 clusters (partition of the triangle dual graph, ~128 tris)
//!  repeat (one "round"):
//!     active clusters --partition by shared boundary edges--> groups of ~8
//!     lock every position shared by two groups
//!     per group: merge -> simplify to 50% (locked boundary) -> re-split into ~128-tri clusters
//!     group error = measured error + max(child error)  (strictly monotone), group sphere
//!       encloses the children's spheres  =>  projected error is monotone up the DAG
//!     groups that fail to reduce (>85% left) are dissolved; their clusters stay active and are
//!       re-grouped with different neighbours next round
//!  until nothing reduces; the remaining clusters are roots (parent error = +inf)
//! ```
//! Finally clusters are re-ordered so every group's members are contiguous (and spatially
//! coherent, following a per-round BVH over groups), which lets the runtime emit long merged
//! index ranges, and vertices are re-ordered by first use.

use crate::math::{normal_cone, sphere_of_points, sphere_of_spheres};
use crate::partition::{partition, triangle_adjacency, Csr};
use crate::simplify::Simplifier;
use crate::weld::{weld, SourceMesh, Welded};

pub const NONE: u32 = u32::MAX;

#[derive(Clone, Copy)]
pub struct BuildOptions {
    pub cluster_size: usize,
    pub group_size: usize,
    pub max_rounds: usize,
    /// a group simplification is accepted if it leaves at most this fraction of triangles
    pub min_reduction: f32,
}

impl Default for BuildOptions {
    fn default() -> Self {
        BuildOptions { cluster_size: 128, group_size: 8, max_rounds: 40, min_reduction: 0.85 }
    }
}

#[derive(Clone, Copy)]
struct BCluster {
    tri_start: u32,
    tri_count: u32,
    self_group: u32,
    self_err: f32,
    self_sphere: [f32; 4],
    parent_group: u32,
    bounds: [f32; 4],
    cone: [f32; 4],
    level: u32,
}

struct BGroup {
    members: Vec<u32>,
    err: f32,
    sphere: [f32; 4],
    round: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct Node {
    pub cx: [f32; 4],
    pub cy: [f32; 4],
    pub cz: [f32; 4],
    pub r: [f32; 4],
    pub err: [f32; 4],
    pub child: [i32; 4],
}
pub const EMPTY_CHILD: i32 = i32::MIN;

/// Everything the runtime + GPU need, in final order.
pub struct Built {
    pub vertex_count: u32,
    pub positions: Vec<[i16; 4]>,
    pub normals: Vec<[i8; 4]>,
    pub uvs: Option<Vec<[f32; 2]>>,
    pub colors: Option<Vec<[u8; 4]>>,
    pub indices: Vec<u32>,
    pub quant: [f32; 4], // centre xyz, scale (p = c + snorm * scale)
    pub bounds: [f32; 4],
    // clusters (SoA)
    pub c_bounds: Vec<[f32; 4]>,
    pub c_cone: Vec<[f32; 4]>,
    pub c_self: Vec<u32>,
    pub c_istart: Vec<u32>,
    pub c_icount: Vec<u32>,
    pub c_level: Vec<u32>,
    // groups
    pub g_sphere: Vec<[f32; 4]>,
    pub g_err: Vec<f32>,
    pub g_mstart: Vec<u32>,
    pub g_mcount: Vec<u32>,
    pub g_round: Vec<u32>,
    pub nodes: Vec<Node>,
    pub root: u32,
    pub stats: BuildStats,
}

#[derive(Clone, Copy, Default, Debug)]
pub struct BuildStats {
    pub source_triangles: u32,
    pub welded_triangles: u32,
    pub dag_triangles: u32,
    pub root_triangles: u32,
    pub clusters: u32,
    pub groups: u32,
    pub rounds: u32,
    pub max_level: u32,
    pub vertices: u32,
    pub failed_groups: u32,
}

pub fn progress(stage: u32, v: f32) {
    #[cfg(target_arch = "wasm32")]
    {
        #[link(wasm_import_module = "env")]
        extern "C" {
            fn strata_progress(stage: u32, value: f32);
        }
        unsafe { strata_progress(stage, v) }
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        let _ = (stage, v);
    }
}

fn morton3(x: u32, y: u32, z: u32) -> u32 {
    fn part(mut v: u32) -> u32 {
        v &= 0x3ff;
        v = (v | (v << 16)) & 0x030000FF;
        v = (v | (v << 8)) & 0x0300F00F;
        v = (v | (v << 4)) & 0x030C30C3;
        v = (v | (v << 2)) & 0x09249249;
        v
    }
    part(x) | (part(y) << 1) | (part(z) << 2)
}

struct Ctx<'a> {
    vert_pid: &'a [u32],
    pid_pos: &'a [[f32; 3]],
    opts: BuildOptions,
    scratch_local: Vec<u32>, // global pid -> local (NONE)
}

impl<'a> Ctx<'a> {
    /// Partition a triangle set into clusters of ~cluster_size; returns (part per tri, count).
    fn split(&mut self, tris: &[[u32; 3]]) -> (Vec<u32>, u32) {
        let cs = self.opts.cluster_size;
        if tris.len() <= cs {
            return (vec![0; tris.len()], 1);
        }
        let mut lp: Vec<u32> = Vec::new();
        let mut tp: Vec<[u32; 3]> = Vec::with_capacity(tris.len());
        let mut cent: Vec<[f32; 3]> = Vec::with_capacity(tris.len());
        for t in tris {
            let mut q = [0u32; 3];
            let mut c = [0.0f32; 3];
            for k in 0..3 {
                let p = self.vert_pid[t[k] as usize] as usize;
                if self.scratch_local[p] == NONE {
                    self.scratch_local[p] = lp.len() as u32;
                    lp.push(p as u32);
                }
                q[k] = self.scratch_local[p];
                let pp = self.pid_pos[p];
                c[0] += pp[0];
                c[1] += pp[1];
                c[2] += pp[2];
            }
            tp.push(q);
            cent.push([c[0] / 3.0, c[1] / 3.0, c[2] / 3.0]);
        }
        for &p in &lp {
            self.scratch_local[p as usize] = NONE;
        }
        let adj = triangle_adjacency(&tp, lp.len());
        partition(tris.len(), &cent, &adj, cs)
    }

    fn cluster_bounds(&self, tris: &[[u32; 3]]) -> ([f32; 4], [f32; 4]) {
        let pp = self.pid_pos;
        let vp = self.vert_pid;
        let pts = tris.iter().flat_map(move |t| t.iter().map(move |&v| pp[vp[v as usize] as usize]));
        let s = sphere_of_points(pts);
        let normals: Vec<[f32; 3]> = tris
            .iter()
            .map(|t| {
                let a = pp[vp[t[0] as usize] as usize];
                let b = pp[vp[t[1] as usize] as usize];
                let c = pp[vp[t[2] as usize] as usize];
                crate::math::normalize(crate::math::cross(crate::math::sub(b, a), crate::math::sub(c, a)))
            })
            .collect();
        (s, normal_cone(&normals))
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub struct Timer(std::time::Instant, std::collections::HashMap<&'static str, f64>);
#[cfg(not(target_arch = "wasm32"))]
impl Timer {
    pub fn new() -> Self { Timer(std::time::Instant::now(), Default::default()) }
    pub fn lap(&mut self, k: &'static str) { let e = self.0.elapsed().as_secs_f64(); *self.1.entry(k).or_default() += e; self.0 = std::time::Instant::now(); }
    pub fn report(&self) { if std::env::var("STRATA_TIMING").is_ok() { let mut v: Vec<_> = self.1.iter().collect(); v.sort_by(|a, b| b.1.partial_cmp(a.1).unwrap()); for (k, t) in v { eprintln!("  {k:>14}: {:.3}s", t); } } }
}
#[cfg(target_arch = "wasm32")]
pub struct Timer;
#[cfg(target_arch = "wasm32")]
impl Timer { pub fn new() -> Self { Timer } pub fn lap(&mut self, _k: &'static str) {} pub fn report(&self) {} }

pub fn build(src: &SourceMesh, opts: BuildOptions) -> Built {
    progress(0, 0.0);
    let mut tm = Timer::new();
    let source_triangles = (src.indices.len() / 3) as u32;
    let Welded { src_of_vert, vert_pid, mut pid_pos, tris, .. } = weld(src);
    tm.lap("weld");

    // ---- quantise positions to snorm16 on a uniform grid *before* building, so every error and
    // bound below is computed on exactly the positions the GPU will see
    let mut mn = [f32::MAX; 3];
    let mut mx = [f32::MIN; 3];
    for p in &pid_pos {
        for k in 0..3 {
            mn[k] = mn[k].min(p[k]);
            mx[k] = mx[k].max(p[k]);
        }
    }
    if pid_pos.is_empty() {
        mn = [0.0; 3];
        mx = [0.0; 3];
    }
    let qc = [(mn[0] + mx[0]) * 0.5, (mn[1] + mx[1]) * 0.5, (mn[2] + mx[2]) * 0.5];
    let qs = ((mx[0] - mn[0]).max(mx[1] - mn[1]).max(mx[2] - mn[2]) * 0.5).max(1e-20);
    let quantise = |p: [f32; 3]| -> [i16; 3] {
        let mut q = [0i16; 3];
        for k in 0..3 {
            q[k] = ((p[k] - qc[k]) / qs * 32767.0).round().clamp(-32767.0, 32767.0) as i16;
        }
        q
    };
    let deq = |q: [i16; 3]| -> [f32; 3] {
        [qc[0] + q[0] as f32 / 32767.0 * qs, qc[1] + q[1] as f32 / 32767.0 * qs, qc[2] + q[2] as f32 / 32767.0 * qs]
    };
    let mut pid_q: Vec<[i16; 3]> = Vec::with_capacity(pid_pos.len());
    for p in pid_pos.iter_mut() {
        let q = quantise(*p);
        pid_q.push(q);
        *p = deq(q);
    }
    let margin = qs * 2e-6;

    let welded_triangles = tris.len() as u32;
    let npid = pid_pos.len();
    let nvert = src_of_vert.len();
    progress(0, 1.0);

    let mut ctx = Ctx { vert_pid: &vert_pid, pid_pos: &pid_pos, opts, scratch_local: vec![NONE; npid] };

    // ---- level 0: Morton-sort triangles (locality for everything that follows), then partition
    let mut arena: Vec<[u32; 3]>;
    let mut clusters: Vec<BCluster> = Vec::new();
    {
        let inv = [
            1023.0 / (mx[0] - mn[0]).max(1e-20),
            1023.0 / (mx[1] - mn[1]).max(1e-20),
            1023.0 / (mx[2] - mn[2]).max(1e-20),
        ];
        let mut keyed: Vec<(u32, u32)> = tris
            .iter()
            .enumerate()
            .map(|(i, t)| {
                let mut c = [0.0f32; 3];
                for &v in t {
                    let p = pid_pos[vert_pid[v as usize] as usize];
                    c[0] += p[0];
                    c[1] += p[1];
                    c[2] += p[2];
                }
                let f = |k: usize| (((c[k] / 3.0) - mn[k]) * inv[k]).clamp(0.0, 1023.0) as u32;
                (morton3(f(0), f(1), f(2)), i as u32)
            })
            .collect();
        keyed.sort_unstable();
        let sorted: Vec<[u32; 3]> = keyed.iter().map(|&(_, i)| tris[i as usize]).collect();
        drop(keyed);
        drop(tris);
        progress(1, 0.1);
        tm.lap("morton");
        let (part, k) = ctx.split(&sorted);
        tm.lap("l0 partition");
        progress(1, 0.8);
        // counting sort by part
        let mut off = vec![0u32; k as usize + 1];
        for &p in &part {
            off[p as usize + 1] += 1;
        }
        for i in 0..k as usize {
            off[i + 1] += off[i];
        }
        let mut fill = off.clone();
        arena = vec![[0u32; 3]; sorted.len()];
        for (i, &p) in part.iter().enumerate() {
            arena[fill[p as usize] as usize] = sorted[i];
            fill[p as usize] += 1;
        }
        for c in 0..k as usize {
            let (s, e) = (off[c], off[c + 1]);
            if e == s {
                continue;
            }
            let (b, cone) = ctx.cluster_bounds(&arena[s as usize..e as usize]);
            clusters.push(BCluster {
                tri_start: s,
                tri_count: e - s,
                self_group: NONE,
                self_err: 0.0,
                self_sphere: b,
                parent_group: NONE,
                bounds: b,
                cone,
                level: 0,
            });
        }
    }
    progress(1, 1.0);

    // ---- DAG rounds
    let mut groups: Vec<BGroup> = Vec::new();
    let mut active: Vec<u32> = (0..clusters.len() as u32).collect();
    let mut simp = Simplifier::new(npid, nvert);
    let mut owner_round = vec![0u32; npid];
    let mut owner = vec![0u32; npid];
    let mut locked = vec![0u8; npid];
    let mut rounds = 0u32;
    let mut failed_groups = 0u32;
    let total_work = (welded_triangles as f64 * 1.0).max(1.0);
    let mut work_done = 0.0f64;
    let mut gtris: Vec<[u32; 3]> = Vec::new();
    for round in 0..opts.max_rounds as u32 {
        if active.len() <= 1 {
            break;
        }
        // -- cluster adjacency through shared boundary edges
        let na = active.len();
        let mut ekeys: Vec<(u64, u32)> = Vec::new();
        let mut local: Vec<u64> = Vec::new();
        for (ai, &c) in active.iter().enumerate() {
            let cl = clusters[c as usize];
            local.clear();
            for t in &arena[cl.tri_start as usize..(cl.tri_start + cl.tri_count) as usize] {
                for e in 0..3 {
                    let a = vert_pid[t[e] as usize] as u64;
                    let b = vert_pid[t[(e + 1) % 3] as usize] as u64;
                    local.push(if a < b { (a << 32) | b } else { (b << 32) | a });
                }
            }
            local.sort_unstable();
            let mut i = 0;
            while i < local.len() {
                let mut j = i + 1;
                while j < local.len() && local[j] == local[i] {
                    j += 1;
                }
                if j - i == 1 {
                    ekeys.push((local[i], ai as u32));
                }
                i = j;
            }
        }
        ekeys.sort_unstable();
        let mut pairs: Vec<(u32, u32)> = Vec::new();
        let mut i = 0;
        while i < ekeys.len() {
            let mut j = i + 1;
            while j < ekeys.len() && ekeys[j].0 == ekeys[i].0 {
                j += 1;
            }
            if j - i >= 2 && j - i <= 8 {
                for x in i..j {
                    for y in x + 1..j {
                        let (a, b) = (ekeys[x].1, ekeys[y].1);
                        if a != b {
                            pairs.push((a.min(b), a.max(b)));
                        }
                    }
                }
            }
            i = j;
        }
        drop(ekeys);
        pairs.sort_unstable();
        let mut wpairs: Vec<(u32, u32, u32)> = Vec::new();
        let mut i = 0;
        while i < pairs.len() {
            let mut j = i + 1;
            while j < pairs.len() && pairs[j] == pairs[i] {
                j += 1;
            }
            wpairs.push((pairs[i].0, pairs[i].1, (j - i) as u32));
            i = j;
        }
        drop(pairs);
        let mut off = vec![0u32; na + 1];
        for &(a, b, _) in &wpairs {
            off[a as usize + 1] += 1;
            off[b as usize + 1] += 1;
        }
        for k in 0..na {
            off[k + 1] += off[k];
        }
        let mut fill = off.clone();
        let mut adj = vec![0u32; off[na] as usize];
        let mut wts = vec![0u32; off[na] as usize];
        for &(a, b, w) in &wpairs {
            adj[fill[a as usize] as usize] = b;
            wts[fill[a as usize] as usize] = w;
            fill[a as usize] += 1;
            adj[fill[b as usize] as usize] = a;
            wts[fill[b as usize] as usize] = w;
            fill[b as usize] += 1;
        }
        let csr = Csr { off, adj, w: wts };
        tm.lap("cluster adj");
        let cents: Vec<[f32; 3]> = active
            .iter()
            .map(|&c| {
                let b = clusters[c as usize].bounds;
                [b[0], b[1], b[2]]
            })
            .collect();
        let (gpart, ng) = partition(na, &cents, &csr, opts.group_size);
        drop(csr);
        tm.lap("group partition");
        let mut gmem: Vec<Vec<u32>> = vec![Vec::new(); ng as usize];
        for (ai, &p) in gpart.iter().enumerate() {
            gmem[p as usize].push(active[ai]);
        }

        // -- lock positions shared by >1 group
        let stamp = round + 1;
        for (g, mem) in gmem.iter().enumerate() {
            for &c in mem {
                let cl = clusters[c as usize];
                for t in &arena[cl.tri_start as usize..(cl.tri_start + cl.tri_count) as usize] {
                    for &v in t {
                        let p = vert_pid[v as usize] as usize;
                        if owner_round[p] != stamp {
                            owner_round[p] = stamp;
                            owner[p] = g as u32;
                            locked[p] = 0;
                        } else if owner[p] != g as u32 {
                            locked[p] = 1;
                        }
                    }
                }
            }
        }

        // -- simplify groups
        let mut next_active: Vec<u32> = Vec::new();
        let mut any = false;
        for mem in gmem.iter() {
            if mem.is_empty() {
                continue;
            }
            gtris.clear();
            let mut max_child = 0.0f32;
            let mut max_level = 0;
            for &c in mem {
                let cl = clusters[c as usize];
                gtris.extend_from_slice(&arena[cl.tri_start as usize..(cl.tri_start + cl.tri_count) as usize]);
                max_child = max_child.max(cl.self_err);
                max_level = max_level.max(cl.level);
            }
            let n = gtris.len();
            work_done += n as f64;
            tm.lap("misc");
            let res = simp.simplify(&gtris, &vert_pid, &pid_pos, &locked, n / 2);
            tm.lap("simplify");
            if res.tris.is_empty() || res.tris.len() as f32 > n as f32 * opts.min_reduction {
                failed_groups += 1;
                next_active.extend_from_slice(mem);
                continue;
            }
            any = true;
            let gid = groups.len() as u32;
            let spheres: Vec<[f32; 4]> = mem.iter().map(|&c| clusters[c as usize].self_sphere).collect();
            let sphere = sphere_of_spheres(&spheres, margin);
            let err = (max_child + res.error).max(max_child * (1.0 + 1e-3) + qs * 1e-7);
            for &c in mem {
                clusters[c as usize].parent_group = gid;
            }
            groups.push(BGroup { members: mem.clone(), err, sphere, round });
            let (part, k) = ctx.split(&res.tris);
            tm.lap("resplit");
            let base = arena.len() as u32;
            // counting sort result triangles into the arena by part
            let mut off = vec![0u32; k as usize + 1];
            for &p in &part {
                off[p as usize + 1] += 1;
            }
            for i in 0..k as usize {
                off[i + 1] += off[i];
            }
            let mut fill = off.clone();
            arena.resize(arena.len() + res.tris.len(), [0; 3]);
            for (i, &p) in part.iter().enumerate() {
                arena[(base + fill[p as usize]) as usize] = res.tris[i];
                fill[p as usize] += 1;
            }
            for c in 0..k as usize {
                let (s, e) = (base + off[c], base + off[c + 1]);
                if e == s {
                    continue;
                }
                let (b, cone) = ctx.cluster_bounds(&arena[s as usize..e as usize]);
                next_active.push(clusters.len() as u32);
                clusters.push(BCluster {
                    tri_start: s,
                    tri_count: e - s,
                    self_group: gid,
                    self_err: err,
                    self_sphere: sphere,
                    parent_group: NONE,
                    bounds: b,
                    cone,
                    level: max_level + 1,
                });
            }
            progress(2, (work_done / total_work).min(0.99) as f32);
        }
        rounds = round + 1;
        if !any {
            break;
        }
        active = next_active;
    }
    drop(simp);
    progress(2, 1.0);

    // ---- roots -> pseudo groups (err = +inf) so every cluster has a parent group
    let n_real_groups = groups.len();
    {
        let cents: Vec<[f32; 3]> = active
            .iter()
            .map(|&c| {
                let b = clusters[c as usize].bounds;
                [b[0], b[1], b[2]]
            })
            .collect();
        let empty = Csr { off: vec![0; active.len() + 1], adj: Vec::new(), w: Vec::new() };
        let (gpart, ng) = partition(active.len(), &cents, &empty, opts.group_size);
        let mut gmem: Vec<Vec<u32>> = vec![Vec::new(); ng as usize];
        for (ai, &p) in gpart.iter().enumerate() {
            gmem[p as usize].push(active[ai]);
        }
        for mem in gmem {
            if mem.is_empty() {
                continue;
            }
            let gid = groups.len() as u32;
            let spheres: Vec<[f32; 4]> = mem.iter().map(|&c| clusters[c as usize].self_sphere).collect();
            let sphere = sphere_of_spheres(&spheres, margin);
            for &c in &mem {
                clusters[c as usize].parent_group = gid;
            }
            groups.push(BGroup { members: mem, err: f32::INFINITY, sphere, round: rounds });
        }
    }
    let root_triangles: u32 = active.iter().map(|&c| clusters[c as usize].tri_count).sum();
    let _ = n_real_groups;

    // ---- BVH per round over groups; leaf order defines the final group order
    let nrounds = rounds + 1;
    let mut by_round: Vec<Vec<u32>> = vec![Vec::new(); nrounds as usize];
    for (g, gr) in groups.iter().enumerate() {
        by_round[gr.round as usize].push(g as u32);
    }
    let mut nodes: Vec<Node> = Vec::new();
    let mut new_of_group = vec![NONE; groups.len()];
    let mut group_order: Vec<u32> = Vec::with_capacity(groups.len());
    let mut round_roots: Vec<(i32, [f32; 4], f32)> = Vec::new();
    for items in by_round.iter_mut() {
        if items.is_empty() {
            continue;
        }
        let r = build_bvh(items, &groups, &mut nodes, &mut group_order, &mut new_of_group, margin);
        round_roots.push(r);
    }
    // top level: 4-ary tree over the round roots (always end with a node as root)
    let mut level_items = round_roots;
    if level_items.is_empty() {
        // empty mesh: a single empty node keeps the runtime happy
        nodes.push(Node { child: [EMPTY_CHILD; 4], r: [-1.0; 4], ..Default::default() });
        level_items.push((0, [0.0; 4], 0.0));
    }
    loop {
        if level_items.len() == 1 && level_items[0].0 >= 0 {
            break;
        }
        let mut next = Vec::new();
        for chunk in level_items.chunks(4) {
            next.push(make_node(chunk, &mut nodes, margin));
        }
        level_items = next;
    }
    let root = level_items[0].0 as u32;

    // ---- final cluster order: by parent group (new order), members in order
    let mut cluster_order: Vec<u32> = Vec::with_capacity(clusters.len());
    let mut g_mstart = vec![0u32; groups.len()];
    let mut g_mcount = vec![0u32; groups.len()];
    let mut g_sphere = vec![[0f32; 4]; groups.len()];
    let mut g_err = vec![0f32; groups.len()];
    let mut g_round = vec![0u32; groups.len()];
    for (ni, &g) in group_order.iter().enumerate() {
        let gr = &groups[g as usize];
        g_mstart[ni] = cluster_order.len() as u32;
        g_mcount[ni] = gr.members.len() as u32;
        g_sphere[ni] = gr.sphere;
        g_err[ni] = gr.err;
        g_round[ni] = gr.round;
        // within a group, order members by their own index-buffer locality (self group, then id)
        let mut mem = gr.members.clone();
        mem.sort_by_key(|&c| (clusters[c as usize].self_group, c));
        cluster_order.extend_from_slice(&mem);
    }
    debug_assert_eq!(cluster_order.len(), clusters.len());

    // ---- index buffer + vertex order by first use
    let mut new_of_vert = vec![NONE; nvert];
    let mut vert_order: Vec<u32> = Vec::with_capacity(nvert);
    let mut indices: Vec<u32> = Vec::with_capacity(arena.len() * 3);
    let nc = cluster_order.len();
    let mut c_bounds = Vec::with_capacity(nc);
    let mut c_cone = Vec::with_capacity(nc);
    let mut c_self = Vec::with_capacity(nc);
    let mut c_istart = Vec::with_capacity(nc);
    let mut c_icount = Vec::with_capacity(nc);
    let mut c_level = Vec::with_capacity(nc);
    let mut max_level = 0;
    for &c in &cluster_order {
        let cl = clusters[c as usize];
        c_istart.push(indices.len() as u32);
        c_icount.push(cl.tri_count * 3);
        for t in &arena[cl.tri_start as usize..(cl.tri_start + cl.tri_count) as usize] {
            for &v in t {
                if new_of_vert[v as usize] == NONE {
                    new_of_vert[v as usize] = vert_order.len() as u32;
                    vert_order.push(v);
                }
                indices.push(new_of_vert[v as usize]);
            }
        }
        c_bounds.push(cl.bounds);
        c_cone.push(cl.cone);
        c_self.push(if cl.self_group == NONE { NONE } else { new_of_group[cl.self_group as usize] });
        c_level.push(cl.level);
        max_level = max_level.max(cl.level);
    }
    drop(arena);

    // ---- vertex attributes
    let nv_out = vert_order.len();
    let mut positions = Vec::with_capacity(nv_out);
    for &v in &vert_order {
        let q = pid_q[vert_pid[v as usize] as usize];
        positions.push([q[0], q[1], q[2], 0]);
    }
    let normals: Vec<[i8; 4]> = if let Some(nr) = src.normals {
        vert_order
            .iter()
            .map(|&v| {
                let s = src_of_vert[v as usize] as usize;
                let n = crate::math::normalize([nr[s * 3], nr[s * 3 + 1], nr[s * 3 + 2]]);
                [(n[0] * 127.0).round() as i8, (n[1] * 127.0).round() as i8, (n[2] * 127.0).round() as i8, 0]
            })
            .collect()
    } else {
        // smooth area-weighted normals per position from the level-0 triangles
        let mut acc = vec![[0.0f32; 3]; npid];
        let l0: u32 = cluster_order.iter().filter(|&&c| clusters[c as usize].level == 0).map(|&c| clusters[c as usize].tri_count * 3).sum();
        let _ = l0;
        for (i, &c) in cluster_order.iter().enumerate() {
            if clusters[c as usize].level != 0 {
                continue;
            }
            let s = c_istart[i] as usize;
            let e = s + c_icount[i] as usize;
            for t in indices[s..e].chunks_exact(3) {
                let p = [
                    vert_pid[vert_order[t[0] as usize] as usize],
                    vert_pid[vert_order[t[1] as usize] as usize],
                    vert_pid[vert_order[t[2] as usize] as usize],
                ];
                let (a, b, cc) = (pid_pos[p[0] as usize], pid_pos[p[1] as usize], pid_pos[p[2] as usize]);
                let n = crate::math::cross(crate::math::sub(b, a), crate::math::sub(cc, a));
                for &q in &p {
                    for k in 0..3 {
                        acc[q as usize][k] += n[k];
                    }
                }
            }
        }
        vert_order
            .iter()
            .map(|&v| {
                let n = crate::math::normalize(acc[vert_pid[v as usize] as usize]);
                [(n[0] * 127.0).round() as i8, (n[1] * 127.0).round() as i8, (n[2] * 127.0).round() as i8, 0]
            })
            .collect()
    };
    let uvs = src.uvs.map(|uv| {
        vert_order
            .iter()
            .map(|&v| {
                let s = src_of_vert[v as usize] as usize;
                [uv[s * 2], uv[s * 2 + 1]]
            })
            .collect()
    });
    let colors = src.colors.map(|col| {
        vert_order
            .iter()
            .map(|&v| {
                let s = src_of_vert[v as usize] as usize;
                [col[s * 4], col[s * 4 + 1], col[s * 4 + 2], col[s * 4 + 3]]
            })
            .collect()
    });

    let bounds = if nodes.is_empty() {
        [0.0; 4]
    } else {
        let n = &nodes[root as usize];
        let sp: Vec<[f32; 4]> = (0..4).filter(|&i| n.child[i] != EMPTY_CHILD).map(|i| [n.cx[i], n.cy[i], n.cz[i], n.r[i]]).collect();
        sphere_of_spheres(&sp, margin)
    };

    tm.lap("finalize");
    tm.report();
    progress(3, 1.0);
    let stats = BuildStats {
        source_triangles,
        welded_triangles,
        dag_triangles: (indices.len() / 3) as u32,
        root_triangles,
        clusters: nc as u32,
        groups: groups.len() as u32,
        rounds,
        max_level,
        vertices: nv_out as u32,
        failed_groups,
    };
    Built {
        vertex_count: nv_out as u32,
        positions,
        normals,
        uvs,
        colors,
        indices,
        quant: [qc[0], qc[1], qc[2], qs],
        bounds,
        c_bounds,
        c_cone,
        c_self,
        c_istart,
        c_icount,
        c_level,
        g_sphere,
        g_err,
        g_mstart,
        g_mcount,
        g_round,
        nodes,
        root,
        stats,
    }
}

fn make_node(items: &[(i32, [f32; 4], f32)], nodes: &mut Vec<Node>, margin: f32) -> (i32, [f32; 4], f32) {
    let mut n = Node { child: [EMPTY_CHILD; 4], r: [-1.0; 4], ..Default::default() };
    let mut maxe = 0.0f32;
    let mut sp = Vec::with_capacity(4);
    for (i, it) in items.iter().enumerate() {
        n.cx[i] = it.1[0];
        n.cy[i] = it.1[1];
        n.cz[i] = it.1[2];
        n.r[i] = it.1[3];
        n.err[i] = it.2;
        n.child[i] = it.0;
        maxe = maxe.max(it.2);
        sp.push(it.1);
    }
    let idx = nodes.len() as i32;
    nodes.push(n);
    (idx, sphere_of_spheres(&sp, margin), maxe)
}

/// 4-ary BVH over groups (two median splits per level). Assigns final group ids in leaf order.
fn build_bvh(
    items: &mut [u32],
    groups: &[BGroup],
    nodes: &mut Vec<Node>,
    order: &mut Vec<u32>,
    new_of_group: &mut [u32],
    margin: f32,
) -> (i32, [f32; 4], f32) {
    if items.len() == 1 {
        let g = items[0];
        let nid = order.len() as u32;
        order.push(g);
        new_of_group[g as usize] = nid;
        let gr = &groups[g as usize];
        return (-(nid as i32) - 1, gr.sphere, gr.err);
    }
    let mut subsets: Vec<&mut [u32]> = Vec::with_capacity(4);
    if items.len() <= 4 {
        for s in items.chunks_mut(1) {
            subsets.push(s);
        }
    } else {
        let (a, b) = median_split(items, groups);
        let (a1, a2) = median_split(a, groups);
        let (b1, b2) = median_split(b, groups);
        subsets.push(a1);
        subsets.push(a2);
        subsets.push(b1);
        subsets.push(b2);
    }
    let mut kids = Vec::with_capacity(4);
    for s in subsets {
        if s.is_empty() {
            continue;
        }
        kids.push(build_bvh(s, groups, nodes, order, new_of_group, margin));
    }
    make_node(&kids, nodes, margin)
}

fn median_split<'a>(items: &'a mut [u32], groups: &[BGroup]) -> (&'a mut [u32], &'a mut [u32]) {
    if items.len() < 2 {
        let (a, b) = items.split_at_mut(items.len());
        return (a, b);
    }
    let mut mn = [f32::MAX; 3];
    let mut mx = [f32::MIN; 3];
    for &g in items.iter() {
        let s = groups[g as usize].sphere;
        for k in 0..3 {
            mn[k] = mn[k].min(s[k]);
            mx[k] = mx[k].max(s[k]);
        }
    }
    let e = [mx[0] - mn[0], mx[1] - mn[1], mx[2] - mn[2]];
    let axis = if e[0] >= e[1] && e[0] >= e[2] { 0 } else if e[1] >= e[2] { 1 } else { 2 };
    let mid = items.len() / 2;
    items.select_nth_unstable_by(mid, |a, b| {
        groups[*a as usize].sphere[axis].partial_cmp(&groups[*b as usize].sphere[axis]).unwrap_or(core::cmp::Ordering::Equal)
    });
    items.split_at_mut(mid)
}
