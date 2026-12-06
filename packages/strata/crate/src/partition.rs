//! Balanced k-way graph partitioning by recursive spatial bisection + greedy boundary refinement.
//!
//! Used twice by the builder:
//! * triangles -> clusters (nodes = triangles, edges = shared mesh edges)
//! * clusters  -> groups   (nodes = clusters,  edges weighted by number of shared boundary edges)
//!
//! Each bisection splits a node set at the median of its longest centroid axis (O(n) with
//! `select_nth_unstable`), then runs a few passes of positive-gain boundary moves (a light
//! Fiduccia–Mattheyses) that shrink the edge cut and dissolve small disconnected islands while
//! keeping the part sizes within a balance tolerance. Because the initial split is spatial, nodes
//! that are close but not edge-connected (separate mesh islands) still end up together.

pub struct Csr {
    pub off: Vec<u32>,
    pub adj: Vec<u32>,
    /// edge weights (same length as `adj`); empty = all 1
    pub w: Vec<u32>,
}

impl Csr {
    #[inline]
    fn weight(&self, e: usize) -> i32 {
        if self.w.is_empty() {
            1
        } else {
            self.w[e] as i32
        }
    }
}

/// Partition `n` nodes into parts of about `part_size` nodes. Returns (part id per node, part count).
/// Parts are numbered in a spatially coherent order (depth-first over the bisection tree).
pub fn partition(n: usize, cent: &[[f32; 3]], g: &Csr, part_size: usize) -> (Vec<u32>, u32) {
    let part_size = part_size.max(1);
    let mut part = vec![0u32; n];
    if n == 0 {
        return (part, 0);
    }
    let k_total = (n + part_size - 1) / part_size;
    if k_total <= 1 {
        return (part, 1);
    }
    let mut ids: Vec<u32> = (0..n as u32).collect();
    let mut region = vec![0u32; n];
    let mut side = vec![0u8; n];
    let mut scratch: Vec<(i32, u32)> = Vec::new();
    let mut keyed: Vec<(f32, u32)> = Vec::new();
    let mut next_part = 0u32;
    // (start, end, k) ; processed depth-first, left first
    let mut stack: Vec<(usize, usize, usize)> = vec![(0, n, k_total)];
    while let Some((a, b, k)) = stack.pop() {
        let len = b - a;
        if k <= 1 || len <= 1 {
            for &id in &ids[a..b] {
                part[id as usize] = next_part;
            }
            next_part += 1;
            continue;
        }
        let kl = k / 2;
        let target = ((len * kl + k / 2) / k).clamp(1, len - 1);
        // longest axis of the centroid bbox
        let mut mn = [f32::MAX; 3];
        let mut mx = [f32::MIN; 3];
        for &id in &ids[a..b] {
            let c = cent[id as usize];
            for j in 0..3 {
                mn[j] = mn[j].min(c[j]);
                mx[j] = mx[j].max(c[j]);
            }
        }
        let ext = [mx[0] - mn[0], mx[1] - mn[1], mx[2] - mn[2]];
        let axis = if ext[0] >= ext[1] && ext[0] >= ext[2] { 0 } else if ext[1] >= ext[2] { 1 } else { 2 };
        // gather keys once (contiguous) instead of chasing centroids inside the selection
        keyed.clear();
        keyed.extend(ids[a..b].iter().map(|&id| (cent[id as usize][axis], id)));
        keyed.select_nth_unstable_by(target, |x, y| x.0.total_cmp(&y.0).then(x.1.cmp(&y.1)));
        for (i, k) in keyed.iter().enumerate() {
            ids[a + i] = k.1;
        }
        for (i, &id) in ids[a..b].iter().enumerate() {
            side[id as usize] = if i < target { 0 } else { 1 };
        }
        // balance tolerance: +-10% of one part, at least 1 node
        let per = len as f32 / k as f32;
        let tol = ((per * 0.1) as usize).max(1);
        let lo = target.saturating_sub(tol).max(1);
        let hi = (target + tol).min(len - 1);
        let mut nl = target;
        refine(&ids[a..b], a as u32, &region, &mut side, g, &mut nl, lo, hi, &mut scratch);
        // stable-ish partition of the slice by side
        {
            let s = &mut ids[a..b];
            let mut i = 0;
            let mut j = s.len();
            while i < j {
                if side[s[i] as usize] == 0 {
                    i += 1;
                } else {
                    j -= 1;
                    s.swap(i, j);
                }
            }
            nl = i;
        }
        let m = a + nl;
        for &id in &ids[m..b] {
            region[id as usize] = m as u32;
        }
        // push right first so left is processed first (DFS order => spatially coherent numbering)
        stack.push((m, b, k - kl));
        stack.push((a, m, kl));
    }
    (part, next_part)
}

#[allow(clippy::too_many_arguments)]
fn refine(
    slice: &[u32],
    reg: u32,
    region: &[u32],
    side: &mut [u8],
    g: &Csr,
    nl: &mut usize,
    lo: usize,
    hi: usize,
    cand: &mut Vec<(i32, u32)>,
) {
    let gain = |v: usize, side: &[u8]| -> (i32, i32) {
        let mut ext = 0;
        let mut int = 0;
        for e in g.off[v] as usize..g.off[v + 1] as usize {
            let u = g.adj[e] as usize;
            if region[u] != reg {
                continue;
            }
            let w = g.weight(e);
            if side[u] == side[v] {
                int += w;
            } else {
                ext += w;
            }
        }
        (ext, int)
    };
    // pass 1 scans the whole slice for boundary nodes; later passes only revisit the
    // previous candidates and the neighbours of nodes that moved
    let mut list: Vec<u32> = Vec::new();
    for &v in slice {
        let (ext, _) = gain(v as usize, side);
        if ext > 0 {
            list.push(v);
        }
    }
    for _iter in 0..4 {
        cand.clear();
        for &v in &list {
            let (ext, int) = gain(v as usize, side);
            if ext > int {
                cand.push((ext - int, v));
            }
        }
        if cand.is_empty() {
            break;
        }
        cand.sort_unstable_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
        let mut next: Vec<u32> = Vec::new();
        let mut moved = 0;
        for &(_, v) in cand.iter() {
            let v = v as usize;
            let (ext, int) = gain(v, side);
            if ext <= int {
                continue;
            }
            if side[v] == 0 {
                if *nl <= lo {
                    continue;
                }
                side[v] = 1;
                *nl -= 1;
            } else {
                if *nl >= hi {
                    continue;
                }
                side[v] = 0;
                *nl += 1;
            }
            moved += 1;
            for e in g.off[v] as usize..g.off[v + 1] as usize {
                let u = g.adj[e];
                if region[u as usize] == reg {
                    next.push(u);
                }
            }
        }
        if moved == 0 {
            break;
        }
        next.sort_unstable();
        next.dedup();
        list = next;
    }
}

/// Triangle dual graph (triangles adjacent through a shared edge, by position id).
/// `tri_pids` are per-triangle position ids, `npid` the number of distinct ids referenced
/// (ids must be < npid).
pub fn triangle_adjacency(tri_pids: &[[u32; 3]], npid: usize) -> Csr {
    let nt = tri_pids.len();
    // vertex -> triangles CSR
    let mut voff = vec![0u32; npid + 1];
    for t in tri_pids {
        for &p in t {
            voff[p as usize + 1] += 1;
        }
    }
    for i in 0..npid {
        voff[i + 1] += voff[i];
    }
    let mut vfill = voff.clone();
    let mut vtri = vec![0u32; voff[npid] as usize];
    for (ti, t) in tri_pids.iter().enumerate() {
        for &p in t {
            vtri[vfill[p as usize] as usize] = ti as u32;
            vfill[p as usize] += 1;
        }
    }
    drop(vfill);
    let mut off = vec![0u32; nt + 1];
    let mut adj: Vec<u32> = Vec::with_capacity(nt * 3);
    for ti in 0..nt {
        let t = tri_pids[ti];
        for e in 0..3 {
            let a = t[e] as usize;
            let b = t[(e + 1) % 3];
            for &u in &vtri[voff[a] as usize..voff[a + 1] as usize] {
                if u as usize == ti {
                    continue;
                }
                let tu = tri_pids[u as usize];
                if tu[0] == b || tu[1] == b || tu[2] == b {
                    adj.push(u);
                }
            }
        }
        off[ti + 1] = adj.len() as u32;
    }
    Csr { off, adj, w: Vec::new() }
}
