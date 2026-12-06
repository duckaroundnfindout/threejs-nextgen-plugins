//! Quadric-error half-edge-collapse simplifier for skinned meshes.
//!
//! * Vertices are welded by position + skin signature into "position vertices" (pv). The
//!   original vertices sharing a pv are its *wedges* (seam duplicates with different normal /
//!   uv / colour). Wedges whose attributes are within tolerance are grouped first (this is how
//!   far LODs relax hard normal edges).
//! * Every collapse moves pv `a` onto an existing pv `b` (half-edge collapse), so attributes
//!   including skin indices/weights are never interpolated: no candy-wrapper weights.
//! * Seams are respected by a *wedge mapping*: each wedge of `a` must map to a unique wedge of
//!   `b` through the triangles that share edge a-b. Seam corners (3+ wedges) are thus locked and
//!   seam vertices can only slide along their seam.
//! * Borders are preserved with perpendicular boundary quadrics and may only collapse along the
//!   border; flips and non-manifold collapses (link condition) are rejected; collapses across
//!   different dominant joints are penalised so limbs keep their own vertices.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};

#[derive(Clone, Copy, Default)]
struct Quadric([f64; 10]);

impl Quadric {
    fn plane(a: f64, b: f64, c: f64, d: f64, w: f64) -> Quadric {
        Quadric([
            a * a * w,
            a * b * w,
            a * c * w,
            a * d * w,
            b * b * w,
            b * c * w,
            b * d * w,
            c * c * w,
            c * d * w,
            d * d * w,
        ])
    }
    fn add(&mut self, o: &Quadric) {
        for i in 0..10 {
            self.0[i] += o.0[i];
        }
    }
    fn eval(&self, x: f64, y: f64, z: f64) -> f64 {
        let q = &self.0;
        q[0] * x * x
            + 2.0 * q[1] * x * y
            + 2.0 * q[2] * x * z
            + 2.0 * q[3] * x
            + q[4] * y * y
            + 2.0 * q[5] * y * z
            + 2.0 * q[6] * y
            + q[7] * z * z
            + 2.0 * q[8] * z
            + q[9]
    }
}

pub struct SimplifyInput<'a> {
    pub positions: &'a [f32],
    /// Per-vertex attribute vector (`attr_stride` floats, pre-weighted) used to group wedges.
    pub attrs: &'a [f32],
    pub attr_stride: usize,
    /// Wedges are grouped when every attribute component differs by less than this.
    pub attr_tol: f32,
    /// Per-vertex skin signature; only vertices with equal key are welded.
    pub weld_key: &'a [u32],
    /// Per-vertex dominant joint (collapses across joints are penalised).
    pub joint: &'a [u32],
    pub indices: &'a [u32],
    pub target_index_count: usize,
    /// Max collapse error in model units (sqrt of the quadric error).
    pub max_error: f32,
    pub joint_penalty: f32,
    /// Allow collapsing border vertices along their border.
    pub lock_border: bool,
}

pub struct SimplifyOutput {
    pub indices: Vec<u32>,
    pub error: f32,
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

pub fn simplify(inp: &SimplifyInput) -> SimplifyOutput {
    let nv = inp.positions.len() / 3;
    let pos = |v: usize| -> [f64; 3] {
        [
            inp.positions[v * 3] as f64,
            inp.positions[v * 3 + 1] as f64,
            inp.positions[v * 3 + 2] as f64,
        ]
    };

    // ---- 1. weld positions (+ skin key) into pv ids
    let mut pv_of = vec![0u32; nv];
    let mut pv_pos: Vec<[f64; 3]> = Vec::new();
    let mut pv_joint: Vec<u32> = Vec::new();
    {
        let mut map: HashMap<(u32, u32, u32, u32), u32> = HashMap::with_capacity(nv);
        for v in 0..nv {
            let key = (
                inp.positions[v * 3].to_bits(),
                inp.positions[v * 3 + 1].to_bits(),
                inp.positions[v * 3 + 2].to_bits(),
                inp.weld_key.get(v).copied().unwrap_or(0),
            );
            let id = *map.entry(key).or_insert_with(|| {
                pv_pos.push(pos(v));
                pv_joint.push(inp.joint.get(v).copied().unwrap_or(0));
                (pv_pos.len() - 1) as u32
            });
            pv_of[v] = id;
        }
    }
    let npv = pv_pos.len();

    // ---- 2. group wedges with similar attributes (rep = first vertex of the group)
    let mut rep: Vec<u32> = (0..nv as u32).collect();
    {
        let st = inp.attr_stride;
        let mut groups: Vec<Vec<u32>> = vec![Vec::new(); npv];
        for v in 0..nv {
            let p = pv_of[v] as usize;
            let mut found = None;
            for &g in groups[p].iter() {
                let (a, b) = (g as usize * st, v * st);
                let mut same = true;
                for k in 0..st {
                    if (inp.attrs[a + k] - inp.attrs[b + k]).abs() > inp.attr_tol {
                        same = false;
                        break;
                    }
                }
                if same {
                    found = Some(g);
                    break;
                }
            }
            match found {
                Some(g) => rep[v] = g,
                None => groups[p].push(v as u32),
            }
        }
    }

    // ---- 3. triangles in wedge space (drop degenerate)
    let mut tv: Vec<u32> = Vec::with_capacity(inp.indices.len());
    for t in inp.indices.chunks_exact(3) {
        let (a, b, c) = (rep[t[0] as usize], rep[t[1] as usize], rep[t[2] as usize]);
        let (pa, pb, pc) = (pv_of[a as usize], pv_of[b as usize], pv_of[c as usize]);
        if pa == pb || pb == pc || pa == pc {
            continue;
        }
        tv.extend_from_slice(&[a, b, c]);
    }
    let nt = tv.len() / 3;
    let mut alive = vec![true; nt];
    let mut live_tris = nt;
    let mut vt: Vec<Vec<u32>> = vec![Vec::new(); npv];
    for t in 0..nt {
        for k in 0..3 {
            vt[pv_of[tv[t * 3 + k] as usize] as usize].push(t as u32);
        }
    }

    // ---- 4. quadrics
    let mut q = vec![Quadric::default(); npv];
    for t in 0..nt {
        let p0 = pv_pos[pv_of[tv[t * 3] as usize] as usize];
        let p1 = pv_pos[pv_of[tv[t * 3 + 1] as usize] as usize];
        let p2 = pv_pos[pv_of[tv[t * 3 + 2] as usize] as usize];
        let n = cross(sub(p1, p0), sub(p2, p0));
        let len = dot(n, n).sqrt();
        if len < 1e-20 {
            continue;
        }
        let nn = [n[0] / len, n[1] / len, n[2] / len];
        let area = len * 0.5;
        let pq = Quadric::plane(nn[0], nn[1], nn[2], -dot(nn, p0), area);
        for k in 0..3 {
            q[pv_of[tv[t * 3 + k] as usize] as usize].add(&pq);
        }
    }
    // border quadrics: a plane through each border edge, perpendicular to its triangle
    let edge_count =
        |vt: &Vec<Vec<u32>>, tv: &Vec<u32>, alive: &Vec<bool>, a: u32, b: u32| -> u32 {
            let mut c = 0;
            for &t in vt[a as usize].iter() {
                if !alive[t as usize] {
                    continue;
                }
                let t = t as usize;
                for k in 0..3 {
                    if pv_of[tv[t * 3 + k] as usize] == b {
                        c += 1;
                    }
                }
            }
            c
        };
    for t in 0..nt {
        for k in 0..3 {
            let a = pv_of[tv[t * 3 + k] as usize];
            let b = pv_of[tv[t * 3 + (k + 1) % 3] as usize];
            if edge_count(&vt, &tv, &alive, a, b) == 1 {
                let p0 = pv_pos[a as usize];
                let p1 = pv_pos[b as usize];
                let p2 = pv_pos[pv_of[tv[t * 3 + (k + 2) % 3] as usize] as usize];
                let e = sub(p1, p0);
                let n = cross(sub(p1, p0), sub(p2, p0));
                let pn = cross(e, n);
                let l = dot(pn, pn).sqrt();
                if l > 1e-20 {
                    let pn = [pn[0] / l, pn[1] / l, pn[2] / l];
                    let w = dot(e, e) * 4.0;
                    let bq = Quadric::plane(pn[0], pn[1], pn[2], -dot(pn, p0), w);
                    q[a as usize].add(&bq);
                    q[b as usize].add(&bq);
                }
            }
        }
    }

    // ---- 5. candidate heap
    let mut version = vec![0u32; npv];
    let mut dead = vec![false; npv];
    let mut heap: BinaryHeap<Reverse<(u64, u32, u32, u32, u32)>> = BinaryHeap::new();
    let jpen = inp.joint_penalty as f64;
    let cost = |q: &Vec<Quadric>, a: usize, b: usize| -> f64 {
        let mut qq = q[a];
        qq.add(&q[b]);
        let p = pv_pos[b];
        let mut c = qq.eval(p[0], p[1], p[2]).max(0.0);
        if pv_joint[a] != pv_joint[b] {
            let d = sub(pv_pos[a], pv_pos[b]);
            c += jpen * dot(d, d);
        }
        c
    };
    let push = |heap: &mut BinaryHeap<Reverse<(u64, u32, u32, u32, u32)>>,
                q: &Vec<Quadric>,
                version: &Vec<u32>,
                a: usize,
                b: usize| {
        let c = cost(q, a, b);
        heap.push(Reverse((
            c.to_bits(),
            a as u32,
            b as u32,
            version[a],
            version[b],
        )));
    };
    for t in 0..nt {
        for k in 0..3 {
            let a = pv_of[tv[t * 3 + k] as usize] as usize;
            let b = pv_of[tv[t * 3 + (k + 1) % 3] as usize] as usize;
            push(&mut heap, &q, &version, a, b);
            push(&mut heap, &q, &version, b, a);
        }
    }

    let target_tris = inp.target_index_count / 3;
    let max_err2 = (inp.max_error as f64) * (inp.max_error as f64);
    let mut last_err = 0.0f64;
    let mut wmap: Vec<(u32, u32)> = Vec::new();
    let mut nbr_a: Vec<u32> = Vec::new();
    let mut nbr_b: Vec<u32> = Vec::new();

    while live_tris > target_tris {
        let Some(Reverse((cbits, a, b, va, vb))) = heap.pop() else {
            break;
        };
        let (a, b) = (a as usize, b as usize);
        if dead[a] || dead[b] || version[a] != va || version[b] != vb {
            continue;
        }
        let c = f64::from_bits(cbits);
        if c > max_err2 {
            break;
        }
        // ---- validity
        // wedge mapping through triangles sharing a-b
        wmap.clear();
        let mut shared = 0;
        let mut ok = true;
        for &t in vt[a].iter() {
            let t = t as usize;
            if !alive[t] {
                continue;
            }
            let mut wa = u32::MAX;
            let mut wb = u32::MAX;
            for k in 0..3 {
                let w = tv[t * 3 + k];
                let p = pv_of[w as usize] as usize;
                if p == a {
                    wa = w;
                } else if p == b {
                    wb = w;
                }
            }
            if wb == u32::MAX {
                continue;
            }
            shared += 1;
            match wmap.iter().find(|m| m.0 == wa) {
                Some(m) if m.1 != wb => {
                    ok = false;
                    break;
                }
                Some(_) => {}
                None => wmap.push((wa, wb)),
            }
        }
        if !ok || shared == 0 {
            continue;
        }
        // every wedge of a must be mapped
        for &t in vt[a].iter() {
            let t = t as usize;
            if !alive[t] {
                continue;
            }
            for k in 0..3 {
                let w = tv[t * 3 + k];
                if pv_of[w as usize] as usize == a && !wmap.iter().any(|m| m.0 == w) {
                    ok = false;
                }
            }
        }
        if !ok {
            continue;
        }
        // border handling: a border vertex may only move along a border edge
        let ab_count = edge_count(&vt, &tv, &alive, a as u32, b as u32);
        // neighbour sets (for border test + link condition)
        nbr_a.clear();
        nbr_b.clear();
        for (src, dst) in [(a, &mut nbr_a), (b, &mut nbr_b)] {
            for &t in vt[src].iter() {
                let t = t as usize;
                if !alive[t] {
                    continue;
                }
                for k in 0..3 {
                    let p = pv_of[tv[t * 3 + k] as usize];
                    if p as usize != src && !dst.contains(&p) {
                        dst.push(p);
                    }
                }
            }
        }
        let a_border = nbr_a
            .iter()
            .any(|&n| edge_count(&vt, &tv, &alive, a as u32, n) == 1);
        if a_border && (inp.lock_border || ab_count != 1) {
            continue;
        }
        // link condition
        let common = nbr_a.iter().filter(|n| nbr_b.contains(n)).count();
        if common != shared {
            continue;
        }
        // flips
        let pb = pv_pos[b];
        for &t in vt[a].iter() {
            let t = t as usize;
            if !alive[t] {
                continue;
            }
            let ps: [usize; 3] = [
                pv_of[tv[t * 3] as usize] as usize,
                pv_of[tv[t * 3 + 1] as usize] as usize,
                pv_of[tv[t * 3 + 2] as usize] as usize,
            ];
            if ps.contains(&b) {
                continue;
            }
            let p0 = [pv_pos[ps[0]], pv_pos[ps[1]], pv_pos[ps[2]]];
            let mut p1 = p0;
            for k in 0..3 {
                if ps[k] == a {
                    p1[k] = pb;
                }
            }
            let n0 = cross(sub(p0[1], p0[0]), sub(p0[2], p0[0]));
            let n1 = cross(sub(p1[1], p1[0]), sub(p1[2], p1[0]));
            let l0 = dot(n0, n0).sqrt();
            let l1 = dot(n1, n1).sqrt();
            if l1 < 1e-12 * (1.0 + l0) || dot(n0, n1) < 0.25 * l0 * l1 {
                ok = false;
                break;
            }
        }
        if !ok {
            continue;
        }

        // ---- collapse a -> b
        last_err = c;
        let ta: Vec<u32> = vt[a].clone();
        for &t in ta.iter() {
            let tu = t as usize;
            if !alive[tu] {
                continue;
            }
            let has_b = (0..3).any(|k| pv_of[tv[tu * 3 + k] as usize] as usize == b);
            if has_b {
                alive[tu] = false;
                live_tris -= 1;
            } else {
                for k in 0..3 {
                    let w = tv[tu * 3 + k];
                    if pv_of[w as usize] as usize == a {
                        let m = wmap.iter().find(|m| m.0 == w).unwrap();
                        tv[tu * 3 + k] = m.1;
                    }
                }
                vt[b].push(t);
            }
        }
        vt[a].clear();
        vt[b].retain(|&t| alive[t as usize]);
        dead[a] = true;
        let qa = q[a];
        q[b].add(&qa);
        version[b] = version[b].wrapping_add(1);
        // refresh candidates around b
        nbr_b.clear();
        for &t in vt[b].iter() {
            let t = t as usize;
            for k in 0..3 {
                let p = pv_of[tv[t * 3 + k] as usize];
                if p as usize != b && !nbr_b.contains(&p) {
                    nbr_b.push(p);
                }
            }
        }
        for &n in nbr_b.iter() {
            let n = n as usize;
            vt[n].retain(|&t| alive[t as usize]);
            push(&mut heap, &q, &version, b, n);
            push(&mut heap, &q, &version, n, b);
        }
    }

    let mut out = Vec::with_capacity(live_tris * 3);
    for t in 0..nt {
        if alive[t] {
            out.extend_from_slice(&tv[t * 3..t * 3 + 3]);
        }
    }
    SimplifyOutput {
        indices: out,
        error: last_err.sqrt() as f32,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// UV-sphere-ish grid: a (n x n) height-field patch, optionally with a hard seam column.
    fn grid(n: usize, seam: bool) -> (Vec<f32>, Vec<f32>, Vec<u32>) {
        let mut p = Vec::new();
        let mut a = Vec::new();
        let mut idx = Vec::new();
        let mut id = vec![vec![[0u32; 2]; n]; n];
        for j in 0..n {
            for i in 0..n {
                let x = i as f32 / (n - 1) as f32;
                let z = j as f32 / (n - 1) as f32;
                let y = 0.05 * (x * 6.0).sin() * (z * 5.0).cos();
                let v = (p.len() / 3) as u32;
                p.extend_from_slice(&[x, y, z]);
                a.extend_from_slice(&[0.0, 1.0, 0.0]);
                id[j][i] = [v, v];
                if seam && i == n / 2 {
                    let v2 = (p.len() / 3) as u32;
                    p.extend_from_slice(&[x, y, z]);
                    a.extend_from_slice(&[1.0, 0.0, 0.0]);
                    id[j][i][1] = v2;
                }
            }
        }
        for j in 0..n - 1 {
            for i in 0..n - 1 {
                // left side of the seam uses wedge 0 of the seam column, right side wedge 1
                let w = |ii: usize, jj: usize| -> u32 {
                    if ii == n / 2 && i >= n / 2 {
                        id[jj][ii][1]
                    } else {
                        id[jj][ii][0]
                    }
                };
                idx.extend_from_slice(&[w(i, j), w(i, j + 1), w(i + 1, j)]);
                idx.extend_from_slice(&[w(i + 1, j), w(i, j + 1), w(i + 1, j + 1)]);
            }
        }
        (p, a, idx)
    }

    fn run(p: &[f32], a: &[f32], idx: &[u32], target: usize, lock_border: bool) -> SimplifyOutput {
        let nv = p.len() / 3;
        let zeros = vec![0u32; nv];
        simplify(&SimplifyInput {
            positions: p,
            attrs: a,
            attr_stride: 3,
            attr_tol: 1e-3,
            weld_key: &zeros,
            joint: &zeros,
            indices: idx,
            target_index_count: target,
            max_error: 1.0,
            joint_penalty: 0.0,
            lock_border,
        })
    }

    #[test]
    fn reduces_triangle_count() {
        let (p, a, idx) = grid(20, false);
        let out = run(&p, &a, &idx, idx.len() / 4, false);
        assert!(
            out.indices.len() <= idx.len() / 4 + 6,
            "got {} from {}",
            out.indices.len(),
            idx.len()
        );
        assert!(out.indices.len() > 0);
    }

    #[test]
    fn keeps_border_and_seam_intact() {
        let n = 16;
        let (p, a, idx) = grid(n, true);
        let out = run(&p, &a, &idx, idx.len() / 5, true);
        assert!(out.indices.len() < idx.len() / 2);
        // every output vertex on the seam column (x == 0.5ish) must keep its own wedge normal:
        // triangles referencing seam wedge 1 must lie to the right of the seam
        let seam_x = (n / 2) as f32 / (n - 1) as f32;
        for t in out.indices.chunks_exact(3) {
            let has_w1 = t.iter().any(|&v| a[v as usize * 3] == 1.0);
            if has_w1 {
                for &v in t {
                    assert!(
                        p[v as usize * 3] >= seam_x - 1e-5,
                        "seam wedge used on the wrong side"
                    );
                }
            }
        }
        // border is locked: the four corners survive
        let used: std::collections::HashSet<(i32, i32)> = out
            .indices
            .iter()
            .map(|&v| {
                (
                    (p[v as usize * 3] * 1000.0) as i32,
                    (p[v as usize * 3 + 2] * 1000.0) as i32,
                )
            })
            .collect();
        for c in [(0, 0), (1000, 0), (0, 1000), (1000, 1000)] {
            assert!(used.contains(&c), "corner {:?} lost", c);
        }
        // no triangle flipped: input winding (i,j),(i,j+1),(i+1,j) gives +y normals
        let up = out.indices.chunks_exact(3).filter(|t| {
            let v = |k: usize| {
                [
                    p[t[k] as usize * 3] as f64,
                    p[t[k] as usize * 3 + 1] as f64,
                    p[t[k] as usize * 3 + 2] as f64,
                ]
            };
            cross(sub(v(1), v(0)), sub(v(2), v(0)))[1] > 0.0
        });
        assert_eq!(up.count(), out.indices.len() / 3);
    }

    #[test]
    fn respects_joint_weld_key() {
        // two coincident quads bound to different joints must never be welded together
        let p = vec![
            0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0,
            0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0,
        ];
        let a = vec![0.0; 8 * 3];
        let key = vec![0, 0, 0, 0, 1, 1, 1, 1];
        let idx = vec![0, 2, 1, 1, 2, 3, 4, 6, 5, 5, 6, 7];
        let out = simplify(&SimplifyInput {
            positions: &p,
            attrs: &a,
            attr_stride: 3,
            attr_tol: 1e-3,
            weld_key: &key,
            joint: &key,
            indices: &idx,
            target_index_count: 0,
            max_error: 10.0,
            joint_penalty: 1.0,
            lock_border: true,
        });
        for t in out.indices.chunks_exact(3) {
            let k = key[t[0] as usize];
            assert!(t.iter().all(|&v| key[v as usize] == k));
        }
    }
}
