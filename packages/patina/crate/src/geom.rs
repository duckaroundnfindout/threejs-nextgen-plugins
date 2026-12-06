//! Per-vertex convexity / cavity for indexed meshes (edge wear and crevice dirt on smooth,
//! well-tessellated models such as GLB cars). Positions are welded first, so split normals at
//! hard edges still see their neighbours across the edge.
//!
//! Estimate per welded vertex i: k_i = mean over 1-ring neighbours j of n_i · (p_i - p_j) / |p_i - p_j|²
//! (a discrete mean-curvature proxy, positive on convex features), then smoothed once and mapped
//! to [0,1] with `radius` (the feature size that should read as fully convex).

use std::collections::HashMap;

pub fn curvature(p: &[f32], nrm: &[f32], idx: &[u32], radius: f32, out: &mut [f32]) {
    let nv = p.len() / 3;
    // weld
    let q = 1e-4f32;
    let mut map: HashMap<(i32, i32, i32), u32> = HashMap::with_capacity(nv);
    let mut weld = vec![0u32; nv];
    let mut wp: Vec<[f32; 3]> = Vec::new();
    for i in 0..nv {
        let key = ((p[i * 3] / q).round() as i32, (p[i * 3 + 1] / q).round() as i32, (p[i * 3 + 2] / q).round() as i32);
        let id = *map.entry(key).or_insert_with(|| {
            wp.push([p[i * 3], p[i * 3 + 1], p[i * 3 + 2]]);
            (wp.len() - 1) as u32
        });
        weld[i] = id;
    }
    let nw = wp.len();
    // area-weighted face normals accumulated on welded vertices
    let mut wn = vec![[0f32; 3]; nw];
    let mut adj: Vec<Vec<u32>> = vec![Vec::new(); nw];
    for t in 0..idx.len() / 3 {
        let a = weld[idx[t * 3] as usize] as usize;
        let b = weld[idx[t * 3 + 1] as usize] as usize;
        let c = weld[idx[t * 3 + 2] as usize] as usize;
        let e1 = [wp[b][0] - wp[a][0], wp[b][1] - wp[a][1], wp[b][2] - wp[a][2]];
        let e2 = [wp[c][0] - wp[a][0], wp[c][1] - wp[a][1], wp[c][2] - wp[a][2]];
        let n = [e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]];
        for &v in [a, b, c].iter() {
            for k in 0..3 {
                wn[v][k] += n[k];
            }
        }
        for (x, y) in [(a, b), (b, c), (c, a)] {
            if x != y {
                if !adj[x].contains(&(y as u32)) {
                    adj[x].push(y as u32);
                }
                if !adj[y].contains(&(x as u32)) {
                    adj[y].push(x as u32);
                }
            }
        }
    }
    let _ = nrm;
    for n in wn.iter_mut() {
        let l = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt().max(1e-12);
        n[0] /= l;
        n[1] /= l;
        n[2] /= l;
    }
    let mut k = vec![0f32; nw];
    for i in 0..nw {
        let mut s = 0.0;
        let mut c = 0.0;
        for &j in adj[i].iter() {
            let j = j as usize;
            let d = [wp[i][0] - wp[j][0], wp[i][1] - wp[j][1], wp[i][2] - wp[j][2]];
            let l2 = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).max(1e-12);
            s += (wn[i][0] * d[0] + wn[i][1] * d[1] + wn[i][2] * d[2]) / l2;
            c += 1.0;
        }
        k[i] = if c > 0.0 { s / c } else { 0.0 };
    }
    // one smoothing pass
    let mut ks = k.clone();
    for i in 0..nw {
        let mut s = k[i];
        let mut c = 1.0;
        for &j in adj[i].iter() {
            s += k[j as usize];
            c += 1.0;
        }
        ks[i] = s / c;
    }
    for i in 0..nv {
        let v = ks[weld[i] as usize] * radius;
        out[i * 2] = v.max(0.0).min(1.0);
        out[i * 2 + 1] = (-v).max(0.0).min(1.0);
    }
}
