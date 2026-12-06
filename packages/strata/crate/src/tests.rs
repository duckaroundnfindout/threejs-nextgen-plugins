//! Builder / runtime invariant tests. Run with `cargo test -p nextgen-strata --release`.

use crate::dag::{build, BuildOptions, Built, NONE};
use crate::format::serialize;
use crate::gen::generate;
use crate::runtime::{select, Frame, RtAsset, RtBatch, SEL_MAIN};
use crate::weld::SourceMesh;
use std::collections::HashMap;

fn build_gen(kind: u32, seed: u32, tris: u32, uv_seams: bool) -> (Built, RtAsset) {
    build_gen_seams(kind, seed, tris, if uv_seams { 1 } else { 0 })
}

/// seams: 0 none, 1 pathological (new uv island every 64 triangles), 2 cube-map islands
fn build_gen_seams(kind: u32, seed: u32, tris: u32, seams: u32) -> (Built, RtAsset) {
    let uv_seams = seams != 0;
    let m = generate(kind, seed, tris);
    let uvs_split;
    let (positions, normals, indices, uvs) = if uv_seams {
        // un-index every triangle's corners into per-face-quad vertices with distinct uvs so
        // that every few triangles an attribute seam appears (stress test for wedge handling)
        let mut p = Vec::new();
        let mut n = Vec::new();
        let mut uv = Vec::new();
        let mut idx = Vec::new();
        let mut map: HashMap<(u32, u32), u32> = HashMap::new();
        let (mut ymin, mut ymax) = (f32::MAX, f32::MIN);
        for v in m.positions.chunks_exact(3) {
            ymin = ymin.min(v[1]);
            ymax = ymax.max(v[1]);
        }
        let center_y = (ymin + ymax) * 0.5;
        for (ti, t) in m.indices.chunks_exact(3).enumerate() {
            let island = if seams == 1 {
                (ti / 64) as u32 // uv island id: changes every 64 triangles
            } else {
                // cube-map style unwrap: island = dominant axis of the face normal
                let pa = |k: usize| [m.positions[t[k] as usize * 3], m.positions[t[k] as usize * 3 + 1], m.positions[t[k] as usize * 3 + 2]];
                let c = [(pa(0)[0] + pa(1)[0] + pa(2)[0]) / 3.0, (pa(0)[1] + pa(1)[1] + pa(2)[1]) / 3.0 - center_y, (pa(0)[2] + pa(1)[2] + pa(2)[2]) / 3.0];
                let n = [c[0], c[1] * 0.4, c[2]];
                let ax = if n[0].abs() >= n[1].abs() && n[0].abs() >= n[2].abs() { 0 } else if n[1].abs() >= n[2].abs() { 1 } else { 2 };
                (ax * 2 + (n[ax] < 0.0) as usize) as u32
            };
            for &v in t {
                let key = (v, island);
                let id = *map.entry(key).or_insert_with(|| {
                    let id = (p.len() / 3) as u32;
                    p.extend_from_slice(&m.positions[v as usize * 3..v as usize * 3 + 3]);
                    n.extend_from_slice(&m.normals[v as usize * 3..v as usize * 3 + 3]);
                    uv.push(island as f32);
                    uv.push(v as f32 * 1e-3);
                    id
                });
                idx.push(id);
            }
        }
        uvs_split = uv;
        (p, n, idx, Some(uvs_split.as_slice()))
    } else {
        (m.positions.clone(), m.normals.clone(), m.indices.clone(), None)
    };
    let src = SourceMesh { positions: &positions, normals: Some(&normals), uvs, colors: None, indices: &indices };
    let b = build(&src, BuildOptions::default());
    let blob = serialize(&b);
    let a = RtAsset::parse(&blob).expect("parse");
    (b, a)
}

fn group_of_clusters(a: &RtAsset) -> Vec<u32> {
    let mut g = vec![NONE; a.nc];
    for gi in 0..a.ng {
        for c in a.gmstart[gi]..a.gmstart[gi] + a.gmcount[gi] {
            assert_eq!(g[c as usize], NONE, "cluster in two groups");
            g[c as usize] = gi as u32;
        }
    }
    assert!(g.iter().all(|&x| x != NONE), "cluster without parent group");
    g
}

fn frame(cam: [f32; 3], tau: f32, hyst: f32) -> Frame {
    let mut id = [0f32; 16];
    id[0] = 1.0;
    id[5] = 1.0;
    id[10] = 1.0;
    id[15] = 1.0;
    Frame { view_proj: id, cam, k: 935.0, tau, hyst, ortho: false, object: id, shadow_vp: None, shadow_tau: 0.0, slack: 0.0 }
}

fn run_cut(a: &RtAsset, b: &mut RtBatch, f: &Frame) -> Vec<u32> {
    select(a, b, f, SEL_MAIN);
    let mut v = b.main.cluster.clone();
    v.sort_unstable();
    v
}

/// Reference (flat, brute force, no hysteresis) cut predicate.
fn reference_cut(a: &RtAsset, parent: &[u32], f: &Frame) -> Vec<u32> {
    let coll = |g: u32| -> bool {
        if g == NONE {
            return true;
        }
        let g = g as usize;
        let dx = a.gx[g] - f.cam[0];
        let dy = a.gy[g] - f.cam[1];
        let dz = a.gz[g] - f.cam[2];
        let d = ((dx * dx + dy * dy + dz * dz).sqrt() - a.gr[g]).max(0.0);
        a.gerr[g] * f.k <= f.tau * d
    };
    (0..a.nc as u32).filter(|&c| coll(a.cself[c as usize]) && !coll(parent[c as usize])).collect()
}

/// Directed-edge census of a cut in position space. Returns (edges seen twice in the same
/// direction, unmatched directed edges).
fn edge_census(b: &Built, a: &RtAsset, cut: &[u32]) -> (usize, Vec<([i16; 3], [i16; 3])>) {
    let key = |v: u32| {
        let p = b.positions[v as usize];
        [p[0], p[1], p[2]]
    };
    let mut dir: HashMap<([i16; 3], [i16; 3]), u32> = HashMap::new();
    for &c in cut {
        let s = a.istart[c as usize] as usize;
        let n = a.icount[c as usize] as usize;
        for t in b.indices[s..s + n].chunks_exact(3) {
            for e in 0..3 {
                let k = (key(t[e]), key(t[(e + 1) % 3]));
                *dir.entry(k).or_insert(0) += 1;
            }
        }
    }
    let dup = dir.values().filter(|&&n| n > 1).count();
    let unmatched: Vec<_> = dir.keys().filter(|(x, y)| !dir.contains_key(&(*y, *x))).cloned().collect();
    (dup, unmatched)
}

fn cut_tris(a: &RtAsset, cut: &[u32]) -> u64 {
    cut.iter().map(|&c| a.icount[c as usize] as u64 / 3).sum()
}

#[test]
fn dag_monotone_and_nested() {
    let (b, a) = build_gen(0, 7, 60_000, false);
    let parent = group_of_clusters(&a);
    let mut checked = 0;
    for c in 0..a.nc {
        let g = parent[c] as usize;
        let h = a.cself[c];
        if h == NONE {
            assert_eq!(a.level[c], 0);
            continue;
        }
        let h = h as usize;
        // strict error monotonicity
        assert!(a.gerr[g] > a.gerr[h], "err not monotone: parent {} child {}", a.gerr[g], a.gerr[h]);
        // sphere nesting
        let d = ((a.gx[g] - a.gx[h]).powi(2) + (a.gy[g] - a.gy[h]).powi(2) + (a.gz[g] - a.gz[h]).powi(2)).sqrt();
        assert!(d + a.gr[h] <= a.gr[g] * (1.0 + 1e-6), "sphere not nested");
        checked += 1;
    }
    assert!(checked > 0);
    // the DAG must actually reduce: roots far smaller than the source
    println!("stats: {:?}", b.stats);
    assert!(b.stats.root_triangles * 20 < b.stats.welded_triangles, "DAG did not reduce enough: {:?}", b.stats);
    assert!(b.stats.max_level >= 4);
}

#[test]
fn cut_is_watertight_and_matches_reference() {
    let (b, a) = build_gen(0, 3, 50_000, false);
    let parent = group_of_clusters(&a);
    let mut batch = RtBatch::new(0, a.ng, 1);
    // finest: tau ~ 0 -> exactly level 0
    let f0 = frame([0.0, 0.5, 30.0], 1e-9, 1.0);
    let cut0 = run_cut(&a, &mut batch, &f0);
    assert!(cut0.iter().all(|&c| a.level[c as usize] == 0));
    assert_eq!(cut_tris(&a, &cut0), b.stats.welded_triangles as u64);
    for (cam, tau) in [
        ([0.0, 0.5, 30.0], 1e-9),
        ([0.0, 0.5, 3.0], 1.0),
        ([2.0, 1.0, 1.5], 0.5),
        ([0.0, 0.5, 8.0], 1.0),
        ([0.0, 3.0, 40.0], 2.0),
        ([0.0, 0.5, 400.0], 1.0),
        ([0.0, 0.5, 1e6], 1.0),
        ([0.3, 0.6, 0.1], 1.0), // camera inside the rock
    ] {
        let f = frame(cam, tau, 1.0);
        let got = run_cut(&a, &mut batch, &f);
        let want = reference_cut(&a, &parent, &f);
        assert_eq!(got, want, "BVH selection differs from reference predicate at cam {:?}", cam);
        let (dup, unmatched) = edge_census(&b, &a, &got);
        assert_eq!(dup, 0, "overlapping triangles in cut at {:?}", cam);
        assert!(unmatched.is_empty(), "crack: {} unmatched edges at {:?} tau {}", unmatched.len(), cam, tau);
        println!("cam {:?} tau {} -> {} clusters, {} tris", cam, tau, got.len(), cut_tris(&a, &got));
    }
}

#[test]
fn coarse_shadow_cut_is_watertight_and_coarser() {
    let (b, a) = build_gen(0, 5, 50_000, false);
    let parent = group_of_clusters(&a);
    let mut batch = RtBatch::new(0, a.ng, 1);
    for (cam, tau, ts) in [([0.0, 0.5, 3.0], 1.0, 3.0), ([2.0, 1.0, 1.5], 0.5, 2.0), ([0.0, 0.5, 12.0], 1.0, 4.0)] {
        let mut f = frame(cam, tau, 1.2);
        f.shadow_tau = ts;
        // run twice so hysteresis state is live
        select(&a, &mut batch, &f, SEL_MAIN | crate::runtime::SEL_SHADOW);
        select(&a, &mut batch, &f, SEL_MAIN | crate::runtime::SEL_SHADOW);
        let mut sh = batch.shadow.cluster.clone();
        sh.sort_unstable();
        let mut f2 = f;
        f2.tau = ts;
        assert_eq!(sh, reference_cut(&a, &parent, &f2), "shadow cut != reference at tau {ts}");
        let (dup, unmatched) = edge_census(&b, &a, &sh);
        assert_eq!(dup, 0);
        assert!(unmatched.is_empty(), "crack in shadow cut");
        assert!(batch.shadow.tris <= batch.main.tris, "shadow cut finer than main");
        println!("main {} tris, shadow {} tris", batch.main.tris, batch.shadow.tris);
    }
    // main frustum = a thin slab |4x| <= 1, shadows unculled: shadow-only subtrees take the
    // coarser shadow LOD cull and the shadow cut must still be complete and watertight
    let mut f = frame([0.0, 0.5, 3.0], 1.0, 1.2);
    f.view_proj[0] = 4.0;
    f.shadow_tau = 3.0;
    for _ in 0..2 {
        select(&a, &mut batch, &f, SEL_MAIN | crate::runtime::SEL_SHADOW | crate::runtime::SEL_FRUSTUM);
    }
    let mut sh = batch.shadow.cluster.clone();
    sh.sort_unstable();
    let mut f2 = f;
    f2.tau = 3.0;
    assert_eq!(sh, reference_cut(&a, &parent, &f2), "frustum-split shadow cut != reference");
    let (dup, unmatched) = edge_census(&b, &a, &sh);
    assert_eq!(dup, 0);
    assert!(unmatched.is_empty());
    assert!(!batch.main.cluster.is_empty() && batch.main.cluster.len() < reference_cut(&a, &parent, &f).len());
}

#[test]
fn hysteresis_cut_stays_watertight_along_a_path() {
    let (b, a) = build_gen(1, 11, 40_000, false);
    let mut batch = RtBatch::new(0, a.ng, 1);
    let mut prev_n = 0usize;
    let mut changes = 0;
    for i in 0..240 {
        let t = i as f32 / 239.0;
        // fly in and out with a small jitter so the band gets exercised
        let dist = 0.6 + 25.0 * (1.0 - (t * core::f32::consts::TAU).cos()) * 0.5 + 0.03 * ((i as f32) * 1.7).sin();
        let ang = t * 5.0;
        let f = frame([dist * ang.cos(), 1.9 + 0.5 * ang.sin(), dist * ang.sin()], 1.0, 1.25);
        let cut = run_cut(&a, &mut batch, &f);
        let (dup, unmatched) = edge_census(&b, &a, &cut);
        assert_eq!(dup, 0, "overlap at frame {i}");
        assert!(unmatched.is_empty(), "crack at frame {i}: {} edges", unmatched.len());
        if cut.len() != prev_n {
            changes += 1;
        }
        prev_n = cut.len();
    }
    assert!(changes > 10, "cut never changed?");
}

#[test]
fn open_terrain_borders() {
    let (b, a) = build_gen(3, 5, 40_000, false);
    let mut batch = RtBatch::new(0, a.ng, 1);
    for (cam, tau) in [([0.0, 0.4, 0.0], 1e-9), ([0.0, 0.5, 2.0], 1.0), ([0.0, 2.0, 6.0], 1.0), ([0.0, 0.0, 1e5], 1.0)] {
        let f = frame(cam, tau, 1.0);
        let cut = run_cut(&a, &mut batch, &f);
        let (dup, unmatched) = edge_census(&b, &a, &cut);
        assert_eq!(dup, 0);
        // every unmatched edge must lie on the tile rim (|x| or |z| == 1 in quantised space)
        for (p, q) in &unmatched {
            let on_rim = |v: &[i16; 3]| v[0].abs() >= 32760 || v[2].abs() >= 32760;
            assert!(on_rim(p) && on_rim(q), "interior crack in terrain at {:?}: {:?} {:?}", cam, p, q);
        }
        assert!(!unmatched.is_empty());
    }
    assert!(b.stats.root_triangles * 10 < b.stats.welded_triangles, "{:?}", b.stats);
}

#[test]
fn torus_and_seams_watertight() {
    for (kind, seams) in [(2u32, 0u32), (0, 1), (0, 2), (1, 2)] {
        let (b, a) = build_gen_seams(kind, 9, 30_000, seams);
        let mut batch = RtBatch::new(0, a.ng, 1);
        for (cam, tau) in [([0.0, 1.2, 4.0], 1.0), ([0.0, 1.2, 20.0], 1.0), ([0.0, 0.0, 1e5], 1.0)] {
            let f = frame(cam, tau, 1.0);
            let cut = run_cut(&a, &mut batch, &f);
            let (dup, unmatched) = edge_census(&b, &a, &cut);
            assert_eq!(dup, 0, "kind {kind} seams {seams}");
            assert!(unmatched.is_empty(), "kind {kind} seams {seams}: {} unmatched", unmatched.len());
        }
        println!("kind {kind} seams {seams}: {:?}", b.stats);
        if seams != 1 {
            assert!(b.stats.root_triangles * 8 < b.stats.welded_triangles, "kind {kind} seams {seams} stalled: {:?}", b.stats);
        }
    }
}

#[test]
fn garbage_input_does_not_crash() {
    // two tetrahedra sharing an edge (non-manifold), a duplicate, a degenerate, a flipped twin,
    // an out-of-range index and a NaN vertex
    let positions: Vec<f32> = vec![
        0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, // tet A
        1.0, 1.0, 1.0, -1.0, -1.0, 0.5, f32::NAN, 0.0, 0.0,
    ];
    let indices: Vec<u32> = vec![
        0, 2, 1, 0, 1, 3, 0, 3, 2, 1, 2, 3, // tet A
        0, 1, 4, 1, 0, 5, 0, 1, 4, // second fan on edge 0-1 + duplicate
        2, 2, 3, // degenerate
        1, 0, 4, // flipped twin
        0, 1, 99, // out of range
        6, 1, 2, // NaN vertex
    ];
    let src = SourceMesh { positions: &positions, normals: None, uvs: None, colors: None, indices: &indices };
    let b = build(&src, BuildOptions::default());
    let blob = serialize(&b);
    let a = RtAsset::parse(&blob).unwrap();
    let mut batch = RtBatch::new(0, a.ng, 1);
    let cut = run_cut(&a, &mut batch, &frame([0.0, 0.0, 5.0], 1.0, 1.0));
    assert!(!cut.is_empty());
    // empty input
    let src = SourceMesh { positions: &[], normals: None, uvs: None, colors: None, indices: &[] };
    let b = build(&src, BuildOptions::default());
    let blob = serialize(&b);
    let a = RtAsset::parse(&blob).unwrap();
    let mut batch = RtBatch::new(0, a.ng, 1);
    assert!(run_cut(&a, &mut batch, &frame([0.0, 0.0, 5.0], 1.0, 1.0)).is_empty());
    // a big, noisy random triangle soup
    let mut s = 12345u32;
    let mut rnd = || {
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        (s % 10000) as f32 / 10000.0
    };
    let positions: Vec<f32> = (0..3000 * 3).map(|_| rnd()).collect();
    let indices: Vec<u32> = (0..20000 * 3).map(|_| (rnd() * 3000.0) as u32).collect();
    let src = SourceMesh { positions: &positions, normals: None, uvs: None, colors: None, indices: &indices };
    let b = build(&src, BuildOptions::default());
    let a = RtAsset::parse(&serialize(&b)).unwrap();
    let parent = group_of_clusters(&a);
    let f = frame([0.5, 0.5, 3.0], 1.0, 1.0);
    let mut batch = RtBatch::new(0, a.ng, 1);
    assert_eq!(run_cut(&a, &mut batch, &f), reference_cut(&a, &parent, &f));
}

#[test]
fn serialize_roundtrip() {
    let (b, a) = build_gen(0, 1, 20_000, false);
    assert_eq!(a.nc, b.c_bounds.len());
    assert_eq!(a.ng, b.g_err.len());
    let blob = serialize(&b);
    let r = crate::format::Reader::new(&blob).unwrap();
    assert_eq!(r.stats().clusters, b.stats.clusters);
    assert_eq!(r.hdr[crate::format::w::TOTAL] as usize, blob.len());
    let total: u64 = (0..a.nc).map(|c| a.icount[c] as u64).sum();
    assert_eq!(total as usize, b.indices.len());
}

#[test]
#[ignore]
fn perf_build_large() {
    for &n in &[1_000_000u32, 4_000_000] {
        let t0 = std::time::Instant::now();
        let m = generate(0, 42, n);
        let tg = t0.elapsed();
        let src = SourceMesh { positions: &m.positions, normals: Some(&m.normals), uvs: None, colors: Some(&m.colors), indices: &m.indices };
        let t1 = std::time::Instant::now();
        let b = build(&src, BuildOptions::default());
        let tb = t1.elapsed();
        println!("gen {:?}  build {:?}  {:?}", tg, tb, b.stats);
    }
}

