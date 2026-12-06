//! Strata — virtualized micro-polygon geometry (cluster-DAG continuous LOD) for three.js.
//!
//! Raw WebAssembly module (no wasm-bindgen). JS talks to it through `extern "C"` exports and
//! views into linear memory. The same module serves two roles:
//! * **builder** (in Web Workers): weld, cluster, build the DAG, serialise a `.strata` blob;
//! * **runtime** (main thread): per-frame SIMD cut selection into multi-draw lists.

pub mod dag;
pub mod format;
pub mod gen;
pub mod math;
pub mod partition;
pub mod runtime;
pub mod simd;
pub mod simplify;
pub mod weld;

#[cfg(test)]
mod tests;

use core::ptr::addr_of_mut;
use runtime::{Frame, RtAsset, RtBatch};

/// Allocate `size` bytes inside wasm linear memory; JS writes inputs here.
#[no_mangle]
pub extern "C" fn alloc(size: usize) -> *mut u8 {
    let mut v = Vec::<u8>::with_capacity(size.max(1));
    let p = v.as_mut_ptr();
    core::mem::forget(v);
    p
}

/// Free a block previously returned by `alloc` (same `size`).
#[no_mangle]
pub unsafe extern "C" fn dealloc(ptr: *mut u8, size: usize) {
    drop(Vec::from_raw_parts(ptr, 0, size.max(1)));
}

struct Globals {
    assets: Vec<Option<Box<RtAsset>>>,
    batches: Vec<Option<Box<RtBatch>>>,
    frame: [f32; 64],
    out: [u32; 16],
    blob: Option<Vec<u8>>,
    gen: Option<gen::GenMesh>,
}

static mut G: Option<Globals> = None;

fn g() -> &'static mut Globals {
    unsafe {
        (*addr_of_mut!(G)).get_or_insert_with(|| Globals {
            assets: Vec::new(),
            batches: Vec::new(),
            frame: [0.0; 64],
            out: [0; 16],
            blob: None,
            gen: None,
        })
    }
}

/// Pointer to a 16 x u32 scratch block used to return multiple values.
#[no_mangle]
pub extern "C" fn out_ptr() -> *const u32 {
    g().out.as_ptr()
}

// ------------------------------------------------------------------------------------------
// builder
// ------------------------------------------------------------------------------------------

/// Build a `.strata` blob. Pointers of 0 mean "attribute absent". Colours are unorm8 x4.
/// On success returns 1 and out[0..2] = (blob ptr, blob len); out[2..] = stats.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn build(
    pos: *const f32,
    nverts: usize,
    idx: *const u32,
    nidx: usize,
    nrm: *const f32,
    uv: *const f32,
    col: *const u8,
    cluster_size: u32,
    group_size: u32,
) -> u32 {
    let positions = core::slice::from_raw_parts(pos, nverts * 3);
    let indices = core::slice::from_raw_parts(idx, nidx);
    let normals = if nrm.is_null() { None } else { Some(core::slice::from_raw_parts(nrm, nverts * 3)) };
    let uvs = if uv.is_null() { None } else { Some(core::slice::from_raw_parts(uv, nverts * 2)) };
    let colors = if col.is_null() { None } else { Some(core::slice::from_raw_parts(col, nverts * 4)) };
    let src = weld::SourceMesh { positions, normals, uvs, colors, indices };
    let mut opts = dag::BuildOptions::default();
    if cluster_size >= 16 {
        opts.cluster_size = cluster_size as usize;
    }
    if group_size >= 2 {
        opts.group_size = group_size as usize;
    }
    let built = dag::build(&src, opts);
    let blob = format::serialize(&built);
    drop(built);
    let gl = g();
    gl.out[0] = blob.as_ptr() as u32;
    gl.out[1] = blob.len() as u32;
    gl.blob = Some(blob);
    1
}

#[no_mangle]
pub extern "C" fn blob_free() {
    g().blob = None;
}

/// Generate a procedural mesh. out = [pos ptr, nverts, idx ptr, nidx, nrm ptr, col ptr, uv ptr (0 = none)].
#[no_mangle]
pub extern "C" fn generate(kind: u32, seed: u32, target_tris: u32) -> u32 {
    let m = gen::generate(kind, seed, target_tris);
    let gl = g();
    gl.out[0] = m.positions.as_ptr() as u32;
    gl.out[1] = (m.positions.len() / 3) as u32;
    gl.out[2] = m.indices.as_ptr() as u32;
    gl.out[3] = m.indices.len() as u32;
    gl.out[4] = m.normals.as_ptr() as u32;
    gl.out[5] = m.colors.as_ptr() as u32;
    gl.out[6] = m.uvs.as_ref().map(|u| u.as_ptr() as u32).unwrap_or(0);
    gl.gen = Some(m);
    1
}

#[no_mangle]
pub extern "C" fn generate_free() {
    g().gen = None;
}

/// 64-bit hash of a byte range, mixed into `seed_lo/hi`; result in out[0], out[1].
#[no_mangle]
pub unsafe extern "C" fn hash64(ptr: *const u8, len: usize, seed_lo: u32, seed_hi: u32) {
    let s = core::slice::from_raw_parts(ptr, len);
    let mut h = ((seed_hi as u64) << 32 | seed_lo as u64) ^ 0x9E37_79B9_7F4A_7C15 ^ (len as u64).wrapping_mul(0xFF51_AFD7_ED55_8CCD);
    let mut chunks = s.chunks_exact(8);
    for c in &mut chunks {
        let w = u64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]);
        h = (h ^ w.wrapping_mul(0x87C3_7B91_1142_53D5)).rotate_left(31).wrapping_mul(0x4CF5_AD43_2745_937F);
    }
    for &b in chunks.remainder() {
        h = (h ^ b as u64).wrapping_mul(0x0000_0100_0000_01B3);
    }
    h ^= h >> 33;
    h = h.wrapping_mul(0xFF51_AFD7_ED55_8CCD);
    h ^= h >> 33;
    let gl = g();
    gl.out[0] = h as u32;
    gl.out[1] = (h >> 32) as u32;
}

// ------------------------------------------------------------------------------------------
// runtime
// ------------------------------------------------------------------------------------------

/// Parse the selection part of a blob (bytes [0, sel_end)). Returns asset id or -1.
#[no_mangle]
pub unsafe extern "C" fn rt_asset_load(ptr: *const u8, len: usize) -> i32 {
    let bytes = core::slice::from_raw_parts(ptr, len);
    match RtAsset::parse(bytes) {
        Some(a) => {
            let gl = g();
            let id = gl.assets.iter().position(|x| x.is_none()).unwrap_or_else(|| {
                gl.assets.push(None);
                gl.assets.len() - 1
            });
            gl.assets[id] = Some(Box::new(a));
            id as i32
        }
        None => -1,
    }
}

#[no_mangle]
pub extern "C" fn rt_asset_free(id: u32) {
    if let Some(a) = g().assets.get_mut(id as usize) {
        *a = None;
    }
}

#[no_mangle]
pub extern "C" fn rt_batch_new(asset: u32, count: u32) -> i32 {
    let gl = g();
    let ng = match gl.assets.get(asset as usize) {
        Some(Some(a)) => a.ng,
        _ => return -1,
    };
    let b = RtBatch::new(asset, ng, count as usize);
    let id = gl.batches.iter().position(|x| x.is_none()).unwrap_or_else(|| {
        gl.batches.push(None);
        gl.batches.len() - 1
    });
    gl.batches[id] = Some(Box::new(b));
    id as i32
}

#[no_mangle]
pub extern "C" fn rt_batch_resize(id: u32, count: u32) {
    let gl = g();
    if let Some(Some(b)) = gl.batches.get_mut(id as usize) {
        if let Some(Some(a)) = gl.assets.get(b.asset as usize) {
            b.resize(a.ng, count as usize);
        }
    }
}

#[no_mangle]
pub extern "C" fn rt_batch_free(id: u32) {
    if let Some(b) = g().batches.get_mut(id as usize) {
        *b = None;
    }
}

/// Pointer to the batch's per-instance local matrices (count x 16 f32). Re-query after resize.
#[no_mangle]
pub extern "C" fn rt_batch_local_ptr(id: u32) -> *mut f32 {
    match g().batches.get_mut(id as usize) {
        Some(Some(b)) => b.local.as_mut_ptr(),
        _ => core::ptr::null_mut(),
    }
}

/// Frame parameter block (64 x f32):
/// [0..16) viewProj, [16..19) camera pos, 19 K, 20 tau, 21 hysteresis ratio, 22 ortho,
/// 23 has-shadow-frustum, [24..40) object matrixWorld, [40..56) shadow camera viewProj,
/// 56 shadow-cut tau (<= tau: shadows share the main cut), 57 camera-motion slack (world units,
/// asynchronous selection; 0 = exact).
#[no_mangle]
pub extern "C" fn rt_frame_ptr() -> *mut f32 {
    g().frame.as_mut_ptr()
}

fn read_frame(f: &[f32; 64]) -> Frame {
    let mut vp = [0f32; 16];
    vp.copy_from_slice(&f[0..16]);
    let mut obj = [0f32; 16];
    obj.copy_from_slice(&f[24..40]);
    let shadow_vp = if f[23] != 0.0 {
        let mut s = [0f32; 16];
        s.copy_from_slice(&f[40..56]);
        Some(s)
    } else {
        None
    };
    Frame { view_proj: vp, cam: [f[16], f[17], f[18]], k: f[19], tau: f[20], hyst: f[21], ortho: f[22] != 0.0, object: obj, shadow_vp, shadow_tau: f[56], slack: f[57] }
}

/// Select the cut for every instance of a batch. Returns the main draw count.
#[no_mangle]
pub extern "C" fn rt_select(batch: u32, flags: u32, brute: u32) -> u32 {
    let gl = g();
    let frame = read_frame(&gl.frame);
    let b = match gl.batches.get_mut(batch as usize) {
        Some(Some(b)) => b,
        _ => return 0,
    };
    let a = match gl.assets.get(b.asset as usize) {
        Some(Some(a)) => a,
        _ => return 0,
    };
    if brute != 0 {
        runtime::select_bruteforce(a, b, flags);
    } else {
        runtime::select(a, b, &frame, flags);
    }
    b.main.starts.len() as u32
}

/// out = [starts ptr, counts ptr, inst ptr, cluster ptr, draws, tris (lo), tris (hi), clusters,
///        nodes visited, instances visible]
#[no_mangle]
pub extern "C" fn rt_list(batch: u32, which: u32) -> *const u32 {
    let gl = g();
    if let Some(Some(b)) = gl.batches.get(batch as usize) {
        let l = if which == 0 { &b.main } else { &b.shadow };
        gl.out[0] = l.starts.as_ptr() as u32;
        gl.out[1] = l.counts.as_ptr() as u32;
        gl.out[2] = l.inst.as_ptr() as u32;
        gl.out[3] = l.cluster.as_ptr() as u32;
        gl.out[4] = l.starts.len() as u32;
        gl.out[5] = l.tris as u32;
        gl.out[6] = (l.tris >> 32) as u32;
        gl.out[7] = l.clusters;
        gl.out[8] = b.nodes_visited;
        gl.out[9] = b.instances_visible;
        gl.out[10] = l.starts.capacity() as u32;
        gl.out[11] = l.counts.capacity() as u32;
    } else {
        gl.out[..12].fill(0);
    }
    gl.out.as_ptr()
}
