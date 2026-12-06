//! nextgen-horde: crowd simulation, culling/LOD compaction and mesh simplification for the
//! Horde three.js plugin. Raw WebAssembly module (no wasm-bindgen): JS talks to it through the
//! `extern "C"` functions below and typed views into linear memory. Handles are pointers.

pub mod crowd;
pub mod cull;
pub mod grid;
pub mod instances;
pub mod nav;
pub mod rng;
pub mod simd;
pub mod simplify;

use crowd::{ActionDef, Arche, Clip, Crowd, Poi, MAX_ARCH, MAX_LOD};
use cull::Frustum;
use instances::InstanceSet;
use nav::Obstacle;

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

#[inline]
unsafe fn c<'a>(h: *mut Crowd) -> &'a mut Crowd {
    &mut *h
}

// ---------------------------------------------------------------------------------------------
// crowd lifecycle + archetypes
// ---------------------------------------------------------------------------------------------

#[no_mangle]
pub extern "C" fn crowd_new(
    cap: u32,
    min_x: f32,
    min_z: f32,
    max_x: f32,
    max_z: f32,
    cell: f32,
    flow_cell: f32,
) -> *mut Crowd {
    Box::into_raw(Box::new(Crowd::new(
        cap as usize,
        min_x,
        min_z,
        max_x,
        max_z,
        cell,
        flow_cell,
    )))
}

#[no_mangle]
pub unsafe extern "C" fn crowd_free(h: *mut Crowd) {
    drop(Box::from_raw(h));
}

#[no_mangle]
pub unsafe extern "C" fn crowd_params(h: *mut Crowd) -> *mut f32 {
    c(h).params.as_mut_ptr()
}

#[no_mangle]
pub unsafe extern "C" fn crowd_stats(h: *mut Crowd) -> *mut f32 {
    c(h).stats.as_mut_ptr()
}

#[no_mangle]
pub unsafe extern "C" fn crowd_add_arch(h: *mut Crowd) -> i32 {
    let cr = c(h);
    if cr.archs.len() >= MAX_ARCH {
        return -1;
    }
    cr.archs.push(Arche::default());
    (cr.archs.len() - 1) as i32
}

#[no_mangle]
pub unsafe extern "C" fn crowd_arch_clip(
    h: *mut Crowd,
    a: u32,
    start: f32,
    frames: f32,
    dur: f32,
) -> i32 {
    let arch = &mut c(h).archs[a as usize];
    let frames = frames.max(1.0);
    let dur = dur.max(1e-3);
    arch.clips.push(Clip {
        start,
        frames,
        dur,
        fps: frames / dur,
    });
    (arch.clips.len() - 1) as i32
}

#[no_mangle]
pub unsafe extern "C" fn crowd_arch_loco(
    h: *mut Crowd,
    a: u32,
    walk: i32,
    walk_speed: f32,
    run: i32,
    run_speed: f32,
) {
    let arch = &mut c(h).archs[a as usize];
    arch.walk = walk;
    arch.walk_speed = walk_speed.max(0.05);
    arch.run = run;
    arch.run_speed = run_speed.max(arch.walk_speed + 0.1);
}

#[no_mangle]
pub unsafe extern "C" fn crowd_arch_idle(h: *mut Crowd, a: u32, clip: u32) {
    c(h).archs[a as usize].idle.push(clip as u16);
}

#[no_mangle]
pub unsafe extern "C" fn crowd_arch_clear_actions(h: *mut Crowd, a: u32) {
    c(h).archs[a as usize].actions.clear();
}

#[no_mangle]
pub unsafe extern "C" fn crowd_arch_action(
    h: *mut Crowd,
    a: u32,
    clip: u32,
    looped: u32,
    min_t: f32,
    max_t: f32,
    weight: f32,
) {
    c(h).archs[a as usize].actions.push(ActionDef {
        clip: clip as u16,
        looped: looped != 0,
        min_t,
        max_t,
        weight,
    });
}

#[no_mangle]
pub unsafe extern "C" fn crowd_arch_bounds(h: *mut Crowd, a: u32, cy: f32, r: f32, height: f32) {
    let arch = &mut c(h).archs[a as usize];
    arch.bound_cy = cy;
    arch.bound_r = r;
    arch.height = height;
}

/// LOD count may only be set before `crowd_alloc`; distances may change any time.
#[no_mangle]
pub unsafe extern "C" fn crowd_arch_lods(h: *mut Crowd, a: u32, n: u32, d0: f32, d1: f32, d2: f32) {
    let cr = c(h);
    let allocated = cr.nregions > 0;
    let arch = &mut cr.archs[a as usize];
    if !allocated {
        arch.nlods = (n as usize).clamp(1, MAX_LOD);
    }
    arch.lod_dist = [d0, d1, d2, 1e9];
}

#[no_mangle]
pub unsafe extern "C" fn crowd_alloc(h: *mut Crowd) {
    c(h).alloc_output();
}

#[no_mangle]
pub unsafe extern "C" fn crowd_out(h: *mut Crowd) -> *mut f32 {
    c(h).out.as_mut_ptr()
}

/// Previous-frame instance records (same layout and order as `crowd_out`), for motion vectors.
#[no_mangle]
pub unsafe extern "C" fn crowd_prev_out(h: *mut Crowd) -> *mut f32 {
    c(h).pout.as_mut_ptr()
}

#[no_mangle]
pub unsafe extern "C" fn crowd_counts(h: *mut Crowd) -> *mut u32 {
    c(h).counts.as_mut_ptr()
}

#[no_mangle]
pub unsafe extern "C" fn crowd_region(h: *mut Crowd, a: u32, l: u32) -> i32 {
    let cr = c(h);
    match cr.archs.get(a as usize) {
        Some(arch) if (l as usize) < MAX_LOD && arch.region[l as usize] != usize::MAX => {
            arch.region[l as usize] as i32
        }
        _ => -1,
    }
}

// ---------------------------------------------------------------------------------------------
// agents
// ---------------------------------------------------------------------------------------------

#[no_mangle]
pub unsafe extern "C" fn crowd_spawn(
    h: *mut Crowd,
    a: u32,
    x: f32,
    y: f32,
    z: f32,
    yaw: f32,
    scale: f32,
    tint: u32,
    radius: f32,
    speed: f32,
) -> i32 {
    c(h).spawn(a as usize, x, y, z, yaw, scale, tint, radius, speed)
}

#[no_mangle]
pub unsafe extern "C" fn crowd_despawn(h: *mut Crowd, id: u32) -> u32 {
    c(h).despawn(id) as u32
}

#[no_mangle]
pub unsafe extern "C" fn crowd_count(h: *mut Crowd) -> u32 {
    c(h).n as u32
}

#[no_mangle]
pub unsafe extern "C" fn crowd_slot(h: *mut Crowd, id: u32) -> i32 {
    c(h).slot(id).map(|s| s as i32).unwrap_or(-1)
}

/// Pointers to SoA agent arrays (indexed by slot): 0 x, 1 z, 2 y, 3 vx, 4 vz, 5 yaw (f32);
/// 6 slot_to_id (u32); 7 lod (u8); 8 behaviour (u8); 9 phase (u8); 10 poi (i16); 11 act (u8);
/// 12 front clip A (u16); 13 arch (u8).
#[no_mangle]
pub unsafe extern "C" fn crowd_ptr(h: *mut Crowd, field: u32) -> *const u8 {
    let cr = c(h);
    match field {
        0 => cr.x.as_ptr() as *const u8,
        1 => cr.z.as_ptr() as *const u8,
        2 => cr.y.as_ptr() as *const u8,
        3 => cr.vx.as_ptr() as *const u8,
        4 => cr.vz.as_ptr() as *const u8,
        5 => cr.yaw.as_ptr() as *const u8,
        6 => cr.slot_to_id.as_ptr() as *const u8,
        7 => cr.lod.as_ptr(),
        8 => cr.beh.as_ptr(),
        9 => cr.phase.as_ptr(),
        10 => cr.poi.as_ptr() as *const u8,
        11 => cr.act.as_ptr(),
        12 => cr.ca.as_ptr() as *const u8,
        13 => cr.arch.as_ptr(),
        _ => core::ptr::null(),
    }
}

#[no_mangle]
pub unsafe extern "C" fn crowd_set_behavior(h: *mut Crowd, id: u32, beh: u32) {
    let cr = c(h);
    if let Some(s) = cr.slot(id) {
        cr.set_behavior(s, beh as u8);
    }
}

#[no_mangle]
pub unsafe extern "C" fn crowd_set_goal(h: *mut Crowd, id: u32, x: f32, z: f32, field: i32) {
    let cr = c(h);
    if let Some(s) = cr.slot(id) {
        cr.set_goal(s, x, z, field);
    }
}

#[no_mangle]
pub unsafe extern "C" fn crowd_play(
    h: *mut Crowd,
    id: u32,
    clip: u32,
    fade: f32,
    looped: u32,
    rate: f32,
    duration: f32,
) {
    let cr = c(h);
    if let Some(s) = cr.slot(id) {
        cr.play(s, clip as u16, fade, looped != 0, rate, duration);
    }
}

#[no_mangle]
pub unsafe extern "C" fn crowd_stop_action(h: *mut Crowd, id: u32) {
    let cr = c(h);
    if let Some(s) = cr.slot(id) {
        cr.stop_action(s);
    }
}

#[no_mangle]
pub unsafe extern "C" fn crowd_set_look(h: *mut Crowd, id: u32, x: f32, z: f32, on: u32) {
    let cr = c(h);
    if let Some(s) = cr.slot(id) {
        cr.fx[s] = x;
        cr.fz[s] = z;
        cr.face[s] = on as u8;
    }
}

#[no_mangle]
pub unsafe extern "C" fn crowd_set_tint(h: *mut Crowd, id: u32, tint: u32) {
    let cr = c(h);
    if let Some(s) = cr.slot(id) {
        cr.tint[s] = tint;
    }
}

#[no_mangle]
pub unsafe extern "C" fn crowd_set_flags(h: *mut Crowd, id: u32, flags: u32) {
    let cr = c(h);
    if let Some(s) = cr.slot(id) {
        cr.flags[s] = flags as u8;
    }
}

#[no_mangle]
pub unsafe extern "C" fn crowd_set_speed(h: *mut Crowd, id: u32, speed: f32) {
    let cr = c(h);
    if let Some(s) = cr.slot(id) {
        cr.pref[s] = speed;
    }
}

#[no_mangle]
pub unsafe extern "C" fn crowd_set_transform(
    h: *mut Crowd,
    id: u32,
    x: f32,
    y: f32,
    z: f32,
    yaw: f32,
) {
    let cr = c(h);
    if let Some(s) = cr.slot(id) {
        cr.lseen[s] = u32::MAX; // teleport: no motion vector this frame
        cr.x[s] = x;
        cr.px[s] = x;
        cr.z[s] = z;
        cr.pz[s] = z;
        cr.y[s] = y;
        cr.yaw[s] = yaw;
        cr.pyaw[s] = yaw;
        cr.vx[s] = 0.0;
        cr.vz[s] = 0.0;
    }
}

/// Teleport an agent onto its current goal / POI slot and mark it arrived (instant gatherings
/// at start-up instead of everyone streaming in).
#[no_mangle]
pub unsafe extern "C" fn crowd_warp_to_goal(h: *mut Crowd, id: u32, jitter: f32) {
    let cr = c(h);
    if let Some(s) = cr.slot(id) {
        let mut rng = cr.rng[s];
        let jx = (rng::rand01(&mut rng) - 0.5) * jitter;
        let jz = (rng::rand01(&mut rng) - 0.5) * jitter;
        cr.rng[s] = rng;
        let (x, z) = (cr.gx[s] + jx, cr.gz[s] + jz);
        cr.lseen[s] = u32::MAX;
        cr.x[s] = x;
        cr.px[s] = x;
        cr.z[s] = z;
        cr.pz[s] = z;
        if cr.beh[s] == crowd::BEH_POI {
            cr.phase[s] = crowd::PH_ARRIVED;
            cr.face[s] = 1;
            let yaw = crowd::fast_atan2(cr.fx[s] - x, cr.fz[s] - z);
            cr.yaw[s] = yaw;
            cr.pyaw[s] = yaw;
            cr.timer[s] = rng::rand01(&mut rng) * cr.params[crowd::P_WATCH_MAX];
            cr.rng[s] = rng;
        }
    }
}

// ---------------------------------------------------------------------------------------------
// environment
// ---------------------------------------------------------------------------------------------

#[no_mangle]
pub unsafe extern "C" fn crowd_add_circle(h: *mut Crowd, x: f32, z: f32, r: f32) -> u32 {
    c(h).add_obstacle(Obstacle::circle(x, z, r)) as u32
}

#[no_mangle]
pub unsafe extern "C" fn crowd_add_box(
    h: *mut Crowd,
    x: f32,
    z: f32,
    hx: f32,
    hz: f32,
    angle: f32,
) -> u32 {
    c(h).add_obstacle(Obstacle::boxed(x, z, hx, hz, angle)) as u32
}

#[no_mangle]
pub unsafe extern "C" fn crowd_clear_obstacles(h: *mut Crowd) {
    let cr = c(h);
    cr.nav.obstacles.clear();
    cr.nav.rebuild_buckets();
}

/// Rebuild the blocked grid and every flow field (call after changing obstacles).
#[no_mangle]
pub unsafe extern "C" fn crowd_rebuild_nav(h: *mut Crowd, inflate: f32) {
    let cr = c(h);
    cr.nav.inflate = inflate;
    cr.nav.rebuild_blocked();
    cr.nav.recompute_fields();
}

/// Add a flow field towards (x,z). `shared_goal` != 0 also registers it as a destination for
/// the FLOW behaviour. Returns the field index.
#[no_mangle]
pub unsafe extern "C" fn crowd_add_flow(
    h: *mut Crowd,
    x: f32,
    z: f32,
    radius: f32,
    shared_goal: u32,
) -> i32 {
    let cr = c(h);
    let f = cr.nav.add_field(x, z, radius);
    if shared_goal != 0 {
        cr.flow_goals.push(f as u16);
    }
    f as i32
}

#[no_mangle]
pub unsafe extern "C" fn crowd_add_poi(
    h: *mut Crowd,
    x: f32,
    z: f32,
    ax: f32,
    az: f32,
    angle: f32,
    ring: f32,
    capacity: u32,
    weight: f32,
) -> i32 {
    let cr = c(h);
    let field = cr.nav.add_field(x, z, ax.max(az) + ring * 0.5 + 0.5) as i32;
    cr.pois.push(Poi {
        x,
        z,
        ax,
        az,
        cos: angle.cos(),
        sin: angle.sin(),
        ring,
        capacity,
        count: 0,
        field,
        weight,
        enabled: true,
    });
    (cr.pois.len() - 1) as i32
}

#[no_mangle]
pub unsafe extern "C" fn crowd_poi_enable(h: *mut Crowd, idx: u32, on: u32) {
    if let Some(p) = c(h).pois.get_mut(idx as usize) {
        p.enabled = on != 0;
    }
}

#[no_mangle]
pub unsafe extern "C" fn crowd_poi_count(h: *mut Crowd, idx: u32) -> u32 {
    c(h).pois.get(idx as usize).map(|p| p.count).unwrap_or(0)
}

// ---------------------------------------------------------------------------------------------
// per-frame
// ---------------------------------------------------------------------------------------------

#[no_mangle]
pub unsafe extern "C" fn crowd_step(h: *mut Crowd, dt: f32) {
    c(h).step(dt);
}

#[no_mangle]
pub unsafe extern "C" fn crowd_advance(h: *mut Crowd, dt: f32) {
    c(h).advance(dt);
}

/// `planes`: 24 floats (6 x (nx, ny, nz, w)) in crowd-local space.
#[no_mangle]
pub unsafe extern "C" fn crowd_cull(
    h: *mut Crowd,
    planes: *const f32,
    cx: f32,
    cy: f32,
    cz: f32,
    alpha: f32,
) {
    let p = core::slice::from_raw_parts(planes, 24);
    let fr = Frustum::from_planes(p);
    c(h).cull(&fr, [cx, cy, cz], alpha);
}

#[no_mangle]
pub unsafe extern "C" fn crowd_pick(
    h: *mut Crowd,
    ox: f32,
    oy: f32,
    oz: f32,
    dx: f32,
    dy: f32,
    dz: f32,
) -> i32 {
    c(h).pick([ox, oy, oz], [dx, dy, dz], 1e9)
}

// ---------------------------------------------------------------------------------------------
// static instance sets
// ---------------------------------------------------------------------------------------------

#[no_mangle]
pub extern "C" fn inst_new(cap: u32, nlods: u32) -> *mut InstanceSet {
    Box::into_raw(Box::new(InstanceSet::new(cap as usize, nlods as usize)))
}

#[no_mangle]
pub unsafe extern "C" fn inst_free(h: *mut InstanceSet) {
    drop(Box::from_raw(h));
}

/// 0 x, 1 y, 2 z, 3 yaw, 4 scale, 5 phase (f32), 6 tint (u32)
#[no_mangle]
pub unsafe extern "C" fn inst_ptr(h: *mut InstanceSet, field: u32) -> *mut u8 {
    let s = &mut *h;
    match field {
        0 => s.x.as_mut_ptr() as *mut u8,
        1 => s.y.as_mut_ptr() as *mut u8,
        2 => s.z.as_mut_ptr() as *mut u8,
        3 => s.yaw.as_mut_ptr() as *mut u8,
        4 => s.scale.as_mut_ptr() as *mut u8,
        5 => s.phase.as_mut_ptr() as *mut u8,
        6 => s.tint.as_mut_ptr() as *mut u8,
        _ => core::ptr::null_mut(),
    }
}

#[no_mangle]
pub unsafe extern "C" fn inst_set_count(h: *mut InstanceSet, n: u32) {
    let s = &mut *h;
    s.n = (n as usize).min(s.cap);
}

#[no_mangle]
pub unsafe extern "C" fn inst_config(
    h: *mut InstanceSet,
    cy: f32,
    r: f32,
    d0: f32,
    d1: f32,
    d2: f32,
    hyst: f32,
    max_dist: f32,
    frustum: u32,
    lod_scale: f32,
) {
    let s = &mut *h;
    s.bound_cy = cy;
    s.bound_r = r;
    s.lod_dist = [d0, d1, d2, 1e9];
    s.hyst = hyst;
    s.max_dist = max_dist;
    s.frustum = frustum != 0;
    s.lod_scale = lod_scale;
}

#[no_mangle]
pub unsafe extern "C" fn inst_cull(
    h: *mut InstanceSet,
    planes: *const f32,
    cx: f32,
    cy: f32,
    cz: f32,
) {
    let p = core::slice::from_raw_parts(planes, 24);
    (&mut *h).cull(&Frustum::from_planes(p), [cx, cy, cz]);
}

#[no_mangle]
pub unsafe extern "C" fn inst_out(h: *mut InstanceSet) -> *mut f32 {
    (&mut *h).out.as_mut_ptr()
}

#[no_mangle]
pub unsafe extern "C" fn inst_counts(h: *mut InstanceSet) -> *mut u32 {
    (&mut *h).counts.as_mut_ptr()
}

// ---------------------------------------------------------------------------------------------
// simplifier
// ---------------------------------------------------------------------------------------------

static mut LAST_SIMPLIFY_ERROR: f32 = 0.0;

/// Simplify an indexed mesh. Writes at most `ni` indices to `out` and returns the count.
#[no_mangle]
pub unsafe extern "C" fn simplify_mesh(
    pos: *const f32,
    nv: u32,
    attrs: *const f32,
    stride: u32,
    attr_tol: f32,
    weld_key: *const u32,
    joint: *const u32,
    idx: *const u32,
    ni: u32,
    target: u32,
    max_error: f32,
    joint_penalty: f32,
    lock_border: u32,
    out: *mut u32,
) -> u32 {
    let nv = nv as usize;
    let inp = simplify::SimplifyInput {
        positions: core::slice::from_raw_parts(pos, nv * 3),
        attrs: core::slice::from_raw_parts(attrs, nv * stride as usize),
        attr_stride: stride as usize,
        attr_tol,
        weld_key: core::slice::from_raw_parts(weld_key, nv),
        joint: core::slice::from_raw_parts(joint, nv),
        indices: core::slice::from_raw_parts(idx, ni as usize),
        target_index_count: target as usize,
        max_error,
        joint_penalty,
        lock_border: lock_border != 0,
    };
    let r = simplify::simplify(&inp);
    let o = core::slice::from_raw_parts_mut(out, ni as usize);
    let n = r.indices.len().min(ni as usize);
    o[..n].copy_from_slice(&r.indices[..n]);
    LAST_SIMPLIFY_ERROR = r.error;
    n as u32
}

#[no_mangle]
pub unsafe extern "C" fn simplify_last_error() -> f32 {
    LAST_SIMPLIFY_ERROR
}
