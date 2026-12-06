//! Crowd simulation: SoA agent state, behaviours (wander / goal / flow-field / points of
//! interest), steering with predictive local avoidance + positional de-penetration, per-agent
//! animation state machines (cross-fades, speed-matched locomotion), and the per-frame
//! cull + LOD + compaction pass that writes GPU-ready instance records.

use crate::cull::{Frustum, LodSel};
use crate::grid::Grid;
use crate::nav::{Nav, Obstacle};
use crate::rng::{rand01, xorshift};
use crate::simd::F4;

pub const MAX_ARCH: usize = 8;
pub const MAX_LOD: usize = 4;
/// Floats per instance record: (x, y, z, yaw) (rowA, rowB, weight|flags, tint|scale)
pub const REC: usize = 8;

// ---- params (JS writes them through a pointer; keep in sync with params.ts) ----
pub const P_SEPARATION: usize = 0;
pub const P_AVOID: usize = 1;
pub const P_HORIZON: usize = 2;
pub const P_MAX_ACCEL: usize = 3;
pub const P_TURN_RATE: usize = 4;
pub const P_PERSONAL: usize = 5;
pub const P_PROJECT: usize = 6;
pub const P_OBST: usize = 7;
pub const P_ACTION_RATE: usize = 8;
pub const P_LEAVE_PROB: usize = 9;
pub const P_WATCH_MIN: usize = 10;
pub const P_WATCH_MAX: usize = 11;
pub const P_WANDER_R: usize = 12;
pub const P_REST_PROB: usize = 13;
pub const P_REST_MIN: usize = 14;
pub const P_REST_MAX: usize = 15;
pub const P_SIMLOD_NEAR: usize = 16;
pub const P_SIMLOD_FAR: usize = 17;
pub const P_LOD_HYST: usize = 18;
pub const P_MAX_DIST: usize = 19;
pub const P_FADE: usize = 20;
pub const P_IDLE_SPEED: usize = 21;
pub const P_FRUSTUM: usize = 22;
pub const P_SHADOW_LEN: usize = 23;
pub const P_SHADOW_X: usize = 24;
pub const P_SHADOW_Y: usize = 25;
pub const P_SHADOW_Z: usize = 26;
pub const P_SIDE_BIAS: usize = 27;
pub const P_ARRIVE_R: usize = 28;
pub const P_STUCK_T: usize = 29;
pub const P_ANIM_RATE: usize = 30;
pub const P_LOD_SCALE: usize = 31;
pub const P_PROJECT_ITERS: usize = 32;
pub const P_SUBSTEPS: usize = 33;
/// Simulation-rate divisor for agents that are not visible (outside the shadow-extended frustum).
pub const P_SIMLOD_HIDDEN: usize = 34;
pub const NP: usize = 40;

pub fn default_params() -> [f32; NP] {
    let mut p = [0.0f32; NP];
    p[P_SEPARATION] = 10.0;
    p[P_AVOID] = 2.5;
    p[P_HORIZON] = 1.6;
    p[P_MAX_ACCEL] = 6.0;
    p[P_TURN_RATE] = 7.0;
    p[P_PERSONAL] = 0.25;
    p[P_PROJECT] = 0.8;
    p[P_OBST] = 9.0;
    p[P_ACTION_RATE] = 0.06;
    p[P_LEAVE_PROB] = 0.45;
    p[P_WATCH_MIN] = 6.0;
    p[P_WATCH_MAX] = 24.0;
    p[P_WANDER_R] = 18.0;
    p[P_REST_PROB] = 0.3;
    p[P_REST_MIN] = 1.5;
    p[P_REST_MAX] = 7.0;
    p[P_SIMLOD_NEAR] = 70.0;
    p[P_SIMLOD_FAR] = 140.0;
    p[P_LOD_HYST] = 0.08;
    p[P_MAX_DIST] = 600.0;
    p[P_FADE] = 0.3;
    p[P_IDLE_SPEED] = 0.18;
    p[P_FRUSTUM] = 1.0;
    p[P_SHADOW_LEN] = 0.0;
    p[P_SHADOW_Y] = 1.0;
    p[P_SIDE_BIAS] = 0.35;
    p[P_ARRIVE_R] = 1.6;
    p[P_STUCK_T] = 3.0;
    p[P_ANIM_RATE] = 1.0;
    p[P_LOD_SCALE] = 1.0;
    p[P_PROJECT_ITERS] = 2.0;
    p[P_SUBSTEPS] = 1.0;
    p[P_SIMLOD_HIDDEN] = 4.0;
    p
}

pub const BEH_IDLE: u8 = 0;
pub const BEH_WANDER: u8 = 1;
pub const BEH_GOAL: u8 = 2;
pub const BEH_FLOW: u8 = 3;
pub const BEH_POI: u8 = 4;

pub const PH_MOVE: u8 = 0;
pub const PH_ARRIVED: u8 = 1;

pub const FLAG_HIGHLIGHT: u8 = 1;

#[derive(Clone, Copy, Default, Debug)]
pub struct Clip {
    pub start: f32,
    /// Number of frame *intervals*; the texture stores frames+1 rows for this clip.
    pub frames: f32,
    pub dur: f32,
    pub fps: f32,
}

#[derive(Clone, Copy, Debug)]
pub struct ActionDef {
    pub clip: u16,
    pub looped: bool,
    pub min_t: f32,
    pub max_t: f32,
    pub weight: f32,
}

#[derive(Clone, Debug)]
pub struct Arche {
    pub clips: Vec<Clip>,
    pub idle: Vec<u16>,
    pub walk: i32,
    pub walk_speed: f32,
    pub run: i32,
    pub run_speed: f32,
    pub actions: Vec<ActionDef>,
    /// Bounding sphere (unit scale): centre height + radius. Height for picking.
    pub bound_cy: f32,
    pub bound_r: f32,
    pub height: f32,
    pub nlods: usize,
    pub lod_dist: [f32; MAX_LOD],
    pub region: [usize; MAX_LOD],
}

impl Default for Arche {
    fn default() -> Self {
        Arche {
            clips: Vec::new(),
            idle: Vec::new(),
            walk: -1,
            walk_speed: 1.4,
            run: -1,
            run_speed: 3.5,
            actions: Vec::new(),
            bound_cy: 0.9,
            bound_r: 1.0,
            height: 1.8,
            nlods: 1,
            lod_dist: [1e9; MAX_LOD],
            region: [usize::MAX; MAX_LOD],
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Poi {
    pub x: f32,
    pub z: f32,
    /// Ellipse half-axes of the inner ring (local x / z), rotation, ring thickness.
    pub ax: f32,
    pub az: f32,
    pub cos: f32,
    pub sin: f32,
    pub ring: f32,
    pub capacity: u32,
    pub count: u32,
    pub field: i32,
    pub weight: f32,
    pub enabled: bool,
}

pub struct Crowd {
    pub cap: usize,
    pub n: usize,
    pub id_to_slot: Vec<u32>,
    pub slot_to_id: Vec<u32>,
    free_ids: Vec<u32>,
    next_id: u32,
    // transform / kinematics
    pub x: Vec<f32>,
    pub z: Vec<f32>,
    pub y: Vec<f32>,
    pub px: Vec<f32>,
    pub pz: Vec<f32>,
    pub yaw: Vec<f32>,
    pub pyaw: Vec<f32>,
    pub vx: Vec<f32>,
    pub vz: Vec<f32>,
    pub scale: Vec<f32>,
    pub radius: Vec<f32>,
    pub pref: Vec<f32>,
    pub tint: Vec<u32>,
    pub arch: Vec<u8>,
    pub flags: Vec<u8>,
    pub bcy: Vec<f32>,
    pub brad: Vec<f32>,
    // behaviour
    pub beh: Vec<u8>,
    pub phase: Vec<u8>,
    pub timer: Vec<f32>,
    pub gx: Vec<f32>,
    pub gz: Vec<f32>,
    pub navf: Vec<i16>,
    pub poi: Vec<i16>,
    pub stuck: Vec<f32>,
    pub rng: Vec<u32>,
    pub fx: Vec<f32>,
    pub fz: Vec<f32>,
    pub face: Vec<u8>,
    // animation
    pub ca: Vec<u16>,
    pub cb: Vec<u16>,
    pub ta: Vec<f32>,
    pub tb: Vec<f32>,
    pub ra: Vec<f32>,
    pub rb: Vec<f32>,
    pub la: Vec<u8>,
    pub lb: Vec<u8>,
    pub fade: Vec<f32>,
    pub fade_rate: Vec<f32>,
    pub act: Vec<u8>,
    pub act_left: Vec<f32>,
    pub loco: Vec<u8>,
    pub var_rate: Vec<f32>,
    // sim LOD / culling
    pub simk: Vec<u8>,
    pub last_tick: Vec<u32>,
    /// Sub-ticks between this agent's last two updates (interpolation span).
    pub last_k: Vec<u16>,
    pub lod: Vec<u8>,
    pub out: Vec<f32>,
    /// Previous-frame instance records, same layout/order as `out` (for motion vectors):
    /// (x, y, z, yaw) (rowA, rowB, weight|flags, tint|scale) as emitted by the previous cull.
    pub pout: Vec<f32>,
    /// Per slot: last emitted record + the cull index it was emitted in.
    pub lrec: Vec<f32>,
    pub lseen: Vec<u32>,
    pub cull_frame: u32,
    pub counts: [u32; MAX_ARCH * MAX_LOD],
    pub nregions: usize,
    pub grid: Grid,
    grid_n: usize,
    pub debug_skip_nb: bool,
    due: Vec<u32>,
    due_near: Vec<u32>,
    pub nav: Nav,
    pub pois: Vec<Poi>,
    pub flow_goals: Vec<u16>,
    pub archs: Vec<Arche>,
    pub params: [f32; NP],
    pub tick: u32,
    pub last_alpha: f32,
    seed: u32,
    /// [visible, updated last tick, pairs tested last tick]
    pub stats: [f32; 8],
}

/// atan2(y, x) with ~0.002 rad max error (libm's atan2f is a slow software routine in wasm).
#[inline]
pub fn fast_atan2(y: f32, x: f32) -> f32 {
    let ax = x.abs();
    let ay = y.abs();
    let mx = ax.max(ay);
    if mx < 1e-20 {
        return 0.0;
    }
    let a = ax.min(ay) / mx;
    let s = a * a;
    let mut r = ((-0.046_496_475 * s + 0.159_314_22) * s - 0.327_622_76) * s * a + a;
    if ay > ax {
        r = std::f32::consts::FRAC_PI_2 - r;
    }
    if x < 0.0 {
        r = std::f32::consts::PI - r;
    }
    if y < 0.0 {
        -r
    } else {
        r
    }
}

#[inline]
fn wrap_pi(a: f32) -> f32 {
    let mut a = a;
    while a > std::f32::consts::PI {
        a -= std::f32::consts::TAU;
    }
    while a < -std::f32::consts::PI {
        a += std::f32::consts::TAU;
    }
    a
}

impl Crowd {
    pub fn new(
        cap: usize,
        min_x: f32,
        min_z: f32,
        max_x: f32,
        max_z: f32,
        cell: f32,
        flow_cell: f32,
    ) -> Crowd {
        let f = || vec![0.0f32; cap];
        Crowd {
            cap,
            n: 0,
            id_to_slot: vec![u32::MAX; cap],
            slot_to_id: vec![0; cap],
            free_ids: Vec::new(),
            next_id: 0,
            x: f(),
            z: f(),
            y: f(),
            px: f(),
            pz: f(),
            yaw: f(),
            pyaw: f(),
            vx: f(),
            vz: f(),
            scale: f(),
            radius: f(),
            pref: f(),
            tint: vec![0; cap],
            arch: vec![0; cap],
            flags: vec![0; cap],
            bcy: f(),
            brad: f(),
            beh: vec![0; cap],
            phase: vec![0; cap],
            timer: f(),
            gx: f(),
            gz: f(),
            navf: vec![-1; cap],
            poi: vec![-1; cap],
            stuck: f(),
            rng: vec![1; cap],
            fx: f(),
            fz: f(),
            face: vec![0; cap],
            ca: vec![0; cap],
            cb: vec![0; cap],
            ta: f(),
            tb: f(),
            ra: f(),
            rb: f(),
            la: vec![1; cap],
            lb: vec![1; cap],
            fade: f(),
            fade_rate: f(),
            act: vec![0; cap],
            act_left: f(),
            loco: vec![0; cap],
            var_rate: f(),
            simk: vec![1; cap],
            last_tick: vec![0; cap],
            last_k: vec![1; cap],
            lod: vec![0; cap],
            out: Vec::new(),
            pout: Vec::new(),
            lrec: vec![0.0; cap * REC],
            lseen: vec![u32::MAX; cap],
            cull_frame: 0,
            counts: [0; MAX_ARCH * MAX_LOD],
            nregions: 0,
            grid: Grid::new(min_x, min_z, max_x, max_z, cell),
            grid_n: usize::MAX,
            debug_skip_nb: false,
            due: Vec::new(),
            due_near: Vec::new(),
            nav: Nav::new(min_x, min_z, max_x, max_z, flow_cell),
            pois: Vec::new(),
            flow_goals: Vec::new(),
            archs: Vec::new(),
            params: default_params(),
            tick: 0,
            last_alpha: 0.0,
            seed: 0x9E3779B9,
            stats: [0.0; 8],
        }
    }

    /// (Re)allocate the instance output regions once all archetypes and their LOD counts are known.
    pub fn alloc_output(&mut self) {
        let mut r = 0;
        for a in self.archs.iter_mut() {
            for l in 0..MAX_LOD {
                a.region[l] = if l < a.nlods { r } else { usize::MAX };
                if l < a.nlods {
                    r += 1;
                }
            }
        }
        self.nregions = r;
        self.out = vec![0.0; r.max(1) * self.cap * REC];
        self.pout = vec![0.0; r.max(1) * self.cap * REC];
    }

    fn next_rand(&mut self) -> u32 {
        xorshift(&mut self.seed)
    }

    // ------------------------------------------------------------------------------------------
    // spawning
    // ------------------------------------------------------------------------------------------

    pub fn spawn(
        &mut self,
        arch: usize,
        x: f32,
        y: f32,
        z: f32,
        yaw: f32,
        scale: f32,
        tint: u32,
        radius: f32,
        speed: f32,
    ) -> i32 {
        if self.n >= self.cap || arch >= self.archs.len() {
            return -1;
        }
        let id = if let Some(id) = self.free_ids.pop() {
            id
        } else {
            let id = self.next_id;
            self.next_id += 1;
            id
        };
        let s = self.n;
        self.n += 1;
        self.lseen[s] = u32::MAX;
        self.id_to_slot[id as usize] = s as u32;
        self.slot_to_id[s] = id;
        let mut seed = self.next_rand() | 1;
        let a = &self.archs[arch];
        self.x[s] = x;
        self.z[s] = z;
        self.y[s] = y;
        self.px[s] = x;
        self.pz[s] = z;
        self.yaw[s] = yaw;
        self.pyaw[s] = yaw;
        self.vx[s] = 0.0;
        self.vz[s] = 0.0;
        self.scale[s] = scale;
        self.radius[s] = radius * scale;
        self.pref[s] = if speed > 0.0 {
            speed
        } else {
            a.walk_speed * scale * (0.85 + 0.3 * rand01(&mut seed))
        };
        self.tint[s] = tint;
        self.arch[s] = arch as u8;
        self.flags[s] = 0;
        self.bcy[s] = a.bound_cy * scale;
        self.brad[s] = a.bound_r * scale;
        self.beh[s] = BEH_IDLE;
        self.phase[s] = PH_ARRIVED;
        self.timer[s] = 0.0;
        self.gx[s] = x;
        self.gz[s] = z;
        self.navf[s] = -1;
        self.poi[s] = -1;
        self.stuck[s] = 0.0;
        self.face[s] = 0;
        // animation: start in idle at a random phase, with a little per-agent tempo variation
        let idle = if a.idle.is_empty() {
            0
        } else {
            a.idle[(xorshift(&mut seed) as usize) % a.idle.len()]
        };
        let dur = a.clips.get(idle as usize).map(|c| c.dur).unwrap_or(1.0);
        self.var_rate[s] = 0.9 + 0.2 * rand01(&mut seed);
        self.ca[s] = idle;
        self.cb[s] = idle;
        self.ta[s] = rand01(&mut seed) * dur;
        self.tb[s] = 0.0;
        self.ra[s] = self.var_rate[s];
        self.rb[s] = 1.0;
        self.la[s] = 1;
        self.lb[s] = 1;
        self.fade[s] = 0.0;
        self.fade_rate[s] = 0.0;
        self.act[s] = 0;
        self.act_left[s] = 0.0;
        self.loco[s] = 0;
        self.simk[s] = 1;
        self.last_k[s] = 1;
        self.last_tick[s] = self.tick;
        self.grid_n = usize::MAX;
        self.lod[s] = 255;
        self.rng[s] = seed;
        id as i32
    }

    pub fn despawn(&mut self, id: u32) -> bool {
        let s = match self.slot(id) {
            Some(s) => s,
            None => return false,
        };
        self.release_poi(s);
        let last = self.n - 1;
        if s != last {
            self.move_slot(s, last);
        }
        self.n -= 1;
        self.id_to_slot[id as usize] = u32::MAX;
        self.free_ids.push(id);
        true
    }

    fn move_slot(&mut self, d: usize, s: usize) {
        macro_rules! mv { ($($f:ident),*) => { $( self.$f[d] = self.$f[s]; )* } }
        mv!(
            x, z, y, px, pz, yaw, pyaw, vx, vz, scale, radius, pref, tint, arch, flags, bcy, brad,
            beh, phase, timer, gx, gz, navf, poi, stuck, rng, fx, fz, face, ca, cb, ta, tb, ra, rb,
            la, lb, fade, fade_rate, act, act_left, loco, var_rate, simk, last_tick, last_k, lod, lseen
        );
        self.lrec.copy_within(s * REC..s * REC + REC, d * REC);
        self.grid_n = usize::MAX;
        let id = self.slot_to_id[s];
        self.slot_to_id[d] = id;
        self.id_to_slot[id as usize] = d as u32;
    }

    #[inline]
    pub fn slot(&self, id: u32) -> Option<usize> {
        if (id as usize) >= self.cap {
            return None;
        }
        let s = self.id_to_slot[id as usize];
        if s == u32::MAX || s as usize >= self.n {
            None
        } else {
            Some(s as usize)
        }
    }

    // ------------------------------------------------------------------------------------------
    // behaviour control
    // ------------------------------------------------------------------------------------------

    fn release_poi(&mut self, s: usize) {
        let p = self.poi[s];
        if p >= 0 {
            let poi = &mut self.pois[p as usize];
            poi.count = poi.count.saturating_sub(1);
            self.poi[s] = -1;
        }
    }

    pub fn set_behavior(&mut self, s: usize, beh: u8) {
        self.release_poi(s);
        self.beh[s] = beh;
        self.face[s] = 0;
        self.stuck[s] = 0.0;
        match beh {
            BEH_WANDER => self.pick_wander(s),
            BEH_FLOW => self.pick_flow(s),
            BEH_POI => self.pick_poi(s),
            BEH_GOAL => {
                self.phase[s] = PH_MOVE;
            }
            _ => {
                self.phase[s] = PH_ARRIVED;
                self.navf[s] = -1;
            }
        }
    }

    pub fn set_goal(&mut self, s: usize, gx: f32, gz: f32, field: i32) {
        self.release_poi(s);
        self.beh[s] = BEH_GOAL;
        self.phase[s] = PH_MOVE;
        self.gx[s] = gx;
        self.gz[s] = gz;
        self.navf[s] = if field >= 0 && (field as usize) < self.nav.fields.len() {
            field as i16
        } else {
            -1
        };
        self.stuck[s] = 0.0;
        self.face[s] = 0;
    }

    fn pick_wander(&mut self, s: usize) {
        let r = self.params[P_WANDER_R];
        let mut rng = self.rng[s];
        let (mut gx, mut gz) = (self.x[s], self.z[s]);
        for _ in 0..6 {
            let a = rand01(&mut rng) * std::f32::consts::TAU;
            let d = r * (0.3 + 0.7 * rand01(&mut rng));
            let tx = (self.x[s] + a.cos() * d).clamp(self.nav.min_x + 2.0, self.nav.max_x - 2.0);
            let tz = (self.z[s] + a.sin() * d).clamp(self.nav.min_z + 2.0, self.nav.max_z - 2.0);
            if self.nav.sdf(tx, tz) > self.radius[s] + 0.3 {
                gx = tx;
                gz = tz;
                break;
            }
        }
        self.rng[s] = rng;
        self.gx[s] = gx;
        self.gz[s] = gz;
        self.navf[s] = -1;
        self.phase[s] = PH_MOVE;
        self.stuck[s] = 0.0;
        self.face[s] = 0;
    }

    fn pick_flow(&mut self, s: usize) {
        if self.flow_goals.is_empty() {
            self.pick_wander(s);
            return;
        }
        let mut rng = self.rng[s];
        let cur = self.navf[s];
        let mut f = self.flow_goals[(xorshift(&mut rng) as usize) % self.flow_goals.len()] as i16;
        if f == cur && self.flow_goals.len() > 1 {
            f = self.flow_goals[(xorshift(&mut rng) as usize) % self.flow_goals.len()] as i16;
        }
        self.rng[s] = rng;
        let field = &self.nav.fields[f as usize];
        self.gx[s] = field.goal_x;
        self.gz[s] = field.goal_z;
        self.navf[s] = f;
        self.phase[s] = PH_MOVE;
        self.stuck[s] = 0.0;
        self.face[s] = 0;
    }

    fn pick_poi(&mut self, s: usize) {
        self.release_poi(s);
        let np = self.pois.len();
        let mut rng = self.rng[s];
        let mut chosen = -1i32;
        if np > 0 {
            let total: f32 = self
                .pois
                .iter()
                .filter(|p| p.enabled && p.count < p.capacity)
                .map(|p| p.weight)
                .sum();
            if total > 0.0 {
                let mut t = rand01(&mut rng) * total;
                for (k, p) in self.pois.iter().enumerate() {
                    if !(p.enabled && p.count < p.capacity) {
                        continue;
                    }
                    t -= p.weight;
                    if t <= 0.0 {
                        chosen = k as i32;
                        break;
                    }
                }
                if chosen < 0 {
                    chosen = self
                        .pois
                        .iter()
                        .rposition(|p| p.enabled && p.count < p.capacity)
                        .map(|k| k as i32)
                        .unwrap_or(-1);
                }
            }
        }
        if chosen < 0 {
            self.rng[s] = rng;
            self.pick_wander(s);
            return;
        }
        let p = self.pois[chosen as usize];
        let (mut sx, mut sz) = (p.x, p.z);
        for _ in 0..6 {
            let th = rand01(&mut rng) * std::f32::consts::TAU;
            let d = rand01(&mut rng) * p.ring;
            let lx = (p.ax + d) * th.cos();
            let lz = (p.az + d) * th.sin();
            let wx = p.x + p.cos * lx + p.sin * lz;
            let wz = p.z - p.sin * lx + p.cos * lz;
            sx = wx;
            sz = wz;
            if self.nav.sdf(wx, wz) > self.radius[s] + 0.1 {
                break;
            }
        }
        self.rng[s] = rng;
        self.pois[chosen as usize].count += 1;
        self.poi[s] = chosen as i16;
        self.gx[s] = sx;
        self.gz[s] = sz;
        self.navf[s] = p.field as i16;
        self.fx[s] = p.x;
        self.fz[s] = p.z;
        self.phase[s] = PH_MOVE;
        self.stuck[s] = 0.0;
        self.face[s] = 0;
    }

    // ------------------------------------------------------------------------------------------
    // animation state machine
    // ------------------------------------------------------------------------------------------

    #[inline]
    fn clip_dur(&self, s: usize, c: u16) -> f32 {
        self.archs[self.arch[s] as usize]
            .clips
            .get(c as usize)
            .map(|c| c.dur)
            .unwrap_or(1.0)
            .max(1e-3)
    }

    /// Cross-fade agent `s` into `clip`. `sync` keeps the normalised phase (walk <-> run).
    pub fn crossfade(
        &mut self,
        s: usize,
        clip: u16,
        rate: f32,
        looped: bool,
        fade: f32,
        sync: bool,
    ) {
        if self.fade_rate[s] > 0.0 && self.fade[s] >= 0.5 {
            // the incoming clip dominates: promote it before starting the next fade
            self.ca[s] = self.cb[s];
            self.ta[s] = self.tb[s];
            self.ra[s] = self.rb[s];
            self.la[s] = self.lb[s];
        }
        let t0 = if sync {
            let da = self.clip_dur(s, self.ca[s]);
            (self.ta[s] / da).fract() * self.clip_dur(s, clip)
        } else {
            0.0
        };
        self.cb[s] = clip;
        self.tb[s] = t0;
        self.rb[s] = rate;
        self.lb[s] = looped as u8;
        if fade <= 1e-3 {
            self.ca[s] = clip;
            self.ta[s] = t0;
            self.ra[s] = rate;
            self.la[s] = looped as u8;
            self.fade[s] = 0.0;
            self.fade_rate[s] = 0.0;
        } else {
            self.fade[s] = 0.0;
            self.fade_rate[s] = 1.0 / fade;
        }
    }

    #[inline]
    fn front_clip(&self, s: usize) -> u16 {
        if self.fade_rate[s] > 0.0 {
            self.cb[s]
        } else {
            self.ca[s]
        }
    }

    /// Play a one-shot (or looping, for `duration` seconds; <0 = until stopped) action.
    pub fn play(&mut self, s: usize, clip: u16, fade: f32, looped: bool, rate: f32, duration: f32) {
        self.crossfade(s, clip, rate * self.var_rate[s].sqrt(), looped, fade, false);
        self.act[s] = 1;
        self.act_left[s] = if looped {
            if duration < 0.0 {
                f32::INFINITY
            } else {
                duration
            }
        } else {
            f32::INFINITY
        };
    }

    pub fn stop_action(&mut self, s: usize) {
        self.act[s] = 0;
        self.loco[s] = 255; // force re-selection
    }

    #[inline(never)]
    fn update_anim_state(&mut self, s: usize, dt: f32) {
        let a = self.arch[s] as usize;
        let fade_t = self.params[P_FADE];
        if self.act[s] != 0 {
            // action in progress: finished?
            let looping = if self.fade_rate[s] > 0.0 {
                self.lb[s]
            } else {
                self.la[s]
            } != 0;
            let (c, t) = if self.fade_rate[s] > 0.0 {
                (self.cb[s], self.tb[s])
            } else {
                (self.ca[s], self.ta[s])
            };
            let r = if self.fade_rate[s] > 0.0 {
                self.rb[s]
            } else {
                self.ra[s]
            }
            .max(0.05);
            let done = if looping {
                self.act_left[s] -= dt;
                self.act_left[s] <= 0.0
            } else {
                (self.clip_dur(s, c) - t) / r <= fade_t + dt
            };
            if !done {
                return;
            }
            self.act[s] = 0;
            self.loco[s] = 255;
        }
        let arch = &self.archs[a];
        let speed = (self.vx[s] * self.vx[s] + self.vz[s] * self.vz[s]).sqrt();
        let scale = self.scale[s];
        let ws = arch.walk_speed * scale;
        let rs = arch.run_speed * scale;
        let has_run = arch.run >= 0;
        let has_walk = arch.walk >= 0;
        let idle_v = self.params[P_IDLE_SPEED];
        let mid = 0.5 * (ws + rs);
        let cur = self.loco[s];
        let mut next = cur;
        match cur {
            0 => {
                if speed > idle_v * 1.6 && has_walk {
                    next = 1;
                }
            }
            1 => {
                if speed < idle_v {
                    next = 0;
                } else if has_run && speed > mid * 1.08 {
                    next = 2;
                }
            }
            2 => {
                if speed < idle_v {
                    next = 0;
                } else if speed < mid * 0.92 {
                    next = 1;
                }
            }
            _ => {
                next = if speed < idle_v * 1.3 || !has_walk {
                    0
                } else if has_run && speed > mid {
                    2
                } else {
                    1
                };
            }
        }
        let (clip, rate) = match next {
            1 => (arch.walk as u16, (speed / ws).clamp(0.45, 1.9)),
            2 => (arch.run as u16, (speed / rs).clamp(0.6, 1.6)),
            _ => {
                let idle = if arch.idle.is_empty() {
                    0
                } else {
                    arch.idle[(self.rng[s] >> 7) as usize % arch.idle.len()]
                };
                (idle, self.var_rate[s])
            }
        };
        if next != cur {
            self.loco[s] = next;
            let sync = (cur == 1 && next == 2) || (cur == 2 && next == 1);
            if self.front_clip(s) != clip || cur == 255 {
                self.crossfade(s, clip, rate, true, fade_t, sync);
            }
        } else {
            // continuously retime the playing locomotion clip to the actual ground speed
            let k = (dt * 6.0).min(1.0);
            if self.fade_rate[s] > 0.0 {
                self.rb[s] += (rate - self.rb[s]) * k;
            } else {
                self.ra[s] += (rate - self.ra[s]) * k;
            }
        }
    }

    /// Per render frame: advance clip times and fades for every agent (cheap, so animation is
    /// smooth at any display rate independent of the fixed simulation step).
    pub fn advance(&mut self, dt: f32) {
        let g = self.params[P_ANIM_RATE];
        let dt = dt * g;
        for s in 0..self.n {
            let arch = &self.archs[self.arch[s] as usize];
            let da = arch
                .clips
                .get(self.ca[s] as usize)
                .map(|c| c.dur)
                .unwrap_or(1.0)
                .max(1e-3);
            let mut ta = self.ta[s] + dt * self.ra[s];
            if self.la[s] != 0 {
                if ta >= da {
                    ta -= da * (ta / da).floor();
                }
            } else if ta > da {
                ta = da;
            }
            self.ta[s] = ta;
            if self.fade_rate[s] > 0.0 {
                let db = arch
                    .clips
                    .get(self.cb[s] as usize)
                    .map(|c| c.dur)
                    .unwrap_or(1.0)
                    .max(1e-3);
                let mut tb = self.tb[s] + dt * self.rb[s];
                if self.lb[s] != 0 {
                    if tb >= db {
                        tb -= db * (tb / db).floor();
                    }
                } else if tb > db {
                    tb = db;
                }
                self.tb[s] = tb;
                let f = self.fade[s] + dt * self.fade_rate[s];
                if f >= 1.0 {
                    self.ca[s] = self.cb[s];
                    self.ta[s] = self.tb[s];
                    self.ra[s] = self.rb[s];
                    self.la[s] = self.lb[s];
                    self.fade[s] = 0.0;
                    self.fade_rate[s] = 0.0;
                } else {
                    self.fade[s] = f;
                }
            }
        }
    }

    // ------------------------------------------------------------------------------------------
    // simulation step
    // ------------------------------------------------------------------------------------------

    /// One simulation sub-tick. Agents are updated *staggered*: with `P_SUBSTEPS = B`, an agent
    /// is advanced every `B * simk` sub-ticks (simk = 1/2/4 from the simulation LOD), so each
    /// render frame only pays for a slice of the crowd while every agent still runs at the base
    /// rate (1 / (dt * B)). The spatial grid is rebuilt once per `B` sub-ticks; sorted copies of
    /// moved agents are refreshed immediately so neighbours always see fresh positions.
    pub fn step(&mut self, dt: f32) {
        self.tick = self.tick.wrapping_add(1);
        let n = self.n;
        if n == 0 {
            return;
        }
        let b = (self.params[P_SUBSTEPS] as u32).clamp(1, 64);
        let tick = self.tick;
        if tick % b == 0 || self.grid.sorted.len() < n + 4 || self.grid_n != n {
            self.grid
                .build(&self.x, &self.z, &self.vx, &self.vz, &self.radius, n);
            self.grid_n = n;
        }
        let mut due = std::mem::take(&mut self.due);
        due.clear();
        let first = ((b - tick % b) % b) as usize;
        let mut s = first;
        while s < n {
            let k = b * self.simk[s].max(1) as u32;
            if tick.wrapping_add(s as u32) % k == 0 {
                due.push(s as u32);
            }
            s += b as usize;
        }
        let mut pairs = 0u32;
        for &s in due.iter() {
            pairs += self.update_agent(s as usize, dt, b);
        }
        let proj = self.params[P_PROJECT];
        if proj > 0.0 {
            let iters = (self.params[P_PROJECT_ITERS] as usize).clamp(1, 4);
            self.project(&due, proj);
            if iters > 1 {
                // extra sweeps only for full-rate (near) agents; far ones get one
                let mut near = std::mem::take(&mut self.due_near);
                near.clear();
                near.extend(due.iter().copied().filter(|&s| self.simk[s as usize] <= 1));
                for _ in 1..iters {
                    self.project(&near, proj);
                }
                self.due_near = near;
            }
        }
        self.stats[1] += due.len() as f32;
        self.stats[2] += pairs as f32;
        self.due = due;
    }

    /// Steering + integration of one agent. Returns the number of neighbours considered.
    #[inline(never)]
    fn update_agent(&mut self, s: usize, dt: f32, b: u32) -> u32 {
        let p = &self.params;
        let sep_k = p[P_SEPARATION];
        let avoid_k = p[P_AVOID];
        let horizon = p[P_HORIZON].max(0.1);
        let max_acc = p[P_MAX_ACCEL];
        let turn = p[P_TURN_RATE];
        let personal = p[P_PERSONAL];
        let obst_k = p[P_OBST];
        let side_bias = p[P_SIDE_BIAS];
        let arrive_r = p[P_ARRIVE_R].max(0.1);
        let stuck_t = p[P_STUCK_T];
        let k = b * self.simk[s].max(1) as u32;
        let sdt = dt * k as f32;
        self.last_tick[s] = self.tick;
        self.last_k[s] = k as u16;
        self.px[s] = self.x[s];
        self.pz[s] = self.z[s];
        self.pyaw[s] = self.yaw[s];
        if self.timer[s] > 0.0 {
            self.timer[s] -= sdt;
        }

        // ---- behaviour -> desired velocity
        let (x, z) = (self.x[s], self.z[s]);
        let mut dvx = 0.0f32;
        let mut dvz = 0.0f32;
        let acting = self.act[s] != 0;
        if self.phase[s] == PH_MOVE && !acting {
            let (gx, gz) = (self.gx[s], self.gz[s]);
            let ddx = gx - x;
            let ddz = gz - z;
            let direct = (ddx * ddx + ddz * ddz).sqrt();
            let mut dirx = 0.0;
            let mut dirz = 0.0;
            let mut remaining = direct;
            let f = self.navf[s];
            let flow = self.beh[s] == BEH_FLOW;
            let mut use_field = false;
            if f >= 0 {
                let (fdx, fdz, fd) = self.nav.sample(f as usize, x, z);
                // close to a POI slot / plain goal: switch to direct steering for the last metres
                let near = if flow { 0.0 } else { 4.0 };
                if fd.is_finite() && (fdx != 0.0 || fdz != 0.0) && direct > near {
                    dirx = fdx;
                    dirz = fdz;
                    use_field = true;
                    if flow {
                        remaining = fd;
                    }
                }
            }
            if !use_field && direct > 1e-4 {
                dirx = ddx / direct;
                dirz = ddz / direct;
            }
            let arrive_d = if flow {
                self.nav
                    .fields
                    .get(f.max(0) as usize)
                    .map(|ff| ff.radius)
                    .unwrap_or(1.0)
            } else {
                0.35 + self.radius[s] * 0.5
            };
            let speed = self.pref[s];
            let slow = if flow {
                1.0
            } else {
                ((remaining - arrive_d * 0.5) / arrive_r).clamp(0.25, 1.0)
            };
            dvx = dirx * speed * slow;
            dvz = dirz * speed * slow;
            // progress / stuck tracking
            let v = (self.vx[s] * self.vx[s] + self.vz[s] * self.vz[s]).sqrt();
            if v < speed * 0.3 {
                self.stuck[s] += sdt;
            } else {
                self.stuck[s] = (self.stuck[s] - sdt * 0.5).max(0.0);
            }
            let arrived =
                remaining < arrive_d || (self.stuck[s] > stuck_t && remaining < 3.5 + arrive_d);
            if arrived {
                self.on_arrive(s);
            } else if self.stuck[s] > stuck_t * 4.0 {
                // hopelessly blocked: re-plan
                self.stuck[s] = 0.0;
                match self.beh[s] {
                    BEH_POI => self.pick_poi(s),
                    BEH_FLOW => self.pick_flow(s),
                    BEH_WANDER => self.pick_wander(s),
                    _ => {}
                }
            }
        } else if self.phase[s] == PH_ARRIVED && !acting {
            self.on_idle_tick(s, sdt);
        }

        // ---- local avoidance: 3 contiguous sorted runs (one per grid row), 4 lanes at a time
        let (vx, vz) = (self.vx[s], self.vz[s]);
        let r = self.radius[s];
        let dlen = (dvx * dvx + dvz * dvz).sqrt();
        let (ux, uz) = if dlen > 1e-3 {
            (dvx / dlen, dvz / dlen)
        } else {
            (0.0, 0.0)
        };
        let g = &self.grid;
        let (cx0, cz0, cx1, cz1) = g.range(x, z, g.cell);
        let lim_d2 = F4::splat(g.cell * g.cell * 2.25);
        let (px, pz, pvx, pvz) = (F4::splat(x), F4::splat(z), F4::splat(vx), F4::splat(vz));
        let (fux, fuz) = (F4::splat(ux), F4::splat(uz));
        let fr = F4::splat(r);
        let fpers = F4::splat(personal);
        let fsep = F4::splat(sep_k);
        let fh = F4::splat(horizon);
        let fav = F4::splat(avoid_k);
        let zero = F4::splat(0.0);
        let one = F4::splat(1.0);
        let tiny = F4::splat(1e-8);
        let eps4 = F4::splat(1e-4);
        let inf = F4::splat(f32::INFINITY);
        let (rx, rz) = (
            F4::splat(-vz * side_bias * 0.5),
            F4::splat(vx * side_bias * 0.5),
        );
        let mut ax4 = zero;
        let mut az4 = zero;
        let mut cap4 = inf;
        let mut seen = 0u32;
        let skip_nb = self.debug_skip_nb;
        for cz in cz0..=cz1 {
            if skip_nb {
                break;
            }
            let row = cz * g.nx;
            let a1 = g.cell_start[row + cx1 + 1] as usize;
            let mut kk = g.cell_start[row + cx0] as usize;
            while kk < a1 {
                let ox = F4::load(&g.sx, kk) - px;
                let oz = F4::load(&g.sz, kk) - pz;
                let d2 = ox * ox + oz * oz;
                let valid = F4::lanes_below(kk, a1).and(d2.gt(tiny)).and(d2.lt(lim_d2));
                kk += 4;
                if !valid.any() {
                    continue;
                }
                seen += valid.count();
                let d = d2.max(tiny).sqrt();
                let inv = one / d;
                let rr = fr + F4::load(&g.sr, kk - 4);
                let svx = F4::load(&g.svx, kk - 4);
                let svz = F4::load(&g.svz, kk - 4);
                // separation inside personal space
                let reach = rr + fpers;
                let sep_m = valid.and(d.lt(reach));
                let push = fsep * (reach - d) / reach * inv;
                ax4 = ax4 - F4::select(sep_m, ox * push, zero);
                az4 = az4 - F4::select(sep_m, oz * push, zero);
                // follow (don't push) a slower agent right in front
                let ahead = (ox * fux + oz * fuz).gt(F4::splat(0.8) * d);
                let gap = (d - rr).max(zero);
                let brake_m = valid.and(ahead).and(gap.lt(F4::splat(0.9)));
                let vj = (svx * fux + svz * fuz).max(zero);
                cap4 = cap4.min(F4::select(brake_m, vj + gap * F4::splat(1.6), inf));
                // predictive: time of closest approach of the relative motion
                let rvx = svx - pvx;
                let rvz = svz - pvz;
                let rv2 = rvx * rvx + rvz * rvz;
                let t = -(ox * rvx + oz * rvz) / rv2.max(eps4);
                let qx = ox + rvx * t;
                let qz = oz + rvz * t;
                let qd2 = qx * qx + qz * qz;
                let lim = rr + fpers + fpers;
                let pm = valid
                    .and(rv2.gt(eps4))
                    .and(t.gt(zero))
                    .and(t.lt(fh))
                    .and(qd2.lt(lim * lim));
                if pm.any() {
                    let qd = qd2.max(tiny).sqrt();
                    let w = fav * (one - t / fh) * (lim - qd) / lim / (F4::splat(0.25) + t);
                    let big = qd.gt(F4::splat(1e-3));
                    let iq = one / qd;
                    let mut nx = F4::select(big, -qx * iq, -oz * inv);
                    let mut nz = F4::select(big, -qz * iq, ox * inv);
                    // head-on: prefer stepping to the right (lane formation)
                    let headon = (-(ox * pvx + oz * pvz) * inv).max(zero);
                    nx = nx + rx * headon;
                    nz = nz + rz * headon;
                    ax4 = ax4 + F4::select(pm, nx * w, zero);
                    az4 = az4 + F4::select(pm, nz * w, zero);
                }
            }
        }
        let mut ax = ax4.sum();
        let mut az = az4.sum();
        let speed_cap = cap4.hmin();
        if speed_cap < dlen {
            // keep a little forward drive so the avoidance can still slide us around
            let kf = speed_cap.max(dlen * 0.12) / dlen;
            dvx *= kf;
            dvz *= kf;
        }

        // ---- obstacles: steer along the surface when close and heading into it
        for &oi in self.nav.obstacles_near(x, z) {
            let o = &self.nav.obstacles[oi as usize];
            let (d, nx, nz) = o.sdf(x, z);
            let clear = d - r;
            if clear < 1.8 {
                let toward = -(dvx * nx + dvz * nz);
                let w = obst_k * (1.0 - (clear / 1.8).max(0.0));
                if toward > 0.0 {
                    // tangent closest to the desired direction
                    let (tx, tz) = if dvx * -nz + dvz * nx >= 0.0 {
                        (-nz, nx)
                    } else {
                        (nz, -nx)
                    };
                    ax += (tx * toward + nx * 0.4) * w;
                    az += (tz * toward + nz * 0.4) * w;
                } else if clear < 0.3 {
                    ax += nx * w * 0.5;
                    az += nz * w * 0.5;
                }
            }
        }

        // ---- integrate
        let tau = 0.45;
        let mut accx = (dvx - vx) / tau + ax;
        let mut accz = (dvz - vz) / tau + az;
        let al = (accx * accx + accz * accz).sqrt();
        if al > max_acc {
            accx *= max_acc / al;
            accz *= max_acc / al;
        }
        let mut nvx = vx + accx * sdt;
        let mut nvz = vz + accz * sdt;
        let vmax = self.pref[s].max(0.6) * 1.35;
        let vl = (nvx * nvx + nvz * nvz).sqrt();
        if vl > vmax {
            nvx *= vmax / vl;
            nvz *= vmax / vl;
        }
        if acting || (self.phase[s] == PH_ARRIVED && dvx == 0.0 && dvz == 0.0) {
            // stand: bleed velocity quickly (still pushed by neighbours via projection)
            let damp = (1.0 - sdt * 6.0).max(0.0);
            nvx = (nvx * damp).clamp(-1.0, 1.0);
            nvz = (nvz * damp).clamp(-1.0, 1.0);
        }
        // flush tiny velocities: decaying floats would otherwise go denormal (very slow)
        if nvx * nvx + nvz * nvz < 1e-6 {
            nvx = 0.0;
            nvz = 0.0;
        }
        self.vx[s] = nvx;
        self.vz[s] = nvz;
        self.x[s] = x + nvx * sdt;
        self.z[s] = z + nvz * sdt;
        let gi = self.grid.sorted_of[s] as usize;
        self.grid.svx[gi] = nvx;
        self.grid.svz[gi] = nvz;

        // ---- heading
        let sp = vl.min(vmax);
        let target = if sp > 0.25 && !acting {
            Some(fast_atan2(nvx, nvz))
        } else if self.face[s] != 0 {
            Some(fast_atan2(self.fx[s] - x, self.fz[s] - z))
        } else {
            None
        };
        if let Some(t) = target {
            let dyaw = wrap_pi(t - self.yaw[s]);
            let max = turn * sdt * if sp > 0.25 { 1.0 } else { 0.45 };
            self.yaw[s] = wrap_pi(self.yaw[s] + dyaw.clamp(-max, max));
        }

        self.update_anim_state(s, sdt);
        seen
    }

    /// One Jacobi de-penetration sweep over the agents updated this sub-tick (+ hard obstacle
    /// and bounds projection). Neighbour positions come from the sorted copies, which are kept
    /// current as agents move.
    #[inline(never)]
    pub(crate) fn project(&mut self, due: &[u32], proj: f32) {
        for &s in due.iter() {
            let gi = self.grid.sorted_of[s as usize] as usize;
            self.grid.sx[gi] = self.x[s as usize];
            self.grid.sz[gi] = self.z[s as usize];
        }
        let g = &self.grid;
        let zero = F4::splat(0.0);
        let tiny = F4::splat(1e-10);
        let mut moved: Vec<(u32, f32, f32)> = Vec::with_capacity(due.len());
        for &s in due.iter() {
            let s = s as usize;
            let x = self.x[s];
            let z = self.z[s];
            let r = self.radius[s];
            let self_k = g.sorted_of[s] as usize;
            let (cx0, cz0, cx1, cz1) = g.range(x, z, g.cell);
            let (px, pz, fr) = (F4::splat(x), F4::splat(z), F4::splat(r));
            let mut cx4 = zero;
            let mut cz4 = zero;
            for cz in cz0..=cz1 {
                let row = cz * g.nx;
                let a1 = g.cell_start[row + cx1 + 1] as usize;
                let mut kk = g.cell_start[row + cx0] as usize;
                while kk < a1 {
                    let ox = px - F4::load(&g.sx, kk);
                    let oz = pz - F4::load(&g.sz, kk);
                    let rr = fr + F4::load(&g.sr, kk);
                    let d2 = ox * ox + oz * oz;
                    let m = F4::lanes_below(kk, a1).and(d2.lt(rr * rr)).and(d2.gt(tiny));
                    if m.any() {
                        let d = d2.sqrt();
                        let pen = (rr - d) * F4::splat(0.5) / d;
                        cx4 = cx4 + F4::select(m, ox * pen, zero);
                        cz4 = cz4 + F4::select(m, oz * pen, zero);
                    }
                    kk += 4;
                }
            }
            let _ = self_k;
            let mut nx = x + cx4.sum() * proj;
            let mut nz = z + cz4.sum() * proj;
            for &oi in self.nav.obstacles_near(nx, nz) {
                let o = &self.nav.obstacles[oi as usize];
                let (d, onx, onz) = o.sdf(nx, nz);
                if d < r {
                    nx += onx * (r - d);
                    nz += onz * (r - d);
                }
            }
            nx = nx.clamp(self.nav.min_x + r, self.nav.max_x - r);
            nz = nz.clamp(self.nav.min_z + r, self.nav.max_z - r);
            moved.push((s as u32, nx, nz));
        }
        for &(s, x, z) in moved.iter() {
            let s = s as usize;
            self.x[s] = x;
            self.z[s] = z;
            let gi = self.grid.sorted_of[s] as usize;
            self.grid.sx[gi] = x;
            self.grid.sz[gi] = z;
        }
    }

    #[inline(never)]
    fn on_arrive(&mut self, s: usize) {
        self.stuck[s] = 0.0;
        let mut rng = self.rng[s];
        let p = self.params;
        match self.beh[s] {
            BEH_POI if self.poi[s] < 0 => {
                // every POI was full when this agent chose: it strolled meanwhile, try again
                self.rng[s] = rng;
                self.pick_poi(s);
                return;
            }
            BEH_POI => {
                self.phase[s] = PH_ARRIVED;
                self.face[s] = 1;
                self.timer[s] =
                    p[P_WATCH_MIN] + rand01(&mut rng) * (p[P_WATCH_MAX] - p[P_WATCH_MIN]).max(0.0);
            }
            BEH_WANDER | BEH_FLOW => {
                if rand01(&mut rng) < p[P_REST_PROB] {
                    self.phase[s] = PH_ARRIVED;
                    self.timer[s] =
                        p[P_REST_MIN] + rand01(&mut rng) * (p[P_REST_MAX] - p[P_REST_MIN]).max(0.0);
                } else {
                    self.rng[s] = rng;
                    if self.beh[s] == BEH_FLOW {
                        self.pick_flow(s)
                    } else {
                        self.pick_wander(s)
                    }
                    return;
                }
            }
            _ => {
                self.phase[s] = PH_ARRIVED;
                self.timer[s] = 0.0;
            }
        }
        self.rng[s] = rng;
    }

    #[inline(never)]
    fn on_idle_tick(&mut self, s: usize, dt: f32) {
        let p = self.params;
        match self.beh[s] {
            BEH_POI => {
                let mut rng = self.rng[s];
                if self.timer[s] <= 0.0 {
                    if rand01(&mut rng) < p[P_LEAVE_PROB] {
                        self.rng[s] = rng;
                        self.pick_poi(s);
                        return;
                    }
                    self.timer[s] = p[P_WATCH_MIN]
                        + rand01(&mut rng) * (p[P_WATCH_MAX] - p[P_WATCH_MIN]).max(0.0);
                } else if rand01(&mut rng) < p[P_ACTION_RATE] * dt {
                    // spontaneous action while watching (wave, cheer, dance...)
                    let a = self.arch[s] as usize;
                    let total: f32 = self.archs[a].actions.iter().map(|x| x.weight).sum();
                    if total > 0.0 {
                        let mut t = rand01(&mut rng) * total;
                        let mut pick = None;
                        for ad in self.archs[a].actions.iter() {
                            t -= ad.weight;
                            if t <= 0.0 {
                                pick = Some(*ad);
                                break;
                            }
                        }
                        if let Some(ad) = pick.or(self.archs[a].actions.last().copied()) {
                            let dur = ad.min_t + rand01(&mut rng) * (ad.max_t - ad.min_t).max(0.0);
                            self.rng[s] = rng;
                            let fade = p[P_FADE].max(0.2);
                            self.play(s, ad.clip, fade, ad.looped, 1.0, dur);
                            return;
                        }
                    }
                }
                self.rng[s] = rng;
            }
            BEH_WANDER => {
                if self.timer[s] <= 0.0 {
                    self.pick_wander(s);
                }
            }
            BEH_FLOW => {
                if self.timer[s] <= 0.0 {
                    self.pick_flow(s);
                }
            }
            _ => {}
        }
    }

    // ------------------------------------------------------------------------------------------
    // per-frame cull + LOD + compaction
    // ------------------------------------------------------------------------------------------

    pub fn cull(&mut self, fr: &Frustum, cam: [f32; 3], alpha: f32) {
        self.last_alpha = alpha;
        self.cull_frame = self.cull_frame.wrapping_add(1);
        if self.cull_frame == u32::MAX {
            self.cull_frame = 0;
        }
        let cf = self.cull_frame;
        let pcf = cf.wrapping_sub(1);
        for c in self.counts.iter_mut() {
            *c = 0;
        }
        let n = self.n;
        let p = self.params;
        let use_frustum = p[P_FRUSTUM] > 0.5;
        let max_d2 = p[P_MAX_DIST] * p[P_MAX_DIST];
        let hyst = p[P_LOD_HYST];
        let lod_scale = p[P_LOD_SCALE].max(0.01);
        let sim_near2 = p[P_SIMLOD_NEAR] * p[P_SIMLOD_NEAR];
        let sim_far2 = p[P_SIMLOD_FAR] * p[P_SIMLOD_FAR];
        let sim_lod = p[P_SIMLOD_NEAR] > 0.0;
        let hidden_k = p[P_SIMLOD_HIDDEN].clamp(1.0, 16.0) as u8;
        let planes = fr.with_shadow(
            p[P_SHADOW_LEN],
            [p[P_SHADOW_X], p[P_SHADOW_Y], p[P_SHADOW_Z]],
        );
        let mut sel: [LodSel; MAX_ARCH] = [LodSel::default(); MAX_ARCH];
        for (k, a) in self.archs.iter().enumerate().take(MAX_ARCH) {
            sel[k] = LodSel::new(&a.lod_dist, a.nlods, hyst, lod_scale);
        }
        let cap = self.cap;
        let tick = self.tick;
        let mut visible = 0u32;
        let out = &mut self.out;
        let pout = &mut self.pout;
        let lrec = &mut self.lrec;
        let lseen = &mut self.lseen;

        let mut base = 0usize;
        while base < n {
            let m = (n - base).min(4);
            // interpolate + visibility for up to 4 agents
            let mut ix = [0.0f32; 4];
            let mut iz = [0.0f32; 4];
            let mut iy = [0.0f32; 4];
            let mut rr = [0.0f32; 4];
            for j in 0..m {
                let s = base + j;
                let k = self.last_k[s].max(1) as f32;
                let t = ((tick.wrapping_sub(self.last_tick[s])) as f32 + alpha) / k;
                let t = t.min(1.0);
                ix[j] = self.px[s] + (self.x[s] - self.px[s]) * t;
                iz[j] = self.pz[s] + (self.z[s] - self.pz[s]) * t;
                iy[j] = self.y[s] + self.bcy[s];
                rr[j] = self.brad[s];
            }
            let vis = if use_frustum {
                planes.test4(&ix, &iy, &iz, &rr)
            } else {
                [true; 4]
            };
            for j in 0..m {
                let s = base + j;
                let dx = ix[j] - cam[0];
                let dy = iy[j] - cam[1];
                let dz = iz[j] - cam[2];
                let d2 = dx * dx + dy * dy + dz * dz;
                if sim_lod {
                    self.simk[s] = if d2 > sim_far2 {
                        4
                    } else if d2 > sim_near2 {
                        2
                    } else {
                        1
                    };
                } else {
                    self.simk[s] = 1;
                }
                if !vis[j] || d2 > max_d2 {
                    // off-screen agents only need coarse simulation (positions are still
                    // integrated + interpolated, so they re-enter the view seamlessly)
                    if sim_lod {
                        self.simk[s] = self.simk[s].max(hidden_k);
                    }
                    self.lod[s] = 255;
                    continue;
                }
                let a = self.arch[s] as usize;
                let lod = sel[a].select(d2, self.lod[s]);
                self.lod[s] = lod as u8;
                let arch = &self.archs[a];
                let region = arch.region[lod];
                if region == usize::MAX {
                    continue;
                }
                let slot = self.counts[region] as usize;
                self.counts[region] += 1;
                visible += 1;
                let o = (region * cap + slot) * REC;
                // yaw: shortest-arc interpolation
                let k = self.last_k[s].max(1) as f32;
                let t = (((tick.wrapping_sub(self.last_tick[s])) as f32 + alpha) / k).min(1.0);
                let yaw = self.pyaw[s] + wrap_pi(self.yaw[s] - self.pyaw[s]) * t;
                // animation rows
                let ca = &arch.clips[(self.ca[s] as usize).min(arch.clips.len() - 1)];
                let row_a = clip_row(ca, self.ta[s], self.la[s] != 0);
                let (row_b, w) = if self.fade_rate[s] > 0.0 {
                    let cb = &arch.clips[(self.cb[s] as usize).min(arch.clips.len() - 1)];
                    let f = self.fade[s];
                    (
                        clip_row(cb, self.tb[s], self.lb[s] != 0),
                        f * f * (3.0 - 2.0 * f),
                    )
                } else {
                    (row_a, 0.0)
                };
                let flags = (lod as u32) | (((self.flags[s] & FLAG_HIGHLIGHT) as u32) << 2);
                let wq = (w * 1023.0 + 0.5) as u32 + 1024 * flags;
                let sq = (((self.scale[s] - 0.5) / 1.5).clamp(0.0, 1.0) * 255.0 + 0.5) as u32;
                let tq = pack565(self.tint[s]) | (sq << 16);
                let rec = [ix[j], self.y[s], iz[j], yaw, row_a, row_b, wq as f32, tq as f32];
                out[o..o + REC].copy_from_slice(&rec);
                let l = s * REC;
                if lseen[s] == pcf {
                    pout[o..o + REC].copy_from_slice(&lrec[l..l + REC]);
                } else {
                    // not drawn last frame (spawned, teleported, entered the view): no motion
                    pout[o..o + REC].copy_from_slice(&rec);
                }
                lrec[l..l + REC].copy_from_slice(&rec);
                lseen[s] = cf;
            }
            base += 4;
        }
        self.stats[0] = visible as f32;
    }

    /// Ray pick against vertical capsules (interpolated positions). Returns id or -1.
    pub fn pick(&self, o: [f32; 3], d: [f32; 3], max_t: f32) -> i32 {
        let mut best_t = max_t;
        let mut best = -1i32;
        let alpha = self.last_alpha;
        for s in 0..self.n {
            let k = self.last_k[s].max(1) as f32;
            let t = (((self.tick.wrapping_sub(self.last_tick[s])) as f32 + alpha) / k).min(1.0);
            let x = self.px[s] + (self.x[s] - self.px[s]) * t;
            let z = self.pz[s] + (self.z[s] - self.pz[s]) * t;
            let arch = &self.archs[self.arch[s] as usize];
            let h = arch.height * self.scale[s];
            let r = (self.radius[s] * 1.15).max(0.05);
            if let Some(tt) = ray_capsule(o, d, [x, self.y[s] + r, z], h - 2.0 * r, r) {
                if tt < best_t {
                    best_t = tt;
                    best = self.slot_to_id[s] as i32;
                }
            }
        }
        best
    }

    pub fn add_obstacle(&mut self, o: Obstacle) -> usize {
        self.nav.obstacles.push(o);
        self.nav.rebuild_buckets();
        self.nav.obstacles.len() - 1
    }
}

#[inline]
pub fn clip_row(c: &Clip, t: f32, looped: bool) -> f32 {
    let f = t * c.fps;
    let f = if looped {
        let m = f - c.frames * (f / c.frames).floor();
        m.min(c.frames - 1e-3).max(0.0)
    } else {
        f.clamp(0.0, c.frames)
    };
    c.start + f
}

#[inline]
pub fn pack565(rgb: u32) -> u32 {
    if rgb == 0 {
        return 0;
    }
    let r = (rgb >> 16) & 255;
    let g = (rgb >> 8) & 255;
    let b = rgb & 255;
    let v = ((r * 31 + 127) / 255) << 11 | ((g * 63 + 127) / 255) << 5 | ((b * 31 + 127) / 255);
    v.max(1)
}

/// Ray (origin o, unit dir d) vs vertical capsule (base centre p, segment height h, radius r).
fn ray_capsule(o: [f32; 3], d: [f32; 3], p: [f32; 3], h: f32, r: f32) -> Option<f32> {
    // closest points between the ray and the segment p..p+(0,h,0)
    let w = [o[0] - p[0], o[1] - p[1], o[2] - p[2]];
    let b = d[1];
    let dd = 1.0;
    let ee = 1.0;
    let dw = d[0] * w[0] + d[1] * w[1] + d[2] * w[2];
    let uw = w[1];
    let den = dd * ee - b * b;
    let (mut sc, mut tc);
    if den < 1e-6 {
        sc = 0.0;
        tc = uw;
    } else {
        sc = (b * uw - ee * dw) / den;
        tc = (dd * uw - b * dw) / den;
    }
    let h = h.max(0.0);
    tc = tc.clamp(0.0, h);
    sc = (tc * b - dw).max(0.0);
    let cx = o[0] + d[0] * sc - p[0];
    let cy = o[1] + d[1] * sc - (p[1] + tc);
    let cz = o[2] + d[2] * sc - p[2];
    if cx * cx + cy * cy + cz * cz <= r * r {
        Some(sc)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cull::Frustum;

    fn test_crowd(cap: usize) -> Crowd {
        let mut c = Crowd::new(cap, -50.0, -50.0, 50.0, 50.0, 1.5, 1.0);
        let mut a = Arche::default();
        a.clips = vec![
            Clip {
                start: 0.0,
                frames: 30.0,
                dur: 1.0,
                fps: 30.0,
            }, // idle
            Clip {
                start: 31.0,
                frames: 30.0,
                dur: 1.0,
                fps: 30.0,
            }, // walk
            Clip {
                start: 62.0,
                frames: 20.0,
                dur: 0.66,
                fps: 30.0,
            }, // run
            Clip {
                start: 83.0,
                frames: 60.0,
                dur: 2.0,
                fps: 30.0,
            }, // wave
        ];
        a.idle = vec![0];
        a.walk = 1;
        a.walk_speed = 1.4;
        a.run = 2;
        a.run_speed = 3.5;
        a.actions = vec![ActionDef {
            clip: 3,
            looped: false,
            min_t: 0.0,
            max_t: 0.0,
            weight: 1.0,
        }];
        a.nlods = 3;
        a.lod_dist = [10.0, 30.0, 1e9, 1e9];
        c.archs.push(a);
        c.alloc_output();
        c
    }

    #[test]
    fn spawn_despawn_keeps_ids_stable() {
        let mut c = test_crowd(16);
        let ids: Vec<i32> = (0..10)
            .map(|i| c.spawn(0, i as f32, 0.0, 0.0, 0.0, 1.0, 0, 0.3, 0.0))
            .collect();
        assert!(c.despawn(ids[3] as u32));
        assert_eq!(c.n, 9);
        // id 9 moved into slot 3 but must still resolve to x = 9
        let s = c.slot(ids[9] as u32).unwrap();
        assert_eq!(c.x[s], 9.0);
        assert!(c.slot(ids[3] as u32).is_none());
        let again = c.spawn(0, 42.0, 0.0, 0.0, 0.0, 1.0, 0, 0.3, 0.0);
        assert_eq!(again, ids[3]);
        assert_eq!(c.x[c.slot(again as u32).unwrap()], 42.0);
    }

    #[test]
    fn dense_crowd_does_not_interpenetrate() {
        let mut c = test_crowd(600);
        let mut seed = 7u32;
        // 400 agents dropped in a 10x10 m square (heavily overlapping), all seeking the centre
        for _ in 0..400 {
            let x = rand01(&mut seed) * 10.0 - 5.0;
            let z = rand01(&mut seed) * 10.0 - 5.0;
            let id = c.spawn(0, x, 0.0, z, 0.0, 1.0, 0, 0.3, 0.0) as u32;
            let s = c.slot(id).unwrap();
            c.set_goal(s, 0.0, 0.0, -1);
        }
        for _ in 0..300 {
            c.step(1.0 / 30.0);
        }
        // measure the worst pairwise overlap
        let mut worst = 0.0f32;
        for i in 0..c.n {
            for j in i + 1..c.n {
                let d = ((c.x[i] - c.x[j]).powi(2) + (c.z[i] - c.z[j]).powi(2)).sqrt();
                worst = worst.max(c.radius[i] + c.radius[j] - d);
            }
        }
        // agents are 0.6 m wide: allow a few cm of residual squeeze at the pile centre
        assert!(worst < 0.12, "max overlap {worst}");
    }

    #[test]
    fn agents_reach_goal_and_stop() {
        let mut c = test_crowd(4);
        let id = c.spawn(0, -10.0, 0.0, 0.0, 0.0, 1.0, 0, 0.3, 1.4) as u32;
        let s = c.slot(id).unwrap();
        c.set_goal(s, 10.0, 0.0, -1);
        for _ in 0..30 * 30 {
            c.step(1.0 / 30.0);
            c.advance(1.0 / 30.0);
        }
        let s = c.slot(id).unwrap();
        assert!((c.x[s] - 10.0).abs() < 1.0, "x = {}", c.x[s]);
        assert_eq!(c.phase[s], PH_ARRIVED);
        let v = (c.vx[s].powi(2) + c.vz[s].powi(2)).sqrt();
        assert!(v < 0.1);
        assert_eq!(c.loco[s], 0, "should be idling");
    }

    #[test]
    fn obstacle_is_never_entered() {
        let mut c = test_crowd(64);
        c.add_obstacle(Obstacle::circle(0.0, 0.0, 3.0));
        c.nav.rebuild_blocked();
        for k in 0..40 {
            let id = c.spawn(
                0,
                -15.0,
                0.0,
                (k as f32 - 20.0) * 0.4,
                0.0,
                1.0,
                0,
                0.3,
                1.4,
            ) as u32;
            let s = c.slot(id).unwrap();
            c.set_goal(s, 15.0, -(k as f32 - 20.0) * 0.4, -1);
        }
        for _ in 0..600 {
            c.step(1.0 / 30.0);
            for s in 0..c.n {
                let d = (c.x[s].powi(2) + c.z[s].powi(2)).sqrt();
                assert!(d > 3.0 + c.radius[s] - 0.02, "agent inside obstacle: d={d}");
            }
        }
    }

    #[test]
    fn locomotion_clip_follows_speed() {
        let mut c = test_crowd(4);
        let id = c.spawn(0, 0.0, 0.0, 0.0, 0.0, 1.0, 0, 0.3, 3.6) as u32;
        let s = c.slot(id).unwrap();
        c.set_goal(s, 40.0, 0.0, -1);
        for _ in 0..90 {
            c.step(1.0 / 30.0);
            c.advance(1.0 / 30.0);
        }
        let s = c.slot(id).unwrap();
        assert_eq!(c.loco[s], 2, "running");
        let front = if c.fade_rate[s] > 0.0 {
            c.cb[s]
        } else {
            c.ca[s]
        };
        assert_eq!(front, 2);
        let rate = if c.fade_rate[s] > 0.0 {
            c.rb[s]
        } else {
            c.ra[s]
        };
        assert!((rate - 3.6 / 3.5).abs() < 0.15, "rate {rate}");
    }

    #[test]
    fn crossfade_completes_and_rows_are_in_range() {
        let mut c = test_crowd(4);
        let id = c.spawn(0, 0.0, 0.0, 0.0, 0.0, 1.0, 0, 0.3, 0.0) as u32;
        let s = c.slot(id).unwrap();
        c.play(s, 3, 0.25, false, 1.0, 0.0);
        assert!(c.fade_rate[s] > 0.0);
        let fr = Frustum::everything();
        for _ in 0..10 {
            c.advance(1.0 / 60.0);
            c.cull(&fr, [0.0, 1.0, 5.0], 0.5);
            let r = 0; // lod 0 region
            assert_eq!(c.counts[r], 1);
            let ra = c.out[4];
            let rb = c.out[5];
            assert!(ra >= 0.0 && ra <= 30.0, "row a {ra}");
            assert!(rb >= 83.0 && rb <= 143.0, "row b {rb}");
        }
        for _ in 0..30 {
            c.advance(1.0 / 60.0);
        }
        assert_eq!(c.fade_rate[s], 0.0);
        assert_eq!(c.ca[s], 3);
        // one-shot finishes and returns to idle loco
        for _ in 0..90 {
            c.step(1.0 / 30.0);
            c.advance(1.0 / 30.0);
        }
        assert_eq!(c.act[s], 0);
        let front = if c.fade_rate[s] > 0.0 {
            c.cb[s]
        } else {
            c.ca[s]
        };
        assert_eq!(front, 0);
    }

    #[test]
    fn cull_compacts_by_lod_with_hysteresis() {
        let mut c = test_crowd(64);
        for i in 0..40 {
            c.spawn(0, i as f32, 0.0, 0.0, 0.0, 1.0, 0, 0.3, 0.0);
        }
        let fr = Frustum::everything();
        c.cull(&fr, [0.0, 0.0, 0.0], 0.0);
        let total: u32 = c.counts.iter().sum();
        assert_eq!(total, 40);
        assert!(c.counts[0] >= 9 && c.counts[0] <= 11);
        assert!(c.counts[1] >= 19 && c.counts[1] <= 21);
        // records in region 1 are packed contiguously and all farther than lod0 distance
        for k in 0..c.counts[1] as usize {
            let x = c.out[(c.cap + k) * REC];
            assert!(x >= 9.0 && x <= 31.0, "x {x}");
        }
        // hysteresis: an agent sitting just past the threshold keeps its finer LOD
        let s = c.slot(10).unwrap();
        c.x[s] = 10.5;
        c.px[s] = 10.5;
        c.lod[s] = 0;
        c.cull(&fr, [0.0, 0.0, 0.0], 0.0);
        assert_eq!(c.lod[s], 0, "hysteresis should keep lod 0 at 10.5 m");
        c.lod[s] = 255;
        c.cull(&fr, [0.0, 0.0, 0.0], 0.0);
        assert_eq!(c.lod[s], 1);
    }

    #[test]
    fn prev_records_follow_agents_across_compaction() {
        let mut c = test_crowd(16);
        for i in 0..4 {
            c.spawn(0, i as f32, 0.0, 0.0, 0.0, 1.0, 0, 0.3, 0.0);
        }
        let fr = Frustum::everything();
        c.cull(&fr, [0.0, 0.0, 0.0], 0.0);
        // first frame: no history -> previous == current
        assert_eq!(c.pout[0..REC], c.out[0..REC]);
        // move agent 1, despawn agent 0 (slot compaction), cull again
        let s1 = c.slot(1).unwrap();
        c.x[s1] = 1.5;
        c.px[s1] = 1.5;
        c.despawn(0);
        c.cull(&fr, [0.0, 0.0, 0.0], 0.0);
        let n = c.counts[0] as usize;
        let mut found = false;
        for k in 0..n {
            let o = k * REC;
            if (c.out[o] - 1.5).abs() < 1e-6 {
                assert!((c.pout[o] - 1.0).abs() < 1e-6, "previous x of the moved agent");
                found = true;
            } else {
                assert_eq!(c.out[o], c.pout[o], "static agents have no motion");
            }
        }
        assert!(found);
    }

    #[test]
    fn frustum_rejects_behind_camera() {
        let mut c = test_crowd(8);
        c.spawn(0, 0.0, 0.0, -10.0, 0.0, 1.0, 0, 0.3, 0.0);
        c.spawn(0, 0.0, 0.0, 10.0, 0.0, 1.0, 0, 0.3, 0.0);
        // camera at origin looking down -Z: single plane z < 0 (normal -Z) + far planes open
        let fr = Frustum::from_planes(&[0.0, 0.0, -1.0, 0.0]);
        c.cull(&fr, [0.0, 0.0, 0.0], 0.0);
        assert_eq!(c.stats[0], 1.0);
    }

    #[test]
    fn fast_atan2_matches() {
        for k in 0..1000 {
            let a = k as f32 * 0.0137 - 6.0;
            let (y, x) = (a.sin() * 3.0, a.cos() * 3.0);
            assert!((fast_atan2(y, x) - y.atan2(x)).abs() < 0.003);
        }
    }

    #[test]
    fn pick_hits_nearest() {
        let mut c = test_crowd(8);
        let a = c.spawn(0, 0.0, 0.0, -5.0, 0.0, 1.0, 0, 0.3, 0.0);
        let _b = c.spawn(0, 0.0, 0.0, -10.0, 0.0, 1.0, 0, 0.3, 0.0);
        let hit = c.pick([0.0, 1.0, 0.0], [0.0, 0.0, -1.0], 1e9);
        assert_eq!(hit, a);
        let miss = c.pick([3.0, 1.0, 0.0], [0.0, 0.0, -1.0], 1e9);
        assert_eq!(miss, -1);
    }
}

#[cfg(test)]
mod bench {
    use super::*;
    use crate::cull::Frustum;

    /// `cargo test -p nextgen-horde --release -- --ignored --nocapture bench_50k`
    #[test]
    #[ignore]
    fn bench_50k() {
        let mut c = Crowd::new(50_000, -160.0, -160.0, 160.0, 160.0, 1.5, 2.0);
        let mut a = Arche::default();
        a.clips = vec![
            Clip {
                start: 0.0,
                frames: 30.0,
                dur: 1.0,
                fps: 30.0,
            },
            Clip {
                start: 31.0,
                frames: 30.0,
                dur: 1.0,
                fps: 30.0,
            },
            Clip {
                start: 62.0,
                frames: 20.0,
                dur: 0.66,
                fps: 30.0,
            },
        ];
        a.idle = vec![0];
        a.walk = 1;
        a.run = 2;
        a.nlods = 3;
        a.lod_dist = [15.0, 40.0, 1e9, 1e9];
        c.archs.push(a);
        c.alloc_output();
        for k in 0..12 {
            let t = k as f32 / 12.0 * std::f32::consts::TAU;
            c.add_obstacle(Obstacle::circle(t.cos() * 60.0, t.sin() * 60.0, 4.0));
        }
        c.nav.rebuild_blocked();
        for k in 0..4 {
            let t = k as f32 / 4.0 * std::f32::consts::TAU;
            let f = c.nav.add_field(t.cos() * 130.0, t.sin() * 130.0, 8.0);
            c.flow_goals.push(f as u16);
        }
        let mut seed = 3u32;
        for _ in 0..50_000 {
            let x = rand01(&mut seed) * 300.0 - 150.0;
            let z = rand01(&mut seed) * 300.0 - 150.0;
            let id = c.spawn(0, x, 0.0, z, 0.0, 1.0, 0, 0.3, 0.0) as u32;
            let s = c.slot(id).unwrap();
            c.set_behavior(
                s,
                if rand01(&mut seed) < 0.7 {
                    BEH_FLOW
                } else {
                    BEH_WANDER
                },
            );
        }
        if let Ok(v) = std::env::var("BENCH_AVOID") {
            let v: f32 = v.parse().unwrap();
            c.params[P_AVOID] = v;
            c.params[P_SEPARATION] = v;
        }
        c.debug_skip_nb = std::env::var("BENCH_NONB").is_ok();
        if std::env::var("BENCH_NOPROJ").is_ok() {
            c.params[P_PROJECT] = 0.0;
        }
        for _ in 0..30 {
            c.step(1.0 / 30.0);
        }
        let t0 = std::time::Instant::now();
        for _ in 0..60 {
            c.step(1.0 / 30.0);
        }
        let step_ms = t0.elapsed().as_secs_f64() * 1000.0 / 60.0;
        c.params[P_SUBSTEPS] = 8.0;
        let t0 = std::time::Instant::now();
        for _ in 0..480 {
            c.step(1.0 / 240.0);
        }
        let sub_ms = t0.elapsed().as_secs_f64() * 1000.0 / 480.0;
        println!(
            "staggered (B=8): {sub_ms:.3} ms per sub-tick, {:.2} ms per 1/30 s",
            sub_ms * 8.0
        );
        let fr = Frustum::everything();
        let t0 = std::time::Instant::now();
        for _ in 0..60 {
            c.advance(1.0 / 120.0);
            c.cull(&fr, [0.0, 30.0, 0.0], 0.5);
        }
        let cull_ms = t0.elapsed().as_secs_f64() * 1000.0 / 60.0;
        let t0 = std::time::Instant::now();
        for _ in 0..60 {
            c.grid.build(&c.x, &c.z, &c.vx, &c.vz, &c.radius, c.n);
        }
        let grid_ms = t0.elapsed().as_secs_f64() * 1000.0 / 60.0;
        println!("grid {grid_ms:.2} ms");
        println!(
            "50k: step {step_ms:.2} ms, advance+cull {cull_ms:.2} ms, pairs {}",
            c.stats[2]
        );
    }
}
