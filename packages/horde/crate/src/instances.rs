//! Static instance sets (props, foliage): same frustum / LOD / compaction path as the crowd,
//! without simulation. Records: (x, y, z, yaw) (scale, tint24, phase, lod).

use crate::cull::{Frustum, LodSel};

pub const IREC: usize = 8;
pub const MAX_ILOD: usize = 4;

pub struct InstanceSet {
    pub cap: usize,
    pub n: usize,
    pub x: Vec<f32>,
    pub y: Vec<f32>,
    pub z: Vec<f32>,
    pub yaw: Vec<f32>,
    pub scale: Vec<f32>,
    pub phase: Vec<f32>,
    pub tint: Vec<u32>,
    pub lod: Vec<u8>,
    /// Unit-scale bounding sphere: centre height + radius.
    pub bound_cy: f32,
    pub bound_r: f32,
    pub nlods: usize,
    pub lod_dist: [f32; 4],
    pub hyst: f32,
    pub lod_scale: f32,
    pub max_dist: f32,
    pub frustum: bool,
    pub out: Vec<f32>,
    pub counts: [u32; MAX_ILOD],
}

impl InstanceSet {
    pub fn new(cap: usize, nlods: usize) -> InstanceSet {
        let f = || vec![0.0f32; cap];
        let nl = nlods.clamp(1, MAX_ILOD);
        InstanceSet {
            cap,
            n: 0,
            x: f(),
            y: f(),
            z: f(),
            yaw: f(),
            scale: vec![1.0; cap],
            phase: f(),
            tint: vec![0; cap],
            lod: vec![255; cap],
            bound_cy: 0.0,
            bound_r: 1.0,
            nlods: nl,
            lod_dist: [1e9; 4],
            hyst: 0.08,
            lod_scale: 1.0,
            max_dist: 1e9,
            frustum: true,
            out: vec![0.0; nl * cap * IREC],
            counts: [0; MAX_ILOD],
        }
    }

    pub fn cull(&mut self, fr: &Frustum, cam: [f32; 3]) {
        self.counts = [0; MAX_ILOD];
        let sel = LodSel::new(&self.lod_dist, self.nlods, self.hyst, self.lod_scale);
        let max_d2 = self.max_dist * self.max_dist;
        let n = self.n;
        let cap = self.cap;
        let mut base = 0;
        while base < n {
            let m = (n - base).min(4);
            let mut cx = [0.0f32; 4];
            let mut cy = [0.0f32; 4];
            let mut cz = [0.0f32; 4];
            let mut r = [0.0f32; 4];
            for j in 0..m {
                let s = base + j;
                cx[j] = self.x[s];
                cy[j] = self.y[s] + self.bound_cy * self.scale[s];
                cz[j] = self.z[s];
                r[j] = self.bound_r * self.scale[s];
            }
            let vis = if self.frustum {
                fr.test4(&cx, &cy, &cz, &r)
            } else {
                [true; 4]
            };
            for j in 0..m {
                let s = base + j;
                let dx = cx[j] - cam[0];
                let dy = cy[j] - cam[1];
                let dz = cz[j] - cam[2];
                let d2 = dx * dx + dy * dy + dz * dz;
                if !vis[j] || d2 > max_d2 {
                    self.lod[s] = 255;
                    continue;
                }
                let l = sel.select(d2, self.lod[s]);
                self.lod[s] = l as u8;
                let k = self.counts[l] as usize;
                self.counts[l] += 1;
                let o = (l * cap + k) * IREC;
                let out = &mut self.out[o..o + IREC];
                out[0] = self.x[s];
                out[1] = self.y[s];
                out[2] = self.z[s];
                out[3] = self.yaw[s];
                out[4] = self.scale[s];
                out[5] = (self.tint[s] & 0xFF_FFFF) as f32;
                out[6] = self.phase[s];
                out[7] = l as f32;
            }
            base += 4;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn instances_compact_per_lod() {
        let mut set = InstanceSet::new(100, 2);
        set.lod_dist = [10.0, 1e9, 1e9, 1e9];
        for i in 0..100 {
            set.x[i] = i as f32;
        }
        set.n = 100;
        set.max_dist = 50.0;
        set.cull(&Frustum::everything(), [0.0, 0.0, 0.0]);
        assert_eq!(set.counts[0], 11);
        assert_eq!(set.counts[1], 40);
        assert_eq!(set.out[(1 * 100 + 0) * IREC], 11.0);
    }
}
