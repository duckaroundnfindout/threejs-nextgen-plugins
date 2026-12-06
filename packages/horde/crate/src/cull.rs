//! Frustum tests (simd128 on wasm, 4 spheres per iteration) and distance-LOD selection with
//! hysteresis. Shared by the crowd and the static instance sets.

#[cfg(target_arch = "wasm32")]
use core::arch::wasm32::*;

#[derive(Clone, Copy, Debug)]
pub struct Frustum {
    /// 6 planes (nx, ny, nz, w); a point p is inside when n.p + w >= 0.
    pub p: [[f32; 4]; 6],
}

impl Frustum {
    pub fn everything() -> Frustum {
        Frustum {
            p: [[0.0, 0.0, 0.0, 1e30]; 6],
        }
    }
    pub fn from_planes(src: &[f32]) -> Frustum {
        let mut f = Frustum::everything();
        for k in 0..(src.len() / 4).min(6) {
            f.p[k] = [src[k * 4], src[k * 4 + 1], src[k * 4 + 2], src[k * 4 + 3]];
        }
        f
    }
    /// Extrude the frustum backwards along the light direction so objects outside the view that
    /// cast a shadow *into* it survive (cheap shadow-caster culling). `to_light` is a unit
    /// vector pointing towards the light; `len` the maximum shadow length.
    pub fn with_shadow(&self, len: f32, to_light: [f32; 3]) -> Frustum {
        if len <= 0.0 {
            return *self;
        }
        let mut f = *self;
        for pl in f.p.iter_mut() {
            // the shadow of a sphere at c reaches c - L*len; keep it if either end is inside
            let e = -len * (pl[0] * to_light[0] + pl[1] * to_light[1] + pl[2] * to_light[2]);
            if e > 0.0 {
                pl[3] += e;
            }
        }
        f
    }

    #[inline]
    pub fn test1(&self, x: f32, y: f32, z: f32, r: f32) -> bool {
        for pl in self.p.iter() {
            if pl[0] * x + pl[1] * y + pl[2] * z + pl[3] < -r {
                return false;
            }
        }
        true
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[inline]
    pub fn test4(&self, x: &[f32; 4], y: &[f32; 4], z: &[f32; 4], r: &[f32; 4]) -> [bool; 4] {
        [
            self.test1(x[0], y[0], z[0], r[0]),
            self.test1(x[1], y[1], z[1], r[1]),
            self.test1(x[2], y[2], z[2], r[2]),
            self.test1(x[3], y[3], z[3], r[3]),
        ]
    }

    #[cfg(target_arch = "wasm32")]
    #[inline]
    pub fn test4(&self, x: &[f32; 4], y: &[f32; 4], z: &[f32; 4], r: &[f32; 4]) -> [bool; 4] {
        unsafe {
            let vx = v128_load(x.as_ptr() as *const v128);
            let vy = v128_load(y.as_ptr() as *const v128);
            let vz = v128_load(z.as_ptr() as *const v128);
            let nr = f32x4_neg(v128_load(r.as_ptr() as *const v128));
            let mut ok = u32x4_splat(u32::MAX);
            for pl in self.p.iter() {
                let d = f32x4_add(
                    f32x4_add(
                        f32x4_mul(f32x4_splat(pl[0]), vx),
                        f32x4_mul(f32x4_splat(pl[1]), vy),
                    ),
                    f32x4_add(f32x4_mul(f32x4_splat(pl[2]), vz), f32x4_splat(pl[3])),
                );
                ok = v128_and(ok, f32x4_ge(d, nr));
            }
            let m = i32x4_bitmask(ok);
            [m & 1 != 0, m & 2 != 0, m & 4 != 0, m & 8 != 0]
        }
    }
}

/// Distance LOD selection with hysteresis. Thresholds are the *far* edge of each LOD.
#[derive(Clone, Copy, Debug)]
pub struct LodSel {
    pub n: usize,
    pub up: [f32; 4],
    pub down: [f32; 4],
    pub raw: [f32; 4],
}

impl Default for LodSel {
    fn default() -> Self {
        LodSel {
            n: 1,
            up: [f32::INFINITY; 4],
            down: [f32::INFINITY; 4],
            raw: [f32::INFINITY; 4],
        }
    }
}

impl LodSel {
    pub fn new(dist: &[f32; 4], n: usize, hyst: f32, scale: f32) -> LodSel {
        let mut s = LodSel {
            n: n.clamp(1, 4),
            ..Default::default()
        };
        for l in 0..s.n.saturating_sub(1) {
            let d = dist[l] * scale;
            s.raw[l] = d * d;
            s.up[l] = (d * (1.0 + hyst)) * (d * (1.0 + hyst));
            s.down[l] = (d * (1.0 - hyst)) * (d * (1.0 - hyst));
        }
        s
    }

    #[inline]
    pub fn select(&self, d2: f32, prev: u8) -> usize {
        let last = self.n - 1;
        if prev as usize > last {
            let mut l = 0;
            while l < last && d2 > self.raw[l] {
                l += 1;
            }
            return l;
        }
        let mut l = prev as usize;
        while l < last && d2 > self.up[l] {
            l += 1;
        }
        while l > 0 && d2 < self.down[l - 1] {
            l -= 1;
        }
        l
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn shadow_extrusion_keeps_casters_behind_side_plane() {
        // single plane x >= 0 (normal +x). Light from +x side shining towards -x... shadows go
        // towards -L. With L = (-1, 0, 0) (light at -x), shadows extend to +x: an object at
        // x = -3 casts into the view.
        let f = Frustum::from_planes(&[1.0, 0.0, 0.0, 0.0]);
        assert!(!f.test1(-3.0, 0.0, 0.0, 0.5));
        let fs = f.with_shadow(5.0, [-1.0, 0.0, 0.0]);
        assert!(fs.test1(-3.0, 0.0, 0.0, 0.5));
        // light from the other side: no extrusion
        let fs = f.with_shadow(5.0, [1.0, 0.0, 0.0]);
        assert!(!fs.test1(-3.0, 0.0, 0.0, 0.5));
    }
    #[test]
    fn lod_hysteresis() {
        let s = LodSel::new(&[10.0, 20.0, 0.0, 0.0], 3, 0.1, 1.0);
        assert_eq!(s.select(10.5 * 10.5, 255), 1);
        assert_eq!(s.select(10.5 * 10.5, 0), 0);
        assert_eq!(s.select(11.5 * 11.5, 0), 1);
        assert_eq!(s.select(9.5 * 9.5, 1), 1);
        assert_eq!(s.select(8.5 * 8.5, 1), 0);
        assert_eq!(s.select(50.0 * 50.0, 0), 2);
        assert_eq!(s.select(1.0, 2), 0);
    }
}
