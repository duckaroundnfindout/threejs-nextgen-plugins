//! Minimal 4-lane f32 vector used by the hot neighbour loops: wasm `simd128` on wasm32, plain
//! arrays elsewhere (native unit tests; LLVM vectorises those itself).

use core::ops::{Add, Div, Mul, Neg, Sub};

#[cfg(target_arch = "wasm32")]
use core::arch::wasm32::*;

#[cfg(target_arch = "wasm32")]
#[derive(Clone, Copy)]
pub struct F4(v128);
#[cfg(target_arch = "wasm32")]
#[derive(Clone, Copy)]
pub struct M4(v128);

#[cfg(not(target_arch = "wasm32"))]
#[derive(Clone, Copy)]
pub struct F4([f32; 4]);
#[cfg(not(target_arch = "wasm32"))]
#[derive(Clone, Copy)]
pub struct M4([bool; 4]);

#[cfg(target_arch = "wasm32")]
impl F4 {
    #[inline(always)]
    pub fn splat(v: f32) -> F4 {
        F4(f32x4_splat(v))
    }
    /// Unaligned load of `s[i..i+4]` (caller guarantees `i + 4 <= s.len()`).
    #[inline(always)]
    pub fn load(s: &[f32], i: usize) -> F4 {
        debug_assert!(i + 4 <= s.len());
        unsafe { F4(v128_load(s.as_ptr().add(i) as *const v128)) }
    }
    #[inline(always)]
    pub fn sqrt(self) -> F4 {
        F4(f32x4_sqrt(self.0))
    }
    #[inline(always)]
    pub fn max(self, o: F4) -> F4 {
        F4(f32x4_pmax(self.0, o.0))
    }
    #[inline(always)]
    pub fn min(self, o: F4) -> F4 {
        F4(f32x4_pmin(self.0, o.0))
    }
    #[inline(always)]
    pub fn lt(self, o: F4) -> M4 {
        M4(f32x4_lt(self.0, o.0))
    }
    #[inline(always)]
    pub fn gt(self, o: F4) -> M4 {
        M4(f32x4_gt(self.0, o.0))
    }
    #[inline(always)]
    pub fn select(m: M4, a: F4, b: F4) -> F4 {
        F4(v128_bitselect(a.0, b.0, m.0))
    }
    #[inline(always)]
    pub fn sum(self) -> f32 {
        f32x4_extract_lane::<0>(self.0)
            + f32x4_extract_lane::<1>(self.0)
            + f32x4_extract_lane::<2>(self.0)
            + f32x4_extract_lane::<3>(self.0)
    }
    #[inline(always)]
    pub fn hmin(self) -> f32 {
        f32x4_extract_lane::<0>(self.0)
            .min(f32x4_extract_lane::<1>(self.0))
            .min(f32x4_extract_lane::<2>(self.0).min(f32x4_extract_lane::<3>(self.0)))
    }
    /// Lanes (base + j) < end.
    #[inline(always)]
    pub fn lanes_below(base: usize, end: usize) -> M4 {
        let b = i32x4_splat(base as i32);
        let idx = i32x4_add(b, i32x4(0, 1, 2, 3));
        M4(i32x4_lt(idx, i32x4_splat(end as i32)))
    }
}

#[cfg(target_arch = "wasm32")]
impl M4 {
    #[inline(always)]
    pub fn and(self, o: M4) -> M4 {
        M4(v128_and(self.0, o.0))
    }
    #[inline(always)]
    pub fn any(self) -> bool {
        v128_any_true(self.0)
    }
    #[inline(always)]
    pub fn count(self) -> u32 {
        i32x4_bitmask(self.0).count_ones()
    }
}

#[cfg(target_arch = "wasm32")]
macro_rules! binop {
    ($tr:ident, $f:ident, $op:ident) => {
        impl $tr for F4 {
            type Output = F4;
            #[inline(always)]
            fn $f(self, o: F4) -> F4 {
                F4($op(self.0, o.0))
            }
        }
    };
}
#[cfg(target_arch = "wasm32")]
binop!(Add, add, f32x4_add);
#[cfg(target_arch = "wasm32")]
binop!(Sub, sub, f32x4_sub);
#[cfg(target_arch = "wasm32")]
binop!(Mul, mul, f32x4_mul);
#[cfg(target_arch = "wasm32")]
binop!(Div, div, f32x4_div);
#[cfg(target_arch = "wasm32")]
impl Neg for F4 {
    type Output = F4;
    #[inline(always)]
    fn neg(self) -> F4 {
        F4(f32x4_neg(self.0))
    }
}

// ---------------------------------------------------------------------------------------------
// scalar fallback
// ---------------------------------------------------------------------------------------------

#[cfg(not(target_arch = "wasm32"))]
impl F4 {
    #[inline(always)]
    pub fn splat(v: f32) -> F4 {
        F4([v; 4])
    }
    #[inline(always)]
    pub fn load(s: &[f32], i: usize) -> F4 {
        F4([s[i], s[i + 1], s[i + 2], s[i + 3]])
    }
    #[inline(always)]
    pub fn sqrt(self) -> F4 {
        F4(self.0.map(|v| v.sqrt()))
    }
    #[inline(always)]
    pub fn max(self, o: F4) -> F4 {
        F4([0, 1, 2, 3].map(|k| {
            if o.0[k] > self.0[k] {
                o.0[k]
            } else {
                self.0[k]
            }
        }))
    }
    #[inline(always)]
    pub fn min(self, o: F4) -> F4 {
        F4([0, 1, 2, 3].map(|k| {
            if o.0[k] < self.0[k] {
                o.0[k]
            } else {
                self.0[k]
            }
        }))
    }
    #[inline(always)]
    pub fn lt(self, o: F4) -> M4 {
        M4([0, 1, 2, 3].map(|k| self.0[k] < o.0[k]))
    }
    #[inline(always)]
    pub fn gt(self, o: F4) -> M4 {
        M4([0, 1, 2, 3].map(|k| self.0[k] > o.0[k]))
    }
    #[inline(always)]
    pub fn select(m: M4, a: F4, b: F4) -> F4 {
        F4([0, 1, 2, 3].map(|k| if m.0[k] { a.0[k] } else { b.0[k] }))
    }
    #[inline(always)]
    pub fn sum(self) -> f32 {
        self.0[0] + self.0[1] + self.0[2] + self.0[3]
    }
    #[inline(always)]
    pub fn hmin(self) -> f32 {
        self.0[0].min(self.0[1]).min(self.0[2].min(self.0[3]))
    }
    #[inline(always)]
    pub fn lanes_below(base: usize, end: usize) -> M4 {
        M4([0, 1, 2, 3].map(|k| base + k < end))
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl M4 {
    #[inline(always)]
    pub fn and(self, o: M4) -> M4 {
        M4([0, 1, 2, 3].map(|k| self.0[k] && o.0[k]))
    }
    #[inline(always)]
    pub fn any(self) -> bool {
        self.0.iter().any(|&b| b)
    }
    #[inline(always)]
    pub fn count(self) -> u32 {
        self.0.iter().filter(|&&b| b).count() as u32
    }
}

#[cfg(not(target_arch = "wasm32"))]
macro_rules! binop {
    ($tr:ident, $f:ident, $op:tt) => {
        impl $tr for F4 {
            type Output = F4;
            #[inline(always)]
            fn $f(self, o: F4) -> F4 {
                F4([self.0[0] $op o.0[0], self.0[1] $op o.0[1], self.0[2] $op o.0[2], self.0[3] $op o.0[3]])
            }
        }
    };
}
#[cfg(not(target_arch = "wasm32"))]
binop!(Add, add, +);
#[cfg(not(target_arch = "wasm32"))]
binop!(Sub, sub, -);
#[cfg(not(target_arch = "wasm32"))]
binop!(Mul, mul, *);
#[cfg(not(target_arch = "wasm32"))]
binop!(Div, div, /);
#[cfg(not(target_arch = "wasm32"))]
impl Neg for F4 {
    type Output = F4;
    #[inline(always)]
    fn neg(self) -> F4 {
        F4(self.0.map(|v| -v))
    }
}
