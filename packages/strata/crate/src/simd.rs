//! Minimal 4-wide f32 SIMD abstraction: `core::arch::wasm32` simd128 on wasm, a plain
//! `[f32; 4]` fallback elsewhere (so `cargo test` runs natively with identical semantics).

#[cfg(target_arch = "wasm32")]
mod imp {
    use core::arch::wasm32::*;

    #[derive(Clone, Copy)]
    pub struct F4(pub v128);
    #[derive(Clone, Copy)]
    pub struct M4(pub v128);

    impl F4 {
        #[inline(always)]
        pub fn splat(x: f32) -> Self {
            F4(f32x4_splat(x))
        }
        /// Load 4 consecutive floats (unaligned is fine on wasm).
        #[inline(always)]
        pub fn load(s: &[f32; 4]) -> Self {
            F4(unsafe { v128_load(s.as_ptr() as *const v128) })
        }
        #[inline(always)]
        pub fn load_slice(s: &[f32], i: usize) -> Self {
            debug_assert!(i + 4 <= s.len());
            F4(unsafe { v128_load(s.as_ptr().add(i) as *const v128) })
        }
        #[inline(always)]
        pub fn add(self, o: Self) -> Self {
            F4(f32x4_add(self.0, o.0))
        }
        #[inline(always)]
        pub fn sub(self, o: Self) -> Self {
            F4(f32x4_sub(self.0, o.0))
        }
        #[inline(always)]
        pub fn mul(self, o: Self) -> Self {
            F4(f32x4_mul(self.0, o.0))
        }
        #[inline(always)]
        pub fn max(self, o: Self) -> Self {
            F4(f32x4_pmax(self.0, o.0))
        }
        #[inline(always)]
        pub fn sqrt(self) -> Self {
            F4(f32x4_sqrt(self.0))
        }
        #[inline(always)]
        pub fn le(self, o: Self) -> M4 {
            M4(f32x4_le(self.0, o.0))
        }
        #[inline(always)]
        pub fn ge(self, o: Self) -> M4 {
            M4(f32x4_ge(self.0, o.0))
        }
    }
    impl M4 {
        #[inline(always)]
        pub fn and(self, o: Self) -> Self {
            M4(v128_and(self.0, o.0))
        }
        #[inline(always)]
        pub fn or(self, o: Self) -> Self {
            M4(v128_or(self.0, o.0))
        }
        #[inline(always)]
        pub fn not(self) -> Self {
            M4(v128_not(self.0))
        }
        #[inline(always)]
        pub fn bits(self) -> u32 {
            i32x4_bitmask(self.0) as u32
        }
        #[inline(always)]
        pub fn all() -> Self {
            M4(u32x4_splat(u32::MAX))
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
mod imp {
    #[derive(Clone, Copy)]
    pub struct F4(pub [f32; 4]);
    #[derive(Clone, Copy)]
    pub struct M4(pub [bool; 4]);

    macro_rules! lanes {
        ($a:expr, $b:expr, $f:expr) => {
            F4([$f($a.0[0], $b.0[0]), $f($a.0[1], $b.0[1]), $f($a.0[2], $b.0[2]), $f($a.0[3], $b.0[3])])
        };
    }
    impl F4 {
        #[inline(always)]
        pub fn splat(x: f32) -> Self {
            F4([x; 4])
        }
        #[inline(always)]
        pub fn load(s: &[f32; 4]) -> Self {
            F4(*s)
        }
        #[inline(always)]
        pub fn load_slice(s: &[f32], i: usize) -> Self {
            F4([s[i], s[i + 1], s[i + 2], s[i + 3]])
        }
        #[inline(always)]
        pub fn add(self, o: Self) -> Self {
            lanes!(self, o, |a: f32, b: f32| a + b)
        }
        #[inline(always)]
        pub fn sub(self, o: Self) -> Self {
            lanes!(self, o, |a: f32, b: f32| a - b)
        }
        #[inline(always)]
        pub fn mul(self, o: Self) -> Self {
            lanes!(self, o, |a: f32, b: f32| a * b)
        }
        #[inline(always)]
        pub fn max(self, o: Self) -> Self {
            // pmax semantics: a < b ? b : a
            lanes!(self, o, |a: f32, b: f32| if a < b { b } else { a })
        }
        #[inline(always)]
        pub fn sqrt(self) -> Self {
            F4([self.0[0].sqrt(), self.0[1].sqrt(), self.0[2].sqrt(), self.0[3].sqrt()])
        }
        #[inline(always)]
        pub fn le(self, o: Self) -> M4 {
            M4([self.0[0] <= o.0[0], self.0[1] <= o.0[1], self.0[2] <= o.0[2], self.0[3] <= o.0[3]])
        }
        #[inline(always)]
        pub fn ge(self, o: Self) -> M4 {
            M4([self.0[0] >= o.0[0], self.0[1] >= o.0[1], self.0[2] >= o.0[2], self.0[3] >= o.0[3]])
        }
    }
    impl M4 {
        #[inline(always)]
        pub fn and(self, o: Self) -> Self {
            M4([self.0[0] & o.0[0], self.0[1] & o.0[1], self.0[2] & o.0[2], self.0[3] & o.0[3]])
        }
        #[inline(always)]
        pub fn or(self, o: Self) -> Self {
            M4([self.0[0] | o.0[0], self.0[1] | o.0[1], self.0[2] | o.0[2], self.0[3] | o.0[3]])
        }
        #[inline(always)]
        pub fn not(self) -> Self {
            M4([!self.0[0], !self.0[1], !self.0[2], !self.0[3]])
        }
        #[inline(always)]
        pub fn bits(self) -> u32 {
            (self.0[0] as u32) | ((self.0[1] as u32) << 1) | ((self.0[2] as u32) << 2) | ((self.0[3] as u32) << 3)
        }
        #[inline(always)]
        pub fn all() -> Self {
            M4([true; 4])
        }
    }
}

pub use imp::{F4, M4};
