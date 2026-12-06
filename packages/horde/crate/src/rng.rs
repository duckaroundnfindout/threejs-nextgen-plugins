//! Tiny xorshift32 RNG (deterministic per agent; no allocation, no imports).

#[inline]
pub fn xorshift(s: &mut u32) -> u32 {
    let mut x = *s;
    if x == 0 {
        x = 0x6D2B79F5;
    }
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *s = x;
    x
}

/// Uniform in [0, 1).
#[inline]
pub fn rand01(s: &mut u32) -> f32 {
    (xorshift(s) >> 8) as f32 * (1.0 / 16_777_216.0)
}
