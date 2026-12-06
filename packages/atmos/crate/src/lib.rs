//! Raw WebAssembly module (no wasm-bindgen). JS talks to it through exported
//! `extern "C"` functions and views into linear memory.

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
