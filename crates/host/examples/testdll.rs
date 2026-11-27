//! A DLL of ours standing in for the game's own DLLs in host's tests: the testee asks for it
//! at run time, host maps it from the "game folder", runs its entry and gives it TLS.

use std::cell::Cell;
use std::sync::atomic::{AtomicU32, Ordering};

static REASONS: AtomicU32 = AtomicU32::new(0);

thread_local! {
    static T: Cell<u64> = const { Cell::new(0xd11_5eed) };
}

#[no_mangle]
pub extern "system" fn DllMain(_: usize, reason: u32, _: usize) -> i32 {
    REASONS.fetch_or(1 << reason, Ordering::SeqCst);
    1
}

#[no_mangle]
pub extern "system" fn testdll_reasons() -> u32 {
    REASONS.load(Ordering::SeqCst)
}

#[no_mangle]
pub extern "system" fn testdll_tls() -> u64 {
    let v = T.get();
    T.set(v + 1);
    v
}
