//! A one-run question (request B-04): does the processor touch the graphics heap's
//! write-combined part? With `VICTORY_MEM_WATCH=1` every page mapped there gets a guard; the
//! first touch of each page is counted (reads and writes apart), the first few logged with the
//! instruction's address, and the access goes on. No writes counted over a run = the part may
//! live on a card-only heap (`PARTS_ON_CARD` in resources). Off, it costs nothing.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Once;
use windows::Win32::Foundation::{EXCEPTION_GUARD_PAGE, NTSTATUS};
use windows::Win32::System::Diagnostics::Debug::{AddVectoredExceptionHandler, EXCEPTION_POINTERS};
use windows::Win32::System::Memory::{VirtualProtect, PAGE_GUARD, PAGE_PROTECTION_FLAGS, PAGE_READWRITE};

use crate::MapEvent;

const PART: &str = "graphics heap part (write-combined)";

static LO: AtomicUsize = AtomicUsize::new(0);
static HI: AtomicUsize = AtomicUsize::new(0);
static WRITES: host::Counter = host::Counter::new("mem: watch: processor writes into the graphics heap's write-combined part (pages)");
static READS: host::Counter = host::Counter::new("mem: watch: processor reads of the graphics heap's write-combined part (pages)");

fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_MEM_WATCH").as_deref() == Ok("1"))
}

/// After each map: guard what landed in the watched part.
pub(crate) fn mapped(ev: &[MapEvent]) {
    if !on() {
        return;
    }
    for e in ev {
        if let MapEvent::Mapped { va, len, .. } = *e {
            if let Some(r) = crate::region_at(va).filter(|r| r.what == PART) {
                arm(r.base, r.size, va, len);
            }
        }
    }
}

/// Watch `[lo, hi)` and guard `len` bytes at `va` in it.
pub(crate) fn arm(base: usize, size: usize, va: usize, len: usize) {
    static HANDLER: Once = Once::new();
    HANDLER.call_once(|| unsafe {
        AddVectoredExceptionHandler(1, Some(guard_hit));
    });
    LO.store(base, Ordering::Release);
    HI.store(base + size, Ordering::Release);
    let mut old = PAGE_PROTECTION_FLAGS(0);
    if let Err(e) = unsafe { VirtualProtect(va as _, len, PAGE_READWRITE | PAGE_GUARD, &mut old) } {
        host::log!("mem: watch: {} KiB at {va:#x} not guarded: {e}", len >> 10);
    }
}

unsafe extern "system" fn guard_hit(p: *mut EXCEPTION_POINTERS) -> i32 {
    let r = unsafe { &*(*p).ExceptionRecord };
    if r.ExceptionCode != NTSTATUS(EXCEPTION_GUARD_PAGE.0) || r.NumberParameters < 2 {
        return 0; // EXCEPTION_CONTINUE_SEARCH
    }
    let at = r.ExceptionInformation[1];
    if at < LO.load(Ordering::Acquire) || at >= HI.load(Ordering::Acquire) {
        return 0;
    }
    let write = r.ExceptionInformation[0] == 1;
    let n = if write { WRITES.hit() } else { READS.hit() };
    if n <= 8 {
        host::log!("mem: watch: processor {} at {at:#x} from {:#x}", if write { "write" } else { "read" }, r.ExceptionAddress as usize);
    }
    -1 // EXCEPTION_CONTINUE_EXECUTION: the guard is gone from that page, the access runs again
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows::Win32::System::Memory::{VirtualAlloc, MEM_COMMIT, MEM_RESERVE};

    /// The counter can fire: a guarded page, one read, one write, counted once per page.
    #[test]
    fn a_touch_of_a_watched_page_is_counted() {
        let len = 2 * crate::PAGE;
        let va = unsafe { VirtualAlloc(None, len, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
        assert_ne!(va, 0);
        arm(va, len, va, len);
        let (w, r) = (WRITES.get(), READS.get());
        unsafe { std::ptr::write_volatile((va + 8) as *mut u64, 0x5a) };
        unsafe { std::ptr::write_volatile((va + 16) as *mut u64, 0x5b) }; // same page: guard already gone
        assert_eq!(unsafe { std::ptr::read_volatile((va + crate::PAGE) as *const u64) }, 0);
        assert_eq!((WRITES.get(), READS.get()), (w + 1, r + 1));
        assert_eq!(unsafe { *((va + 8) as *const u64) }, 0x5a);
    }
}
