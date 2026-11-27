//! The residue census of gate 5, a diagnostic switch (`VICTORY_MEM_RESIDUE=1`): once a graphics
//! page of the streaming pool has arrived and been sent to the card (`stream` says so with
//! `graphics_page_sent`), a processor write to it is residue: the card reads its copy, never
//! those bytes again. Each processor view of the page is made read-only; the first write to a
//! page is counted, its writer logged by instruction address (the first sixteen), and the view
//! made writable again, so the game runs on. Reads pass untouched. Off, the call is a no-op.

use std::collections::BTreeSet;
use std::sync::{Mutex, Once};
use windows::Win32::Foundation::{EXCEPTION_ACCESS_VIOLATION, NTSTATUS};
use windows::Win32::System::Diagnostics::Debug::{AddVectoredExceptionHandler, EXCEPTION_POINTERS};
use windows::Win32::System::Memory::{VirtualProtect, PAGE_PROTECTION_FLAGS, PAGE_READONLY, PAGE_READWRITE};

use crate::PAGE;

/// The views made read-only, by address (each one page long).
static ARMED: Mutex<BTreeSet<usize>> = Mutex::new(BTreeSet::new());
static SENT: host::Counter = host::Counter::new("mem: residue: graphics pages sent and watched");
static RESIDUE: host::Counter = host::Counter::new("mem: residue: processor writes to a page after it was sent (pages)");

fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_MEM_RESIDUE").as_deref() == Ok("1"))
}

/// `stream`: the streaming pool's page `index` (`mem::pool_page`) has arrived and its bytes are
/// on the card; from now a processor write to it is residue.
pub fn graphics_page_sent(index: u32) {
    if !on() {
        return;
    }
    let Some(page) = crate::pool_page_number(index) else { return };
    let Some((sec, off)) = crate::page_of(page) else { return };
    let views = crate::state().pages.views_of(sec, off);
    SENT.hit();
    arm(&views);
}

pub(crate) fn arm(views: &[usize]) {
    static HANDLER: Once = Once::new();
    HANDLER.call_once(|| unsafe {
        AddVectoredExceptionHandler(1, Some(write_hit));
    });
    let mut a = ARMED.lock().unwrap();
    for &va in views {
        let mut old = PAGE_PROTECTION_FLAGS(0);
        if unsafe { VirtualProtect(va as _, PAGE, PAGE_READONLY, &mut old) }.is_ok() {
            a.insert(va);
        }
    }
}

unsafe extern "system" fn write_hit(p: *mut EXCEPTION_POINTERS) -> i32 {
    let r = unsafe { &*(*p).ExceptionRecord };
    if r.ExceptionCode != NTSTATUS(EXCEPTION_ACCESS_VIOLATION.0) || r.NumberParameters < 2 || r.ExceptionInformation[0] != 1 {
        return 0; // EXCEPTION_CONTINUE_SEARCH
    }
    let at = r.ExceptionInformation[1];
    let view = at & !(PAGE - 1);
    // ponytail: one lock over every armed view; per-view state if the census itself shows as slow.
    let Ok(mut a) = ARMED.lock() else { return 0 };
    if !a.remove(&view) {
        return 0;
    }
    drop(a);
    let mut old = PAGE_PROTECTION_FLAGS(0);
    let _ = unsafe { VirtualProtect(view as _, PAGE, PAGE_READWRITE, &mut old) };
    let from = r.ExceptionAddress as u64;
    if RESIDUE.hit() <= 16 {
        host::log!("mem: residue: processor write at {at:#x} from {from:#x}");
    }
    -1 // EXCEPTION_CONTINUE_EXECUTION: the view is writable again; the write runs
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows::Win32::System::Memory::{VirtualAlloc, MEM_COMMIT, MEM_RESERVE};

    /// The census can fire: a watched page takes reads silently and counts its first write once.
    #[test]
    fn a_write_after_sending_is_residue() {
        let va = unsafe { VirtualAlloc(None, 2 * PAGE, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
        assert_ne!(va, 0);
        arm(&[va]);
        let before = RESIDUE.get();
        assert_eq!(unsafe { std::ptr::read_volatile(va as *const u64) }, 0);
        assert_eq!(RESIDUE.get(), before, "a read is not residue");
        unsafe { std::ptr::write_volatile((va + 64) as *mut u64, 7) };
        unsafe { std::ptr::write_volatile((va + 128) as *mut u64, 8) };
        assert_eq!(RESIDUE.get(), before + 1, "counted once per page");
        assert_eq!(unsafe { *((va + 64) as *const u64) }, 7);
        unsafe { std::ptr::write_volatile((va + PAGE) as *mut u64, 9) }; // not armed: nothing
        assert_eq!(RESIDUE.get(), before + 1);
    }
}
