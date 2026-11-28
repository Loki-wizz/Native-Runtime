//! mem's gaps answered, not stopped (a run that is not strict): an allocation of a class mem
//! does not know is plain PC memory of that size, and a new region at a given address is that
//! address or the console's failure; each counted.

use std::ffi::c_void;

fn export(name: &str) -> *const c_void {
    mem::exports().iter().find(|e| e.name == name).unwrap_or_else(|| panic!("{name} not exported")).addr
}

fn counted(part: &str) -> u64 {
    host::counters().into_iter().find(|(n, _)| n.contains(part)).map_or(0, |c| c.1)
}

#[test]
fn an_allocation_mem_does_not_know_is_answered_with_plain_memory() {
    let va = unsafe { std::mem::transmute::<*const c_void, extern "system" fn(usize, usize, u32, u64, u32) -> usize>(export("XMemVirtualAlloc")) };
    // A class outside the table: plain PC memory, written and read back.
    let a = va(0, 0x30000, 0x1234_5000, 0x7, 0x4);
    assert_ne!(a, 0);
    unsafe {
        *((a + 0x2fff8) as *mut u64) = 0x600d;
        assert_eq!(*((a + 0x2fff8) as *const u64), 0x600d);
    }
    assert_eq!(counted("WENT ON mem: XMemVirtualAlloc: a class outside the table"), 1);
    // A new region at a given address: that address when it is free.
    let free = a + (16 << 20);
    let b = va(free, 0x10000, 0x1234_5000, 0x7, 0x4);
    assert!(b == free || b == 0, "{b:#x}");
    assert_eq!(counted("WENT ON mem: XMemVirtualAlloc: a new region at a given address"), 1);
}
