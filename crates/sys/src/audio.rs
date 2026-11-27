//! Audio as a silent console audio unit (PLAN section 9: counted silent stubs until the
//! format is known and XAudio2 plays it). The game makes its heap, shape contexts, the AcpHal
//! object and the XApu and XDsp connections; every call succeeds and nothing sounds. Results
//! are polled by the game, never waited on, so reporting none leaves its voices idle.
//! Shapes read from the call sites (inferred; request A-06 to lane X). Calls whose shape is
//! not read yet (the address mappings, the AcpHal object's other slots) stay loud stops.

use super::c_void;
use std::sync::OnceLock;

static HEAPS: host::Counter = host::Counter::new("sys: audio heaps made (silent)");
static ALLOCS: host::Counter = host::Counter::new("sys: audio memory blocks handed out");
static COMMANDS: host::Counter = host::Counter::new("sys: audio commands taken and dropped (silent)");
static DSP: host::Counter = host::Counter::new("sys: audio DSP calls answered (silent)");

#[link(name = "kernel32", kind = "raw-dylib")]
extern "system" {
    fn VirtualAlloc(addr: usize, size: usize, kind: u32, protect: u32) -> usize;
    fn VirtualFree(addr: usize, size: usize, kind: u32) -> i32;
}

fn zeroed(size: usize) -> usize {
    unsafe { VirtualAlloc(0, size.max(1), 0x3000, 0x04) }
}

/// A token for a handle the game keeps and hands back.
fn token() -> usize {
    Box::leak(Box::new([0u64; 4])) as *const _ as usize
}

// ApuCreateHeap(size, ...) -> HRESULT.
pub(crate) unsafe extern "system" fn create_heap(size: usize, x: u32) -> i32 {
    HEAPS.hit();
    host::log!("sys: audio heap of {} MiB ({x:#x}): silent", size >> 20);
    0
}

// ApuAlloc(out address, heap, size, alignment, kind) -> HRESULT: zeroed memory, page-aligned
// (alignment up to 64 KiB holds).
pub(crate) unsafe extern "system" fn alloc(out: *mut usize, _heap: usize, size: u32, align: u32, kind: u32) -> i32 {
    if out.is_null() || align > 0x10000 {
        return 0x8007_0057u32 as i32;
    }
    let p = zeroed(size as usize);
    if ALLOCS.hit() <= 4 {
        host::log!("sys: audio block {size:#x} bytes, alignment {align:#x}, kind {kind} at {p:#x}");
    }
    *out = p;
    if p == 0 { 0x8007_000eu32 as i32 } else { 0 }
}

// ApuFree(address) -> HRESULT.
pub(crate) unsafe extern "system" fn free(p: usize) -> i32 {
    if p != 0 {
        VirtualFree(p, 0, 0x8000);
    }
    0
}

// AcpHalAllocateShapeContexts(contexts) -> HRESULT. The game zeroes the first 16 bytes, puts
// the count it wants at +0x10 and then clears count * 64 bytes at the pointer at +0x38; every
// pointer slot from +0x18 to +0x38 gets zeroed memory of that size.
pub(crate) unsafe extern "system" fn allocate_shape_contexts(c: *mut u8) -> i32 {
    if c.is_null() {
        return 0x8007_0057u32 as i32;
    }
    let count = *(c.add(0x10) as *const u32) as usize;
    for off in (0x18..=0x38).step_by(8) {
        *(c.add(off) as *mut usize) = zeroed(count * 64);
    }
    host::log!("sys: audio shape contexts: {count} (silent)");
    0
}
pub(crate) unsafe extern "system" fn release_shape_contexts(_c: *mut u8) -> i32 {
    0
}

// AcpHalCreate(out object): an object whose first method is (this, a, b) and third
// (this, kind, mask, -1, &size, 0), both answered success.
unsafe extern "system" fn hal_first(_this: usize, a: u32, b: u32) -> i32 {
    host::log!("sys: audio unit method 0 ({a:#x}, {b:#x})");
    0
}
unsafe extern "system" fn hal_third(_this: usize, kind: u32, mask: u32, _all: u32, size: *mut u32, _x: usize) -> i32 {
    host::log!("sys: audio unit method 2 (kind {kind}, mask {mask:#x}, size {})", if size.is_null() { 0 } else { *size });
    0
}
pub(crate) unsafe extern "system" fn hal_create(out: *mut usize) -> i32 {
    static OBJ: OnceLock<usize> = OnceLock::new();
    if out.is_null() {
        return 0x8007_0057u32 as i32;
    }
    *out = *OBJ.get_or_init(|| {
        let table: Vec<usize> = (0..32).map(|i| match i {
            0 => hal_first as *const () as usize,
            2 => hal_third as *const () as usize,
            _ => host::unwritten("sys: audio unit (AcpHal object)", &format!("slot {i}")) as usize,
        }).collect();
        let table = Box::leak(table.into_boxed_slice());
        Box::leak(Box::new([table.as_ptr() as usize, 0])) as *const _ as usize
    });
    0
}

// XApuConnect(out, out, out handle) -> HRESULT.
pub(crate) unsafe extern "system" fn apu_connect(a: *mut usize, b: *mut usize, c: *mut usize) -> i32 {
    for p in [a, b, c] {
        if !p.is_null() {
            *p = token();
        }
    }
    host::log!("sys: audio processor connected (silent)");
    0
}
pub(crate) unsafe extern "system" fn apu_disconnect(_h: usize) -> i32 {
    0
}
// XApuEnqueueCommand(handle, ...) -> HRESULT: taken, never run.
pub(crate) unsafe extern "system" fn apu_enqueue(_h: usize, a: usize, b: usize, c: usize) -> i32 {
    if COMMANDS.hit() <= 3 {
        host::log!("sys: audio command ({a:#x}, {b:#x}, {c:#x}) dropped (silent)");
    }
    0
}
// XApuGetResultCount(handle, 0) -> count: none.
pub(crate) unsafe extern "system" fn apu_result_count(_h: usize, _x: usize) -> u32 {
    0
}
// XApuDequeueResult(handle, result) -> HRESULT: there is none.
pub(crate) unsafe extern "system" fn apu_dequeue(_h: usize, _r: *mut c_void) -> i32 {
    0x8000_4005u32 as i32
}

// chad.dll, the DSP: connect (.., out handle), activate (0 is success), the rest succeed.
pub(crate) unsafe extern "system" fn dsp_connect(_a: usize, _b: u32, _c: u32, _limit: u32, _d: u32, out: *mut usize) -> i32 {
    DSP.hit();
    if !out.is_null() {
        *out = token();
    }
    host::log!("sys: audio DSP connected (silent)");
    0
}
pub(crate) unsafe extern "system" fn dsp_ok(_a: usize, _b: usize, _c: usize, _d: usize) -> i32 {
    DSP.hit();
    0
}
