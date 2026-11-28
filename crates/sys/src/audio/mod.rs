//! Audio on the PC. The game's own mixer and its WASAPI Spatial Audio output (Windows' own,
//! reached by the game through COM, X-538..X-540) are kept; what the console's audio imports
//! did is answered here: memory blocks, the Opus decode (Windows' Media Foundation decoder,
//! `opus.rs`, with `VICTORY_SOUND=1`), and the effect round trip (`dsp.rs`).
//! With the switch off, voice commands are answered with empty results (counted), so the
//! game's 256 voice ids come back and nothing sounds.
//! Named gaps:
//! - the effect the console's DSP applies (B is A, counted);
//! - XMA2 voices (no Windows decoder; E-10);
//! - the AcpHal object's other slots, which stop loudly.
//! exe: X-260..X-266 (request A-06).

mod dsp;
mod meter;
mod opus;

use std::collections::VecDeque;
use std::sync::{Mutex, OnceLock};

static HEAPS: host::Counter = host::Counter::new("sys: audio heaps made (PC memory)");
static ALLOCS: host::Counter = host::Counter::new("sys: audio memory blocks handed out");
static COMMANDS: host::Counter = host::Counter::new("sys: audio commands answered with empty results (VICTORY_SOUND off: no decode)");
static DSP: host::Counter = host::Counter::new("sys: audio effect calls answered (the round trip with VICTORY_SOUND=1, else nothing)");

#[link(name = "kernel32", kind = "raw-dylib")]
extern "system" {
    fn VirtualAlloc(addr: usize, size: usize, kind: u32, protect: u32) -> usize;
    fn VirtualFree(addr: usize, size: usize, kind: u32) -> i32;
}
#[link(name = "kernelbase", kind = "raw-dylib")]
extern "system" {
    fn VirtualAlloc2(process: isize, addr: usize, size: usize, kind: u32, protect: u32, params: *mut [u64; 2], count: u32) -> usize;
}

/// Zeroed memory at any power-of-two alignment: past the 64 KiB Windows gives every
/// allocation, through VirtualAlloc2's address requirements.
fn zeroed_aligned(size: usize, align: usize) -> usize {
    if align <= 0x10000 {
        return zeroed(size);
    }
    // MEM_ADDRESS_REQUIREMENTS {lowest, highest, alignment}; MEM_EXTENDED_PARAMETER {type 1, it}.
    let mut req = [0usize, 0, align];
    let mut p = [1u64, req.as_mut_ptr() as u64];
    unsafe { VirtualAlloc2(-1, 0, size.max(1), 0x3000, 0x04, &mut p, 1) }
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
    host::log!("sys: audio heap of {} MiB ({x:#x}): blocks are PC memory of their own", size >> 20);
    0
}

// ApuAlloc(out address, heap, size, alignment, kind) -> HRESULT: zeroed memory at the
// alignment asked (any power of two).
pub(crate) unsafe extern "system" fn alloc(out: *mut usize, _heap: usize, size: u32, align: u32, kind: u32) -> i32 {
    if out.is_null() || (align != 0 && !align.is_power_of_two()) {
        return 0x8007_0057u32 as i32;
    }
    let p = zeroed_aligned(size as usize, align as usize);
    if ALLOCS.hit() <= 4 {
        host::log!("sys: audio block {size:#x} bytes, alignment {align:#x}, kind {kind} at {p:#x}");
    }
    *out = p;
    if p == 0 { 0x8007_000eu32 as i32 } else { 0 }
}

// ApuFree(address) -> HRESULT.
pub(crate) unsafe extern "system" fn free(p: usize) -> i32 {
    if p != 0 {
        unmap(p);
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
    let mut kept = SHAPES.lock().unwrap_or_else(|e| e.into_inner());
    for off in (0x18..=0x38).step_by(8) {
        let p = zeroed(count * 64);
        kept.push(p);
        *(c.add(off) as *mut usize) = p;
    }
    host::log!("sys: audio shape contexts: {count} (silent)");
    0
}
/// The shape-context blocks handed out, freed at release.
static SHAPES: Mutex<Vec<usize>> = Mutex::new(Vec::new());

// AcpHalReleaseShapeContexts(): frees what allocate handed out. The game calls it with no
// arguments at audio shutdown and does not look at the result (exe: ANSWERS.tsv row
// AcpHalReleaseShapeContexts; read at its caller).
pub(crate) unsafe extern "system" fn release_shape_contexts(_c: *mut u8) -> i32 {
    for p in SHAPES.lock().unwrap_or_else(|e| e.into_inner()).drain(..) {
        if p != 0 {
            VirtualFree(p, 0, 0x8000);
        }
    }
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
pub(crate) unsafe extern "system" fn hal_release(_this: usize) -> i32 {
    0
}
// (this) only, the first call of the audio release path; the result is not read. The game then
// sets its own event and sleeps while a count it zeroed at create is above zero. Nothing writes
// that count but the zeroing (exe read: no other reference, and the pointers taken near it go
// only to AcpHalCreate and XApuConnect, ours, which write their out values alone): no wait.
pub(crate) unsafe extern "system" fn hal_stop(_this: usize) -> i32 {
    0
}
/// The AcpHal object's written methods, by slot.
pub(crate) fn hal_slot(i: usize) -> Option<usize> {
    Some(match i {
        0 => hal_first as *const () as usize,
        1 => hal_stop as *const () as usize,
        2 => hal_third as *const () as usize,
        // On the release path, just before the game drops the object; the result is not
        // read (exe: ANSWERS.tsv, AcpHal object slot 5). Nothing of ours to let go.
        5 => hal_release as *const () as usize,
        _ => return None,
    })
}
pub(crate) unsafe extern "system" fn hal_create(out: *mut usize) -> i32 {
    static OBJ: OnceLock<usize> = OnceLock::new();
    if out.is_null() {
        return 0x8007_0057u32 as i32;
    }
    *out = *OBJ.get_or_init(|| {
        let mut table: Vec<usize> = (0..32).map(|i| hal_slot(i).unwrap_or_else(|| host::unwritten("sys: audio unit (AcpHal object)", &format!("slot {i}")) as usize)).collect();
        host::listen_table("acphal object", &mut table);
        Box::leak(Box::new([crate::runtime::guarded_table(&table), 0])) as *const _ as usize
    });
    0
}

// XApuConnect(out, out base, out handle) -> HRESULT. The game copies audio to base + slot *
// 0x280 and points commands at base + 0x14000 + slot * 0x1e00: 2 MiB for 256 voices (X-261).
pub(crate) unsafe extern "system" fn apu_connect(a: *mut usize, base: *mut usize, c: *mut usize) -> i32 {
    for p in [a, c] {
        if !p.is_null() {
            *p = token();
        }
    }
    if !base.is_null() {
        // A forced gap: the call carries no voice count, so the block is sized for the 256
        // voices the game uses (2 MiB, X-261) with room to spare.
        *base = zeroed(4 << 20);
    }
    if opus::on() {
        meter::start();
    }
    host::log!("sys: audio processor connected (4 MiB of PC memory for the game's voice buffers; X-261 needs 2)");
    0
}
pub(crate) unsafe extern "system" fn apu_disconnect(_h: usize) -> i32 {
    0
}
/// Results waiting for the game: (type, voice id, bytes written: lane E's decode, 0 silent).
static RESULTS: Mutex<VecDeque<(u32, u32, u32)>> = Mutex::new(VecDeque::new());

/// A result for the game (lane E's decode posts its own, in command order).
fn post(kind: u32, id: u32, bytes: u32) {
    RESULTS.lock().unwrap_or_else(|e| e.into_inner()).push_back((kind, id, bytes));
}

// XApuEnqueueCommand(handle, command, 0) -> HRESULT, never checked (X-263). The command's first
// words are its type and voice id: 1 start, 3 submit, 5 stop. Nothing is played; each is
// answered as the game handles it (X-264): start {1, id}, submit {3, id}, stop {5, id} and
// {2, id}, which frees the id.
pub(crate) unsafe extern "system" fn apu_enqueue(_h: usize, cmd: *const u32, _x: usize) -> i32 {
    if cmd.is_null() {
        return 0x8007_0057u32 as i32;
    }
    let (kind, id) = (*cmd, *cmd.add(1));
    // Sound on (VICTORY_SOUND=1): lane E's decode runs start, submit and stop.
    if opus::on() && opus::enqueue(cmd as *const u8) {
        return 0;
    }
    silent(kind, id);
    0
}

/// The answers without decode (sound off): each command gets the results the game handles.
fn silent(kind: u32, id: u32) {
    if COMMANDS.hit() <= 3 {
        host::log!("sys: audio command type {kind} voice {id} (silent)");
    }
    let mut r = RESULTS.lock().unwrap_or_else(|e| e.into_inner());
    match kind {
        // 2 deactivate and 4 notify (the old layer's names for the five kinds: activate, deactivate,
        // process, notify, reset): one result each, as every command gets.
        1 | 2 | 3 | 4 => r.push_back((kind, id, 0)),
        5 => r.extend([(5, id, 0), (2, id, 0)]),
        _ => {
            host::log!("sys: audio command of type {kind} (voice {id})");
            // Its plain result, as every command gets one.
            host::stop!("sys: an audio command of a type not read (X-263 names 1, 3 and 5)", r.push_back((kind, id, 0)));
        }
    }
}
// XApuGetResultCount(handle, 0) -> how many results wait.
pub(crate) unsafe extern "system" fn apu_result_count(_h: usize, _x: usize) -> u32 {
    RESULTS.lock().unwrap_or_else(|e| e.into_inner()).len() as u32
}
/// The result record the game hands XApuDequeueResult: 0x40 bytes, a submit's bytes written at
/// +0x34 (exe: X-495).
const RESULT_BYTES: usize = 0x40;

// XApuDequeueResult(handle, record {type, id, ..., +0x34 bytes written}) -> HRESULT.
pub(crate) unsafe extern "system" fn apu_dequeue(_h: usize, rec: *mut u32) -> i32 {
    let Some((kind, id, bytes)) = RESULTS.lock().unwrap_or_else(|e| e.into_inner()).pop_front() else {
        return 0x8000_4005u32 as i32;
    };
    if !rec.is_null() {
        std::ptr::write_bytes(rec as *mut u8, 0, RESULT_BYTES);
        *rec.add(0x34 / 4) = bytes;
        *rec = kind;
        *rec.add(1) = id;
    }
    0
}

// ApuIsVirtualAddressValid(address, alignment) -> yes; ApuMapVirtualAddress(address) -> a
// "hardware address" the game stores (X-261) and may turn back into the pointer with
// ApuMapApuAddress(u32) -> pointer or null, which it checks (X-296). Each pointer gets its own
// number, so the way back is exact; a freed block's number is given out again (`unmap`).
#[derive(Default)]
struct Mapped {
    /// By number - 1: the pointer (0: free).
    all: Vec<usize>,
    by: std::collections::HashMap<usize, u32>,
    free: Vec<u32>,
}
static MAPPED: Mutex<Option<Mapped>> = Mutex::new(None);

/// A block freed: its numbers go back (every pointer inside it).
fn unmap(base: usize) {
    let mut g = MAPPED.lock().unwrap_or_else(|e| e.into_inner());
    let Some(m) = g.as_mut() else { return };
    let mut info = [0usize; 6]; // MEMORY_BASIC_INFORMATION: region size at +0x18
    #[link(name = "kernel32", kind = "raw-dylib")]
    extern "system" {
        fn VirtualQuery(addr: usize, info: *mut [usize; 6], len: usize) -> usize;
    }
    let len = if unsafe { VirtualQuery(base, &mut info, 48) } != 0 { info[3] } else { 1 };
    let gone: Vec<usize> = m.by.keys().copied().filter(|&p| p >= base && p < base + len).collect();
    for p in gone {
        let n = m.by.remove(&p).unwrap();
        m.all[(n / 0x1000) as usize - 1] = 0;
        m.free.push(n);
    }
}
pub(crate) unsafe extern "system" fn is_valid(_p: usize, _align: u32) -> i32 {
    1
}
pub(crate) unsafe extern "system" fn map_virtual(p: usize) -> u32 {
    let mut g = MAPPED.lock().unwrap_or_else(|e| e.into_inner());
    let m = g.get_or_insert_with(Default::default);
    if let Some(&n) = m.by.get(&p) {
        return n;
    }
    let n = match m.free.pop() {
        Some(n) => n,
        None => {
            if m.all.len() >= (u32::MAX / 0x1000) as usize {
                // No number left: 0, which the game's ApuMapApuAddress check treats as unmapped.
                return host::stop!("sys: audio hardware addresses: a million blocks mapped at once", 0);
            }
            m.all.push(0);
            m.all.len() as u32 * 0x1000
        }
    };
    m.all[(n / 0x1000) as usize - 1] = p;
    m.by.insert(p, n);
    n
}
pub(crate) unsafe extern "system" fn map_apu(a: u32) -> usize {
    let g = MAPPED.lock().unwrap_or_else(|e| e.into_inner());
    let i = (a / 0x1000) as usize;
    match g.as_ref() {
        Some(m) if a % 0x1000 == 0 && i >= 1 => m.all.get(i - 1).copied().unwrap_or(0),
        _ => 0,
    }
}

// chad.dll, the DSP: connect (.., out handle), activate (0 is success), the rest succeed.
pub(crate) unsafe extern "system" fn dsp_connect(a: usize, b: u32, c: u32, limit: u32, d: u32, out: *mut usize) -> i32 {
    DSP.hit();
    if !out.is_null() {
        *out = token();
    }
    host::log!("sys: audio effect connection made");
    if opus::on() {
        // Lane E: what the connection is given (E-06: the sinks' buffer tables are thought to
        // come from it, X-510), for the XAudio2 sink.
        host::log!("sys: sound: DSP connect ({a:#x}, {b:#x}, {c}, {limit:#x}, {d}) -> {:#x}", if out.is_null() { 0 } else { *out });
    }
    0
}

// XDspActivate(connection, desc, out status, out handle) (X-517) and XDspSubmitCommand(handle,
// command, out ticket) (X-518): lane E's round trip answers them, sound on or off (B = A, the
// ticket completes): the game reads the status record it is handed and waits on its ticket, so a
// silent answer that hands back none would stop the first in-game minute (ENGINE-ASKS section 5).
pub(crate) unsafe extern "system" fn dsp_activate(conn: usize, desc: *const u8, status: *mut usize, handle: *mut usize) -> i32 {
    DSP.hit();
    dsp::activate(conn, desc, status, handle)
}
pub(crate) unsafe extern "system" fn dsp_submit(h: usize, cmd: *const u8, ticket: *mut u32) -> i32 {
    DSP.hit();
    dsp::submit(h, cmd, ticket)
}
pub(crate) unsafe extern "system" fn dsp_ok(_a: usize, _b: usize, _c: usize, _d: usize) -> i32 {
    DSP.hit();
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The tests that number hardware addresses share the numbering.
    static NUMBERING: Mutex<()> = Mutex::new(());

    #[test]
    fn hardware_addresses_map_back_exactly() {
        let _one = NUMBERING.lock().unwrap_or_else(|e| e.into_inner());
        unsafe {
            let (a, b) = (map_virtual(0x1_2345_0000), map_virtual(0x2_2345_0000));
            assert_ne!(a, b, "same low 32 bits, different numbers");
            assert_eq!(map_virtual(0x1_2345_0000), a);
            assert_eq!((map_apu(a), map_apu(b), map_apu(7)), (0x1_2345_0000, 0x2_2345_0000, 0));
        }
    }

    #[test]
    fn any_alignment_holds_and_a_freed_block_gives_its_number_back() {
        let _one = NUMBERING.lock().unwrap_or_else(|e| e.into_inner());
        unsafe {
            let mut p = 0;
            assert_eq!(alloc(&mut p, 0, 0x3000, 0x40_0000, 0), 0);
            assert!(p != 0 && p % 0x40_0000 == 0, "4 MiB alignment: {p:#x}");
            let n = map_virtual(p + 0x100);
            assert_eq!(map_apu(n), p + 0x100);
            assert_eq!(free(p), 0);
            assert_eq!(map_apu(n), 0, "the freed block's number maps to nothing");
            let mut q = 0;
            assert_eq!(alloc(&mut q, 0, 0x1000, 0, 0), 0);
            assert_eq!(map_virtual(q), n, "and is given out again");
            assert_eq!(alloc(&mut q, 0, 0x1000, 3, 0), 0x8007_0057u32 as i32, "not a power of two");
        }
    }

    #[test]
    fn every_voice_command_gets_the_results_the_game_handles() {
        unsafe {
            // The silent answers directly: with VICTORY_SOUND=1 the enqueue hands them to the decode.
            for (kind, id) in [(1u32, 7), (3, 7), (5, 7)] {
                silent(kind, id);
            }
            assert_eq!(apu_result_count(0, 0), 4);
            let mut rec = [0xffu32; RESULT_BYTES / 4];
            let mut got = Vec::new();
            while apu_dequeue(0, rec.as_mut_ptr()) == 0 {
                got.push((rec[0], rec[1]));
                assert_eq!(rec[2..], [0; RESULT_BYTES / 4 - 2], "the rest of the record is zero");
            }
            assert_eq!(got, [(1, 7), (3, 7), (5, 7), (2, 7)], "the stop frees the id last");
        }
    }
}
