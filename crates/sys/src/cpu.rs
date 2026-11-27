//! The processor, as the game is told it (PLAN section 6): the physical cores, each a single
//! thread, numbered from 0; a core number in an affinity mask becomes the first logical
//! processor of that core, so two pinned engine threads never share a core. One processor
//! group (this PC has 32 logical processors).

use std::sync::OnceLock;

#[link(name = "kernel32", kind = "raw-dylib")]
extern "system" {
    fn GetLogicalProcessorInformation(buf: *mut u8, len: *mut u32) -> i32;
    fn SetThreadGroupAffinity(thread: isize, new: *const GroupAffinity, old: *mut GroupAffinity) -> i32;
    fn GetThreadGroupAffinity(thread: isize, out: *mut GroupAffinity) -> i32;
    fn SetLastError(code: u32);
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct GroupAffinity {
    mask: u64,
    group: u16,
    reserved: [u16; 3],
}

/// SYSTEM_LOGICAL_PROCESSOR_INFORMATION on x64: mask, relationship, a 16-byte union.
const RECORD: usize = 32;
const RELATION_CORE: u32 = 0;

/// The PC's records and each physical core's logical processors, in Windows' order.
struct Topology {
    records: Vec<u8>,
    cores: Vec<u64>,
}

fn topology() -> &'static Topology {
    static T: OnceLock<Topology> = OnceLock::new();
    T.get_or_init(|| {
        let mut len = 0u32;
        unsafe { GetLogicalProcessorInformation(std::ptr::null_mut(), &mut len) };
        let mut records = vec![0u8; len as usize];
        if unsafe { GetLogicalProcessorInformation(records.as_mut_ptr(), &mut len) } == 0 {
            records.clear();
        }
        records.truncate(len as usize / RECORD * RECORD);
        let cores = records.chunks(RECORD).filter(|r| u32::from_le_bytes(r[8..12].try_into().unwrap()) == RELATION_CORE)
            .map(|r| u64::from_le_bytes(r[..8].try_into().unwrap())).collect();
        let t = Topology { records, cores };
        host::log!("sys: processor: {} physical cores told to the game as single-thread cores 0..{}", t.cores.len(), t.cores.len().saturating_sub(1));
        t
    })
}

/// Game numbering (bit n = core n) to this PC's logical processors (core n's first).
fn to_pc(cores: &[u64], mask: u64) -> u64 {
    cores.iter().enumerate().filter(|(n, _)| *n < 64 && mask >> n & 1 != 0).map(|(_, &c)| c & c.wrapping_neg()).fold(0, |a, b| a | b)
}
/// This PC's logical processors to game numbering: core n is set if any of its threads is.
fn to_game(cores: &[u64], mask: u64) -> u64 {
    cores.iter().enumerate().filter(|(n, &c)| *n < 64 && mask & c != 0).fold(0, |a, (n, _)| a | 1 << n)
}

static ASKED: host::Counter = host::Counter::new("sys: processor topology asked");
static PINNED: host::Counter = host::Counter::new("sys: thread affinities set (game cores to physical cores)");

/// GetLogicalProcessorInformation: the PC's own records, every mask in game numbering and
/// every core marked single-thread.
pub(crate) unsafe extern "system" fn logical_processor_information(buf: *mut u8, len: *mut u32) -> i32 {
    ASKED.hit();
    let t = topology();
    if len.is_null() {
        SetLastError(87);
        return 0;
    }
    let need = t.records.len() as u32;
    if buf.is_null() || *len < need {
        *len = need;
        SetLastError(122); // ERROR_INSUFFICIENT_BUFFER
        return 0;
    }
    for (i, r) in t.records.chunks(RECORD).enumerate() {
        let mut out: [u8; RECORD] = r.try_into().unwrap();
        let mask = u64::from_le_bytes(out[..8].try_into().unwrap());
        out[..8].copy_from_slice(&to_game(&t.cores, mask).to_le_bytes());
        if u32::from_le_bytes(out[8..12].try_into().unwrap()) == RELATION_CORE {
            out[16] = 0; // Flags: not simultaneous multithreading
        }
        std::ptr::copy_nonoverlapping(out.as_ptr(), buf.add(i * RECORD), RECORD);
    }
    *len = need;
    1
}

pub(crate) unsafe extern "system" fn set_thread_group_affinity(thread: isize, new: *const GroupAffinity, old: *mut GroupAffinity) -> i32 {
    if new.is_null() {
        return SetThreadGroupAffinity(thread, new, old);
    }
    let cores = &topology().cores;
    let mut pc = *new;
    pc.mask = to_pc(cores, pc.mask);
    if PINNED.hit() <= 64 {
        host::log!("sys: thread affinity game {:#x} -> logical processors {:#x}", (*new).mask, pc.mask);
    }
    let r = SetThreadGroupAffinity(thread, &pc, old);
    if r != 0 && !old.is_null() {
        (*old).mask = to_game(cores, (*old).mask);
    }
    r
}

pub(crate) unsafe extern "system" fn get_thread_group_affinity(thread: isize, out: *mut GroupAffinity) -> i32 {
    let r = GetThreadGroupAffinity(thread, out);
    if r != 0 && !out.is_null() {
        (*out).mask = to_game(&topology().cores, (*out).mask);
    }
    r
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn game_cores_are_physical_cores() {
        // Two threads a core, as on this PC: core n is logical processors 2n and 2n+1.
        let cores: Vec<u64> = (0..16).map(|n| 3u64 << (2 * n)).collect();
        assert_eq!(to_pc(&cores, 1 << 3), 1 << 6, "game core 3 is the first thread of core 3");
        assert_eq!(to_pc(&cores, 0xffff), 0x5555_5555, "all game cores: one thread each");
        assert_eq!(to_game(&cores, 0xffff_ffff), 0xffff);
        assert_eq!(to_game(&cores, 1 << 7), 1 << 3, "the second thread of core 3 is game core 3");
    }

    #[test]
    fn this_pc_answers_one_single_thread_core_per_record() {
        let mut len = 0u32;
        unsafe { logical_processor_information(std::ptr::null_mut(), &mut len) };
        let mut buf = vec![0u8; len as usize];
        assert_eq!(unsafe { logical_processor_information(buf.as_mut_ptr(), &mut len) }, 1);
        let cores: Vec<&[u8]> = buf.chunks(RECORD).filter(|r| r[8] == 0).collect();
        assert!(!cores.is_empty());
        for (n, r) in cores.iter().enumerate() {
            assert_eq!(u64::from_le_bytes(r[..8].try_into().unwrap()), 1 << n, "core {n} is game bit {n}");
            assert_eq!(r[16], 0, "single-thread");
        }
    }
}
