//! Sound (lane E): the console's DSP (chad.dll) as a round trip, behind `VICTORY_SOUND=1`.
//! exe: X-514..X-519 (lane X, request E-07).
//!
//! The game activates DSP streams (a desc of type, flags, 0x400 frames, channels, a buffer),
//! then submits {f32 1.0, f32 1.0, A, B, 0}: the DSP reads 1,024 floats at A and writes B, and
//! the game waits until the stream's status record says its ticket completed before it reads B
//! back. What the effect does is not in the exe, so B is A as it came (a named gap, counted).

use std::sync::atomic::{AtomicU32, Ordering::Relaxed};

static ACTIVATED: host::Counter = host::Counter::new("sys: sound: DSP streams activated (the first logged with their desc)");
static ROUND_TRIPS: host::Counter = host::Counter::new("sys: sound: DSP submits answered as a copy of A into B (the effect is not known: X-519)");

/// One activated stream: the status record the game polls (+0x04 the last completed ticket,
/// +0x0c an error, 0 = ok) and the ticket counter.
#[repr(C)]
struct Stream {
    status: [AtomicU32; 8],
    ticket: AtomicU32,
}

/// XDspActivate(connection, desc, out status record, out handle) -> 0 (X-517).
pub(super) unsafe fn activate(_conn: usize, desc: *const u8, status: *mut usize, handle: *mut usize) -> i32 {
    if desc.is_null() || status.is_null() || handle.is_null() {
        return 0x8007_0057u32 as i32;
    }
    let w = |o: usize| *(desc.add(o) as *const u32);
    let buf = std::ptr::read_unaligned(desc.add(0x14) as *const u64);
    if ACTIVATED.hit() <= 16 {
        host::log!("sys: sound: DSP stream type {} flags {:#x} frames {:#x} channels {} word {:#x} buffer {buf:#x}", w(0), w(4), w(8), w(0xc), w(0x10));
    }
    let s = Box::leak(Box::new(Stream { status: Default::default(), ticket: AtomicU32::new(0) }));
    *status = s.status.as_ptr() as usize;
    *handle = s as *const Stream as usize;
    0
}

/// XDspSubmitCommand(handle, {f32, f32, A, B, 0}, out ticket) -> 0 (X-518): B = A, then the
/// ticket is complete.
pub(super) unsafe fn submit(handle: usize, cmd: *const u8, ticket: *mut u32) -> i32 {
    if handle == 0 || cmd.is_null() {
        return 0x8007_0057u32 as i32;
    }
    let s = &*(handle as *const Stream);
    let (a, b) = (std::ptr::read_unaligned(cmd.add(8) as *const u64) as usize, std::ptr::read_unaligned(cmd.add(16) as *const u64) as usize);
    if a != 0 && b != 0 && a != b {
        // A and B are 1,024 floats each in the game's slot block (X-515).
        std::ptr::copy_nonoverlapping(a as *const u8, b as *mut u8, 0x1000);
        ROUND_TRIPS.hit();
    }
    let t = s.ticket.fetch_add(1, Relaxed) + 1;
    if !ticket.is_null() {
        *ticket = t;
    }
    s.status[3].store(0, Relaxed);
    s.status[1].store(t, Relaxed);
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An activated stream hands back a status record; a submit copies A into B and completes
    /// its ticket there, as the game's update waits for (X-518).
    #[test]
    fn a_submit_copies_a_into_b_and_completes_its_ticket() {
        let mut desc = [0u8; 0x1c];
        desc[0] = 2;
        desc[8..12].copy_from_slice(&0x400u32.to_le_bytes());
        let (mut status, mut handle) = (0usize, 0usize);
        assert_eq!(unsafe { activate(1, desc.as_ptr(), &mut status, &mut handle) }, 0);
        let mut slot = vec![0f32; 2048];
        for (i, x) in slot[..1024].iter_mut().enumerate() {
            *x = i as f32 * 0.001;
        }
        let (a, b) = (slot.as_ptr() as u64, unsafe { slot.as_ptr().add(1024) } as u64);
        let mut cmd = [0u8; 0x20];
        cmd[0..4].copy_from_slice(&1f32.to_le_bytes());
        cmd[4..8].copy_from_slice(&1f32.to_le_bytes());
        cmd[8..16].copy_from_slice(&a.to_le_bytes());
        cmd[16..24].copy_from_slice(&b.to_le_bytes());
        let mut t = 0u32;
        for want in 1..=2 {
            assert_eq!(unsafe { submit(handle, cmd.as_ptr(), &mut t) }, 0);
            let st = unsafe { std::slice::from_raw_parts(status as *const u32, 4) };
            assert_eq!((t, st[1], st[3]), (want, want, 0), "ticket {want} complete, no error");
        }
        assert_eq!(slot[..1024], slot[1024..], "B is A");
    }
}
