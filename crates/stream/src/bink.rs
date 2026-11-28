//! Bink's decode points (Bink2Scarlett.dll, the game's own DLL): the frame buffers the game
//! registers, and the calls after which a set of planes holds a new frame. Stream converts the
//! planes of that set there, from the bytes Bink wrote, and at no other time.
//! exe: X-480 (the planes are mapped textures), X-581 (the frame-buffer struct), X-582 (every
//! asynchronous decode ends in a Wait; one synchronous decode on the seek path), X-583 (a
//! texture slot and a map per plane; a texture over two planes converts once per plane).

use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, RwLock};

const DLL: &str = "bink2scarlett.dll";
static REGISTER: AtomicUsize = AtomicUsize::new(0);
static WAIT: AtomicUsize = AtomicUsize::new(0);
static DO_FRAME: AtomicUsize = AtomicUsize::new(0);

/// The frame-buffer struct each video registered, by Bink handle.
static FRAME_BUFFERS: Mutex<Vec<(usize, usize)>> = Mutex::new(Vec::new());
/// Every plane registered: processor address to the Bink handle.
static PLANES: RwLock<Option<HashMap<u64, usize>>> = RwLock::new(None);

static DECODES: host::Counter = host::Counter::new("stream: Bink decodes seen (planes converted at each)");
static UNREGISTERED: host::Counter = host::Counter::new("stream: Bink decodes of a video with no frame buffers registered (nothing converted)");

/// The three wraps, before host binds the game.
pub fn wrap() {
    host::wrap_game_export(DLL, "BinkRegisterFrameBuffers", register as *const () as usize, &REGISTER);
    host::wrap_game_export(DLL, "BinkDoFrameAsyncWait", wait as *const () as usize, &WAIT);
    host::wrap_game_export(DLL, "BinkDoFrame", do_frame as *const () as usize, &DO_FRAME);
}

fn real(f: &AtomicUsize) -> usize {
    match f.load(Ordering::Acquire) {
        0 => host::stop!("stream: a Bink wrapper called before host bound its real function"),
        a => a,
    }
}

/// The struct's planes of set `set`, present ones only: (processor address, pitch).
/// exe: X-581: +0 set count; sets from +0x18, 0x50 apart; 5 planes of 16 bytes each
/// {+0 u64 processor address, +8 u32 present, +0xc u32 pitch}.
///
/// # Safety
/// `fb` is a frame-buffer struct the game registered.
unsafe fn planes(fb: usize, set: u32) -> Vec<(u64, u32)> {
    let at = |off: usize| fb + 0x18 + 0x50 * set as usize + off;
    (0..5)
        .filter_map(|k| unsafe {
            let p = at(0x10 * k);
            let (addr, present, pitch) = ((p as *const u64).read_unaligned(), ((p + 8) as *const u32).read_unaligned(), ((p + 0xc) as *const u32).read_unaligned());
            (present != 0 && addr != 0).then_some((addr, pitch))
        })
        .collect()
}

extern "system" fn register(bink: usize, fb: usize) -> usize {
    let f: extern "system" fn(usize, usize) -> usize = unsafe { std::mem::transmute(real(&REGISTER)) };
    let r = f(bink, fb);
    if fb != 0 {
        let sets = unsafe { (fb as *const u32).read_unaligned() };
        let mut p = PLANES.write().unwrap();
        let p = p.get_or_insert_with(HashMap::new);
        p.retain(|_, b| *b != bink);
        for set in 0..sets {
            for (addr, _) in unsafe { planes(fb, set) } {
                p.insert(addr, bink);
            }
        }
        let mut g = FRAME_BUFFERS.lock().unwrap();
        g.retain(|&(b, _)| b != bink);
        g.push((bink, fb));
    }
    r
}

extern "system" fn wait(bink: usize, us: i32) -> usize {
    let f: extern "system" fn(usize, i32) -> usize = unsafe { std::mem::transmute(real(&WAIT)) };
    let r = f(bink, us);
    decoded(bink);
    r
}

extern "system" fn do_frame(bink: usize) -> usize {
    let f: extern "system" fn(usize) -> usize = unsafe { std::mem::transmute(real(&DO_FRAME)) };
    let r = f(bink);
    decoded(bink);
    r
}

/// A decode ended: the set Bink just wrote (struct +0x14, X-581) is converted.
fn decoded(bink: usize) {
    let Some(fb) = FRAME_BUFFERS.lock().unwrap().iter().find(|&&(b, _)| b == bink).map(|&(_, f)| f) else {
        UNREGISTERED.hit();
        return;
    };
    DECODES.hit();
    let set = unsafe { ((fb + 0x14) as *const u32).read_unaligned() };
    let addrs: Vec<u64> = unsafe { planes(fb, set) }.into_iter().map(|(a, _)| a).collect();
    crate::wire::bink_decoded(&addrs);
}

/// Whether Bink registered a plane in the processor bytes `[at, at+len)`.
pub fn is_plane(at: u64, len: u64) -> bool {
    PLANES.read().unwrap().as_ref().is_some_and(|p| p.keys().any(|&a| a >= at && a < at + len))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A frame-buffer struct laid out as X-581 reads it: two sets, plane 3 (alpha) absent in
    /// both; registration records every present plane, and a decode names set +0x14's.
    #[test]
    fn the_frame_buffer_struct_reads_as_the_game_fills_it() {
        let mut fb = vec![0u8; 0x18 + 0x50 * 2];
        fb[0..4].copy_from_slice(&2u32.to_le_bytes());
        for set in 0..2usize {
            for k in [0usize, 1, 2, 4] {
                let p = 0x18 + 0x50 * set + 0x10 * k;
                fb[p..p + 8].copy_from_slice(&(0x1000_0000u64 + (set as u64) * 0x10_0000 + k as u64 * 0x1000).to_le_bytes());
                fb[p + 8..p + 12].copy_from_slice(&1u32.to_le_bytes());
                fb[p + 12..p + 16].copy_from_slice(&256u32.to_le_bytes());
            }
        }
        let at = fb.as_ptr() as usize;
        let one = unsafe { planes(at, 1) };
        assert_eq!(one.iter().map(|p| p.0).collect::<Vec<_>>(), [0x1010_0000, 0x1010_1000, 0x1010_2000, 0x1010_4000], "present planes of set 1, alpha left out");
        assert!(one.iter().all(|p| p.1 == 256));
        // Registration through the wrapper, with a stand-in real function.
        extern "system" fn real_register(_: usize, _: usize) -> usize {
            7
        }
        REGISTER.store(real_register as *const () as usize, Ordering::Release);
        assert_eq!(register(0xb1, at), 7, "the real function's answer");
        assert!(is_plane(0x1000_1000, 1) && is_plane(0x100f_0000, 0x2000_0000) && !is_plane(0x1000_3000, 0x1000), "every registered plane, and only those");
        // A decode of a video never registered converts nothing, counted.
        let before = UNREGISTERED.get();
        decoded(0xdead);
        assert_eq!(UNREGISTERED.get(), before + 1);
    }
}
