//! Timer resolution. The console's short sleeps and timed waits end in about a millisecond;
//! Windows rounds them up to its timer tick (about 15.6 ms unless a process asks for finer).
//! At start host asks, as PC games do, for 1 ms (`timeBeginPeriod`), and tells Windows not to
//! drop that request when the window is hidden (power throttling's timer-resolution flag).
//! The log says what was granted.
//!
//! Diag builds (or `VICTORY_SLEEPS=1`) also count the game's `Sleep` calls, asked against
//! actual time, for the per-second line: a game sleep is then told apart from a wait of ours.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

#[link(name = "winmm", kind = "raw-dylib")]
extern "system" {
    fn timeBeginPeriod(ms: u32) -> u32;
}
#[link(name = "ntdll", kind = "raw-dylib")]
extern "system" {
    fn NtQueryTimerResolution(coarsest: *mut u32, finest: *mut u32, current: *mut u32) -> i32;
}
#[link(name = "kernel32", kind = "raw-dylib")]
extern "system" {
    fn GetCurrentProcess() -> isize;
    fn SetProcessInformation(p: isize, class: u32, info: *const u32, size: u32) -> i32;
    fn Sleep(ms: u32);
}

static CENSUS: AtomicBool = AtomicBool::new(false);
/// This second's: calls, Sleep(0) calls, asked microseconds, taken microseconds; then totals.
pub(crate) static SLEEPS: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];

pub(crate) fn start() {
    unsafe {
        // PROCESS_POWER_THROTTLING_STATE { Version 1, ControlMask IGNORE_TIMER_RESOLUTION, StateMask 0 }:
        // keep honouring the resolution asked for, whatever the window's state.
        let state = [1u32, 4, 0];
        let kept = SetProcessInformation(GetCurrentProcess(), 4, state.as_ptr(), 12) != 0;
        let r = timeBeginPeriod(1);
        let (mut coarse, mut fine, mut cur) = (0, 0, 0);
        NtQueryTimerResolution(&mut coarse, &mut fine, &mut cur);
        crate::log!(
            "host: timer resolution: asked 1 ms ({}), granted {:.3} ms (coarsest {:.3}, finest {:.3}); kept when hidden: {kept}",
            if r == 0 { "accepted" } else { "refused" },
            cur as f64 / 1e4,
            coarse as f64 / 1e4,
            fine as f64 / 1e4
        );
    }
    let on = cfg!(debug_assertions) || std::env::var_os("VICTORY_SLEEPS").is_some_and(|v| v == "1");
    CENSUS.store(on, Ordering::Relaxed);
}

/// The game's Sleep: Windows' own, counted when the census is on.
pub(crate) unsafe extern "system" fn sleep(ms: u32) {
    if !CENSUS.load(Ordering::Relaxed) {
        return crate::waits::sleep(ms, || Sleep(ms));
    }
    let t = std::time::Instant::now();
    crate::waits::sleep(ms, || Sleep(ms));
    let took = t.elapsed().as_micros() as u64;
    for (i, v) in [1, (ms == 0) as u64, ms as u64 * 1000, took].into_iter().enumerate() {
        SLEEPS[i].fetch_add(v, Ordering::Relaxed);
        SLEEPS[i + 4].fetch_add(v, Ordering::Relaxed);
    }
}

/// This second's sleeps as text (and zeroed), or nothing when there were none.
pub(crate) fn line() -> String {
    let v: Vec<u64> = SLEEPS[..4].iter().map(|a| a.swap(0, Ordering::Relaxed)).collect();
    if v[0] == 0 {
        return String::new();
    }
    format!(", game sleeps {} ({} of 0 ms; asked {:.1} ms, took {:.1} ms)", v[0], v[1], v[2] as f64 / 1e3, v[3] as f64 / 1e3)
}

/// Totals for the scorecard: (calls, of 0 ms, asked ms, took ms).
pub(crate) fn totals() -> (u64, u64, f64, f64) {
    let v: Vec<u64> = SLEEPS[4..].iter().map(|a| a.load(Ordering::Relaxed)).collect();
    (v[0], v[1], v[2] as f64 / 1e3, v[3] as f64 / 1e3)
}
