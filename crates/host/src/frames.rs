//! The call-to-screen meter: for every frame, keyed by the game's present number, six moments on
//! one clock (the processor's performance counter, QueryPerformanceCounter):
//! 1. `first`: the game's first command-list call after its previous present call (gfx calls
//!    `issuing` at a list or allocator reset: the engine starts issuing this frame);
//! 2. its submits, first and last (`submitted`, at the game's ExecuteCommandLists);
//! 3. `call`: the game calls present (`present_called`, which gives the frame its number);
//! 4. `card`: the fence of the frame's last submit completes (`card_done`, from gfx's watcher);
//! 5. `out`: our Present to DXGI returns (`presented`, with DXGI's present count);
//! 6. `screen`: the frame was shown, as Windows reports it, not us. That is DXGI's frame
//!    statistics for the swap chain (`dxgi_stats`: its last shown present and that present's
//!    vertical blank, from the sync time and refresh counts). Where the swap chain gives none,
//!    the desktop compositor's timing is used (`no_dxgi_stats`: the compositor's last shown frame
//!    on or after `out`, an approximation). The log names the source once, with the swap chain's
//!    presentation mode (`mode`).
//!
//! Engine call to screen = 6 - 1, in three parts that add up: the game issuing the frame (1 to 3),
//! ours plus the card (3 to 5), waiting for the display (5 to 6). `<run>.frames.tsv` (one row a
//! frame, written at exit), the per-second line and the scorecard carry it. Per frame it costs
//! counter reads and a few uncontended locks; the file is written once.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

#[link(name = "kernel32", kind = "raw-dylib")]
extern "system" {
    fn QueryPerformanceCounter(t: *mut i64) -> i32;
    fn QueryPerformanceFrequency(f: *mut i64) -> i32;
}

/// The performance counter now (the clock DXGI's sync times are on).
pub fn qpc() -> u64 {
    let mut t = 0;
    unsafe { QueryPerformanceCounter(&mut t) };
    t as u64
}

/// Milliseconds per counter tick.
pub fn ms_per_tick() -> f64 {
    static F: OnceLock<f64> = OnceLock::new();
    *F.get_or_init(|| {
        let mut f = 0;
        unsafe { QueryPerformanceFrequency(&mut f) };
        1000.0 / f.max(1) as f64
    })
}

/// One frame's moments (counter ticks; 0: not seen).
#[derive(Clone, Copy, Default, Debug, PartialEq)]
pub struct Row {
    pub first: u64,
    pub first_submit: u64,
    pub last_submit: u64,
    pub submits: u32,
    pub call: u64,
    pub card: u64,
    pub out: u64,
    pub screen: u64,
    /// DXGI's present count for our Present of this frame (0: none yet).
    pub dxgi: u32,
}

impl Row {
    /// (call to screen, issuing, ours and the card, the display) in milliseconds, when all
    /// four moments they need are there.
    pub fn parts(&self) -> Option<[f64; 4]> {
        if self.first == 0 || self.call == 0 || self.out == 0 || self.screen == 0 {
            return None;
        }
        let d = |a: u64, b: u64| (b as f64 - a as f64) * ms_per_tick();
        Some([d(self.first, self.screen), d(self.first, self.call), d(self.call, self.out), d(self.out, self.screen)])
    }
}

static FIRST: AtomicU64 = AtomicU64::new(0);
static FIRST_SUBMIT: AtomicU64 = AtomicU64::new(0);
static LAST_SUBMIT: AtomicU64 = AtomicU64::new(0);
static SUBMITS: AtomicU64 = AtomicU64::new(0);
static CALLS: AtomicU64 = AtomicU64::new(0);
static ROWS: Mutex<Vec<Row>> = Mutex::new(Vec::new());

fn rows() -> std::sync::MutexGuard<'static, Vec<Row>> {
    ROWS.lock().unwrap_or_else(|e| e.into_inner())
}

/// The game's frame number `k` (1 = the first present call): its row.
fn with(k: u64, f: impl FnOnce(&mut Row)) {
    let mut r = rows();
    if k >= 1 && (k as usize) <= r.len() {
        f(&mut r[k as usize - 1]);
    }
}

/// A command-list call from the game (gfx: list and allocator resets): the first after a present
/// call starts the frame.
pub fn issuing() {
    if FIRST.load(Relaxed) == 0 {
        let _ = FIRST.compare_exchange(0, qpc(), Relaxed, Relaxed);
    }
}

/// The game submits lists (its ExecuteCommandLists call).
pub fn submitted() {
    let t = qpc();
    let _ = FIRST_SUBMIT.compare_exchange(0, t, Relaxed, Relaxed);
    LAST_SUBMIT.store(t, Relaxed);
    SUBMITS.fetch_add(1, Relaxed);
}

/// The game calls present: the frame's number (1, 2, ...), which the later moments take.
pub fn present_called() -> u64 {
    let call = qpc();
    let row = Row {
        first: FIRST.swap(0, Relaxed),
        first_submit: FIRST_SUBMIT.swap(0, Relaxed),
        last_submit: LAST_SUBMIT.swap(0, Relaxed),
        submits: SUBMITS.swap(0, Relaxed) as u32,
        call,
        ..Default::default()
    };
    let mut r = rows();
    let k = CALLS.fetch_add(1, Relaxed) + 1;
    let i = k as usize - 1;
    if r.len() <= i {
        r.resize(i + 1, Row::default());
    }
    r[i] = row;
    k
}

/// The fence of frame `k`'s last submit completed at `t` (gfx's watcher).
pub fn card_done(k: u64, t: u64) {
    with(k, |r| r.card = t);
}

/// Our Present of frame `k` returned; DXGI counts it as present `dxgi`.
pub fn presented(k: u64, dxgi: u32) {
    let t = qpc();
    with(k, |r| {
        r.out = t;
        r.dxgi = dxgi;
    });
}

/// Where the screen moments come from, and the swap chain's presentation (logged on change, and
/// on the scorecard).
static SOURCE: Mutex<(&str, String)> = Mutex::new(("", String::new()));

fn set_source(src: Option<&'static str>, mode: Option<&str>) {
    let mut s = SOURCE.lock().unwrap_or_else(|e| e.into_inner());
    let before = (s.0, s.1.clone());
    if let Some(x) = src {
        s.0 = x;
    }
    if let Some(m) = mode {
        s.1 = m.to_string();
    }
    if (s.0, s.1.as_str()) != (before.0, before.1.as_str()) {
        drop(s);
        crate::log!("frames: on-screen source: {}", source_line());
    }
}

/// The swap chain's presentation, for the source line (gfx: flip model or not, and the
/// presentation mode DXGI reports).
pub fn mode(what: &str) {
    set_source(None, Some(what));
}

/// The source line: which of Windows' reports the screen moments came from, and how frames
/// were presented.
pub fn source_line() -> String {
    let s = SOURCE.lock().unwrap_or_else(|e| e.into_inner());
    [s.0, s.1.as_str()].iter().filter(|x| !x.is_empty()).copied().collect::<Vec<_>>().join("; ")
}

/// DXGI's frame statistics: present `present` was shown at refresh `present_refresh`; refresh
/// `sync_refresh` happened at counter time `sync_qpc`; `period` is ticks per refresh.
pub fn dxgi_stats(present: u32, present_refresh: u32, sync_refresh: u32, sync_qpc: u64, period: u64) {
    if present == 0 || sync_qpc == 0 {
        return;
    }
    set_source(Some("DXGI frame statistics"), None);
    let at = sync_qpc.saturating_sub(sync_refresh.wrapping_sub(present_refresh) as u64 * period);
    let mut r = rows();
    if let Some(row) = r.iter_mut().rev().take(64).find(|x| x.dxgi == present) {
        if row.screen == 0 {
            row.screen = at;
        }
    }
}

/// DWM_TIMING_INFO, as dwmapi.h lays it out (packed to one byte).
#[repr(C, packed)]
#[derive(Default, Clone, Copy)]
struct DwmTiming {
    size: u32,
    rate: [u32; 2],
    qpc_refresh_period: u64,
    rate_compose: [u32; 2],
    qpc_vblank: u64,
    c_refresh: u64,
    c_dx_refresh: u32,
    qpc_compose: u64,
    c_frame: u64,
    c_dx_present: u32,
    c_refresh_frame: u64,
    c_frame_submitted: u64,
    c_dx_present_submitted: u32,
    c_frame_confirmed: u64,
    c_dx_present_confirmed: u32,
    c_refresh_confirmed: u64,
    c_dx_refresh_confirmed: u32,
    c_frames_late: u64,
    c_frames_outstanding: u32,
    c_frame_displayed: u64,
    qpc_frame_displayed: u64,
    c_refresh_frame_displayed: u64,
    c_frame_complete: u64,
    qpc_frame_complete: u64,
    c_frame_pending: u64,
    qpc_frame_pending: u64,
    c_frames_displayed: u64,
    c_frames_complete: u64,
    c_frames_pending: u64,
    c_frames_available: u64,
    c_frames_dropped: u64,
    c_frames_missed: u64,
    c_refresh_next_displayed: u64,
    c_refresh_next_presented: u64,
    c_refreshes_displayed: u64,
    c_refreshes_presented: u64,
    c_refresh_started: u64,
    c_pixels_received: u64,
    c_pixels_drawn: u64,
    c_buffers_empty: u64,
}

/// The desktop compositor's refresh period in counter ticks (0: unknown).
pub fn dwm_period() -> u64 {
    dwm().map_or(0, |t| t.qpc_refresh_period)
}

fn dwm() -> Option<DwmTiming> {
    #[link(name = "dwmapi", kind = "raw-dylib")]
    extern "system" {
        fn DwmGetCompositionTimingInfo(hwnd: isize, info: *mut DwmTiming) -> i32;
    }
    let mut t = DwmTiming { size: std::mem::size_of::<DwmTiming>() as u32, ..Default::default() };
    (unsafe { DwmGetCompositionTimingInfo(0, &mut t) } >= 0).then_some(t)
}

/// No DXGI statistics this time: from the desktop compositor's timing, each frame presented and
/// not yet seen is given the first vertical blank at or after our Present returned, on the
/// compositor's refresh grid (its latest blank and period), once that blank has passed.
/// Approximate: the earliest the compositor could show it, not a report that it did.
pub fn no_dxgi_stats() {
    let Some(t) = dwm() else { return };
    let (vb, period) = (t.qpc_vblank, t.qpc_refresh_period);
    if vb == 0 || period == 0 {
        return;
    }
    set_source(Some("the desktop compositor's timing (approximate: the first vertical blank after our Present; DXGI gave no frame statistics)"), None);
    let mut r = rows();
    for row in r.iter_mut().rev().take(8) {
        if row.out != 0 && row.screen == 0 && row.out <= vb {
            row.screen = first_blank(row.out, vb, period);
        }
    }
}

/// The first blank at or after `out` on the grid through `vb` (at or after `out`) with `period`.
fn first_blank(out: u64, vb: u64, period: u64) -> u64 {
    vb - (vb - out) / period * period
}

fn pct(v: &mut [f64], p: f64) -> f64 {
    if v.is_empty() {
        return f64::NAN;
    }
    v.sort_by(|a, b| a.total_cmp(b));
    v[((v.len() - 1) as f64 * p).round() as usize]
}

/// (count, [median, p99, worst] of call to screen, the parts' medians) of `rows`.
fn stats(rows: &[Row]) -> Option<(usize, [f64; 3], [f64; 3])> {
    let all: Vec<[f64; 4]> = rows.iter().filter_map(Row::parts).collect();
    if all.is_empty() {
        return None;
    }
    let mut c: Vec<f64> = all.iter().map(|p| p[0]).collect();
    let worst = c.iter().cloned().fold(f64::NAN, f64::max);
    let part = |i: usize| pct(&mut all.iter().map(|p| p[i]).collect::<Vec<_>>(), 0.5);
    let parts = [part(1), part(2), part(3)];
    Some((all.len(), [pct(&mut c, 0.5), pct(&mut c, 0.99), worst], parts))
}

static LINE_FROM: AtomicU64 = AtomicU64::new(0);

/// The per-second line's part: frames since the last line whose screen moment is in (the two
/// newest wait for theirs).
/// With the display's median part (present call to screen, less ours and the card).
pub(crate) fn line() -> (String, Option<f64>) {
    let r = rows();
    let to = r.len().saturating_sub(2);
    let from = (LINE_FROM.swap(to as u64, Relaxed) as usize).min(to);
    match stats(&r[from..to]) {
        Some((n, c, p)) => (format!(", call to screen ms median {:.1} p99 {:.1} worst {:.1} (issuing {:.1} + ours and card {:.1} + display {:.1}; {n} frames)", c[0], c[1], c[2], p[0], p[1], p[2]), Some(p[2])),
        None => (String::new(), None),
    }
}

/// The scorecard's rows (markdown) and JSON members.
pub(crate) fn score() -> (String, String) {
    let r = rows();
    let num = |x: f64| if x.is_finite() { format!("{x:.3}") } else { "null".into() };
    let src = source_line();
    match stats(&r) {
        Some((n, c, p)) => (
            format!("| Engine call to screen ms median / p99 / worst ({n} frames; {src}) | {} / {} / {} |\n| ... issuing / ours and the card / the display (medians) | {} / {} / {} |\n", num(c[0]), num(c[1]), num(c[2]), num(p[0]), num(p[1]), num(p[2])),
            format!("  \"call_to_screen_ms\": {{ \"frames\": {n}, \"refresh_ms\": {}, \"median\": {}, \"p99\": {}, \"worst\": {}, \"issuing_median\": {}, \"ours_and_card_median\": {}, \"display_median\": {}, \"source\": \"{}\" }},\n", num(dwm_period() as f64 * ms_per_tick()), num(c[0]), num(c[1]), num(c[2]), num(p[0]), num(p[1]), num(p[2]), src.replace('"', "'")),
        ),
        None => (format!("| Engine call to screen | no frame with all its moments ({} frames; {}) |\n", r.len(), if src.is_empty() { "no on-screen source" } else { &src }), String::new()),
    }
}

/// `<run>.frames.tsv`: one row a frame, the moments in milliseconds from the first frame's call.
pub(crate) fn write(path: &std::path::Path) {
    let r = rows();
    let t0 = r.iter().find(|x| x.call != 0).map_or(0, |x| x.call);
    let ms = |t: u64| if t == 0 { "-".to_string() } else { format!("{:.3}", (t as f64 - t0 as f64) * ms_per_tick()) };
    let mut s = format!("# frames: moments in ms from frame 1's present call; on-screen source: {}\nframe\tfirst\tfirst_submit\tlast_submit\tsubmits\tcall\tcard\tout\tscreen\tdxgi_present\tcall_to_screen\tissuing\tours_and_card\tdisplay\n", source_line());
    for (i, x) in r.iter().enumerate() {
        let p = x.parts().map_or(["-".to_string(), "-".to_string(), "-".to_string(), "-".to_string()], |p| p.map(|v| format!("{v:.3}")));
        s.push_str(&format!("{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\n", i + 1, ms(x.first), ms(x.first_submit), ms(x.last_submit), x.submits, ms(x.call), ms(x.card), ms(x.out), ms(x.screen), x.dxgi, p[0], p[1], p[2], p[3]));
    }
    if let Err(e) = std::fs::write(path, s) {
        crate::log!("frames: {}: {e}", path.display());
    }
}

/// The rows so far (tests).
pub fn snapshot() -> Vec<Row> {
    rows().clone()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A frame's moments land in its row by number, the screen moment by DXGI's present count,
    /// and the parts add up to call to screen.
    #[test]
    fn a_frame_is_stamped_by_number_and_its_parts_add_up() {
        issuing();
        submitted();
        submitted();
        let k = present_called();
        presented(k, 1000 + k as u32);
        let out = snapshot()[k as usize - 1].out;
        let tick = (1.0 / ms_per_tick()) as u64; // a millisecond
        dxgi_stats(1000 + k as u32, 7, 9, out + 20 * tick, 8 * tick);
        let r = snapshot()[k as usize - 1];
        assert_eq!(r.submits, 2);
        assert!(r.first != 0 && r.first <= r.first_submit && r.first_submit <= r.last_submit && r.last_submit <= r.call && r.call <= r.out);
        assert_eq!(r.screen, out + 4 * tick, "two refreshes of 8 ms before the sync time");
        let p = r.parts().unwrap();
        assert!((p[0] - (p[1] + p[2] + p[3])).abs() < 1e-6);
        assert!((p[3] - 4.0).abs() < 0.01);
        assert_eq!(first_blank(105, 130, 10), 110);
        assert_eq!(first_blank(110, 130, 10), 110);
    }
}
