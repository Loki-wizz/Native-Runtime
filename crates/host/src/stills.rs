//! Stills for the picture check (PLAN 17.3): the game's window at fixed frame numbers, into
//! `logs_dir()\<run>-stills\frame-NNNNN.bmp`. `VICTORY_STILLS=n,n,...` picks the presents
//! (default every 150th up to 1500: ten stills in about 50 seconds at 30 fps); only with
//! `VICTORY_RUN` set.
//!
//! Taken from another thread right after present n, through PrintWindow with full content
//! (it reads what the compositor has for the window, so the card's frames show and the
//! window may be covered). So a still is present n or the one after it, never an earlier
//! one. ponytail: one frame of slack; a back-buffer copy from gfx if the check needs exact.

use std::sync::Mutex;
use std::thread::JoinHandle;

#[link(name = "user32", kind = "raw-dylib")]
extern "system" {
    fn EnumWindows(f: extern "system" fn(usize, isize) -> i32, l: isize) -> i32;
    fn GetWindowThreadProcessId(w: usize, pid: *mut u32) -> u32;
    fn IsWindowVisible(w: usize) -> i32;
    fn GetClientRect(w: usize, r: *mut [i32; 4]) -> i32;
    fn GetDC(w: usize) -> usize;
    fn ReleaseDC(w: usize, dc: usize) -> i32;
    fn PrintWindow(w: usize, dc: usize, flags: u32) -> i32;
}
#[link(name = "gdi32", kind = "raw-dylib")]
extern "system" {
    fn CreateCompatibleDC(dc: usize) -> usize;
    fn CreateCompatibleBitmap(dc: usize, w: i32, h: i32) -> usize;
    fn SelectObject(dc: usize, o: usize) -> usize;
    fn GetDIBits(dc: usize, bm: usize, start: u32, lines: u32, bits: *mut u8, info: *mut [u32; 10], usage: u32) -> i32;
    fn DeleteObject(o: usize) -> i32;
    fn DeleteDC(dc: usize) -> i32;
}
#[link(name = "kernel32", kind = "raw-dylib")]
extern "system" {
    fn GetCurrentProcessId() -> u32;
}

static PENDING: Mutex<Vec<JoinHandle<()>>> = Mutex::new(Vec::new());

fn frames() -> &'static [u64] {
    static F: std::sync::OnceLock<Vec<u64>> = std::sync::OnceLock::new();
    F.get_or_init(|| match std::env::var("VICTORY_STILLS") {
        Ok(v) => v.split(',').filter_map(|x| x.trim().parse().ok()).collect(),
        Err(_) => (1..=10).map(|i| i * 150).collect(),
    })
}

/// After present `n` (counted from 1): a still if `n` is one of the frames.
pub(crate) fn after_present(n: u64) {
    if !frames().contains(&n) {
        return;
    }
    let Some(run) = std::env::var_os("VICTORY_RUN") else { return };
    let h = std::thread::spawn(move || {
        let mut dir = crate::paths::logs_dir().join(&run);
        dir.as_mut_os_string().push("-stills");
        let path = dir.join(format!("frame-{n:05}.bmp"));
        match capture().and_then(|(w, h, px)| {
            std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
            std::fs::write(&path, bmp(w, h, &px)).map_err(|e| e.to_string())?;
            Ok((w, h))
        }) {
            Ok((w, h)) => crate::log!("host: still at present {n}: {} ({w}x{h})", path.display()),
            Err(e) => crate::log!("host: no still at present {n}: {e}"),
        }
    });
    PENDING.lock().unwrap_or_else(|e| e.into_inner()).push(h);
}

/// At exit: let stills under way finish (up to 3 seconds; a window whose thread has stopped
/// answering would hold one forever).
pub(crate) fn finish() {
    let t = std::time::Instant::now();
    let mut p = PENDING.lock().unwrap_or_else(|e| e.into_inner());
    while p.iter().any(|h| !h.is_finished()) && t.elapsed().as_secs() < 3 {
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    p.clear();
}

/// The process's largest visible top-level window: (handle, width, height).
fn window() -> Option<(usize, i32, i32)> {
    static BEST: Mutex<(usize, i32, i32)> = Mutex::new((0, 0, 0));
    extern "system" fn each(w: usize, _: isize) -> i32 {
        let mut pid = 0;
        let mut r = [0i32; 4];
        unsafe {
            GetWindowThreadProcessId(w, &mut pid);
            if pid == GetCurrentProcessId() && w != crate::overlay::WINDOW.load(std::sync::atomic::Ordering::Acquire) && IsWindowVisible(w) != 0 && GetClientRect(w, &mut r) != 0 {
                let mut b = BEST.lock().unwrap_or_else(|e| e.into_inner());
                if r[2] * r[3] > b.1 * b.2 {
                    *b = (w, r[2], r[3]);
                }
            }
        }
        1
    }
    static SEARCH: Mutex<()> = Mutex::new(());
    let _one = SEARCH.lock().unwrap_or_else(|e| e.into_inner());
    *BEST.lock().unwrap_or_else(|e| e.into_inner()) = (0, 0, 0);
    unsafe { EnumWindows(each, 0) };
    let b = *BEST.lock().unwrap_or_else(|e| e.into_inner());
    (b.0 != 0 && b.1 > 0 && b.2 > 0).then_some(b)
}

/// The window's client area as top-down BGRA rows.
fn capture() -> Result<(i32, i32, Vec<u8>), String> {
    let (w, wd, ht) = window().ok_or("no visible window of this process")?;
    unsafe {
        let screen = GetDC(0);
        let dc = CreateCompatibleDC(screen);
        let bm = CreateCompatibleBitmap(screen, wd, ht);
        let old = SelectObject(dc, bm);
        // PW_CLIENTONLY | PW_RENDERFULLCONTENT.
        let ok = PrintWindow(w, dc, 3) != 0;
        SelectObject(dc, old);
        let mut px = vec![0u8; (wd * ht * 4) as usize];
        // BITMAPINFOHEADER: size 40, width, -height (top-down), 1 plane, 32 bits, BI_RGB.
        let mut info = [40u32, wd as u32, (-ht) as u32, 1 | 32 << 16, 0, 0, 0, 0, 0, 0];
        let rows = GetDIBits(dc, bm, 0, ht as u32, px.as_mut_ptr(), &mut info, 0);
        DeleteObject(bm);
        DeleteDC(dc);
        ReleaseDC(0, screen);
        if !ok || rows != ht {
            return Err(format!("PrintWindow {ok}, {rows} of {ht} rows"));
        }
        Ok((wd, ht, px))
    }
}

/// A 32-bit top-down BMP.
fn bmp(w: i32, h: i32, px: &[u8]) -> Vec<u8> {
    let mut b = Vec::with_capacity(54 + px.len());
    b.extend(b"BM");
    for v in [54 + px.len() as u32, 0, 54, 40, w as u32, (-h) as u32] {
        b.extend(v.to_le_bytes());
    }
    b.extend((1u16).to_le_bytes());
    b.extend((32u16).to_le_bytes());
    for v in [0u32, px.len() as u32, 2835, 2835, 0, 0] {
        b.extend(v.to_le_bytes());
    }
    b.extend(px);
    b
}
