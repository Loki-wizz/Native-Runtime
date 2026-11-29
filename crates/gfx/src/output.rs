//! `VICTORY_OUTPUT=<lines>` (lane I1 r3l; 1440 gives 2560x1440): the game's output at most that
//! many lines, through the game's own display option, as if its player had chosen that row of the
//! game's display table; the render kept at the size it has at the game's own output (on this
//! profile 2560x1440: the scale word 1.0 at a 1440 output), so only the output-sized targets shrink.
//! `VICTORY_OUTPUT_RENDER=game`: the scale left as the game sets it (the render follows the output
//! at 2/3), for comparison. Unset `VICTORY_OUTPUT`: everything as the game picks.
//!
//! exe: X-726 (the output's mode list is read for its refresh only: no row of it sizes anything);
//! X-727 (the output size: the option block's display size, read and snapped to the game's own
//! table at start, pushed again at each settings apply through the one function that writes the
//! output size; the window, the presented surface, so our swap chain and the stills, and the
//! upscaler's output follow it); X-728 (render = output x the upscaler's scale word, set to 2/3
//! before each render-size computation). Three sites in gfx.patches.txt and the output size's
//! address in gfx.sites.txt (`output_size`), outside the tree.

use std::sync::atomic::{AtomicU32, Ordering::Relaxed};

static FITTED: host::Counter = host::Counter::new("gfx: output sizes the game chose fitted to VICTORY_OUTPUT's lines (its display option at start, its output size at an apply)");
static SCALED: host::Counter = host::Counter::new("gfx: render scale words set to keep the render at the game's own output's size (VICTORY_OUTPUT)");

/// The game's own scale word (2/3), as the site's instruction writes it.
const GAME_SCALE: f32 = f32::from_bits(0x3f2a_aaab);
/// The largest output height the game chose (before the fit).
static CHOSEN: AtomicU32 = AtomicU32::new(0);

#[cfg(test)]
thread_local! {
    pub(crate) static TEST_SWITCH: std::cell::Cell<(u32, bool)> = const { std::cell::Cell::new((0, false)) };
    pub(crate) static TEST_SIZE_AT: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// (lines, the game's render scale kept).
fn switch() -> (u32, bool) {
    #[cfg(test)]
    return TEST_SWITCH.with(|t| t.get());
    #[cfg(not(test))]
    {
        static S: std::sync::OnceLock<(u32, bool)> = std::sync::OnceLock::new();
        *S.get_or_init(|| {
            let n = std::env::var("VICTORY_OUTPUT").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
            let game = std::env::var("VICTORY_OUTPUT_RENDER").as_deref() == Ok("game");
            if n != 0 {
                host::log!("gfx: output: at most {n} lines; render {}", if game { "as the game scales it" } else { "kept at the game's own output's size" });
            }
            (n, game)
        })
    }
}

/// (w, h) at most `n` lines, its shape kept; an unset option (h 0) is the 16:9 row of `n` lines.
/// `n` 0: unchanged.
fn fit(w: u32, h: u32, n: u32) -> (u32, u32) {
    match () {
        _ if n == 0 || (h != 0 && h <= n) => (w, h),
        _ if h == 0 => (n * 16 / 9, n),
        _ => ((w as u64 * n as u64 / h as u64) as u32, n),
    }
}

fn fitted(w: u32, h: u32, what: &str) -> (u32, u32) {
    CHOSEN.fetch_max(h, Relaxed);
    let f = fit(w, h, switch().0);
    if f != (w, h) && FITTED.hit() <= 4 {
        host::log!("gfx: output: {what} {w}x{h} fitted to {}x{} (VICTORY_OUTPUT)", f.0, f.1);
    }
    f
}

/// The scale that keeps the render at the game's own output's size: (2/3 x chosen) / now, at
/// most 1.0 (the upscaler's own ceiling); an unset option (chosen 0) renders at the output.
fn scale(chosen: u32, now: u32, n: u32, game: bool) -> f32 {
    match () {
        _ if n == 0 || game || now == 0 => GAME_SCALE,
        _ if chosen == 0 => 1.0,
        _ if chosen <= now => GAME_SCALE,
        _ => (GAME_SCALE * chosen as f32 / now as f32).min(1.0),
    }
}

/// Site `gfx_output_option` (X-727: the start's read of the option block, at its byte copy;
/// registers: the block, the settings): the byte copy the site replaced, and the block's display
/// size fitted before the game reads it (the next instruction).
///
/// # Safety
/// Called by the site only, with the block and the settings.
pub(crate) unsafe extern "system" fn option(block: usize, settings: usize, _: usize, _: usize) {
    unsafe {
        *((settings + 0x13c) as *mut u8) = *((block + 0x1e8) as *const u8);
        let (pw, ph) = ((block + 0x204) as *mut u32, (block + 0x208) as *mut u32);
        (*pw, *ph) = fitted(*pw, *ph, "display option");
    }
}

/// Site `gfx_output_size` (X-727: the one function that writes the output size after start,
/// jumped to with the game's (width, height)): both words written as it writes them, fitted.
///
/// # Safety
/// Called by the site only (or a test that set the size's address).
pub(crate) unsafe extern "system" fn size(w: u32, h: u32) {
    let (w, h) = fitted(w, h, "output size");
    let at = size_at();
    if at != 0 {
        unsafe { (*(at as *mut u32), *((at + 4) as *mut u32)) = (w, h) };
    }
}

/// The output size's two words (`output_size` in gfx.sites.txt; 0, and a stop, when absent).
fn size_at() -> usize {
    #[cfg(test)]
    return TEST_SIZE_AT.with(|t| t.get());
    #[cfg(not(test))]
    {
        static AT: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        *AT.get_or_init(|| crate::views::site("output_size").unwrap_or_else(|| host::stop!("gfx: no output_size in sites gfx.sites.txt with the output sites on: the output size is not written (X-727)", 0)))
    }
}

/// Site `gfx_output_scale` (X-728: the upscaler's set-up, at its store of the scale word;
/// register: the upscaler): the scale word, the game's 2/3 unless the switch keeps the render.
///
/// # Safety
/// Called by the site only, with the upscaler object.
pub(crate) unsafe extern "system" fn render_scale(upscaler: usize, _: usize, _: usize, _: usize) {
    let (n, game) = switch();
    let at = size_at();
    let now = if at == 0 { 0 } else { unsafe { *((at + 4) as *const u32) } };
    let s = scale(CHOSEN.load(Relaxed), now, n, game);
    if s != GAME_SCALE && SCALED.hit() == 1 {
        host::log!("gfx: output: render scale {s} (the game's {GAME_SCALE})");
    }
    unsafe { *((upscaler + 0x90) as *mut f32) = s };
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_output_is_fitted_to_its_lines_and_the_render_kept_through_the_sites() {
        assert_eq!(fit(3840, 2160, 1440), (2560, 1440));
        assert_eq!(fit(2560, 1440, 1440), (2560, 1440));
        assert_eq!(fit(1920, 1080, 1440), (1920, 1080), "a smaller choice kept");
        assert_eq!(fit(0, 0, 1440), (2560, 1440), "an unset option: the 1440 row");
        assert_eq!(fit(3840, 2160, 0), (3840, 2160), "off: what the game picks");
        assert_eq!(scale(2160, 1440, 1440, false), 1.0, "(b): the render kept at 2560x1440");
        assert_eq!(scale(2160, 1800, 1800, false), GAME_SCALE * 2160.0 / 1800.0, "between: still 1440 lines of render");
        assert_eq!(scale(2160, 1080, 1080, false), 1.0, "at most 1.0");
        assert_eq!(scale(2160, 1440, 1440, true), GAME_SCALE, "(a): the game's own scale");
        assert_eq!(scale(2160, 2160, 0, false), GAME_SCALE, "off");
        assert_eq!(scale(0, 1440, 1440, false), 1.0, "an unset option: rendered at its 1440 lines");
        assert_eq!(scale(1080, 1080, 1440, false), GAME_SCALE, "the game's own smaller choice: its own scale");
        let site = |name: &str| crate::exports().iter().find(|e| e.dll == "site" && e.name == name).map(|e| e.addr as usize);
        assert_eq!(site("gfx_output_option"), Some(option as *const () as usize));
        assert_eq!(site("gfx_output_scale"), Some(render_scale as *const () as usize));
        // The option block and the settings as the start's read sees them.
        let mut block = vec![0u8; 0x300];
        let mut settings = vec![0u8; 0x200];
        block[0x1e8] = 0x5a;
        block[0x204..0x208].copy_from_slice(&3840u32.to_le_bytes());
        block[0x208..0x20c].copy_from_slice(&2160u32.to_le_bytes());
        let (b, s) = (block.as_mut_ptr() as usize, settings.as_mut_ptr() as usize);
        let word = |v: &[u8], at: usize| u32::from_le_bytes(v[at..at + 4].try_into().unwrap());
        unsafe { option(b, s, 0, 0) };
        assert_eq!((settings[0x13c], word(&block, 0x204), word(&block, 0x208)), (0x5a, 3840, 2160), "off: the site's byte copy only");
        TEST_SWITCH.with(|t| t.set((1440, false)));
        settings[0x13c] = 0;
        unsafe { option(b, s, 0, 0) };
        assert_eq!((settings[0x13c], word(&block, 0x204), word(&block, 0x208)), (0x5a, 2560, 1440));
        // The output size's writer, reached as the host's jump reaches it: the site's export.
        let mut out = [0u32; 2];
        TEST_SIZE_AT.with(|t| t.set(out.as_mut_ptr() as usize));
        let size: unsafe extern "system" fn(u32, u32) = unsafe { std::mem::transmute(site("gfx_output_size").unwrap()) };
        unsafe { size(3840, 2160) };
        assert_eq!(out, [2560, 1440]);
        // The upscaler's scale word at that output: 1.0, or the game's 2/3 for (a).
        let mut up = [0f32; 0x30];
        unsafe { render_scale(up.as_mut_ptr() as usize, 0, 0, 0) };
        assert_eq!(up[0x90 / 4], 1.0);
        TEST_SWITCH.with(|t| t.set((1440, true)));
        unsafe { render_scale(up.as_mut_ptr() as usize, 0, 0, 0) };
        assert_eq!(up[0x90 / 4], GAME_SCALE);
        TEST_SWITCH.with(|t| t.set((0, false)));
        unsafe { size(3840, 2160) };
        assert_eq!(out, [3840, 2160], "off: the game's function as it was");
        unsafe { render_scale(up.as_mut_ptr() as usize, 0, 0, 0) };
        assert_eq!(up[0x90 / 4], GAME_SCALE, "off: the game's instruction as it was");
    }
}
