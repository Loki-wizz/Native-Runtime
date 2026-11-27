//! The loader's budget word kept live against the card's real budget (PLAN section 5, last bullet).
//!
//! One word is both the streaming pool's size and the loader's byte limit, written once by the
//! game at start (exe: X-30) and compared by the loader with its running total plus each load
//! (exe: X-143, X-245); its address and the total's are in `sites\mem.sites.txt`. Never below
//! the loader's running total (exe: X-246). The pool keeps its full
//! size (it is PC memory); what is limited is the word: system pages held plus the graphics bytes
//! the card can really hold, where those are the card's budget less everything on the card that
//! is not streamed graphics. The word is only lowered or restored, never raised above the
//! game's own value. `stream` reports its counts with `set_streamed`. A thread re-reads the
//! budget when Windows says it changed, and logs the word beside the budget every minute.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Once;
use windows::Win32::Foundation::{HANDLE, LUID};
use windows::Win32::Graphics::Direct3D12::ID3D12Device;
use windows::Win32::Graphics::Dxgi::*;
use windows::Win32::System::Memory::{VirtualQuery, MEMORY_BASIC_INFORMATION, MEM_COMMIT};
use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};

static SYSTEM: AtomicU64 = AtomicU64::new(0);
static GRAPHICS_ON_CARD: AtomicU64 = AtomicU64::new(0);
static WORD: AtomicUsize = AtomicUsize::new(0);
static STARTED: Once = Once::new();

static LOWERED: host::Counter = host::Counter::new("mem: loader budget word lowered below the game's value");
static RESTORED: host::Counter = host::Counter::new("mem: loader budget word restored to the game's value");
static CHANGED_BY_GAME: host::Counter = host::Counter::new("mem: loader budget word changed by the game after start (mem stops writing it)");
static BUDGET_EVENTS: host::Counter = host::Counter::new("mem: card budget changes from Windows");

/// `stream` reports the streaming pool's system pages held and the bytes of its graphics pages
/// now on the card.
pub fn set_streamed(system_bytes: u64, graphics_on_card_bytes: u64) {
    SYSTEM.store(system_bytes, Ordering::Relaxed);
    GRAPHICS_ON_CARD.store(graphics_on_card_bytes, Ordering::Relaxed);
}

/// An address from the sites file, if it is there.
pub(crate) fn site(name: &str) -> Option<usize> {
    let text = std::fs::read_to_string(host::paths::sites_dir().join("mem.sites.txt")).ok()?;
    let line = text.lines().find(|l| l.split_whitespace().next() == Some(name))?;
    let a = line.split_whitespace().nth(1)?;
    usize::from_str_radix(a.trim_start_matches("0x"), 16).ok()
}

/// The word's value given the card's budget and use: never above the game's own value, and
/// never below the loader's running total `held` (exe: X-246: below it, readers that subtract the
/// total from the word go wrong).
pub(crate) fn word_for(start: u64, held: u64, system: u64, budget: u64, usage: u64, graphics_on_card: u64) -> u64 {
    let other = usage.saturating_sub(graphics_on_card);
    start.min((system + budget.saturating_sub(other)).max(held))
}

fn committed(va: usize) -> bool {
    let mut m = MEMORY_BASIC_INFORMATION::default();
    let n = unsafe { VirtualQuery(Some(va as _), &mut m, size_of::<MEMORY_BASIC_INFORMATION>()) };
    n != 0 && m.State == MEM_COMMIT
}

/// Start keeping the word, once, when the device comes (from `attach_device`).
pub(crate) fn start(dev: &ID3D12Device) {
    if cfg!(test) {
        return; // mem's own tests: no game exe, and the word's address may hold a test's memory
    }
    let (Some(at), Some(total)) = (site("loader_budget_word"), site("loader_total_word")) else {
        host::stub!("mem: no loader budget word or total in sites\\mem.sites.txt (the word is left as the game wrote it)");
        return;
    };
    WORD.store(at, Ordering::Relaxed);
    let luid: LUID = unsafe { dev.GetAdapterLuid() };
    STARTED.call_once(|| {
        std::thread::Builder::new().name("mem budget".into()).spawn(move || run(at, total, luid)).expect("the mem budget thread");
    });
}

fn run(at: usize, total: usize, luid: LUID) {
    let adapter: IDXGIAdapter3 = match unsafe { CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0)).and_then(|f| f.EnumAdapterByLuid(luid)) } {
        Ok(a) => a,
        Err(e) => {
            host::log!("mem: budget: the device's adapter is not found: {e}; the word is left as the game wrote it");
            return;
        }
    };
    let event: HANDLE = unsafe { CreateEventW(None, false, false, None) }.unwrap();
    let _cookie = unsafe { adapter.RegisterVideoMemoryBudgetChangeNotificationEvent(event) };
    let (mut start, mut last) = (0u64, 0u64);
    let mut minute = std::time::Instant::now();
    loop {
        // Wakes on a budget change, or every second to follow stream's counts.
        if unsafe { WaitForSingleObject(event, 1000) }.0 == 0 {
            BUDGET_EVENTS.hit();
        }
        if !committed(at) {
            continue; // the exe is not mapped (tests) or not yet
        }
        let word = unsafe { &*(at as *const AtomicU64) };
        let now = word.load(Ordering::Relaxed);
        if start == 0 {
            if now == 0 {
                continue; // the game has not written it yet
            }
            (start, last) = (now, now);
            host::log!("mem: loader budget word: the game's value {} MiB", start >> 20);
        }
        if now != last {
            CHANGED_BY_GAME.hit();
            host::log!("mem: loader budget word changed by the game to {} MiB; mem stops writing it", now >> 20);
            return;
        }
        let mut info = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
        if unsafe { adapter.QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &mut info) }.is_err() {
            continue;
        }
        let (system, graphics) = (SYSTEM.load(Ordering::Relaxed), GRAPHICS_ON_CARD.load(Ordering::Relaxed));
        let held = unsafe { &*(total as *const AtomicU64) }.load(Ordering::Relaxed);
        let want = word_for(start, held, system, info.Budget, info.CurrentUsage, graphics);
        if want != last {
            word.store(want, Ordering::Relaxed);
            if want < start { LOWERED.hit() } else { RESTORED.hit() };
            last = want;
        }
        if minute.elapsed().as_secs() >= 60 {
            minute = std::time::Instant::now();
            host::log!(
                "mem: budget: card {} of {} MiB in use, streamed graphics on the card {} MiB, system pages {} MiB; loader word {} MiB (game's {})",
                info.CurrentUsage >> 20,
                info.Budget >> 20,
                graphics >> 20,
                system >> 20,
                last >> 20,
                start >> 20
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::word_for;
    const M: u64 = 1 << 20;

    #[test]
    fn the_word_follows_the_card_and_never_passes_the_games_value() {
        let start = 6236 * M;
        // Plenty of card room: the game's own value.
        assert_eq!(word_for(start, 0, 1000 * M, 9300 * M, 4000 * M, 0), start);
        // 3,000 MiB used by others, 2,000 MiB of streamed graphics on the card, 500 MiB system pages:
        // the card holds 9,300 - 3,000 = 6,300 MiB of graphics; word = 500 + 6,300, capped.
        assert_eq!(word_for(start, 0, 500 * M, 9300 * M, 5000 * M, 2000 * M), start);
        // A smaller budget (another program took card memory): lowered.
        assert_eq!(word_for(start, 0, 500 * M, 6000 * M, 5000 * M, 2000 * M), 3500 * M);
        // Over budget already: only the system pages remain.
        assert_eq!(word_for(start, 0, 500 * M, 2000 * M, 5000 * M, 2000 * M), 500 * M);
        // Never below what the loader already holds.
        assert_eq!(word_for(start, 4000 * M, 500 * M, 6000 * M, 5000 * M, 2000 * M), 4000 * M);
    }
}
