//! First-use contract checks (scratch\port\CONTRACTS.md; the rows of scratch\port\contracts\b.md):
//! at each memory call the live arguments and our answer are compared with what the game expects,
//! the first few times each (row, call site) is seen; a mismatch is one log line naming the row,
//! the site, what was expected and what was found, and a counter per row; never a stop. Diag and
//! test builds only (`debug_assertions`), or `VICTORY_CONTRACTS=1`: no cost in release.

use std::collections::HashMap;
use std::sync::Mutex;

/// Checks per (row, call site) before it is cached as seen.
const FIRST: u32 = 4;

pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| cfg!(debug_assertions) || std::env::var("VICTORY_CONTRACTS").as_deref() == Ok("1"))
}

/// Whether row `row` at call site `site` is still within its first checks.
pub(crate) fn due(row: &'static str, site: usize) -> bool {
    if !on() {
        return false;
    }
    static SEEN: Mutex<Option<HashMap<(&'static str, usize), u32>>> = Mutex::new(None);
    let mut g = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    let n = g.get_or_insert_with(Default::default).entry((row, site)).or_insert(0);
    *n += 1;
    *n <= FIRST
}

/// Row `row` at `site`: when `ok` is false, the mismatch logged (`found` says what was seen) and
/// counted under the row's name.
pub(crate) fn check(row: &'static str, site: usize, expected: &str, ok: bool, found: impl FnOnce() -> String) {
    if ok {
        return;
    }
    static COUNTERS: Mutex<Option<HashMap<&'static str, &'static host::Counter>>> = Mutex::new(None);
    let c = *COUNTERS.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(Default::default).entry(row).or_insert_with(|| {
        Box::leak(Box::new(host::Counter::new(Box::leak(format!("mem: contract mismatch {row}").into_boxed_str()))))
    });
    c.hit();
    host::log!("mem: contract {row} at {site:#x}: expected {expected}; found {}", found());
}

/// Mismatches counted so far under row `row`.
#[cfg(test)]
pub(crate) fn mismatches(row: &str) -> u64 {
    host::counters().into_iter().find(|c| c.0 == format!("mem: contract mismatch {row}")).map_or(0, |c| c.1)
}
