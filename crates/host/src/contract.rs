//! Contract checks at the calls (CONTRACTS.md): what the game passes and what we answer,
//! compared with what the exe was read to expect. `host::contract!("name", ok, "found ...")`
//! runs in diagnostic builds (debug assertions) or with `VICTORY_CONTRACTS=1` (the switch every
//! lane's checks share), on the first [`FIRST`] calls at each check
//! site, never after (no frame cost); a mismatch logs one line `contract: name: ...` with the
//! game's code that called, is counted by name, and never stops the run. The latest mismatches
//! are kept for the unit tests that break a contract on purpose.

use std::collections::{BTreeMap, VecDeque};
use std::sync::Mutex;

/// Calls checked at each site.
pub const FIRST: u32 = 16;

/// Whether checks run: diagnostic builds, or `VICTORY_CONTRACTS=1` (read once).
pub fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| cfg!(debug_assertions) || std::env::var("VICTORY_CONTRACTS").as_deref() == Ok("1"))
}

static COUNTS: Mutex<BTreeMap<&'static str, u64>> = Mutex::new(BTreeMap::new());
static LAST: Mutex<VecDeque<String>> = Mutex::new(VecDeque::new());

#[link(name = "kernel32", kind = "raw-dylib")]
extern "system" {
    fn RtlCaptureStackBackTrace(skip: u32, n: u32, frames: *mut usize, hash: *mut u32) -> u16;
}

/// The first return address on this thread's stack inside an image host mapped (the game's
/// code that called us), if any.
fn game_site() -> Option<String> {
    let mut f = [0usize; 24];
    let n = unsafe { RtlCaptureStackBackTrace(2, f.len() as u32, f.as_mut_ptr(), std::ptr::null_mut()) };
    f[..n as usize].iter().find_map(|&a| crate::bind::mapped_place(a))
}

/// A contract broken: logged, counted, kept. Called by `contract!`.
pub fn mismatch(name: &'static str, found: String) {
    let at = game_site().map(|s| format!(" (called from {s})")).unwrap_or_default();
    let line = format!("contract: {name}: {found}{at}");
    crate::log!("{line}");
    *COUNTS.lock().unwrap_or_else(|e| e.into_inner()).entry(name).or_default() += 1;
    let mut l = LAST.lock().unwrap_or_else(|e| e.into_inner());
    if l.len() == 64 {
        l.pop_front();
    }
    l.push_back(line);
}

/// The latest mismatch lines (at most 64).
pub fn mismatches() -> Vec<String> {
    LAST.lock().unwrap_or_else(|e| e.into_inner()).iter().cloned().collect()
}

/// Mismatches so far, by contract.
pub fn counts() -> BTreeMap<&'static str, u64> {
    COUNTS.lock().unwrap_or_else(|e| e.into_inner()).clone()
}

/// `contract!("name", ok, "found {}", x)`: true when the contract is broken (logged once per
/// call checked). Off (release without VICTORY_CONTRACTS=1), and past the first calls at the
/// site, nothing is evaluated.
#[macro_export]
macro_rules! contract {
    ($name:literal, $ok:expr, $($found:tt)+) => {{
        static CHECKED: ::std::sync::atomic::AtomicU32 = ::std::sync::atomic::AtomicU32::new(0);
        if $crate::contract::on() && CHECKED.fetch_add(1, ::std::sync::atomic::Ordering::Relaxed) < $crate::contract::FIRST && !($ok) {
            $crate::contract::mismatch($name, format!($($found)+));
            true
        } else {
            false
        }
    }};
}

#[cfg(test)]
mod tests {
    #[test]
    fn a_broken_contract_is_named_counted_and_only_the_first_calls_are_checked() {
        let check = |v: u32| crate::contract!("host test: v is even", v % 2 == 0, "v = {v}");
        assert!(!check(2));
        assert!(check(3));
        assert!(super::mismatches().iter().any(|l| l == "contract: host test: v is even: v = 3"));
        for _ in 0..super::FIRST {
            check(5);
        }
        assert_eq!(super::counts()["host test: v is even"], super::FIRST as u64 - 1, "checks stop after the first calls");
    }
}
