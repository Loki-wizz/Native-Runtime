//! host: maps the game's exe, binds its imports, applies the hash-checked patches and runs
//! its entry point. Also the log and the stop-and-count facility every other crate uses.
//!
//! The seam: `sys`, `mem`, `gfx`, `shader`, `rt` and `stream` depend on this crate for
//! `log!`, `stub!`, `stop!` and `Export`. Each hands back a table of the console-only
//! imports it answers. `app` (the program) collects the tables and calls `run`.

use std::ffi::c_void;
use std::fmt;
use std::fs::File;
use std::io::Write;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;

pub mod paths;

/// One console-only import answered by a crate of ours.
pub struct Export {
    pub dll: &'static str,
    pub name: &'static str,
    pub addr: *const c_void,
}
unsafe impl Sync for Export {}

/// What a platform crate hands the binder.
pub type Exports = &'static [Export];

static LOG: Mutex<Option<File>> = Mutex::new(None);

/// Send the log to a file as well as stderr.
pub fn log_to(path: &std::path::Path) -> std::io::Result<()> {
    *LOG.lock().unwrap() = Some(File::create(path)?);
    Ok(())
}

#[doc(hidden)]
pub fn write_log(args: fmt::Arguments) {
    let line = format!("{args}\n");
    eprint!("{line}");
    if let Some(f) = LOG.lock().unwrap().as_mut() {
        let _ = f.write_all(line.as_bytes());
    }
}

/// A named count that shows in the scorecard once it has fired.
pub struct Counter {
    pub name: &'static str,
    n: AtomicU64,
}

static COUNTERS: Mutex<Vec<&'static Counter>> = Mutex::new(Vec::new());

impl Counter {
    pub const fn new(name: &'static str) -> Self {
        Self { name, n: AtomicU64::new(0) }
    }
    /// Count one. Returns the count after it.
    pub fn hit(&'static self) -> u64 {
        self.add(1)
    }
    pub fn add(&'static self, by: u64) -> u64 {
        let before = self.n.fetch_add(by, Ordering::Relaxed);
        if before == 0 {
            COUNTERS.lock().unwrap().push(self);
        }
        before + by
    }
    pub fn get(&self) -> u64 {
        self.n.load(Ordering::Relaxed)
    }
}

/// Every counter that has fired, with its count.
pub fn counters() -> Vec<(&'static str, u64)> {
    COUNTERS.lock().unwrap().iter().map(|c| (c.name, c.get())).collect()
}

/// Log every counter and end the process. Rule 7: a stop is loud, named and counted.
pub fn stop_now(name: &str) -> ! {
    write_log(format_args!("STOP {name}"));
    for (n, c) in counters() {
        write_log(format_args!("  count {c:>12}  {n}"));
    }
    std::process::exit(3)
}

#[macro_export]
macro_rules! log {
    ($($t:tt)*) => { $crate::write_log(format_args!($($t)*)) };
}

/// Something not written yet that the game can survive: counted, logged at its first hit.
#[macro_export]
macro_rules! stub {
    ($name:literal) => {{
        static C: $crate::Counter = $crate::Counter::new($name);
        if C.hit() == 1 {
            $crate::log!("STUB {}", $name);
        }
    }};
}

/// Something not written yet that the game cannot survive.
#[macro_export]
macro_rules! stop {
    ($name:literal) => {
        $crate::stop_now($name)
    };
}

/// Map the exe, bind imports (Windows' own straight to Windows, console-only to `tables`),
/// apply patches, call the entry point. Lane A writes this; gate 0 is its first proof.
pub fn run(tables: &[Exports]) -> ! {
    let ours: usize = tables.iter().map(|t| t.len()).sum();
    log!("host: {} console-only imports answered by our crates", ours);
    log!("host: game folder {}", paths::game_dir().display());
    stop!("host::run: the mapper is not written")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_counter_shows_only_after_it_fires() {
        static C: Counter = Counter::new("test: fires");
        assert!(!counters().iter().any(|(n, _)| *n == "test: fires"));
        assert_eq!(C.hit(), 1);
        assert_eq!(C.add(2), 3);
        assert!(counters().contains(&("test: fires", 3)));
    }
}
