//! `VICTORY_LOG_CB_DWORD=<container>:<which>:<offset>,...` (lane F's iteration budgets): the first
//! time each named compute program (its container hash, or a prefix of it) dispatches, the dword
//! at `offset` of a buffer it reads is read from the game's memory on the processor and logged
//! `rt-budget <container> <value>`. `<which>`:
//! - `t<P>@<byte>`: the buffer view at byte `<byte>` of the table the title bound at root
//!   parameter P (lane F's "s[4:5]+0x1020" is `t0@0x1020`);
//! - `cb0`: the program's constant buffer, one line per buffer view its user data names (each
//!   labelled with its table and byte), until the one meant is known.

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex, OnceLock};

use crate::engine::{Layout, ListState, UserKind};

#[derive(Clone, Copy, Debug, PartialEq)]
enum Which {
    Cb0,
    Table { param: u32, byte: u32 },
}

fn num(s: &str) -> Option<u32> {
    match s.strip_prefix("0x") {
        Some(h) => u32::from_str_radix(h, 16).ok(),
        None => s.parse().ok(),
    }
}

fn parse(text: &str) -> Vec<(String, Which, u32)> {
    text.split(',').filter(|e| !e.trim().is_empty()).filter_map(|e| {
        let mut it = e.trim().split(':');
        let (c, w, o) = (it.next()?, it.next()?, num(it.next()?)?);
        let w = if w == "cb0" {
            Which::Cb0
        } else {
            let rest = w.strip_prefix("table").or_else(|| w.strip_prefix('t'))?;
            let (p, b) = rest.split_once('@').unwrap_or((rest, "0"));
            Which::Table { param: num(p)?, byte: num(b)? }
        };
        Some((c.to_ascii_lowercase(), w, o))
    }).collect()
}

fn asked() -> &'static [(String, Which, u32)] {
    static A: OnceLock<Vec<(String, Which, u32)>> = OnceLock::new();
    A.get_or_init(|| {
        let a = std::env::var("VICTORY_LOG_CB_DWORD").map(|t| parse(&t)).unwrap_or_default();
        if !a.is_empty() {
            host::log!("gfx: logging budget dwords at first dispatch: {a:?}");
        }
        a
    })
}

/// Whether the switch names any program.
pub(crate) fn on() -> bool {
    !asked().is_empty()
}

/// Watched pipelines (real pointer): their container hash and layout.
static WATCHED: Mutex<Option<HashMap<usize, (String, Arc<Layout>)>>> = Mutex::new(None);

/// A compute pipeline made from container `hash` (hex): watched when the switch names it.
pub(crate) fn made(real: usize, hash: &str, layout: &Arc<Layout>) {
    if asked().iter().any(|(c, ..)| hash.starts_with(c.as_str())) {
        WATCHED.lock().unwrap().get_or_insert_with(HashMap::new).insert(real, (hash.to_string(), layout.clone()));
    }
}

/// A dispatch of real pipeline `real` with the list's title arguments `st`.
pub(crate) fn dispatch(real: usize, st: &ListState) {
    let Some((hash, layout)) = WATCHED.lock().unwrap().as_ref().and_then(|w| w.get(&real).cloned()) else { return };
    static DONE: Mutex<Option<HashSet<String>>> = Mutex::new(None);
    if !DONE.lock().unwrap().get_or_insert_with(HashSet::new).insert(hash.clone()) {
        return;
    }
    let read = |table: u32, byte: u32, off: u32| -> String {
        let Some(h) = st.table_of(table) else { return format!("no table bound at parameter {table}") };
        let a = crate::views::address(h as usize + byte as usize);
        if a == 0 {
            return format!("no buffer view at byte {byte:#x} of table {table}");
        }
        let at = (a + off as u64) as usize;
        if !crate::readable(at, 4) {
            return format!("buffer at {a:#x}: +{off:#x} not readable");
        }
        format!("{} (buffer at {a:#x}, table {table} byte {byte:#x}, +{off:#x})", unsafe { std::ptr::read_unaligned(at as *const u32) })
    };
    for (c, w, off) in asked().iter().filter(|(c, ..)| hash.starts_with(c.as_str())) {
        match *w {
            Which::Table { param, byte } => host::log!("rt-budget {c} {}", read(param, byte, *off)),
            Which::Cb0 => {
                let mut seen = HashSet::new();
                for u in layout.user.iter().flat_map(|(_, us, _)| us) {
                    if matches!(u.kind, UserKind::ViewAddress { high: false }) && seen.insert((u.param, u.in_param)) {
                        host::log!("rt-budget {c} {} (cb0 candidate)", read(u.param as u32, u.in_param * 4, *off));
                    }
                }
                if seen.is_empty() {
                    host::log!("rt-budget {c} none: the program names no buffer view in its user data");
                }
            }
        }
    }
}

#[cfg(test)]
#[test]
fn the_switch_reads_lane_fs_four_entries() {
    let a = parse("10eff0c3:cb0:0x78, ed5e35f2:cb0:0x78,14ac2e00:t0@0x1020:0x1ac,9201635f:table0@4128:428");
    assert_eq!(a.len(), 4);
    assert_eq!(a[0], ("10eff0c3".into(), Which::Cb0, 0x78));
    assert_eq!(a[2], ("14ac2e00".into(), Which::Table { param: 0, byte: 0x1020 }, 0x1ac));
    assert_eq!(a[3].1, Which::Table { param: 0, byte: 0x1020 });
    assert_eq!(a[3].2, 0x1ac);
    assert_eq!(parse("abc:t1:0x10")[0].1, Which::Table { param: 1, byte: 0 });
}
