//! Gathering-run censuses (diag builds only; nothing is concluded from such a run's timing):
//! - writers (`VICTORY_CENSUS_WRITERS=1`): every instruction that writes a range the card reads or
//!   we translate. The ranges are the game's GPU-visible regions by class (graphics heap parts,
//!   the write-only pool and placeholder area with its upload pieces, the streaming window and
//!   views, the card-read commits), and any range a higher crate names with `range` (gfx's view
//!   table and its ring). Their pages are kept read-only; a write faults once.
//! - objects (`VICTORY_CENSUS_OBJECTS=1`): every read and write inside the objects we hand the
//!   game. A crate makes an object's memory with `object` in this mode: its own state in
//!   ordinary memory in front, the part the game reads in pages kept inaccessible. Offsets are
//!   the game's, from the pointer it holds; one past the length still counts against the object,
//!   which measures how far the game reads.
//!
//! A fault records the instruction, opens that one 4 KiB page, single-steps the instruction, and
//! closes the page again. A write also counts the bytes it changed, from a 64-byte window at the
//! target, read before and after. Written at exit, stop, crash and stall (`host::on_write`):
//! `<run>.writers.tsv` (writer, range, count, bytes changed, first offsets, source) and
//! `<run>.objects.tsv` (instruction, kind, offset, read or write, count, source).
//!
//! **Limits.** Counts are a lower bound: while one thread's page is open for its single step,
//! another thread's write to that page goes by unseen. A protection the game changes itself
//! (XMemProtect) is not followed. Object memory is never given back in this mode.

use std::collections::{BTreeMap, HashMap};
use std::sync::{Mutex, Once, OnceLock, RwLock};
use windows::Win32::Foundation::{EXCEPTION_ACCESS_VIOLATION, EXCEPTION_SINGLE_STEP, NTSTATUS};
use windows::Win32::System::Diagnostics::Debug::{AddVectoredExceptionHandler, EXCEPTION_POINTERS};
use windows::Win32::System::Memory::*;

use crate::MapEvent;

const SYS_PAGE: usize = 4096;
const WINDOW: usize = 64;
const FIRST_OFFSETS: usize = 4;

/// Region classes the census watches for writers: every one the card reads or we translate.
const WATCHED: &[&str] = &[
    "streaming GPU window",
    "streaming pool view",
    "write-only placeholder area",
    "coherent pool",
    "write-only pool",
    "graphics read-write commit",
    "write-only commit, uncached",
    "graphics heap part (GPU read-only)",
    "graphics heap part (GPU read-only, write-combined)",
    "graphics heap part (tables and constants)",
    "graphics heap part (write-combined)",
    "graphics heap part (cached)",
];

fn switch(name: &str) -> bool {
    std::env::var(name).as_deref() == Ok("1") && (cfg!(debug_assertions) || cfg!(test))
}

/// The writers census is on for the game's regions (diag builds).
fn regions_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| switch("VICTORY_CENSUS_WRITERS"))
}

#[cfg(test)]
static TEST_ON: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
fn test_on() -> bool {
    #[cfg(test)]
    return TEST_ON.load(std::sync::atomic::Ordering::Relaxed);
    #[cfg(not(test))]
    false
}

/// The writers census is on (diag builds).
pub fn writers_on() -> bool {
    regions_on() || test_on()
}

/// The object census is on (diag builds): make the objects handed to the game with `object`.
pub fn objects_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| switch("VICTORY_CENSUS_OBJECTS")) || test_on()
}

/// What a closed page is: in a writer range (read-only) or object memory (no access).
#[derive(Clone, Copy, PartialEq)]
enum Watch {
    Range,
    Object,
}

/// Closed chunks: start -> (length, protection to open with, protection when closed, kind).
static CLOSED: RwLock<BTreeMap<usize, (usize, u32, u32, Watch)>> = RwLock::new(BTreeMap::new());
/// Named writer ranges: start -> (length, name).
static RANGES: RwLock<BTreeMap<usize, (usize, &'static str)>> = RwLock::new(BTreeMap::new());
/// Objects by the start of their watched part: (bytes the game sees before it, kind).
static OBJECTS: RwLock<BTreeMap<usize, (usize, &'static str)>> = RwLock::new(BTreeMap::new());

#[derive(Default)]
struct Writes {
    count: u64,
    bytes: u64,
    offsets: Vec<usize>,
}
/// (writer, range start) -> what it wrote.
static WRITES: Mutex<Option<HashMap<(usize, usize), Writes>>> = Mutex::new(None);
/// (instruction, object's watched start, offset from the game's pointer, write) -> count.
static ACCESSES: Mutex<Option<HashMap<(usize, usize, usize, bool), u64>>> = Mutex::new(None);

struct Open {
    page: usize,
    closed: u32,
    /// For a write: the window's address, length and bytes before; and its record key.
    write: Option<(usize, usize, [u8; WINDOW], (usize, usize))>,
}
thread_local! {
    static OPEN: std::cell::RefCell<Vec<Open>> = const { std::cell::RefCell::new(Vec::new()) };
}

static FAULTS: host::Counter = host::Counter::new("mem: census: watched accesses recorded");
static UNPROTECTED: host::Counter = host::Counter::new("mem: census: ranges Windows would not protect (not watched)");

fn start() {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| unsafe {
        AddVectoredExceptionHandler(1, Some(handler));
        host::on_write(write);
    });
}

fn protect(va: usize, len: usize, p: u32) -> Option<u32> {
    let mut old = PAGE_PROTECTION_FLAGS(0);
    unsafe { VirtualProtect(va as _, len, PAGE_PROTECTION_FLAGS(p), &mut old) }.ok().map(|_| old.0)
}

/// The protection a page is closed with: read-only (writer ranges) or none (objects), keeping
/// its caching modifiers.
fn closed_form(open: u32, w: Watch) -> u32 {
    match w {
        Watch::Range => PAGE_READONLY.0 | (open & (PAGE_WRITECOMBINE.0 | PAGE_NOCACHE.0)),
        Watch::Object => PAGE_NOACCESS.0,
    }
}

/// Forget closed chunks over `[va, va+len)`, keeping what lies outside it.
fn forget(c: &mut BTreeMap<usize, (usize, u32, u32, Watch)>, va: usize, len: usize) {
    let over: Vec<usize> = c.range(..va + len).rev().take_while(|(&s, &(l, ..))| s + l > va || s >= va).filter(|(&s, &(l, ..))| s + l > va).map(|(&s, _)| s).collect();
    for s in over {
        let (l, o, k, w) = c.remove(&s).unwrap();
        if s < va {
            c.insert(s, (va - s, o, k, w));
        }
        if s + l > va + len {
            c.insert(va + len, (s + l - va - len, o, k, w));
        }
    }
}

/// Close every committed, writable page of `[va, va+len)` for writers.
fn close_range(va: usize, len: usize) {
    let mut c = CLOSED.write().unwrap();
    forget(&mut c, va, len);
    let mut at = va;
    while at < va + len {
        let mut m = MEMORY_BASIC_INFORMATION::default();
        if unsafe { VirtualQuery(Some(at as _), &mut m, size_of_val(&m)) } == 0 {
            break;
        }
        let end = (m.BaseAddress as usize + m.RegionSize).min(va + len);
        let p = m.Protect.0;
        let writable = p & (PAGE_READWRITE.0 | PAGE_WRITECOPY.0 | PAGE_EXECUTE_READWRITE.0) != 0;
        if m.State == MEM_COMMIT && writable && p & PAGE_GUARD.0 == 0 {
            let k = closed_form(p, Watch::Range);
            if protect(at, end - at, k).is_some() {
                c.insert(at, (end - at, p, k, Watch::Range));
            } else if UNPROTECTED.hit() <= 4 {
                host::log!("mem: census: Windows would not protect {at:#x} ({} KiB): {:?}", (end - at) >> 10, unsafe { windows::Win32::Foundation::GetLastError() });
            }
        }
        at = end;
    }
}

/// A higher crate's own range the card reads or we translate (gfx's view table and its ring):
/// watched for writers, by name.
pub fn range(name: &'static str, va: usize, len: usize) {
    if !writers_on() || len == 0 {
        return;
    }
    start();
    RANGES.write().unwrap().insert(va, (len, name));
    close_range(va, len);
}

/// A region the game made: watched if its class is one the card reads.
pub(crate) fn region(what: &'static str, base: usize, size: usize) {
    if regions_on() && WATCHED.contains(&what) {
        start();
        RANGES.write().unwrap().insert(base, (size, what));
        close_range(base, size);
    }
}

/// After maps: close what landed in a watched range.
pub(crate) fn mapped(ev: &[MapEvent]) {
    if !regions_on() {
        return;
    }
    for e in ev {
        match *e {
            MapEvent::Mapped { va, len, .. } if range_at(va).is_some() => close_range(va, len),
            MapEvent::Unmapped { va, len } => forget(&mut CLOSED.write().unwrap(), va, len),
            _ => {}
        }
    }
}

/// `[va, va+len)` changed its memory under the same address (moved onto a card heap, or back):
/// close it again as it is now.
pub(crate) fn remade(va: usize, len: usize) {
    if regions_on() && range_at(va).is_some() {
        close_range(va, len);
    }
}

/// `[va, va+len)` is about to be carried or freed by us: open it.
pub(crate) fn opening(va: usize, len: usize) {
    if !regions_on() {
        return;
    }
    let mut c = CLOSED.write().unwrap();
    let inside: Vec<(usize, usize, u32)> = c.range(va..va + len).map(|(&s, &(l, o, ..))| (s, l, o)).collect();
    for (s, l, o) in inside {
        protect(s, l.min(va + len - s), o);
    }
    forget(&mut c, va, len);
}

/// The innermost named range holding `va`: (start, name).
fn range_at(va: usize) -> Option<(usize, &'static str)> {
    let r = RANGES.read().unwrap();
    r.range(..=va).rev().find(|(&s, &(l, _))| va < s + l).map(|(&s, &(_, n))| (s, n))
}

/// Memory for an object handed to the game, in this mode, zeroed: `[base, base+prefix)` is
/// ordinary memory (a crate's own per-object state, touched on every call), and from
/// `base+prefix`, which falls on a page boundary, `len` bytes and the rest of their pages are
/// watched: every access is counted. `shown` is how many bytes of the object the game sees before
/// the watched part (gfx: the 24-byte header), so offsets are recorded from the game's own
/// pointer, `base+prefix-shown`. `None` when the census is off (make it as usual).
pub fn object(kind: &'static str, prefix: usize, shown: usize, len: usize) -> Option<*mut u8> {
    if !objects_on() {
        return None;
    }
    start();
    // ponytail: one bump arena of pages in 64 MiB chunks, never freed (a gathering run).
    const CHUNK: usize = 64 << 20;
    static ARENA: Mutex<(usize, usize)> = Mutex::new((0, 0));
    let (pre, watched) = (prefix.div_ceil(SYS_PAGE) * SYS_PAGE, len.max(1).div_ceil(SYS_PAGE) * SYS_PAGE);
    let mut a = ARENA.lock().unwrap();
    if a.0 == 0 || a.1 + pre + watched > CHUNK {
        let size = CHUNK.max(pre + watched);
        let base = unsafe { VirtualAlloc(None, size, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
        if base == 0 {
            return None;
        }
        *a = (base, 0);
    }
    let at = a.0 + a.1 + pre;
    a.1 += pre + watched;
    drop(a);
    protect(at, watched, PAGE_NOACCESS.0)?;
    OBJECTS.write().unwrap().insert(at, (shown, kind));
    CLOSED.write().unwrap().insert(at, (watched, PAGE_READWRITE.0, PAGE_NOACCESS.0, Watch::Object));
    Some((at - prefix) as *mut u8)
}

unsafe extern "system" fn handler(p: *mut EXCEPTION_POINTERS) -> i32 {
    let r = unsafe { &*(*p).ExceptionRecord };
    let ctx = unsafe { &mut *(*p).ContextRecord };
    if r.ExceptionCode == NTSTATUS(EXCEPTION_SINGLE_STEP.0) {
        let open: Vec<Open> = OPEN.with(|o| std::mem::take(&mut *o.borrow_mut()));
        if open.is_empty() {
            return 0; // EXCEPTION_CONTINUE_SEARCH: not ours
        }
        for o in open {
            if let Some((w, n, before, key)) = o.write {
                let after = unsafe { std::slice::from_raw_parts(w as *const u8, n) };
                let changed = before[..n].iter().zip(after).filter(|(a, b)| a != b).count() as u64;
                if let Some(m) = WRITES.lock().unwrap().as_mut() {
                    m.entry(key).or_default().bytes += changed;
                }
            }
            protect(o.page, SYS_PAGE, o.closed);
        }
        return -1; // EXCEPTION_CONTINUE_EXECUTION
    }
    if r.ExceptionCode != NTSTATUS(EXCEPTION_ACCESS_VIOLATION.0) || r.NumberParameters < 2 {
        return 0;
    }
    let (write, at) = (r.ExceptionInformation[0] == 1, r.ExceptionInformation[1]);
    let page = at & !(SYS_PAGE - 1);
    let Some((open_as, closed, watch)) = CLOSED.read().unwrap().range(..=page).next_back().filter(|(&s, &(l, ..))| page < s + l).map(|(_, &(_, o, k, w))| (o, k, w)) else {
        return 0;
    };
    // Only a page still closed as we left it (anything else is not ours to settle).
    let mut m = MEMORY_BASIC_INFORMATION::default();
    if unsafe { VirtualQuery(Some(page as _), &mut m, size_of_val(&m)) } == 0 || m.Protect.0 != closed {
        return 0;
    }
    if watch == Watch::Range && !write {
        return 0;
    }
    if protect(page, SYS_PAGE, open_as).is_none() {
        return 0;
    }
    FAULTS.hit();
    let from = r.ExceptionAddress as usize;
    let mut rec = None;
    match watch {
        Watch::Range => {
            let (start, _) = range_at(at).unwrap_or((page, ""));
            let key = (from, start);
            {
                let mut g = WRITES.lock().unwrap();
                let w = g.get_or_insert_with(HashMap::new).entry(key).or_default();
                w.count += 1;
                if w.offsets.len() < FIRST_OFFSETS && !w.offsets.contains(&(at - start)) {
                    w.offsets.push(at - start);
                }
            }
            let n = WINDOW.min(page + SYS_PAGE - at);
            let mut before = [0u8; WINDOW];
            before[..n].copy_from_slice(unsafe { std::slice::from_raw_parts(at as *const u8, n) });
            rec = Some((at, n, before, key));
        }
        Watch::Object => {
            let (obj, shown) = OBJECTS.read().unwrap().range(..=at).next_back().map(|(&s, &(sh, _))| (s, sh)).unwrap_or((page, 0));
            *ACCESSES.lock().unwrap().get_or_insert_with(HashMap::new).entry((from, obj, at - obj + shown, write)).or_default() += 1;
        }
    }
    OPEN.with(|o| o.borrow_mut().push(Open { page, closed, write: rec }));
    ctx.EFlags |= 0x100; // the trap flag: one instruction, then the single step above
    -1
}

/// Write both files (each time: the last is the whole run's). Never waits on a lock.
fn write() {
    let dir = host::paths::logs_dir();
    let run = host::run_name();
    let src = |a: usize| crate::watch::source_name(a);
    if writers_on() {
        if let (Ok(w), Ok(r)) = (WRITES.try_lock(), RANGES.try_read()) {
            let mut rows: Vec<_> = w.as_ref().map(|m| m.iter().collect()).unwrap_or_default();
            rows.sort_by(|a, b| b.1.count.cmp(&a.1.count));
            let mut t = String::from("writer\trange\tcount\tbytes_changed\tfirst_offsets\tsource\n");
            for (&(from, start), v) in rows {
                let name = r.get(&start).map_or("unnamed", |x| x.1);
                let offs = v.offsets.iter().map(|o| format!("{o:#x}")).collect::<Vec<_>>().join(",");
                t += &format!("{}\t{name}\t{}\t{}\t{offs}\t{}\n", host::place(from), v.count, v.bytes, src(from));
            }
            let _ = std::fs::write(dir.join(format!("{run}.writers.tsv")), t);
        }
    }
    if objects_on() {
        if let (Ok(a), Ok(o)) = (ACCESSES.try_lock(), OBJECTS.try_read()) {
            let mut rows: Vec<_> = a.as_ref().map(|m| m.iter().collect()).unwrap_or_default();
            rows.sort_by(|x, y| y.1.cmp(x.1));
            let mut t = String::from("instruction\tkind\toffset\taccess\tcount\tsource\n");
            for (&(from, obj, off, w), n) in rows {
                let kind = o.get(&obj).map_or("between objects", |x| x.1);
                t += &format!("{}\t{kind}\t{off:#x}\t{}\t{n}\t{}\n", host::place(from), if w { "write" } else { "read" }, src(from));
            }
            let _ = std::fs::write(dir.join(format!("{run}.objects.tsv")), t);
        }
    }
}

/// Write the files now (tests).
#[cfg(test)]
mod tests {
    use super::*;

    #[inline(never)]
    fn site_a(p: usize) {
        unsafe { (p as *mut u32).write_volatile(0x1111) }
    }
    #[inline(never)]
    fn site_b(p: usize) {
        unsafe { (p as *mut u64).write_volatile(0x2222_3333) }
    }
    #[inline(never)]
    fn field(p: usize) -> u64 {
        unsafe { (p as *const u64).read_volatile() }
    }

    /// Two write sites into a watched range and two field reads of an object, read back from the
    /// two files (the run's own name, in the temp folder).
    #[test]
    fn writers_and_object_fields_are_written_out() {
        TEST_ON.store(true, std::sync::atomic::Ordering::Relaxed);
        std::env::set_var("VICTORY_RUN", format!("census-test-{}", std::process::id()));
        std::env::set_var("VICTORY_LOGS", std::env::temp_dir());
        let buf = unsafe { VirtualAlloc(None, 0x10000, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
        range("test range", buf, 0x10000);
        site_a(buf + 0x10);
        site_a(buf + 0x10);
        site_b(buf + 0x2008);
        assert_eq!((field(buf + 0x10) as u32, field(buf + 0x2008)), (0x1111, 0x2222_3333), "the writes landed, and reads go by");
        // gfx's shape: its own state before the game's pointer, a 24-byte header the game sees,
        // the watched tail from the page boundary; offsets read from the game's pointer.
        let base = object("test object", 0x58, 0x18, 0x40).unwrap() as usize;
        unsafe { (base as *mut u64).write_volatile(7) }; // ordinary memory: not recorded
        let o = base + 0x58 - 0x18;
        assert_eq!((base + 0x58) % SYS_PAGE, 0, "the watched part starts on a page");
        assert_eq!(field(o + 0x18) + field(o + 0x30), 0, "zeroed");
        write();
        let dir = host::paths::logs_dir();
        let w = std::fs::read_to_string(dir.join(format!("{}.writers.tsv", host::run_name()))).unwrap();
        let rows: Vec<Vec<&str>> = w.lines().filter(|l| l.contains("\ttest range\t")).map(|l| l.split('\t').collect()).collect();
        assert_eq!(rows.len(), 2, "two writers: {w}");
        let mut got: Vec<(&str, &str, &str)> = rows.iter().map(|c| (c[2], c[3], c[4])).collect();
        got.sort();
        assert_eq!(got, [("1", "4", "0x2008"), ("2", "2", "0x10")], "{w}");
        assert!(rows[0][0] != rows[1][0] && rows.iter().all(|c| c[0].contains('+')), "two writers, as module+offset: {w}");
        let a = std::fs::read_to_string(dir.join(format!("{}.objects.tsv", host::run_name()))).unwrap();
        for off in ["0x18", "0x30"] {
            assert!(a.lines().any(|l| l.contains(&format!("\ttest object\t{off}\tread\t1\t"))), "{off}: {a}");
        }
        let _ = std::fs::remove_file(dir.join(format!("{}.writers.tsv", host::run_name())));
        let _ = std::fs::remove_file(dir.join(format!("{}.objects.tsv", host::run_name())));
    }
}
