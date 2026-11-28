//! The load watch (`VICTORY_LOAD_WATCH`, on unless `0`): what the game requires before it draws
//! the world, read from inside the process while its load loop runs.
//! `sites_dir()\load.watch.expr.txt` (the loop's layout from `load.watch.txt`, written as
//! expressions over the game's memory) says where everything is;
//! a thread of ours reads them every second and logs a line every 5 s:
//!
//! `load: 12.3 s in loop; required A/B/C objects n/n/n, not resident m/m/m; thresholds [..];
//! escalations used k of 6; no-progress c; blocker f`
//!
//! and, while the not-resident set is under 32 or unchanged for 15 s, `load missing:` with each
//! one's id, entry flags and name. Every read is ReadProcessMemory on our own process: a bad
//! pointer reads as nothing (logged once per key), never a fault, and never on the game's thread.
//!
//! The file: one key a line, `#` comments; values are expressions without spaces:
//! numbers (`0x` hex or decimal), names, `+ - * / &`, `( )`, `[x]` the u64 at x, `[x].4` `.2`
//! `.1` narrower, `[x].f` an f32. Names: `exe`, `loop`, per item `b` `i` `o` `e` `f`, and `def`s.
//! Keys: `def name x`, `loop x`, `running x` (optional; default loop != 0),
//! `list A begin count object` (object from b, i), `entry x` (from o), `id x` and `flags x` (from
//! e), `resident x` (from e, f; 0 = resident), `name x` (optional, from o: an ASCII name's
//! address), `threshold x count` (f32s), `escalations x`, `noprogress x`, `blocker x`,
//! `flag label x` (more "world may start" values, decimal with their change since the last
//! line), `hex label x` (the same in hex). With no `resident` the lists show their sizes alone.

use std::collections::{BTreeMap, HashSet};

#[link(name = "kernel32", kind = "raw-dylib")]
extern "system" {
    fn ReadProcessMemory(process: isize, at: usize, out: *mut u8, n: usize, got: *mut usize) -> i32;
    fn GetCurrentProcess() -> isize;
}

/// `n` bytes at `at` (n <= 8), or None for an address we may not read.
fn read(at: usize, n: usize) -> Option<u64> {
    let (mut v, mut got) = (0u64, 0usize);
    let ok = unsafe { ReadProcessMemory(GetCurrentProcess(), at, &mut v as *mut u64 as *mut u8, n, &mut got) };
    (ok != 0 && got == n).then_some(v)
}

#[derive(Debug, Clone)]
enum E {
    Num(u64),
    Name(String),
    /// A read of width 1, 2, 4 or 8 bytes (0: an f32, its bits).
    Read(Box<E>, u8),
    Op(u8, Box<E>, Box<E>),
}

fn parse(s: &str) -> Result<E, String> {
    let b = s.as_bytes();
    let mut at = 0;
    let e = sum(b, &mut at)?;
    if at != b.len() {
        return Err(format!("{s:?}: unexpected {:?} at {at}", b[at] as char));
    }
    Ok(e)
}
fn sum(b: &[u8], at: &mut usize) -> Result<E, String> {
    let mut l = prod(b, at)?;
    while *at < b.len() && matches!(b[*at], b'+' | b'-') {
        let op = b[*at];
        *at += 1;
        l = E::Op(op, Box::new(l), Box::new(prod(b, at)?));
    }
    Ok(l)
}
fn prod(b: &[u8], at: &mut usize) -> Result<E, String> {
    let mut l = atom(b, at)?;
    while *at < b.len() && matches!(b[*at], b'*' | b'/' | b'&') {
        let op = b[*at];
        *at += 1;
        l = E::Op(op, Box::new(l), Box::new(atom(b, at)?));
    }
    Ok(l)
}
fn atom(b: &[u8], at: &mut usize) -> Result<E, String> {
    let close = |at: &mut usize, c: u8| if *at < b.len() && b[*at] == c { *at += 1; Ok(()) } else { Err(format!("missing {:?}", c as char)) };
    match b.get(*at) {
        Some(b'(') => {
            *at += 1;
            let e = sum(b, at)?;
            close(at, b')')?;
            Ok(e)
        }
        Some(b'[') => {
            *at += 1;
            let e = sum(b, at)?;
            close(at, b']')?;
            let w = if b.get(*at) == Some(&b'.') {
                *at += 2;
                match b.get(*at - 1) {
                    Some(b'1') => 1,
                    Some(b'2') => 2,
                    Some(b'4') => 4,
                    Some(b'8') => 8,
                    Some(b'f') => 0,
                    _ => return Err("a read's width is .1 .2 .4 .8 or .f".into()),
                }
            } else {
                8
            };
            Ok(E::Read(Box::new(e), w))
        }
        Some(c) if c.is_ascii_alphanumeric() || *c == b'_' => {
            let start = *at;
            while *at < b.len() && (b[*at].is_ascii_alphanumeric() || b[*at] == b'_') {
                *at += 1;
            }
            let t = std::str::from_utf8(&b[start..*at]).unwrap();
            if let Some(h) = t.strip_prefix("0x") {
                u64::from_str_radix(h, 16).map(E::Num).map_err(|e| format!("{t}: {e}"))
            } else if t.as_bytes()[0].is_ascii_digit() {
                t.parse().map(E::Num).map_err(|e| format!("{t}: {e}"))
            } else {
                Ok(E::Name(t.into()))
            }
        }
        _ => Err("an expression expected".into()),
    }
}

/// The values an expression may name, and the first bad address a read met.
struct Scope<'a> {
    names: &'a BTreeMap<String, u64>,
    bad: Option<usize>,
}
impl Scope<'_> {
    fn eval(&mut self, e: &E) -> Option<u64> {
        Some(match e {
            E::Num(n) => *n,
            E::Name(n) => *self.names.get(n)?,
            E::Read(x, w) => {
                let a = self.eval(x)? as usize;
                match read(a, if *w == 0 { 4 } else { *w as usize }) {
                    Some(v) => v,
                    None => {
                        self.bad.get_or_insert(a);
                        return None;
                    }
                }
            }
            E::Op(op, l, r) => {
                let (l, r) = (self.eval(l)?, self.eval(r)?);
                match op {
                    b'+' => l.wrapping_add(r),
                    b'-' => l.wrapping_sub(r),
                    b'*' => l.wrapping_mul(r),
                    b'/' => l.checked_div(r)?,
                    _ => l & r,
                }
            }
        })
    }
}

/// Lane X's description of the load loop.
#[derive(Default)]
struct Watch {
    defs: Vec<(String, E)>,
    looped: Option<E>,
    running: Option<E>,
    lists: Vec<(String, E, E, E)>,
    entry: Option<E>,
    id: Option<E>,
    flags: Option<E>,
    resident: Option<E>,
    name: Option<E>,
    threshold: Option<(E, usize)>,
    escalations: Option<E>,
    noprogress: Option<E>,
    blocker: Option<E>,
    /// (label, value, hex).
    extra: Vec<(String, E, bool)>,
}

fn load(text: &str) -> Result<Watch, String> {
    let mut w = Watch::default();
    for (n, line) in text.lines().enumerate() {
        let line = line.split('#').next().unwrap().trim();
        if line.is_empty() {
            continue;
        }
        let f: Vec<&str> = line.split_whitespace().collect();
        let x = |k: usize| f.get(k).ok_or_else(|| format!("line {}: {line:?} is short", n + 1)).and_then(|s| parse(s).map_err(|e| format!("line {}: {e}", n + 1)));
        match f[0] {
            "def" => w.defs.push((f.get(1).ok_or("def without a name")?.to_string(), x(2)?)),
            "loop" => w.looped = Some(x(1)?),
            "running" => w.running = Some(x(1)?),
            "list" => w.lists.push((f.get(1).ok_or("list without a name")?.to_string(), x(2)?, x(3)?, x(4)?)),
            "entry" => w.entry = Some(x(1)?),
            "id" => w.id = Some(x(1)?),
            "flags" => w.flags = Some(x(1)?),
            "resident" => w.resident = Some(x(1)?),
            "name" => w.name = Some(x(1)?),
            "threshold" => w.threshold = Some((x(1)?, f.get(2).and_then(|c| c.parse().ok()).ok_or("threshold needs a count")?)),
            "escalations" => w.escalations = Some(x(1)?),
            "noprogress" => w.noprogress = Some(x(1)?),
            "blocker" => w.blocker = Some(x(1)?),
            "flag" | "hex" => w.extra.push((f.get(1).ok_or("flag without a label")?.to_string(), x(2)?, f[0] == "hex")),
            k => return Err(format!("line {}: unknown key {k:?}", n + 1)),
        }
    }
    if w.looped.is_none() || w.lists.is_empty() || w.resident.is_some() && w.entry.is_none() {
        return Err("loop and a list are needed (and entry, with resident)".into());
    }
    Ok(w)
}

/// One look at the loop.
#[derive(Default, Debug)]
struct Look {
    running: bool,
    /// Per list: (name, objects, not resident; None unreadable or no resident test).
    lists: Vec<(String, Option<usize>, Option<usize>)>,
    /// The not-resident ones: (id, flags, name).
    missing: Vec<(Option<u64>, Option<u64>, String)>,
    thresholds: Vec<Option<f32>>,
    escalations: Option<u64>,
    noprogress: Option<u64>,
    blocker: Option<u64>,
    extra: Vec<(String, Option<u64>, bool)>,
    /// Keys that read a bad pointer this look, with the address.
    bad: Vec<(String, usize)>,
}

/// The most objects read from one list in a look (a wild count is not followed further).
const MAX_OBJECTS: u64 = 1 << 16;

impl Watch {
    fn look(&self, exe: usize) -> Look {
        let mut names = BTreeMap::from([("exe".to_string(), exe as u64)]);
        let mut out = Look::default();
        let eval = |names: &BTreeMap<String, u64>, key: &str, e: &E, bad: &mut Vec<(String, usize)>| {
            let mut s = Scope { names, bad: None };
            let v = s.eval(e);
            if let Some(a) = s.bad {
                if !bad.iter().any(|(k, _)| k == key) {
                    bad.push((key.to_string(), a));
                }
            }
            v
        };
        let mut bad = Vec::new();
        for (n, e) in &self.defs {
            if let Some(v) = eval(&names, n, e, &mut bad) {
                names.insert(n.clone(), v);
            }
        }
        let looped = eval(&names, "loop", self.looped.as_ref().unwrap(), &mut bad).unwrap_or(0);
        names.insert("loop".into(), looped);
        out.running = match &self.running {
            Some(r) => eval(&names, "running", r, &mut bad).unwrap_or(0) != 0,
            None => looped != 0,
        };
        if out.running {
            for (list, begin, count, object) in &self.lists {
                let mut s = names.clone();
                let (Some(b), Some(c)) = (eval(&s, list, begin, &mut bad), eval(&s, list, count, &mut bad)) else {
                    out.lists.push((list.clone(), None, None));
                    continue;
                };
                let (Some(entry), Some(resident)) = (&self.entry, &self.resident) else {
                    out.lists.push((list.clone(), Some(c as usize), None));
                    continue;
                };
                s.insert("b".into(), b);
                let mut missing = 0;
                for i in 0..c.min(MAX_OBJECTS) {
                    s.insert("i".into(), i);
                    let Some(o) = eval(&s, list, object, &mut bad) else { continue };
                    s.insert("o".into(), o);
                    let Some(e) = eval(&s, "entry", entry, &mut bad) else { continue };
                    s.insert("e".into(), e);
                    let flags = self.flags.as_ref().and_then(|x| eval(&s, "flags", x, &mut bad));
                    s.insert("f".into(), flags.unwrap_or(0));
                    if eval(&s, "resident", resident, &mut bad) == Some(0) {
                        continue;
                    }
                    missing += 1;
                    let id = self.id.as_ref().and_then(|x| eval(&s, "id", x, &mut bad));
                    let name = self.name.as_ref().and_then(|x| eval(&s, "name", x, &mut bad)).map(|a| text_at(a as usize)).unwrap_or_default();
                    out.missing.push((id, flags, name));
                }
                out.lists.push((list.clone(), Some(c as usize), Some(missing)));
            }
        } else {
            // Out of the loop the loop-relative keys point nowhere: not read.
            out.bad = bad;
            return out;
        }
        if let Some((t, n)) = &self.threshold {
            let base = eval(&names, "threshold", t, &mut bad);
            out.thresholds = (0..*n).map(|k| base.and_then(|b| read(b as usize + 4 * k, 4)).map(|v| f32::from_bits(v as u32))).collect();
        }
        out.escalations = self.escalations.as_ref().and_then(|x| eval(&names, "escalations", x, &mut bad));
        out.noprogress = self.noprogress.as_ref().and_then(|x| eval(&names, "noprogress", x, &mut bad));
        out.blocker = self.blocker.as_ref().and_then(|x| eval(&names, "blocker", x, &mut bad));
        out.extra = self.extra.iter().map(|(l, x, h)| (l.clone(), eval(&names, l, x, &mut bad), *h)).collect();
        out.bad = bad;
        out
    }
}

/// An ASCII name at `at`, up to 64 bytes, read guarded.
fn text_at(at: usize) -> String {
    let mut s = Vec::new();
    for k in (0..64).step_by(8) {
        let Some(v) = read(at + k, 8) else { break };
        for b in v.to_le_bytes() {
            if b == 0 {
                return String::from_utf8_lossy(&s).into();
            }
            s.push(b);
        }
    }
    String::from_utf8_lossy(&s).into()
}

fn opt(v: Option<impl std::fmt::Display>) -> String {
    v.map_or("?".into(), |v| v.to_string())
}

/// The 5 s line; `before` is the last line's extra values, for their change.
fn line(t: f64, l: &Look, before: &[Option<u64>]) -> String {
    let names: Vec<_> = l.lists.iter().map(|x| x.0.as_str()).collect();
    let totals: Vec<_> = l.lists.iter().map(|x| opt(x.1)).collect();
    let missing: Vec<_> = l.lists.iter().map(|x| opt(x.2)).collect();
    let th: Vec<_> = l.thresholds.iter().map(|v| v.map_or("?".into(), |v| format!("{v}"))).collect();
    let mut s = format!(
        "load: {t:.1} s in loop; required {} objects {}, not resident {}; thresholds [{}]; escalations used {} of 6; no-progress {}; blocker {}",
        names.join("/"),
        totals.join("/"),
        missing.join("/"),
        th.join(" "),
        opt(l.escalations),
        opt(l.noprogress),
        opt(l.blocker)
    );
    for (k, (label, v, hex)) in l.extra.iter().enumerate() {
        let shown = match v {
            None => "?".to_string(),
            Some(v) if *hex => format!("{v:#x}"),
            Some(v) => match before.get(k).copied().flatten() {
                Some(b) if b != *v => format!("{v} ({:+})", *v as i64 - b as i64),
                _ => v.to_string(),
            },
        };
        s += &format!("; {label} {shown}");
    }
    s
}

/// The most missing objects named in one line.
const NAMED: usize = 64;

/// What the watch has seen across looks: the loop's start, the not-resident set and since when.
#[derive(Default)]
struct Watcher {
    start: Option<f64>,
    last_line: f64,
    set: Vec<Option<u64>>,
    since: f64,
    told_bad: HashSet<String>,
    before: Vec<Option<u64>>,
}

impl Watcher {
    /// The lines for a look taken at `now` seconds.
    fn step(&mut self, now: f64, l: &Look) -> Vec<String> {
        let mut out = Vec::new();
        for (k, a) in &l.bad {
            if self.told_bad.insert(k.clone()) {
                out.push(format!("load watch: {k} read a bad pointer ({a:#x}); skipped"));
            }
        }
        let mut set: Vec<_> = l.missing.iter().map(|m| m.0).collect();
        set.sort();
        let Some(start) = self.start else {
            if l.running {
                self.start = Some(now);
                self.set = set;
                self.last_line = now;
                self.since = now;
                out.push(format!("load: the load loop runs ({:.1} s after launch)", crate::meter::since_launch()));
            }
            return out;
        };
        if !l.running {
            out.push(format!("load: the loop is over after {:.1} s", now - start));
            *self = Watcher { told_bad: std::mem::take(&mut self.told_bad), ..Default::default() };
            return out;
        }
        if set != self.set {
            self.set = set;
            self.since = now;
        }
        if now - self.last_line >= 5.0 {
            self.last_line = now;
            out.push(line(now - start, l, &self.before));
            self.before = l.extra.iter().map(|x| x.1).collect();
            if !l.missing.is_empty() && (l.missing.len() < 32 || now - self.since >= 15.0) {
                let shown: Vec<_> = l.missing.iter().take(NAMED).map(|(id, f, n)| format!("{} flags {}{}", opt(*id), f.map_or("?".into(), |f| format!("{f:#x}")), if n.is_empty() { String::new() } else { format!(" {n}") })).collect();
                out.push(format!("load missing: {} not resident (unchanged {:.0} s): {}{}", l.missing.len(), now - self.since, shown.join(", "), if l.missing.len() > NAMED { ", ..." } else { "" }));
            }
        }
        out
    }
}

/// Start the watch on the mapped exe (from the binder, before the game's entry).
pub(crate) fn start(exe: usize) {
    if std::env::var("VICTORY_LOAD_WATCH").as_deref() == Ok("0") || cfg!(test) {
        return;
    }
    let f = crate::paths::sites_dir().join("load.watch.expr.txt");
    let w = match std::fs::read_to_string(&f).map_err(|e| e.to_string()).and_then(|t| load(&t)) {
        Ok(w) => w,
        Err(e) => {
            crate::log!("load watch: off ({}: {e})", f.display());
            return;
        }
    };
    crate::log!("load watch: on ({} lists, from {})", w.lists.len(), f.display());
    std::thread::spawn(move || {
        let t0 = std::time::Instant::now();
        let mut watcher = Watcher::default();
        loop {
            std::thread::sleep(std::time::Duration::from_secs(1));
            let l = w.look(exe);
            for line in watcher.step(t0.elapsed().as_secs_f64(), &l) {
                crate::log!("{line}");
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A fake load loop: an "exe" block whose word 0 points at the loop object; the loop object
    /// holds a list {begin, count} of object pointers at +0x10, a no-progress count at +0x20 and
    /// escalations at +0x28; each object points at its entry (+0), whose id is +0 and flags +8;
    /// resident when flags & 0x71 is 0. Thresholds: six f32s in the exe block at +0x40.
    struct Fake {
        exe: Vec<u64>,
        looped: Vec<u64>,
        objects: Vec<Vec<u64>>,
        entries: Vec<Vec<u64>>,
        list: Vec<u64>,
    }

    fn fake(flags: &[u64]) -> Box<Fake> {
        let mut f = Box::new(Fake { exe: vec![0; 16], looped: vec![0; 8], objects: vec![], entries: vec![], list: vec![] });
        for (k, &fl) in flags.iter().enumerate() {
            f.entries.push(vec![100 + k as u64, fl]);
        }
        for k in 0..flags.len() {
            let e = f.entries[k].as_ptr() as u64;
            f.objects.push(vec![e]);
        }
        f.list = f.objects.iter().map(|o| o.as_ptr() as u64).collect();
        f.looped[2] = f.list.as_ptr() as u64;
        f.looped[3] = flags.len() as u64;
        f.looped[4] = 2;
        f.looped[5] = 6;
        f.exe[0] = f.looped.as_ptr() as u64;
        let th: [f32; 6] = [1.0, 6.0, 6.0, 1.5, 6.0, 6.0];
        for (k, p) in th.chunks(2).enumerate() {
            f.exe[8 + k] = p[0].to_bits() as u64 | (p[1].to_bits() as u64) << 32;
        }
        f
    }

    const SITES: &str = "
        # the fake's layout
        loop [exe]
        list A [loop+0x10] [loop+0x18].4 [b+i*8]
        entry [o]
        id [e]
        flags [e+8].4
        resident f&0x71
        threshold exe+0x40 6
        noprogress [loop+0x20]
        escalations [loop+0x28]
        blocker [exe+0x8]
        hex world [exe+0x10].1
        flag steps [loop+0x30].4
    ";

    #[test]
    fn expressions_read_and_compute_with_precedence() {
        let v = [7u64, 0x1234];
        let names = BTreeMap::from([("x".to_string(), v.as_ptr() as u64)]);
        let mut s = Scope { names: &names, bad: None };
        assert_eq!(s.eval(&parse("[x+8].2+2*3").unwrap()), Some(0x1234 + 6));
        assert_eq!(s.eval(&parse("([x]-1)/2&0xff").unwrap()), Some(3));
        assert!(parse("[x").is_err() && parse("x y").is_err() && parse("[x].3").is_err());
    }

    #[test]
    fn a_bad_pointer_reads_nothing_and_is_named_once() {
        let names = BTreeMap::new();
        let mut s = Scope { names: &names, bad: None };
        assert_eq!(s.eval(&parse("[[0x10]+8]").unwrap()), None);
        assert_eq!(s.bad, Some(0x10));
        let w = load("loop [0x10]\nrunning 1\nlist A [loop] 1 [b]\nentry [o]\nresident 0").unwrap();
        let mut watcher = Watcher::default();
        let first = watcher.step(0.0, &w.look(0));
        assert!(first.iter().filter(|l| l.contains("bad pointer (0x10)")).count() == 1, "{first:?}");
        assert!(!watcher.step(6.0, &w.look(0)).iter().any(|l| l.contains("bad pointer")), "once");
    }

    #[test]
    fn the_watch_counts_the_required_objects_and_names_the_missing_ones() {
        let f = fake(&[0, 0x10, 0, 0x81, 0]);
        let w = load(SITES).unwrap();
        let exe = f.exe.as_ptr() as usize;
        let l = w.look(exe);
        assert!(l.running && l.bad.is_empty(), "{l:?}");
        assert_eq!(l.lists, vec![("A".to_string(), Some(5), Some(2))]);
        let mut watcher = Watcher::default();
        assert!(watcher.step(1.0, &l)[0].starts_with("load: the load loop runs"));
        assert!(watcher.step(3.0, &l).is_empty(), "a line every 5 s");
        let lines = watcher.step(6.5, &l);
        assert_eq!(lines[0], "load: 5.5 s in loop; required A objects 5, not resident 2; thresholds [1 6 6 1.5 6 6]; escalations used 6 of 6; no-progress 2; blocker 0; world 0x0; steps 0");
        assert_eq!(lines[1], "load missing: 2 not resident (unchanged 6 s): 101 flags 0x10, 103 flags 0x81");
    }

    #[test]
    fn a_large_missing_set_is_named_only_once_unchanged_for_15_s() {
        let flags: Vec<u64> = (0..40).map(|_| 1).collect();
        let f = fake(&flags);
        let w = load(SITES).unwrap();
        let exe = f.exe.as_ptr() as usize;
        let mut watcher = Watcher::default();
        watcher.step(0.0, &w.look(exe));
        assert_eq!(watcher.step(5.0, &w.look(exe)).len(), 1, "40 missing, set new: the line alone");
        assert_eq!(watcher.step(10.0, &w.look(exe)).len(), 1);
        let named = watcher.step(15.0, &w.look(exe));
        assert!(named.len() == 2 && named[1].starts_with("load missing: 40 not resident (unchanged 15 s)"), "{named:?}");
    }

    #[test]
    fn the_loop_ending_is_logged_with_its_length() {
        let mut f = fake(&[0]);
        let w = load(SITES).unwrap();
        let exe = f.exe.as_ptr() as usize;
        let mut watcher = Watcher::default();
        watcher.step(2.0, &w.look(exe));
        f.exe[0] = 0;
        assert_eq!(watcher.step(9.0, &w.look(exe)), vec!["load: the loop is over after 7.0 s".to_string()]);
    }

    #[test]
    fn without_a_resident_test_the_lists_show_their_sizes_and_counters_their_change() {
        let mut f = fake(&[0, 1, 1]);
        let w = load("loop [exe]\nlist A [loop+0x10] [loop+0x18].4 b+i*12\nflag steps [loop+0x30].4\nhex bits [loop+0x28]").unwrap();
        let exe = f.exe.as_ptr() as usize;
        let mut watcher = Watcher::default();
        watcher.step(0.0, &w.look(exe));
        f.looped[6] = 40;
        assert_eq!(watcher.step(5.0, &w.look(exe)), vec!["load: 5.0 s in loop; required A objects 3, not resident ?; thresholds []; escalations used ? of 6; no-progress ?; blocker ?; steps 40; bits 0x6".to_string()]);
        f.looped[6] = 52;
        assert!(watcher.step(10.0, &w.look(exe))[0].ends_with("steps 52 (+12); bits 0x6"));
    }

    /// The run's file (outside the repo: it holds the game's addresses) parses.
    #[test]
    fn the_sites_file_parses_when_present() {
        let f = crate::paths::sites_dir().join("load.watch.expr.txt");
        let Ok(text) = std::fs::read_to_string(&f) else { return };
        if let Err(e) = load(&text) {
            panic!("{}: {e}", f.display());
        }
    }

    #[test]
    fn a_file_without_the_needed_keys_is_refused() {
        assert!(load("loop [exe]").is_err());
        assert!(load("loop [exe]\nbogus 1").err().unwrap().contains("unknown key"));
    }
}
