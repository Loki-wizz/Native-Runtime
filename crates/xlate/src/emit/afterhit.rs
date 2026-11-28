//! `VICTORY_RT_AFTERHIT=1` / `=check` (with native ray tracing, [`super::native_rt`]): the
//! walkers' reads of the hit's instance record and triangle node, made after a walk, answered
//! from the lane's ray query instead of the records the host writes into its images (the port's
//! L4/L5 option 2; `scratch\port\L4-after-hit-reads.md`). Translator lane.
//!
//! The sites come from a table the switch is given (`VICTORY_RT_AFTERHIT_SITES`, a path: one
//! `hash<TAB>site<TAB>field` line each, site the byte offset in the program's native code);
//! no table, nothing is rewritten. A program is listed only when every after-walk read it makes
//! of the hit is one of the fields below (the table's maker checks that). `inst+60`, the BLAS
//! base the triangle addresses come from, stays a real load: until the table is proven to hold
//! every triangle read, a constant there would send a missed one to a wrong address.
//!
//! The lane's hit is the query's committed hit when it has one, else its candidate: a walk that
//! takes the closest hit visits R next after taking it (the commit); one that stops at the
//! first hit leaves it as the candidate, with nothing committed.
//!
//! `=check` makes the load as before and uses it, and counts per program where the query's
//! answer differs in the bits the title keeps ([`RT_AFTERHIT_BY_PROGRAM`]).

use std::collections::HashMap;
use std::sync::OnceLock;

/// A field of the hit the table names, and the bits of it the title keeps.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Field {
    /// Instance record +52: contribution to the hit group index (low 24 bits; the top byte is
    /// the instance's flags, which no listed program keeps).
    Contribution,
    /// Instance record +112: the instance's index in the structure (the host's record; the
    /// title keeps the low 16 bits).
    Index,
    /// Triangle node +48: the geometry index << 8 (the low byte, the geometry's flags, is
    /// shifted out by every reader).
    Geometry,
    /// Triangle node +52 + 4 * (pointer & 7): the primitive index.
    Primitive,
}

impl Field {
    fn parse(s: &str) -> Option<Self> {
        Some(match s {
            "contribution" | "inst+52" => Self::Contribution,
            "index" | "inst+112" => Self::Index,
            "geometry" | "tri+48" => Self::Geometry,
            "primitive" | "tri+52+4k" => Self::Primitive,
            _ => return None,
        })
    }

    /// The counter of a difference in this field, within a program's ([`RT_AFTERHIT_EACH`]).
    pub(crate) fn counter(self) -> u32 {
        1 + self as u32
    }

    /// The bits the title keeps: `(shift right, mask)`.
    pub(crate) fn kept(self) -> (u32, u32) {
        match self {
            Self::Contribution => (0, 0x00FF_FFFF),
            Self::Index => (0, 0xFFFF),
            Self::Geometry => (8, 0x00FF_FFFF),
            Self::Primitive => (0, 0xFFFF_FFFF),
        }
    }
}

/// Per program checked: lanes compared, then a difference in each [`Field`], then lanes whose
/// answer was the candidate (nothing committed).
pub const RT_AFTERHIT_EACH: u32 = 6;
/// The programs given counters, in [`afterhit_programs`] order.
pub const RT_AFTERHIT_PROGRAMS: u32 = 64;
/// See [`RT_AFTERHIT_EACH`]: the last counter.
pub(crate) const CHOSE_CANDIDATE: u32 = 5;

/// 0 off, 1 on, 2 check.
pub fn rt_afterhit() -> u8 {
    #[cfg(test)]
    if let Some(m) = TEST_MODE.get() {
        return m;
    }
    static MODE: OnceLock<u8> = OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("VICTORY_RT_AFTERHIT").as_deref() {
        Ok("1") => 1,
        Ok("check") => 2,
        _ => 0,
    })
}

thread_local! {
    /// Sites answered from the query in this thread's translations (tests read them; a site
    /// the structuriser copies is lowered more than once).
    pub(crate) static SERVED: std::cell::RefCell<std::collections::BTreeSet<usize>> = const { std::cell::RefCell::new(std::collections::BTreeSet::new()) };
    /// Tests: [`rt_afterhit`]'s mode and [`site`]'s table.
    pub(crate) static TEST_MODE: std::cell::Cell<Option<u8>> = const { std::cell::Cell::new(None) };
    pub(crate) static TEST_SITES: std::cell::RefCell<Option<String>> = const { std::cell::RefCell::new(None) };
}

type Table = HashMap<String, HashMap<usize, Field>>;

fn parse(text: &str) -> Table {
    let mut t = Table::new();
    for line in text.lines() {
        let mut f = line.split('\t');
        let (Some(hash), Some(site), Some(field)) = (f.next(), f.next(), f.next()) else { continue };
        let site = site.trim_start_matches("0x");
        let (Ok(site), Some(field)) = (usize::from_str_radix(site, 16), Field::parse(field.trim())) else { continue };
        if hash.len() == 16 {
            t.entry(hash.to_ascii_lowercase()).or_default().insert(site, field);
        }
    }
    t
}

fn table() -> &'static Table {
    static T: OnceLock<Table> = OnceLock::new();
    T.get_or_init(|| {
        let Some(path) = std::env::var_os("VICTORY_RT_AFTERHIT_SITES") else {
            if rt_afterhit() != 0 {
                eprintln!("VICTORY_RT_AFTERHIT without VICTORY_RT_AFTERHIT_SITES: nothing rewritten");
            }
            return Table::new();
        };
        let t = std::fs::read_to_string(&path).map(|s| parse(&s)).unwrap_or_default();
        eprintln!(
            "after-hit reads from the ray query (VICTORY_RT_AFTERHIT): {} programs, {} sites, from {}",
            t.len(),
            t.values().map(HashMap::len).sum::<usize>(),
            std::path::Path::new(&path).display()
        );
        t
    })
}

/// The field the table names at byte `site` of program `hash`, when the switch is on.
pub(crate) fn site(hash: &str, site: usize) -> Option<Field> {
    if rt_afterhit() == 0 {
        return None;
    }
    let hash = short(hash);
    #[cfg(test)]
    if let Some(text) = TEST_SITES.with_borrow(Clone::clone) {
        return parse(&text).get(hash)?.get(&site).copied();
    }
    table().get(hash)?.get(&site).copied()
}

/// The programs given per-program counters, in index order ([`RT_AFTERHIT_PROGRAMS`] at most).
pub fn afterhit_programs() -> Vec<String> {
    let mut v: Vec<String> = table().keys().cloned().collect();
    v.sort();
    v.truncate(RT_AFTERHIT_PROGRAMS as usize);
    v
}

/// Program `hash`'s counter index, if it has one.
/// The table's key of a program hash: its first 16 digits.
fn short(hash: &str) -> &str {
    &hash[..hash.len().min(16)]
}

pub(crate) fn program_index(hash: &str) -> Option<u32> {
    let hash = short(hash);
    #[cfg(test)]
    if TEST_SITES.with_borrow(Option::is_some) {
        return Some(0);
    }
    afterhit_programs().iter().position(|h| h == hash).map(|i| i as u32)
}

/// The table's bytes, for the shader cache's key (only when the switch is on).
pub fn afterhit_key() -> Vec<u8> {
    if rt_afterhit() == 0 {
        return Vec::new();
    }
    let mut v = format!("VICTORY_RT_AFTERHIT={}", rt_afterhit()).into_bytes();
    if let Some(p) = std::env::var_os("VICTORY_RT_AFTERHIT_SITES") {
        v.extend(std::fs::read(p).unwrap_or_default());
    }
    v
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every site the table (`VICTORY_RT_AFTERHIT_SITES`) names in the dumped tracers
    /// (`VICTORY_RT_PROGRAMS`, the user's own cache, read in place) is answered from the query,
    /// on and in check mode, with second images; each translation validates. Returns early
    /// when either is unset.
    #[test]
    fn every_listed_site_is_served_and_validates() {
        let (Some(dir), Some(sites)) = (std::env::var_os("VICTORY_RT_PROGRAMS"), std::env::var_os("VICTORY_RT_AFTERHIT_SITES")) else {
            return;
        };
        let text = std::fs::read_to_string(sites).unwrap();
        let table = parse(&text);
        super::super::TEST_NATIVE_RT.set(Some(true));
        super::super::TEST_RT_SECOND.set(Some(true));
        TEST_SITES.set(Some(text));
        #[cfg(windows)]
        let mut v = super::super::validator::Validator::load(super::super::validator::Validator::default_path().as_deref()).ok();
        let (mut programs, mut sites) = (0, 0);
        // Second images (on, check), then verify mode (check): the title's walk over the DLL's
        // BVH, its copy over the image.
        for (mode, verify) in [(1, false), (2, false), (2, true)] {
            TEST_MODE.set(Some(mode));
            super::super::TEST_NATIVE_RT_VERIFY.set(Some(verify));
            for e in std::fs::read_dir(&dir).unwrap() {
                let path = e.unwrap().path();
                let bytes = std::fs::read(&path).unwrap();
                let hash = crate::name_hash(&bytes)[..16].to_string();
                let Some(want) = table.get(&hash) else { continue };
                SERVED.take();
                let r = super::super::translate(&bytes);
                let shader = r.unwrap_or_else(|e| panic!("{hash} mode {mode}: {e:?}"));
                #[cfg(windows)]
                if let Some(v) = v.as_mut() {
                    v.validate(&mut shader.dxil.clone()).unwrap_or_else(|e| panic!("{hash} mode {mode}: {e:?}"));
                }
                let _ = shader;
                let served = SERVED.take();
                let missed: Vec<_> = want.keys().filter(|s| !served.contains(s)).collect();
                assert!(missed.is_empty(), "{hash} mode {mode} verify {verify}: sites not served {missed:x?}");
                assert_eq!(served.len(), want.len(), "{hash} mode {mode} verify {verify}: sites served");
                programs += 1;
                sites += want.len();
            }
        }
        super::super::TEST_NATIVE_RT.set(None);
        super::super::TEST_RT_SECOND.set(None);
        super::super::TEST_NATIVE_RT_VERIFY.set(None);
        TEST_SITES.set(None);
        TEST_MODE.set(None);
        println!("{programs} translations (three modes), {sites} sites served");
        assert!(programs > 0, "no listed program among the dumped tracers");
    }

    #[test]
    fn the_table_parses_its_lines_and_skips_the_rest() {
        let t = parse("program\tsite\tfield\n00112233445566aa\t0x5cd8\tinst+52\n00112233445566aa\t5e70\tprimitive\nbad\t1\tinst+52\n00112233445566aa\t0x10\tinst+60\n");
        let p = &t["00112233445566aa"];
        assert_eq!(p.len(), 2);
        assert_eq!(p[&0x5cd8], Field::Contribution);
        assert_eq!(p[&0x5e70], Field::Primitive);
        assert_eq!(t.len(), 1);
    }
}
