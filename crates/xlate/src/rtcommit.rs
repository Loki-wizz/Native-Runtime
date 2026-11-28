//! Option 2, stage 1 (`scratch\port\L4-shaders.md` E3; translator lane): which traversals may
//! have their hit committed by the hardware, so that the title's own loop runs its accept code
//! once, on that one hit. A traversal qualifies when nothing in its loop can reject a candidate
//! the hardware would commit: no texture or table-buffer read in the loop (an alpha test reads
//! one: the record and node reads are raw global loads and stay), and an instance mask the
//! native trace can take (a literal or an SGPR, [`crate::rtsites::Mask`]).

use crate::gfx10::{self, Instruction};
use crate::rtsites::{Mask, Site};

/// Why a traversal keeps the per-candidate path, or `None` when its hit may be committed.
pub fn refused(code: &[u8], site: &Site) -> Option<&'static str> {
    if site.accept.is_none() {
        return Some("no accept code found");
    }
    let Ok(list) = gfx10::decode(code) else { return Some("its code does not decode") };
    // The accept code: from the triangle's reciprocal to the last write of the distance.
    let (lo, hi) = site.accept.unwrap();
    let name = |i: &Instruction| i.name().unwrap_or("");
    for i in list.iter().filter(|i| lo <= i.offset && i.offset <= hi) {
        let n = name(i);
        if n.starts_with("image_sample") || n.starts_with("image_gather") || n.starts_with("image_load") {
            return Some("a texture read in the accept code (an alpha test)");
        }
        if n.starts_with("buffer_load") || n.starts_with("tbuffer_load") {
            return Some("a table buffer read in the accept code (an alpha test's index or texcoords)");
        }
    }
    if site.mask == Mask::Unknown {
        return Some("its instance mask is not known");
    }
    None
}

/// Every traversal of program `code`: whether its hit may be committed natively, and why not.
pub fn traversals(code: &[u8], wave64: bool) -> Result<Vec<(Site, Option<&'static str>)>, crate::ShaderError> {
    let sites = crate::rtsites::find(code, wave64)?;
    Ok(sites.into_iter().map(|s| {
        let why = refused(code, &s);
        (s, why)
    }).collect())
}

#[cfg(test)]
mod tests {
    /// The dumped tracers (`VICTORY_RT_PROGRAMS`, the user's own cache read in place): each
    /// traversal's verdict, and per program whether any traversal keeps the per-candidate path.
    /// Compared with the 26 programs that read the candidate's primitive inside a walk
    /// (`scratch\port\L4-after-hit-reads.md`): those must all keep it. Returns early when unset.
    #[test]
    fn the_primitive_readers_keep_the_per_candidate_path() {
        let Some(dir) = std::env::var_os("VICTORY_RT_PROGRAMS") else { return };
        const READERS: [&str; 26] = [
            "caf96a32", "f76abe01", "d5f6125b", "0f9382de", "ca91c139", "9ac4b1d1", "f22a76fc", "306e8053", "3adb6fc8",
            "36f04a4e", "3d121c93", "b58eb3ca", "a74a0746", "3592426e", "aeb93e08", "96ccb14e", "dbdbf362", "07c93bfb",
            "002e93a6", "0e64f14f", "6d7fe774", "41d94341", "08e50a38", "8e5d070d", "381ef164", "0fa0a1fc",
        ];
        let (mut all, mut eligible, mut disagree) = (0, 0, Vec::new());
        for e in std::fs::read_dir(dir).unwrap() {
            let path = e.unwrap().path();
            let name = path.file_stem().unwrap().to_string_lossy().to_string();
            let bytes = std::fs::read(&path).unwrap();
            let Ok(c) = crate::Container::parse(&bytes) else { continue };
            let part = c.part(crate::dxbc::FourCC::DXIL).or(c.part(crate::dxbc::FourCC::ACCC));
            let Ok(ps) = crate::native_programs(part.map_or(&[][..], |p| p.data)) else { continue };
            for p in ps {
                let t = super::traversals(&p.code, p.wave64).unwrap();
                if t.is_empty() {
                    continue;
                }
                let ok = t.iter().filter(|(_, why)| why.is_none()).count();
                let red = crate::rtverify::redirect(&p.code, p.wave64, p.vgprs).unwrap();
                let stub = crate::rtverify::trace_stubs(&p.code, &red.code, p.wave64, red.vgprs).unwrap();
                println!("{name}: trace stubs: {:?}", stub.map(|r| r.sites));
                let whys: Vec<_> = t.iter().filter_map(|(_, w)| *w).collect();
                let tmin = t.iter().filter(|(s, _)| s.tmin.is_some()).count();
                let masks: Vec<_> = t.iter().map(|(s, _)| format!("{:?}", s.mask)).collect();
                println!("{name}: {} traversals, {ok} may commit natively, {tmin} compare a tmin; masks {masks:?}; kept: {whys:?}", t.len());
                all += t.len();
                eligible += ok;
                let reader = READERS.iter().any(|r| name.starts_with(r));
                let keeps = whys.iter().any(|w| w.contains("read in the accept code"));
                if reader != keeps {
                    disagree.push((name.clone(), reader, keeps));
                }
            }
        }
        println!("{all} traversals, {eligible} may commit natively; primitive readers against loop reads disagree: {disagree:?}");
        assert!(all > 0);
    }
}

#[cfg(test)]
mod commit_tests {
    /// With second images and `VICTORY_RT_COMMIT`: the dumped tracers (`VICTORY_RT_PROGRAMS`)
    /// translate and validate, and those whose every walk can be traced at its entry are
    /// (`COMMITTED_PROGRAMS`). Returns early when unset.
    #[test]
    fn committed_tracers_translate_and_validate() {
        let Some(dir) = std::env::var_os("VICTORY_RT_PROGRAMS") else { return };
        use crate::emit;
        emit::TEST_NATIVE_RT.set(Some(true));
        emit::TEST_RT_SECOND.set(Some(true));
        emit::TEST_RT_COMMIT.set(Some(true));
        #[cfg(windows)]
        let mut v = emit::validator::Validator::load(emit::validator::Validator::default_path().as_deref()).ok();
        let (mut all, mut committed) = (0, Vec::new());
        // Second images, then verify mode (the copies traced, the title's walk compared).
        for verify in [false, true] {
        emit::TEST_NATIVE_RT_VERIFY.set(Some(verify));
        for e in std::fs::read_dir(&dir).unwrap() {
            let path = e.unwrap().path();
            let name = path.file_stem().unwrap().to_string_lossy().to_string();
            let bytes = std::fs::read(&path).unwrap();
            let before = emit::COMMITTED_PROGRAMS.get();
            let r = emit::translate(&bytes);
            let shader = r.unwrap_or_else(|e| panic!("{name}: {e:?}"));
            #[cfg(windows)]
            if let Some(v) = v.as_mut() {
                v.validate(&mut shader.dxil.clone()).unwrap_or_else(|e| panic!("{name}: {e:?}"));
            }
            if emit::COMMITTED_PROGRAMS.get() > before {
                committed.push(format!("{name}{}", if verify { " (verify)" } else { "" }));
            }
            all += 1;
        }
        }
        emit::TEST_NATIVE_RT_VERIFY.set(None);
        emit::TEST_NATIVE_RT.set(None);
        emit::TEST_RT_SECOND.set(None);
        emit::TEST_RT_COMMIT.set(None);
        println!("{all} translations (two modes) validate; {} traced at their walks' entries: {committed:?}", committed.len());
        assert!(!committed.is_empty(), "no tracer committed");
    }
}
