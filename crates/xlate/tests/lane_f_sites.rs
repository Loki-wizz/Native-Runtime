//! Lane F: XLATE_SITES=<container path>: the site finder's sites of its program, each with the
//! instruction before its loop, and the program's code written next to it as `<path>.code`.

#[test]
fn list_sites() {
    let Ok(path) = std::env::var("XLATE_SITES") else { return };
    let bytes = std::fs::read(&path).unwrap();
    let c = xlate::Container::parse(&bytes).unwrap();
    let dxil = c.part(xlate::FourCC::DXIL).or(c.part(xlate::FourCC::ACCC)).unwrap();
    let native = xlate::native_programs(dxil.data).unwrap().into_iter().find(|p| matches!(p.stage, xlate::HwStage::Cs)).unwrap();
    std::fs::write(format!("{path}.code"), &native.code).unwrap();
    let list = xlate::gfx10::decode(&native.code).unwrap();
    for s in xlate::rtsites::find(&native.code, native.wave64).unwrap() {
        let start = s.top_loop.unwrap_or(s.lane_loop).0;
        let k = list.partition_point(|i| i.offset < start);
        let p = &list[k - 1];
        println!("site {s:x?}\n  before the loop: {:#x} {}", p.offset, p.name().unwrap_or("?"));
    }
    println!("vgprs {} wave64 {}", native.vgprs, native.wave64);
}

/// Lane F: XLATE_QUERY=<container path> with VICTORY_RT_QUERY_PLANS naming its walks: the
/// program translates with each planned walk replaced by one ray query, and validates.
#[test]
fn planned_walks_translate_and_validate() {
    let Ok(path) = std::env::var("XLATE_QUERY") else { return };
    let bytes = std::fs::read(&path).unwrap();
    println!("program hash {}", &xlate::name_hash(&bytes)[..16]);
    let mut h = xlate::emit::translate(&bytes).unwrap();
    let mut v = xlate::emit::validator::Validator::load(xlate::emit::validator::Validator::default_path().as_deref()).unwrap();
    v.validate(&mut h.dxil).unwrap();
    std::fs::write(format!("{path}.query.dxil"), &h.dxil).unwrap();
    
    println!("translated and validated: {} bytes of DXIL", h.dxil.len());
}

/// Lane F: XLATE_SITES_DIR=<folder of containers>: every compute program's traversal sites,
/// one line each (container, loop, shape, mask, far rule in the accept code, committed
/// registers, tmin, the engine's refusal), and a count by form at the end.
#[test]
fn classify_sites() {
    let Ok(dir) = std::env::var("XLATE_SITES_DIR") else { return };
    let mut lines = String::new();
    let mut forms: std::collections::BTreeMap<String, (usize, std::collections::BTreeSet<String>)> = Default::default();
    let (mut programs, mut with) = (0, 0);
    for e in std::fs::read_dir(&dir).unwrap() {
        let path = e.unwrap().path();
        let Ok(bytes) = std::fs::read(&path) else { continue };
        let Ok(c) = xlate::Container::parse(&bytes) else { continue };
        let Some(dxil) = c.part(xlate::FourCC::DXIL).or(c.part(xlate::FourCC::ACCC)) else { continue };
        let Ok(natives) = xlate::native_programs(dxil.data) else { continue };
        let Some(native) = natives.into_iter().find(|p| matches!(p.stage, xlate::HwStage::Cs)) else { continue };
        programs += 1;
        let Ok(sites) = xlate::rtsites::find(&native.code, native.wave64) else { continue };
        if sites.is_empty() {
            continue;
        }
        with += 1;
        let list = xlate::gfx10::decode(&native.code).unwrap();
        let name = path.file_stem().unwrap().to_string_lossy().to_string();
        for s in &sites {
            let far = s.accept.is_some_and(|(a, b)| list.iter().any(|i| i.offset >= a && i.offset <= b && i.name() == Some("v_min_f32")));
            let refused = xlate::rtcommit::refused(&native.code, s).unwrap_or("-");
            let form = format!("{:?} mask {} far {} committed {} tmin {} wave64 {} engine {}", s.shape, match s.mask { xlate::rtsites::Mask::Literal(_) => "literal", xlate::rtsites::Mask::Scalar(..) => "scalar", _ => "unknown" }, far, s.committed.len().min(4), s.tmin.is_some(), native.wave64, if refused == "-" { "ok" } else { refused });
            let f = forms.entry(form.clone()).or_default();
            f.0 += 1;
            f.1.insert(name.clone());
            lines += &format!("{name}\t{:#x}-{:#x}\t{form}\n", s.lane_loop.0, s.exit);
        }
    }
    std::fs::write(format!("{dir}.sites.tsv"), &lines).unwrap();
    println!("{programs} compute programs, {with} with traversal sites, {} sites", lines.lines().count());
    for (f, (n, progs)) in &forms {
        println!("{n:5} sites in {:4} programs: {f}", progs.len());
    }
}
