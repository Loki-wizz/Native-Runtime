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
    let name = b"rayQuery_TraceRayInline";
    let queries = h.dxil.windows(name.len()).filter(|w| *w == name).count();
    println!("translated and validated: {} bytes of DXIL, {queries} TraceRayInline names", h.dxil.len());
}
