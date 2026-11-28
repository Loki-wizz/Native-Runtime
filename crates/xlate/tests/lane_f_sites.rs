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

/// Lane F: XLATE_PLAN_DIR=<folder of containers>, XLATE_PLAN_OUT=<plan file>: a plan for every
/// traversal site whose accept code reads no table buffer (`rtsites`/`rtcommit` on the
/// container's code; the instance mask from `shader::walks` where the site finder has none),
/// written as plan lines; then every program with plans translated with them and validated.
/// Prints sites planned, programs with every site planned, and each refusal by reason.
#[test]
fn plan_fixed_rule_sites() {
    let (Ok(dir), Ok(out)) = (std::env::var("XLATE_PLAN_DIR"), std::env::var("XLATE_PLAN_OUT")) else { return };
    let mut lines = String::new();
    let mut why: std::collections::BTreeMap<String, usize> = Default::default();
    let (mut sites_all, mut planned, mut complete, mut programs) = (0, 0, 0, Vec::new());
    for e in std::fs::read_dir(&dir).unwrap() {
        let path = e.unwrap().path();
        let Ok(bytes) = std::fs::read(&path) else { continue };
        let Ok(c) = xlate::Container::parse(&bytes) else { continue };
        let Some(dxil) = c.part(xlate::FourCC::DXIL).or(c.part(xlate::FourCC::ACCC)) else { continue };
        let Ok(natives) = xlate::native_programs(dxil.data) else { continue };
        let Some(native) = natives.into_iter().find(|p| matches!(p.stage, xlate::HwStage::Cs)) else { continue };
        let Ok(sites) = xlate::rtsites::find(&native.code, native.wave64) else { continue };
        if sites.is_empty() {
            continue;
        }
        let hash = xlate::name_hash(&bytes)[..16].to_string();
        let ours = shader::isa::decode(&native.code).map(|c| shader::walks::sites(&c)).unwrap_or_default();
        let mut mine = Vec::new();
        let derived = xlate::rtverify::derive_plans(&native.code, native.wave64, native.vgprs, &sites, &hash);
        for (s, d) in sites.iter().zip(derived) {
            sites_all += 1;
            let r: Result<xlate::rtverify::QueryPlan, String> = match xlate::rtcommit::refused(&native.code, s) {
                Some(w) if w.contains("table buffer") => Err(w.to_string()),
                _ => d,
            };
            let r = r.and_then(|mut p| {
                p.mask = match s.mask {
                    xlate::rtsites::Mask::Literal(m) => m,
                    _ => match ours.iter().find(|o| o.inner.0 as usize == s.lane_loop.0 || o.ray.is_some_and(|r| r.entry as usize == p.first)).and_then(|o| o.mask) {
                        Some(shader::walks::Mask::Known(m)) => m as u8,
                        _ => return Err("no literal instance mask".to_string()),
                    },
                };
                Ok(p)
            });
            match r {
                Ok(p) => mine.push(p),
                Err(w) => {
                    if std::env::var_os("XLATE_PLAN_WHY").is_some() {
                        println!("  {hash} {:#x}: {w}  # {}", s.lane_loop.0, path.file_stem().unwrap().to_string_lossy());
                    }
                    let kind = if w.contains(" read by ") { "a register read after the walk with no role".to_string() } else { w.split(" (").next().unwrap().to_string() };
                    *why.entry(kind).or_default() += 1
                }
            }
        }
        planned += mine.len();
        if mine.len() == sites.len() {
            complete += 1;
        }
        let name = path.file_stem().unwrap().to_string_lossy().to_string();
        for p in &mine {
            let reg = |k: char, v: &[u32]| v.iter().map(|r| format!("{k}{r}")).collect::<Vec<_>>().join(",");
            let mut l = format!("{} {:x}-{:x} va=s{} origin={} dir={} extent=v{} mask={:x} closest", p.program, p.first, p.exit, p.va, reg('v', &p.origin), reg('v', &p.dir), p.extent, p.mask);
            if let Some(t) = p.tmin { l += &format!(" tmin=v{t}"); }
            if let Some(h) = p.hit { l += &format!(" hit=v{h}"); }
            if let Some(f) = p.far { l += &format!(" far=v{f}"); }
            if !p.zero.is_empty() { l += &format!(" zero={}", reg('s', &p.zero)); }
            if let Some(d) = p.kind { l += &format!(" kind=v{d}"); }
            if !p.vzero.is_empty() { l += &format!(" vzero={}", reg('v', &p.vzero)); }
            lines += &format!("{l}  # {name}\n");
        }
        if !mine.is_empty() {
            programs.push(bytes);
        }
    }
    std::fs::write(&out, format!("# Lane F walk queries (game facts), derived by plan_fixed_rule_sites\n{lines}")).unwrap();
    println!("{sites_all} sites; {planned} planned; {complete} programs with every site planned");
    for (w, n) in &why {
        println!("  refused {n:4}: {w}");
    }
    // SAFETY: set before the engine's first translation reads it, on this test's thread only.
    unsafe { std::env::set_var("VICTORY_RT_QUERY_PLANS", &out) };
    let mut v = xlate::emit::validator::Validator::load(xlate::emit::validator::Validator::default_path().as_deref()).unwrap();
    let mut bad = Vec::new();
    for b in &programs {
        match xlate::emit::translate(b) {
            Ok(mut h) => {
                if let Err(e) = v.validate(&mut h.dxil) {
                    bad.push(format!("{}: validator {}", &xlate::name_hash(b)[..16], e.lines().next().unwrap_or("")));
                }
            }
            Err(e) => bad.push(format!("{}: {e}", &xlate::name_hash(b)[..16])),
        }
    }
    println!("{} programs with plans translated: {} failed", programs.len(), bad.len());
    for b in &bad {
        println!("  {b}");
    }
}

/// Lane F: XLATE_DUMP=<container path>: its compute program's listing, written to `<path>.txt`.
#[test]
fn dump_listing() {
    let Ok(path) = std::env::var("XLATE_DUMP") else { return };
    let bytes = std::fs::read(&path).unwrap();
    let c = xlate::Container::parse(&bytes).unwrap();
    let dxil = c.part(xlate::FourCC::DXIL).or(c.part(xlate::FourCC::ACCC)).unwrap();
    let native = xlate::native_programs(dxil.data).unwrap().into_iter().find(|p| matches!(p.stage, xlate::HwStage::Cs)).unwrap();
    let text: String = xlate::gfx10::decode(&native.code).unwrap().iter().map(|i| format!("{:8x}  {}\n", i.offset, i.text(native.wave64))).collect();
    std::fs::write(format!("{path}.txt"), text).unwrap();
}

/// Lane F: XLATE_BIND=<container path>: its translation's binding (user data, root views).
#[test]
fn print_binding() {
    let Ok(path) = std::env::var("XLATE_BIND") else { return };
    let bytes = std::fs::read(&path).unwrap();
    let h = xlate::emit::translate(&bytes).unwrap();
    println!("user data {:?}\nroot srvs {:?} uavs {:?} cbvs {:?}\nindexed {:?}", h.user_data, h.root_srvs, h.root_uavs, h.root_cbvs, h.root_indexed_views);
}

/// Lane F: XLATE_NRT_DIR=<folder of containers>, with VICTORY_NATIVE_RT=1 in the environment:
/// every program with traversal sites translates and validates, and every node test in it is
/// one over title memory (so its marker nodes are answered by the ray query); counts at the end.
#[test]
fn native_rt_programs_translate_and_validate() {
    let Ok(dir) = std::env::var("XLATE_NRT_DIR") else { return };
    assert_eq!(std::env::var("VICTORY_NATIVE_RT").as_deref(), Ok("1"), "VICTORY_NATIVE_RT=1 in the environment");
    let mut v = xlate::emit::validator::Validator::load(xlate::emit::validator::Validator::default_path().as_deref()).unwrap();
    let (mut programs, mut sites_all, mut ok_programs, mut ok_sites, mut tests_memory, mut tests_other) = (0, 0, 0, 0, 0, 0);
    let mut bad = Vec::new();
    let (mut max_dwords, mut with_table) = (0u32, 0u32);
    for e in std::fs::read_dir(&dir).unwrap() {
        let path = e.unwrap().path();
        let Ok(bytes) = std::fs::read(&path) else { continue };
        let Ok(c) = xlate::Container::parse(&bytes) else { continue };
        let Some(dxil) = c.part(xlate::FourCC::DXIL).or(c.part(xlate::FourCC::ACCC)) else { continue };
        let Ok(natives) = xlate::native_programs(dxil.data) else { continue };
        let Some(native) = natives.into_iter().find(|p| matches!(p.stage, xlate::HwStage::Cs)) else { continue };
        let Ok(sites) = xlate::rtsites::find(&native.code, native.wave64) else { continue };
        if sites.is_empty() {
            continue;
        }
        programs += 1;
        sites_all += sites.len();
        let name = path.file_stem().unwrap().to_string_lossy().to_string();
        // Each node test's form, from the resource tracking the lowering uses.
        let p = xlate::ir::build(&native.code, native.wave64, native.vgprs).unwrap();
        let st = xlate::structure::structure(&p).unwrap();
        match xlate::resource::track(&p, &native.layout, native.stage, Some(&st)) {
            Ok(res) => {
                for (_, n) in &res.bvh {
                    if matches!(n, xlate::resource::BvhNodes::Memory { .. }) { tests_memory += 1 } else { tests_other += 1 }
                }
            }
            Err(e) => bad.push(format!("{name}: tracking: {e:?}")),
        }
        match xlate::emit::translate(&bytes) {
            Ok(mut h) => match v.validate(&mut h.dxil) {
                Ok(_) => {
                    ok_programs += 1;
                    ok_sites += sites.len();
                    // What gfx's engine binds (crates/gfx/src/engine.rs `parse` and the root
                    // signature): its items, its user kinds, at most 64 root dwords.
                    let text = xlate::cache::bind(&h, &h.dxil);
                    let (mut dwords, mut views, mut table) = (0u32, Vec::new(), false);
                    for l in text.lines() {
                        let w: Vec<&str> = l.split('\t').collect();
                        match w[0] {
                            "xlate" | "table_uav_write" | "threads" | "" | "stage" | "spaces" | "sampler" | "memory" => {}
                            "user_dwords" => dwords += w[1].parse::<u32>().unwrap(),
                            "user" if ["Table", "Constants", "Other(263)", "Other(257)", "Other(258)", "Other(268)", "Other(269)", "Other(270)", "Other(256)"].contains(&w[3]) => {}
                            "root_cbv" | "root_srv" | "root_uav" => {
                                table |= w[0] == "root_srv" && w[1] == "249";
                                if !views.contains(&(w[0], w[1])) {
                                    views.push((w[0], w[1]));
                                }
                            }
                            _ => bad.push(format!("{name}: gfx does not bind {l:?}")),
                        }
                    }
                    dwords += 2 * views.len() as u32;
                    max_dwords = max_dwords.max(dwords);
                    if dwords > 64 {
                        bad.push(format!("{name}: {dwords} root dwords"));
                    }
                    with_table += u32::from(table);
                }
                Err(e) => bad.push(format!("{name}: validation: {e:?}")),
            },
            Err(e) => bad.push(format!("{name}: {e:?}")),
        }
    }
    println!("{programs} programs, {sites_all} sites; translated and validated {ok_programs} programs, {ok_sites} sites");
    println!("binds: {with_table} list the registry (t249); most root dwords {max_dwords} of 64");
    println!("node tests over title memory {tests_memory}, other {tests_other}");
    for b in &bad {
        println!("  {b}");
    }
}
