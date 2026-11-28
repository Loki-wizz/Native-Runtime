//! `xlate build <shaders.rpf> --out <cache folder> [--threads N]`: the one-time offline run of the
//! conversion engine (PLAN Decision 9). Every distinct container the game can hand to pipeline
//! creation (the archive's two program files and the exe's own) is translated by its own code,
//! root layout and used-resource tables; per container `<key>.dxil` (validated and signed) and
//! `<key>.bind` (what the host binds, below), and `index.tsv` from the hashes the game asks with
//! to the key, under a first line `engine=container` with the translator's version.
//!
//! The key is the container's own digest (DXBC bytes 4..20, what gfx calls a container's digest).
//!
//! `.bind`, one item per line, fields separated by tabs (the old `HostShader` contract, top of
//! `emit\mod.rs`):
//! - `xlate <version> <source hash>`, `stage <Vs|Ps|Cs|Ms>`
//! - `spaces <user data> <root views> <samplers>`: the register spaces
//! - `user_dwords <n>`: the 32-bit root constants at b0 in the user-data space must cover n
//! - `user <dword> <root parameter> <Constants|Table|...> <dword in the parameter>`: a root
//!   constant's dword is the constant; a table's is the byte offset of its first descriptor in its
//!   heap (descriptor index * 32 for views, * 16 for samplers)
//! - `sampler <n> <filter> <address u v w> <mip bias> <anisotropy> <comparison> <border> <min lod>
//!   <max lod>`: static sampler s<n> in the sampler space
//! - `root_cbv <i>`, `root_srv <i>`, `root_uav <i> <written 0|1>`: root views b/t/u<i> in the root
//!   space, i the title's root parameter index
//! - `table_uav_write <root parameter> <dword>`: a table UAV it stores to (dword u32::MAX: any)
//! - `root_view <table parameter> <constant parameter> <constant dword> <byte offset> <shift>`: a
//!   heap descriptor chosen from root state at bind time
//! - `threads <x> <y> <z>` (compute, mesh: the DXIL's thread group)
//! - descriptors not listed are heap-indexed at the title's own index (both heaps directly
//!   indexed), each view of the kind the program reads it as (module notes of `emit`)

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

use shader::pack::{Exe, Pack, Sites};

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    // `xlate list <container.dxbc>`: the container's console code in the engine's own decoder (SP3
    // text, per hardware stage), for comparing with the store program's (`shader-tool dis`).
    if args.get(1).map(String::as_str) == Some("list") && args.len() == 3 {
        if let Err(e) = list(&args[2]) {
            eprintln!("xlate: {e}");
            std::process::exit(1);
        }
        return;
    }
    // `xlate one <container.dxbc> <out stem>`: one container as `build` translates it (wave 32,
    // the slot remap, VICTORY_PORT_CBV as set), validated: <stem>.dxil and <stem>.bind, or why not.
    if args.get(1).map(String::as_str) == Some("one") && args.len() == 4 {
        xlate::emit::set_host_max_wave(32);
        // SAFETY: set before any thread starts; the translator reads it once.
        unsafe { std::env::set_var("VICTORY_SLOT_REMAP", "1") };
        if xlate::emit::constants_raw() {
            xlate::emit::set_raw_views(xlate::emit::SLOT_STRIDES_COUNT);
        }
        let r = std::fs::read(&args[2]).map_err(|e| e.to_string()).and_then(|c| {
            let mut h = xlate::emit::translate(&c).map_err(|e| e.to_string())?;
            let mut v = xlate::emit::validator::Validator::load(xlate::emit::validator::Validator::default_path().as_deref())?;
            v.validate(&mut h.dxil).map_err(|e| format!("validator: {e}"))?;
            std::fs::write(format!("{}.dxil", args[3]), &h.dxil).map_err(|e| e.to_string())?;
            std::fs::write(format!("{}.bind", args[3]), bind(&h, &h.dxil)).map_err(|e| e.to_string())
        });
        match r {
            Ok(()) => println!("ok"),
            Err(e) => {
                println!("not converted: {e}");
                std::process::exit(2);
            }
        }
        return;
    }
    // `xlate dump <shaders.rpf> <dir>`: every container found, a digest seen before included,
    // as <dir>\<n>.dxbc, with dump.tsv (n, digest, bytes, source, name).
    if args.get(1).map(String::as_str) == Some("dump") && args.len() == 4 {
        let r = containers(&args[2], true).and_then(|list| {
            let dir = std::path::PathBuf::from(&args[3]);
            std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
            let t = char::from(9);
            let mut tsv = format!("n{t}digest{t}bytes{t}source{t}name
");
            for (n, (src, name, d)) in list.iter().enumerate() {
                std::fs::write(dir.join(format!("{n}.dxbc")), d).map_err(|e| e.to_string())?;
                let digest: String = d[4..20].iter().map(|b| format!("{b:02x}")).collect();
                tsv += &format!("{n}{t}{digest}{t}{}{t}{src}{t}{name}
", d.len());
            }
            std::fs::write(dir.join("dump.tsv"), tsv).map_err(|e| e.to_string())?;
            eprintln!("xlate dump: {} containers", list.len());
            Ok(())
        });
        if let Err(e) = r {
            eprintln!("xlate: {e}");
            std::process::exit(1);
        }
        return;
    }
    let r = match args.get(1).map(String::as_str) {
        Some("build") if args.len() >= 5 && args[3] == "--out" => {
            let num = |flag: &str, default: u32| args.iter().position(|a| a == flag).and_then(|i| args.get(i + 1)).and_then(|t| t.parse().ok()).unwrap_or(default);
            // What the translation is made for (each changes the output; all in the marker
            // line): the host's widest wave (the RTX 3080: 32), the view heap's null slot (0: no
            // limit), where raw twins of views start (0: none), and the slot-remap table (gfx's
            // game slot to host slot map; on unless --no-slot-remap).
            xlate::emit::set_host_max_wave(num("--max-wave", 32));
            xlate::emit::set_view_heap_limit(num("--view-limit", 0));
            let remap = !args.iter().any(|a| a == "--no-slot-remap");
            if remap {
                // SAFETY: set before any thread starts; the translator reads it once.
                unsafe { std::env::set_var("VICTORY_SLOT_REMAP", "1") };
            }
            // Renderer port 5 (VICTORY_PORT_CBV=1) reads constant buffers through raw twins;
            // under the slot remap those are the table's second run, so they start at its
            // entry count (SLOT_REMAP_TWIN_BYTES) and no other place will do.
            let twins = xlate::emit::SLOT_STRIDES_COUNT;
            let raw = num("--raw-views", if remap && xlate::emit::constants_raw() { twins } else { 0 });
            if remap && raw != 0 && raw != twins {
                eprintln!("xlate: with the slot remap, --raw-views is {twins} or 0");
                std::process::exit(1);
            }
            xlate::emit::set_raw_views(raw);
            build(&args[2], &args[4], num("--threads", 16) as usize)
        }
        // (lane G) `xlate meshfit <native shader cache> --out <cache folder>`: the mesh programs
        // `build` left in misses.tsv for their outputs' size, made per pixel program
        // (`xlate::meshfit`): meshpairs\<mesh>.<pixel>.{ms,ps}.{dxil,bind}, meshpairs.tsv.
        Some("meshfit") if args.len() >= 5 && args[3] == "--out" => {
            xlate::emit::set_host_max_wave(32);
            // SAFETY: set before any thread starts; the translator reads it once.
            unsafe { std::env::set_var("VICTORY_SLOT_REMAP", "1") };
            meshfit_cmd(&args[2], &args[4]).map(|_| 0)
        }
        _ => Err("usage: xlate build <shaders.rpf> --out <cache folder> [--threads N] [--max-wave N] [--view-limit N] [--raw-views N] [--no-slot-remap]".into()),
    };
    match r {
        Err(e) => {
            eprintln!("xlate: {e}");
            std::process::exit(1);
        }
        // The bar is the whole archive: any miss fails the run.
        Ok(misses) if misses > 0 => {
            eprintln!("xlate: {misses} programs not converted (misses.tsv)");
            std::process::exit(2);
        }
        Ok(_) => {}
    }
}

fn list(path: &str) -> Result<(), String> {
    let bytes = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
    // A store program (native cache programs\<key>.prog): its code in the same decoder, wave32.
    if path.ends_with(".prog") {
        let p = shader::store::Program::from_bytes(&bytes)?;
        println!("store program, stage slot {} ({} bytes), listed as wave32", p.stage, p.code.len());
        for i in xlate::gfx10::decode(&p.code).map_err(|e| e.to_string())? {
            println!("  {:6x}  {}", i.offset, i.text(false));
        }
        return Ok(());
    }
    let c = xlate::Container::parse(&bytes).map_err(|e| e.to_string())?;
    let part = c.part(xlate::FourCC::DXIL).or(c.part(xlate::FourCC::ACCC)).ok_or("no DXIL part")?;
    for p in xlate::native_programs(part.data).map_err(|e| e.to_string())? {
        println!("stage {:?} wave64 {} vgprs {} ({} bytes)", p.stage, p.wave64, p.vgprs, p.code.len());
        for i in xlate::gfx10::decode(&p.code).map_err(|e| e.to_string())? {
            println!("  {:6x}  {}", i.offset, i.text(p.wave64));
        }
    }
    Ok(())
}

/// Every distinct container: (where it came from, its name where the archive gives one, its bytes).
/// `all`: every one found, a digest seen before included (`xlate dump`).
fn containers(rpf: &str, all: bool) -> Result<Vec<(String, String, Vec<u8>)>, String> {
    let sites = Sites::load(&host::paths::sites_dir().join("shader.pack.txt"))?;
    let exe_path = host::paths::exe();
    let exe = Exe::load(&exe_path)?;
    let mut pack = Pack::open(std::path::Path::new(rpf), &exe, &sites)?;
    let wrap = shader::container::Wrap::from_sites(&sites)?;
    let sgd = sites.get("sgd_magic")? as u32;
    let mut out = Vec::new();
    let mut seen = std::collections::HashSet::new();
    for (i, e) in pack.entries.clone().iter().enumerate() {
        let data = pack.read(e)?;
        if data.get(..4).map(|m| u32::from_le_bytes(m.try_into().unwrap())) != Some(sgd) {
            continue;
        }
        for (o, d) in shader::container::scan(&data, &wrap) {
            if seen.insert(d[4..20].to_vec()) || all {
                out.push((format!("{rpf}@entry{i}+{o:#x}"), shader::container::name_before(&data, o).unwrap_or_default(), d));
            }
        }
    }
    // The exe's own and the title's libraries' (XboxBvhBuilder.dll's structure builders, which
    // the game dispatches: 34 of the programs the old layer's run bound came from there).
    let mut files = vec![exe_path.clone()];
    if let Some(dir) = exe_path.parent() {
        let mut dlls: Vec<_> = std::fs::read_dir(dir)
            .map_err(|e| format!("{}: {e}", dir.display()))?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().is_some_and(|x| x.eq_ignore_ascii_case("dll")))
            .collect();
        dlls.sort();
        files.extend(dlls);
    }
    for path in files {
        let raw = std::fs::read(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        let file = if path == exe_path { "exe".to_string() } else { path.file_name().unwrap_or_default().to_string_lossy().into_owned() };
        for (o, d) in shader::container::scan_raw(&raw) {
            if seen.insert(d[4..20].to_vec()) || all {
                out.push((format!("{file}+{o:#x}"), String::new(), d));
            }
        }
    }
    Ok(out)
}

fn bind(h: &xlate::emit::HostShader, dxil: &[u8]) -> String {
    use xlate::emit::{ROOT_CBV_SPACE, SAMPLER_SPACE, USER_DATA_SPACE};
    let t = char::from(9);
    let line = |f: Vec<String>| f.join(&t.to_string()) + "\n";
    let mut s = line(vec!["xlate".into(), xlate::TRANSLATOR_VERSION.to_string(), env!("VICTORY_SHADER_SOURCE_HASH").into()]);
    s += &line(vec!["stage".into(), format!("{:?}", h.stage)]);
    s += &line(vec!["spaces".into(), USER_DATA_SPACE.to_string(), ROOT_CBV_SPACE.to_string(), SAMPLER_SPACE.to_string()]);
    s += &line(vec!["user_dwords".into(), h.user_data_dwords().to_string()]);
    for u in &h.user_data {
        s += &line(vec!["user".into(), u.index.to_string(), u.slot.to_string(), format!("{:?}", u.root), u.dword.to_string()]);
    }
    for (n, x) in h.static_samplers.iter().enumerate() {
        s += &line(vec!["sampler".into(), n.to_string(), x.filter.to_string(), x.address[0].to_string(), x.address[1].to_string(), x.address[2].to_string(), x.mip_lod_bias.to_string(), x.max_anisotropy.to_string(), x.comparison.to_string(), x.border.to_string(), x.min_lod.to_string(), x.max_lod.to_string()]);
    }
    for i in &h.root_cbvs {
        s += &line(vec!["root_cbv".into(), i.to_string()]);
    }
    for i in &h.root_srvs {
        s += &line(vec!["root_srv".into(), i.to_string()]);
    }
    for i in &h.root_uavs {
        s += &line(vec!["root_uav".into(), i.to_string(), (h.written_root_uavs.contains(i) as u8).to_string()]);
    }
    for (p, d) in &h.written_table_uavs {
        s += &line(vec!["table_uav_write".into(), p.to_string(), d.to_string()]);
    }
    for v in &h.root_indexed_views {
        s += &line(vec!["root_view".into(), v.table_slot.to_string(), v.constant_slot.to_string(), v.constant_dword.to_string(), v.byte_offset.to_string(), v.shift.to_string()]);
    }
    if let Some([x, y, z]) = shader::container::chunk(dxil, b"PSV0").and_then(shader::sig::psv_numthreads).filter(|_| matches!(h.stage, xlate::HwStage::Cs | xlate::HwStage::Ms)) {
        s += &line(vec!["threads".into(), x.to_string(), y.to_string(), z.to_string()]);
    }
    s
}

/// The stage column the bar counts (scratch\port\shaderbar.ps1: the native census numbers;
/// geometry 3).
fn stage_number(kind: &str) -> &'static str {
    match kind {
        "ps" => "0",
        "vs" => "1",
        "ms" => "2",
        "gs" => "3",
        "cs" => "7",
        _ => "-",
    }
}

/// Returns the number of programs not converted (misses.tsv).
fn build(rpf: &str, out: &str, threads: usize) -> Result<usize, String> {
    let t0 = std::time::Instant::now();
    let out = std::path::PathBuf::from(out);
    let dxil_dir = out.join("dxil");
    std::fs::create_dir_all(&dxil_dir).map_err(|e| e.to_string())?;
    let list = containers(rpf, false)?;
    eprintln!("xlate: {} distinct containers ({:.0} s)", list.len(), t0.elapsed().as_secs_f64());
    let next = AtomicUsize::new(0);
    // (index row, stage, Ok or the reason)
    let rows: Mutex<Vec<(usize, String, String, Result<(), String>)>> = Mutex::new(Vec::new());
    let rects: Mutex<Vec<(String, String)>> = Mutex::new(Vec::new());
    // (pixel key, the quad-mask form's result)
    let quads: Mutex<Vec<(String, Result<(), String>)>> = Mutex::new(Vec::new());
    std::fs::create_dir_all(out.join("rectgs")).map_err(|e| e.to_string())?;
    std::thread::scope(|sc| {
        for _ in 0..threads {
            sc.spawn(|| {
                let mut v = xlate::emit::validator::Validator::load(xlate::emit::validator::Validator::default_path().as_deref());
                loop {
                    let k = next.fetch_add(1, Ordering::Relaxed);
                    let Some((src, _, c)) = list.get(k) else { break };
                    let key = hex(&c[4..20]);
                    let kind = shader::container::kind(c).map_or("?".to_string(), |x| x.0.to_string());
                    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| xlate::emit::translate(c)));
                    let res = match r {
                        Err(_) => Err("translator panic".to_string()),
                        Ok(Err(e)) => Err(e.to_string()),
                        Ok(Ok(mut h)) => match v.as_mut().map_err(|e| e.clone()).and_then(|v| v.validate(&mut h.dxil)) {
                            Err(e) => Err(format!("validator: {}", e.lines().next().unwrap_or(""))),
                            Ok(()) => std::fs::write(dxil_dir.join(format!("{key}.dxil")), &h.dxil)
                                .and_then(|_| std::fs::write(dxil_dir.join(format!("{key}.bind")), bind(&h, &h.dxil)))
                                .map_err(|e| e.to_string())
                                .map(|()| {
                                    // Rectangle lists: the old crate's geometry program for this
                                    // vertex program (emit::rect: the corner that shares x with
                                    // one vertex and y with the other, flat values the first's),
                                    // in gfx's rectgs.tsv form (vertex key, geometry key).
                                    if matches!(h.stage, xlate::HwStage::Vs) {
                                        let gs = xlate::emit::rect_list_gs(&h.dxil, None).map_err(|e| e.to_string()).and_then(|mut g| {
                                            v.as_mut().map_err(|e| e.clone()).and_then(|v| v.validate(&mut g))?;
                                            Ok(g)
                                        });
                                        match gs {
                                            Ok(g) => {
                                                let gk = hex(&g[4..20]);
                                                let _ = std::fs::write(out.join("rectgs").join(format!("{gk}.dxil")), &g);
                                                rects.lock().unwrap().push((key.clone(), gk));
                                            }
                                            Err(e) => rects.lock().unwrap().push((key.clone(), format!("-{}{e}", char::from(9)))),
                                        }
                                    }
                                }),
                        },
                    };
                    // A pixel program's quad-mask form (`xlate::emit::quad_mask`, the title's
                    // screen-door fade): <key>.qm.dxil and .qm.bind, for draws whose mask is
                    // not all ones; the plain form keeps early depth testing for the rest.
                    if res.is_ok() && kind == "ps" {
                        let q = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| xlate::emit::with_quad_mask(|| xlate::emit::translate(c))));
                        let q = match q {
                            Err(_) => Err("translator panic".to_string()),
                            Ok(Err(e)) => Err(e.to_string()),
                            Ok(Ok(mut h)) => match v.as_mut().map_err(|e| e.clone()).and_then(|v| v.validate(&mut h.dxil)) {
                                Err(e) => Err(format!("validator: {}", e.lines().next().unwrap_or(""))),
                                Ok(()) => std::fs::write(dxil_dir.join(format!("{key}.qm.dxil")), &h.dxil)
                                    .and_then(|_| std::fs::write(dxil_dir.join(format!("{key}.qm.bind")), bind(&h, &h.dxil)))
                                    .map_err(|e| e.to_string()),
                            },
                        };
                        if q.is_err() {
                            for ext in ["qm.dxil", "qm.bind"] {
                                let _ = std::fs::remove_file(dxil_dir.join(format!("{key}.{ext}")));
                            }
                        }
                        quads.lock().unwrap().push((key.clone(), q));
                    }
                    if res.is_err() {
                        for ext in ["dxil", "bind"] {
                            let _ = std::fs::remove_file(dxil_dir.join(format!("{key}.{ext}")));
                        }
                    }
                    let _ = src;
                    rows.lock().unwrap().push((k, kind, key, res));
                }
            });
        }
    });
    let mut rows = rows.into_inner().unwrap();
    rows.sort_by_key(|r| r.0);
    let t = char::from(9);
    let mut rects = rects.into_inner().unwrap();
    rects.sort();
    let made = rects.iter().filter(|r| !r.1.starts_with('-')).count();
    std::fs::write(out.join("rectgs.tsv"), rects.iter().map(|(v, g)| format!("{v}{t}{g}\n")).collect::<String>()).map_err(|e| e.to_string())?;
    let [wave, limit, raw, rdna] = xlate::emit::host_settings();
    let marker = format!("engine=container{t}xlate={}{t}source={}{t}max_wave={wave}{t}view_limit={limit}{t}raw_views={raw}{t}rdna={rdna}{t}slot_remap={}{t}port_cbv={}", xlate::TRANSLATOR_VERSION, env!("VICTORY_SHADER_SOURCE_HASH"), xlate::emit::slot_remap() as u8, xlate::emit::constants_raw() as u8);
    let mut index = format!("{marker}\n");
    index += &format!("key{t}layout_hash{t}stage{t}kind{t}name{t}source{t}result\n");
    let mut misses = format!("key{t}stage{t}name{t}reason\n");
    let mut missed = 0;
    let mut by_kind: std::collections::BTreeMap<String, [usize; 2]> = Default::default();
    // (lane G) mesh programs over D3D12's 32 KiB, made per pixel program (meshpairs.tsv): out of
    // the misses only when every pair the game's store gives them is made
    let mut by_lh: std::collections::HashMap<String, Vec<(String, Vec<u8>)>> = Default::default();
    for (_, _, c) in &list {
        if let Some(h) = shader::container::hash(c) {
            by_lh.entry(hex(&h)).or_default().push((hex(&c[4..20]), c.clone()));
        }
    }
    let over: std::collections::BTreeMap<String, (String, Vec<u8>, String)> = rows
        .iter()
        .filter(|(_, kind, _, res)| kind == "ms" && res.as_ref().is_err_and(|w| w.contains("greater than 32768")))
        .map(|(k, _, key, _)| {
            let c = &list[*k].2;
            (key.clone(), (list[*k].1.clone(), c.clone(), shader::container::hash(c).map_or(String::new(), |h| hex(&h))))
        })
        .collect();
    let (covered, pair_report) = match mesh_pairs(&host::paths::cache_dir().join("shader"), &out, &over, &by_lh) {
        Ok(r) => r,
        Err(e) => (Default::default(), format!("mesh pairs not made: {e}\n")),
    };
    let mut reasons: std::collections::BTreeMap<String, (usize, String)> = Default::default();
    for (k, kind, key, res) in &rows {
        let (src, name, c) = &list[*k];
        let lh = shader::container::hash(c).map_or("-".to_string(), |h| hex(&h));
        let e = by_kind.entry(kind.clone()).or_default();
        e[0] += 1;
        let result = match res {
            Ok(()) => {
                e[1] += 1;
                "ok".to_string()
            }
            Err(_) if covered.contains_key(key) => {
                e[1] += 1;
                if covered[key] == 0 { "packed".to_string() } else { format!("pairs {}", covered[key]) }
            }
            Err(why) => {
                let r = reasons.entry(format!("{kind}: {why}")).or_insert((0, format!("{key} {name} {src}")));
                r.0 += 1;
                let why = why.replace(['\t', '\n'], " ");
                misses += &format!("{key}{t}{kind}{t}{name}{t}{why}\n");
                missed += 1;
                why
            }
        };
        index += &format!("{key}{t}{lh}{t}{}{t}{kind}{t}{name}{t}{src}{t}{result}\n", stage_number(kind));
    }
    std::fs::write(out.join("index.tsv"), index).map_err(|e| e.to_string())?;
    std::fs::write(out.join("misses.tsv"), &misses).map_err(|e| e.to_string())?;
    let mut quads = quads.into_inner().unwrap();
    quads.sort_by(|a, b| a.0.cmp(&b.0));
    let quad_made = quads.iter().filter(|q| q.1.is_ok()).count();
    let mut quad_why: std::collections::BTreeMap<String, usize> = Default::default();
    let mut qtsv = format!("key{t}result\n");
    for (key, q) in &quads {
        let r = match q {
            Ok(()) => "ok".to_string(),
            Err(why) => {
                *quad_why.entry(why.clone()).or_default() += 1;
                why.replace(['\t', '\n'], " ")
            }
        };
        qtsv += &format!("{key}{t}{r}\n");
    }
    std::fs::write(out.join("quadmask.tsv"), qtsv).map_err(|e| e.to_string())?;
    let mut report = format!("xlate build: {} containers in {:.0} s on {threads} threads\n{marker}\n", rows.len(), t0.elapsed().as_secs_f64());
    for (k, [n, ok]) in &by_kind {
        report += &format!("  {k}: {ok} of {n}\n");
    }
    report += &format!("rect geometry programs: {made} of {} vertex programs\n", rects.len());
    report += &pair_report;
    report += &format!("quad-mask forms of pixel programs (quadmask.tsv): {quad_made} of {}\n", quads.len());
    for (why, n) in &quad_why {
        report += &format!("  {n:6}  {why}\n");
    }
    report += "not converted:\n";
    for (why, (n, eg)) in &reasons {
        report += &format!("  {n:6}  {why}  (e.g. {eg})\n");
    }
    std::fs::write(out.join("report.txt"), &report).map_err(|e| e.to_string())?;
    print!("{report}");
    print!("misses ({missed}):\n{}", misses.lines().skip(1).map(|l| format!("  {l}\n")).collect::<String>());
    Ok(missed)
}

/// (lane G) `xlate meshfit`: the pair step alone, on a cache `build` made, the containers taken
/// from the native cache (one per layout hash: a diagnostic, `build` is the bar).
fn meshfit_cmd(cache: &str, out: &str) -> Result<(), String> {
    let out = std::path::PathBuf::from(out);
    let cache = std::path::Path::new(cache);
    let t = char::from(9);
    let misses = std::fs::read_to_string(out.join("misses.tsv")).map_err(|e| e.to_string())?;
    let keys: std::collections::BTreeSet<String> = misses
        .lines()
        .skip(1)
        .filter_map(|l| {
            let f: Vec<&str> = l.split(t).collect();
            (f.get(1) == Some(&"ms") && f.get(3).is_some_and(|w| w.contains("greater than 32768"))).then(|| f[0].to_string())
        })
        .collect();
    let index = std::fs::read_to_string(out.join("index.tsv")).map_err(|e| e.to_string())?;
    let mut names = std::collections::HashMap::new();
    let mut hashes = std::collections::BTreeSet::new();
    for l in index.lines().skip(2) {
        let f: Vec<&str> = l.split(t).collect();
        if f.len() > 4 {
            names.insert(f[0].to_string(), f[4].to_string());
            hashes.insert(f[1].to_string());
        }
    }
    let by_lh = xlate::meshfit::cache_containers(cache, &hashes);
    let mut over = std::collections::BTreeMap::new();
    for (lh, cs) in &by_lh {
        for (k, c) in cs {
            if keys.contains(k) {
                over.insert(k.clone(), (names.get(k).cloned().unwrap_or_default(), c.clone(), lh.clone()));
            }
        }
    }
    std::fs::create_dir_all(out.join("dxil")).map_err(|e| e.to_string())?;
    let (covered, report) = mesh_pairs(cache, &out, &over, &by_lh)?;
    print!("{report}");
    println!("covered: {} of {}", covered.len(), keys.len());
    Ok(())
}

/// (lane G) The mesh programs `over` (key -> name, container, layout hash) made per pixel
/// program the store's graphics records draw them with (`xlate::meshfit`), for every container
/// of that pixel program's layout hash (`by_lh`): `out\meshpairs\<mesh>.<pixel>.{ms,ps}.{dxil,bind}`
/// (`ps` only where the pixel program is cut too; pixel `none` for a record with no pixel
/// program) and `out\meshpairs.tsv`. A mesh program no record names takes the packed form as
/// its own `dxil\<key>`. Returns the mesh programs fully made (pair count; 0: packed) and the
/// report's lines.
fn mesh_pairs(
    cache: &std::path::Path,
    out: &std::path::Path,
    over: &std::collections::BTreeMap<String, (String, Vec<u8>, String)>,
    by_lh: &std::collections::HashMap<String, Vec<(String, Vec<u8>)>>,
) -> Result<(std::collections::BTreeMap<String, usize>, String), String> {
    use xlate::meshfit::{Fit, Form, fit, fit_alone, packed, records};
    let t = char::from(9);
    let sites = Sites::load(&host::paths::sites_dir().join("shader.pack.txt"))?;
    let rec = records(cache, sites.get("store_magic")? as u32)?;
    let dir = out.join("meshpairs");
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    let mut v = xlate::emit::validator::Validator::load(xlate::emit::validator::Validator::default_path().as_deref())?;
    let mut tsv = format!("mesh{t}pixel{t}form{t}bytes{t}fitted\n");
    let mut table = String::new();
    let mut forms: std::collections::BTreeMap<String, usize> = Default::default();
    let mut covered = std::collections::BTreeMap::new();
    for (mk, (name, ms, mh)) in over {
        let mut row: std::collections::BTreeMap<String, usize> = Default::default();
        let (mut made, mut tried) = (0, 0);
        let write = |pk: &str, r: Result<Fit, String>, v: &mut xlate::emit::validator::Validator, tsv: &mut String| -> String {
            let r = r.and_then(|mut f| {
                if f.form == Form::Pack {
                    return Err(format!("needs the packed form with its pixel program ({} bytes cut)", f.fitted));
                }
                for (h, s) in [(&mut f.ms, "ms"), (&mut f.ps, "ps")] {
                    if let Some(h) = h {
                        v.validate(&mut h.dxil).map_err(|e| format!("{s} validator: {}", e.lines().next().unwrap_or("")))?;
                        std::fs::write(dir.join(format!("{mk}.{pk}.{s}.dxil")), &h.dxil).map_err(|e| e.to_string())?;
                        std::fs::write(dir.join(format!("{mk}.{pk}.{s}.bind")), bind(h, &h.dxil)).map_err(|e| e.to_string())?;
                    }
                }
                Ok(f)
            });
            match r {
                Ok(f) => {
                    *tsv += &format!("{mk}{t}{pk}{t}{:?}{t}{}{t}{}\n", f.form, f.bytes, f.fitted);
                    format!("{:?}", f.form)
                }
                Err(e) => {
                    *tsv += &format!("{mk}{t}{pk}{t}error{t}{}{t}-\n", e.replace([t, '\n'], " "));
                    "error".to_string()
                }
            }
        };
        for (_, ph) in rec.pairs.iter().filter(|(m, _)| m == mh) {
            match by_lh.get(ph) {
                Some(cs) => {
                    for (pk, ps) in cs {
                        tried += 1;
                        let form = write(pk, fit(ms, ps), &mut v, &mut tsv);
                        made += usize::from(form != "error");
                        *row.entry(form).or_default() += 1;
                    }
                }
                None => {
                    tried += 1;
                    *row.entry("pixel container missing".into()).or_default() += 1;
                }
            }
        }
        if rec.alone.contains(mh) {
            tried += 1;
            let form = write("none", fit_alone(ms), &mut v, &mut tsv);
            made += usize::from(form != "error");
            *row.entry(format!("{form} (no pixel program)")).or_default() += 1;
        }
        let unjoined = rec.unjoined.get(mh).copied().unwrap_or(0);
        if unjoined > 0 {
            *row.entry("records whose pixel program is not indexed".into()).or_default() += unjoined;
        }
        if tried == 0 && unjoined == 0 {
            // no graphics record names it: the packed form alone, as its own conversion
            let r = packed(ms).and_then(|(b, mut h)| {
                if b > xlate::meshfit::LIMIT {
                    return Err(format!("packed: {b} bytes"));
                }
                v.validate(&mut h.dxil).map_err(|e| format!("packed validator: {}", e.lines().next().unwrap_or("")))?;
                std::fs::write(out.join("dxil").join(format!("{mk}.dxil")), &h.dxil).map_err(|e| e.to_string())?;
                std::fs::write(out.join("dxil").join(format!("{mk}.bind")), bind(&h, &h.dxil)).map_err(|e| e.to_string())?;
                Ok(b)
            });
            let form = match &r {
                Ok(b) => {
                    tsv += &format!("{mk}{t}-{t}Packed{t}-{t}{b}\n");
                    covered.insert(mk.clone(), 0);
                    "Packed (no record)".to_string()
                }
                Err(e) => {
                    tsv += &format!("{mk}{t}-{t}error{t}{}{t}-\n", e.replace([t, '\n'], " "));
                    "no record, not packed".to_string()
                }
            };
            *row.entry(form).or_default() += 1;
        } else if made == tried && unjoined == 0 {
            covered.insert(mk.clone(), made);
        }
        for (k, n) in &row {
            *forms.entry(k.clone()).or_default() += n;
        }
        table += &format!("  {mk} {name}: {row:?}\n");
    }
    std::fs::write(out.join("meshpairs.tsv"), &tsv).map_err(|e| e.to_string())?;
    let report = format!(
        "mesh programs over 32 KiB: {}, made for every record of the store's that draws them (or packed, no record): {}; by form {forms:?}; records with a mesh program not indexed: {}\n{table}",
        over.len(),
        covered.len(),
        rec.unknown_mesh
    );
    Ok((covered, report))
}
