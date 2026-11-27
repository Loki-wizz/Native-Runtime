//! shader-tool: offline steps of the converter.
//!   shader-tool extract        pack -> program containers under cache_dir()\shader
//!   shader-tool census <out>   the gate 0 census of those containers: markdown, and a .tsv beside it
//!   shader-tool lift <out>     lift every container, compile with DXC on all threads, report
//!   shader-tool dis <key>      one container: stage, instructions (offset, words, name), layout bytes

use shader::pack::{Exe, Pack, Sites};
use shader::store::{self, Store};
use std::fmt::Write as _;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let r = match args.get(1).map(|s| s.as_str()) {
        Some("extract") => extract(),
        Some("census") if args.len() == 3 => census(&args[2]),
        Some("dis") if args.len() == 3 => dis(&args[2]),
        Some("lift") if args.len() == 3 => lift(&args[2]),
        _ => Err("usage: shader-tool extract | census <out.md> | dis <key> | lift <out.md>".into()),
    };
    if let Err(e) = r {
        host::log!("shader-tool: {e}");
        std::process::exit(1);
    }
}

fn extract() -> Result<(), String> {
    let game = host::paths::game_dir();
    let sites = Sites::load(&host::paths::sites_dir().join("shader.pack.txt"))?;
    let exe = Exe::load(&game.join("game_scarlett_master.exe"))?;
    let mut pack = Pack::open(&game.join("shaders.rpf"), &exe, &sites)?;
    host::log!("shaders.rpf: {} entries", pack.entries.len());
    let out = host::paths::cache_dir().join("shader");
    let progs = shader::programs_dir();
    std::fs::create_dir_all(&progs).map_err(|e| e.to_string())?;
    let mut stored = None;
    for (i, e) in pack.entries.clone().iter().enumerate() {
        host::log!("  entry {i}: offset {:#x} stored {} size {} chunks {} name {:x?}", e.offset, e.stored, e.size, e.chunks.len(), e.name);
        let data = pack.read(e)?;
        let file = out.join(format!("entry{i}.bin"));
        std::fs::write(&file, &data).map_err(|x| format!("{}: {x}", file.display()))?;
        if data.get(..4).map(|m| u32::from_le_bytes(m.try_into().unwrap()) as u64) == Some(sites.get("store_magic")?) {
            stored = Some(data);
        }
    }
    let data = stored.ok_or("no entry is the program store")?;
    let s = Store::parse(&data, sites.get("store_magic")? as u32)?;
    host::log!("store: {} graphics records, {} compute records, {} blobs, {} code blobs", s.graphics.len(), s.compute.len(), s.blob_count(), s.code_count());
    let list = store::programs(&s)?;
    let mut index = String::from("key\tcode\tstage\tcode_bytes\tlayout_bytes\tuses\tlayout_hash\trecords\n");
    let mut keys = std::collections::HashSet::new();
    let mut by_stage = [0usize; 8];
    let mut no_hash = 0;
    for (i, (p, records)) in list.iter().enumerate() {
        let k = p.key();
        by_stage[p.stage as usize] += 1;
        // The game's record hashes (the u64 each record starts with) and the layout's hash.
        let lh = store::layout_hash(&p.layout).map(|h| h.iter().map(|b| format!("{b:02x}")).collect::<String>()).unwrap_or_else(|| {
            no_hash += 1;
            "-".into()
        });
        let recs: Vec<String> = records.iter().map(|r| format!("{r:016x}")).collect();
        writeln!(index, "{k:016x}\t{i}\t{}\t{}\t{}\t{}\t{lh}\t{}", p.stage, p.code.len(), p.layout.len(), records.len(), recs.join(",")).unwrap();
        if keys.insert(k) {
            let f = progs.join(format!("{k:016x}.prog"));
            std::fs::write(&f, p.to_bytes()).map_err(|x| format!("{}: {x}", f.display()))?;
        }
    }
    std::fs::write(out.join("index.tsv"), index).map_err(|e| e.to_string())?;
    host::log!("programs: {} code blobs, {} distinct containers written to {}", list.len(), keys.len(), progs.display());
    host::log!("by stage slot 0..6 and compute: {by_stage:?}");
    host::log!("layouts without a 0x43 hash record: {no_hash}");
    Ok(())
}

/// Every container in the programs folder, with its key (the file name).
fn load_programs() -> Result<Vec<(String, store::Program)>, String> {
    let mut v = Vec::new();
    for e in std::fs::read_dir(shader::programs_dir()).map_err(|e| e.to_string())? {
        let p = e.map_err(|e| e.to_string())?.path();
        if p.extension().is_some_and(|x| x == "prog") {
            let b = std::fs::read(&p).map_err(|e| e.to_string())?;
            v.push((p.file_stem().unwrap().to_string_lossy().into_owned(), store::Program::from_bytes(&b)?));
        }
    }
    v.sort_by(|a, b| a.0.cmp(&b.0));
    Ok(v)
}

fn census(out: &str) -> Result<(), String> {
    let progs = load_programs()?;
    let (md, tsv) = shader::census::report(&progs);
    std::fs::write(out, md).map_err(|e| format!("{out}: {e}"))?;
    let t = std::path::Path::new(out).with_extension("tsv");
    std::fs::write(&t, tsv).map_err(|e| format!("{}: {e}", t.display()))?;
    host::log!("census of {} programs written to {out} and {}", progs.len(), t.display());
    Ok(())
}

fn dis(key: &str) -> Result<(), String> {
    let b = std::fs::read(shader::programs_dir().join(format!("{key}.prog"))).map_err(|e| e.to_string())?;
    let p = store::Program::from_bytes(&b)?;
    println!("stage {} ({}), code {} bytes, layout {} bytes", p.stage, shader::census::STAGES[p.stage as usize], p.code.len(), p.layout.len());
    let code = shader::isa::decode(&p.code).map_err(|e| format!("{e:?}"))?;
    let mu = shader::mask::classify(&code);
    for i in &code {
        let w: Vec<String> = i.w.iter().map(|w| format!("{w:08x}")).collect();
        let flag = if mu.data_at.contains(&i.off) {
            "   <- (iii) mask as data".to_string()
        } else if mu.maybe_at.contains(&i.off) {
            // A mask on some paths only: show which writes reach each scalar source.
            let r: Vec<String> = shader::mask::scalar_sources(i)
                .iter()
                .map(|&r| {
                    let at: Vec<String> = shader::mask::reaching_writes(&code, i.off, r).iter().map(|&o| if o == u32::MAX { "input".into() } else { format!("{o:x}") }).collect();
                    format!("s{r} from {}", at.join(","))
                })
                .collect();
            format!("   <- (iii?) mask on some paths; {}", r.join("; "))
        } else {
            String::new()
        };
        println!("{:6x}  {:<36} {}{flag}", i.off, w.join(" "), shader::census::form(i));
    }
    for (k, part) in std::iter::once(&p.layout).chain(p.extra.iter()).enumerate() {
        println!("{} ({} bytes):", if k == 0 { "layout".to_string() } else { format!("extra {k}") }, part.len());
        for (o, c) in part.chunks(16).enumerate() {
            println!("  {:4x}  {}", o * 16, c.iter().map(|x| format!("{x:02x}")).collect::<Vec<_>>().join(" "));
        }
    }
    Ok(())
}

fn lift(out: &str) -> Result<(), String> {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Mutex;
    let progs = load_programs()?;
    let dir = host::paths::cache_dir().join("shader");
    for d in ["hlsl", "dxil"] {
        std::fs::create_dir_all(dir.join(d)).map_err(|e| e.to_string())?;
    }
    let next = AtomicUsize::new(0);
    let results: Mutex<Vec<(usize, Result<(), String>)>> = Mutex::new(Vec::new());
    let used: Mutex<std::collections::BTreeMap<&'static str, usize>> = Mutex::new(Default::default());
    let voids = AtomicUsize::new(0);
    let threads = std::thread::available_parallelism().map_or(8, |n| n.get());
    std::thread::scope(|sc| {
        for _ in 0..threads {
            sc.spawn(|| {
                let dxc = shader::dxc::Dxc::new();
                loop {
                    let k = next.fetch_add(1, Ordering::Relaxed);
                    let Some((key, p)) = progs.get(k) else { break };
                    let r = shader::lift::lift(key, p).and_then(|l| {
                        for o in &l.ops {
                            *used.lock().unwrap().entry(o).or_default() += 1;
                        }
                        if l.void {
                            voids.fetch_add(1, Ordering::Relaxed);
                        }
                        std::fs::write(dir.join("hlsl").join(format!("{key}.hlsl")), &l.hlsl).map_err(|e| e.to_string())?;
                        let d = dxc.as_ref().map_err(|e| e.clone())?;
                        let obj = d.compile(&l.hlsl, l.profile, shader::lift::DXC_ARGS).map_err(|e| format!("DXC: {}", e.lines().next().unwrap_or("")))?;
                        std::fs::write(dir.join("dxil").join(format!("{key}.dxil")), obj).map_err(|e| e.to_string())
                    });
                    results.lock().unwrap().push((k, r));
                }
            });
        }
    });
    let mut results = results.into_inner().unwrap();
    results.sort_by_key(|r| r.0);
    let mut reasons: std::collections::BTreeMap<String, Vec<&str>> = Default::default();
    let mut lifted = 0;
    for (k, r) in &results {
        match r {
            Ok(()) => lifted += 1,
            Err(e) => {
                // Group by reason with register numbers and names kept: they are the work sheet.
                let g = if e.starts_with("reads input register") { "reads input register (inputs need the pipeline's input registers)".to_string() } else { e.clone() };
                reasons.entry(g).or_default().push(&progs[*k].0);
            }
        }
    }
    let refused = results.len() - lifted;
    let mut o = format!("# Lifter, slice 1 (lane D)

Made by `shader-tool lift`. Regenerate, do not edit.

- programs: {}
- lifted, compiled and validated by DXC: {lifted}
- refused: {refused}
- semantically checked (WARP or processor against the console program): 0 (no check exists yet)
- DXC: {} with {}
", results.len(), "1.9.2602.17 (PIX 2611.19 Agility SDK)", shader::lift::DXC_ARGS.join(" "));
    o.push_str(&format!("
## What the lifted programs use

Pixel programs with no colour output (null export only, emitted as `void main`): {}. Instructions, by lifted programs using them; an emitter not listed here is not exercised by any lifted program yet.

| instruction | programs |
|---|---|
", voids.load(Ordering::Relaxed)));
    for (n, c) in used.into_inner().unwrap() {
        o.push_str(&format!("| {n} | {c} |
"));
    }
    o.push_str("
## Refusals by reason (first reason met in each program)

| reason | programs | e.g. |
|---|---|---|
");
    let mut rv: Vec<_> = reasons.into_iter().collect();
    rv.sort_by(|a, b| b.1.len().cmp(&a.1.len()));
    for (why, ks) in rv {
        o.push_str(&format!("| {} | {} | {} |
", why.replace('|', "/"), ks.len(), ks.iter().take(2).copied().collect::<Vec<_>>().join(" ")));
    }
    std::fs::write(out, o).map_err(|e| e.to_string())?;
    host::log!("lift: {lifted} lifted and compiled, {refused} refused, report {out}");
    Ok(())
}
