//! shader-tool: offline steps of the converter.
//!   shader-tool extract        pack -> program containers under cache_dir()\shader
//!   shader-tool census <out>   the gate 0 census of those containers, as markdown

use shader::pack::{Exe, Pack, Sites};
use shader::store::{self, Store};
use std::fmt::Write as _;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let r = match args.get(1).map(|s| s.as_str()) {
        Some("extract") => extract(),
        Some("census") if args.len() == 3 => census(&args[2]),
        _ => Err("usage: shader-tool extract | census <out.md>".into()),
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
    let mut index = String::from("key\tcode\tstage\tcode_bytes\tlayout_bytes\tuses\n");
    let mut keys = std::collections::HashSet::new();
    let mut by_stage = [0usize; 8];
    for (i, (p, uses)) in list.iter().enumerate() {
        let k = p.key();
        by_stage[p.stage as usize] += 1;
        writeln!(index, "{k:016x}\t{i}\t{}\t{}\t{}\t{uses}", p.stage, p.code.len(), p.layout.len()).unwrap();
        if keys.insert(k) {
            let f = progs.join(format!("{k:016x}.prog"));
            std::fs::write(&f, p.to_bytes()).map_err(|x| format!("{}: {x}", f.display()))?;
        }
    }
    std::fs::write(out.join("index.tsv"), index).map_err(|e| e.to_string())?;
    host::log!("programs: {} code blobs, {} distinct containers written to {}", list.len(), keys.len(), progs.display());
    host::log!("by stage slot 0..6 and compute: {by_stage:?}");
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
    std::fs::write(out, shader::census::report(&progs)).map_err(|e| format!("{out}: {e}"))?;
    host::log!("census of {} programs written to {out}", progs.len());
    Ok(())
}
