//! `shader-tool show <engine key, program key or name> [out file]`: one program as something to
//! read and change.
//!
//! From the engine's cache (xlate, Decision 9: `run\native-cache-x\shader`, or
//! `VICTORY_ENGINE_CACHE`; its index names each program and its container): the program's name,
//! stage, engine key (the container digest, which is also the override key), source and the
//! engine's result; its parameters from lane X's tables (all-params.tsv, `VICTORY_ANSWERS`); the
//! engine's DXIL as DXC lists it and its binding record (.bind); and the lifter's HLSL where the
//! program lifts (the readable starting point for `mods\shaders\<engine key>.hlsl`). A name
//! matches exactly, else as a part of names (a list when more than one program matches).

use std::fmt::Write as _;
use std::path::PathBuf;

fn answers_dir() -> PathBuf {
    std::env::var_os("VICTORY_ANSWERS").map(PathBuf::from).unwrap_or_else(|| host::paths::sites_dir().parent().map(|p| p.join(r"exe\answers")).unwrap_or_default())
}

/// The engine's cache folder.
pub fn engine_dir() -> PathBuf {
    std::env::var_os("VICTORY_ENGINE_CACHE").map(PathBuf::from).unwrap_or_else(|| host::paths::cache_dir().with_file_name("native-cache-x").join("shader"))
}

/// One program in the engine's index.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Entry {
    /// The container digest: the engine's key and the override key.
    pub key: String,
    /// The container's layout hash (lane X's tables name the container by it).
    pub layout: String,
    pub stage: String,
    pub kind: String,
    pub name: String,
    pub source: String,
    pub result: String,
}

/// The engine's index (its first line describes the engine, its second names the columns).
pub fn index() -> Vec<Entry> {
    let Ok(t) = std::fs::read_to_string(engine_dir().join("index.tsv")) else { return Vec::new() };
    parse_index(&t)
}

fn parse_index(t: &str) -> Vec<Entry> {
    let mut v: Vec<Entry> = t
        .lines()
        .filter_map(|l| {
            let f: Vec<&str> = l.split('\t').collect();
            (f.len() >= 7 && f[0].len() == 32 && f[0].chars().all(|c| c.is_ascii_hexdigit())).then(|| Entry { key: f[0].into(), layout: f[1].into(), stage: f[2].into(), kind: f[3].into(), name: f[4].into(), source: f[5].into(), result: f[6].into() })
        })
        .collect();
    v.dedup_by(|a, b| a.key == b.key);
    v
}

/// lane X's program keys (16 digits) by container layout hash.
fn program_keys(layout: &str) -> Vec<String> {
    let Ok(t) = std::fs::read_to_string(answers_dir().join("all-entry.tsv")) else { return Vec::new() };
    t.lines().skip(1).filter_map(|l| {
        let f: Vec<&str> = l.split('\t').collect();
        (f.len() > 2 && f[2] == layout).then(|| f[0].to_string())
    }).collect()
}

/// lane X's layout hash of a program key.
fn layout_of(program: &str) -> Option<String> {
    let t = std::fs::read_to_string(answers_dir().join("all-entry.tsv")).ok()?;
    t.lines().skip(1).find_map(|l| {
        let f: Vec<&str> = l.split('\t').collect();
        (f.len() > 2 && f[0] == program).then(|| f[2].to_string())
    })
}

/// lane X's parameter rows of program `key`: (parameter, kind, register, space, buffer, size, offset).
fn params(key: &str) -> Vec<[String; 7]> {
    let Ok(t) = std::fs::read_to_string(answers_dir().join("all-params.tsv")) else { return Vec::new() };
    t.lines().skip(1).filter_map(|l| {
        let f: Vec<&str> = l.split('\t').collect();
        (f.len() >= 12 && f[0].split(',').any(|k| k == key)).then(|| [f[3], f[4], f[6], f[7], f[9], f[10], f[11]].map(str::to_string))
    }).collect()
}

/// The engine entries `what` names: an engine key (32 digits), a program key (16 digits, through
/// its container), an exact program name, or a part of names.
pub fn find(what: &str, all: &[Entry]) -> Vec<Entry> {
    let hex = what.chars().all(|c| c.is_ascii_hexdigit());
    let w = what.to_lowercase();
    if hex && w.len() == 32 {
        return all.iter().filter(|e| e.key == w).cloned().collect();
    }
    if hex && w.len() == 16 {
        let Some(l) = layout_of(&w) else { return Vec::new() };
        return all.iter().filter(|e| e.layout == l).cloned().collect();
    }
    let exact: Vec<Entry> = all.iter().filter(|e| e.name == what).cloned().collect();
    if !exact.is_empty() {
        return exact;
    }
    all.iter().filter(|e| e.name.to_lowercase().contains(&w)).cloned().collect()
}

/// The readable form of one engine program.
pub fn text(e: &Entry) -> String {
    let mut s = String::new();
    writeln!(s, "// {}", e.name).unwrap();
    writeln!(s, "// engine key {} (the override key), stage {} ({}), container layout {}", e.key, e.stage, e.kind, e.layout).unwrap();
    writeln!(s, "// source {}; the engine's result: {}", e.source, e.result).unwrap();
    let progs = program_keys(&e.layout);
    if !progs.is_empty() {
        writeln!(s, "// program keys (lane X): {}", progs.join(" ")).unwrap();
    }
    if let Some(p) = progs.first() {
        let ps = params(p);
        if !ps.is_empty() {
            writeln!(s, "// parameters (lane X's tables): name, kind, register, space, buffer, size, offset").unwrap();
            for r in &ps {
                writeln!(s, "//   {}", r.iter().map(|x| if x.is_empty() { "-" } else { x.as_str() }).collect::<Vec<_>>().join("  ")).unwrap();
            }
        }
    }
    writeln!(s, "// To change it for PC: mods\\shaders\\{}.hlsl (entry point main, profile {}_6_6), or a .dxil (with a .bind to replace the binding record).", e.key, e.kind).unwrap();
    let dir = engine_dir().join("dxil");
    match std::fs::read(dir.join(format!("{}.bind", e.key))) {
        Ok(b) => {
            writeln!(s, "\n// The engine's binding record ({}.bind):", e.key).unwrap();
            for l in String::from_utf8_lossy(&b).lines() {
                writeln!(s, "//   {l}").unwrap();
            }
        }
        Err(_) => writeln!(s, "// (no .bind in the engine's cache)").unwrap(),
    }
    // The lifter's HLSL, where the program lifts: the starting point for an .hlsl override.
    if let Some(p) = progs.first() {
        if let Some(h) = lifted(p) {
            writeln!(s, "\n// The lifter's HLSL (program {p}): a starting point for the .hlsl.").unwrap();
            s.push_str(&h);
        } else {
            writeln!(s, "\n// The lifter does not lift program {p}: the engine's DXIL below is the readable form.").unwrap();
        }
    }
    match std::fs::read(dir.join(format!("{}.dxil", e.key))).map_err(|x| x.to_string()).and_then(|d| crate::dxc::Dxc::new().and_then(|c| c.disassemble(&d))) {
        Ok(l) => {
            writeln!(s, "\n// The engine's DXIL, as DXC lists it:").unwrap();
            s.push_str(&l);
        }
        Err(x) => writeln!(s, "// (no DXIL listing: {x})").unwrap(),
    }
    s
}

/// The lifter's HLSL for program `key`, when it lifts.
fn lifted(key: &str) -> Option<String> {
    let b = std::fs::read(crate::programs_dir().join(format!("{key}.prog"))).ok()?;
    let p = crate::store::Program::from_bytes(&b).ok()?;
    let env = env_of(key).unwrap_or_default();
    crate::lift::lift_with(key, &p, &env).ok().map(|l| l.hlsl)
}

/// The program's container environment (root signature, input signature), as `lift` uses it.
fn env_of(key: &str) -> Option<crate::lift::Env> {
    let dir = host::paths::cache_dir().join("shader");
    let sites = crate::pack::Sites::load(&host::paths::sites_dir().join("shader.pack.txt")).ok()?;
    let tag = sites.get("priv_tag").ok()? as u16;
    let index = std::fs::read_to_string(dir.join("index.tsv")).ok()?;
    let f: Vec<String> = index.lines().skip(1).map(|l| l.split('\t').map(str::to_string).collect::<Vec<_>>()).find(|f| f.first().is_some_and(|k| k == key))?;
    let d = std::fs::read(dir.join("containers").join(format!("{}.dxbc", f.get(6)?))).ok()?;
    Some(crate::lift::Env::from_container(&d, tag))
}

/// The command: `show <engine key, program key or name> [out file]`.
pub fn run(args: &[String]) -> Result<(), String> {
    let what = args.first().ok_or("usage: shader-tool show <engine key, program key or name> [out file]")?;
    let all = index();
    if all.is_empty() {
        return Err(format!("no engine index at {}", engine_dir().join("index.tsv").display()));
    }
    let es = find(what, &all);
    match es.len() {
        0 => return Err(format!("no program named {what} in the engine's index")),
        1 => {}
        n => {
            println!("{n} programs match {what}:");
            for e in es.iter().take(200) {
                println!("  {}  {}  {}  {}", e.key, e.kind, e.result, e.name);
            }
            return Ok(());
        }
    }
    let t = text(&es[0]);
    match args.get(1) {
        Some(out) => std::fs::write(out, &t).map_err(|e| format!("{out}: {e}"))?,
        None => print!("{t}"),
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn engine_keys_names_and_parts_of_names_find_programs() {
        let t = "engine=container\txlate=2\nkey\tlayout_hash\tstage\tkind\tname\tsource\tresult\n\
                 0000000000000000000000000000000a\taa\t0\tps\tptfx_PS_one\tx\tok\n\
                 0000000000000000000000000000000a\taa\t0\tps\tptfx_PS_one\tx\tok\n\
                 0000000000000000000000000000000b\tbb\t1\tvs\tptfx_VS_two\ty\tok\n";
        let all = parse_index(t);
        assert_eq!(all.len(), 2, "repeated index rows are one program");
        assert_eq!(find("0000000000000000000000000000000A", &all)[0].name, "ptfx_PS_one");
        assert_eq!(find("ptfx_VS_two", &all)[0].kind, "vs");
        assert_eq!(find("PTFX", &all).len(), 2);
        assert!(find("nothing", &all).is_empty());
    }
}
