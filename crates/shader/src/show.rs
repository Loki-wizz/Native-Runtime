//! `shader-tool show <key or name> [out file]`: one program as something to read and change.
//!
//! Its name, stage and parameters (lane X's tables under the answers folder, `VICTORY_ANSWERS`:
//! all-entry.tsv for names, all-params.tsv for parameter names, kinds and registers), then the
//! lifter's HLSL where the program lifts, or its instruction listing with the reason where it
//! does not. A name matches exactly, else as a part of names (a list when more than one).
//! The HLSL is the starting point for `mods\shaders\<key>.hlsl` (shader::overrides).

use std::fmt::Write as _;

fn answers_dir() -> std::path::PathBuf {
    std::env::var_os("VICTORY_ANSWERS").map(std::path::PathBuf::from).unwrap_or_else(|| host::paths::sites_dir().parent().map(|p| p.join(r"exe\answers")).unwrap_or_default())
}

/// (key, name, hardware stage) of every program lane X names.
fn entries() -> Vec<(String, String, String)> {
    let Ok(t) = std::fs::read_to_string(answers_dir().join("all-entry.tsv")) else { return Vec::new() };
    t.lines().skip(1).filter_map(|l| {
        let f: Vec<&str> = l.split('\t').collect();
        (f.len() > 4).then(|| (f[0].to_string(), f[1].to_string(), f[4].to_string()))
    }).collect()
}

/// Lane X's parameter rows of program `key`: (parameter, kind, register, space, buffer, size, offset).
fn params(key: &str) -> Vec<[String; 7]> {
    let Ok(t) = std::fs::read_to_string(answers_dir().join("all-params.tsv")) else { return Vec::new() };
    t.lines().skip(1).filter_map(|l| {
        let f: Vec<&str> = l.split('\t').collect();
        (f.len() >= 12 && f[0].split(',').any(|k| k == key)).then(|| [f[3], f[4], f[6], f[7], f[9], f[10], f[11]].map(str::to_string))
    }).collect()
}

/// The keys `what` names: a 16-digit key, an exact program name, or a part of names.
pub fn keys(what: &str, all: &[(String, String, String)]) -> Vec<String> {
    if what.len() == 16 && what.chars().all(|c| c.is_ascii_hexdigit()) {
        return vec![what.to_lowercase()];
    }
    let exact: Vec<String> = all.iter().filter(|e| e.1 == what).map(|e| e.0.clone()).collect();
    if !exact.is_empty() {
        return exact;
    }
    let low = what.to_lowercase();
    all.iter().filter(|e| e.1.to_lowercase().contains(&low)).map(|e| e.0.clone()).collect()
}

/// The readable form of program `key`.
pub fn text(key: &str, all: &[(String, String, String)]) -> Result<String, String> {
    let b = std::fs::read(crate::programs_dir().join(format!("{key}.prog"))).map_err(|e| format!("no program {key}: {e}"))?;
    let p = crate::store::Program::from_bytes(&b)?;
    let (name, hw) = all.iter().find(|e| e.0 == key).map(|e| (e.1.as_str(), e.2.as_str())).unwrap_or(("(no name in lane X's tables)", "?"));
    let mut s = String::new();
    writeln!(s, "// {name}").unwrap();
    writeln!(s, "// program {key}, stage {} ({hw})", crate::census::STAGES.get(p.stage as usize).copied().unwrap_or("?")).unwrap();
    let ps = params(key);
    if !ps.is_empty() {
        writeln!(s, "// parameters (lane X's tables): name, kind, register, space, buffer, size, offset").unwrap();
        for r in &ps {
            writeln!(s, "//   {}", r.iter().map(|x| if x.is_empty() { "-" } else { x.as_str() }).collect::<Vec<_>>().join("  ")).unwrap();
        }
    }
    let (env, digest) = env_of(key).unwrap_or_default();
    let save = digest.map_or_else(|| "(its container is not in the cache: no override key)".to_string(), |d| format!("mods\\shaders\\{d}.hlsl"));
    match crate::lift::lift_with(key, &p, &env) {
        Ok(l) => {
            writeln!(s, "// To change it for PC: save as {save} (entry point main, profile {}).", l.profile).unwrap();
            s.push_str(&l.hlsl);
        }
        Err(e) => {
            writeln!(s, "// The lifter does not lift it: {e}").unwrap();
            writeln!(s, "// An override for it goes in {save} (or .dxil).").unwrap();
            writeln!(s, "// Its instructions (offset, words, form):").unwrap();
            let code = crate::isa::decode(&p.code).map_err(|e| format!("{e:?}"))?;
            for i in &code {
                let w: Vec<String> = i.w.iter().map(|w| format!("{w:08x}")).collect();
                writeln!(s, "// {:6x}  {:<36} {}", i.off, w.join(" "), crate::census::form(i)).unwrap();
            }
        }
    }
    Ok(s)
}

/// The program's container environment (root signature, input signature), as `lift` uses it,
/// and the container's digest (the override key).
fn env_of(key: &str) -> Option<(crate::lift::Env, Option<String>)> {
    let dir = host::paths::cache_dir().join("shader");
    let sites = crate::pack::Sites::load(&host::paths::sites_dir().join("shader.pack.txt")).ok()?;
    let tag = sites.get("priv_tag").ok()? as u16;
    let index = std::fs::read_to_string(dir.join("index.tsv")).ok()?;
    let f: Vec<String> = index.lines().skip(1).map(|l| l.split('\t').map(str::to_string).collect::<Vec<_>>()).find(|f| f.first().is_some_and(|k| k == key))?;
    let d = std::fs::read(dir.join("containers").join(format!("{}.dxbc", f.get(6)?))).ok()?;
    Some((crate::lift::Env::from_container(&d, tag), crate::overrides::digest(&d)))
}

/// The command: `show <key or name> [out file]`.
pub fn run(args: &[String]) -> Result<(), String> {
    let what = args.first().ok_or("usage: shader-tool show <key or name> [out file]")?;
    let all = entries();
    let ks = keys(what, &all);
    match ks.len() {
        0 => return Err(format!("no program named {what}")),
        1 => {}
        n => {
            println!("{n} programs match {what}:");
            for k in ks.iter().take(200) {
                let e = all.iter().find(|e| &e.0 == k);
                println!("  {k}  {}  {}", e.map_or("", |e| e.2.as_str()), e.map_or("", |e| e.1.as_str()));
            }
            return Ok(());
        }
    }
    let t = text(&ks[0], &all)?;
    match args.get(1) {
        Some(out) => std::fs::write(out, &t).map_err(|e| format!("{out}: {e}"))?,
        None => print!("{t}"),
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    #[test]
    fn a_key_a_name_and_a_part_of_names_find_programs() {
        let all = vec![("00000000000000aa".to_string(), "ptfx_PS_one".to_string(), "PS".to_string()), ("00000000000000bb".to_string(), "ptfx_VS_two".to_string(), "VS".to_string())];
        assert_eq!(super::keys("00000000000000AA", &all), vec!["00000000000000aa"]);
        assert_eq!(super::keys("ptfx_VS_two", &all), vec!["00000000000000bb"]);
        assert_eq!(super::keys("PTFX", &all).len(), 2);
        assert!(super::keys("nothing", &all).is_empty());
    }
}
