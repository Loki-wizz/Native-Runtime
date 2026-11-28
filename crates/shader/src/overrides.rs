//! The owner's shader changes for PC: a program in the override folder replaces the converted
//! one for its key.
//!
//! The key is the program's container digest (DXBC bytes 4..20 as 32 lowercase hex digits, the
//! engine cache's key; `shader-tool show` prints it). `mods\shaders\<key>.dxil` (with
//! `<key>.bind` beside it when the engine's binding record is to be replaced too; without one the
//! cache's stays) is taken as it is; `<key>.hlsl` is compiled when first asked for, with
//! the PC compiler, for the stage's profile, entry point `main`. Each override used is logged
//! once per run by name; one that does not compile is logged with the compiler's messages and
//! the converted program is used. `VICTORY_SHADER_OVERRIDES=0` turns the folder off;
//! `VICTORY_MODS` moves it (host::paths::mods_dir).
//!
//! `shader-tool show <key>` writes a program's readable form, the starting point for an
//! `.hlsl` here.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

/// A replacement program.
#[derive(Clone, Debug)]
pub struct Override {
    pub dxil: Arc<[u8]>,
    /// The binding record beside it (`<key>.bind`), passed through unread; None: keep the
    /// converted program's own.
    pub bind: Option<Arc<[u8]>>,
    /// The file it came from.
    pub from: PathBuf,
}

static USED: host::Counter = host::Counter::new("shader: programs replaced from the override folder (mods\\shaders)");

/// The folder, or None when overrides are off.
pub fn folder() -> Option<PathBuf> {
    if std::env::var("VICTORY_SHADER_OVERRIDES").as_deref() == Ok("0") {
        return None;
    }
    Some(host::paths::mods_dir().join("shaders"))
}

/// The override for program `key` (its container digest, 32 hex digits: `digest`), for a
/// stage compiled with `profile` (vs_6_6, ps_6_6, cs_6_6, ms_6_6, gs_6_6): looked up once per
/// run per key.
pub fn find(key: &str, profile: &str) -> Option<Override> {
    static SEEN: OnceLock<Mutex<HashMap<String, Option<Override>>>> = OnceLock::new();
    let dir = folder()?;
    let m = SEEN.get_or_init(|| Mutex::new(HashMap::new()));
    if let Some(o) = m.lock().unwrap_or_else(|e| e.into_inner()).get(key) {
        return o.clone();
    }
    let o = find_in(&dir, key, profile);
    if let Some(o) = &o {
        USED.hit();
        host::log!("shader: program {key} replaced by {}{}", o.from.display(), if o.bind.is_some() { " (with its .bind)" } else { "" });
    }
    m.lock().unwrap_or_else(|e| e.into_inner()).insert(key.to_string(), o.clone());
    o
}

/// A container's key here: DXBC bytes 4..20 as lowercase hex.
pub fn digest(container: &[u8]) -> Option<String> {
    container.get(4..20).map(|d| d.iter().map(|b| format!("{b:02x}")).collect())
}

/// The lookup itself, in `dir` (no per-run memory, no log of a hit).
pub fn find_in(dir: &Path, key: &str, profile: &str) -> Option<Override> {
    if key.is_empty() || !key.chars().all(|c| c.is_ascii_hexdigit()) {
        return None;
    }
    let bind = std::fs::read(dir.join(format!("{key}.bind"))).ok().map(Arc::from);
    let dxil = dir.join(format!("{key}.dxil"));
    if let Ok(b) = std::fs::read(&dxil) {
        return Some(Override { dxil: Arc::from(b), bind, from: dxil });
    }
    let hlsl = dir.join(format!("{key}.hlsl"));
    let text = std::fs::read_to_string(&hlsl).ok()?;
    let compiled = crate::dxc::Dxc::new().and_then(|d| d.compile(&text, profile, &["-HV", "2021"]));
    match compiled {
        Ok(b) => Some(Override { dxil: Arc::from(b), bind, from: hlsl }),
        Err(e) => {
            host::log!("shader: override {} does not compile for {profile}; the converted program is used:\n{e}", hlsl.display());
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dir(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join("victory-overrides-test").join(name);
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    /// A .dxil is taken as it is, with its .bind; a key not there, or not a key, is no override.
    #[test]
    fn a_dxil_with_its_bind_replaces_the_program() {
        let d = dir("dxil");
        std::fs::write(d.join("00ab12cd34ef567800ab12cd34ef5678.dxil"), b"DXBC-not-really").unwrap();
        std::fs::write(d.join("00ab12cd34ef567800ab12cd34ef5678.bind"), b"bind").unwrap();
        let o = find_in(&d, "00ab12cd34ef567800ab12cd34ef5678", "ps_6_6").unwrap();
        assert_eq!(&*o.dxil, b"DXBC-not-really");
        assert_eq!(o.bind.as_deref(), Some(&b"bind"[..]));
        assert!(find_in(&d, "11111111111111111111111111111111", "ps_6_6").is_none());
        assert!(find_in(&d, "..\\x", "ps_6_6").is_none());
    }

    /// An .hlsl is compiled for the stage's profile; one that does not compile is no override
    /// (the converted program stays).
    #[test]
    fn an_hlsl_is_compiled_and_a_broken_one_is_refused() {
        let d = dir("hlsl");
        std::fs::write(d.join("00000000000000000000000000000001.hlsl"), "float4 main() : SV_Target { return float4(1, 0, 1, 1); }\n").unwrap();
        std::fs::write(d.join("00000000000000000000000000000002.hlsl"), "float4 main() : SV_Target { return nope; }\n").unwrap();
        let o = find_in(&d, "00000000000000000000000000000001", "ps_6_6").unwrap();
        assert_eq!(&o.dxil[..4], b"DXBC", "a DXIL container");
        assert!(o.bind.is_none() && o.from.extension().unwrap() == "hlsl");
        assert!(find_in(&d, "00000000000000000000000000000002", "ps_6_6").is_none());
    }

    /// The switch turns the folder off.
    #[test]
    fn the_switch_turns_the_folder_off() {
        std::env::set_var("VICTORY_SHADER_OVERRIDES", "0");
        assert!(folder().is_none());
        std::env::remove_var("VICTORY_SHADER_OVERRIDES");
        assert!(folder().is_some_and(|f| f.ends_with(r"mods\shaders")));
    }
}
