//! Converted programs for the runtime: given the container the game hands to pipeline
//! creation, the DXIL the converter made for it, from cache_dir()\shader.
//!
//! The key is the container's HASH chunk, which equals the program's layout hash (exe:
//! X-283); the DXIL program kind picks the stage when several programs share a hash.
//! Containers embedded in the exe are found the same way when their hash is in the store.

use std::collections::HashMap;
use std::sync::{Arc, OnceLock};

/// layout hash (hex) -> [(program key, stage slot)], from index.tsv.
fn index() -> &'static HashMap<String, Vec<(String, u32)>> {
    static I: OnceLock<HashMap<String, Vec<(String, u32)>>> = OnceLock::new();
    I.get_or_init(|| {
        let mut m: HashMap<String, Vec<(String, u32)>> = HashMap::new();
        let path = host::paths::cache_dir().join("shader").join("index.tsv");
        for l in std::fs::read_to_string(path).unwrap_or_default().lines().skip(1) {
            let f: Vec<&str> = l.split('\t').collect();
            if f.len() > 6 && f[6] != "-" {
                m.entry(f[6].to_string()).or_default().push((f[0].to_string(), f[2].parse().unwrap_or(u32::MAX)));
            }
        }
        m
    })
}

/// The program key a game container stands for, if the converter knows it and exactly one store
/// program of that stage has its hash. Several share a hash for 2,234 (hash, stage) pairs
/// (compiled variants); which one the game uses is open (request D-04), so those refuse.
pub fn key_for(container: &[u8]) -> Option<String> {
    match keys_for(container).as_slice() {
        [k] => Some(k.clone()),
        _ => None,
    }
}

/// Every store program of the container's stage that has its hash.
pub fn keys_for(container: &[u8]) -> Vec<String> {
    let Some(h) = crate::container::hash(container) else { return vec![] };
    let h: String = h.iter().map(|b| format!("{b:02x}")).collect();
    let Some(cands) = index().get(&h) else { return vec![] };
    // DXIL kind -> stage slot: ps -> pixel (0); vs -> legacy vertex (1) or NGG (2); ms -> NGG
    // (2); cs -> compute (7).
    let want: &[u32] = match crate::container::kind(container).map(|k| k.0) {
        Some("ps") => &[0],
        Some("vs") => &[1, 2],
        Some("ms") | Some("gs") => &[2],
        Some("cs") => &[7],
        _ => &[],
    };
    cands.iter().filter(|(_, s)| want.contains(s)).map(|(k, _)| k.clone()).collect()
}

/// The converted DXIL for a game container, or None when it is not converted (yet).
pub fn dxil_for(container: &[u8]) -> Option<Arc<[u8]>> {
    dxil_by_key(&key_for(container)?)
}

/// program key -> its store graphics records (index.tsv's last column).
fn records() -> &'static HashMap<String, Vec<String>> {
    static R: OnceLock<HashMap<String, Vec<String>>> = OnceLock::new();
    R.get_or_init(|| {
        let path = host::paths::cache_dir().join("shader").join("index.tsv");
        std::fs::read_to_string(path).unwrap_or_default().lines().skip(1).filter_map(|l| {
            let f: Vec<&str> = l.split('\t').collect();
            Some((f.first()?.to_string(), f.get(7)?.split(',').map(String::from).collect()))
        }).collect()
    })
}

/// The buffer data format (the lifter's mtbuf table) a vertex fetch of a DXGI input element
/// format uses; None when the table does not have it (then it decides nothing).
fn buffer_format(dxgi: u32) -> Option<u32> {
    Some(match dxgi {
        2 => 77,
        6 => 74,
        10 => 71,
        16 => 64,
        24 => 50,
        28 | 87 => 56,
        30 => 60,
        34 => 29,
        36 => 27,
        37 => 24,
        41 => 22,
        42 => 20,
        49 => 14,
        61 => 1,
        62 => 5,
        _ => return None,
    })
}

/// Whether a vertex program's fetches (its `.bind` f lines: slot, offset, format) fit the
/// pipeline's input layout (slot, byte offset, DXGI format per element): every fetch has an
/// element at its place, of its format where the format is known.
fn fits(key: &str, layout: &[(u32, u32, u32)]) -> bool {
    let bind = std::fs::read_to_string(host::paths::cache_dir().join("shader").join("dxil").join(format!("{key}.bind"))).unwrap_or_default();
    bind.lines().filter_map(|l| {
        let f: Vec<u32> = l.strip_prefix("f\t")?.split('\t').filter_map(|x| x.parse().ok()).collect();
        (f.len() == 3).then(|| (f[0], f[1], f[2]))
    }).all(|(slot, off, fmt)| layout.iter().any(|&(s, o, d)| s == slot && o == off && buffer_format(d).is_none_or(|b| b == fmt)))
}

/// A pipeline's programs, one key per container (None: not converted, or still ambiguous).
/// A container can stand for several store programs of one layout hash (compiled variants,
/// lane X D-04: vertex variants follow the input layout, pixel ones the render-target formats).
/// The vertex program is the variant whose fetches fit the input layout; then every stage keeps
/// the variants that share a store graphics record (one console pipeline) with some variant of
/// each other stage.
pub fn pipeline_keys(containers: &[&[u8]], layout: &[(u32, u32, u32)]) -> Vec<Option<String>> {
    let mut cands: Vec<Vec<String>> = containers.iter().map(|c| keys_for(c)).collect();
    for (k, c) in containers.iter().enumerate() {
        if cands[k].len() > 1 && crate::container::kind(c).is_some_and(|x| x.0 == "vs") {
            // Lane C: candidates with no fetch lines all "fit"; say so by name, not silently.
            let has_f = |key: &String| std::fs::read_to_string(host::paths::cache_dir().join("shader").join("dxil").join(format!("{key}.bind"))).is_ok_and(|b| b.lines().any(|l| l.starts_with("f\t")));
            if !cands[k].iter().any(has_f) {
                host::log!("shader cache: vertex variants {} have no fetch lines in their .bind: the input layout cannot choose", cands[k].join(", "));
            }
            let fit: Vec<String> = cands[k].iter().filter(|key| fits(key, layout)).cloned().collect();
            if !fit.is_empty() {
                cands[k] = fit;
            }
        }
    }
    let shares = |a: &str, b: &str| records().get(a).is_some_and(|ra| records().get(b).is_some_and(|rb| ra.iter().any(|r| rb.contains(r))));
    for _ in 0..containers.len() {
        for k in 0..cands.len() {
            if cands[k].len() < 2 {
                continue;
            }
            let keep: Vec<String> = cands[k].iter().filter(|x| (0..cands.len()).all(|j| j == k || cands[j].is_empty() || cands[j].iter().any(|y| shares(x, y)))).cloned().collect();
            if !keep.is_empty() {
                cands[k] = keep;
            }
        }
    }
    cands.into_iter().map(|c| if let [k] = &c[..] { Some(k.clone()) } else { None }).collect()
}

/// The rectangle-list geometry program for a converted vertex program (shader::rectgs; made by
/// `shader-tool rectgs` into rectgs.tsv and rectgs\<key>.dxil), or None when none is made.
pub fn rect_gs(vs_key: &str) -> Option<Arc<[u8]>> {
    static M: OnceLock<HashMap<String, Arc<[u8]>>> = OnceLock::new();
    let m = M.get_or_init(|| {
        let dir = host::paths::cache_dir().join("shader");
        let t = std::fs::read_to_string(dir.join("rectgs.tsv")).unwrap_or_default();
        let mut by_gs: HashMap<String, Arc<[u8]>> = HashMap::new();
        t.lines().filter_map(|l| l.split_once('\t')).filter_map(|(v, g)| {
            let d = match by_gs.get(g) {
                Some(d) => d.clone(),
                None => {
                    let d: Arc<[u8]> = std::fs::read(dir.join("rectgs").join(format!("{g}.dxil"))).ok()?.into();
                    by_gs.insert(g.to_string(), d.clone());
                    d
                }
            };
            Some((v.to_string(), d))
        }).collect()
    });
    m.get(vs_key).cloned()
}

/// The converted DXIL of a program key, or None when it is not converted (yet).
pub fn dxil_by_key(key: &str) -> Option<Arc<[u8]>> {
    static C: OnceLock<std::sync::Mutex<HashMap<String, Arc<[u8]>>>> = OnceLock::new();
    let key = key.to_string();
    let c = C.get_or_init(Default::default);
    if let Some(d) = c.lock().unwrap().get(&key) {
        return Some(d.clone());
    }
    let d: Arc<[u8]> = std::fs::read(host::paths::cache_dir().join("shader").join("dxil").join(format!("{key}.dxil"))).ok()?.into();
    c.lock().unwrap().insert(key, d.clone());
    Some(d)
}
