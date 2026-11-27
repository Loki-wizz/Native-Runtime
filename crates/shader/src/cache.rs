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
    static C: OnceLock<std::sync::Mutex<HashMap<String, Arc<[u8]>>>> = OnceLock::new();
    let key = key_for(container)?;
    let c = C.get_or_init(Default::default);
    if let Some(d) = c.lock().unwrap().get(&key) {
        return Some(d.clone());
    }
    let d: Arc<[u8]> = std::fs::read(host::paths::cache_dir().join("shader").join("dxil").join(format!("{key}.dxil"))).ok()?.into();
    c.lock().unwrap().insert(key, d.clone());
    Some(d)
}
