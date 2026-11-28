//! `VICTORY_LEAK_CENSUS=<file>` (off by default; the port's pass 1, layer L4): for every program
//! lowered, one tab-separated line of where its memory accesses take their addresses from, so
//! that the layer owners can tell which of their objects the card reaches through a bound
//! resource (a root view, a table or heap descriptor: a call the host sees) and which by raw
//! address (an address the code computes, loads from memory, or reads out of root constants or
//! a descriptor: no call names it). Counts only: no instruction words, no bytes of the program.
//! Nothing in the translation changes. Ours (translator lane).
//!
//! Columns: hash, stage, spilled (root arguments reached through memory), then `key=count`
//! pairs: `<op>.<origin>[.dyn]` for every scalar or global access (op `sload`, `sstore`,
//! `gload`, `gstore`, `gatomic`; origin `rootview`, `table`, `heap`, `constants`, `code`,
//! `memory`, `other`; `.dyn` where a computed term is added), `bvh.resource` / `bvh.memory`
//! for node tests, and `desc.<source>` for every descriptor the program uses (`table`, `heap`,
//! `rootview`, `built.<root>`, `fetched`, `constant`, `chosen`).

use std::collections::{BTreeMap, HashSet};
use std::io::Write;
use std::sync::Mutex;

use super::lower::Parts;
use crate::native::RootType;
use crate::resource::{BvhNodes, CODE, MEMORY, Source};

fn file() -> Option<&'static Mutex<(std::fs::File, HashSet<String>)>> {
    static FILE: std::sync::OnceLock<Option<Mutex<(std::fs::File, HashSet<String>)>>> = std::sync::OnceLock::new();
    FILE.get_or_init(|| {
        let path = std::env::var_os("VICTORY_LEAK_CENSUS")?;
        let f = std::fs::OpenOptions::new().create(true).append(true).open(path).ok()?;
        Some(Mutex::new((f, HashSet::new())))
    })
    .as_ref()
}

/// The line of the program `parts` lowers, once a program and stage (the first lowering).
pub(crate) fn note(parts: &Parts) {
    let Some(file) = file() else { return };
    let hash = super::program_hash_here();
    let native = parts.native;
    let root = |param: usize| -> &'static str {
        match param {
            CODE => "code",
            MEMORY => "memory",
            p => match native.layout.get(p).map(|r| r.root) {
                Some(RootType::Descriptor) => "rootview",
                Some(RootType::Table) => "table",
                Some(RootType::ResourceHeap) => "heap",
                Some(RootType::SamplerHeap) => "samplerheap",
                Some(RootType::Constants) => "constants",
                _ => "other",
            },
        }
    };
    let mut n: BTreeMap<String, u32> = BTreeMap::new();
    for (site, address) in &parts.res.scalar {
        let name = parts.p.blocks.get(site.0).and_then(|b| b.insts.get(site.1)).map_or("", |i| i.name());
        let op = if name.starts_with("s_load") {
            "sload"
        } else if name.starts_with("s_store") {
            "sstore"
        } else if name.starts_with("global_atomic") || name.starts_with("flat_atomic") {
            "gatomic"
        } else if name.starts_with("global_store") || name.starts_with("flat_store") {
            "gstore"
        } else if name.starts_with("global_load") || name.starts_with("flat_load") {
            "gload"
        } else {
            "op"
        };
        let dynamic = if address.dynamic.is_some() && address.param != MEMORY { ".dyn" } else { "" };
        *n.entry(format!("{op}.{}{dynamic}", root(address.param))).or_default() += 1;
    }
    for (_, nodes) in &parts.res.bvh {
        let k = match nodes {
            BvhNodes::Resource => "bvh.resource",
            BvhNodes::Memory { .. } => "bvh.memory",
        };
        *n.entry(k.into()).or_default() += 1;
    }
    for d in &parts.res.descriptors {
        let k = match &d.source {
            Source::Loaded { load, .. } => {
                let param = parts.res.scalar.iter().find(|s| s.0 == *load).map(|s| s.1.param);
                format!("desc.{}", param.map_or("unknown", root))
            }
            Source::Built { address, .. } => format!("desc.built.{}", root(address.param)),
            Source::Fetched { .. } => "desc.fetched".into(),
            Source::Constant(_) => "desc.constant".into(),
            _ => "desc.chosen".into(),
        };
        *n.entry(k).or_default() += 1;
    }
    let stage = format!("{:?}", native.stage);
    let spilled = crate::spill::is_spilled(native);
    let pairs: Vec<String> = n.iter().map(|(k, v)| format!("{k}={v}")).collect();
    let mut f = file.lock().unwrap_or_else(|e| e.into_inner());
    if !f.1.insert(format!("{hash} {stage}")) {
        return;
    }
    let _ = writeln!(f.0, "{hash}\t{stage}\t{}\t{}", u8::from(spilled), pairs.join(" "));
}
