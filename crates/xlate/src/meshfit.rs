//! (lane G) Mesh programs whose outputs pass D3D12's 32 KiB. The console packs two 16-bit
//! attributes into one parameter (`fp16_pack2`); the title's own signature names each half as a
//! row of its own, so the PC form of the same outputs can be larger than the console's. Each such
//! program is made per pixel program it is drawn with (the store's graphics records: slot 2 the
//! mesh program, slot 0 the pixel program):
//! - **trim**: the mesh program writes only what the pixel program declares
//!   ([`crate::emit::with_linkage`]); the pixel program is unchanged;
//! - **trim to reads**: both cut to what the pixel program reads;
//! - otherwise the pair needs the packed form with a pixel program that unpacks it (not built:
//!   no pair of the game's needs it, reported as such);
//! - a mesh program no graphics record pairs takes the **packed** form alone
//!   ([`crate::emit::with_packed_halves`]): the console's own parameters, which needs no pixel
//!   program to fit.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::Path;

use crate::emit::{HostShader, input_semantics, mesh_output_bytes_of, translate, with_linkage, with_packed_halves};

/// D3D12's limit on a mesh program's outputs (the DXIL validator's measure).
pub const LIMIT: u64 = 32 * 1024;

/// A container's key: its digest (DXBC bytes 4..20), as `xlate build` names it.
pub fn key(c: &[u8]) -> String {
    c[4..20].iter().map(|x| format!("{x:02x}")).collect()
}

/// What the store's graphics records say of mesh programs, by layout hash
/// (`shader::container::hash`, the native cache's and `xlate build`'s `layout_hash`).
#[derive(Default)]
pub struct Records {
    /// (mesh, pixel) layout hashes of each record with both.
    pub pairs: BTreeSet<(String, String)>,
    /// Mesh programs a record draws with no pixel program (depth only).
    pub alone: BTreeSet<String>,
    /// Per mesh program, records whose pixel program is not in the native index.
    pub unjoined: BTreeMap<String, usize>,
    /// Records whose mesh program is not in the native index.
    pub unknown_mesh: usize,
}

/// The store's graphics records with a mesh program in slot 2 (pixel in slot 0), from the
/// native shader cache `shader-tool extract` made (`entry0.bin`, `index.tsv`).
pub fn records(cache: &Path, store_magic: u32) -> Result<Records, String> {
    let data = std::fs::read(cache.join("entry0.bin")).map_err(|e| format!("entry0.bin: {e}"))?;
    let st = shader::store::Store::parse(&data, store_magic)?;
    let mut layout: HashMap<(u32, u32), String> = HashMap::new();
    for l in std::fs::read_to_string(cache.join("index.tsv")).map_err(|e| e.to_string())?.lines().skip(1) {
        let f: Vec<&str> = l.split('\t').collect();
        if let (Some(c), Some(s), Some(h)) = (f.get(1), f.get(2), f.get(6)) {
            if let (Ok(c), Ok(s)) = (c.parse(), s.parse()) {
                layout.insert((c, s), h.to_string());
            }
        }
    }
    let mut r = Records::default();
    for g in &st.graphics {
        let (pc, mc) = (g.slots[0].0, g.slots[2].0);
        if mc == shader::store::NONE {
            continue;
        }
        let Some(mh) = layout.get(&(mc, 2)) else {
            r.unknown_mesh += 1;
            continue;
        };
        if pc == shader::store::NONE {
            r.alone.insert(mh.clone());
            continue;
        }
        match layout.get(&(pc, 0)) {
            Some(ph) => {
                r.pairs.insert((mh.clone(), ph.clone()));
            }
            None => *r.unjoined.entry(mh.clone()).or_default() += 1,
        }
    }
    Ok(r)
}

/// The native cache's containers (`containers\<layout hash>.dxbc`), by layout hash, under their
/// keys: for a run without the archive's own list.
pub fn cache_containers(cache: &Path, hashes: &BTreeSet<String>) -> HashMap<String, Vec<(String, Vec<u8>)>> {
    hashes
        .iter()
        .filter_map(|h| {
            let c = std::fs::read(cache.join("containers").join(format!("{h}.dxbc"))).ok()?;
            Some((h.clone(), vec![(key(&c), c)]))
        })
        .collect()
}

/// The mesh program `ms` drawn with no pixel program: only its system values (the position)
/// written.
pub fn fit_alone(ms: &[u8]) -> Result<Fit, String> {
    let cut = with_linkage(Vec::new(), || translate(ms)).map_err(|e| e.to_string())?;
    let b = mesh_output_bytes_of(&cut.dxil).ok_or("no mesh program")?;
    let form = if b <= LIMIT { Form::Trim } else { Form::Pack };
    Ok(Fit { form, bytes: b, fitted: b, ms: (form == Form::Trim).then_some(cut), ps: None })
}

/// How a pair fits.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Form {
    /// The mesh program as it is.
    Plain,
    /// The mesh program cut to what the pixel program declares.
    Trim,
    /// Both cut to what the pixel program reads.
    TrimReads,
    /// Over even then: needs the packed form.
    Pack,
}

/// One pair's outcome: the form, the mesh outputs' bytes as they are and in that form, and the
/// two programs in it (`None` for [`Form::Pack`]).
pub struct Fit {
    pub form: Form,
    pub bytes: u64,
    pub fitted: u64,
    pub ms: Option<HostShader>,
    pub ps: Option<HostShader>,
}

/// The smallest change that brings the mesh program `ms` under [`LIMIT`] for the pixel program
/// `ps` (console containers).
pub fn fit(ms: &[u8], ps: &[u8]) -> Result<Fit, String> {
    let e = |w: crate::ShaderError| w.to_string();
    let bytes_of = |h: &HostShader| mesh_output_bytes_of(&h.dxil).ok_or("no mesh program");
    let all = translate(ms).map_err(e)?;
    let bytes = bytes_of(&all)?;
    if bytes <= LIMIT {
        return Ok(Fit { form: Form::Plain, bytes, fitted: bytes, ms: Some(all), ps: None });
    }
    let ps_all = translate(ps).map_err(e)?;
    let declared = input_semantics(&ps_all.dxil, false).ok_or("no pixel input signature")?;
    let cut = with_linkage(declared, || translate(ms)).map_err(e)?;
    let b = bytes_of(&cut)?;
    if b <= LIMIT {
        return Ok(Fit { form: Form::Trim, bytes, fitted: b, ms: Some(cut), ps: Some(ps_all) });
    }
    let reads = input_semantics(&ps_all.dxil, true).ok_or("no pixel input signature")?;
    let ps_cut = with_linkage(reads, || translate(ps)).map_err(e)?;
    let keep = input_semantics(&ps_cut.dxil, false).ok_or("no pixel input signature")?;
    let cut = with_linkage(keep, || translate(ms)).map_err(e)?;
    let b = bytes_of(&cut)?;
    if b <= LIMIT {
        return Ok(Fit { form: Form::TrimReads, bytes, fitted: b, ms: Some(cut), ps: Some(ps_cut) });
    }
    Ok(Fit { form: Form::Pack, bytes, fitted: b, ms: None, ps: None })
}

/// The mesh program `ms` with its 16-bit pairs packed as the console exports them, and its
/// outputs' bytes.
pub fn packed(ms: &[u8]) -> Result<(u64, HostShader), String> {
    let h = with_packed_halves(|| translate(ms)).map_err(|e| e.to_string())?;
    Ok((mesh_output_bytes_of(&h.dxil).ok_or("no mesh program")?, h))
}

/// Per mesh program key: its pairs' forms (pixel key, form, bytes, fitted bytes, or the reason).
pub type Table = BTreeMap<String, Vec<(String, Result<(Form, u64, u64), String>)>>;
