//! (lane D) What each program expects of the resources it touches, from
//! [`crate::resource::track`]: one line per descriptor use and per scalar or
//! global memory read, in the form proposed for the bind file:
//!
//! `use <role> <kind> <place> <access> <bytes> <computed> <site>`
//!
//! - role: `res`, `sampler`, or `mem` (a scalar/global memory access, no descriptor);
//! - kind: `raw`, `typed:<fmt>` (`typed:desc`: the descriptor's), `struct` (stride in
//!   the descriptor), `cbuf`, `tex1d` `tex2d` `tex3d` `cube` `tex1darr` `tex2darr` `msaa`
//!   `msaaarr`, `bvh`, `smp`, or for `mem` the instruction class `smem`/`global`;
//! - place (by root parameter slot, as the bind file numbers them): where the descriptor (for
//!   `mem`, the address) comes from: `root:<param>` (a
//!   root view: built around a root address), `table:<param>:<entry>` / `table:<param>:dyn`
//!   (a heap pick, static or computed), `heap:<byte>` / `heap:dyn` (SM 6.6 heap),
//!   `user:<param>` (root constants), `memory`, `code`, `const`, `lanes` (per lane);
//! - access: `r`, `w`, `rw`, `atomic`;
//! - bytes: `lo..hi`, the constant byte range the instruction itself names (`-` for images);
//! - computed: `-`, `vgpr` (offset or index per lane), `sgpr` (a scalar offset), or for the
//!   address of `mem`, `user:<param>:<dword>` / `data` (a value the code computes);
//! - site: the console instruction's byte offset.
//!
//! No translation output changes: this reads what translation reads.

use crate::gfx10::{Fields, Operand, NULL};
use crate::ir::{Inst, Program};
use crate::native::{HwStage, NativeProgram, ResourceType, RootParam, RootType};
use crate::resource::{self, Address, Resources, Role, Source, CODE, MEMORY};
use crate::{Container, FourCC, ShaderError};

/// The stage and the `use` lines of a container's program.
pub fn uses(container: &[u8]) -> Result<(HwStage, Vec<String>), ShaderError> {
    let (native, p, res) = trace(container)?;
    Ok((native.stage, lines(&p, &native.layout, &res)))
}

/// (lane C's contract) The bind file's `view` and `table` lines of a container's program, each
/// ending in a newline: `view <param> <entry> <access> <shape> <elem> <reach>` per resource it
/// reads through the title's root signature, `table <param> <count>` per table it picks from.
/// `entry` is `any` for a pick from a table at an offset the program computes. Descriptors from
/// memory, code or per-lane data name no root parameter and have no line.
pub fn contract(container: &[u8]) -> Result<String, ShaderError> {
    let (native, p, res) = trace(container)?;
    Ok(contract_lines(&native, &p, &res))
}

fn trace(container: &[u8]) -> Result<(NativeProgram, Program, Resources), ShaderError> {
    let c = Container::parse(container)?;
    let dxil = c
        .part(FourCC::DXIL)
        .or(c.part(FourCC::ACCC))
        .ok_or(ShaderError::Malformed("no DXIL part"))?;
    let mut native = crate::native_programs(dxil.data)?
        .into_iter()
        .find(|p| matches!(p.stage, HwStage::Vs | HwStage::Ps | HwStage::Cs | HwStage::Ms | HwStage::Gs))
        .ok_or(ShaderError::Malformed("no vertex, pixel, compute, mesh or geometry program"))?;
    if native.stage == HwStage::Gs {
        native.code = crate::legacy_gs::Setup::of(&c, &native.code)?.rewrite(&native.code)?;
    }
    let p = crate::spill::build(&native)?;
    let st = crate::structure::structure(&p);
    let res = resource::track(&p, &native.layout, native.stage, st.as_ref().ok())?;
    Ok((native, p, res))
}

/// One resource of [`contract`]: access, shape, element bytes, reach (None: not static).
struct View {
    access: &'static str,
    shape: &'static str,
    elem: u32,
    reach: Option<u32>,
}

fn kind_access(kind: Option<ResourceType>, i: &Inst) -> &'static str {
    match kind {
        Some(ResourceType::Uav) => "uav",
        Some(ResourceType::Cbv) => "cbv",
        Some(ResourceType::Srv) => "srv",
        _ if access(i.name()) != "r" => "uav",
        _ if matches!(i.fields, Fields::Smem { .. }) => "cbv",
        _ => "srv",
    }
}

fn contract_lines(native: &NativeProgram, p: &Program, res: &Resources) -> String {
    use std::collections::BTreeMap;
    let inst = |s: (usize, usize)| &p.blocks[s.0].insts[s.1];
    let layout = &native.layout;
    // the root signature's own range at `dword` of a table, or of a root view
    let declared = |rp: &RootParam, dword: Option<u32>| {
        native
            .used
            .iter()
            .filter(|u| u.root == rp.root && u.user_data == rp.user_data && dword.is_none_or(|d| u.table_offset_dwords <= d))
            .max_by_key(|u| u.table_offset_dwords)
            .copied()
    };
    let mut views: BTreeMap<(u8, String), View> = BTreeMap::new();
    let mut tables: BTreeMap<u8, Option<u32>> = BTreeMap::new();
    let mut note = |key: (u8, String), v: View| {
        let e = views.entry(key).or_insert(View { reach: Some(0), ..v });
        if v.access == "uav" {
            e.access = "uav";
        }
        e.elem = e.elem.max(v.elem);
        e.reach = e.reach.zip(v.reach).map(|(a, b)| a.max(b));
    };
    for d in res.descriptors.iter().filter(|d| d.role == Role::Resource) {
        let i = inst(d.site);
        let (shape, reach) = shape_reach(i);
        for leaf in d.source.leaves() {
            let (rp, dword, entry) = match leaf {
                Source::Loaded { load, first } => {
                    let Some((_, a)) = res.scalar.iter().find(|x| x.0 == *load) else { continue };
                    let Some(rp) = layout.get(a.param) else { continue };
                    match rp.root {
                        RootType::Table => {
                            let byte = a.offset.wrapping_add(4 * u32::from(*first));
                            let entry = a.dynamic.is_none().then_some(byte / 32);
                            let t = tables.entry(rp.slot).or_insert(Some(0));
                            *t = t.zip(entry).map(|(n, e)| n.max(e + 1));
                            (rp, Some(byte / 4), entry.map_or("any".to_string(), |e| e.to_string()))
                        }
                        RootType::ResourceHeap => (rp, None, "heap".to_string()),
                        _ => continue,
                    }
                }
                Source::Built { address, .. } => match layout.get(address.param) {
                    Some(rp) if rp.root == RootType::Descriptor => (rp, None, "root".to_string()),
                    _ => continue,
                },
                _ => continue,
            };
            let used = if rp.root == RootType::ResourceHeap { None } else { declared(rp, dword) };
            let access = kind_access(used.map(|u| u.kind), i);
            let elem = match (&i.fields, shape) {
                (_, "structured") => used.map_or(0, |u| u.stride),
                (Fields::Buffer { format: Some(f), .. }, _) => crate::emit::buffer_format_bytes(*f),
                _ => 0,
            };
            note((rp.slot, entry), View { access, shape, elem, reach });
        }
    }
    // reads and writes by address through a root view (no descriptor: `s_load`, `global_*`)
    for (site, a) in &res.scalar {
        let Some(rp) = layout.get(a.param).filter(|rp| rp.root == RootType::Descriptor) else { continue };
        let i = inst(*site);
        let access = kind_access(declared(rp, None).map(|u| u.kind), i);
        let own = match &i.fields {
            Fields::Smem { offset, .. } => (*offset).max(0) as u64,
            Fields::Flat { offset, .. } => (*offset).max(0) as u64,
            _ => 0,
        };
        let hi = a.offset as u64 + own + width(i.name()) as u64;
        let reach = a.dynamic.is_none().then(|| hi.min(u32::MAX as u64) as u32);
        note((rp.slot, "root".to_string()), View { access, shape: "raw", elem: 0, reach });
    }
    let mut s = String::new();
    for ((param, entry), v) in &views {
        s += &format!("view\t{param}\t{entry}\t{}\t{}\t{}\t{}\n", v.access, v.shape, v.elem, v.reach.unwrap_or(0));
    }
    for (param, count) in &tables {
        s += &format!("table\t{param}\t{}\n", count.unwrap_or(0));
    }
    s
}

/// Lane C's shape of what an instruction reads, and the bytes from the view's start it reaches
/// where static.
fn shape_reach(i: &Inst) -> (&'static str, Option<u32>) {
    let (bytes, computed) = range(i);
    let reach = if computed == "-" {
        bytes.split("..").nth(1).and_then(|h| h.parse::<i64>().ok()).map(|h| h.max(0) as u32)
    } else {
        None
    };
    const DIMS: [&str; 8] = ["tex1d", "tex2d", "tex3d", "cube", "tex1darray", "tex2darray", "tex2dms", "tex2dmsarray"];
    match &i.fields {
        Fields::Image { dim, .. } => (DIMS.get(*dim as usize).copied().unwrap_or("tex2d"), None),
        Fields::Buffer { format: Some(_), .. } => ("typed", reach),
        Fields::Buffer { .. } if i.name().contains("_format_") => ("typed", reach),
        Fields::Buffer { idxen: true, .. } => ("structured", None),
        _ => ("raw", reach),
    }
}

fn lines(p: &Program, layout: &[RootParam], res: &Resources) -> Vec<String> {
    let inst = |s: (usize, usize)| &p.blocks[s.0].insts[s.1];
    let mut out = Vec::new();
    for d in &res.descriptors {
        let i = inst(d.site);
        let role = if d.role == Role::Sampler { "sampler" } else { "res" };
        let kind = if d.role == Role::Sampler { "smp".to_string() } else { kind(i) };
        let mut places: Vec<String> = d.source.leaves().iter().map(|s| place(s, res, layout)).collect();
        places.sort();
        places.dedup();
        let (bytes, computed) = if d.role == Role::Sampler { ("-".into(), "-") } else { range(i) };
        out.push(format!(
            "use {role} {kind} {} {} {bytes} {computed} {:#x}",
            places.join("|"),
            if d.role == Role::Sampler { "r" } else { access(i.name()) },
            i.machine.offset
        ));
    }
    for (site, a) in &res.scalar {
        let i = inst(*site);
        let class = if matches!(i.fields, Fields::Smem { .. }) { "smem" } else { "global" };
        let (bytes, _) = range(i);
        out.push(format!(
            "use mem {class} {} {} {bytes} {} {:#x}",
            address_place(a, layout),
            access(i.name()),
            computed(a, res, layout),
            i.machine.offset
        ));
    }
    out
}

fn kind(i: &Inst) -> String {
    let n = i.name();
    match &i.fields {
        Fields::Image { .. } if n.starts_with("image_bvh") => "bvh".into(),
        Fields::Image { dim, .. } => ["tex1d", "tex2d", "tex3d", "cube", "tex1darr", "tex2darr", "msaa", "msaaarr"]
            .get(*dim as usize)
            .unwrap_or(&"tex?")
            .to_string(),
        Fields::Buffer { format: Some(f), .. } => format!("typed:{f}"),
        Fields::Buffer { .. } if n.contains("_format_") => "typed:desc".into(),
        Fields::Buffer { idxen: true, .. } => "struct".into(),
        Fields::Buffer { .. } => "raw".into(),
        Fields::Smem { .. } => "cbuf".into(),
        _ => format!("other:{n}"),
    }
}

fn access(n: &str) -> &'static str {
    if n.contains("atomic") {
        "atomic"
    } else if n.contains("store") || n.contains("write") {
        "w"
    } else {
        "r"
    }
}

/// Bytes one access names from its constant offset, and what offset it computes.
fn range(i: &Inst) -> (String, &'static str) {
    let n = i.name();
    let width = width(n) as i64;
    // a constant `soffset` (none, an inline constant or a literal) is part of the range
    let (lo, computed) = match &i.fields {
        Fields::Buffer { offset, offen, idxen, soffset, .. } => match constant(soffset) {
            _ if *offen || *idxen => (*offset as i64 + constant(soffset).unwrap_or(0), "vgpr"),
            Some(c) => (*offset as i64 + c, "-"),
            None => (*offset as i64, "sgpr"),
        },
        Fields::Smem { offset, soffset, .. } => match constant(soffset) {
            Some(c) => (*offset as i64 + c, "-"),
            None => (*offset as i64, "sgpr"),
        },
        Fields::Flat { offset, addr, .. } => (*offset as i64, if addr.is_some() { "vgpr" } else { "-" }),
        _ => return ("-".into(), "-"),
    };
    (format!("{lo}..{}", lo + width), computed)
}

/// The value of a constant operand: `null`, an inline integer or a literal.
fn constant(o: &Operand) -> Option<i64> {
    match o {
        Operand::Scalar { code: NULL, .. } => Some(0),
        Operand::Const(c @ 128..=192) => Some(*c as i64 - 128),
        Operand::Const(c @ 193..=208) => Some(192 - *c as i64),
        Operand::Literal(v) => Some(*v as i64),
        _ => None,
    }
}

/// Bytes moved by a memory instruction, from its name.
fn width(n: &str) -> u32 {
    for (s, w) in [("x16", 64), ("x8", 32), ("x4", 16), ("x3", 12), ("x2", 8)] {
        if n.ends_with(&format!("dword{s}")) {
            return w;
        }
    }
    let d16 = if n.contains("d16") { 2 } else { 4 };
    for (s, c) in [("xyzw", 4), ("xyz", 3), ("xy", 2), ("_x", 1)] {
        if n.ends_with(s) {
            return c * d16;
        }
    }
    if n.contains("byte") {
        1
    } else if n.contains("short") {
        2
    } else {
        4
    }
}

fn place(s: &Source, res: &Resources, layout: &[RootParam]) -> String {
    match s {
        Source::Loaded { load, .. } => match res.scalar.iter().find(|x| x.0 == *load) {
            Some((_, a)) => descriptor_place(a, layout),
            None => "memory".into(),
        },
        Source::Built { address, .. } => address_place(address, layout),
        Source::Constant(_) => "const".into(),
        _ => "lanes".into(),
    }
}

/// Where a descriptor loaded from `a` sits: a table's entry (32 bytes each), by root parameter
/// slot as the bind file numbers them.
fn descriptor_place(a: &Address, layout: &[RootParam]) -> String {
    let at = |t: String| if a.dynamic.is_some() { format!("{t}dyn") } else { format!("{t}{}", a.offset / 32) };
    match a.param {
        MEMORY => "memory".into(),
        CODE => "code".into(),
        p => match layout.get(p) {
            Some(r) if r.root == RootType::Table => at(format!("table:{}:", r.slot)),
            Some(r) if matches!(r.root, RootType::ResourceHeap | RootType::SamplerHeap) => at("heap:".into()),
            Some(r) if r.root == RootType::Descriptor => at(format!("rootmem:{}:", r.slot)),
            Some(r) if r.root == RootType::Constants => format!("user:{}", r.slot),
            Some(r) => format!("other:{}", r.slot),
            None => format!("other:{p}"),
        },
    }
}

/// Where an address (a built descriptor's, or a scalar or global access's) points.
fn address_place(a: &Address, layout: &[RootParam]) -> String {
    match a.param {
        MEMORY => "memory".into(),
        CODE => "code".into(),
        p => match layout.get(p) {
            Some(r) if r.root == RootType::Descriptor => format!("root:{}", r.slot),
            Some(r) if r.root == RootType::Table => format!("table:{}", r.slot),
            Some(r) if matches!(r.root, RootType::ResourceHeap | RootType::SamplerHeap) => "heap".into(),
            Some(r) if r.root == RootType::Constants => format!("user:{}", r.slot),
            Some(r) => format!("other:{}", r.slot),
            None => format!("other:{p}"),
        },
    }
}

fn computed(a: &Address, res: &Resources, layout: &[RootParam]) -> String {
    match a.dynamic {
        None => "-".into(),
        Some(v) => match res.params.iter().find(|x| x.0 == v) {
            Some((_, p, d)) => format!("user:{}:{d}", layout.get(*p).map_or(*p, |r| r.slot as usize)),
            None => "data".into(),
        },
    }
}
