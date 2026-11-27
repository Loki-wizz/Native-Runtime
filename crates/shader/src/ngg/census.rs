//! What each NGG program does with primitives, found by tracing back (reaching writes over the
//! control-flow graph) from two places: the primitive export's data register, and M0 at the
//! GS-alloc-request message (its vertex and primitive counts).
//!
//! Classes:
//! - pass-through: the primitive word comes from launch registers by bit operations only, and
//!   the counts from launch registers: every primitive the stage was given, as given;
//! - cull in place: the primitive word passes through a compare or a select, or picks up a
//!   high-bit constant (inferred: bit 31 marks a null primitive), but the counts are the
//!   launched ones: culled primitives are exported as nulls;
//! - cull and compact: the counts (or the primitive word) are computed across the group, through
//!   group-shared memory or lane reads: fewer vertices and primitives come out than went in;
//! - amplify: more than one primitive export per thread, or one inside a loop;
//! - other: anything else, listed with what it does.

use crate::isa::{Enc, Inst};
use crate::mask;
use std::collections::{BTreeMap, BTreeSet, HashMap};

const M0: u32 = 124;
const PRIM: u32 = 20;
const ALLOC_REQ: u32 = 9;
/// Steps back from the export within which a bit-31 constant marks the word itself.
const NEAR: usize = 3;

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug, Hash)]
enum Reg {
    V(u32),
    S(u32),
}

/// Vector registers a memory or exchange instruction writes, and those it reads.
fn mem_vgprs(i: &Inst) -> (Vec<u32>, Vec<u32>) {
    let n = i.name().unwrap_or("");
    let width = if n.contains("x4") || n.contains("xyzw") || n.contains("b128") {
        4
    } else if n.contains("x3") || n.contains("xyz") || n.contains("b96") {
        3
    } else if n.contains("x2") || n.contains("_xy") || n.contains("b64") || n.contains("2st64") || n.contains("read2") {
        2
    } else {
        1
    };
    match i.enc {
        Enc::Ds => {
            let returns = n.contains("read") || n.contains("rtn") || n.starts_with("ds_op_") || n.contains("swizzle") || n.contains("permute") || n.contains("consume") || n.contains("append");
            let w = if returns { (0..width).map(|k| i.f(63, 56) + k).collect() } else { vec![] };
            (w, vec![i.f(39, 32), i.f(47, 40), i.f(55, 48)])
        }
        Enc::Mubuf | Enc::Mtbuf => {
            let load = n.contains("load") || n.contains("atomic");
            let w = if load { (0..width).map(|k| i.f(47, 40) + k).collect() } else { vec![] };
            (w, vec![i.f(39, 32), i.f(40 + 7, 40)])
        }
        Enc::Mimg => {
            let load = !n.contains("store");
            let w = if load { (0..4).map(|k| i.f(47, 40) + k).collect() } else { vec![] };
            (w, vec![i.f(39, 32)])
        }
        _ => (vec![], vec![]),
    }
}

fn writes(i: &Inst, r: Reg) -> bool {
    match r {
        Reg::S(s) => mask::writes(i, s),
        Reg::V(v) => match i.enc {
            Enc::Vop1 | Enc::Vop2 | Enc::Vopc | Enc::Vop3 | Enc::Vop3p => mask::vgprs(i).1.contains(&v),
            Enc::Ds | Enc::Mubuf | Enc::Mtbuf | Enc::Mimg => mem_vgprs(i).0.contains(&v),
            _ => false,
        },
    }
}

/// How many of a VOP3 or VOP3P instruction's three source fields it reads. An unused field
/// holds 0, which names s0, so counting it would invent a launch read of s0.
fn vop3_sources(i: &Inst) -> usize {
    let n = i.name().unwrap_or("");
    if i.enc == Enc::Vop3p {
        return if n.contains("fma") || n.contains("mad") || n.contains("dot") { 3 } else { 2 };
    }
    match i.op {
        0..=255 => 2,
        256..=319 => if matches!(n, "v_cndmask_b32" | "v_add_co_ci_u32" | "v_sub_co_ci_u32" | "v_subrev_co_ci_u32" | "v_fmac_f32" | "v_mac_f32" | "v_fmac_f16" | "v_fmac_legacy_f32") { 3 } else { 2 },
        384..=511 => 1,
        _ => {
            const THREE: [&str; 20] = ["fma", "mad", "bfe", "bfi", "lerp", "align", "min3", "max3", "med3", "sad", "div_fixup", "div_scale", "div_fmas", "xor3", "perm", "xad", "lshl_add", "add_lshl", "add3", "_or"];
            if THREE.iter().any(|t| n.contains(t)) || n.starts_with("v_cube") || n == "v_mullit_f32" || n == "v_cvt_pk_u8_f32" || n == "v_interp_p2_f16" || n == "v_interp_p1lv_f16" {
                3
            } else {
                2
            }
        }
    }
}

fn sources(i: &Inst) -> Vec<Reg> {
    let mut sc = mask::scalar_sources(i);
    if matches!(i.enc, Enc::Vop3 | Enc::Vop3p) {
        let used: Vec<u32> = [i.f(40, 32), i.f(49, 41), i.f(58, 50)].into_iter().take(vop3_sources(i)).collect();
        sc.retain(|c| used.contains(c));
    }
    let mut out: Vec<Reg> = sc.into_iter().map(Reg::S).collect();
    match i.enc {
        Enc::Vop1 | Enc::Vop2 | Enc::Vopc | Enc::Vop3 | Enc::Vop3p => out.extend(mask::vgprs(i).0.into_iter().map(Reg::V)),
        Enc::Ds => {
            out.extend(mem_vgprs(i).1.into_iter().map(Reg::V));
            out.push(Reg::S(M0));
        }
        Enc::Mubuf | Enc::Mtbuf | Enc::Mimg => out.extend(mem_vgprs(i).1.into_iter().take(1).map(Reg::V)),
        _ => {}
    }
    out
}

/// What a backward slice touched, each as the fewest steps back it was first seen at.
#[derive(Default, Clone, Debug)]
pub struct Slice {
    pub inputs: BTreeSet<String>,
    /// Group-shared memory (DS) results.
    pub lds: Option<usize>,
    /// Vector memory loads (buffer, image).
    pub vmem: Option<usize>,
    /// Scalar memory loads (constants, descriptors).
    pub smem: Option<usize>,
    /// Per-lane compares and selects (v_cmp*, v_cndmask).
    pub compare: Option<usize>,
    /// A constant with bit 31 set (inferred: a null-primitive mark when near the export).
    pub high_bit: Option<usize>,
    /// Lane reads, lane counts and lane exchanges.
    pub lanes: Option<usize>,
    pub steps: usize,
}

fn first(a: &mut Option<usize>, d: usize) {
    if a.is_none_or(|x| d < x) {
        *a = Some(d);
    }
}

fn merge(a: &mut Slice, b: Slice) {
    a.inputs.extend(b.inputs);
    for (x, y) in [(&mut a.lds, b.lds), (&mut a.vmem, b.vmem), (&mut a.smem, b.smem), (&mut a.compare, b.compare), (&mut a.high_bit, b.high_bit), (&mut a.lanes, b.lanes)] {
        if let Some(d) = y {
            first(x, d);
        }
    }
    a.steps += b.steps;
}

struct Cfg {
    preds: Vec<Vec<usize>>,
}

fn cfg(code: &[Inst]) -> Cfg {
    let index: HashMap<u32, usize> = code.iter().enumerate().map(|(k, i)| (i.off, k)).collect();
    let mut preds = vec![Vec::new(); code.len()];
    for k in 0..code.len() {
        for s in mask::successors(code, &index, k) {
            preds[s].push(k);
        }
    }
    Cfg { preds }
}

/// The nearest writes of `r` back along every path from before instruction `at`; `None` in the
/// set stands for the program's launch value.
fn reaching(code: &[Inst], g: &Cfg, at: usize, r: Reg) -> BTreeSet<Option<usize>> {
    let mut seen = vec![false; code.len()];
    let mut work = g.preds[at].clone();
    let mut out = BTreeSet::new();
    if at == 0 {
        out.insert(None);
    }
    while let Some(k) = work.pop() {
        if std::mem::replace(&mut seen[k], true) {
            continue;
        }
        if writes(&code[k], r) {
            out.insert(Some(k));
        } else if k == 0 {
            out.insert(None);
        } else {
            work.extend(g.preds[k].iter().copied());
        }
    }
    out
}

fn high_bit_constant(i: &Inst) -> bool {
    let n = i.name().unwrap_or("");
    let lit = i.lit.is_some_and(|l| l & 0x8000_0000 != 0 && l != 0xffff_ffff && l & 0xffff != 0xffff);
    // v_bfrev_b32 of 1, or a shift left by 31 (inline constant 31 = code 159).
    let srcs = [i.f(8, 0), i.f(40, 32), i.f(49, 41)];
    let bfrev1 = n == "v_bfrev_b32" && i.f(8, 0) == 129;
    let shl31 = (n.starts_with("v_lshlrev_b32") || n.starts_with("v_lshl_or_b32")) && srcs.contains(&159);
    lit || bfrev1 || shl31
}

fn slice(code: &[Inst], g: &Cfg, at: usize, r: Reg) -> Slice {
    let mut s = Slice::default();
    let mut done: BTreeSet<(usize, Reg)> = BTreeSet::new();
    let mut work = std::collections::VecDeque::from([(at, r, 0usize)]);
    while let Some((k, r, d)) = work.pop_front() {
        if !done.insert((k, r)) || s.steps > 20_000 {
            continue;
        }
        for w in reaching(code, g, k, r) {
            let Some(w) = w else {
                s.inputs.insert(match r {
                    Reg::V(v) => format!("v{v}"),
                    Reg::S(x) => format!("s{x}"),
                });
                continue;
            };
            s.steps += 1;
            let i = &code[w];
            let n = i.name().unwrap_or("");
            match i.enc {
                Enc::Ds => first(&mut s.lds, d),
                Enc::Mubuf | Enc::Mtbuf | Enc::Mimg => first(&mut s.vmem, d),
                Enc::Smem => first(&mut s.smem, d),
                Enc::Vopc => first(&mut s.compare, d),
                Enc::Vop3 if i.op < 256 => first(&mut s.compare, d),
                _ => {}
            }
            if n.starts_with("v_cndmask") {
                first(&mut s.compare, d);
            }
            if n.starts_with("v_readlane") || n.starts_with("v_readfirstlane") || n.starts_with("v_mbcnt") || n.starts_with("v_permlane") || matches!(i.ext, crate::isa::Ext::Dpp16 | crate::isa::Ext::Dpp8) {
                first(&mut s.lanes, d);
            }
            if high_bit_constant(i) {
                first(&mut s.high_bit, d);
            }
            // Through a memory load only its value counts here, not its address.
            if !matches!(i.enc, Enc::Mubuf | Enc::Mtbuf | Enc::Mimg | Enc::Smem) {
                for src in sources(i) {
                    if !(i.enc == Enc::Ds && src == Reg::S(M0)) {
                        work.push_back((w, src, d + 1));
                    }
                }
            }
        }
    }
    s
}

/// Inside a loop: some backward branch's span covers the offset.
fn in_loop(code: &[Inst], off: u32) -> bool {
    code.iter().any(|i| i.branch_target().is_some_and(|t| t <= off && off <= i.off))
}

#[derive(Debug, Clone)]
pub struct Facts {
    pub prim_exports: usize,
    pub pos_exports: usize,
    pub param_exports: usize,
    pub alloc_reqs: usize,
    pub prim_in_loop: bool,
    pub prim: Slice,
    pub counts: Slice,
    pub class: &'static str,
}

pub fn facts(code: &[Inst]) -> Facts {
    let g = cfg(code);
    let exps: Vec<(usize, u32)> = code.iter().enumerate().filter(|(_, i)| i.enc == Enc::Exp).map(|(k, i)| (k, i.f(9, 4))).collect();
    let prims: Vec<usize> = exps.iter().filter(|e| e.1 == PRIM).map(|e| e.0).collect();
    let allocs: Vec<usize> = code.iter().enumerate().filter(|(_, i)| i.enc == Enc::Sopp && i.name() == Some("s_sendmsg") && i.f(3, 0) == ALLOC_REQ).map(|(k, _)| k).collect();
    let mut prim = Slice::default();
    for &k in &prims {
        merge(&mut prim, slice(code, &g, k, Reg::V(code[k].f(39, 32))));
    }
    let mut counts = Slice::default();
    for &k in &allocs {
        merge(&mut counts, slice(code, &g, k, Reg::S(M0)));
    }
    let prim_in_loop = prims.iter().any(|&k| in_loop(code, code[k].off));
    let near = |x: Option<usize>| x.is_some_and(|d| d <= NEAR);
    let class = if prims.len() > 1 || prim_in_loop {
        "amplify"
    } else if prims.is_empty() || allocs.is_empty() {
        "other"
    } else if counts.lds.is_some() || counts.lanes.is_some() {
        "cull and compact"
    } else if near(prim.high_bit) {
        "cull in place"
    } else {
        "every primitive"
    };
    Facts {
        prim_exports: prims.len(),
        pos_exports: exps.iter().filter(|e| (12..=16).contains(&e.1)).count(),
        param_exports: exps.iter().filter(|e| (32..=63).contains(&e.1)).count(),
        alloc_reqs: allocs.len(),
        prim_in_loop,
        prim,
        counts,
        class,
    }
}

/// The census over every NGG program: (the report, per-program rows as TSV).
pub fn report(progs: &[(String, Vec<Inst>)]) -> (String, String) {
    let mut by: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
    let mut rows = String::from("key\tclass\tprim_exports\tpos\tparam\talloc_reqs\tprim_in_loop\tprim_inputs\tprim_flags\tcount_inputs\tcount_flags\n");
    let mut prim_inputs: BTreeMap<String, usize> = BTreeMap::new();
    let mut count_inputs: BTreeMap<String, usize> = BTreeMap::new();
    let flags = |s: &Slice| {
        let mut f = Vec::new();
        for (on, n) in [(s.lds, "lds"), (s.vmem, "vmem"), (s.smem, "smem"), (s.compare, "compare"), (s.high_bit, "high-bit"), (s.lanes, "lanes")] {
            if let Some(d) = on {
                f.push(format!("{n}@{}", d.min(9)));
            }
        }
        f.join("+")
    };
    let mut flag_counts: BTreeMap<(String, String, String), usize> = BTreeMap::new();
    for (key, code) in progs {
        let f = facts(code);
        by.entry(f.class).or_default().push(key);
        let pi = f.prim.inputs.iter().cloned().collect::<Vec<_>>().join(",");
        let ci = f.counts.inputs.iter().cloned().collect::<Vec<_>>().join(",");
        *prim_inputs.entry(pi.clone()).or_default() += 1;
        *count_inputs.entry(ci.clone()).or_default() += 1;
        let topo = if f.prim.vmem.is_some() { "fetched by the program" } else if f.prim.lds.is_some() { "group-shared memory" } else { "launch registers" };
        let cnt = if f.counts.lds.is_some() || f.counts.lanes.is_some() { "group votes" } else if f.counts.smem.is_some() { "constants" } else { "launch registers" };
        let null = if f.prim.high_bit.is_some_and(|d| d <= NEAR) { "bit-31 constant at the word" } else { "none" };
        *flag_counts.entry((f.class.to_string(), format!("{topo} | {null}"), cnt.to_string())).or_default() += 1;
        rows += &format!("{key}\t{}\t{}\t{}\t{}\t{}\t{}\t{pi}\t{}\t{ci}\t{}\n", f.class, f.prim_exports, f.pos_exports, f.param_exports, f.alloc_reqs, f.prim_in_loop, flags(&f.prim), flags(&f.counts));
    }
    let mut md = format!("# NGG census (lane B; `shader::ngg::census`)\n\n{} programs of slot 2. Classes as `ngg/census.rs` defines them (traced back from the primitive export and from M0 at GS alloc req).\n\n| class | programs | samples |\n|---|---|---|\n", progs.len());
    for (c, ks) in &by {
        md += &format!("| {c} | {} | {} |\n", ks.len(), ks.iter().take(3).cloned().collect::<Vec<_>>().join(", "));
    }
    md += "\n## Where the vertex indices and the counts come from\n\n| class | vertex indices from \\| null mark | counts from | programs |\n|---|---|---|---|\n";
    for ((c, p, n), k) in &flag_counts {
        md += &format!("| {c} | {} | {n} | {k} |\n", p.replace('|', "\\|"));
    }
    for (title, m) in [("the primitive word reads", &prim_inputs), ("the counts read", &count_inputs)] {
        let mut v: Vec<_> = m.iter().collect();
        v.sort_by(|a, b| b.1.cmp(a.1));
        md += &format!("\n## Launch registers {title} (most common; inferred launch state)\n\n| registers | programs |\n|---|---|\n");
        for (r, k) in v.iter().take(8) {
            md += &format!("| {} | {k} |\n", if r.is_empty() { "(none)" } else { r });
        }
    }
    (md, rows)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The corpus run (needs the extracted programs): writes scratch\port\shader-ngg.md and
    /// cache\shader\ngg.tsv. `cargo test -p shader --lib ngg::census -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn ngg_census() {
        let dir = crate::programs_dir();
        let mut progs = Vec::new();
        for e in std::fs::read_dir(&dir).unwrap() {
            let p = e.unwrap().path();
            let b = std::fs::read(&p).unwrap();
            let prog = crate::store::Program::from_bytes(&b).unwrap();
            if prog.stage != 2 {
                continue;
            }
            let key = p.file_stem().unwrap().to_string_lossy().into_owned();
            progs.push((key, crate::isa::decode(&prog.code).unwrap()));
        }
        progs.sort_by(|a, b| a.0.cmp(&b.0));
        let (mut md, tsv) = report(&progs);
        // The game's own kind of each program (its container's DXIL program version, lane D's join).
        let mut kinds: BTreeMap<String, usize> = BTreeMap::new();
        let keys: BTreeSet<&str> = progs.iter().map(|p| p.0.as_str()).collect();
        let mut seen = BTreeSet::new();
        for l in std::fs::read_to_string(host::paths::cache_dir().join("shader").join("containers.tsv")).unwrap().lines().skip(1) {
            let c: Vec<&str> = l.split('\t').collect();
            for k in c[5].split(',').filter(|k| keys.contains(k)) {
                if seen.insert(k.to_string()) {
                    *kinds.entry(c[2].split(' ').next().unwrap().to_string()).or_default() += 1;
                }
            }
        }
        md += &format!("\nThe game's own kind of these programs (their container's program version): {kinds:?}; without a container: {}.\n", progs.len() - seen.len());
        println!("{md}");
        std::fs::write(host::paths::sites_dir().parent().unwrap().join("shader-ngg.md"), md).unwrap();
        std::fs::write(host::paths::cache_dir().join("shader").join("ngg.tsv"), tsv).unwrap();
    }
}

#[cfg(test)]
mod trace {
    use super::*;

    /// Print the reaching-write chain of the counts and of the primitive word of one program.
    #[test]
    #[ignore]
    fn trace_one() {
        let key = std::env::var("NGG_KEY").unwrap_or("057afd16f14126d4".into());
        let b = std::fs::read(crate::programs_dir().join(format!("{key}.prog"))).unwrap();
        let p = crate::store::Program::from_bytes(&b).unwrap();
        let code = crate::isa::decode(&p.code).unwrap();
        let g = cfg(&code);
        for (what, k, r) in code.iter().enumerate().filter_map(|(k, i)| {
            if i.enc == Enc::Exp && i.f(9, 4) == PRIM {
                Some(("prim", k, Reg::V(i.f(39, 32))))
            } else if i.enc == Enc::Sopp && i.name() == Some("s_sendmsg") && i.f(3, 0) == ALLOC_REQ {
                Some(("m0", k, Reg::S(M0)))
            } else {
                None
            }
        }) {
            println!("== {what} at {:x} ({r:?})", code[k].off);
            let mut done = BTreeSet::new();
            let mut work = vec![(k, r, 0usize)];
            while let Some((k, r, d)) = work.pop() {
                if d > 6 || !done.insert((k, r)) {
                    continue;
                }
                for w in reaching(&code, &g, k, r) {
                    match w {
                        None => println!("{:indent$}{r:?} <- launch", "", indent = d * 2),
                        Some(w) => {
                            let i = &code[w];
                            println!("{:indent$}{r:?} <- {:x} {} srcs {:?}", "", i.off, crate::census::form(i), sources(i), indent = d * 2);
                            for s in sources(i) {
                                work.push((w, s, d + 1));
                            }
                        }
                    }
                }
            }
        }
    }
}

/// How each launch register is read: (register, instruction with its constant operands) for
/// every read that the program's launch value reaches (inferred launch state, counted over a
/// class).
pub fn launch_reads(code: &[Inst]) -> BTreeSet<(String, String)> {
    let g = cfg(code);
    let consts = |i: &Inst| -> String {
        let fields: Vec<u32> = match i.enc {
            Enc::Sop2 | Enc::Sopc => vec![i.f(7, 0), i.f(15, 8)],
            Enc::Sop1 => vec![i.f(7, 0)],
            Enc::Sopk => return format!(" {:#x}", i.f(15, 0)),
            Enc::Vop2 | Enc::Vopc | Enc::Vop1 => vec![i.f(8, 0)],
            Enc::Vop3 => vec![i.f(40, 32), i.f(49, 41), i.f(58, 50)],
            _ => vec![],
        };
        let mut s = String::new();
        for c in fields {
            match c {
                128..=192 => s += &format!(" {}", c - 128),
                193..=208 => s += &format!(" -{}", c - 192),
                255 => s += &format!(" {:#x}", i.lit.unwrap_or(0)),
                _ => {}
            }
        }
        s
    };
    let mut out = BTreeSet::new();
    for (k, i) in code.iter().enumerate() {
        for r in sources(i) {
            if r == Reg::S(M0) && i.enc == Enc::Ds {
                continue;
            }
            if reaching(code, &g, k, r).contains(&None) {
                let name = match r {
                    Reg::V(v) => format!("v{v}"),
                    Reg::S(s) => format!("s{s}"),
                };
                out.insert((name, format!("{}{}", crate::census::form(i), consts(i))));
            }
        }
    }
    out
}

#[cfg(test)]
mod operand_tests {
    use super::*;

    /// A two-source VOP3 op's unused third field (0) is not a read of s0; a three-source op's is.
    #[test]
    fn unused_vop3_fields_are_not_reads() {
        let words = |w: [u32; 2]| w.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        // v_mbcnt_lo_u32_b32 v1, -1, 0 (RDNA 2 guide 13.3.4 VOP3 fields; op 869).
        let mbcnt = crate::isa::decode(&words([0xd400_0000 | 869 << 16 | 1, 0xc1 | 0x80 << 9])).unwrap();
        assert_eq!(mbcnt[0].name(), Some("v_mbcnt_lo_u32_b32"));
        assert!(!sources(&mbcnt[0]).contains(&Reg::S(0)));
        // v_bfe_u32 v1, v2, 0, s0 (op 328): s0 is read.
        let bfe = crate::isa::decode(&words([0xd400_0000 | 328 << 16 | 1, 0x102 | 0x80 << 9])).unwrap();
        assert!(sources(&bfe[0]).contains(&Reg::S(0)), "{:?} {:?} {:?}", bfe[0].name(), mask::scalar_sources(&bfe[0]), sources(&bfe[0]));
    }
}
