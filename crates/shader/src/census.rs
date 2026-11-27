//! Gate 0 census of the program containers: every instruction form used, programs by stage,
//! wide-wave programs by stage and cross-lane operation, control-flow shapes.

use crate::isa::{self, Enc, Ext, Inst};
use crate::store::Program;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

/// Stage names by slot; slots 0-2 named from their decoded exports (mrt/mrtz; pos+param; pos+prim).
pub const STAGES: [&str; 8] = ["pixel (slot 0)", "vertex (slot 1)", "ngg vertex+primitive (slot 2)", "slot 3", "slot 4", "slot 5", "slot 6", "compute"];

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub enum Wave {
    W32,
    W64,
    Both,
    Unknown,
}

/// What one program shows.
pub struct Facts {
    pub forms: BTreeSet<String>,
    pub counts: BTreeMap<String, u64>,
    pub wave: Wave,
    pub cross: BTreeSet<&'static str>,
    pub shape: BTreeSet<&'static str>,
    pub exports: BTreeSet<&'static str>,
    pub bad_targets: u32,
    pub bvh: bool,
}

const EXEC_LO: u32 = 126;
const EXEC_HI: u32 = 127;

fn wide(name: &str) -> bool {
    name.ends_with("_b64") || name.ends_with("_u64") || name.ends_with("_i64")
}

/// Scalar destination and sources of a scalar ALU instruction.
fn salu_regs(i: &Inst) -> (Option<u32>, Vec<u32>) {
    let w = i.w[0];
    match i.enc {
        Enc::Sop2 => (Some(w >> 16 & 0x7f), vec![w & 0xff, w >> 8 & 0xff]),
        Enc::Sop1 => (Some(w >> 16 & 0x7f), vec![w & 0xff]),
        Enc::Sopc => (None, vec![w & 0xff, w >> 8 & 0xff]),
        Enc::Sopk => (Some(w >> 16 & 0x7f), vec![]),
        _ => (None, vec![]),
    }
}

/// A lane-count operation, found without tracking masks: 64-bit bit counts and scans, 64-bit
/// single-bit tests, 64-bit scalar shifts and bit-field extracts, v_mbcnt of anything but -1.
fn lane_count_op(i: &isa::Inst) -> bool {
    let n = i.name().unwrap_or("");
    let s64 = ["s_bcnt0_i32_b64", "s_bcnt1_i32_b64", "s_ff0_i32_b64", "s_ff1_i32_b64", "s_flbit_i32_b64", "s_flbit_i32_i64", "s_bitcmp0_b64", "s_bitcmp1_b64", "s_lshl_b64", "s_lshr_b64", "s_ashr_i64", "s_bfe_u64", "s_bfe_i64"];
    s64.contains(&n) || (matches!(n, "v_mbcnt_lo_u32_b32" | "v_mbcnt_hi_u32_b32") && i.f(40, 32) != 193)
}

pub fn form(i: &Inst) -> String {
    let mut s = match i.name() {
        Some(n) => n.to_string(),
        None => format!("{:?}_op_{} [undocumented]", i.enc, i.op).to_lowercase(),
    };
    match i.enc {
        Enc::Vop3 => {
            s.push_str(" [vop3]");
            let mods = i.f(10, 8) != 0 || i.f(63, 61) != 0 || i.f(60, 59) != 0 || i.f(15, 15) != 0;
            if mods && !isa_vop3b(i) {
                s.push_str(" +mods");
            }
            if i.f(14, 11) != 0 && !isa_vop3b(i) {
                s.push_str(" +opsel");
            }
        }
        Enc::Vop3p => s.push_str(" [vop3p]"),
        _ => {}
    }
    match i.ext {
        Ext::Sdwa => s.push_str(" +sdwa"),
        Ext::Dpp16 => s.push_str(" +dpp16"),
        Ext::Dpp8 => s.push_str(" +dpp8"),
        Ext::None => {}
    }
    if i.enc == Enc::Mimg && i.f(2, 1) != 0 {
        s.push_str(" +nsa");
    }
    s
}

fn isa_vop3b(i: &Inst) -> bool {
    crate::isa_ops::VOP3B_OPS.contains(&i.op)
}

pub fn facts(code: &[Inst]) -> Facts {
    let mut f = Facts {
        forms: BTreeSet::new(),
        counts: BTreeMap::new(),
        wave: Wave::Unknown,
        cross: BTreeSet::new(),
        shape: BTreeSet::new(),
        exports: BTreeSet::new(),
        bad_targets: 0,
        bvh: false,
    };
    let starts: BTreeSet<u32> = code.iter().map(|i| i.off).collect();
    let end = code.last().map_or(0, |i| i.off + i.len());
    let (mut w32, mut w64) = (false, false);
    let mut endpgm = 0;
    for i in code {
        let fm = form(i);
        *f.counts.entry(fm.clone()).or_default() += 1;
        f.forms.insert(fm);
        let n = i.name().unwrap_or("?");
        // Wave size from the width of scalar operations on the exec mask.
        if matches!(i.enc, Enc::Sop1 | Enc::Sop2 | Enc::Sopc | Enc::Sopk) {
            let (d, srcs) = salu_regs(i);
            let touches = |r: u32| d == Some(r) || srcs.contains(&r);
            if n.contains("saveexec") || n.contains("wrexec") {
                if n.ends_with("_b64") { w64 = true } else { w32 = true }
            } else if touches(EXEC_LO) {
                if wide(n) { w64 = true } else if d == Some(EXEC_LO) { w32 = true }
            }
            if touches(EXEC_HI) {
                w64 = true;
            }
            // The mask read as data (not just saved and restored).
            if srcs.contains(&EXEC_LO) && d != Some(EXEC_LO) && !n.contains("saveexec") && !matches!(n, "s_mov_b32" | "s_mov_b64") {
                f.cross.insert("exec read by a scalar op");
            }
        }
        match n {
            "v_readlane_b32" | "v_writelane_b32" | "v_readfirstlane_b32" | "v_permlane16_b32" | "v_permlanex16_b32"
            | "ds_swizzle_b32" | "ds_permute_b32" | "ds_bpermute_b32" | "v_mbcnt_lo_u32_b32" | "v_mbcnt_hi_u32_b32"
            | "s_wqm_b32" | "s_wqm_b64" | "ds_append" | "ds_consume" | "s_quadmask_b32" | "s_quadmask_b64" => {
                f.cross.insert(n);
            }
            "s_branch" => {
                f.shape.insert("branch");
            }
            "s_cbranch_execz" | "s_cbranch_execnz" => {
                f.shape.insert("exec branch");
            }
            "s_cbranch_scc0" | "s_cbranch_scc1" | "s_cbranch_vccz" | "s_cbranch_vccnz" => {
                f.shape.insert("uniform branch");
            }
            "s_setpc_b64" | "s_swappc_b64" | "s_getpc_b64" => {
                f.shape.insert("pc read or set");
            }
            "s_call_b64" => {
                f.shape.insert("call");
            }
            "s_subvector_loop_begin" | "s_subvector_loop_end" => {
                f.shape.insert("subvector loop");
            }
            "s_endpgm" => endpgm += 1,
            "image_bvh_intersect_ray" | "image_bvh64_intersect_ray" => f.bvh = true,
            _ => {}
        }
        match i.ext {
            Ext::Dpp16 => {
                f.cross.insert("dpp16");
            }
            Ext::Dpp8 => {
                f.cross.insert("dpp8");
            }
            _ => {}
        }
        if let Some(t) = i.branch_target() {
            if t < i.off + 4 {
                f.shape.insert("backward branch (loop)");
            }
            if !starts.contains(&t) && t != end {
                f.bad_targets += 1;
            }
        }
        if i.enc == Enc::Exp {
            f.exports.insert(match i.f(9, 4) {
                0..=7 => "mrt",
                8 => "mrtz",
                9 => "null",
                12..=15 => "pos",
                20 => "prim",
                32..=63 => "param",
                _ => "other",
            });
        }
    }
    if endpgm > 1 {
        f.shape.insert("several s_endpgm");
    }
    if f.shape.is_empty() {
        f.shape.insert("straight line");
    }
    f.wave = match (w32, w64) {
        (true, false) => Wave::W32,
        (false, true) => Wave::W64,
        (true, true) => Wave::Both,
        _ => Wave::Unknown,
    };
    f
}

/// The float-mode byte of a compute program's register word (bits 19:12 of the sixth word of
/// its first dispatch blob, read as COMPUTE_PGM_RSRC1). Inferred from the data; see the census.
pub fn compute_float_mode(p: &Program) -> Option<u32> {
    let b = p.extra.first()?;
    (b.len() >= 24).then(|| u32::from_le_bytes(b[20..24].try_into().unwrap()) >> 12 & 0xff)
}

/// The whole census: markdown, and one tab-separated row per program.
pub fn report(progs: &[(String, Program)]) -> (String, String) {
    let mut tsv = String::from("key\tstage\twave\twalk\tinstructions\tvia_pc_words\tcross_lane\tshape\tmask_control\tmask_quad\tmask_data\tlane_reads\tmask_data_some_paths\n");
    let mut by_stage = [0u64; 8];
    let mut refused: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let mut corrupt_refused = 0u64;
    let mut forms: BTreeMap<String, (u64, u64, BTreeSet<u32>)> = BTreeMap::new();
    let mut wave: BTreeMap<(u32, Wave), u64> = BTreeMap::new();
    let mut cross64: BTreeMap<(u32, &'static str), u64> = BTreeMap::new();
    let mut cross_all: BTreeMap<&'static str, u64> = BTreeMap::new();
    let mut shapes: BTreeMap<String, u64> = BTreeMap::new();
    let mut shape_one: BTreeMap<&'static str, u64> = BTreeMap::new();
    let mut exports: BTreeMap<(u32, String), u64> = BTreeMap::new();
    let mut float_modes: BTreeMap<u32, u64> = BTreeMap::new();
    let mut bad_targets = 0u64;
    let mut bvh = Vec::new();
    // Wave64 programs by stage: programs per class (worst use), and uses per class.
    let mut wide = [([0u64; 3], [0u64; 3], [0u64; 3]); 8];
    // Per stage, wave64 programs with: maybe-(iii) uses, half-mask tests, mask logic with a
    // data register, and (without the dataflow) any lane-count operation (below).
    let mut wide_more = [[0u64; 4]; 8];
    let mut wide_ops: BTreeMap<(u32, String), u64> = BTreeMap::new();
    let mut wide_iii: Vec<(String, u32, u32, String)> = Vec::new();
    let mut insts = 0u64;
    let mut trailers: BTreeMap<usize, u64> = BTreeMap::new();
    let (mut data_progs, mut data_total) = (0u64, 0u64);
    let (mut via_progs, mut via_total) = (0u64, 0u64);
    for (key, p) in progs {
        *trailers.entry(isa::trailer(&p.code).len()).or_default() += 1;
        by_stage[p.stage as usize] += 1;
        if p.stage == crate::store::COMPUTE {
            if let Some(m) = compute_float_mode(p) {
                *float_modes.entry(m).or_default() += 1;
            }
        }
        // The counter that proves refusals can fire: the same program with its second
        // instruction word replaced by an encoding the guide does not have.
        let mut c = p.code.clone();
        if c.len() >= 4 {
            c[0..4].copy_from_slice(&0xfc00_0000u32.to_le_bytes());
            if isa::decode(&c).is_err() {
                corrupt_refused += 1;
            }
        }
        let code = match isa::decode(&p.code) {
            Ok(c) => c,
            Err(e) => {
                refused.entry(format!("{} ({:#010x})", e.why, e.word)).or_default().push(format!("{key} at {:#x}", e.off));
                writeln!(tsv, "{key}\t{}\trefused\t\t\t\t\t\t\t\t\t\t", STAGES[p.stage as usize]).unwrap();
                continue;
            }
        };
        insts += code.len() as u64;
        let vp = code.iter().filter(|i| i.via_pc).map(|i| i.w.len()).sum::<usize>();
        if vp > 0 {
            via_progs += 1;
            via_total += vp as u64;
        }
        let dw = isa::data_words(&p.code, &code);
        if dw > 0 {
            data_progs += 1;
            data_total += dw as u64;
        }
        let f = facts(&code);
        let vp: usize = code.iter().filter(|i| i.via_pc).map(|i| i.w.len()).sum();
        let join = |v: &BTreeSet<&'static str>| v.iter().copied().collect::<Vec<_>>().join(",");
        let mu = crate::mask::classify(&code);
        writeln!(tsv, "{key}\t{}\t{:?}\t{}\t{}\t{vp}\t{}\t{}\t{}\t{}\t{}\t{}\t{}", STAGES[p.stage as usize], f.wave, f.bvh as u8, code.len(), join(&f.cross), join(&f.shape), mu.control, mu.quad, mu.data, mu.lane_reads, mu.maybe_data).unwrap();
        if f.wave == Wave::W64 {
            let e = &mut wide[p.stage as usize];
            let class = if mu.data > 0 { 2 } else if mu.quad > 0 { 1 } else { 0 };
            e.0[class] += 1;
            e.1[0] += mu.control as u64;
            e.1[1] += mu.quad as u64;
            e.1[2] += mu.data as u64;
            if mu.lane_reads > 0 {
                e.2[0] += 1;
                e.2[1] += mu.lane_reads as u64;
            }
            if mu.lane_reads_upper > 0 {
                e.2[2] += 1;
            }
            let m = &mut wide_more[p.stage as usize];
            m[0] += (mu.maybe_data > 0) as u64;
            m[1] += (mu.half_tests > 0) as u64;
            m[2] += (mu.mask_with_data > 0) as u64;
            m[3] += code.iter().any(lane_count_op) as u64;
            if mu.data > 0 {
                for op in &mu.data_ops {
                    *wide_ops.entry((p.stage, op.clone())).or_default() += 1;
                }
                wide_iii.push((key.clone(), p.stage, mu.data, mu.data_ops.iter().cloned().collect::<Vec<_>>().join(", ")));
            }
        }
        for (fm, n) in &f.counts {
            let e = forms.entry(fm.clone()).or_default();
            e.0 += n;
            e.1 += 1;
            e.2.insert(p.stage);
        }
        *wave.entry((p.stage, f.wave)).or_default() += 1;
        for c in &f.cross {
            *cross_all.entry(c).or_default() += 1;
            if f.wave == Wave::W64 {
                *cross64.entry((p.stage, c)).or_default() += 1;
            }
        }
        *shapes.entry(f.shape.iter().copied().collect::<Vec<_>>().join(" + ")).or_default() += 1;
        for s in &f.shape {
            *shape_one.entry(s).or_default() += 1;
        }
        *exports.entry((p.stage, f.exports.iter().copied().collect::<Vec<_>>().join("+"))).or_default() += 1;
        bad_targets += f.bad_targets as u64;
        if f.bvh {
            bvh.push((key.clone(), p.stage, f.wave));
        }
    }
    let mut o = String::new();
    let n = progs.len() as u64;
    let nref: usize = refused.values().map(|v| v.len()).sum();
    writeln!(o, "# Shader census, gate 0 (lane D work sheet)\n").unwrap();
    writeln!(o, "Made by `shader-tool census` from the program containers `shader-tool extract` writes (one per code blob of `shaders.rpf`). Instruction names: AMD's RDNA 2 ISA guide, chapter 13. Regenerate, do not edit.\n").unwrap();
    writeln!(o, "## Decoding\n- programs: {n}; decoded to their `s_code_end` padding: {}; refused by the decoder: {nref}", n - nref as u64).unwrap();
    writeln!(o, "- proof the refusal can fire: the same programs with their first word made an unknown encoding were refused {corrupt_refused} times of {n}").unwrap();
    writeln!(o, "- instructions decoded: {insts}; distinct forms: {}", forms.len()).unwrap();
    writeln!(o, "- branch targets that do not land on an instruction start: {bad_targets}").unwrap();
    writeln!(o, "- words reached only through computed jumps (jump tables): {via_total} in {via_progs} programs").unwrap();
    writeln!(o, "- words inside the code that no path from the entry reaches (inline constant data): {data_total} in {data_progs} programs").unwrap();
    writeln!(o, "- data after the code's `s_code_end` padding, in non-padding words (words: programs): {}", trailers.iter().map(|(k, v)| format!("{k}: {v}")).collect::<Vec<_>>().join(", ")).unwrap();
    for (why, ks) in &refused {
        writeln!(o, "- refused, {why}: {} programs, e.g. {}", ks.len(), ks.iter().take(3).cloned().collect::<Vec<_>>().join(", ")).unwrap();
    }
    writeln!(o, "\n## Programs by stage slot\nSlot 0..6 is the position in the graphics record; compute is the compute table. What stage each slot is follows from the exports below.\n\n| stage | programs |\n|---|---|").unwrap();
    for (s, c) in by_stage.iter().enumerate() {
        if *c > 0 {
            writeln!(o, "| {} | {c} |", STAGES[s]).unwrap();
        }
    }
    writeln!(o, "\n## Exports by stage (decoded `exp` targets; set per program)\n\n| stage | targets | programs |\n|---|---|---|").unwrap();
    for ((s, t), c) in &exports {
        writeln!(o, "| {} | {} | {c} |", STAGES[*s as usize], if t.is_empty() { "none" } else { t }).unwrap();
    }
    writeln!(o, "\n## Wave size by stage\nEvidence: the width of scalar operations on the exec mask (saveexec/wrexec b32 or b64, 64-bit ops on exec, any use of exec_hi). `unknown` = the program never touches exec with a scalar operation; the wave size must come from the pipeline's registers (not yet read). `both` = contradictory evidence.\n\n| stage | wave32 | wave64 | both | unknown |\n|---|---|---|---|---|").unwrap();
    for s in 0..8u32 {
        let g = |w| *wave.get(&(s, w)).unwrap_or(&0);
        if by_stage[s as usize] > 0 {
            writeln!(o, "| {} | {} | {} | {} | {} |", STAGES[s as usize], g(Wave::W32), g(Wave::W64), g(Wave::Both), g(Wave::Unknown)).unwrap();
        }
    }
    writeln!(o, "\n## Wave64 programs: can each run as two 32-lane waves? (plan 7a)\nEvery use of a lane mask is classed (i) control flow and lane activity (mask algebra, writes to exec, branches, per-lane selects and carries, whole-mask equality tests, copies and spills), (ii) quad or derivative (s_wqm, s_quadmask), (iii) mask as data that can cross lanes 0-31 and 32-63 (bit counts, find-first, shifts, extracts, arithmetic, single-bit tests, partial constants, v_mbcnt of a mask, masks read as lane data or stored). A program counts in its worst class; only (iii) breaks the 32-lane route. Masks are tracked over the control-flow graph (a register is a mask where it is one on every incoming path): exec always; vcc and other scalar registers only after a compare, carry or mask operation writes them (the compiler also uses vcc as a plain data pair); XOR swaps and vector-lane spill slots are followed as copies; unused VOP3 source fields are not read. Consumers the scan does not know count as (iii). The rules were refined by disassembling one or two programs per false pattern (vcc as data, VOP3 interpolation attributes, spills, XOR swaps, unused VOP3 fields, compares against a register set to 0); the remaining hits were removed by those rules, not each checked by hand. The every-path join can hide a register that is a mask on some paths into a use and data on others: those uses are counted separately below (mask on some paths).\n\n| stage | programs (i) only | (ii), no (iii) | (iii) | uses (i) | uses (ii) | uses (iii) | programs with lane reads | lane reads | programs reading a lane in 32-63 |\n|---|---|---|---|---|---|---|---|---|---|").unwrap();
    for s in 0..8usize {
        let (p, u, l) = wide[s];
        if p.iter().sum::<u64>() > 0 {
            writeln!(o, "| {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |", STAGES[s], p[0], p[1], p[2], u[0], u[1], u[2], l[0], l[1], l[2]).unwrap();
        }
    }
    writeln!(o, "\nLane reads are not mask uses: v_readlane reads that are not spill refills (the lane comes from a register, or no v_writelane writes that register lane), i.e. one lane's value read by lane number. In the one graphics program disassembled for this (the others were only confirmed to read lane 63) it is a whole-wave min/max reduction (DPP row steps, v_permlanex16, then v_readlane of lane 0 and lane 63, combined into one wave-uniform scalar); a program that reads a lane in 32-63 combines both halves, so on 32-lane hardware the reduction covers 32 lanes and the lifter must check, per program, that the value only bounds work (a loop range) and does not change a lane's result. Lane ids from v_mbcnt of -1 are not mask uses either; the lifter maps them to the thread index within the 64-thread group, not to the hardware lane index. No wave64 graphics program uses ds_permute, ds_bpermute or ds_swizzle (from the cross-lane column). Whether DPP16 and v_permlanex16 stay inside 32-lane halves in wave64 is not checked against the ISA guide here. v_readfirstlane and lane ids from v_mbcnt of -1 are not classified by this scan.").unwrap();
    writeln!(o, "\nChecks on the zero (wave64 programs per stage): mask on some paths = uses that are (iii) when a register counts as a mask if it is one on any incoming path; half-mask tests = 32-bit compares of one mask half against 0 or -1 (counted as (i)); mask with data = mask logic with a register holding data (counted as (i): logic ops never move a bit to another lane; mostly a uniform s_cselect_b64 of -1/0 used as a mask); lane-count op = any s_bcnt/s_ff/s_flbit 64-bit form, 64-bit s_bitcmp, 64-bit scalar shift or bit-field extract, or v_mbcnt of anything but -1, found without the dataflow.\n\n| stage | mask on some paths | half-mask tests | mask with data | lane-count op present |\n|---|---|---|---|---|").unwrap();
    for s in 0..8usize {
        let m = wide_more[s];
        if wide[s].0.iter().sum::<u64>() > 0 {
            writeln!(o, "| {} | {} | {} | {} | {} |", STAGES[s], m[0], m[1], m[2], m[3]).unwrap();
        }
    }
    writeln!(o, "\n(iii) uses by operation (programs):\n\n| stage | operation | programs |\n|---|---|---|").unwrap();
    for ((s, op), n) in &wide_ops {
        writeln!(o, "| {} | {op} | {n} |", STAGES[*s as usize]).unwrap();
    }
    let g: Vec<_> = wide_iii.iter().filter(|x| x.1 != crate::store::COMPUTE).collect();
    writeln!(o, "\n(iii) graphics programs ({}): key, stage, (iii) uses, operations\n", g.len()).unwrap();
    for (k, s, n, ops) in &g {
        writeln!(o, "- {k} {} {n}: {ops}", STAGES[*s as usize]).unwrap();
    }
    writeln!(o, "\n## Cross-lane operations\nPrograms using each (all programs; then wave64 programs by stage).\n\n| operation | programs | wave64 by stage |\n|---|---|---|").unwrap();
    for (c, k) in &cross_all {
        let w: Vec<String> = cross64.iter().filter(|((_, x), _)| x == c).map(|((s, _), n)| format!("{} {n}", STAGES[*s as usize])).collect();
        writeln!(o, "| {c} | {k} | {} |", w.join(", ")).unwrap();
    }
    writeln!(o, "\n## Control-flow shapes\nPer feature (a program can have several):\n\n| feature | programs |\n|---|---|").unwrap();
    for (s, c) in &shape_one {
        writeln!(o, "| {s} | {c} |").unwrap();
    }
    writeln!(o, "\nCombinations:\n\n| shape | programs |\n|---|---|").unwrap();
    let mut sv: Vec<_> = shapes.into_iter().collect();
    sv.sort_by(|a, b| b.1.cmp(&a.1));
    for (s, c) in sv {
        writeln!(o, "| {s} | {c} |").unwrap();
    }
    writeln!(o, "\n## Floating point mode\nCompute programs, float-mode byte of the register word in the first dispatch blob (bits 19:12 of its sixth dword, read as COMPUTE_PGM_RSRC1: bits 1:0 fp32 round, 3:2 fp16/64 round, 5:4 fp32 denorm, 7:6 fp16/64 denorm; 3 = keep denormals, 0 = flush). Inferred from the data, not from the exe. Graphics programs: their register words are not located yet.\n\n| float mode | compute programs |\n|---|---|").unwrap();
    for (m, c) in &float_modes {
        writeln!(o, "| {m:#04x} | {c} |").unwrap();
    }
    writeln!(o, "\n## Programs with the BVH-intersect instruction ({}; the ray-tracing walks, for lane F; `walk` = 1 in the .tsv beside this file)\n\n| key | stage | wave |\n|---|---|---|", bvh.len()).unwrap();
    for (k, s, w) in &bvh {
        writeln!(o, "| {k} | {} | {w:?} |", STAGES[*s as usize]).unwrap();
    }
    writeln!(o, "\n## Every instruction form\n`[vop3]`/`[vop3p]` = the 64-bit encoding; `+mods` = abs/neg/omod/clamp set; `+opsel`; `+sdwa`, `+dpp16`, `+dpp8` = extension dword; `+nsa` = image addresses in extra dwords. Sorted by programs using it.\n\n| form | instructions | programs | stages |\n|---|---|---|---|").unwrap();
    let mut fv: Vec<_> = forms.into_iter().collect();
    fv.sort_by(|a, b| b.1 .1.cmp(&a.1 .1).then(a.0.cmp(&b.0)));
    for (fm, (ni, np, st)) in fv {
        writeln!(o, "| {fm} | {ni} | {np} | {} |", st.iter().map(|s| STAGES[*s as usize]).collect::<Vec<_>>().join(" ")).unwrap();
    }
    (o, tsv)
}
