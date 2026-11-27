//! Does a 64-lane program survive being run as two 32-lane waves, each answering its own masks
//! (plan 7a)? Every use of a lane mask (exec, vcc after a compare or carry, and every scalar register a
//! mask was copied or computed into; the compiler also uses vcc as a plain data pair) is put in one of three classes:
//!   (i)   control flow and lane activity: mask algebra, writes to exec, branches on exec/vcc,
//!         per-lane selects and carries, comparisons of whole masks (uniformity tests);
//!   (ii)  quad and derivative operations (s_wqm, s_quadmask: quads never span the halves);
//!   (iii) the mask used as data that can carry information between lanes 0-31 and 32-63:
//!         bit counts, find-first, shifts, bit extracts, arithmetic, single-bit tests, masks
//!         with partial constants, v_mbcnt, masks moved into vector registers or memory.
//! Only (iii) breaks the 32-lane route. The scan is over the control-flow graph (a register counts as a mask where it is
//! one on every path into the instruction); it errs towards (iii) for any consumer it
//! does not know.

use crate::isa::{Enc, Inst};
use std::collections::{BTreeSet, HashMap};

const VCC: u32 = 106;
const EXEC: u32 = 126;

#[derive(Default)]
pub struct Uses {
    pub control: u32,
    pub quad: u32,
    pub data: u32,
    /// Instruction names of the (iii) uses.
    pub data_ops: BTreeSet<String>,
    /// Offsets of the (iii) uses.
    pub data_at: Vec<u32>,
    /// v_readlane reads that are not spill refills (the lane is chosen by a register, or no
    /// v_writelane in the program writes that register lane): lane data read by lane number,
    /// which is not a mask use but also differs between one 64-lane and two 32-lane waves.
    pub lane_reads: u32,
    /// Programs' lane reads of a fixed lane in 32-63 (or a lane chosen by a register).
    pub lane_reads_upper: u32,
    /// Uses that are (iii) when a register counts as a mask if it is one on any incoming
    /// path, but not when it must be one on every path: the register holds a mask on some
    /// paths into the use and data on others.
    pub maybe_data: u32,
    pub maybe_ops: BTreeSet<String>,
    pub maybe_at: Vec<u32>,
    /// Class (i) uses that depend on lane numbering or on another register's bits, counted so
    /// they stay visible: a 32-bit compare of one mask half (any lane active in 0-31 or in
    /// 32-63), and mask logic with a register that holds data (a loaded lane bit pattern).
    pub half_tests: u32,
    pub mask_with_data: u32,
}

fn sgpr(code: u32) -> Option<u32> {
    (code <= 105 || (106..=107).contains(&code) || (126..=127).contains(&code)).then_some(code)
}

/// Lanes of vector registers used as scalar spill slots: every (register, lane) that a
/// v_writelane or v_readlane names with an inline-constant lane. Each gets a state index
/// from 128; a register's slots are cleared when anything else writes it.
fn spill_slots(code: &[Inst]) -> HashMap<(u32, u32), usize> {
    let mut slots = BTreeSet::new();
    for i in code {
        match (i.enc, i.name()) {
            (Enc::Vop3, Some("v_writelane_b32")) => {
                if let Some(l) = lane(i) {
                    slots.insert((i.f(7, 0), l));
                }
            }
            (Enc::Vop3, Some("v_readlane_b32")) if i.f(40, 32) >= 256 => {
                if let Some(l) = lane(i) {
                    slots.insert((i.f(40, 32) - 256, l));
                }
            }
            _ => {}
        }
    }
    slots.into_iter().enumerate().map(|(k, s)| (s, 128 + k)).collect()
}

/// Three-instruction XOR swaps (`a ^= b; b ^= a; a ^= b`, 32- or 64-bit): index of the
/// middle instruction -> (a, b, registers); the other two are listed with `None`.
fn xor_swaps(code: &[Inst]) -> HashMap<usize, Option<(u32, u32, u32)>> {
    let x = |i: &Inst| {
        let w = i.w[0];
        let n = match i.name() {
            Some("s_xor_b64") => 2,
            Some("s_xor_b32") => 1,
            _ => 0,
        };
        (i.enc == Enc::Sop2 && n > 0).then(|| (w >> 16 & 0x7f, w & 0xff, w >> 8 & 0xff, n))
    };
    // Between the XORs, `a` holds a ^ b: nothing may name it. `b` keeps its value until the
    // middle XOR and holds the old `a` after it (the states are exchanged there), so it may be
    // read but not written.
    let names = |i: &Inst, r: u32| {
        let w = i.w[0];
        match i.enc {
            Enc::Sop1 | Enc::Sop2 | Enc::Sopc | Enc::Sopk => [w >> 16 & 0x7f, w & 0xff, w >> 8 & 0xff].iter().any(|&f| f == r || f == r + 1),
            Enc::Smem => (i.f(12, 6)..i.f(12, 6) + 16).contains(&r),
            // Vector destinations are not scalar registers; only scalar destinations count.
            Enc::Vop3 => {
                let sd = i.op < 256 || crate::isa_ops::VOP3B_OPS.contains(&i.op) || matches!(i.name(), Some("v_readlane_b32" | "v_readfirstlane_b32"));
                [i.f(40, 32), i.f(49, 41), i.f(58, 50)].contains(&r) || (sd && (i.f(7, 0) == r || i.f(14, 8) == r))
            }
            Enc::Vop1 | Enc::Vop2 | Enc::Vopc => i.f(8, 0) == r || (i.name() == Some("v_readfirstlane_b32") && i.f(24, 17) == r),
            _ => false,
        }
    };
    let mut out = HashMap::new();
    let mut used = std::collections::HashSet::new();
    let pair = |d: u32, s0: u32, s1: u32, o: u32| (s0 == d && s1 == o) || (s1 == d && s0 == o);
    for k1 in 0..code.len() {
        let Some((a, p0, p1, n)) = x(&code[k1]) else { continue };
        let b = if p0 == a { p1 } else if p1 == a { p0 } else { continue };
        if a == b || used.contains(&k1) {
            continue;
        }
        // The next two XORs on {a, b} within a short window, with nothing else naming a or b.
        let mut found = vec![k1];
        let mut want = b;
        for k in k1 + 1..(k1 + 32).min(code.len()) {
            match x(&code[k]) {
                Some((d, q0, q1, m)) if m == n && d == want && pair(d, q0, q1, if d == a { b } else { a }) => {
                    found.push(k);
                    if found.len() == 3 {
                        break;
                    }
                    want = a;
                }
                _ if names(&code[k], a) || names(&code[k], a + 1) || writes(&code[k], b) => break,
                _ => {}
            }
        }
        if found.len() == 3 {
            out.insert(found[0], None);
            out.insert(found[1], Some((a, b, n)));
            out.insert(found[2], None);
            used.extend(found);
        }
    }
    out
}

/// Does the instruction write scalar register r (as part of its destination)?
pub fn writes(i: &Inst, r: u32) -> bool {
    let w = i.w[0];
    let hit = |d: u32| d == r || d + 1 == r || d == r + 1;
    match i.enc {
        Enc::Sop1 | Enc::Sop2 | Enc::Sopk => hit(w >> 16 & 0x7f),
        Enc::Smem => (i.f(12, 6)..i.f(12, 6) + 16).contains(&r),
        Enc::Vop3 => (i.op < 256 && hit(i.f(7, 0))) || (crate::isa_ops::VOP3B_OPS.contains(&i.op) && hit(i.f(14, 8))) || (i.name() == Some("v_readlane_b32") && hit(i.f(7, 0))),
        Enc::Vop1 => i.name() == Some("v_readfirstlane_b32") && hit(i.f(24, 17)),
        Enc::Vopc => r == VCC || r == VCC + 1,
        _ => false,
    }
}

/// Comparisons (s_cmp_*_u64) whose source register holds 0 or -1 from an s_mov_b64 a few
/// straight-line instructions back: offset of the comparison -> those registers.
fn constant_sources(code: &[Inst]) -> HashMap<u32, Vec<u32>> {
    let mut out: HashMap<u32, Vec<u32>> = HashMap::new();
    for (k, i) in code.iter().enumerate() {
        if !(i.enc == Enc::Sopc && matches!(i.name(), Some("s_cmp_eq_u64" | "s_cmp_lg_u64"))) {
            continue;
        }
        for r in [i.w[0] & 0xff, i.w[0] >> 8 & 0xff] {
            for j in (k.saturating_sub(16)..k).rev() {
                let c = &code[j];
                if c.enc == Enc::Sop1 && c.name() == Some("s_mov_b64") && (c.w[0] >> 16 & 0x7f) == r {
                    if matches!(c.w[0] & 0xff, 128 | 193) {
                        out.entry(i.off).or_default().push(r);
                    }
                    break;
                }
                if writes(c, r) || c.branch_target().is_some() || c.enc == Enc::Sopp && matches!(c.op, 1 | 2 | 27 | 30) {
                    break;
                }
            }
        }
    }
    out
}

/// Exchange the states of two scalar registers or pairs (a swap is a copy, class (i)).
fn swap(m: &mut [bool], a: u32, b: u32, n: u32, u: &mut Uses) {
    if a + n <= 128 && b + n <= 128 {
        if m[a as usize] || m[b as usize] {
            u.control += 1;
        }
        for o in 0..n {
            m.swap((a + o) as usize, (b + o) as usize);
        }
        m[EXEC as usize] = true;
        m[EXEC as usize + 1] = true;
    }
}

/// Source count of a VOP3/VOP3P instruction (RDNA 2 opcode ranges: 0-255 compares, 256-319
/// VOP2, 320-383 VOP3-only, 384-511 VOP1, then VOP3-only; VOP3-only operations mostly have
/// three sources).
fn vop3_sources(i: &Inst, name: &str) -> usize {
    const TWO: &[&str] = &[
        "v_bfm_b32", "v_bcnt_u32_b32", "v_mbcnt_lo_u32_b32", "v_mbcnt_hi_u32_b32", "v_ldexp_f32", "v_ldexp_f64", "v_lshlrev_b64", "v_lshrrev_b64", "v_ashrrev_i64",
        "v_mul_lo_u32", "v_mul_hi_u32", "v_mul_hi_i32", "v_mul_f64", "v_add_f64", "v_max_f64", "v_min_f64", "v_readlane_b32", "v_writelane_b32", "v_cvt_pknorm_i16_f32",
        "v_cvt_pknorm_u16_f32", "v_cvt_pk_u16_u32", "v_cvt_pk_i16_i32", "v_trig_preop_f64", "v_pack_b32_f16", "v_add_nc_u16", "v_sub_nc_u16", "v_mul_lo_u16", "v_lshlrev_b16",
        "v_lshrrev_b16", "v_ashrrev_i16", "v_max_u16", "v_max_i16", "v_min_u16", "v_min_i16", "v_add_nc_i16", "v_sub_nc_i16", "v_add_nc_i32", "v_sub_nc_i32", "v_add_co_u32", "v_sub_co_u32", "v_subrev_co_u32",
    ];
    if i.enc == Enc::Vop3p {
        return if ["fma", "mad", "dot"].iter().any(|p| name.contains(p)) { 3 } else { 2 };
    }
    match i.op {
        0..=255 => 2,
        256..=319 => match name {
            "v_cndmask_b32" | "v_add_co_ci_u32" | "v_sub_co_ci_u32" | "v_subrev_co_ci_u32" => 3,
            _ => 2,
        },
        384..=511 => 1,
        _ if TWO.contains(&name) => 2,
        _ => 3,
    }
}

/// The inline-constant lane of a v_readlane/v_writelane.
fn lane(i: &Inst) -> Option<u32> {
    let c = i.f(49, 41);
    (128..=192).contains(&c).then(|| c - 128)
}

/// Vector registers a VALU instruction reads and writes.
pub(crate) fn vgprs(i: &Inst) -> (Vec<u32>, Vec<u32>) {
    let (mut r, mut w) = (Vec::new(), Vec::new());
    let src = |r: &mut Vec<u32>, c: u32| {
        if c >= 256 {
            r.push(c - 256);
        }
    };
    let name = i.name();
    match i.enc {
        Enc::Vop1 | Enc::Vop2 | Enc::Vopc => {
            let s0 = i.f(8, 0);
            // DPP source 0 is a vector register; SDWA's is one unless its S0 flag (bit 55) is set.
            let sdwa_scalar = s0 == 0xf9 && i.f(55, 55) == 1;
            src(&mut r, if matches!(s0, 0xe9 | 0xea | 0xf9 | 0xfa) && !sdwa_scalar { 256 + i.f(39, 32) } else { s0 });
            if i.enc != Enc::Vop1 {
                r.push(i.f(16, 9));
            }
            if i.enc != Enc::Vopc && name != Some("v_readfirstlane_b32") && name != Some("v_nop") {
                w.push(i.f(24, 17));
            }
        }
        Enc::Vop3 | Enc::Vop3p => {
            if !name.is_some_and(|n| n.starts_with("v_interp_")) {
                src(&mut r, i.f(40, 32));
            }
            src(&mut r, i.f(49, 41));
            src(&mut r, i.f(58, 50));
            // Compares and lane reads write a scalar destination.
            if !(i.enc == Enc::Vop3 && (i.op < 256 || matches!(name, Some("v_readlane_b32" | "v_readfirstlane_b32")))) {
                w.push(i.f(7, 0));
            }
        }
        _ => {}
    }
    // 64-bit operations name the first register of a pair. Destinations: every 64-bit result
    // (over-marking a write is harmless here). Sources: only operands known to be 64-bit.
    let n = name.unwrap_or("");
    let cvt_to_32 = n.starts_with("v_cvt_") && !n.starts_with("v_cvt_f64_");
    if n.contains("64") && !cvt_to_32 && n != "v_frexp_exp_i32_f64" {
        if let Some(&d) = w.first() {
            w.push(d + 1);
        }
    }
    let pair_srcs: Vec<usize> = if n.ends_with("_f64") && !n.starts_with("v_cvt_f64_") {
        (0..r.len()).collect()
    } else if matches!(n, "v_lshlrev_b64" | "v_lshrrev_b64" | "v_ashrrev_i64") {
        vec![r.len().saturating_sub(1)]
    } else {
        vec![]
    };
    for k in pair_srcs {
        if let Some(&v) = r.get(k) {
            r.push(v + 1);
        }
    }
    (r, w)
}

/// Must-be-mask state of each scalar register on entry to each instruction: a forward
/// dataflow over the control-flow graph, joined by AND (a live value is the same variable on
/// every incoming path, so it is a mask on all of them or on none; a register that is a mask
/// on one path only holds a dead value there). Then every use is classed with the state that
/// reaches it.
pub fn classify(code: &[Inst]) -> Uses {
    let slots = spill_slots(code);
    let swaps = xor_swaps(code);
    let consts = constant_sources(code);
    let written: BTreeSet<(u32, u32)> = code
        .iter()
        .filter(|i| i.enc == Enc::Vop3 && i.name() == Some("v_writelane_b32"))
        .filter_map(|i| lane(i).map(|l| (i.f(7, 0), l)))
        .collect();
    let reads: Vec<Option<u32>> = code
        .iter()
        .filter(|i| i.enc == Enc::Vop3 && i.name() == Some("v_readlane_b32"))
        .filter(|i| match lane(i) {
            Some(l) => i.f(40, 32) < 256 || !written.contains(&(i.f(40, 32) - 256, l)),
            None => true,
        })
        .map(lane)
        .collect();
    let lane_reads = reads.len() as u32;
    let lane_reads_upper = reads.iter().filter(|l| l.is_none_or(|l| l >= 32)).count() as u32;
    let width = 128 + slots.len();
    if code.is_empty() {
        return Uses::default();
    }
    let mut start = vec![false; width];
    // vcc is an ordinary register pair until a compare or carry writes a mask into it.
    for r in [EXEC, EXEC + 1] {
        start[r as usize] = true;
    }
    let apply = |m: &mut Vec<bool>, k: usize, u: &mut Uses| match swaps.get(&k) {
        Some(Some((a, b, w))) => swap(m, *a, *b, *w, u),
        Some(None) => {}
        None => step(m, &code[k], &slots, &consts, u),
    };
    let pass = |all_paths: bool| {
        let entry = flow(code, &start, all_paths, |m, k| apply(m, k, &mut Uses::default()));
        let mut u = Uses::default();
        for k in 0..code.len() {
            // Code reached by no edge (only by computed jumps) starts from the entry state.
            let mut m = entry[k].clone().unwrap_or_else(|| start.clone());
            apply(&mut m, k, &mut u);
        }
        u
    };
    let mut u = pass(true);
    let may = pass(false);
    let must: BTreeSet<u32> = u.data_at.iter().copied().collect();
    u.maybe_at = may.data_at.iter().copied().filter(|o| !must.contains(o)).collect();
    u.maybe_data = u.maybe_at.len() as u32;
    u.maybe_ops = may.data_ops.difference(&u.data_ops).cloned().collect();
    u.lane_reads = lane_reads;
    u.lane_reads_upper = lane_reads_upper;
    u
}

/// Successors of instruction k: its branch target and its fall-through (`index`: offset -> k).
/// No successor after s_endpgm (and variants), s_branch fall-through, or s_setpc; computed
/// jumps (s_setpc/s_swappc targets) are not followed.
pub fn successors(code: &[Inst], index: &HashMap<u32, usize>, k: usize) -> Vec<usize> {
    let i = &code[k];
    let mut succ = Vec::new();
    if let Some(t) = i.branch_target() {
        succ.extend(index.get(&t).copied());
    }
    let falls = !(i.enc == Enc::Sopp && matches!(i.op, 1 | 2 | 27 | 30)) && !(i.enc == Enc::Sop1 && i.op == 32);
    if falls && k + 1 < code.len() && code[k + 1].off == i.off + i.len() {
        succ.push(k + 1);
    }
    succ
}

/// Forward dataflow: the state on entry to each instruction. `all_paths` joins by AND
/// (a register is a mask where it is one on every incoming path), otherwise by OR.
fn flow(code: &[Inst], start: &[bool], all_paths: bool, mut apply: impl FnMut(&mut Vec<bool>, usize)) -> Vec<Option<Vec<bool>>> {
    let index: HashMap<u32, usize> = code.iter().enumerate().map(|(k, i)| (i.off, k)).collect();
    let mut entry: Vec<Option<Vec<bool>>> = vec![None; code.len()];
    entry[0] = Some(start.to_vec());
    let mut work = vec![0usize];
    while let Some(k) = work.pop() {
        let mut m = entry[k].clone().unwrap();
        apply(&mut m, k);
        for s in successors(code, &index, k) {
            let merged = match &entry[s] {
                None => Some(m.clone()),
                Some(old) => {
                    let x: Vec<bool> = old.iter().zip(&m).map(|(a, b)| if all_paths { a & b } else { a | b }).collect();
                    (x != *old).then_some(x)
                }
            };
            if let Some(x) = merged {
                entry[s] = Some(x);
                work.push(s);
            }
        }
    }
    entry
}

/// Scalar registers an instruction reads through its source fields.
pub fn scalar_sources(i: &Inst) -> Vec<u32> {
    let w = i.w[0];
    let f: Vec<u32> = match i.enc {
        Enc::Sop1 => vec![w & 0xff],
        Enc::Sop2 | Enc::Sopc => vec![w & 0xff, w >> 8 & 0xff],
        Enc::Vop1 | Enc::Vop2 | Enc::Vopc => vec![i.f(8, 0)],
        Enc::Vop3 | Enc::Vop3p => vec![i.f(40, 32), i.f(49, 41), i.f(58, 50)],
        Enc::Smem => vec![i.f(12, 6)],
        _ => vec![],
    };
    f.into_iter().filter(|&c| sgpr(c).is_some()).collect()
}

/// The writes of scalar register r that reach the instruction at `off` (searching back
/// along every path to the nearest write), for checking a use by hand.
pub fn reaching_writes(code: &[Inst], off: u32, r: u32) -> Vec<u32> {
    let index: HashMap<u32, usize> = code.iter().enumerate().map(|(k, i)| (i.off, k)).collect();
    let mut preds = vec![Vec::new(); code.len()];
    for k in 0..code.len() {
        for s in successors(code, &index, k) {
            preds[s].push(k);
        }
    }
    let Some(&at) = index.get(&off) else { return Vec::new() };
    let mut seen = vec![false; code.len()];
    let mut work = preds[at].clone();
    let mut out = BTreeSet::new();
    while let Some(k) = work.pop() {
        if std::mem::replace(&mut seen[k], true) {
            continue;
        }
        if writes(&code[k], r) {
            out.insert(code[k].off);
        } else if k == 0 {
            // Back at the start without a write: the value comes from the program's inputs.
            out.insert(u32::MAX);
        } else {
            work.extend(preds[k].iter().copied());
        }
    }
    out.into_iter().collect()
}

fn step(mask: &mut [bool], i: &Inst, slots: &HashMap<(u32, u32), usize>, consts: &HashMap<u32, Vec<u32>>, u: &mut Uses) {
    let is_mask = |m: &[bool], c: u32| sgpr(c).is_some_and(|r| m[r as usize]);
    {
        let name = i.name().unwrap_or("?");
        let wide = name.ends_with("_b64") || name.ends_with("_u64") || name.ends_with("_i64");
        let set = |m: &mut [bool], d: u32, v: bool| {
            if d < 128 {
                m[d as usize] = v;
                if wide && d < 127 {
                    m[d as usize + 1] = v;
                }
            }
        };
        match i.enc {
            Enc::Sop1 | Enc::Sop2 | Enc::Sopc | Enc::Sopk => {
                let w = i.w[0];
                let (d, srcs): (Option<u32>, Vec<u32>) = match i.enc {
                    Enc::Sop2 => (Some(w >> 16 & 0x7f), vec![w & 0xff, w >> 8 & 0xff]),
                    Enc::Sop1 => (Some(w >> 16 & 0x7f), vec![w & 0xff]),
                    Enc::Sopc => (None, vec![w & 0xff, w >> 8 & 0xff]),
                    // SOPK: s_cmpk_* only reads its register; s_addk/s_mulk read and write it.
                    _ if name.starts_with("s_cmpk_") => (None, vec![w >> 16 & 0x7f]),
                    _ if matches!(name, "s_addk_i32" | "s_mulk_i32") => (Some(w >> 16 & 0x7f), vec![w >> 16 & 0x7f]),
                    _ => (Some(w >> 16 & 0x7f), vec![]),
                };
                let ms: Vec<bool> = srcs.iter().map(|&c| is_mask(mask, c)).collect();
                let any = ms.iter().any(|&x| x);
                let consts_ok = srcs.iter().all(|&c| is_mask(mask, c) || matches!(c, 128 | 193) || sgpr(c).is_some());
                let logic = ["s_and_", "s_or_", "s_xor_", "s_andn2_", "s_orn2_", "s_nand_", "s_nor_", "s_xnor_", "s_not_", "s_mov_", "s_cmov_", "s_cselect_", "s_andn1_", "s_orn1_"];
                let is_logic = logic.iter().any(|p| name.starts_with(p)) && !name.contains("saveexec") && !name.contains("wrexec");
                if name.contains("saveexec") || name.contains("wrexec") {
                    u.control += 1;
                    set(mask, d.unwrap(), true);
                    mask[EXEC as usize] = true;
                } else if name.starts_with("s_wqm_") || name.starts_with("s_quadmask_") {
                    if any {
                        u.quad += 1;
                    }
                    set(mask, d.unwrap(), any);
                } else if is_logic {
                    if any {
                        if consts_ok {
                            u.control += 1;
                            if srcs.iter().any(|&c| sgpr(c).is_some() && !is_mask(mask, c)) {
                                u.mask_with_data += 1;
                            }
                        } else {
                            u.data += 1;
                            u.data_at.push(i.off);
                            u.data_ops.insert(format!("{name} with a partial constant"));
                        }
                    }
                    if let Some(d) = d {
                        set(mask, d, any || d == EXEC);
                    }
                } else if i.enc == Enc::Sopc && (name.starts_with("s_cmp_eq_u64") || name.starts_with("s_cmp_lg_u64") || name.starts_with("s_cmp_eq_u32") || name.starts_with("s_cmp_lg_u32")) {
                    if any {
                        // Whole-mask equality (zero, all, another mask): a uniformity test.
                        let konst = |c: u32| matches!(c, 128 | 193) || consts.get(&i.off).is_some_and(|v| v.contains(&c));
                        if srcs.iter().all(|&c| is_mask(mask, c) || konst(c)) {
                            u.control += 1;
                            if name.ends_with("_u32") {
                                u.half_tests += 1;
                            }
                        } else {
                            u.data += 1;
                            u.data_at.push(i.off);
                            u.data_ops.insert(format!("{name} against a value"));
                        }
                    }
                } else {
                    if any {
                        u.data += 1;
                    u.data_at.push(i.off);
                        u.data_ops.insert(name.to_string());
                    }
                    if let Some(d) = d {
                        set(mask, d, false);
                    }
                }
            }
            Enc::Vopc => {
                // e32 compares write vcc (v_cmpx: exec); sources are lane values.
                if is_mask(mask, i.f(8, 0)) {
                    u.data += 1;
                    u.data_at.push(i.off);
                    u.data_ops.insert(format!("{name} reading a mask"));
                }
                // SDWA with SD set names the destination pair instead of vcc.
                let d = if i.ext == crate::isa::Ext::Sdwa && i.f(47, 47) == 1 { i.f(46, 40) } else { VCC };
                if !name.starts_with("v_cmpx") && d < 127 {
                    mask[d as usize] = true;
                    mask[d as usize + 1] = true;
                }
            }
            Enc::Vop3 if name == "v_writelane_b32" && lane(i).is_some() => {
                // Spill of a scalar register into a slot lane: a copy.
                let m = is_mask(mask, i.f(40, 32));
                if m {
                    u.control += 1;
                }
                mask[slots[&(i.f(7, 0), lane(i).unwrap())]] = m;
            }
            Enc::Vop3 if name == "v_readlane_b32" && i.f(40, 32) >= 256 && lane(i).is_some() => {
                // Refill from a slot lane: the register gets the slot's state.
                let d = i.f(7, 0);
                if d < 128 {
                    mask[d as usize] = mask[slots[&(i.f(40, 32) - 256, lane(i).unwrap())]];
                }
            }
            Enc::Vop1 if name == "v_nop" => {}
            Enc::Vop1 | Enc::Vop2 | Enc::Vop3 | Enc::Vop3p => {
                let (reads, writes) = vgprs(i);
                let holds = |m: &[bool], v: u32| slots.iter().any(|(&(r, _), &k)| r == v && m[k]);
                if reads.iter().any(|&v| holds(mask, v)) {
                    u.data += 1;
                    u.data_at.push(i.off);
                    u.data_ops.insert(format!("{name} reading a spilled mask as lane data"));
                }
                for v in writes {
                    for (&(r, _), &k) in slots {
                        if r == v {
                            mask[k] = false;
                        }
                    }
                }
                let srcs: Vec<u32> = match i.enc {
                    Enc::Vop1 | Enc::Vop2 => vec![i.f(8, 0)],
                    // VOP3 interpolation: src0 is an attribute and channel, not a register.
                    _ if name.starts_with("v_interp_") => vec![i.f(49, 41), i.f(58, 50)],
                    // Unused source fields are 0, which would read as s0: count only the
                    // sources the operation has.
                    _ => {
                        let all = [i.f(40, 32), i.f(49, 41), i.f(58, 50)];
                        all[..vop3_sources(i, name)].to_vec()
                    }
                };
                let sel_ok = |k: usize| match name {
                    // per-lane select or carry-in from a mask
                    "v_cndmask_b32" | "v_add_co_ci_u32" | "v_sub_co_ci_u32" | "v_subrev_co_ci_u32" | "v_div_fmas_f32" | "v_div_fmas_f64" => k == 2,
                    _ => false,
                };
                for (k, &c) in srcs.iter().enumerate() {
                    if is_mask(mask, c) {
                        if sel_ok(k) {
                            u.control += 1;
                        } else {
                            u.data += 1;
                            u.data_at.push(i.off);
                            u.data_ops.insert(name.to_string());
                        }
                    }
                }
                // e32 carry ops write their carry-out mask to vcc.
                if i.enc == Enc::Vop2 && matches!(name, "v_add_co_ci_u32" | "v_sub_co_ci_u32" | "v_subrev_co_ci_u32") {
                    mask[VCC as usize] = true;
                    mask[VCC as usize + 1] = true;
                }
                // VOP3 compares (op < 256) and VOP3B ops write a mask into an SGPR pair.
                if i.enc == Enc::Vop3 {
                    let sd = if i.op < 256 { Some(i.f(7, 0)) } else if crate::isa_ops::VOP3B_OPS.contains(&i.op) { Some(i.f(14, 8)) } else { None };
                    if let Some(sd) = sd.filter(|&r| r < 127) {
                        mask[sd as usize] = true;
                        mask[sd as usize + 1] = true;
                    }
                }
                // v_readlane/readfirstlane write an SGPR with lane data.
                if matches!(name, "v_readlane_b32" | "v_readfirstlane_b32") {
                    let d = if i.enc == Enc::Vop1 { i.f(24, 17) } else { i.f(7, 0) };
                    if d < 128 {
                        mask[d as usize] = false;
                    }
                }
            }
            Enc::Smem => {
                // A mask stored, or a mask register overwritten by a load.
                let sdata = i.f(12, 6);
                if name.starts_with("s_store") && is_mask(mask, sdata) {
                    u.data += 1;
                    u.data_at.push(i.off);
                    u.data_ops.insert(name.to_string());
                } else if sdata < 128 {
                    let n = match i.op { 0 | 8 => 1, 1 | 9 => 2, 2 | 10 => 4, 3 | 11 => 8, 4 | 12 => 16, 36 | 37 => 2, _ => 0 };
                    for r in sdata..(sdata + n).min(128) {
                        if r != EXEC && r != EXEC + 1 {
                            mask[r as usize] = false;
                        }
                    }
                }
            }
            _ => {}
        }
        // Exec stays a mask whatever was written to it.
        mask[EXEC as usize] = true;
        mask[EXEC as usize + 1] = true;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Synthetic RDNA 2 encodings (field layouts from the ISA guide).
    fn sop1(op: u32, d: u32, s: u32) -> Vec<u32> {
        vec![0xbe80_0000 | d << 16 | op << 8 | s]
    }
    fn sop2(op: u32, d: u32, a: u32, b: u32) -> Vec<u32> {
        vec![0x8000_0000 | op << 23 | d << 16 | b << 8 | a]
    }
    fn vop3(op: u32, d: u32, s0: u32, s1: u32, s2: u32) -> Vec<u32> {
        vec![0xd400_0000 | op << 16 | d, s0 | s1 << 9 | s2 << 18]
    }
    fn v_add_f32(d: u32, s0: u32, v1: u32) -> Vec<u32> {
        vec![3 << 25 | d << 17 | v1 << 9 | s0]
    }
    const V: u32 = 256;
    const S_MOV_B64: u32 = 4;
    const S_BCNT1_B64: u32 = 16;
    const S_AND_SAVEEXEC_B64: u32 = 36;
    const S_OR_B64: u32 = 17;
    const S_XOR_B64: u32 = 19;
    const V_CMP_LT_F32: u32 = 1;
    const V_MBCNT_LO: u32 = 869;
    const V_WRITELANE: u32 = 865;
    const V_READLANE: u32 = 864;

    fn run(parts: &[Vec<u32>]) -> Uses {
        let mut w: Vec<u32> = parts.concat();
        w.extend([0xbf81_0000, crate::isa::S_CODE_END]);
        let code: Vec<u8> = w.iter().flat_map(|x| x.to_le_bytes()).collect();
        classify(&crate::isa::decode(&code).unwrap())
    }

    #[test]
    fn control_flow_only_is_class_i() {
        let u = run(&[
            vop3(V_CMP_LT_F32, 4, V, V + 1, 0),
            sop1(S_AND_SAVEEXEC_B64, 2, 4),
            vec![0xbf88_0001], // s_cbranch_execz over one instruction
            v_add_f32(0, V, 1),
            sop2(S_OR_B64, EXEC, EXEC, 2),
        ]);
        assert_eq!((u.data, u.quad), (0, 0));
        assert!(u.control >= 2);
    }

    #[test]
    fn counting_lanes_of_a_mask_is_class_iii() {
        let u = run(&[sop1(S_BCNT1_B64, 0, EXEC)]);
        assert_eq!(u.data, 1);
        assert!(u.data_ops.contains("s_bcnt1_i32_b64"));
        // v_mbcnt of exec counts lanes below: (iii). Of -1 it is the lane id: not a mask use.
        assert_eq!(run(&[vop3(V_MBCNT_LO, 0, EXEC, 128, 0)]).data, 1);
        assert_eq!(run(&[vop3(V_MBCNT_LO, 0, 193, 128, 0)]).data, 0);
    }

    #[test]
    fn vcc_is_a_mask_only_after_a_compare() {
        // vcc loaded with data and read as a float: not a mask use.
        assert_eq!(run(&[sop1(S_MOV_B64, VCC, 8), v_add_f32(0, VCC, 1)]).data, 0);
        // An e32 compare writes a mask to vcc; reading it as a float is (iii).
        assert_eq!(run(&[vec![0x7c02_0000 | 1 << 9 | V], v_add_f32(0, VCC, 1)]).data, 1);
    }

    #[test]
    fn xor_swap_moves_the_mask() {
        let swap = [sop2(S_XOR_B64, 4, 4, 8), sop2(S_XOR_B64, 8, 8, 4), sop2(S_XOR_B64, 4, 4, 8)];
        let mut p = vec![vop3(V_CMP_LT_F32, 4, V, V + 1, 0)];
        p.extend(swap.iter().cloned());
        p.push(v_add_f32(0, 4, 1)); // s4 now holds the old s8: data
        assert_eq!(run(&p).data, 0);
        p.push(sop1(S_BCNT1_B64, 0, 8)); // s8 now holds the mask
        assert_eq!(run(&p).data, 1);
    }

    #[test]
    fn spill_to_a_vector_lane_is_a_copy() {
        let mut p = vec![
            sop1(S_MOV_B64, 2, EXEC),
            vop3(V_WRITELANE, 5, 2, 128, 0),
            vop3(V_WRITELANE, 5, 3, 129, 0),
            vop3(V_READLANE, 6, V + 5, 128, 0),
            vop3(V_READLANE, 7, V + 5, 129, 0),
            sop1(S_MOV_B64, EXEC, 6),
        ];
        let u = run(&p);
        assert_eq!((u.data, u.lane_reads), (0, 0));
        // Reading the slot register as lane data is (iii).
        p.push(v_add_f32(0, V + 5, 1));
        assert_eq!(run(&p).data, 1);
    }

    #[test]
    fn a_register_that_is_a_mask_on_one_path_only_is_not_one_after_the_join() {
        let u = run(&[
            sop1(S_MOV_B64, 4, 8), // s4 = data
            vec![0xbf84_0002],     // s_cbranch_scc0 over the next two words
            vop3(V_CMP_LT_F32, 4, V, V + 1, 0),
            v_add_f32(0, 4, 1), // after the join: s4 is not a mask on every path
        ]);
        assert_eq!(u.data, 0);
    }
}
