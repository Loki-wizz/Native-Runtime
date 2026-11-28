//! The oracle: run a program on synthetic lanes and record, per lane, the vector instructions
//! it ran with its exec bit set (and the mask bits those read). Two ways of running share one
//! scalar semantics: the console's (one wave, exec and masks as N-bit values, every scalar
//! instruction runs whatever exec is) and the converted program's (each thread on its own, its
//! own copy of every scalar register, a mask register holding only its own bit).
//!
//! Instruction meanings are AMD's "RDNA 2 Instruction Set Architecture Reference Guide"
//! (2020-11-30), read for this module (lane A's own reading): S_{AND,OR,XOR,ANDN2,ORN2,NAND,
//! NOR,XNOR}_SAVEEXEC and S_{ANDN1,ORN1}_SAVEEXEC (D = old EXEC, EXEC = S0 op EXEC, SCC = new
//! EXEC != 0), S_ANDN1_WREXEC (EXEC = ~S0 & EXEC) and S_ANDN2_WREXEC (EXEC = S0 & ~EXEC) with
//! D = new EXEC; SOP2 bitwise ops and S_NOT (SCC = D != 0); S_MOV, S_CMOV, S_CSELECT; S_CMP_*,
//! S_CMPK_* (SIMM16 zero-extended for _U32), S_BITCMP*; S_ADD/SUB_U32 (SCC = carry), S_MIN/MAX
//! (SCC = S0 < S1 / S0 > S1), S_ADDK_I32 (SCC = overflow), S_BFM; V_CMPX writes EXEC only (VALU
//! compare table); S_CBRANCH_{SCC0,SCC1,VCCZ,VCCNZ,EXECZ,EXECNZ}, which in wave32 look at the low
//! 32 bits only. Inferred, not stated by the guide: a VOPC compare writing an SGPR mask leaves
//! 0 in the bits of inactive lanes (the guide says only that inactive threads write no result).
//!
//! Nothing is guessed about data: a value computed from constants is computed; any other value
//! is a hash of the instruction and its inputs, so both runs get the same value from the same
//! inputs. A vector compare's bit for a lane is a hash of (seed, instruction, lane, how many
//! times that lane ran it). A wave-uniform compare of data is a hash bit of its inputs.

use super::ops::*;
use crate::isa::{Enc, Inst};

pub fn mix(mut h: u64, x: u64) -> u64 {
    h ^= x.wrapping_add(0x9e37_79b9_7f4a_7c15).wrapping_add(h << 6).wrapping_add(h >> 2);
    h = (h ^ (h >> 31)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    h ^ (h >> 29)
}

/// Scalar register file: sgprs 0-105, vcc 106-107, m0 124, exec 126-127; `known` = computed
/// from constants (else a hash), scc with its own flag.
#[derive(Clone)]
pub struct Regs {
    pub v: [u32; 128],
    pub known: [bool; 128],
    pub scc: bool,
    pub scc_known: bool,
}

impl Regs {
    pub fn new(seed: u64) -> Regs {
        // Inputs (user SGPRs, the dispatch's ids): data, by register.
        let mut v = [0u32; 128];
        for (r, x) in v.iter_mut().enumerate() {
            *x = mix(seed ^ 0x1111, r as u64) as u32;
        }
        Regs { v, known: [false; 128], scc: false, scc_known: true }
    }
}

/// An operand's value (32 or 64 bits) and whether it is known.
fn read(r: &Regs, c: u32, i: &Inst, w64: bool) -> (u64, bool) {
    let k = |x: i64| (if w64 { x as u64 } else { x as u32 as u64 }, true);
    match c {
        0..=127 => {
            let c = c as usize;
            if w64 && c < 127 {
                (r.v[c] as u64 | (r.v[c + 1] as u64) << 32, r.known[c] && r.known[c + 1])
            } else {
                (r.v[c] as u64, r.known[c])
            }
        }
        128..=192 => k((c - 128) as i64),
        193..=208 => k(-((c - 192) as i64)),
        240..=248 => {
            let f = [0x3f00_0000u32, 0xbf00_0000, 0x3f80_0000, 0xbf80_0000, 0x4000_0000, 0xc000_0000, 0x4080_0000, 0xc080_0000, 0x3e22_f983][(c - 240) as usize];
            (f as u64, true)
        }
        253 => (r.scc as u64, r.scc_known),
        255 => (i.lit.unwrap_or(0) as u64, true),
        _ => (0, true),
    }
}

fn write(r: &mut Regs, d: u32, x: u64, known: bool, w64: bool) {
    let d = d as usize;
    if d >= 128 || d == 125 {
        return;
    }
    r.v[d] = x as u32;
    r.known[d] = known;
    if w64 && d < 127 {
        r.v[d + 1] = (x >> 32) as u32;
        r.known[d + 1] = known;
    }
}

/// What a scalar instruction did, for the callers' exec and scc bookkeeping.
pub struct Done {
    /// scc now holds whether a mask result is nonzero (a lane test, not data).
    pub scc_from_mask: bool,
}

fn bitwise(base: &str, a: u64, b: u64) -> Option<u64> {
    Some(match base {
        "and" => a & b,
        "or" => a | b,
        "xor" => a ^ b,
        "andn2" => a & !b,
        "orn2" => a | !b,
        "nand" => !(a & b),
        "nor" => !(a | b),
        "xnor" => !(a ^ b),
        _ => return None,
    })
}

/// Run one scalar (SALU, SMEM) instruction. `k` is its index (for hashes). Exec is register
/// 126/127 like any other here; callers decide what an exec write means.
pub fn scalar(r: &mut Regs, i: &Inst, k: usize, seed: u64) -> Done {
    let n = name(i);
    let w = wide(i);
    // The destination's width (a 64-bit bit count is 32 bits).
    let wd = dst_wide(i);
    let mask = if wd { u64::MAX } else { u32::MAX as u64 };
    let opaque = |ins: &[u64]| ins.iter().fold(mix(seed, k as u64), |h, &x| mix(h, x));
    let mut done = Done { scc_from_mask: false };
    match i.enc {
        Enc::Smem => {
            let d = i.f(12, 6);
            let count = if n.contains("x16") { 16 } else if n.contains("x8") { 8 } else if n.contains("x4") { 4 } else if n.contains("x2") || n.contains("memtime") || n.contains("memrealtime") { 2 } else if n.contains("load") { 1 } else { 0 };
            let base = i.f(5, 0) * 2;
            let addr = read(r, base, i, true).0;
            for j in 0..count {
                write(r, d + j, opaque(&[addr, j as u64]), false, false);
            }
        }
        Enc::Sop1 if n.contains("saveexec") || n.contains("wrexec") => {
            let d = sdst(i).unwrap();
            let (s0, k0) = read(r, ssrc0(i), i, w);
            let (ex, kx) = read(r, EXEC, i, w);
            let op = n.trim_start_matches("s_").split('_').next().unwrap();
            let new = match op {
                "andn1" => !s0 & ex,
                "orn1" => !s0 | ex,
                "andn2" if n.contains("wrexec") => s0 & !ex,
                _ => bitwise(op, s0, ex).unwrap_or(0),
            } & mask;
            if n.contains("saveexec") {
                write(r, d, ex, kx, wd);
            }
            write(r, EXEC, new, k0 && kx, w);
            if n.contains("wrexec") {
                write(r, d, new, k0 && kx, wd);
            }
            r.scc = new != 0;
            r.scc_known = true;
            done.scc_from_mask = true;
        }
        Enc::Sop1 | Enc::Sop2 => {
            let d = sdst(i).unwrap();
            let (a, ka) = read(r, ssrc0(i), i, w);
            let (b, kb) = if i.enc == Enc::Sop2 { read(r, ssrc1(i), i, w && !n.contains("lshl") && !n.contains("lshr") && !n.contains("ashr") && !n.contains("bfe")) } else { (0, true) };
            let base = n.trim_start_matches("s_").rsplit_once('_').map(|x| x.0).unwrap_or("");
            let both = ka && kb;
            let set_scc = |r: &mut Regs, v: bool, known: bool| {
                r.scc = v;
                r.scc_known = known;
            };
            if let Some(x) = bitwise(base, a, b).filter(|_| i.enc == Enc::Sop2) {
                let x = x & mask;
                write(r, d, x, both, wd);
                set_scc(r, x != 0, both);
                done.scc_from_mask = true;
            } else {
                match base {
                    "mov" => write(r, d, a, ka, wd),
                    "cmov" => {
                        if r.scc {
                            write(r, d, a, ka, wd)
                        }
                    }
                    "not" => {
                        write(r, d, !a & mask, ka, wd);
                        set_scc(r, (!a & mask) != 0, ka);
                        done.scc_from_mask = true;
                    }
                    "cselect" => {
                        let x = if r.scc { a } else { b };
                        // The choice is made (scc has a value either way): the result is the
                        // chosen value, known when it is.
                        let kx = if r.scc { ka } else { kb };
                        write(r, d, x, kx, wd);
                    }
                    "bcnt0_i32" | "bcnt1_i32" if ka => {
                        // S_BCNT0/1_I32_B32/B64: D = the count of 0 / 1 bits; SCC = D != 0.
                        let x = if base == "bcnt1_i32" { a.count_ones() } else { (!a & mask).count_ones() } as u64;
                        write(r, d, x, true, false);
                        set_scc(r, x != 0, true);
                    }
                    "ff0_i32" | "ff1_i32" if ka => {
                        // S_FF0/1_I32_B32/B64: D = the first 0 / 1 bit from the LSB, or -1.
                        let v = if base == "ff1_i32" { a } else { !a & mask };
                        let x = if v == 0 { u32::MAX } else { v.trailing_zeros() } as u64;
                        write(r, d, x, true, false);
                    }
                    "wqm" => {
                        // S_WQM: each group of 4 bits becomes all ones when any is set.
                        let mut x = 0u64;
                        for q in 0..16 {
                            if a >> (q * 4) & 0xf != 0 {
                                x |= 0xf << (q * 4);
                            }
                        }
                        let x = x & mask;
                        write(r, d, x, ka, wd);
                        set_scc(r, x != 0, ka);
                        done.scc_from_mask = true;
                    }
                    "bfm" if both => {
                        let x = if w { ((1u64 << (a & 63)).wrapping_sub(1)) << (b & 63) } else { (((1u32 << (a & 31)).wrapping_sub(1)) << (b & 31)) as u64 };
                        write(r, d, x, true, wd);
                    }
                    "lshl" | "lshr" if both && w => {
                        // S_LSHL_B64 / S_LSHR_B64: 64 bits shifted by S1[5:0]; SCC = D != 0.
                        let x = if base == "lshl" { a.wrapping_shl(b as u32 & 63) } else { a.wrapping_shr(b as u32 & 63) };
                        write(r, d, x, true, true);
                        set_scc(r, x != 0, true);
                    }
                    "add" | "sub" | "mul" | "lshl" | "lshr" | "min" | "max" if both => {
                        let (a32, b32) = (a as u32, b as u32);
                        let (x, c) = match (base, n.ends_with("i32")) {
                            ("add", false) => { let (x, c) = a32.overflowing_add(b32); (x, c) }
                            ("add", true) => { let (x, c) = (a32 as i32).overflowing_add(b32 as i32); (x as u32, c) }
                            ("sub", false) => { let (x, c) = a32.overflowing_sub(b32); (x, c) }
                            ("sub", true) => { let (x, c) = (a32 as i32).overflowing_sub(b32 as i32); (x as u32, c) }
                            ("mul", _) => (a32.wrapping_mul(b32), false),
                            ("lshl", _) => (a32.wrapping_shl(b32 & 31), false),
                            ("lshr", _) => (a32.wrapping_shr(b32 & 31), false),
                            ("min", false) => (a32.min(b32), a32 < b32),
                            ("max", false) => (a32.max(b32), a32 > b32),
                            ("min", true) => ((a32 as i32).min(b32 as i32) as u32, (a32 as i32) < (b32 as i32)),
                            (_, _) => ((a32 as i32).max(b32 as i32) as u32, (a32 as i32) > (b32 as i32)),
                        };
                        write(r, d, x as u64, true, false);
                        if base != "mul" {
                            set_scc(r, if matches!(base, "lshl" | "lshr") { x != 0 } else { c }, true);
                        }
                    }
                    _ => {
                        // scc is an input only of the ops that read it (S_ADDC, S_SUBB).
                        let carry = if base == "addc" || base == "subb" { r.scc as u64 } else { 0 };
                        let x = opaque(&[a, b, carry]);
                        write(r, d, x & mask, false, wd);
                        // S_MUL_I32, S_MUL_HI, S_BFM, S_PACK leave scc (the guide); SOP1 only
                        // S_NOT, S_WQM, S_BCNT, S_QUADMASK, S_ABS write it.
                        let keeps = if i.enc == Enc::Sop2 {
                            matches!(base, "mul" | "mul_hi" | "bfm" | "cselect") || base.starts_with("pack")
                        } else {
                            !matches!(base, "not" | "wqm" | "bcnt0_i32" | "bcnt1_i32" | "quadmask" | "abs")
                        };
                        if !keeps {
                            set_scc(r, x >> 63 != 0, false);
                        }
                    }
                }
            }
        }
        Enc::Sopk => {
            let d = i.f(22, 16);
            let imm = i.f(15, 0) as u16;
            let (cur, kc) = read(r, d, i, false);
            match n {
                "s_movk_i32" => write(r, d, imm as i16 as i32 as u32 as u64, true, false),
                "s_addk_i32" => {
                    let (x, o) = (cur as u32 as i32).overflowing_add(imm as i16 as i32);
                    write(r, d, x as u32 as u64, kc, false);
                    r.scc = o;
                    r.scc_known = kc;
                }
                "s_mulk_i32" => write(r, d, (cur as u32).wrapping_mul(imm as i16 as i32 as u32) as u64, kc, false),
                "s_cmovk_i32" => {
                    if r.scc {
                        write(r, d, imm as i16 as i32 as u32 as u64, true, false)
                    }
                }
                _ if n.starts_with("s_cmpk_") => {
                    let signed = n.ends_with("i32");
                    let b = if signed { imm as i16 as i32 as u32 } else { imm as u32 };
                    let (v, kv) = compare(&n[7..9], cur as u32, b, signed, kc, seed, k);
                    r.scc = v;
                    r.scc_known = kv;
                }
                _ => {
                    // s_getreg and the rest: data.
                    if !n.starts_with("s_setreg") && !n.starts_with("s_waitcnt") && !n.starts_with("s_subvector") && !n.starts_with("s_version") && n != "s_call_b64" {
                        write(r, d, opaque(&[cur]), false, false);
                    }
                }
            }
        }
        Enc::Sopc => {
            let w = n.ends_with("u64");
            let (a, ka) = read(r, ssrc0(i), i, w);
            let (b, kb) = read(r, ssrc1(i), i, w);
            if n.starts_with("s_cmp_") {
                let op = &n[6..8];
                let (v, kv) = if w {
                    // Whole-mask equality (s_cmp_eq/lg_u64): exact when both are known.
                    let v = if op == "eq" { a == b } else { a != b };
                    if ka && kb { (v, true) } else { (mix(mix(seed, k as u64), a ^ b.rotate_left(7)) & 1 == 1, false) }
                } else {
                    compare(op, a as u32, b as u32, n.ends_with("i32"), ka && kb, seed ^ (a << 32 | b), k)
                };
                r.scc = v;
                r.scc_known = kv;
            } else {
                // s_bitcmp0/1: one bit of a value.
                let bit = (a >> (b & if w { 63 } else { 31 })) & 1 == 1;
                r.scc = if n.starts_with("s_bitcmp1") { bit } else { !bit };
                r.scc_known = ka && kb;
            }
        }
        _ => {}
    }
    done
}

/// A compare: exact on known values, else a hash bit of the inputs.
fn compare(op: &str, a: u32, b: u32, signed: bool, known: bool, seed: u64, k: usize) -> (bool, bool) {
    if !known {
        return (mix(mix(mix(seed, k as u64), a as u64), b as u64) & 1 == 1, false);
    }
    let (x, y) = if signed { (a as i32 as i64, b as i32 as i64) } else { (a as i64, b as i64) };
    let v = match op {
        "eq" => x == y,
        "lg" => x != y,
        "gt" => x > y,
        "ge" => x >= y,
        "lt" => x < y,
        "le" => x <= y,
        _ => false,
    };
    (v, true)
}

/// Is this a vector-unit (or memory, or export) instruction, run per lane under exec?
pub fn vector(i: &Inst) -> bool {
    !matches!(i.enc, Enc::Sop1 | Enc::Sop2 | Enc::Sopk | Enc::Sopc | Enc::Sopp | Enc::Smem)
}

/// The scalar register a vector instruction writes as a per-lane mask (compares and carries),
/// and whether it writes exec (v_cmpx).
pub fn vmask_dst(i: &Inst) -> Option<u32> {
    if let Some((x, d)) = vcmp(i) {
        return Some(if x { EXEC } else { d });
    }
    let n = name(i);
    match i.enc {
        Enc::Vop2 if matches!(i.op, 40 | 41 | 42) => Some(VCC),
        Enc::Vop3 if crate::isa_ops::VOP3B_OPS.contains(&i.op) || (256 + 40..=256 + 42).contains(&i.op) => Some(i.f(14, 8)),
        _ => {
            let _ = n;
            None
        }
    }
}

/// The scalar register a vector instruction writes as wave-uniform data (readlane,
/// readfirstlane).
pub fn vscalar_dst(i: &Inst) -> Option<u32> {
    match name(i) {
        "v_readfirstlane_b32" if i.enc == Enc::Vop1 => Some(i.f(24, 17)),
        "v_readfirstlane_b32" | "v_readlane_b32" => Some(i.f(7, 0)),
        _ => None,
    }
}

/// The mask register a vector instruction reads per lane (cndmask, carry-in), if any.
pub fn vmask_src(i: &Inst) -> Option<u32> {
    match (i.enc, i.op) {
        (Enc::Vop2, 1 | 40 | 41 | 42) => Some(VCC),
        (Enc::Vop3, 257 | 296 | 297 | 298) => Some(i.f(58, 50)),
        _ => None,
    }
}

/// One lane's record: (instruction index, the mask bit it read or 2).
pub type Trace = Vec<(u32, u8)>;

/// How a run ended.
#[derive(Debug, PartialEq, Eq, Clone, Copy)]
pub enum Ending {
    Ended,
    /// Ran out of steps (a loop the random outcomes kept going): not compared.
    Capped,
    /// Reached a test only the whole wave can answer (the graph check cannot follow it).
    Wave,
}

/// Lane l's bit of the mask held at register r (a pair in wave64).
pub fn bit(r: &Regs, reg: u32, l: u32) -> bool {
    let reg = (reg + l / 32) as usize;
    reg < 128 && r.v[reg] >> (l % 32) & 1 == 1
}
pub fn set_bit(r: &mut Regs, reg: u32, l: u32, b: bool) {
    let reg = (reg + l / 32) as usize;
    if reg < 128 {
        if b {
            r.v[reg] |= 1 << (l % 32);
        } else {
            r.v[reg] &= !(1 << (l % 32));
        }
        r.known[reg] = true;
    }
}

/// The mask bit a vector compare or carry gives every lane alike: one whose inputs are scalar
/// registers and constants only (no vector register, no per-lane mask), a function of their
/// values. The console's compiler branches on such a compare with s_cbranch_vccz; a bit drawn
/// per lane would make that skip look like it depends on the grouping.
pub fn uniform_bit(r: &Regs, i: &Inst, k: usize, seed: u64, n: u32) -> Option<bool> {
    if vmask_src(i).is_some() {
        return None;
    }
    let reads = super::regs::regs(i).0;
    if reads.iter().any(|&x| x >= 128 && x != SCC) {
        return None;
    }
    // The lane's n-th run of k too (not the lane's number): a loop whose compare reads the same
    // values each turn still ends, and lanes that ran it alike answer alike.
    Some(reads.iter().filter(|&&x| x < 128 && x != EXEC && x != EXEC + 1).fold(mix(mix(seed, k as u64 | 3 << 44), n as u64), |h, &x| mix(h, r.v[x as usize] as u64)) & 1 == 1)
}

/// A lane's compare result for its n-th run of instruction k.
pub fn lane_bit(seed: u64, k: usize, l: u32, n: u32) -> bool {
    mix(mix(mix(seed, k as u64 | 1 << 40), l as u64), n as u64) & 1 == 1
}

/// STRUCTURE_PATH=1: record every instruction run, for finding where two runs part.
pub fn paths() -> bool {
    static P: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *P.get_or_init(|| std::env::var_os("STRUCTURE_PATH").is_some())
}
thread_local! {
    /// (instruction, exec before it).
    pub static WAVE_PATH: std::cell::RefCell<Vec<(u32, u64)>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// STRUCTURE_TRACE=lane,reg: print reg (its whole value) and that lane.s bit of exec before each
/// instruction, in the wave ("W") and per thread ("T"), for finding where they part.
pub fn trace_at() -> Option<(u32, u32)> {
    static P: std::sync::OnceLock<Option<(u32, u32)>> = std::sync::OnceLock::new();
    *P.get_or_init(|| {
        let v = std::env::var("STRUCTURE_TRACE").ok()?;
        let (a, b) = v.split_once(',')?;
        Some((a.parse().ok()?, b.parse().ok()?))
    })
}

/// The console's run: one wave of `lanes` lanes from full exec.
pub fn wave(code: &[Inst], lanes: u32, seed: u64, cap: usize) -> (Vec<Trace>, Ending) {
    let index: std::collections::HashMap<u32, usize> = code.iter().enumerate().map(|(k, i)| (i.off, k)).collect();
    let mut r = Regs::new(seed);
    for l in 0..lanes {
        set_bit(&mut r, EXEC, l, true);
    }
    let mut traces = vec![Trace::new(); lanes as usize];
    // Runs of each instruction per lane, flat: lane * code.len() + instruction.
    let mut runs = vec![0u32; lanes as usize * code.len()];
    let mut pc = 0usize;
    // Lanes on only for a whole-wave section: their work there is not theirs.
    let mut helpers = 0u64;
    // Pixels a kill took out that whole-quad mode keeps on for their quad: helpers for good.
    let mut dead = 0u64;
    if paths() {
        WAVE_PATH.with(|p| p.borrow_mut().clear());
    }
    // Inside an opaque region (structure_opaque): (its first and last instruction, exec at its
    // entry).
    let mut region: Option<(usize, usize, u64)> = None;
    for _ in 0..cap {
        let Some(i) = code.get(pc) else { return (traces, Ending::Ended) };
        if paths() {
            let ex = (0..lanes).filter(|&l| bit(&r, EXEC, l)).fold(0u64, |m, l| m | 1 << l);
            WAVE_PATH.with(|p| p.borrow_mut().push((pc as u32, ex)));
        }
        let active = |r: &Regs, l: u32| bit(r, EXEC, l);
        if let Some((l, reg)) = trace_at() {
            eprintln!("W {:x} {:x} {}", i.off, if reg < 128 { r.v[reg as usize] as u64 } else { r.scc as u64 }, bit(&r, EXEC, l) as u8);
        }
        if let Some((first, last, ex)) = region {
            if pc < first || pc > last {
                let now = (0..lanes).filter(|&l| bit(&r, EXEC, l)).fold(0u64, |m, l| m | 1 << l);
                if now != ex {
                    super::OPAQUE_BAD.with(|b| b.set(Some(i.off)));
                }
                region = None;
            }
        }
        if region.is_none() {
            if let Some(last) = super::opaque_at(pc) {
                // One record per active lane where the region starts; none inside it.
                let ex = (0..lanes).filter(|&l| bit(&r, EXEC, l)).fold(0u64, |m, l| m | 1 << l);
                for l in 0..lanes {
                    if ex >> l & 1 == 1 && (helpers | dead) >> l & 1 == 0 {
                        traces[l as usize].push((pc as u32, 2));
                    }
                }
                region = Some((pc, last, ex));
            }
        }
        if ends(i) {
            return (traces, Ending::Ended);
        }
        if let Some((op, cond)) = branch(i) {
            let any = |r: &Regs, reg: u32| (0..lanes).any(|l| bit(r, reg, l));
            let taken = !cond || match op {
                SCC0 => !r.scc,
                SCC1 => r.scc,
                VCCZ => !any(&r, VCC),
                VCCNZ => any(&r, VCC),
                EXECZ => !any(&r, EXEC),
                _ => any(&r, EXEC),
            };
            pc = if taken { index[&i.branch_target().unwrap()] } else { pc + 1 };
            continue;
        }
        if vector(i) {
            let src = vmask_src(i);
            let dst = vmask_dst(i);
            let mut out = Vec::new();
            for l in 0..lanes {
                if !active(&r, l) {
                    if dst.is_some_and(|d| d != EXEC) {
                        out.push((l, false));
                    }
                    continue;
                }
                let b = src.map_or(2, |s| bit(&r, s, l) as u8);
                // A helper's runs are not the lane's own (the thread is off there): they get
                // bits of their own and leave the lane's count alone.
                let helper = (helpers | dead) >> l & 1 == 1;
                if !helper && region.is_none() {
                    traces[l as usize].push((pc as u32, b));
                }
                let n = &mut runs[l as usize * code.len() + pc];
                if !helper {
                    *n += 1;
                }
                if dst.is_some() {
                    let nn = if helper { *n + 1 + (1 << 30) } else { *n };
                    out.push((l, uniform_bit(&r, i, pc, seed, nn).unwrap_or_else(|| lane_bit(seed, pc, l, nn))));
                }
            }
            if let Some(d) = dst {
                if d == EXEC {
                    for (l, b) in out {
                        set_bit(&mut r, EXEC, l, b);
                    }
                } else {
                    for (l, b) in out {
                        set_bit(&mut r, d, l, b);
                    }
                }
            }
            if let Some(d) = vscalar_dst(i) {
                write(&mut r, d, mix(seed, pc as u64 | 2 << 40), false, false);
            }
        } else {
            let before: u64 = (0..lanes).filter(|&l| bit(&r, EXEC, l)).fold(0, |m, l| m | 1 << l);
            // S_WQM exec, S0: the lanes S0 has stay the real ones; the rest WQM turns on are
            // helpers.
            let real = if quad_helpers(i) && ssrc0(i) < 128 { (0..lanes).filter(|&l| bit(&r, ssrc0(i), l)).fold(0, |m, l| m | 1 << l) } else { before };
            scalar(&mut r, i, pc, seed);
            if quad_helpers(i) && ssrc0(i) != EXEC {
                let after: u64 = (0..lanes).filter(|&l| bit(&r, EXEC, l)).fold(0, |m, l| m | 1 << l);
                dead |= after & !real;
                helpers = 0;
            } else if whole_wave(i) || quad_helpers(i) {
                let after: u64 = (0..lanes).filter(|&l| bit(&r, EXEC, l)).fold(0, |m, l| m | 1 << l);
                helpers = after & !real;
            } else if writes_exec(i) {
                helpers = 0;
            }
        }
        if vector(i) && vmask_dst(i) == Some(EXEC) {
            helpers = 0;
        }
        pc += 1;
    }
    (traces, Ending::Capped)
}
