//! What the structurer needs to know of an instruction: which scalar registers it reads and
//! writes, whether it is a branch, a stop, an exec writer, and its operands' meaning. From the
//! RDNA 2 guide's microcode formats (chapter 13), as `isa` decodes them.

use crate::isa::{Enc, Inst};

pub const VCC: u32 = 106;
pub const EXEC: u32 = 126;
pub const SCC: u32 = 253;

/// Branch kinds (SOPP opcodes).
pub const S_BRANCH: u16 = 2;
pub const SCC0: u16 = 4;
pub const SCC1: u16 = 5;
pub const VCCZ: u16 = 6;
pub const VCCNZ: u16 = 7;
pub const EXECZ: u16 = 8;
pub const EXECNZ: u16 = 9;

pub fn name(i: &Inst) -> &'static str {
    i.name().unwrap_or("")
}

/// A branch with a target: (opcode, conditional).
pub fn branch(i: &Inst) -> Option<(u16, bool)> {
    (i.enc == Enc::Sopp && (2..=9).contains(&i.op)).then_some((i.op, i.op != S_BRANCH))
}

/// The wave ends here (s_endpgm and its forms).
pub fn ends(i: &Inst) -> bool {
    i.enc == Enc::Sopp && matches!(i.op, 1 | 27 | 30)
}

/// Control leaves by a computed address (s_setpc_b64, s_swappc_b64): s_getpc only reads.
pub fn computed_jump(i: &Inst) -> bool {
    i.enc == Enc::Sop1 && matches!(i.op, 32 | 33)
}

/// Debugger branches (s_cbranch_cdbg*): never taken in a shipped program, but refused by name.
pub fn debug_branch(i: &Inst) -> bool {
    i.enc == Enc::Sopp && (23..=26).contains(&i.op)
}

/// Scalar destination field of SOP1/SOP2/SOPK.
pub fn sdst(i: &Inst) -> Option<u32> {
    matches!(i.enc, Enc::Sop1 | Enc::Sop2 | Enc::Sopk).then(|| i.f(22, 16))
}

pub fn ssrc0(i: &Inst) -> u32 {
    i.f(7, 0)
}
pub fn ssrc1(i: &Inst) -> u32 {
    i.f(15, 8)
}

/// 64-bit scalar operation (by name).
pub fn wide(i: &Inst) -> bool {
    let n = name(i);
    n.ends_with("_b64") || n.ends_with("_u64") || n.ends_with("_i64")
}

/// Reads exec as data, not as the thread's activity: a bit count or scan of exec
/// (`s_bcnt1_i32_b64 s, exec` is WaveActiveCountBits(true); `s_ff1_i32_b64 s, exec` is the
/// first active lane, WaveIsFirstLane after `1 << it`). The lifter takes the wave's answer.
pub fn exec_as_data(i: &Inst) -> bool {
    let n = name(i);
    i.enc == Enc::Sop1 && (ssrc0(i) == EXEC) && (n.starts_with("s_bcnt") || n.starts_with("s_ff") || n.starts_with("s_flbit"))
}

/// Does it write a register pair? Bit counts and scans of 64-bit values give 32 bits
/// (S_BCNT*_I32_B64, S_FF*_I32_B64, S_FLBIT_I32_B64/I64).
pub fn dst_wide(i: &Inst) -> bool {
    let n = name(i);
    wide(i) && !(n.starts_with("s_bcnt") || n.starts_with("s_ff") || n.starts_with("s_flbit"))
}

/// A vector compare (VOPC, or its VOP3 form): (writes exec instead of a mask register, the
/// mask register it writes otherwise).
pub fn vcmp(i: &Inst) -> Option<(bool, u32)> {
    let n = name(i);
    if !n.starts_with("v_cmp") {
        return None;
    }
    let x = n.starts_with("v_cmpx");
    match i.enc {
        // VOPC SDWA (the guide's SDWAB form): SD (bit 47) set writes SDST (46:40), else vcc.
        Enc::Vopc if i.ext == crate::isa::Ext::Sdwa && i.f(47, 47) == 1 => Some((x, i.f(46, 40))),
        Enc::Vopc => Some((x, VCC)),
        Enc::Vop3 => Some((x, i.f(7, 0))),
        _ => None,
    }
}

/// An operand code as text: s5, vcc, exec, scc, a constant or a literal.
pub fn operand(c: u32, i: &Inst) -> String {
    match c {
        0..=105 => format!("s{c}"),
        106 => "vcc".into(),
        107 => "vcc_hi".into(),
        124 => "m0".into(),
        125 => "null".into(),
        126 => "exec".into(),
        127 => "exec_hi".into(),
        128..=192 => format!("{}", c - 128),
        193..=208 => format!("-{}", c - 192),
        251 => "vccz".into(),
        252 => "execz".into(),
        253 => "scc".into(),
        255 => format!("lit{:#x}", i.lit.unwrap_or(0)),
        _ => format!("c{c}"),
    }
}

/// Whole-wave mode: `s_or_saveexec d, -1` turns every lane on (saving exec in d) so a
/// cross-lane reduction sees all lanes; lanes that were off take part only as helpers (their
/// values are masked out by the reduction), until the next exec write.
pub fn whole_wave(i: &Inst) -> bool {
    i.enc == Enc::Sop1 && name(i).starts_with("s_or_saveexec") && ssrc0(i) == 193
}

/// Whole-quad mode on exec (`s_wqm exec, ..`): lanes of a quad with an active lane are turned
/// on as helpers (for derivatives); like a whole-wave section, their work is not theirs.
pub fn quad_helpers(i: &Inst) -> bool {
    i.enc == Enc::Sop1 && name(i).starts_with("s_wqm") && sdst(i) == Some(EXEC)
}

/// Does the instruction write exec (any part of it)?
pub fn writes_exec(i: &Inst) -> bool {
    if let Some((x, d)) = vcmp(i) {
        return x || d == EXEC || d == EXEC + 1;
    }
    let n = name(i);
    n.contains("saveexec") || n.contains("wrexec") || sdst(i).is_some_and(|d| d == EXEC || d == EXEC + 1) && !matches!(i.enc, Enc::Sopk) || (i.enc == Enc::Sopk && i.f(22, 16) == EXEC && !n.starts_with("s_cmpk"))
}

/// Scalar registers an instruction may read (sources, implicit vcc), conservatively: a 64-bit
/// operand reads both halves. Memory descriptors are left out (never lane masks).
pub fn sreads(i: &Inst) -> Vec<u32> {
    let mut v = Vec::new();
    let mut add = |c: u32, two: bool| {
        if c < 128 {
            v.push(c);
            if two && c < 127 {
                v.push(c + 1);
            }
        }
    };
    let n = name(i);
    match i.enc {
        Enc::Sop1 | Enc::Sop2 | Enc::Sopc => {
            add(ssrc0(i), true);
            if i.enc != Enc::Sop1 {
                add(ssrc1(i), true);
            }
            if n.contains("exec") {
                add(EXEC, true);
            }
        }
        Enc::Sopk => add(i.f(22, 16), false),
        Enc::Sopp => {
            if matches!(i.op, VCCZ | VCCNZ) {
                add(VCC, true);
            }
            if matches!(i.op, EXECZ | EXECNZ) {
                add(EXEC, true);
            }
        }
        Enc::Smem => {
            add(i.f(5, 0) * 2, true);
            add(i.f(63, 57), false);
        }
        Enc::Vop1 | Enc::Vop2 | Enc::Vopc => {
            add(i.f(8, 0), true);
            if i.enc == Enc::Vop2 && matches!(i.op, 1 | 40 | 41 | 42) {
                add(VCC, true);
            }
        }
        Enc::Vop3 | Enc::Vop3p => {
            add(i.f(40, 32), true);
            add(i.f(49, 41), true);
            add(i.f(58, 50), true);
        }
        _ => {}
    }
    v
}
