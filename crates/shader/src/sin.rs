//! Scalar registers a program reads before writing them: its scalar inputs (user data set by
//! the driver, and system values). Read and write sets per instruction follow the RDNA 2
//! encodings; 64-bit operands name a register pair.

use crate::isa::{Enc, Inst};

const M0: u32 = 124;

fn sgpr_or_m0(c: u32) -> bool {
    c <= 107 || c == M0
}

fn wide(name: &str) -> bool {
    name.ends_with("_b64") || name.ends_with("_u64") || name.ends_with("_i64")
}

/// Scalar registers an instruction reads.
pub fn reads(i: &Inst) -> Vec<u32> {
    let name = i.name().unwrap_or("");
    let w = i.w[0];
    let mut r = Vec::new();
    let mut add = |c: u32, n: u32| {
        for k in 0..n {
            if sgpr_or_m0(c + k) {
                r.push(c + k);
            }
        }
    };
    match i.enc {
        Enc::Sop1 => add(w & 0xff, if wide(name) { 2 } else { 1 }),
        Enc::Sop2 => {
            // 64-bit logic and select read pairs; 64-bit shifts and bfe read a 32-bit second operand.
            let shift = name.starts_with("s_lshl_b64") || name.starts_with("s_lshr_b64") || name.starts_with("s_ashr_i64") || name.starts_with("s_bfe_") || name.starts_with("s_bfm_b64");
            let n0 = if wide(name) && !name.starts_with("s_bfm_b64") { 2 } else { 1 };
            add(w & 0xff, n0);
            add(w >> 8 & 0xff, if wide(name) && !shift { 2 } else { 1 });
        }
        Enc::Sopc => {
            let n = if wide(name) && !name.starts_with("s_bitcmp") { 2 } else { 1 };
            add(w & 0xff, if name.starts_with("s_bitcmp") && wide(name) { 2 } else { n });
            add(w >> 8 & 0xff, if name.starts_with("s_bitcmp") { 1 } else { n });
        }
        Enc::Sopk if name.starts_with("s_cmpk_") || matches!(name, "s_addk_i32" | "s_mulk_i32" | "s_cmovk_i32") => add(w >> 16 & 0x7f, 1),
        Enc::Smem => {
            let base = (w & 0x3f) * 2;
            add(base, if name.starts_with("s_buffer_") { 4 } else { 2 });
            // GFX10: SOFFSET (w1 31:25) applies unless it is null (0x7d).
            if i.f(63, 57) != 0x7d {
                add(i.f(63, 57), 1);
            }
            if name.starts_with("s_store") || name.starts_with("s_buffer_store") {
                add(i.f(12, 6), 1);
            }
        }
        Enc::Vop1 | Enc::Vop2 | Enc::Vopc | Enc::Vop3 | Enc::Vop3p => {
            for c in crate::mask::scalar_sources(i) {
                add(c, 1);
            }
        }
        Enc::Mubuf | Enc::Mtbuf => {
            add(i.f(52, 48) * 4, 4);
            add(i.f(63, 56), 1);
        }
        Enc::Mimg => {
            let r128 = w >> 15 & 1 == 1;
            add(i.f(52, 48) * 4, if r128 { 4 } else { 8 });
            if name.contains("sample") || name.contains("gather") {
                add(i.f(57, 53) * 4, 4);
            }
        }
        Enc::Flat | Enc::Global | Enc::Scratch => {
            let s = i.f(54, 48);
            if s != 0x7d && s != 0x7f {
                add(s, 2);
            }
        }
        Enc::Vintrp => add(M0, 1),
        _ => {}
    }
    r
}

/// Scalar registers an instruction writes.
pub fn writes(i: &Inst) -> Vec<u32> {
    let name = i.name().unwrap_or("");
    let w = i.w[0];
    let d = w >> 16 & 0x7f;
    let n_dst = |name: &str| {
        // Bit counts and scans of 64-bit values give 32-bit results.
        let narrow = name.starts_with("s_bcnt") || name.starts_with("s_ff") || name.starts_with("s_flbit") || name.starts_with("s_bitcmp");
        if wide(name) && !narrow { 2 } else { 1 }
    };
    let range = |c: u32, n: u32| (c..c + n).collect::<Vec<u32>>();
    match i.enc {
        Enc::Sop1 if name == "s_setpc_b64" => vec![],
        Enc::Sop1 | Enc::Sop2 => range(d, n_dst(name)),
        Enc::Sopk if !name.starts_with("s_cmpk_") && name != "s_setreg_b32" && name != "s_setreg_imm32_b32" => range(d, 1),
        Enc::Smem if !name.contains("store") => {
            let n = match i.op {
                0 | 8 => 1,
                1 | 9 => 2,
                2 | 10 => 4,
                3 | 11 => 8,
                4 | 12 => 16,
                36 | 37 => 2,
                _ => 0,
            };
            range(i.f(12, 6), n)
        }
        Enc::Vopc => range(106, 2),
        Enc::Vop3 if i.op < 256 => range(i.f(7, 0), 2),
        Enc::Vop3 if crate::isa_ops::VOP3B_OPS.contains(&i.op) => range(i.f(14, 8), 2),
        Enc::Vop3 if name == "v_readlane_b32" => range(i.f(7, 0), 1),
        Enc::Vop1 if name == "v_readfirstlane_b32" => range(i.f(24, 17), 1),
        Enc::Vop2 if matches!(name, "v_add_co_ci_u32" | "v_sub_co_ci_u32" | "v_subrev_co_ci_u32") => range(106, 2),
        _ => vec![],
    }
}

/// Scalar memory loads whose base register pair is still an input (unwritten) when they run:
/// (base register, immediate byte offset, dwords loaded, buffer load?). These read the tables
/// the user registers point at.
pub fn input_loads(code: &[Inst]) -> Vec<(u32, u32, u32, bool)> {
    // origin[r]: the input register r's value came from (through s_mov copies), if any.
    let mut origin: [Option<u32>; 128] = std::array::from_fn(|r| Some(r as u32));
    let mut out = Vec::new();
    for i in code {
        let name = i.name().unwrap_or("");
        if i.enc == Enc::Smem {
            let base = (i.w[0] & 0x3f) * 2;
            let n = writes(i).len() as u32;
            // The low half names the table (the high half is often set to a constant).
            if let Some(b) = origin[base as usize].filter(|_| n > 0) {
                // An indexed load (register offset) is listed with offset u32::MAX.
                let off = if i.f(63, 57) == 0x7d { i.f(52, 32) } else { u32::MAX };
                out.push((b, off, n, name.starts_with("s_buffer_")));
            }
        }
        let copy = match (i.enc, name) {
            (Enc::Sop1, "s_mov_b32") => Some((i.w[0] >> 16 & 0x7f, i.w[0] & 0xff, 1)),
            (Enc::Sop1, "s_mov_b64") => Some((i.w[0] >> 16 & 0x7f, i.w[0] & 0xff, 2)),
            _ => None,
        };
        let src: Vec<Option<u32>> = match copy {
            Some((_, s, n)) => (0..n).map(|k| if s + k < 128 { origin[(s + k) as usize] } else { None }).collect(),
            None => vec![],
        };
        for r in writes(i) {
            if r < 128 {
                origin[r as usize] = None;
            }
        }
        if let Some((d, _, n)) = copy {
            for k in 0..n {
                if d + k < 128 {
                    origin[(d + k) as usize] = src[k as usize];
                }
            }
        }
    }
    out
}

/// Scalar inputs: registers read before any write, in program order (control flow ignored).
pub fn inputs(code: &[Inst]) -> Vec<u32> {
    let mut written = [false; 128];
    let mut out = std::collections::BTreeSet::new();
    for i in code {
        for r in reads(i) {
            if r < 128 && !written[r as usize] {
                out.insert(r);
            }
        }
        for r in writes(i) {
            if r < 128 {
                written[r as usize] = true;
            }
        }
    }
    out.into_iter().collect()
}
