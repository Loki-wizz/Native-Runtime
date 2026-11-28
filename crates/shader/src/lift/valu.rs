//! The VALU table: vector ALU instructions, compares, DPP and SDWA, lane reads.

use super::*;

/// Float source with VOP3 abs/neg modifiers applied.
pub(super) fn fmod(x: &str, abs: bool, neg: bool) -> String {
    let mut e = format!("asfloat({x})");
    if abs {
        e = format!("abs({e})");
    }
    if neg {
        e = format!("(-{e})");
    }
    e
}

/// Result of a float op with VOP3 omod and clamp.
pub(super) fn fres(e: String, omod: u32, clamp: bool) -> String {
    let e = match omod {
        1 => format!("(({e}) * 2.0f)"),
        2 => format!("(({e}) * 4.0f)"),
        3 => format!("(({e}) * 0.5f)"),
        _ => e,
    };
    let e = if clamp { format!("saturate({e})") } else { e };
    format!("asuint({e})")
}

pub(super) fn valu(c: &mut Ctx, i: &Inst) -> Result<(), String> {
    let name = i.name().unwrap();
    if compute::carry(c, i)? {
        return Ok(());
    }
    // SDWA (VOP1/VOP2): the extension dword selects a byte or word of each source (zero or sign
    // extended) and where the result goes (RDNA 2 guide, SDWA fields).
    let sdwa = i.ext == Ext::Sdwa && matches!(i.enc, Enc::Vop1 | Enc::Vop2);
    let dpp = i.ext == Ext::Dpp16 && matches!(i.enc, Enc::Vop1 | Enc::Vop2);
    if c.ngg.is_some() && mesh::valu(c, i)? {
        return Ok(());
    }
    if i.ext != Ext::None && !sdwa && !dpp {
        return refuse(format!("{name} with {:?}", i.ext));
    }
    if sdwa && matches!(name, "v_mac_f32" | "v_fmac_f32") {
        return refuse(format!("{name} with Sdwa"));
    }
    // V_LSHRREV_B64 / V_LSHLREV_B64 (RDNA 2 guide 12.12): D.u64 = S1.u64 >> (or <<) S0.u[5:0];
    // VOP3 only, no modifiers. A 64-bit source is a register pair or an inline integer (sign
    // extended); a literal is refused.
    // V_PERMLANE16_B32 / V_PERMLANEX16_B32 (RDNA 2 guide 12.12): lanesel = {S2, S1}; lane i of a
    // row takes S0 from lane lanesel[4i+3:4i] of the same row (X16: of the other row of the
    // pair). OP_SEL[0]/[1] are FI and BOUND_CTRL, which change nothing when all lanes are present.
    if matches!(name, "v_permlane16_b32" | "v_permlanex16_b32") && i.enc == Enc::Vop3 {
        if i.f(14, 13) != 0 || i.f(10, 8) != 0 || i.f(63, 59) != 0 || i.f(15, 15) != 0 {
            return refuse(format!("{name} with modifiers"));
        }
        let (dst, s0, s1, s2) = (i.f(7, 0), i.f(40, 32), i.f(49, 41), i.f(58, 50));
        if s0 < 256 {
            return refuse(format!("{name} with a scalar first source"));
        }
        let (v, a, b) = (c.src(s0, None)?, c.src(s1, i.lit)?, c.src(s2, i.lit)?);
        let x16 = name == "v_permlanex16_b32";
        exchange(c, name, &v, if x16 { 32 } else { 16 })?;
        let sel = format!("((((gi & 15u) < 8u) ? {a} : {b}) >> ((gi & 7u) * 4u) & 15u)");
        let base = if x16 { "((gi & ~31u) | (~gi & 16u))" } else { "(gi & ~15u)" };
        let d = c.vdst(dst);
        writeln!(c.body, "    {d} = lane_x[{base} | {sel}];").unwrap();
        return Ok(());
    }
    if name.starts_with("v_cmp") && i.enc == Enc::Vop3 {
        return vopc(c, i);
    }
    // V_ADD_CO_CI_U32 / V_SUB_CO_CI_U32 / V_SUBREV_CO_CI_U32 and V_ADD_CO_U32 / V_SUB_CO_U32 /
    // V_SUBREV_CO_U32 (guide 12.7 VOP2 page 133, 12.12): the carry-in is this thread's bit of VCC
    // (VOP2) or of the SGPR pair at S2 (VOP3b); the carry-out is this thread's bit of VCC or of
    // SDST [14:8] (VOP3b, guide 6.1 page 40 and table 84).
    if matches!(name, "v_add_co_ci_u32" | "v_sub_co_ci_u32" | "v_subrev_co_ci_u32" | "v_add_co_u32" | "v_sub_co_u32" | "v_subrev_co_u32") && i.ext == Ext::None && c.tree {
        let ci = name.contains("_ci_");
        let (dst, s0, s1, cin, cout) = match i.enc {
            Enc::Vop2 => (i.f(24, 17), i.f(8, 0), 256 + i.f(16, 9), 106, 106),
            Enc::Vop3 => {
                if i.f(15, 15) != 0 || i.f(63, 59) != 0 {
                    return refuse(format!("{name} with clamp or modifiers"));
                }
                (i.f(7, 0), i.f(40, 32), i.f(49, 41), i.f(58, 50), i.f(14, 8))
            }
            _ => return refuse(format!("{name} in {:?}", i.enc)),
        };
        let (a, b) = (c.src(s0, i.lit)?, c.src(s1, i.lit)?);
        let k = if ci { format!("({} ? 1u : 0u)", mask_src(c, cin, i.lit)?) } else { "0u".to_string() };
        let (x, y) = if name.starts_with("v_subrev") { (b, a) } else { (a, b) };
        let (val, carry) = if name.starts_with("v_add") {
            (format!("({x} + {y} + {k})"), format!("((uint64_t){x} + (uint64_t){y} + (uint64_t){k} >= 0x100000000ull)"))
        } else {
            (format!("({x} - {y} - {k})"), format!("((uint64_t){y} + (uint64_t){k} > (uint64_t){x})"))
        };
        writeln!(c.body, "    {{ bool co_ = {carry};").unwrap();
        let d = c.vdst(dst);
        writeln!(c.body, "    {d} = {val};").unwrap();
        match cout {
            125 => {}
            106 => {
                use_vcc(c);
                writeln!(c.body, "    vcc_l = co_;").unwrap();
            }
            r => {
                set_mask(c, r)?;
                writeln!(c.body, "    m{r} = co_;").unwrap();
            }
        }
        writeln!(c.body, "    }}").unwrap();
        return Ok(());
    }
    if matches!(name, "v_interp_p1ll_f16" | "v_interp_p2_f16" | "v_interp_p1lv_f16") {
        return interp_f16(c, i);
    }
    // V_READFIRSTLANE_B32 (guide 12.8 VOP1): the SGPR takes S0 of the first lane set in exec.
    // Wave32 compute in groups of whole waves: the 32-lane PC wave's first active lane
    // (inferred, as for wave tests). ponytail: assumes 32-lane PC waves in flat order (RTX 3080).
    if name == "v_readfirstlane_b32" && i.enc == Enc::Vop1 && i.ext == Ext::None && !(i.f(8, 0) >= 256 && c.uni.contains(&(i.f(8, 0) - 256))) {
        if !(c.wave == 32 && c.group % 32 == 0 && c.group > 0) {
            return refuse("v_readfirstlane_b32 outside wave32 compute");
        }
        let (d, s0) = (i.f(24, 17), i.f(8, 0));
        if d > 105 {
            return refuse(format!("v_readfirstlane_b32 into s{d}"));
        }
        let v = c.src(s0, i.lit)?;
        clobber(c, d)?;
        c.written_s.insert(d);
        c.max_s = c.max_s.max(d);
        writeln!(c.body, "    s{d} = WaveReadLaneFirst({v});").unwrap();
        return Ok(());
    }
    // V_CNDMASK_B32 (RDNA 2 guide 12.7): D = VCC ? S1 : S0; in VOP3 the mask is S2 (here only
    // VCC, held as the thread's own bit vcc_l).
    // Its VOP3 abs and neg on S0/S1 (guide 12.7, PDF page 139: float modifiers are valid when the
    // sources are 32-bit floats, to negate or take the absolute value): the sign bit cleared, then
    // flipped. Opsel, clamp, omod and modifiers on the mask are refused.
    if name == "v_cndmask_b32" && i.ext == Ext::None {
        let (dst, s0, s1, mask, abs, neg) = match i.enc {
            Enc::Vop2 => (i.f(24, 17), i.f(8, 0), 256 + i.f(16, 9), 106, 0, 0),
            _ => {
                if i.f(15, 11) != 0 || i.f(60, 59) != 0 || i.f(10, 10) != 0 || i.f(63, 63) != 0 {
                    return refuse("v_cndmask_b32 with opsel, clamp, omod or a mask modifier");
                }
                (i.f(7, 0), i.f(40, 32), i.f(49, 41), i.f(58, 50), i.f(9, 8), i.f(62, 61))
            }
        };
        let m = if mask == 106 && c.vcc {
            "vcc_l".to_string()
        } else if c.masks.contains(&mask) {
            // Lane H: in the straight walk too (exec is the whole group there, so a mask register is
            // this thread's bit as in tree mode).
            format!("m{mask}")
        } else if mask < 106 {
            // Lane H: a number as the mask, this thread's bit of it.
            compute::data_mask(c, mask)?
        } else {
            return refuse(format!("v_cndmask_b32 with mask s{mask} (only VCC from a compare is lifted)"));
        };
        let sign = |x: String, k: u32| {
            let x = if abs >> k & 1 == 1 { format!("({x} & 0x7fffffffu)") } else { x };
            if neg >> k & 1 == 1 { format!("({x} ^ 0x80000000u)") } else { x }
        };
        let (a, b) = (sign(c.src(s0, i.lit)?, 0), sign(c.src(s1, i.lit)?, 1));
        let d = c.vdst(dst);
        writeln!(c.body, "    {d} = {m} ? {b} : {a};").unwrap();
        return Ok(());
    }
    // V_SWAP_B32 (RDNA 2 guide 12.8): tmp = D; D = S0; S0 = tmp (S0 a VGPR).
    if name == "v_swap_b32" && i.enc == Enc::Vop1 && i.ext == Ext::None {
        let (dst, s0) = (i.f(24, 17), i.f(8, 0));
        if s0 < 256 {
            return refuse("v_swap_b32 with a scalar source");
        }
        let (a, b) = (c.src(256 + dst, None)?, c.src(s0, None)?);
        let (d0, d1) = (c.vdst(dst), c.vdst(s0 - 256));
        writeln!(c.body, "    {{ uint t_ = {a}; {d0} = {b}; {d1} = t_; }}").unwrap();
        return Ok(());
    }
    if name == "v_readfirstlane_b32" {
        return readfirstlane(c, i, None);
    }
    // V_MBCNT_LO/HI_U32_B32 (guide 12.12): D = S1 + the bits of mask S0 below this lane, in
    // lanes 0-31 (lo) or 32-63 (hi). All ones: the lane's own index, which in compute is the flat
    // index mod the wave size (inferred, as for exchange). Exec: the active threads before this
    // one, WavePrefixCountBits, where the PC wave is the console's (wave32 compute in whole waves).
    if matches!(name, "v_mbcnt_lo_u32_b32" | "v_mbcnt_hi_u32_b32") && i.enc == Enc::Vop3 {
        if i.f(15, 8) != 0 || i.f(63, 59) != 0 {
            return refuse(format!("{name} with modifiers"));
        }
        let (d, s0, s1) = (i.f(7, 0), i.f(40, 32), i.f(49, 41));
        let hi = name.contains("_hi_");
        let x = c.src(s1, i.lit)?;
        let ones = s0 == 193 || s0 == 255 && i.lit == Some(u32::MAX);
        let e = if ones && c.wave != 0 && c.group != 0 {
            let lane = format!("(gi & {}u)", c.wave - 1);
            if hi { format!("({x} + ({lane} > 32u ? {lane} - 32u : 0u))") } else { format!("({x} + min({lane}, 32u))") }
        } else if s0 == 126 && !hi && c.wave == 32 && c.group % 32 == 0 && c.group > 0 && !c.tree {
            // Straight code only: in tree mode threads the console runs together can sit in
            // different copies, which the structurer does not model for this read.
            format!("({x} + WavePrefixCountBits(true))")
        } else if s0 == 127 && hi && c.wave == 32 && c.group % 32 == 0 && c.group > 0 && !c.tree {
            // Exec's high half in wave32 is 0.
            x
        } else {
            return refuse(format!("{name} of operand {s0} (lane masks other than exec and all ones, or outside compute)"));
        };
        let d = c.vdst(d);
        writeln!(c.body, "    {d} = {e};").unwrap();
        return Ok(());
    }
    // V_READLANE_B32 (RDNA 2 guide 12.12): an SGPR takes S0 of lane S1 mod the wave size,
    // whatever exec holds. Through the lane exchange: the wave's first thread is gi rounded down
    // to the wave size.
    // Lane H: a scalar register parked in a lane of a VGPR kept for that (a spill).
    if let Some(r) = compute::spill(c, i, name) {
        return r;
    }
    if name == "v_readlane_b32" && i.enc == Enc::Vop3 {
        if i.f(15, 8) != 0 || i.f(63, 59) != 0 {
            return refuse(format!("{name} with modifiers"));
        }
        let (d, s0, s1) = (i.f(7, 0), i.f(40, 32), i.f(49, 41));
        if s0 < 256 || d > 105 {
            return refuse(format!("{name} from a non-VGPR or into a special register"));
        }
        if c.wave == 0 || c.group % c.wave != 0 {
            return refuse(format!("{name}: wave size unknown or the group is not whole waves"));
        }
        let (v, l) = (c.src(s0, None)?, c.src(s1, i.lit)?);
        let wv = c.wave;
        exchange(c, name, &v, wv)?;
        clobber(c, d)?;
        c.written_s.insert(d);
        c.max_s = c.max_s.max(d);
        writeln!(c.body, "    s{d} = lane_x[(gi & ~{}u) | ({l} & {}u)];", wv - 1, wv - 1).unwrap();
        return Ok(());
    }
    if matches!(name, "v_lshrrev_b64" | "v_lshlrev_b64") && i.enc == Enc::Vop3 {
        if i.f(15, 8) != 0 || i.f(63, 59) != 0 {
            return refuse(format!("{name} with modifiers or opsel"));
        }
        let (dst, s0, s1) = (i.f(7, 0), i.f(40, 32), i.f(49, 41));
        let sh = c.src(s0, i.lit)?;
        let (lo, hi) = match s1 {
            0..=105 | 256..=511 => (c.src(s1, None)?, c.src(s1 + 1, None)?),
            128..=192 => (format!("{}u", s1 - 128), "0u".to_string()),
            193..=208 => (format!("{}u", (-((s1 - 192) as i32)) as u32), "0xffffffffu".to_string()),
            // Lane H: a literal below 2^31 (zero and sign extension agree, guide 6.2.1, as s_mov_b64).
            255 if i.lit.is_some_and(|l| l < 0x8000_0000) => (format!("0x{:08x}u", i.lit.unwrap()), "0u".to_string()),
            _ => return refuse(format!("{name} with 64-bit source {s1}")),
        };
        let op = if name == "v_lshrrev_b64" { ">>" } else { "<<" };
        let (d0, d1) = (c.vdst(dst), c.vdst(dst + 1));
        writeln!(c.body, "    {{ uint64_t x_ = (((uint64_t){hi}) << 32 | (uint64_t){lo}) {op} ({sh} & 63u); {d0} = (uint)x_; {d1} = (uint)(x_ >> 32); }}").unwrap();
        return Ok(());
    }
    // Operands as (dst vgpr, [src codes], abs, neg, omod, clamp).
    let (dst, srcs, abs, neg, omod, clamp): (u32, Vec<u32>, u32, u32, u32, bool) = match i.enc {
        // DPP16 fields (RDNA 2 guide 13.3.9 Table 90): src0 39:32, ctrl 48:40, FI 50, BC 51,
        // src0 neg/abs 52/53, src1 neg/abs 54/55, bank mask 59:56, row mask 63:60.
        _ if dpp => {
            let mut v = vec![256 + i.f(39, 32)];
            if i.enc == Enc::Vop2 {
                v.push(256 + i.f(16, 9));
            }
            (i.f(24, 17), v, i.f(53, 53) | i.f(55, 55) << 1, i.f(52, 52) | i.f(54, 54) << 1, 0, false)
        }
        _ if sdwa => {
            let s0 = if i.f(55, 55) == 1 { i.f(39, 32) } else { 256 + i.f(39, 32) };
            let mut v = vec![s0];
            if i.enc == Enc::Vop2 {
                v.push(if i.f(63, 63) == 1 { i.f(16, 9) } else { 256 + i.f(16, 9) });
            }
            (i.f(24, 17), v, i.f(53, 53) | i.f(61, 61) << 1, i.f(52, 52) | i.f(60, 60) << 1, i.f(47, 46), i.f(45, 45) == 1)
        }
        Enc::Vop1 => (i.f(24, 17), vec![i.f(8, 0)], 0, 0, 0, false),
        Enc::Vop2 => (i.f(24, 17), vec![i.f(8, 0), 256 + i.f(16, 9)], 0, 0, 0, false),
        Enc::Vop3 => {
            if i.f(14, 11) != 0 {
                return refuse(format!("{name} with opsel"));
            }
            (i.f(7, 0), vec![i.f(40, 32), i.f(49, 41), i.f(58, 50)], i.f(10, 8), i.f(63, 61), i.f(60, 59), i.f(15, 15) == 1)
        }
        _ => unreachable!(),
    };
    let float_ops = ["v_add_f32", "v_sub_f32", "v_subrev_f32", "v_mul_f32", "v_mac_f32", "v_mad_f32", "v_madmk_f32", "v_madak_f32", "v_min_f32", "v_max_f32", "v_mul_legacy_f32", "v_floor_f32", "v_ceil_f32", "v_trunc_f32", "v_fract_f32", "v_rndne_f32", "v_fma_f32", "v_fmac_f32", "v_fmamk_f32", "v_fmaak_f32", "v_min3_f32", "v_max3_f32", "v_log_f32", "v_exp_f32", "v_rcp_f32", "v_rsq_f32", "v_sqrt_f32", "v_sin_f32", "v_cos_f32"];
    let is_float = float_ops.contains(&name);
    let is_float = is_float || compute::FLOAT_OPS.contains(&name);
    // Lane H: integer-to-float converts take output modifiers on their float result (guide 6.2.2).
    let out_mods = matches!(name, "v_cvt_f32_u32" | "v_cvt_f32_i32") && abs == 0 && neg == 0;
    if !is_float && !out_mods && (abs != 0 || neg != 0 || omod != 0 || clamp) {
        return refuse(format!("{name} with input or output modifiers"));
    }
    let mut s = Vec::new();
    let nsrc = match (i.enc, name) {
        (_, "v_mov_b32" | "v_bfrev_b32" | "v_not_b32" | "v_floor_f32" | "v_ceil_f32" | "v_trunc_f32" | "v_fract_f32" | "v_rndne_f32" | "v_cvt_f32_u32" | "v_cvt_f32_i32" | "v_cvt_i32_f32" | "v_cvt_u32_f32" | "v_log_f32" | "v_exp_f32" | "v_rcp_f32" | "v_rsq_f32" | "v_sqrt_f32" | "v_sin_f32" | "v_cos_f32" | "v_cvt_f32_ubyte0" | "v_cvt_f32_ubyte1" | "v_cvt_f32_ubyte2" | "v_cvt_f32_ubyte3" | "v_cvt_f32_f16" | "v_cvt_f16_f32") => 1,
        (_, "v_mad_f32" | "v_fma_f32" | "v_lshl_add_u32" | "v_lshl_or_b32" | "v_and_or_b32" | "v_or3_b32" | "v_xor3_b32" | "v_bfe_u32" | "v_bfe_i32" | "v_bfi_b32" | "v_min3_f32" | "v_max3_f32" | "v_mad_u32_u16" | "v_add3_u32" | "v_mad_u32_u24" | "v_add_lshl_u32") => 3,
        (_, "v_mac_f32" | "v_fmac_f32") => 2,
        _ => compute::nsrc(name),
    };
    // A VOP1 has one source whatever the name; unknown names are refused below.
    for k in 0..nsrc.min(srcs.len()) {
        let code = srcs[k];
        // A 16-bit half: an SDWA word select, a shift right by 16, an AND with 0xffff, or a
        // 16-bit field at 0 or 16.
        let other = |j: usize| srcs.get(j).copied();
        let lit16 = |code: Option<u32>| code == Some(255) && i.lit == Some(0xffff);
        c.word_ok = sdwa && k < 2 && matches!(if k == 0 { i.f(50, 48) } else { i.f(58, 56) }, 4 | 5)
            || !sdwa && !dpp && match name {
                "v_lshrrev_b32" => k == 1 && other(0) == Some(128 + 16),
                "v_and_b32" => lit16(other(1 - k.min(1))),
                "v_bfe_u32" => k == 0 && matches!(other(1), Some(128) | Some(144)) && other(2) == Some(144),
                _ => false,
            };
        // An f16 source reads only the low half (a register with only that half written is fine).
        c.low_ok = name == "v_cvt_f32_f16" && !(i.enc == Enc::Vop3 && i.w[0] >> 11 & 1 == 1);
        let r = c.src(code, i.lit);
        c.word_ok = false;
        c.low_ok = false;
        s.push(r?);
    }
    if s.len() < nsrc {
        return refuse(format!("{name} not lifted yet"));
    }
    // DPP16: src0 comes from another lane of the row (Table 91, DPP_CTRL). Out of the row (row
    // shifts), BOUND_CTRL 1 reads 0 and 0 leaves the destination unwritten.
    let mut dpp_keep: Option<String> = None;
    if dpp {
        if matches!(name, "v_mac_f32" | "v_fmac_f32") {
            return refuse(format!("{name} with Dpp16"));
        }
        if i.f(63, 60) != 0xf || i.f(59, 56) != 0xf {
            return refuse(format!("{name}: DPP row or bank mask"));
        }
        let (ctrl, bc) = (i.f(48, 40), i.f(51, 51) == 1);
        let k = ctrl & 15;
        let (from, valid) = match ctrl {
            0x000..=0x0ff => (format!("((gi & ~3u) | ({ctrl}u >> ((gi & 3u) * 2u) & 3u))"), None),
            0x101..=0x10f => (format!("(gi + {k}u)"), Some(format!("((gi & 15u) < {}u)", 16 - k))),
            0x111..=0x11f => (format!("(gi - {k}u)"), Some(format!("((gi & 15u) >= {k}u)"))),
            0x121..=0x12f => (format!("(((gi & 15u) >= {k}u) ? gi - {k}u : gi + {}u)", 16 - k), None),
            0x140 => ("((gi & ~15u) | (15u - (gi & 15u)))".to_string(), None),
            0x141 => ("((gi & ~7u) | (7u - (gi & 7u)))".to_string(), None),
            _ => return refuse(format!("{name}: DPP control {ctrl:#x}")),
        };
        let v0 = s[0].clone();
        // A pixel program's quad_perm: the 2x2 pixel quad (lanes 0 top-left, 1 top-right,
        // 2 bottom-left, 3 bottom-right on both machines) read with the PC's quad reads, exact.
        // Every lane of the quad must be live: straight code only.
        if c.stage == PIXEL && ctrl <= 0xff && c.cond.is_empty() && c.depth == 0 && c.lane_depth == 0 {
            let sel: Vec<u32> = (0..4).map(|j| ctrl >> (2 * j) & 3).collect();
            if sel.iter().all(|&x| x == sel[0]) {
                writeln!(c.body, "    {{ uint dpp_ = QuadReadLaneAt({v0}, {}u);", sel[0]).unwrap();
            } else {
                writeln!(c.body, "    {{ uint q_[4] = {{ QuadReadLaneAt({v0}, 0u), QuadReadLaneAt({v0}, 1u), QuadReadLaneAt({v0}, 2u), QuadReadLaneAt({v0}, 3u) }}; uint dpp_ = q_[{ctrl}u >> ((WaveGetLaneIndex() & 3u) * 2u) & 3u];").unwrap();
            }
            s[0] = "dpp_".to_string();
        } else {
        exchange(c, name, &v0, 16)?;
        let fetch = match &valid {
            Some(ok) => format!("({ok} ? lane_x[{from}] : 0u)"),
            None => format!("lane_x[{from}]"),
        };
        writeln!(c.body, "    {{ uint dpp_ = {fetch};").unwrap();
        s[0] = "dpp_".to_string();
        if let (Some(ok), false) = (valid, bc) {
            if !c.written_v.contains(&dst) {
                return refuse(format!("{name}: DPP leaves v{dst} unwritten out of the row, and it has no value"));
            }
            dpp_keep = Some(ok);
        }
        }
    }
    if sdwa {
        for k in 0..s.len() {
            let (sel, sext) = if k == 0 { (i.f(50, 48), i.f(51, 51)) } else { (i.f(58, 56), i.f(59, 59)) };
            s[k] = sdwa_sel(&s[k], sel, sext == 1)?;
        }
    }
    let a = |k: usize| fmod(&s[k], abs >> k & 1 == 1, neg >> k & 1 == 1);
    let lit = || format!("asfloat(0x{:08x}u)", i.lit.unwrap_or(0));
    // Semantics: RDNA 2 guide, 12.7 VOP2, 12.8 VOP1, 12.9 VOP3 (pseudocode read 2026-11-27).
    // v_mad/mac/madmk/madak_f32 are not in the RDNA 2 guide's tables: unverified here.
    let expr = match name {
        "v_mov_b32" => s[0].clone(),
        "v_bfrev_b32" => format!("reversebits({})", s[0]),
        "v_not_b32" => format!("~{}", s[0]),
        "v_and_b32" => format!("({} & {})", s[0], s[1]),
        "v_or_b32" => format!("({} | {})", s[0], s[1]),
        "v_xor_b32" => format!("({} ^ {})", s[0], s[1]),
        "v_lshlrev_b32" => format!("({} << ({} & 31u))", s[1], s[0]),
        "v_lshrrev_b32" => format!("({} >> ({} & 31u))", s[1], s[0]),
        "v_ashrrev_i32" => format!("asuint(asint({}) >> ({} & 31u))", s[1], s[0]),
        "v_add_nc_u32" => format!("({} + {})", s[0], s[1]),
        "v_lshl_add_u32" => format!("(({} << ({} & 31u)) + {})", s[0], s[1], s[2]),
        // Guide 12.12 VOP3: V_LSHL_OR_B32, V_AND_OR_B32, V_OR3_B32.
        "v_lshl_or_b32" => format!("(({} << ({} & 31u)) | {})", s[0], s[1], s[2]),
        "v_and_or_b32" => format!("(({} & {}) | {})", s[0], s[1], s[2]),
        "v_or3_b32" => format!("({} | {} | {})", s[0], s[1], s[2]),
        // V_XOR3_B32 (guide 12.12 VOP3, opcode 376): bitwise XOR of three inputs.
        "v_xor3_b32" => format!("({} ^ {} ^ {})", s[0], s[1], s[2]),
        // Guide 12.12 VOP3 V_BFE_U32 / V_BFE_I32: the field at S1[4:0], S2[4:0] bits wide (0
        // gives 0). The guide's V_BFE_I32 line shows no sign extension; S_BFE_I32's does, and
        // the signed form is the compiler's signed extract: sign extended (inferred).
        "v_bfe_u32" => format!("bfe_u({}, {} & 31u, {} & 31u)", s[0], s[1], s[2]),
        "v_bfe_i32" => format!("bfe_i({}, {} & 31u, {} & 31u)", s[0], s[1], s[2]),
        // V_BFI_B32: D = (S0 & S1) | (~S0 & S2).
        "v_bfi_b32" => format!("(({0} & {1}) | (~{0} & {2}))", s[0], s[1], s[2]),
        "v_mul_lo_u32" => format!("({} * {})", s[0], s[1]),
        // Guide 12.12 VOP3 V_MAD_U32_U24 (page 167): the low 24 bits of S0 and S1 multiplied,
        // plus S2, as an unsigned 32-bit result.
        "v_mad_u32_u24" => format!("((({} & 0xffffffu) * ({} & 0xffffffu)) + {})", s[0], s[1], s[2]),
        // Guide 12.12 VOP3 V_ADD_LSHL_U32 (page 181): (S0 + S1) shifted left by S2[4:0].
        "v_add_lshl_u32" => format!("(({} + {}) << ({} & 31u))", s[0], s[1], s[2]),
        // Guide 12.8 VOP1 V_CVT_F32_UBYTE0-3 (pages 138-139): byte N of S0 as a float.
        "v_cvt_f32_ubyte0" => format!("asuint((float)({} & 0xffu))", s[0]),
        "v_cvt_f32_ubyte1" => format!("asuint((float)(({} >> 8) & 0xffu))", s[0]),
        "v_cvt_f32_ubyte2" => format!("asuint((float)(({} >> 16) & 0xffu))", s[0]),
        "v_cvt_f32_ubyte3" => format!("asuint((float)({} >> 24))", s[0]),
        // Guide 12.12 VOP3 V_BCNT_U32_B32 (page 183): S1 plus the count of S0's one bits.
        "v_bcnt_u32_b32" => format!("({} + countbits({}))", s[1], s[0]),
        // Guide 12.12 VOP3 V_BFM_B32 (page 183): ((1 << S0[4:0]) - 1) << S1[4:0].
        "v_bfm_b32" => format!("(((1u << ({} & 31u)) - 1u) << ({} & 31u))", s[0], s[1]),
        // Guide 12.12 VOP3 V_ADD3_U32 (page 184): the sum of three unsigned integers.
        "v_add3_u32" => format!("({} + {} + {})", s[0], s[1], s[2]),
        // Guide 12.7 VOP2 V_MIN/MAX_I32/U32 (page 133): the smaller / larger, signed or not.
        "v_min_u32" => format!("min({}, {})", s[0], s[1]),
        "v_max_u32" => format!("max({}, {})", s[0], s[1]),
        "v_min_i32" => format!("asuint(min(asint({}), asint({})))", s[0], s[1]),
        "v_max_i32" => format!("asuint(max(asint({}), asint({})))", s[0], s[1]),
        // Guide 12.12 VOP3, PDF page 182: V_MUL_HI_U32, D.u = (S0.u * S1.u) >> 32 (the 64-bit
        // product's high half).
        "v_mul_hi_u32" => format!("(uint)(((uint64_t){} * (uint64_t){}) >> 32)", s[0], s[1]),
        // Guide 12.12 VOP3, PDF page 193: V_MAD_U32_U16, D.u32 = S0.u16 * S1.u16 + S2.u32 (the
        // low halves; opsel, which picks high halves, is refused above).
        "v_mad_u32_u16" => format!("((({} & 0xffffu) * ({} & 0xffffu)) + {})", s[0], s[1], s[2]),
        "v_sub_nc_u32" => format!("({} - {})", s[0], s[1]),
        "v_subrev_nc_u32" => format!("({} - {})", s[1], s[0]),
        // V_CNDMASK_B32 with SDWA (VOP2: the mask is VCC): D = VCC ? S1 : S0.
        "v_cndmask_b32" if i.enc == Enc::Vop2 && c.vcc => format!("(vcc_l ? {} : {})", s[1], s[0]),
        "v_cvt_f32_u32" => fres(format!("(float){}", s[0]), omod, clamp),
        // Guide 12.8 VOP1 V_CVT_F32_F16 / V_CVT_F16_F32; VOP3 op_sel (bits 14:11): bit 0 reads the
        // source's high half, bit 3 writes the result to the destination's high half; the other
        // half of the destination is kept (guide 12.12, op_sel[3]).
        // ponytail: f32 to f16 rounds to nearest even; the programs whose float mode rounds f16
        // toward zero (lane X D-10, 0xcc) need f16rtz when the mode reaches Env.
        "v_cvt_f32_f16" => format!("asuint(f16tof32({} >> {}u))", s[0], if i.enc == Enc::Vop3 && i.w[0] >> 11 & 1 == 1 { 16 } else { 0 }),
        "v_cvt_f16_f32" => {
            let hi = i.enc == Enc::Vop3 && i.w[0] >> 14 & 1 == 1;
            let h = format!("{}({})", if c.f16_rtz { "f16rtz" } else { "f16rne" }, s[0]);
            match (hi, c.written_v.contains(&dst) || c.half.contains(&dst)) {
                (false, false) => {
                    c.half.insert(dst);
                    h
                }
                (false, true) => format!("((v{dst} & 0xffff0000u) | {h})"),
                (true, true) => {
                    c.half.remove(&dst);
                    format!("((v{dst} & 0xffffu) | ({h} << 16))")
                }
                (true, false) => return refuse(format!("v_cvt_f16_f32 into the high half of v{dst}, whose low half is not written")),
            }
        }
        "v_cvt_f32_i32" => fres(format!("(float)asint({})", s[0]), omod, clamp),
        // Guide 12.8 VOP1 V_CVT_I32_F32 / V_CVT_U32_F32: truncate; out of range (and infinity)
        // saturates, NaN gives 0.
        "v_cvt_i32_f32" => format!("amd_cvt_i32(asfloat({}))", s[0]),
        "v_cvt_u32_f32" => format!("amd_cvt_u32(asfloat({}))", s[0]),
        // Guide 12.7 VOP2 V_MUL_U32_U24 / V_MUL_HI_U32_U24: the 48-bit product of the low 24 bits,
        // its low or high 32 bits.
        "v_mul_u32_u24" => format!("(({} & 0xffffffu) * ({} & 0xffffffu))", s[0], s[1]),
        "v_mul_hi_u32_u24" => format!("(uint)(((uint64_t)({} & 0xffffffu) * ({} & 0xffffffu)) >> 32)", s[0], s[1]),
        "v_add_f32" => fres(format!("{} + {}", a(0), a(1)), omod, clamp),
        "v_sub_f32" => fres(format!("{} - {}", a(0), a(1)), omod, clamp),
        "v_subrev_f32" => fres(format!("{} - {}", a(1), a(0)), omod, clamp),
        "v_mul_f32" => fres(format!("{} * {}", a(0), a(1)), omod, clamp),
        // Not fused: the product is rounded, then the sum (-Gis forbids contraction).
        "v_mad_f32" => fres(format!("(float)({} * {}) + {}", a(0), a(1), a(2)), omod, clamp),
        "v_mac_f32" => {
            if dst > 255 || !c.written_v.contains(&dst) {
                return refuse(format!("reads input register v{dst}"));
            }
            fres(format!("(float)({} * {}) + asfloat(v{dst})", a(0), a(1)), omod, clamp)
        }
        // Fused: fmaf (the prelude: mad() on the card, the exact emulation in the WARP check).
        "v_fma_f32" => fres(format!("fmaf({}, {}, {})", a(0), a(1), a(2)), omod, clamp),
        "v_fmac_f32" => {
            if dst > 255 || !c.written_v.contains(&dst) {
                return refuse(format!("reads input register v{dst}"));
            }
            fres(format!("fmaf({}, {}, asfloat(v{dst}))", a(0), a(1)), omod, clamp)
        }
        "v_fmamk_f32" => fres(format!("fmaf({}, {}, {})", a(0), lit(), a(1)), 0, false),
        "v_fmaak_f32" => fres(format!("fmaf({}, {}, {})", a(0), a(1), lit()), 0, false),
        "v_madmk_f32" => fres(format!("(float)({} * {}) + {}", a(0), lit(), a(1)), 0, false),
        "v_madak_f32" => fres(format!("(float)({} * {}) + {}", a(0), a(1), lit()), 0, false),
        "v_min_f32" => fres(format!("min({}, {})", a(0), a(1)), omod, clamp),
        // Transcendentals (guide 12.8 VOP1): 1 ULP on the console, denormals flushed; the HLSL
        // intrinsics keep the special cases (log(-0) = -inf, rcp(-0) = -inf, ...) but may differ
        // in the last bits: approximate, checked with a tolerance (lane F's reference).
        "v_log_f32" => fres(format!("log2({})", a(0)), omod, clamp),
        // Guide 12.8 VOP1 V_SIN_F32 / V_COS_F32 (pages 142-143): sin / cos of S0 * 2 pi; its
        // examples give 0 and 1 for -MaxFloat, which taking the fraction first matches
        // (inferred; the sign of a zero result is not kept).
        "v_sin_f32" => fres(format!("sin(6.28318548f * frac({}))", a(0)), omod, clamp),
        "v_cos_f32" => fres(format!("cos(6.28318548f * frac({}))", a(0)), omod, clamp),
        "v_exp_f32" => fres(format!("exp2({})", a(0)), omod, clamp),
        "v_rcp_f32" => fres(format!("(1.0f / {})", a(0)), omod, clamp),
        "v_rsq_f32" => fres(format!("rsqrt({})", a(0)), omod, clamp),
        "v_sqrt_f32" => fres(format!("sqrt({})", a(0)), omod, clamp),
        // V_MIN3/MAX3_F32 (guide 12.12): V_MIN_F32(V_MIN_F32(S0, S1), S2).
        "v_min3_f32" => fres(format!("min(min({}, {}), {})", a(0), a(1), a(2)), omod, clamp),
        "v_max3_f32" => fres(format!("max(max({}, {}), {})", a(0), a(1), a(2)), omod, clamp),
        "v_max_f32" => fres(format!("max({}, {})", a(0), a(1)), omod, clamp),
        "v_mul_legacy_f32" => fres(format!("(({0} == 0.0f || {1} == 0.0f) ? 0.0f : {0} * {1})", a(0), a(1)), omod, clamp),
        "v_floor_f32" => fres(format!("floor({})", a(0)), omod, clamp),
        "v_ceil_f32" => fres(format!("ceil({})", a(0)), omod, clamp),
        "v_trunc_f32" => fres(format!("trunc({})", a(0)), omod, clamp),
        "v_rndne_f32" => fres(format!("round({})", a(0)), omod, clamp),
        // V_FRACT_F32: D = S0 + -floor(S0), no clamp (RDNA 2 guide, VOP1; to be re-read from the
        // guide). Round to nearest even gives 1.0 for tiny negatives, as on the console.
        "v_fract_f32" => fres(format!("({0} - floor({0}))", a(0)), omod, clamp),
        "v_cvt_pkrtz_f16_f32" => format!("pkrtz({}, {})", s[0], s[1]),
        // Lane H: the operations compute.rs holds.
        _ => match compute::valu_more(name, &s, &a, &|e| fres(e, omod, clamp)) {
            Some(e) => e,
            None => return refuse(format!("{name} not lifted yet")),
        },
    };
    let (dsel, unused) = (i.f(42, 40), i.f(44, 43));
    let expr = if !sdwa || dsel == 6 {
        expr
    } else {
        let (sh, mask) = match dsel {
            0..=3 => (8 * dsel, 0xffu32),
            4 | 5 => (16 * (dsel - 4), 0xffffu32),
            _ => return refuse(format!("{name}: SDWA dst_sel {dsel}")),
        };
        let placed = format!("((({expr}) & 0x{mask:x}u) << {sh}u)");
        match unused {
            0 => placed,
            // WORD_0 kept into a register nothing wrote: only its low half is defined (like
            // the f16 half writes); a full read of it is still refused.
            2 if dsel == 4 && !c.written_v.contains(&dst) && !c.half.contains(&dst) && c.fixed != Some(dst) => {
                c.half.insert(dst);
                placed
            }
            2 => {
                // WORD_1 over a low-half-only register: now whole.
                if dsel == 5 {
                    c.half.remove(&dst);
                }
                let old = c.src(256 + dst, None)?;
                format!("(({old} & 0x{:08x}u) | {placed})", !(mask << sh))
            }
            _ => return refuse(format!("{name}: SDWA dst_unused {unused} (sign extend)")),
        }
    };
    let expr = match dpp_keep {
        Some(ok) => format!("({ok} ? {expr} : v{dst})"),
        None => expr,
    };
    let d = c.vdst(dst);
    writeln!(c.body, "    {d} = {expr};").unwrap();
    if dpp {
        writeln!(c.body, "    }}").unwrap();
    }
    Ok(())
}

/// RDNA 2 guide 13.3.7 Table 88 (SDWA fields) and 6.8. An SDWA source select: byte 0-3, word 0-1 (zero or sign extended), or the dword.
pub(super) fn sdwa_sel(x: &str, sel: u32, sext: bool) -> Result<String, String> {
    let (sh, bits) = match sel {
        0..=3 => (8 * sel, 8),
        4 | 5 => (16 * (sel - 4), 16),
        6 => return Ok(x.to_string()),
        _ => return refuse(format!("SDWA source select {sel}")),
    };
    Ok(if sext { format!("asuint(asint({x} << {}u) >> {}u)", 32 - sh - bits, 32 - bits) } else { format!("(({x} >> {sh}u) & 0x{:x}u)", (1u32 << bits) - 1) })
}

/// V_FMA_MIX_F32 / V_FMA_MIXLO_F16 / V_FMA_MIXHI_F16 (RDNA 2 guide, 12.10 VOP3P): a fused
/// multiply-add; each source is f32 or the f16 half that OPSEL picks (op_sel_hi 0: 32 bits; 1:
/// op_sel chooses the low or high half); NEG_HI acts as abs. The f16 forms write one half of D
/// and keep the other.
pub(super) fn fma_mix(c: &mut Ctx, i: &Inst) -> Result<(), String> {
    let name = i.name().unwrap();
    let (dst, abs, opsel, clamp) = (i.f(7, 0), i.f(10, 8), i.f(13, 11), i.f(15, 15) == 1);
    let hi = i.f(60, 59) | i.f(14, 14) << 2;
    let neg = i.f(63, 61);
    let mut a = Vec::new();
    for k in 0..3 {
        let code = i.f(40 + 9 * k, 32 + 9 * k);
        // An f16 source from the low half reads only that half.
        c.low_ok = hi >> k & 1 == 1 && opsel >> k & 1 == 0;
        let x = c.src(code, i.lit);
        c.low_ok = false;
        let x = x?;
        // Guide 6.2 (operands 240-248): inline floats are half-precision values for an f16
        // source (OPSEL then has nothing to select; inferred).
        const HALF: [u32; 9] = [0x3800, 0xb800, 0x3c00, 0xbc00, 0x4000, 0xc000, 0x4400, 0xc400, 0x3118];
        let v = if hi >> k & 1 == 1 && (240..=248).contains(&code) {
            format!("f16tof32(0x{:04x}u)", HALF[(code - 240) as usize])
        } else if hi >> k & 1 == 1 {
            format!("f16tof32({x} >> {}u)", 16 * (opsel >> k & 1))
        } else {
            format!("ftz(asfloat({x}))")
        };
        let v = if abs >> k & 1 == 1 { format!("abs({v})") } else { v };
        a.push(if neg >> k & 1 == 1 { format!("(-{v})") } else { v });
    }
    let f = format!("fmaf({}, {}, {})", a[0], a[1], a[2]);
    let f = if clamp { format!("saturate({f})") } else { f };
    // The f16 forms are one fused operation into f16 (one rounding), not f32 then f16.
    // ponytail: clamp on the f16 forms clamps the f16 result (saturate of its f32 value).
    let h16 = {
        let r = if c.f16_rtz { "f16rtz" } else { "f16rne" };
        let g = format!("{r}(fma_rto({}, {}, {}))", a[0], a[1], a[2]);
        if clamp { format!("{r}(asuint(saturate(f16tof32({g}))))") } else { g }
    };
    let d = format!("v{dst}");
    let e = match name {
        "v_fma_mix_f32" => format!("asuint((float)({f}))"),
        "v_fma_mixlo_f16" if !c.written_v.contains(&dst) => {
            c.half.insert(dst);
            h16.clone()
        }
        "v_fma_mixlo_f16" => format!("({d} & 0xffff0000u) | {h16}"),
        "v_fma_mixhi_f16" if c.half.remove(&dst) || c.written_v.contains(&dst) => format!("({d} & 0xffffu) | ({h16} << 16)"),
        "v_fma_mixhi_f16" => return refuse(format!("v_fma_mixhi_f16 into v{dst}, whose low half is not written")),
        _ => return refuse(format!("{name} not lifted yet")),
    };
    if name == "v_fma_mix_f32" {
        c.half.remove(&dst);
    }
    let d = c.vdst(dst);
    writeln!(c.body, "    {d} = {e};").unwrap();
    Ok(())
}

/// Lane exchange: every thread of the group writes `val` at its flat index and reads lane
/// `from` (an HLSL expression of gi). The console's lanes are the flat thread index mod the wave
/// size (threads fill waves in flat order; inferred, the standard layout), and the 16-lane rows
/// DPP16 and permlane work in never cross a wave, so wave32 and wave64 agree. Needs every thread
/// present: outside branches, in a compute group of whole rows.
pub(super) fn exchange(c: &mut Ctx, name: &str, val: &str, row: u32) -> Result<(), String> {
    if c.group == 0 || c.group % row != 0 {
        return refuse(format!("{name}: lane exchange outside a compute group of whole {row}-lane rows"));
    }
    if !c.cond.is_empty() || c.depth > 0 {
        return refuse(format!("{name}: lane exchange inside a branch"));
    }
    c.exchange = true;
    writeln!(c.body, "    GroupMemoryBarrierWithGroupSync(); lane_x[gi] = {val}; GroupMemoryBarrierWithGroupSync();").unwrap();
    Ok(())
}

/// V_READFIRSTLANE_B32 (RDNA 2 guide 12.8 VOP1, PDF page 137; the same opcode in VOP3): an
/// SGPR takes S0 of lane FindFirst1fromLSB(exec), lane 0 when exec is zero, whatever exec
/// says of that lane. A scalar or constant S0 is the value itself. Straight code (exec is every
/// live thread): in compute with a known wave size of whole waves, the wave's first thread
/// through the lane exchange (exact); elsewhere WaveReadLaneFirst. Tree mode (`active` is this
/// thread's exec bit): every thread takes part, a ballot of the bits picks the lane, so the
/// SGPR reaches inactive threads too, as on the console.
/// inferred: outside known-size compute the PC wave may be smaller than the console's, so the
/// lane is the first of the PC wave: exact for a wave-uniform value and for the one-value-at-a-
/// time loops the instruction is used in; a different value for a non-uniform one in waves
/// over the PC wave's size. ponytail: helper pixels, which the console's exec holds, take no
/// part in HLSL's wave operations.
pub(super) fn readfirstlane(c: &mut Ctx, i: &Inst, active: Option<&str>) -> Result<(), String> {
    let name = "v_readfirstlane_b32";
    if i.ext != Ext::None {
        return refuse(format!("{name} with {:?}", i.ext));
    }
    let (d, s0) = match i.enc {
        Enc::Vop1 => (i.f(24, 17), i.f(8, 0)),
        Enc::Vop3 if i.f(15, 8) == 0 && i.f(63, 59) == 0 => (i.f(7, 0), i.f(40, 32)),
        _ => return refuse(format!("{name} with modifiers")),
    };
    if d > 105 {
        return refuse(format!("{name} into s{d} (a special register)"));
    }
    let v = c.src(s0, i.lit)?;
    // A scalar or a VGPR known uniform (computed from scalars only, in every thread present):
    // every lane holds the value, so this thread's copy is the first lane's.
    let e = if s0 < 256 || c.uni.contains(&(s0 - 256)) {
        v
    } else if let Some(a) = active {
        writeln!(c.body, "    {{ uint4 b_ = WaveActiveBallot({a}); uint l_ = b_.x != 0u ? firstbitlow(b_.x) : b_.y != 0u ? 32u + firstbitlow(b_.y) : b_.z != 0u ? 64u + firstbitlow(b_.z) : b_.w != 0u ? 96u + firstbitlow(b_.w) : WaveReadLaneFirst(WaveGetLaneIndex()); rfl_ = WaveReadLaneAt({v}, l_); }}").unwrap();
        if !c.pre.contains("uint rfl_") {
            writeln!(c.pre, "    uint rfl_ = 0u;").unwrap();
        }
        "rfl_".to_string()
    } else if c.wave != 0 && c.group != 0 && c.group % c.wave == 0 && c.cond.is_empty() && c.depth == 0 {
        let wv = c.wave;
        exchange(c, name, &v, wv)?;
        format!("lane_x[gi & ~{}u]", wv - 1)
    } else {
        format!("WaveReadLaneFirst({v})")
    };
    clobber(c, d)?;
    c.written_s.insert(d);
    c.max_s = c.max_s.max(d);
    writeln!(c.body, "    s{d} = {e};").unwrap();
    Ok(())
}

/// Vector compares into VCC (RDNA 2 guide 12.6 VOPC, 12.12 in VOP3): D[threadId] = the test;
/// the result is each thread's own bit, the HLSL bool vcc_l. V_CMPX (writes exec), other
/// destinations and the 16-bit compares other than CLASS are refused.
pub(super) fn vopc(c: &mut Ctx, i: &Inst) -> Result<(), String> {
    let name = i.name().unwrap();
    // Lane H: VOPC with SDWA (guide 13.3.8 SDWAB, Table 89): SRC0 39:32 (S0 bit 55: an SGPR),
    // SDST 46:40 when SD (47) is set, else VCC; selects 50:48 / 58:56, sign extend 51 / 59, neg
    // 52 / 60, abs 53 / 61; src1 is VSRC1 (an SGPR when S1, bit 63).
    let sd = i.ext == Ext::Sdwa && i.enc == Enc::Vopc;
    if i.ext != Ext::None && !sd {
        return refuse(format!("{name} with {:?}", i.ext));
    }
    let (s0, s1, abs, neg) = match i.enc {
        _ if sd => (if i.f(55, 55) == 1 { i.f(39, 32) } else { 256 + i.f(39, 32) }, if i.f(63, 63) == 1 { i.f(16, 9) } else { 256 + i.f(16, 9) }, i.f(53, 53) | i.f(61, 61) << 1, i.f(52, 52) | i.f(60, 60) << 1),
        Enc::Vopc => (i.f(8, 0), 256 + i.f(16, 9), 0, 0),
        _ => {
            let cmpx = name.starts_with("v_cmpx");
            if !(i.f(7, 0) == 106 || cmpx && c.tree || i.f(7, 0) < 104) || i.f(15, 15) != 0 || i.f(14, 11) != 0 {
                return refuse(format!("{name} into s{} (only VCC is lifted)", i.f(7, 0)));
            }
            (i.f(40, 32), i.f(49, 41), i.f(10, 8), i.f(63, 61))
        }
    };
    let parts: Vec<&str> = name.split('_').collect();
    // V_CMPX (guide 12.6): the result goes to EXEC: per thread, the thread's act bit (tree
    // mode, active code only).
    let cmpx = parts.get(1) == Some(&"cmpx");
    if parts.len() != 4 || !(parts[1] == "cmp" || cmpx && c.tree) {
        return refuse(format!("{name} not lifted yet"));
    }
    // Lane H: the sources are read before the destination becomes a mask (it may be one of them).
    let (a, b) = (c.src(s0, i.lit)?, c.src(s1, i.lit)?);
    let (a, b) = if sd { (sdwa_sel(&a, i.f(50, 48), i.f(51, 51) == 1)?, sdwa_sel(&b, i.f(58, 56), i.f(59, 59) == 1)?) } else { (a, b) };
    let dst = if cmpx {
        "act_".to_string()
    } else if sd && i.f(47, 47) == 1 && i.f(46, 40) != 106 {
        let r = i.f(46, 40);
        set_mask(c, r)?;
        format!("m{r}")
    } else if i.enc == Enc::Vop3 && i.f(7, 0) != 106 {
        let r = i.f(7, 0);
        set_mask(c, r)?;
        format!("m{r}")
    } else {
        "vcc_l".to_string()
    };
    let (op, ty) = (parts[2], parts[3]);
    if ty == "f16" && op == "class" && matches!(s0, 240..=248) {
        return refuse(format!("{name} with an inline float constant (f16 value)"));
    }
    if (abs | neg) != 0 && ty != "f32" {
        return refuse(format!("{name} with modifiers"));
    }
    let (fa, fb) = (fmod(&a, abs & 1 == 1, neg & 1 == 1), fmod(&b, abs >> 1 & 1 == 1, neg >> 1 & 1 == 1));
    // 16-bit compares (guide 12.6) read the low halves: f16 values compare as their exact f32
    // widening (NaN stays NaN), i16 sign-extended, u16 zero-extended.
    let (ty, fa, fb, a, b) = match ty {
        "f16" if op != "class" => ("f32", format!("f16tof32({a})"), format!("f16tof32({b})"), a, b),
        "i16" => ("i32", fa, fb, format!("asuint(asint({a} << 16u) >> 16)"), format!("asuint(asint({b} << 16u) >> 16)")),
        "u16" => ("u32", fa, fb, format!("({a} & 0xffffu)"), format!("({b} & 0xffffu)")),
        _ => (ty, fa, fb, a, b),
    };
    let e = match (ty, op) {
        (_, "f") => "false".to_string(),
        (_, "t" | "tru") => "true".to_string(),
        ("f32", "lt") => format!("({fa} < {fb})"),
        ("f32", "eq") => format!("({fa} == {fb})"),
        ("f32", "le") => format!("({fa} <= {fb})"),
        ("f32", "gt") => format!("({fa} > {fb})"),
        ("f32", "lg") => format!("({fa} < {fb} || {fa} > {fb})"),
        ("f32", "ge") => format!("({fa} >= {fb})"),
        ("f32", "o") => format!("(!isnan({fa}) && !isnan({fb}))"),
        ("f32", "u") => format!("(isnan({fa}) || isnan({fb}))"),
        ("f32", "nge") => format!("!({fa} >= {fb})"),
        ("f32", "nlg") => format!("!({fa} < {fb} || {fa} > {fb})"),
        ("f32", "ngt") => format!("!({fa} > {fb})"),
        ("f32", "nle") => format!("!({fa} <= {fb})"),
        ("f32", "neq") => format!("!({fa} == {fb})"),
        ("f32", "nlt") => format!("!({fa} < {fb})"),
        ("f32", "class") => format!("amd_class32({a}, {b})"),
        ("f16", "class") => format!("amd_class16({a} & 0xffffu, {b})"),
        ("i32" | "u32", _) => {
            let (x, y) = if ty == "i32" { (format!("asint({a})"), format!("asint({b})")) } else { (a.clone(), b.clone()) };
            let o = match op {
                "lt" => "<",
                "eq" => "==",
                "le" => "<=",
                "gt" => ">",
                "ne" => "!=",
                "ge" => ">=",
                _ => return refuse(format!("{name} not lifted yet")),
            };
            format!("({x} {o} {y})")
        }
        _ => return refuse(format!("{name} not lifted yet")),
    };
    if dst == "vcc_l" {
        use_vcc(c);
    }
    writeln!(c.body, "    {dst} = {e};").unwrap();
    Ok(())
}

pub(super) fn use_vcc(c: &mut Ctx) {
    if !c.vcc {
        c.vcc = true;
        writeln!(c.pre, "    bool vcc_l = false;").unwrap();
    }
}

/// Register r (and its pair half in wave64) now holds this thread's bit of a lane mask: `m{r}`.
pub(super) fn set_mask(c: &mut Ctx, r: u32) -> Result<(), String> {
    if r >= 104 || c.w64 && r % 2 == 1 {
        return refuse(format!("a lane mask into s{r}"));
    }
    // The pair's high half too (wave64; in straight-line code the size may be unknown).
    clobber(c, r)?;
    c.written_s.remove(&r);
    if !(c.tree && !c.w64) {
        clobber(c, r + 1)?;
        c.written_s.remove(&(r + 1));
    }
    if c.masks.insert(r) {
        let decl = format!("    bool m{r} = false;");
        if !c.pre.contains(&decl) {
            writeln!(c.pre, "{decl}").unwrap();
        }
    }
    Ok(())
}
