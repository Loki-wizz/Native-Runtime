//! The SALU table: scalar ALU instructions.

use super::*;

pub(super) fn salu(c: &mut Ctx, i: &Inst) -> Result<(), String> {
    let name = i.name().unwrap();
    if c.group > 0 && compute::mask_count(c, i)? {
        return Ok(());
    }
    let w = i.w[0];
    let d = w >> 16 & 0x7f;
    let (s0, s1) = (w & 0xff, w >> 8 & 0xff);
    const EXEC: u32 = 126;
    // Straight-line code only switches exec between the entry mask and whole-quad mode: saving
    // it, s_wqm_b64 and restoring it change no thread's results in HLSL (helper threads are
    // the runtime's), so they lift to nothing.
    match (i.enc, name) {
        (Enc::Sop1, "s_mov_b64") if s0 == EXEC && d < 105 => {
            c.exec_saves.insert(d);
            return Ok(());
        }
        (Enc::Sop1, "s_wqm_b64") if s0 == EXEC && d == EXEC => return Ok(()),
        (Enc::Sop1, "s_mov_b64") if d == EXEC && c.exec_saves.contains(&s0) => return Ok(()),
        (Enc::Sop2, "s_and_b64") if d == EXEC && ((s0 == EXEC && c.exec_saves.contains(&s1)) || (s1 == EXEC && c.exec_saves.contains(&s0))) => return Ok(()),
        (Enc::Sop1, "s_mov_b64") if views::mov64(c, d, s0)? => return Ok(()),
        (Enc::Sop1, "s_mov_b64") if d < 104 && s0 < 104 && matches!((c.sym.get(&s0), c.sym.get(&(s0 + 1))), (Some(Sym::Vb(0)), Some(Sym::Vb(1)))) => {
            set_sym(c, d, Sym::Vb(0))?;
            set_sym(c, d + 1, Sym::Vb(1))?;
            return Ok(());
        }
        // Lane H: a table pointer plus a constant byte offset stays a table pointer (the program
        // reaches a descriptor further into its table; the high half it pairs with is 0, X-614).
        (Enc::Sop2, "s_add_u32" | "s_add_i32") if d <= 105 && matches!(c.sym.get(&s0), Some(Sym::Table(_) | Sym::TableAt(..))) && konst_of(c, s1, i.lit).is_some() => {
            let (t, o) = match c.sym[&s0] { Sym::Table(t) => (t, 0), Sym::TableAt(t, o) => (t, o), _ => unreachable!() };
            let k = konst_of(c, s1, i.lit).unwrap();
            set_sym(c, d, Sym::TableAt(t, o.wrapping_add(k)))?;
            // SCC (the carry) is not known here.
            c.scc = true;
            c.scc_junk = true;
            return Ok(());
        }
        // Lane H: a copy of a descriptor's (or table pointer's) two dwords stays symbolic, as
        // s_mov_b32 copies one (386 compute programs copy a V# this way).
        (Enc::Sop1, "s_mov_b64") if d < 104 && s0 < 104 && c.sym.contains_key(&s0) && c.sym.contains_key(&(s0 + 1)) => {
            let (lo, hi) = (c.sym[&s0], c.sym[&(s0 + 1)]);
            set_sym(c, d, lo)?;
            set_sym(c, d + 1, hi)?;
            return Ok(());
        }
        // The compiler's raw-view rewrite of a loaded buffer descriptor (guide 8.1.8 Table 35/37:
        // STRIDE dword 1 29:16, NUM_RECORDS dword 2, OOB_SELECT dword 3 29:28): stride = max(1,
        // dword1[29:16]); dword 2 *= stride; OOB_SELECT = 3 (raw, bytes); dword 1 stride = 0. The
        // range is the same bytes, and lane C's view is raw already: the parts stay the binding.
        (Enc::Sop2, _) if d <= 105 && desc_part(c, name, s0, s1, i.lit).is_some() => {
            let part = desc_part(c, name, s0, s1, i.lit).unwrap();
            set_sym(c, d, part)?;
            c.scc_junk = true;
            return Ok(());
        }
        // The program masks the table pointer's high half to its 40-bit address: still the pointer.
        (Enc::Sop2, "s_bfe_u32") if d <= 105 && matches!(c.sym.get(&s0), Some(Sym::Vb(1))) && konst_of(c, s1, i.lit).is_some_and(|b| b & 31 == 0 && (b >> 16 & 0x7f) >= 8) => {
            set_sym(c, d, Sym::Vb(1))?;
            c.scc = true;
        c.scc_junk = false;
            writeln!(c.body, "    scc = 1u;").unwrap();
            return Ok(());
        }
        (Enc::Sop1, "s_mov_b64") if d < 104 => {
            // A data pair: two 32-bit moves (64-bit inline integers sign-extend).
            let (lo, hi) = match s0 {
                0..=104 => (c.src(s0, None)?, c.src(s0 + 1, None)?),
                128..=192 => (format!("{}u", s0 - 128), "0u".to_string()),
                193..=208 => (format!("{}u", (-((s0 - 192) as i32)) as u32), "0xffffffffu".to_string()),
                // RDNA 2 guide 6.2.1, literal expansion to 64 bits: zero extended for unsigned,
                // sign extended for signed operands; both agree below 0x80000000 (B64 is
                // neither, so larger literals are refused).
                255 if i.lit.is_some_and(|l| l < 0x8000_0000) => (format!("0x{:08x}u", i.lit.unwrap()), "0u".to_string()),
                _ => return refuse(format!("s_mov_b64 from operand {s0}")),
            };
            let consts = match s0 {
                128..=192 => Some((s0 - 128, 0)),
                193..=208 => Some(((-((s0 - 192) as i32)) as u32, u32::MAX)),
                255 => i.lit.map(|l| (l, 0)),
                _ => None,
            };
            for (k, e) in [(d, lo), (d + 1, hi)] {
                clobber(c, k)?;
                if let (Some((l, h)), true) = (consts, c.cond.is_empty()) {
                    c.konst.insert(k, if k == d { l } else { h });
                }
                c.written_s.insert(k);
                c.max_s = c.max_s.max(k);
                writeln!(c.body, "    s{k} = {e};").unwrap();
            }
            return Ok(());
        }
        // S_BFM_B64 (guide 12.1 SOP2, PDF page 113): D.u64 = ((1 << S0.u[5:0]) - 1) << S1.u[5:0],
        // from two 32-bit sources into a pair; SCC is not written.
        (Enc::Sop2, "s_bfm_b64") if d < 104 => {
            let (a, b) = (c.src(s0, i.lit)?, c.src(s1, i.lit)?);
            let k = konst_of(c, s0, i.lit).zip(konst_of(c, s1, i.lit)).map(|(a, b)| ((1u64 << (a & 63)).wrapping_sub(1)) << (b & 63));
            for r in [d, d + 1] {
                clobber(c, r)?;
                if let (Some(m), true) = (k, c.cond.is_empty()) {
                    c.konst.insert(r, if r == d { m as u32 } else { (m >> 32) as u32 });
                }
                c.written_s.insert(r);
                c.max_s = c.max_s.max(r);
            }
            writeln!(c.body, "    {{ uint64_t m_ = (((uint64_t)1 << ({a} & 63u)) - 1) << ({b} & 63u); s{d} = (uint)m_; s{} = (uint)(m_ >> 32); }}", d + 1).unwrap();
            return Ok(());
        }
        // A copy of a table pointer or a descriptor dword stays symbolic.
        (Enc::Sop1, "s_mov_b32") if s0 <= 105 && c.sym.contains_key(&s0) && d <= 105 => {
            let x = c.sym[&s0];
            set_sym(c, d, x)?;
            return Ok(());
        }
        // Dword 1 of a buffer descriptor built over a root address: the high half OR'd with
        // constant bits. SCC = result != 0, which holds when the bits are not 0.
        (Enc::Sop2, "s_or_b32") if d <= 105 && matches!(c.sym.get(&s0), Some(Sym::Root(_, 1))) => {
            let Some(&Sym::Root(p, _)) = c.sym.get(&s0) else { unreachable!() };
            let bits = konst_of(c, s1, i.lit).filter(|&b| b != 0).ok_or("s_or_b32 of a root address with a non-constant or zero")?;
            set_sym(c, d, Sym::RootW1(p, bits))?;
            c.scc = true;
        c.scc_junk = false;
            writeln!(c.body, "    scc = 1u;").unwrap();
            return Ok(());
        }
        // m0 carries the primitive's attribute offset for v_interp; HLSL inputs need none.
        (Enc::Sop1, "s_mov_b32") if d == 124 && c.ngg.is_none() => return Ok(()),
        _ => {}
    }
    if d > 105 && !(d == 124 && c.ngg.is_some()) {
        return refuse(format!("{name} writing special register {d}"));
    }
    // Each op: the result, and the SCC it sets (RDNA 2 guide, 12.1 SOP2, 12.2 SOPK, 12.3 SOP1,
    // 12.4 SOPC pseudocode, read 2026-11-27). S_BFE widths >= 32: not stated, taken as all bits.
    let simm = w as u16 as i16 as i32 as u32;
    let old = |c: &mut Ctx| c.src(d, None);
    let need_scc = |c: &Ctx| if c.scc_junk { refuse(format!("{name} reads SCC set by a descriptor op")) } else if c.scc { Ok(()) } else { refuse(format!("{name} reads SCC before it is set")) };
    let (expr, scc): (Option<String>, Option<String>) = match i.enc {
        Enc::Sopc => {
            let (a, b) = (c.src(s0, i.lit)?, c.src(s1, i.lit)?);
            let cmp = |op: &str, signed: bool| if signed { format!("(asint({a}) {op} asint({b}))") } else { format!("({a} {op} {b})") };
            let e = match name {
                "s_cmp_eq_i32" | "s_cmp_eq_u32" => cmp("==", false),
                "s_cmp_lg_i32" | "s_cmp_lg_u32" => cmp("!=", false),
                "s_cmp_gt_i32" => cmp(">", true),
                "s_cmp_ge_i32" => cmp(">=", true),
                "s_cmp_lt_i32" => cmp("<", true),
                "s_cmp_le_i32" => cmp("<=", true),
                "s_cmp_gt_u32" => cmp(">", false),
                "s_cmp_ge_u32" => cmp(">=", false),
                "s_cmp_lt_u32" => cmp("<", false),
                "s_cmp_le_u32" => cmp("<=", false),
                "s_bitcmp0_b32" => format!("((({a} >> ({b} & 31u)) & 1u) == 0u)"),
                "s_bitcmp1_b32" => format!("((({a} >> ({b} & 31u)) & 1u) == 1u)"),
                _ => return refuse(format!("{name} not lifted yet")),
            };
            (None, Some(format!("{e} ? 1u : 0u")))
        }
        Enc::Sopk => match name {
            // Lane H: S_SETREG_IMM32_B32 (guide 5.8, hardware registers; SIMM16: id 5:0, offset
            // 10:6, size - 1 15:11). FLAT_SCRATCH_LO/HI (20, 21) set the base only flat and scratch
            // memory use (both refused by name); MODE round fields (bits 3:0) set to 0 are round to
            // nearest even, HLSL's own rounding. Other writes are refused naming the register.
            "s_setreg_imm32_b32" => {
                let (id, off, size) = (w & 0x3f, w >> 6 & 0x1f, (w >> 11 & 0x1f) + 1);
                let v = i.lit.ok_or("literal missing")?;
                let field = if size >= 32 { u32::MAX } else { ((1u32 << size) - 1) << off };
                return match id {
                    20 | 21 => Ok(()),
                    1 if field & !0xf == 0 && v & ((1u32 << size.min(31)) - 1) == 0 => Ok(()),
                    _ => refuse(format!("{name} of hardware register {id} (bits {off}..{}, value {v:#x})", off + size - 1)),
                };
            }
            "s_movk_i32" => (Some(format!("{simm}u")), None),
            "s_cmovk_i32" => {
                need_scc(c)?;
                let o = old(c)?;
                (Some(format!("(scc != 0u ? {simm}u : {o})")), None)
            }
            "s_addk_i32" => {
                let o = old(c)?;
                (Some(format!("({o} + {simm}u)")), Some(format!("((({o} ^ ({o} + {simm}u)) & ({simm}u ^ ({o} + {simm}u))) >> 31)")))
            }
            "s_mulk_i32" => {
                let o = old(c)?;
                (Some(format!("({o} * {simm}u)")), None)
            }
            n if n.starts_with("s_cmpk_") => {
                let o = old(c)?;
                let (op, signed, imm) = match n {
                    "s_cmpk_eq_i32" | "s_cmpk_eq_u32" => ("==", false, if n.ends_with("i32") { simm } else { w & 0xffff }),
                    "s_cmpk_lg_i32" | "s_cmpk_lg_u32" => ("!=", false, if n.ends_with("i32") { simm } else { w & 0xffff }),
                    "s_cmpk_gt_i32" => (">", true, simm),
                    "s_cmpk_ge_i32" => (">=", true, simm),
                    "s_cmpk_lt_i32" => ("<", true, simm),
                    "s_cmpk_le_i32" => ("<=", true, simm),
                    "s_cmpk_gt_u32" => (">", false, w & 0xffff),
                    "s_cmpk_ge_u32" => (">=", false, w & 0xffff),
                    "s_cmpk_lt_u32" => ("<", false, w & 0xffff),
                    "s_cmpk_le_u32" => ("<=", false, w & 0xffff),
                    _ => return refuse(format!("{name} not lifted yet")),
                };
                let e = if signed { format!("(asint({o}) {op} asint({imm}u))") } else { format!("({o} {op} {imm}u)") };
                c.scc = true;
        c.scc_junk = false;
                writeln!(c.body, "    scc = {e} ? 1u : 0u;").unwrap();
                return Ok(());
            }
            _ => return refuse(format!("{name} not lifted yet")),
        },
        Enc::Sop1 => {
            let a = c.src(s0, i.lit)?;
            match name {
                "s_mov_b32" => (Some(a), None),
                "s_not_b32" => (Some(format!("(~{a})")), Some(format!("(~{a}) != 0u ? 1u : 0u"))),
                "s_brev_b32" => (Some(format!("reversebits({a})")), None),
                // S_BITSET0/1_B32 (guide 12.3): D.u[S0.u[4:0]] = 0 / 1, the other bits of D kept.
                "s_bitset0_b32" | "s_bitset1_b32" => {
                    let o = old(c)?;
                    let e = if name == "s_bitset0_b32" { format!("({o} & ~(1u << ({a} & 31u)))") } else { format!("({o} | (1u << ({a} & 31u)))") };
                    (Some(e), None)
                }
                "s_bcnt1_i32_b32" => (Some(format!("countbits({a})")), Some(format!("{a} != 0u ? 1u : 0u"))),
                "s_bcnt0_i32_b32" => (Some(format!("countbits(~{a})")), Some(format!("~{a} != 0u ? 1u : 0u"))),
                "s_ff1_i32_b32" => (Some(format!("firstbitlow({a})")), None),
                "s_ff0_i32_b32" => (Some(format!("firstbitlow(~{a})")), None),
                "s_flbit_i32_b32" => (Some(format!("({a} == 0u ? 0xffffffffu : 31u - firstbithigh({a}))")), None),
                "s_sext_i32_i8" => (Some(format!("asuint((asint({a}) << 24) >> 24)")), None),
                "s_sext_i32_i16" => (Some(format!("asuint((asint({a}) << 16) >> 16)")), None),
                "s_abs_i32" => (Some(format!("asuint(abs(asint({a})))")), Some(format!("{a} != 0u ? 1u : 0u"))),
                "s_cmov_b32" => {
                    need_scc(c)?;
                    let o = old(c)?;
                    (Some(format!("(scc != 0u ? {a} : {o})")), None)
                }
                // Lane H (guide 12.3 SOP1): one bit of D, at S0[4:0], set to 0 or 1; SCC kept.
                "s_bitset0_b32" => {
                    let o = old(c)?;
                    (Some(format!("({o} & ~(1u << ({a} & 31u)))")), None)
                }
                "s_bitset1_b32" => {
                    let o = old(c)?;
                    (Some(format!("({o} | (1u << ({a} & 31u)))")), None)
                }
                _ => return refuse(format!("{name} not lifted yet")),
            }
        }
        _ => {
            let (a, b) = (c.src(s0, i.lit)?, c.src(s1, i.lit)?);
            let nz = |e: &str| Some(format!("({e}) != 0u ? 1u : 0u"));
            let wide = |e: String| format!("((uint64_t){e})");
            match name {
                "s_and_b32" => (Some(format!("({a} & {b})")), nz(&format!("{a} & {b}"))),
                "s_or_b32" => (Some(format!("({a} | {b})")), nz(&format!("{a} | {b}"))),
                "s_xor_b32" => (Some(format!("({a} ^ {b})")), nz(&format!("{a} ^ {b}"))),
                "s_andn2_b32" => (Some(format!("({a} & ~{b})")), nz(&format!("{a} & ~{b}"))),
                "s_orn2_b32" => (Some(format!("({a} | ~{b})")), nz(&format!("{a} | ~{b}"))),
                "s_nand_b32" => (Some(format!("~({a} & {b})")), nz(&format!("~({a} & {b})"))),
                "s_nor_b32" => (Some(format!("~({a} | {b})")), nz(&format!("~({a} | {b})"))),
                "s_xnor_b32" => (Some(format!("~({a} ^ {b})")), nz(&format!("~({a} ^ {b})"))),
                "s_lshl_b32" => (Some(format!("({a} << ({b} & 31u))")), nz(&format!("{a} << ({b} & 31u)"))),
                "s_lshr_b32" => (Some(format!("({a} >> ({b} & 31u))")), nz(&format!("{a} >> ({b} & 31u)"))),
                "s_ashr_i32" => (Some(format!("asuint(asint({a}) >> ({b} & 31u))")), nz(&format!("asuint(asint({a}) >> ({b} & 31u))"))),
                "s_add_u32" => (Some(format!("({a} + {b})")), Some(format!("({a} + {b}) < {a} ? 1u : 0u"))),
                "s_sub_u32" => (Some(format!("({a} - {b})")), Some(format!("{b} > {a} ? 1u : 0u"))),
                "s_add_i32" => (Some(format!("({a} + {b})")), Some(format!("((({a} ^ ({a} + {b})) & ({b} ^ ({a} + {b}))) >> 31)"))),
                "s_sub_i32" => (Some(format!("({a} - {b})")), Some(format!("((({a} ^ {b}) & ({a} ^ ({a} - {b}))) >> 31)"))),
                "s_addc_u32" => {
                    need_scc(c)?;
                    let sum = format!("({} + {} + (uint64_t)scc)", wide(a.clone()), wide(b.clone()));
                    (Some(format!("(uint){sum}")), Some(format!("(uint)({sum} >> 32)")))
                }
                "s_subb_u32" => {
                    need_scc(c)?;
                    let dif = format!("({} - {} - (uint64_t)scc)", wide(a.clone()), wide(b.clone()));
                    (Some(format!("(uint){dif}")), Some(format!("(uint)(({dif} >> 32) & 1u)")))
                }
                "s_mul_i32" => (Some(format!("({a} * {b})")), None),
                "s_mul_hi_u32" => (Some(format!("(uint)(({} * {}) >> 32)", wide(a.clone()), wide(b.clone()))), None),
                "s_mul_hi_i32" => (Some(format!("(uint)(((int64_t)asint({a}) * (int64_t)asint({b})) >> 32)")), None),
                "s_min_u32" => (Some(format!("min({a}, {b})")), Some(format!("{a} < {b} ? 1u : 0u"))),
                "s_max_u32" => (Some(format!("max({a}, {b})")), Some(format!("{a} > {b} ? 1u : 0u"))),
                "s_min_i32" => (Some(format!("asuint(min(asint({a}), asint({b})))")), Some(format!("asint({a}) < asint({b}) ? 1u : 0u"))),
                "s_max_i32" => (Some(format!("asuint(max(asint({a}), asint({b})))")), Some(format!("asint({a}) > asint({b}) ? 1u : 0u"))),
                "s_bfm_b32" => (Some(format!("(((1u << ({a} & 31u)) - 1u) << ({b} & 31u))")), None),
                "s_bfe_u32" => {
                    let e = format!("bfe_u({a}, {b} & 31u, ({b} >> 16) & 0x7fu)");
                    (Some(e.clone()), nz(&e))
                }
                "s_bfe_i32" => {
                    let e = format!("bfe_i({a}, {b} & 31u, ({b} >> 16) & 0x7fu)");
                    (Some(e.clone()), nz(&e))
                }
                "s_cselect_b32" => {
                    need_scc(c)?;
                    (Some(format!("(scc != 0u ? {a} : {b})")), None)
                }
                "s_lshl1_add_u32" | "s_lshl2_add_u32" | "s_lshl3_add_u32" | "s_lshl4_add_u32" => {
                    let n = name.as_bytes()[6] - b'0';
                    let sum = format!("(({} << {n}) + {})", wide(a.clone()), wide(b.clone()));
                    (Some(format!("(uint){sum}")), Some(format!("(uint)({sum} >> 32) != 0u ? 1u : 0u")))
                }
                "s_pack_ll_b32_b16" => (Some(format!("(({a} & 0xffffu) | ({b} << 16))")), None),
                "s_pack_lh_b32_b16" => (Some(format!("(({a} & 0xffffu) | ({b} & 0xffff0000u))")), None),
                "s_pack_hh_b32_b16" => (Some(format!("(({a} >> 16) | ({b} & 0xffff0000u))")), None),
                _ => return refuse(format!("{name} not lifted yet")),
            }
        }
    };
    // Both from the old values (an op may read SCC and the register it writes).
    let Some(expr) = expr else {
        if let Some(e) = scc {
            c.scc = true;
        c.scc_junk = false;
            writeln!(c.body, "    scc = {e};").unwrap();
        }
        return Ok(());
    };
    let expr = if let Some(e) = scc {
        c.scc = true;
        c.scc_junk = false;
        clobber(c, d)?;
        writeln!(c.body, "    {{ uint r_ = {expr}; scc = {e}; s{d} = r_; }}").unwrap();
        c.written_s.insert(d);
        c.max_s = c.max_s.max(d);
        return Ok(());
    } else {
        expr
    };
    clobber(c, d)?;
    c.written_s.insert(d);
    c.max_s = c.max_s.max(d);
    // Constants fold through the moves and bit-field ops that build descriptors in registers
    // (a static sampler's S#, for one). Semantics as emitted above.
    if c.cond.is_empty() {
        let (a, b) = (konst_of(c, s0, i.lit), konst_of(c, s1, i.lit));
        let v = match (i.enc, name) {
            (Enc::Sop1, "s_mov_b32") => a,
            // S_BREV_B32 (guide 12.3): D = S0 with its bits reversed (masks built by the compiler).
            (Enc::Sop1, "s_brev_b32") => a.map(u32::reverse_bits),
            (Enc::Sopk, "s_movk_i32") => Some(simm),
            (Enc::Sop2, "s_bfm_b32") => a.zip(b).map(|(a, b)| ((1u32 << (a & 31)).wrapping_sub(1)) << (b & 31)),
            (Enc::Sop2, "s_or_b32") => a.zip(b).map(|(a, b)| a | b),
            (Enc::Sop2, "s_and_b32") => a.zip(b).map(|(a, b)| a & b),
            (Enc::Sop2, "s_lshl_b32") => a.zip(b).map(|(a, b)| a << (b & 31)),
            _ => None,
        };
        if let Some(v) = v {
            c.konst.insert(d, v);
        }
    }
    writeln!(c.body, "    s{d} = {expr};").unwrap();
    Ok(())
}
