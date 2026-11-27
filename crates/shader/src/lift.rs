//! The lifter: console machine code to HLSL. Slice 1 lifts self-contained straight-line pixel
//! and legacy vertex programs: no branch, no memory, no register read before it is written
//! (inputs need the pipeline's input registers, not located yet), only the operations below.
//! Anything else is refused with a named reason, never guessed.
//!
//! Registers are `uint` (bit-exact); float operations go through asfloat/asuint and are
//! `precise`. Each console instruction is marked `#line <dword index + 1> "console"`.
//! Compiled with `-Gis` (strict IEEE) and `-denorm ftz`: fp32 denormals flush, as the compute
//! programs' float-mode words say (census); for graphics stages that is still an assumption.

use crate::isa::{self, Enc, Ext, Inst};
use crate::store::Program;
use std::collections::BTreeSet;
use std::fmt::Write as _;

pub const PIXEL: u32 = 0;
pub const VERTEX: u32 = 1;

/// HLSL text, profile and DXC arguments for one program.
pub struct Lifted {
    pub hlsl: String,
    pub profile: &'static str,
    /// Instruction names the program used (for the report: which emitters are exercised).
    pub ops: BTreeSet<&'static str>,
    /// A pixel program with no colour output.
    pub void: bool,
    /// Outputs: (field of the `Out` struct, its HLSL declaration). For checkers: read outputs
    /// by these fields rather than by parsing the text.
    pub outputs: Vec<(String, String)>,
}

pub const DXC_ARGS: &[&str] = &["-Gis", "-denorm", "ftz", "-HV", "2021", "-Zi", "-Qembed_debug", "-O3"];

struct Ctx {
    body: String,
    written_v: BTreeSet<u32>,
    written_s: BTreeSet<u32>,
    outs: Vec<(String, String)>, // (declaration, assignment target)
    max_v: u32,
    max_s: u32,
    /// Scalar pairs holding a copy of exec (saved around whole-quad mode).
    exec_saves: BTreeSet<u32>,
}

fn refuse<T>(why: impl Into<String>) -> Result<T, String> {
    Err(why.into())
}

const INLINE_F: [u32; 9] = [0x3f00_0000, 0xbf00_0000, 0x3f80_0000, 0xbf80_0000, 0x4000_0000, 0xc000_0000, 0x4080_0000, 0xc080_0000, 0x3e22_f983];

impl Ctx {
    /// A 32-bit source operand as an HLSL `uint` expression.
    fn src(&mut self, code: u32, lit: Option<u32>) -> Result<String, String> {
        Ok(match code {
            0..=105 => {
                if self.exec_saves.contains(&code) || code > 0 && self.exec_saves.contains(&(code - 1)) {
                    return refuse("a copy of exec used as data");
                }
                if !self.written_s.contains(&code) {
                    return refuse(format!("reads input register s{code}"));
                }
                format!("s{code}")
            }
            128..=192 => format!("{}u", code - 128),
            193..=208 => format!("{}u", (-((code - 192) as i32)) as u32),
            240..=248 => format!("0x{:08x}u", INLINE_F[(code - 240) as usize]),
            255 => format!("0x{:08x}u", lit.ok_or("literal missing")?),
            256..=511 => {
                let v = code - 256;
                if !self.written_v.contains(&v) {
                    return refuse(format!("reads input register v{v}"));
                }
                format!("v{v}")
            }
            106 | 107 => return refuse("vcc as an operand"),
            124 => return refuse("m0 as an operand"),
            126 | 127 => return refuse("exec as an operand"),
            _ => return refuse(format!("source operand code {code}")),
        })
    }
    fn vdst(&mut self, v: u32) -> String {
        self.written_v.insert(v);
        self.max_v = self.max_v.max(v);
        format!("v{v}")
    }
}

/// Float source with VOP3 abs/neg modifiers applied.
fn fmod(x: &str, abs: bool, neg: bool) -> String {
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
fn fres(e: String, omod: u32, clamp: bool) -> String {
    let e = match omod {
        1 => format!("({e} * 2.0f)"),
        2 => format!("({e} * 4.0f)"),
        3 => format!("({e} * 0.5f)"),
        _ => e,
    };
    let e = if clamp { format!("saturate({e})") } else { e };
    format!("asuint((precise float)({e}))")
}

fn valu(c: &mut Ctx, i: &Inst) -> Result<(), String> {
    let name = i.name().unwrap();
    if i.ext != Ext::None {
        return refuse(format!("{name} with {:?}", i.ext));
    }
    // Operands as (dst vgpr, [src codes], abs, neg, omod, clamp).
    let (dst, srcs, abs, neg, omod, clamp): (u32, Vec<u32>, u32, u32, u32, bool) = match i.enc {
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
    let float_ops = ["v_add_f32", "v_sub_f32", "v_subrev_f32", "v_mul_f32", "v_mac_f32", "v_mad_f32", "v_madmk_f32", "v_madak_f32", "v_min_f32", "v_max_f32", "v_mul_legacy_f32", "v_floor_f32", "v_ceil_f32", "v_trunc_f32", "v_fract_f32", "v_rndne_f32"];
    let is_float = float_ops.contains(&name);
    if !is_float && (abs != 0 || neg != 0 || omod != 0 || clamp) {
        return refuse(format!("{name} with input or output modifiers"));
    }
    let mut s = Vec::new();
    let nsrc = match (i.enc, name) {
        (_, "v_mov_b32" | "v_bfrev_b32" | "v_not_b32" | "v_floor_f32" | "v_ceil_f32" | "v_trunc_f32" | "v_fract_f32" | "v_rndne_f32" | "v_cvt_f32_u32" | "v_cvt_f32_i32") => 1,
        (_, "v_mad_f32") => 3,
        (_, "v_mac_f32") => 2,
        _ => 2,
    };
    for k in 0..nsrc {
        let code = srcs[k];
        s.push(c.src(code, i.lit)?);
    }
    let a = |k: usize| fmod(&s[k], abs >> k & 1 == 1, neg >> k & 1 == 1);
    let lit = || format!("asfloat(0x{:08x}u)", i.lit.unwrap_or(0));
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
        "v_sub_nc_u32" => format!("({} - {})", s[0], s[1]),
        "v_subrev_nc_u32" => format!("({} - {})", s[1], s[0]),
        "v_cvt_f32_u32" => format!("asuint((float){})", s[0]),
        "v_cvt_f32_i32" => format!("asuint((float)asint({}))", s[0]),
        "v_add_f32" => fres(format!("{} + {}", a(0), a(1)), omod, clamp),
        "v_sub_f32" => fres(format!("{} - {}", a(0), a(1)), omod, clamp),
        "v_subrev_f32" => fres(format!("{} - {}", a(1), a(0)), omod, clamp),
        "v_mul_f32" => fres(format!("{} * {}", a(0), a(1)), omod, clamp),
        // Not fused: the product is rounded, then the sum (precise forbids contraction).
        "v_mad_f32" => fres(format!("(precise float)({} * {}) + {}", a(0), a(1), a(2)), omod, clamp),
        "v_mac_f32" => {
            if dst > 255 || !c.written_v.contains(&dst) {
                return refuse(format!("reads input register v{dst}"));
            }
            fres(format!("(precise float)({} * {}) + asfloat(v{dst})", a(0), a(1)), omod, clamp)
        }
        "v_madmk_f32" => fres(format!("(precise float)({} * {}) + {}", a(0), lit(), a(1)), 0, false),
        "v_madak_f32" => fres(format!("(precise float)({} * {}) + {}", a(0), a(1), lit()), 0, false),
        "v_min_f32" => fres(format!("min({}, {})", a(0), a(1)), omod, clamp),
        "v_max_f32" => fres(format!("max({}, {})", a(0), a(1)), omod, clamp),
        "v_mul_legacy_f32" => fres(format!("(({0} == 0.0f || {1} == 0.0f) ? 0.0f : {0} * {1})", a(0), a(1)), omod, clamp),
        "v_floor_f32" => fres(format!("floor({})", a(0)), omod, clamp),
        "v_ceil_f32" => fres(format!("ceil({})", a(0)), omod, clamp),
        "v_trunc_f32" => fres(format!("trunc({})", a(0)), omod, clamp),
        "v_rndne_f32" => fres(format!("round({})", a(0)), omod, clamp),
        "v_fract_f32" => fres(format!("min({0} - floor({0}), asfloat(0x3f7fffffu))", a(0)), omod, clamp),
        "v_cvt_pkrtz_f16_f32" => format!("pkrtz({}, {})", s[0], s[1]),
        _ => return refuse(format!("{name} not lifted yet")),
    };
    let d = c.vdst(dst);
    writeln!(c.body, "    {d} = {expr};").unwrap();
    Ok(())
}

fn salu(c: &mut Ctx, i: &Inst) -> Result<(), String> {
    let name = i.name().unwrap();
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
        (Enc::Sop1, "s_mov_b64") if d < 104 => {
            // A data pair: two 32-bit moves (64-bit inline integers sign-extend).
            let (lo, hi) = match s0 {
                0..=104 => (c.src(s0, None)?, c.src(s0 + 1, None)?),
                128..=192 => (format!("{}u", s0 - 128), "0u".to_string()),
                193..=208 => (format!("{}u", (-((s0 - 192) as i32)) as u32), "0xffffffffu".to_string()),
                _ => return refuse(format!("s_mov_b64 from operand {s0}")),
            };
            for (k, e) in [(d, lo), (d + 1, hi)] {
                c.written_s.insert(k);
                c.max_s = c.max_s.max(k);
                writeln!(c.body, "    s{k} = {e};").unwrap();
            }
            return Ok(());
        }
        _ => {}
    }
    if d > 105 {
        return refuse(format!("{name} writing special register {d}"));
    }
    let expr = match name {
        "s_mov_b32" => c.src(w & 0xff, i.lit)?,
        "s_movk_i32" => format!("{}u", w as u16 as i16 as i32 as u32),
        _ => return refuse(format!("{name} not lifted yet")),
    };
    c.written_s.insert(d);
    c.max_s = c.max_s.max(d);
    writeln!(c.body, "    s{d} = {expr};").unwrap();
    Ok(())
}

fn export(c: &mut Ctx, i: &Inst, stage: u32) -> Result<(), String> {
    let en = i.f(3, 0);
    let target = i.f(9, 4);
    let compr = i.f(10, 10) == 1;
    let vs: Vec<u32> = (0..4).map(|k| i.f(39 + 8 * k, 32 + 8 * k)).collect();
    let mut comp = Vec::new();
    for k in 0..4u32 {
        let on = if compr { en >> (k / 2 * 2) & 3 != 0 } else { en >> k & 1 == 1 };
        if !on {
            comp.push("0.0f".to_string());
            continue;
        }
        if compr {
            let r = c.src(256 + vs[(k / 2) as usize], None)?;
            comp.push(format!("f16tof32({r} >> {}u)", (k % 2) * 16));
        } else {
            let r = c.src(256 + vs[k as usize], None)?;
            comp.push(format!("asfloat({r})"));
        }
    }
    let val = format!("float4({})", comp.join(", "));
    let (decl, field) = match (stage, target) {
        (PIXEL, 0..=7) => (format!("float4 o{target} : SV_Target{target};"), format!("o{target}")),
        (PIXEL, 9) => return Ok(()),
        (VERTEX, 12) if en == 0xf && !compr => ("float4 pos : SV_Position;".to_string(), "pos".to_string()),
        (VERTEX, 32..=63) if !compr => (format!("float4 p{} : TEXCOORD{};", target - 32, target - 32), format!("p{}", target - 32)),
        _ => return refuse(format!("export target {target} (en {en:#x}, compr {compr}) in this stage")),
    };
    if c.outs.iter().any(|o| o.1 == field) {
        return refuse(format!("export target {target} written twice"));
    }
    c.outs.push((decl, field.clone()));
    writeln!(c.body, "    o.{field} = {val};").unwrap();
    Ok(())
}

const PKRTZ: &str = "// f32 pair to f16 pair, rounding toward zero; fp32 denormals are flushed (float mode)\n\
uint f16rtz(uint x) {\n\
    uint s = (x >> 16) & 0x8000u, e = (x >> 23) & 0xffu, m = x & 0x7fffffu;\n\
    if (e == 0xffu) return s | (m != 0u ? 0x7e00u : 0x7c00u);\n\
    if (e == 0u) return s;\n\
    int h = int(e) - 127 + 15;\n\
    if (h >= 31) return s | 0x7bffu;\n\
    if (h <= 0) { uint sh = uint(14 - h); return sh > 24u ? s : s | ((m | 0x800000u) >> sh); }\n\
    return s | (uint(h) << 10) | (m >> 13);\n\
}\n\
uint pkrtz(uint a, uint b) { return f16rtz(a) | (f16rtz(b) << 16); }\n";

pub fn lift(key: &str, p: &Program) -> Result<Lifted, String> {
    if p.stage != PIXEL && p.stage != VERTEX {
        return refuse(format!("stage {} is not in slice 1", crate::census::STAGES[p.stage as usize]));
    }
    let code = isa::decode(&p.code).map_err(|e| format!("decode: {}", e.why))?;
    let mut c = Ctx { body: String::new(), written_v: BTreeSet::new(), written_s: BTreeSet::new(), outs: Vec::new(), max_v: 0, max_s: 0, exec_saves: BTreeSet::new() };
    let mut ended = false;
    let mut ops = BTreeSet::new();
    for i in &code {
        if ended {
            return refuse("code after s_endpgm");
        }
        let name = i.name().ok_or_else(|| format!("{:?} opcode {} (undocumented)", i.enc, i.op))?;
        if i.via_pc {
            return refuse("code reached by computed jump");
        }
        ops.insert(name);
        writeln!(c.body, "#line {} \"console\"", i.off / 4 + 1).unwrap();
        match i.enc {
            Enc::Sopp => match name {
                "s_endpgm" => ended = true,
                "s_nop" | "s_waitcnt" | "s_inst_prefetch" | "s_clause" | "s_setprio" | "s_waitcnt_depctr" => {}
                _ => return refuse(format!("{name}")),
            },
            Enc::Sopk if matches!(name, "s_waitcnt_vscnt" | "s_waitcnt_vmcnt" | "s_waitcnt_expcnt" | "s_waitcnt_lgkmcnt") => {}
            Enc::Vop3 if name == "v_nop" => {} // carries the program's hash in its fields
            Enc::Vop1 if name == "v_nop" => {}
            Enc::Sop1 | Enc::Sop2 | Enc::Sopk | Enc::Sopc => salu(&mut c, i)?,
            Enc::Vop1 | Enc::Vop2 | Enc::Vop3 => valu(&mut c, i)?,
            Enc::Exp => export(&mut c, i, p.stage)?,
            Enc::Vopc => return refuse("vector compare (writes vcc or exec)"),
            Enc::Smem | Enc::Mubuf | Enc::Mtbuf | Enc::Mimg | Enc::Ds | Enc::Flat | Enc::Global | Enc::Scratch => {
                return refuse(format!("memory: {name} (resource layout not lifted yet)"))
            }
            Enc::Vintrp => return refuse("interpolation (pixel input layout not located yet)"),
            Enc::Vop3p => return refuse(format!("{name} (packed math not lifted yet)")),
        }
    }
    if !ended {
        return refuse("no s_endpgm on the straight path");
    }
    if c.outs.is_empty() && p.stage == VERTEX {
        return refuse("vertex program with no position export");
    }
    let mut h = String::new();
    writeln!(h, "// Lifted from console program {key} ({}). #line = console dword index + 1.", crate::census::STAGES[p.stage as usize]).unwrap();
    h.push_str(PKRTZ);
    // A pixel program with no colour export (null export only) declares no colour output.
    let void = c.outs.is_empty();
    if void {
        writeln!(h, "void main() {{").unwrap();
    } else {
        writeln!(h, "struct Out {{").unwrap();
        for (d, _) in &c.outs {
            writeln!(h, "    {d}").unwrap();
        }
        writeln!(h, "}};\nOut main() {{\n    Out o = (Out)0;").unwrap();
    }
    for v in &c.written_v {
        writeln!(h, "    uint v{v} = 0u;").unwrap();
    }
    for s in &c.written_s {
        writeln!(h, "    uint s{s} = 0u;").unwrap();
    }
    h.push_str(&c.body);
    writeln!(h, "{}}}", if void { "" } else { "    return o;\n" }).unwrap();
    let outputs = c.outs.iter().map(|(decl, field)| (field.clone(), decl.clone())).collect();
    Ok(Lifted { hlsl: h, profile: if p.stage == PIXEL { "ps_6_6" } else { "vs_6_6" }, ops, void, outputs })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn prog(stage: u32, words: &[u32]) -> Program {
        Program { stage, code: words.iter().flat_map(|w| w.to_le_bytes()).collect(), layout: vec![], extra: vec![] }
    }

    #[test]
    fn lifts_a_constant_pixel_program_and_refuses_an_input_read() {
        // Synthetic: v_bfrev_b32 v2, 7 ; v_mov_b32 v3, 1.0 ; exp mrt1 (compr, en 0xc) v2:v3 ; s_endpgm
        let p = prog(PIXEL, &[0x7e04_7087, 0x7e06_02f2, 0xf800_0c1c, 0x8080_0302, 0xbf81_0000, isa::S_CODE_END]);
        let l = lift("t", &p).unwrap();
        assert!(l.hlsl.contains("v2 = reversebits(7u);"), "{}", l.hlsl);
        assert!(l.hlsl.contains("v3 = 0x3f800000u;"), "{}", l.hlsl);
        assert!(l.hlsl.contains("o.o1 = float4(0.0f, 0.0f, f16tof32(v3 >> 0u), f16tof32(v3 >> 16u));"), "{}", l.hlsl);
        let d = crate::dxc::Dxc::new().unwrap();
        d.compile(&l.hlsl, l.profile, DXC_ARGS).unwrap();
        // Null export only: no colour output is declared.
        let n = prog(PIXEL, &[0xf800_0890, 0x8080_8080, 0xbf81_0000, isa::S_CODE_END]);
        let ln = lift("t", &n).unwrap();
        assert!(ln.hlsl.contains("void main()") && !ln.hlsl.contains("SV_Target"), "{}", ln.hlsl);
        d.compile(&ln.hlsl, ln.profile, DXC_ARGS).unwrap();
        // v_mov_b32 v0, v5 reads v5 before any write.
        let q = prog(PIXEL, &[0x7e00_0305, 0xbf81_0000, isa::S_CODE_END]);
        assert_eq!(lift("t", &q).err().unwrap(), "reads input register v5");
    }

    // Plan 7(c): the console's v_mad_f32 rounds the product, then the sum. The DXIL must keep a
    // separate multiply and add, with no fast-math flags and no fused intrinsic.
    #[test]
    fn mad_stays_a_separate_multiply_and_add_in_dxil() {
        // Synthetic: v_mov_b32 v1, 0.5 ; v_mov_b32 v2, 2.0 ; v_mov_b32 v3, -4.0 ;
        // v_mad_f32 v4, v1, v2, v3 ; exp mrt0 v4 (en 1) ; s_endpgm
        let p = prog(PIXEL, &[0x7e02_02f0, 0x7e04_02f4, 0x7e06_02f7, 0xd541_0004, 0x040e_0501, 0xf800_0801, 0x8080_8004, 0xbf81_0000, isa::S_CODE_END]);
        let l = lift("t", &p).unwrap();
        let d = crate::dxc::Dxc::new().unwrap();
        // Constants would fold; make the inputs opaque to the optimiser through a wave intrinsic.
        let h = l.hlsl.replace("v1 = 0x3f000000u;", "v1 = WaveReadLaneFirst(0x3f000000u);").replace("v2 = 0x40000000u;", "v2 = WaveReadLaneFirst(0x40000000u);").replace("v3 = 0xc0800000u;", "v3 = WaveReadLaneFirst(0xc0800000u);");
        let dis = d.disassemble(&d.compile(&h, l.profile, DXC_ARGS).unwrap()).unwrap();
        assert!(dis.contains(" fmul ") && dis.contains(" fadd "), "{dis}");
        assert!(!dis.contains("fast") && !dis.contains("Fma") && !dis.contains("FMad"), "{dis}");
    }
}
