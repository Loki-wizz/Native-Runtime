//! Each stage's entry registers (pixel, vertex, compute prologues), interpolation and exports.

use super::*;

/// Interpolation: attribute N becomes input ATTR{N} (interpolated) or ATTRFLAT{N} (read with
/// v_interp_mov from the provoking vertex). The weights must be persp_center in v0/v1.
pub(super) fn vintrp(c: &mut Ctx, i: &Inst, weights_ok: bool) -> Result<(), String> {
    let (vsrc, chan, attr, op, vdst) = (i.f(7, 0), i.f(9, 8), i.f(15, 10), i.op, i.f(25, 18));
    let ch = ["x", "y", "z", "w"][chan as usize];
    match op {
        0 | 1 if !weights_ok => refuse("interpolation weights: the container's inputs need more than persp_center"),
        0 => {
            if vsrc != 0 {
                return refuse(format!("v_interp_p1_f32 with weight v{vsrc} (persp_center i is v0)"));
            }
            c.p1.insert(vdst, (attr, chan));
            c.written_v.remove(&vdst);
            Ok(())
        }
        1 => {
            if vsrc != 1 || c.p1.remove(&vdst) != Some((attr, chan)) {
                return refuse("v_interp_p2_f32 without its p1 or with weight other than v1");
            }
            c.attrs.entry(attr).or_default().0 = true;
            let d = c.vdst(vdst);
            writeln!(c.body, "    {d} = asuint(i.a{attr}.{ch});").unwrap();
            Ok(())
        }
        2 if vsrc == 2 => {
            c.attrs.entry(attr).or_default().1 = true;
            let d = c.vdst(vdst);
            writeln!(c.body, "    {d} = asuint(i.af{attr}.{ch});").unwrap();
            Ok(())
        }
        _ => refuse(format!("v_interp_mov_f32 of vertex {vsrc} (only P0 is lifted)")),
    }
}

/// s_sendmsg in an NGG program (RDNA 2 guide 12.5.1): message type in SIMM16[3:0]; 9 is GS
/// alloc req (lane B's skeleton). Others are refused by number.
pub(super) fn ngg_msg(c: &mut Ctx, i: &Inst) -> Result<(), String> {
    let msg = i.f(3, 0);
    if msg != 9 {
        return refuse(format!("s_sendmsg {msg} in a mesh program"));
    }
    let m0 = c.src(124, None)?;
    let t = crate::ngg::emit::alloc(c.ngg.as_mut().unwrap(), &m0)?;
    c.body.push_str(&t);
    Ok(())
}

/// f16 interpolation (RDNA 2 guide 10.4.2, 12.12): in VOP3, SRC0 is {attr_word[8],
/// attr_chan[7:6], attr[5:0]} and SRC1 the I or J VGPR. V_INTERP_P1LL_F16: D.f32 = P10.f16 *
/// I + P0.f16; V_INTERP_P2_F16: D.f16 = P20.f16 * J + S2.f32, into the low half (op_sel[3] the
/// high), the other half kept. attr_word picks the half of the attribute's 32-bit channel.
/// The PC cannot interpolate packed halves, so the vertices' values come from the attribute's
/// nointerpolation copy (GetAttributeAtVertex), P10 = P1 - P0 and P20 = P2 - P0 rounded to f16,
/// and I, J are SV_Barycentrics.yz (written to the weight VGPRs at entry). Inferred: P10/P20
/// rounded to nearest, the multiply-add fused, the f16 result rounded to nearest.
pub(super) fn interp_f16(c: &mut Ctx, i: &Inst) -> Result<(), String> {
    let name = i.name().unwrap();
    if name == "v_interp_p1lv_f16" {
        return refuse("v_interp_p1lv_f16 (16-bank form) not lifted yet");
    }
    if !c.bary {
        return refuse(format!("{name} without the barycentric weights set up"));
    }
    let (dst, s0, s1, s2) = (i.f(7, 0), i.f(40, 32), i.f(49, 41), i.f(58, 50));
    if i.f(10, 8) != 0 || i.f(15, 15) != 0 || i.f(60, 59) != 0 || i.f(63, 61) != 0 || i.f(13, 11) != 0 {
        return refuse(format!("{name} with modifiers"));
    }
    let (word, chan, attr) = (s0 >> 8 & 1, s0 >> 6 & 3, s0 & 63);
    let ch = ["x", "y", "z", "w"][chan as usize];
    c.attrs.entry(attr).or_default().1 = true;
    let h = |k: u32| format!("f16tof32(asuint(GetAttributeAtVertex(i.af{attr}, {k}).{ch}) >> {}u)", 16 * word);
    let diff = |k: u32| format!("f16tof32(f16rne(asuint({} - {})))", h(k), h(0));
    let w = c.src(s1, None)?;
    let d = format!("v{dst}");
    let hi = i.f(14, 14) == 1;
    let e = match name {
        "v_interp_p1ll_f16" => {
            c.half.remove(&dst);
            format!("asuint(fmaf({}, asfloat({w}), {}))", diff(1), h(0))
        }
        _ => {
            let r = format!("amd_fma_f16({}, asfloat({w}), asfloat({}))", diff(2), c.src(s2, None)?);
            match (hi, c.written_v.contains(&dst) || c.half.contains(&dst)) {
                (false, false) => {
                    c.half.insert(dst);
                    r
                }
                (false, true) => format!("({d} & 0xffff0000u) | {r}"),
                (true, true) => {
                    c.half.remove(&dst);
                    format!("({d} & 0xffffu) | ({r} << 16)")
                }
                (true, false) => return refuse(format!("{name} into the high half of v{dst}, whose low half is not written")),
            }
        }
    };
    let dd = c.vdst(dst);
    writeln!(c.body, "    {dd} = {e};").unwrap();
    Ok(())
}

pub(super) fn export(c: &mut Ctx, i: &Inst, stage: u32) -> Result<(), String> {
    if c.tree && stage != NGG {
        writeln!(c.body, "    exp_ = true;").unwrap();
    }
    let en = i.f(3, 0);
    let target = i.f(9, 4);
    let compr = i.f(10, 10) == 1;
    let vs: Vec<u32> = (0..4).map(|k| i.f(39 + 8 * k, 32 + 8 * k)).collect();
    if stage == NGG {
        // Lane B's skeleton: sources as uint expressions, enabled ones only.
        let mut srcs: [String; 4] = Default::default();
        for k in 0..4 {
            if en >> k & 1 == 1 {
                srcs[k] = c.src(256 + vs[k], None)?;
            }
        }
        let st = c.ngg.as_mut().unwrap();
        let t = crate::ngg::emit::export(st, target, en, compr, i.f(11, 11) == 1, srcs)?;
        c.body.push_str(&t);
        return Ok(());
    }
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
        (VERTEX, 32..=63) if !compr => {
            // Each parameter goes out twice: interpolated, and flat for pixel programs that
            // read it with v_interp_mov. The struct is laid out at the end (fixed order).
            // ponytail: doubles the interpolants; link per pipeline to export only what the
            // paired pixel programs read.
            let n = target - 32;
            if !c.vparams.insert(n) {
                return refuse(format!("export target {target} written twice"));
            }
            writeln!(c.body, "    o.p{n} = {val};\n    o.pf{n} = {val};").unwrap();
            return Ok(());
        }
        _ => return refuse(format!("export target {target} (en {en:#x}, compr {compr}) in this stage")),
    };
    if c.outs.iter().any(|o| o.1 == field) {
        return refuse(format!("export target {target} written twice"));
    }
    c.outs.push((decl, field.clone()));
    writeln!(c.body, "    o.{field} = {val};").unwrap();
    Ok(())
}

/// Pixel entry registers.
// Pixel input VGPRs (inferred; the RDNA 2 guide lists only the compute ones, 3.12; lane X
// D-08, X-544..547, from the records whose enable word is known): persp_center (v0, v1)
// when the program interpolates, else one unread dummy (v0); then pos_z and pos_w when z and
// w are read, then the fixed-point position (x in bits 15:0, y in 31:16) when xy is read.
// One block after the weights is the fixed position, three are z, w, fixed; two (z or w,
// then fixed) are refused by name. The fixed position may only be read as 16-bit halves
// (SDWA word selects): any other read means the block is something else, and is refused.
// f16 interpolation: the weight VGPRs v0, v1 (persp_center I, J) are SV_Barycentrics.yz.
pub(super) fn pixel_prologue(c: &mut Ctx, env: &Env, code: &[Inst], weights_ok: bool) -> Result<(), String> {
    if code.iter().any(|i| i.name().is_some_and(|n| n.starts_with("v_interp") && n.ends_with("f16"))) {
        if !weights_ok {
            let modes: BTreeSet<u32> = env.psv_inputs.iter().flatten().filter(|x| x.kind == 0).map(|x| x.interpolation).collect();
            let kinds: BTreeSet<u32> = env.psv_inputs.iter().flatten().map(|x| x.kind as u32).filter(|&k| k != 0 && k != 3).collect();
            return refuse(format!("f16 interpolation with inputs other than persp_center ones (DXIL modes {modes:?}, system values {kinds:?})"));
        }
        c.bary = true;
        for (k, comp) in [(0, "y"), (1, "z")] {
            let d = c.vdst(k);
            writeln!(c.body, "    {d} = asuint(bary_.{comp});").unwrap();
        }
    }
    // The front face has a block only when the input enable word loads it (bit 12): 996
    // programs declare SV_IsFrontFace with the word 0xb02, and their code reads the fixed
    // position right after pos_w (lane X X-633, D-12). Without the word, the declaration decides.
    let front = match env.ps_ena {
        Some(e) => e >> 12 & 1 == 1,
        None => env.psv_inputs.as_ref().is_some_and(|ins| ins.iter().any(|x| x.kind == 13)),
    };
    if weights_ok && front && !env.psv_inputs.as_ref().is_some_and(|ins| ins.iter().any(|x| x.kind == 3)) {
        // Front face without a position: its block follows the weights.
        let interp = code.iter().any(|i| i.enc == Enc::Vintrp && i.op != 2 || i.name().is_some_and(|n| n.starts_with("v_interp") && n.ends_with("f16")));
        front_face(code, if interp { 2 } else { 1 })?;
    }
    if weights_ok && env.psv_inputs.as_ref().is_some_and(|ins| ins.iter().any(|x| x.kind == 3)) {
        let interp = code.iter().any(|i| i.enc == Enc::Vintrp && i.op != 2 || i.name().is_some_and(|n| n.starts_with("v_interp") && n.ends_with("f16")));
        let base = if interp { 2 } else { 1 };
        let ins = crate::psin::inputs_read(&code);
        // With the container's SV_Position read mask (X-589): pos_z iff z is read, pos_w iff w,
        // the fixed position iff x or y, in that order after the weights.
        if let Some(m) = env.pos_read {
            let mut r = base;
            for (bit, comp) in [(4u8, "z"), (8u8, "w")] {
                if m & bit != 0 {
                    let d = c.vdst(r);
                    writeln!(c.body, "    {d} = asuint(i.pos_.{comp});").unwrap();
                    c.pos_used = true;
                    r += 1;
                }
            }
            if front {
                front_face(code, r)?;
                r += 1;
            }
            if m & 3 != 0 {
                c.fixed = Some(r);
            }
        } else if front {
            return refuse("pixel inputs: SV_IsFrontFace without the container's SV_Position read mask");
        } else {
        match ins.iter().filter(|&&v| v >= base && v < base + 3).max().map(|h| h - base + 1) {
            None => {}
            Some(1) => c.fixed = Some(base),
            Some(3) => {
                for (k, comp) in [(base, "z"), (base + 1, "w")] {
                    let d = c.vdst(k);
                    writeln!(c.body, "    {d} = asuint(i.pos_.{comp});").unwrap();
                }
                c.pos_used = true;
                c.fixed = Some(base + 2);
            }
            Some(_) => return refuse(format!("pixel inputs: z or w before the fixed position (v{} read; which one is not known)", base + 1)),
        }
        }
    }
    Ok(())
}

/// The front-face block (SPI order: after pos_w, before the fixed position; inferred, lane X
/// D-11): one VGPR. Its value format (which bits say front or back) is not known yet, so a read
/// of it is refused by name.
fn front_face(code: &[Inst], r: u32) -> Result<(), String> {
    if crate::psin::inputs_read(code).contains(&r) {
        return refuse(format!("reads the front-face input v{r} (its value format is not known yet: lane X D-11)"));
    }
    Ok(())
}

/// Vertex entry registers.
// A vertex program whose container declares SV_VertexID (PSV semantic kind 1) reads it in
// v0: the console code was compiled from that input, so v0 holds its value.
// Legacy vertex programs (D-05, inferred, ledger X-418/X-419): v0 = the vertex index (0, 1, 2..
// for Draw, the raw index for DrawIndexed: SV_VertexID as measured on WARP by lane B); s[0:1]
// = the table of 16-byte vertex-buffer descriptors, one per input slot; s2 = the start vertex
// (Draw) or base vertex (DrawIndexed): SV_StartVertexLocation (SM 6.8; lane B measured both on
// WARP and the 3080).
pub(super) fn vertex_prologue(c: &mut Ctx, env: &Env, code: &[Inst]) -> Result<(), String> {
    let d = c.vdst(0);
    writeln!(c.body, "    {d} = vid;").unwrap();
    // v3 = SV_InstanceID (inferred, lane X X-547: every vertex program that reads v3
    // declares it, none without it reads v3; v1 and v2 are never read).
    if crate::psin::inputs_read(&code).contains(&3) {
        if !env.psv_inputs.as_ref().is_some_and(|ins| ins.iter().any(|x| x.kind == 2)) {
            return refuse("reads v3 without declaring SV_InstanceID");
        }
        c.iid = true;
        let d = c.vdst(3);
        writeln!(c.body, "    {d} = iid;").unwrap();
    }
    c.sym.insert(0, Sym::Vb(0));
    c.sym.insert(1, Sym::Vb(1));
    c.written_s.insert(2);
    c.max_s = c.max_s.max(2);
    c.draw = true;
    writeln!(c.body, "    s2 = asuint(svl);").unwrap();
    Ok(())
}

/// Compute entry registers; returns the thread-group size.
// Compute launch state (RDNA 2 guide 3.12): user registers, then the thread-group id x/y/z
// for each enabled one; v0..v2 = the thread id in the group. The enables come from the
// store's dispatch blob word 6, read as COMPUTE_PGM_RSRC2 (user_sgpr 5:1, tgid_x/y/z_en
// 7/8/9, tg_size_en 10, tidig_comp_cnt 12:11; AMD register spec, inferred from the data).
// Word 5 is COMPUTE_PGM_RSRC1: fp32 denormals must be flushed (the DXC flag), IEEE mode off
// (min/max return the non-NaN operand), DX10 clamp on (saturate of NaN is 0).
pub(super) fn compute_prologue(c: &mut Ctx, p: &Program, env: &Env) -> Result<[u32; 3], String> {
    let nt = env.numthreads.ok_or("compute program without a thread-group size (PSV0)")?;
    let b = p.extra.first().filter(|b| b.len() >= 28).ok_or("compute program without its dispatch blob")?;
    let w = |k: usize| u32::from_le_bytes(b[4 * k..4 * k + 4].try_into().unwrap());
    let (r1, r2) = (w(5), w(6));
    if p.stage == COMPUTE {
        compute::setup(c, r2, &p.code);
    }
    if r1 >> 16 & 3 != 0 || r1 >> 23 & 1 != 0 || r1 >> 21 & 1 != 1 {
        return refuse(format!("compute float mode {:#x} (fp32 denormals kept, IEEE mode or no DX10 clamp)", r1 >> 12 & 0xff));
    }
    let mut r = r2 >> 1 & 0x1f;
    for (k, ch) in ["x", "y", "z"].iter().enumerate() {
        if r2 >> (7 + k) & 1 == 1 {
            c.sym.remove(&r);
            c.written_s.insert(r);
            c.max_s = c.max_s.max(r);
            writeln!(c.body, "    s{r} = gid.{ch};").unwrap();
            r += 1;
        }
    }
    // tg_size_en: {first_wave, 6'h0, wave_id_in_group[4:0], 2'h0, ordered_append_term[11:0],
    // threadgroup_size_in_waves[5:0]} (guide 3.12). The ordered-append term is 0 here
    // (ordered append is not lifted); first_wave is taken as the group's first wave.
    if r2 >> 10 & 1 != 0 {
        let wv = if w(4) >> 20 & 1 == 1 { 32 } else { 64 };
        let n = nt[0] * nt[1] * nt[2];
        c.sym.remove(&r);
        c.written_s.insert(r);
        c.max_s = c.max_s.max(r);
        writeln!(c.body, "    s{r} = ((gi / {wv}u == 0u) ? 0x80000000u : 0u) | ((gi / {wv}u) << 20) | {}u;", n.div_ceil(wv)).unwrap();
    }
    for k in 0..=(r2 >> 11 & 3).min(2) {
        let d = c.vdst(k);
        writeln!(c.body, "    {d} = tid.{};", ["x", "y", "z"][k as usize]).unwrap();
    }
    c.group = nt[0] * nt[1] * nt[2];
    // Wave size: dispatch blob word 4 bit 20 is set for every program the structurer proves
    // wave32 (1,479) and clear for every one it proves wave64 (781); data-fitted, inferred.
    c.wave = if w(4) >> 20 & 1 == 1 { 32 } else { 64 };
    Ok(nt)
}
