//! Image operations: MIMG loads, stores and samples, their addresses and samplers.

use super::*;

/// RDNA 2 guide 13.7 (MIMG fields; DIM 0-7), 8.2.4 Table 43 and 8.2.5 (address order {offset}
/// {bias} {z-compare} {derivatives} {body}, the level last in the body). Image sampling: image_sample (implicit derivatives, pixel programs), _lz (level 0), _l
/// (explicit level), _b (bias). Addresses are the vector registers from vaddr, or the NSA list;
/// the order is bias, coordinates, level. dmask picks the channels written, in order.
pub(super) fn mimg(c: &mut Ctx, i: &Inst, stage: u32) -> Result<(), String> {
    let name = i.name().unwrap();
    let (nsa, dim, dmask) = (i.f(2, 1), i.f(5, 3), i.f(11, 8));
    let (unorm, r128, tfe, lwe) = (i.f(12, 12), i.f(15, 15), i.f(16, 16), i.f(17, 17));
    let (vaddr, vdata, srsrc, ssamp, a16, d16) = (i.f(39, 32), i.f(47, 40), i.f(52, 48) * 4, i.f(57, 53) * 4, i.f(62, 62), i.f(63, 63));
    let (bias, lod) = match name {
        "image_sample" if stage == PIXEL => (false, None),
        "image_sample_lz" => (false, Some(false)),
        "image_sample_l" => (false, Some(true)),
        "image_sample_b" if stage == PIXEL => (true, None),
        // Gather of one component (the DMASK bit) of the 2x2 texels at level 0; texel order as
        // D3D's Gather (not in the guide; inferred: the console compiles HLSL Gather to it).
        "image_gather4_lz" => (false, Some(false)),
        _ => return refuse(format!("memory: {name} (not lifted yet)")),
    };
    if unorm | r128 | tfe | lwe | d16 != 0 {
        return refuse(format!("{name} with unorm, r128, tfe, lwe or d16"));
    }
    let _ = (nsa, vaddr, a16);
    let (tex, ncoord) = match dim {
        0 => ("Texture1D", 1),
        1 => ("Texture2D", 2),
        2 => ("Texture3D", 3),
        4 => ("Texture1DArray", 2),
        5 => ("Texture2DArray", 3),
        _ => return refuse(format!("{name} of dimension {dim} (cube and multisample not lifted yet)")),
    };
    let naddr = ncoord + bias as u32 + (lod == Some(true)) as u32;
    let a = mimg_addr(c, i, naddr, true)?;
    let coords = &a[bias as usize..bias as usize + ncoord as usize];
    let uv = if ncoord == 1 { coords[0].clone() } else { format!("float{ncoord}({})", coords.join(", ")) };
    // The image: a view from a user table or from the view heap.
    let t = match c.sym.get(&srsrc).copied() {
        Some(Sym::Desc(b, 0)) if c.bindings[b].kind == 0x300 => {
            let bind = c.bindings[b].clone();
            heap_view(c, &bind, Range::Srv, &format!("{tex}<float4>"), "tx")?.0
        }
        Some(Sym::HeapDesc(h, 0, false)) => format!("(({tex}<float4>)ResourceDescriptorHeap[hd{h}])"),
        x => return refuse(format!("{name}: image descriptor s{srsrc} is {x:?}")),
    };
    let q = match c.sym.get(&ssamp).copied() {
        Some(Sym::HeapDesc(h, 0, true)) => format!("SamplerDescriptorHeap[hd{h}]"),
        None if (0..4).all(|k| c.konst.contains_key(&(ssamp + k))) => {
            let w: Vec<u32> = (0..4).map(|k| c.konst[&(ssamp + k)]).collect();
            let st = static_sampler(&c.statics, &w).map_err(|e| format!("{name}: {e}"))?;
            // The cache-wide table of static samplers (shader-tool, statics.tsv): gfx writes entry
            // k at the shader-visible sampler heap's slot STATIC_SAMPLER_TOP - k, so the pipeline's
            // root signature needs no static samplers of its own.
            if let Some(t) = super::static_samplers() {
                let k = t.iter().position(|x| *x == super::sampler_key(&st)).ok_or_else(|| format!("{name}: a static sampler missing from the cache's table"))?;
                if !c.used_statics.contains(&st) {
                    c.used_statics.push(st.clone());
                }
                format!("((SamplerState)SamplerDescriptorHeap[{}u])", super::STATIC_SAMPLER_TOP - k as u32)
            } else {
            let n = format!("ss{}_{}", st.reg, st.space);
            let decl = format!("SamplerState {n} : register(s{}, space{});", st.reg, st.space);
            if !c.decls.contains(&decl) {
                c.decls.push(decl);
                c.used_statics.push(st.clone());
            }
            n
            }
        }
        x => return refuse(format!("{name}: sampler s{ssamp} is {x:?}")),
    };
    let gather = name == "image_gather4_lz";
    if gather && dmask.count_ones() != 1 {
        return refuse(format!("{name} with DMASK {dmask:#x}"));
    }
    if (c.lane_depth > 0 || !c.cond.is_empty()) && lod.is_none() && !gather {
        return refuse(format!("{name}: implicit derivatives inside a branch"));
    }
    let call = match (bias, lod) {
        _ if gather => format!("Gather{}(q_, {uv})", ["Red", "Green", "Blue", "Alpha"][dmask.trailing_zeros() as usize]),
        (false, None) => format!("Sample(q_, {uv})"),
        (true, None) => format!("SampleBias(q_, {uv}, {})", a[0]),
        (_, Some(false)) => format!("SampleLevel(q_, {uv}, 0.0f)"),
        (_, Some(true)) => format!("SampleLevel(q_, {uv}, {})", a[naddr as usize - 1]),
    };
    // A heap view whose game slot was never written (lane C's table holds u32::MAX) reads as
    // zeros: the sample runs only for a real host slot.
    let heap = t.starts_with("((").then(|| t[t.find("hd").unwrap()..t.len() - 2].to_string());
    match &heap {
        Some(hd) => writeln!(c.body, "    {{ float4 r_ = 0.0f; if ({hd} != 0xffffffffu) {{ {tex}<float4> t_ = ResourceDescriptorHeap[{hd}]; SamplerState q_ = {q}; r_ = t_.{call}; }}").unwrap(),
        None => writeln!(c.body, "    {{ SamplerState q_ = {q}; float4 r_ = {t}.{call};").unwrap(),
    }
    let mut k = 0;
    for ch in 0..4 {
        if gather || dmask >> ch & 1 == 1 {
            let d = c.vdst(vdata + k);
            writeln!(c.body, "      {d} = asuint(r_.{});", ["x", "y", "z", "w"][ch]).unwrap();
            k += 1;
        }
    }
    writeln!(c.body, "    }}").unwrap();
    Ok(())
}

/// IMAGE_LOAD (RDNA 2 guide 12.17: the element at the view's largest mip level, converted as the
/// resource's format says; no sampler). Unsigned integer address x, y, z or slice by DIM;
/// DMASK picks the components returned to consecutive VGPRs.
/// ponytail: read as float4, right for float and normalized formats (see mimg_store).
/// Image address components (RDNA 2 guide 8.2.5, 8.2.6 "A16 Instructions"): one VGPR each,
/// or with A16 two per VGPR (the first in bits 15:0), 16-bit uint for ops without a sampler,
/// 16-bit float with one. NSA lists the VGPRs in its extra dwords.
pub(super) fn mimg_addr(c: &mut Ctx, i: &Inst, n: u32, float: bool) -> Result<Vec<String>, String> {
    let (nsa, vaddr, a16) = (i.f(2, 1), i.f(39, 32), i.f(62, 62) == 1);
    let nregs = if a16 { n.div_ceil(2) } else { n };
    let regs: Vec<u32> = if nsa == 0 { (0..nregs).map(|k| vaddr + k).collect() } else { std::iter::once(vaddr).chain((0..nregs - 1).map(|k| i.w[2 + k as usize / 4] >> (8 * (k % 4)) & 0xff)).collect() };
    let mut v = Vec::new();
    for r in regs {
        // A16 reads each VGPR as two 16-bit halves (the fixed-point position is one).
        c.word_ok = a16;
        let x = c.src(256 + r, None);
        c.word_ok = false;
        v.push(x?);
    }
    Ok((0..n)
        .map(|k| {
            let x = &v[(if a16 { k / 2 } else { k }) as usize];
            match (a16, float) {
                (false, false) => x.clone(),
                (false, true) => format!("asfloat({x})"),
                (true, false) => format!("(({x} >> {}u) & 0xffffu)", 16 * (k % 2)),
                (true, true) => format!("f16tof32({x} >> {}u)", 16 * (k % 2)),
            }
        })
        .collect())
}

pub(super) fn mimg_load(c: &mut Ctx, i: &Inst) -> Result<(), String> {
    let name = i.name().unwrap();
    let (nsa, dim, dmask) = (i.f(2, 1), i.f(5, 3), i.f(11, 8));
    let (r128, tfe, lwe) = (i.f(15, 15), i.f(16, 16), i.f(17, 17));
    let (vaddr, vdata, srsrc, a16, d16) = (i.f(39, 32), i.f(47, 40), i.f(52, 48) * 4, i.f(62, 62), i.f(63, 63));
    if r128 | tfe | lwe | d16 != 0 {
        let bits: Vec<&str> = [(r128, "r128"), (tfe, "tfe"), (lwe, "lwe"), (d16, "d16")].iter().filter(|b| b.0 != 0).map(|b| b.1).collect();
        return refuse(format!("{name} with {} (dim {dim}, dmask {dmask:#x})", bits.join("+")));
    }
    let _ = (nsa, vaddr, a16);
    let (tex, n) = match dim {
        0 => ("Texture1D", 1),
        1 => ("Texture2D", 2),
        2 => ("Texture3D", 3),
        4 => ("Texture1DArray", 2),
        5 => ("Texture2DArray", 3),
        _ => return refuse(format!("{name} of dimension {dim}")),
    };
    // Lane H: typed by the view's format at run time (integer formats move integers).
    let _ = (vdata, srsrc);
    let a: Vec<String> = mimg_addr(c, i, n, false)?.into_iter().map(|x| format!("int({x})")).collect();
    compute::image_load(c, i, tex, &a, dmask)
}

/// The root signature's static sampler an S# built from constants stands for: the one whose
/// address modes, filters, reduction and comparison match (RDNA 2 guide 8.2.7 Table 46 for the
/// S#; D3D12_STATIC_SAMPLER_DESC for the other side). Exactly one must match.
pub(super) fn static_sampler<'a>(st: &'a [crate::rootsig::Sampler], w: &[u32]) -> Result<&'a crate::rootsig::Sampler, String> {
    let clamp = |k: u32| w[0] >> (3 * k) & 7;
    let (unnorm, cmp, reduction) = (w[0] >> 15 & 1, w[0] >> 12 & 7, w[0] >> 29 & 3);
    let (mag, min, mip) = (w[2] >> 20 & 3, w[2] >> 22 & 3, w[2] >> 26 & 3);
    if unnorm != 0 {
        return refuse("an S# with unnormalized coordinates");
    }
    let ok = |s: &crate::rootsig::Sampler| {
        // D3D12_TEXTURE_ADDRESS_MODE 1..5 -> S# clamp: wrap 0, mirror 1, clamp 2, border 6, mirror once 3.
        let addr = |m: u32| match m { 1 => 0, 2 => 1, 3 => 2, 4 => 6, 5 => 3, _ => 99 };
        let f = s.filter;
        let aniso = f & 0x40 != 0;
        let lin = |b: u32| if aniso { 3 } else if f >> b & 1 == 1 { 1 } else { 0 };
        let d3d_red = f >> 7 & 3; // 0 standard, 1 comparison, 2 minimum, 3 maximum
        let red_ok = match d3d_red { 0 | 1 => reduction == 0, 2 => reduction == 1, _ => reduction == 2 };
        let cmp_ok = if d3d_red == 1 { s.compare >= 1 && cmp == s.compare - 1 } else { true };
        // LODs: S# min/max lod u4.8 (word 1 bits 11:0, 23:12), bias s6.8 (word 2 bits 13:0).
        let u48 = |x: f32| (x.clamp(0.0, 4095.0 / 256.0) * 256.0) as u32;
        let bias = ((w[2] & 0x3fff) << 18) as i32 >> 18;
        (0..3).all(|k| clamp(k) == addr(s.address[k as usize]))
            && (w[1] & 0xfff) == u48(s.min_lod)
            && (w[1] >> 12 & 0xfff) == u48(s.max_lod)
            && bias == (s.mip_bias * 256.0) as i32
            && mag == lin(2)
            && min == lin(4)
            && mip == if f & 1 == 1 { 2 } else { 1 }
            && red_ok
            && cmp_ok
    };
    let m: Vec<&crate::rootsig::Sampler> = st.iter().filter(|s| ok(s)).collect();
    // Several matches that differ only in their register are the same sampler: take the first.
    let same = |a: &crate::rootsig::Sampler, b: &crate::rootsig::Sampler| (a.filter, a.address, a.compare, a.anisotropy, a.border, a.mip_bias, a.min_lod, a.max_lod) == (b.filter, b.address, b.compare, b.anisotropy, b.border, b.mip_bias, b.min_lod, b.max_lod);
    match m[..] {
        [one, ..] if m.iter().all(|x| same(x, one)) => Ok(one),
        _ => refuse(format!("an S# from constants ({:08x} {:08x} {:08x} {:08x}) matches {} of {} static samplers", w[0], w[1], w[2], w[3], m.len(), st.len())),
    }
}

/// IMAGE_STORE (RDNA 2 guide 12.17 and 8.2: store to the largest mip of the view; address as
/// unsigned integers x, y, z or slice by DIM; DMASK picks which components come from consecutive
/// VGPRs, missing components get 0). The view is a UAV from a user table or the view heap.
/// ponytail: the data goes out as float4, right for float and normalized formats; an integer
/// format would need uint4 (the format is the view's, known only to gfx at run time).
pub(super) fn mimg_store(c: &mut Ctx, i: &Inst) -> Result<(), String> {
    let name = i.name().unwrap();
    let (nsa, dim, dmask) = (i.f(2, 1), i.f(5, 3), i.f(11, 8));
    let (r128, tfe, lwe) = (i.f(15, 15), i.f(16, 16), i.f(17, 17));
    let (vaddr, vdata, srsrc, a16, d16) = (i.f(39, 32), i.f(47, 40), i.f(52, 48) * 4, i.f(62, 62), i.f(63, 63));
    // Lane H: d16 data is taken in compute::image_store; a16 addresses in mimg_addr.
    if r128 | tfe | lwe != 0 {
        let bits: Vec<&str> = [(r128, "r128"), (tfe, "tfe"), (lwe, "lwe")].iter().filter(|b| b.0 != 0).map(|b| b.1).collect();
        return refuse(format!("{name} with {} (dim {dim}, dmask {dmask:#x})", bits.join("+")));
    }
    let _ = (nsa, vaddr, a16);
    let (tex, n) = match dim {
        0 => ("RWTexture1D", 1),
        1 => ("RWTexture2D", 2),
        2 => ("RWTexture3D", 3),
        4 => ("RWTexture1DArray", 2),
        5 => ("RWTexture2DArray", 3),
        _ => return refuse(format!("{name} of dimension {dim}")),
    };
    let a = mimg_addr(c, i, n, false)?;
    // Lane H: typed by the view's format at run time (integer formats move integers).
    let _ = (vdata, srsrc);
    compute::image_store(c, i, tex.trim_start_matches("RW"), &a, dmask, d16 == 1)
}
