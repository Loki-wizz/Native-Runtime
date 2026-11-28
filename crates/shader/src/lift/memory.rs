//! Buffer loads, stores and descriptor sources: scalar memory, MUBUF, MTBUF, the views they read.

use super::*;

/// Find the root-signature range of a binding: (table index, space, offset in the table).
pub(super) fn range_of(c: &Ctx, b: &Binding, want: Range) -> Result<(usize, u32, usize), String> {
    let t = b.table as usize;
    let (space, ranges) = c.tables.get(t).ok_or_else(|| format!("binding in user table {t}, root signature has {} tables", c.tables.len()))?;
    let i = ranges.iter().position(|(k, r)| *k == want && *r == b.register).ok_or_else(|| format!("register {} ({want:?}) not in root table {t}", b.register))?;
    Ok((t, *space, i))
}

/// Scalar memory: descriptor loads from user tables, and constant loads through them.
pub(super) fn smem(c: &mut Ctx, i: &Inst) -> Result<(), String> {
    let name = i.name().unwrap();
    let base = (i.w[0] & 0x3f) * 2;
    let sdata = i.f(12, 6);
    // RDNA 2 guide, 12.4 SMEM (S_LOAD_DWORD): the immediate is a signed 21-bit byte offset; an
    // SGPR offset is an unsigned byte offset whose 2 low bits are ignored. Negative immediates
    // are refused (no table or buffer load in the corpus needs one yet).
    let imm = i.f(52, 32);
    if imm >> 20 & 1 == 1 {
        return refuse(format!("{name} with a negative immediate offset"));
    }
    let soff = i.f(63, 57);
    let n = crate::sin::writes(i).len() as u32;
    if name.starts_with("s_load_dword") {
        if let Some(Sym::Heap(samp)) = c.sym.get(&base).copied() {
            return heap_load(c, name, samp, sdata, n, imm, soff);
        }
        if let Some(Sym::Vb(0)) = c.sym.get(&base).copied() {
            if soff != 0x7d || imm % 16 != 0 || n > 4 || imm / 16 >= 16 {
                return refuse(format!("{name} from the vertex-buffer table at {imm:#x} ({n} dwords)"));
            }
            for j in 0..n {
                set_sym(c, sdata + j, Sym::VbDesc(imm / 16, j))?;
            }
            return Ok(());
        }
        let (t, at) = match c.sym.get(&base).copied() {
            Some(Sym::Table(t)) => (t, 0),
            // Lane H: the table pointer plus a byte offset.
            Some(Sym::TableAt(t, o)) => (t, o),
            _ => return refuse(format!("{name} from s{base}, not a user table")),
        };
        let imm = imm + at;
        if soff != 0x7d {
            return refuse(format!("{name} with a register offset (indexed descriptor)"));
        }
        // One load may fetch several consecutive descriptors.
        let mut k = 0;
        while k < n {
            let dword = imm / 4 + k;
            let b = c.bindings.iter().position(|b| b.table == t && b.dword == dword).ok_or_else(|| format!("{name}: no layout binding at table {t} dword {dword}"))?;
            let len = c.bindings[b].dwords.max(1);
            for j in 0..len.min(n - k) {
                set_sym(c, sdata + k + j, Sym::Desc(b, j))?;
            }
            k += len;
        }
        return Ok(());
    }
    if name.starts_with("s_buffer_load_dword") {
        let (buf, rem) = raw_view(c, base, name)?;
        // Every dword comes from the one address (the offset register may be a destination:
        // lane E's 832068aef2d43e1f, s_buffer_load_dwordx2 s[8:9], ..., s8), so it is read once.
        let dynamic = if soff == 0x7d {
            String::new()
        } else {
            let o = c.src(soff, None)?;
            writeln!(c.body, "    {{ uint o_ = {o} & ~3u;").unwrap();
            " + o_".to_string()
        };
        for j in 0..n {
            let d = sdata + j;
            clobber(c, d)?;
            c.written_s.insert(d);
            c.max_s = c.max_s.max(d);
            writeln!(c.body, "    s{d} = {buf}.Load({}u{dynamic}{rem});", imm + 4 * j).unwrap();
        }
        if soff != 0x7d {
            writeln!(c.body, "    }}").unwrap();
        }
        return Ok(());
    }
    refuse(format!("{name} not lifted yet"))
}

/// A descriptor load from a directly indexed heap: byte offset = soffset + imm. Sampler records
/// are 16 bytes and the host sampler heap is assumed to keep the game's slots; view records are
/// 32 bytes (X-241) and go through lane C's game-slot to host-slot table (t2 space900).
pub(super) fn heap_load(c: &mut Ctx, name: &str, samp: bool, sdata: u32, n: u32, imm: u32, soff: u32) -> Result<(), String> {
    let rec = if samp { 16 } else { 32 };
    if imm % rec != 0 || n * 4 > rec {
        return refuse(format!("{name}: {n} dwords at {imm:#x} in a {}-byte heap record", rec));
    }
    let off = if soff == 0x7d { format!("{imm}u") } else { format!("(({} & ~3u) + {imm}u)", c.src(soff, None)?) };
    let h = c.nheap;
    c.nheap += 1;
    if samp {
        writeln!(c.body, "    uint hd{h} = {off} >> 4;").unwrap();
    } else {
        c.slot_remap = true;
        writeln!(c.body, "    uint hd{h} = lane_c_slot.Load(({off} >> 5) * 4u);").unwrap();
    }
    for j in 0..n {
        set_sym(c, sdata + j, Sym::HeapDesc(h, j, samp))?;
    }
    Ok(())
}

/// The raw view a buffer descriptor in s[r..r+3] stands for: (HLSL buffer, text added to each
/// byte address). A descriptor loaded from a user table is lane C's raw view with its remainder;
/// one the program builds over a root descriptor's address is the root view itself.
pub(super) fn raw_view(c: &mut Ctx, r: u32, name: &str) -> Result<(String, String), String> {
    views::root_w1(c, r);
    match (c.sym.get(&r).copied(), c.sym.get(&(r + 1)).copied()) {
        (Some(Sym::Desc(b, 0)), _) => table_view(c, b, name),
        (Some(Sym::Root(p, 0)), Some(Sym::RootW1(q, bits))) if p == q => {
            // Buffer descriptor dwords (RDNA 2 guide, buffer resource): 1 = base high 16 |
            // stride << 16 | cache swizzle 30 | swizzle 31; 2 = num_records; 3 = dst_sel, format,
            // ..., add_tid 23, type 31:30. A raw, unbounded view is the root view as it is.
            let (n, w3) = (konst_of(c, r + 2, None), konst_of(c, r + 3, None));
            let (Some(n), Some(w3)) = (n, w3) else { return refuse(format!("{name}: a root descriptor with non-constant dwords 2-3")) };
            // RDNA 2 guide 8.1.8 (Table 37) and Table 35: OOB_SELECT is word 3 bits 29:28; with
            // num_records = 0xffffffff selects 1 (index only, no index here) and 3 (offset +
            // payload) never trip, and 2 trips only at 0 records; 0 also checks offset >= stride.
            // dst_sel must be the identity (x, y, z, w) for the data to pass unchanged.
            let oob = w3 >> 28 & 3;
            if bits & 0xffff != 0 || bits >> 30 != 0 || n != u32::MAX || w3 >> 30 != 0 || w3 >> 23 & 1 != 0 || oob == 0 || w3 & 0xfff != 0xfac {
                return refuse(format!("{name}: a root descriptor built with bits {bits:#x}, records {n:#x}, word 3 {w3:#x}"));
            }
            let (buf, decl) = match c.params[p as usize] {
                Param::Srv { reg, space } => (format!("rt{reg}_{space}"), format!("ByteAddressBuffer rt{reg}_{space} : register(t{reg}, space{space});")),
                Param::Uav { reg, space } => (format!("ru{reg}_{space}"), format!("RWByteAddressBuffer ru{reg}_{space} : register(u{reg}, space{space});")),
                _ => unreachable!(),
            };
            if !c.decls.contains(&decl) {
                c.decls.push(decl);
            }
            Ok((buf, String::new()))
        }
        // Lane H: a buffer descriptor from the view heap (bindless).
        (Some(Sym::HeapDesc(h, 0, false)), _) => Ok(compute::heap_raw(c, h)),
        (x, _) => refuse(format!("{name} through s{r} ({x:?}), not a known buffer descriptor")),
    }
}

/// Lane C's raw view of a buffer descriptor loaded from a user table, and its remainder.
/// View `at` of table k by table position, the console's only key (lane C: view i of table k is
/// ResourceDescriptorHeap[starts[k] + i]), declared once at the top of main. The program's own
/// embedded root signature names registers that the game's runtime one need not share.
/// Returns (name, k, at, first use).
pub(super) fn heap_view(c: &mut Ctx, bind: &Binding, want: Range, ty: &str, prefix: &str) -> Result<(String, usize, usize, bool), String> {
    let (t, _, at) = range_of(c, bind, want)?;
    let k = c.cb_tables.iter().position(|&x| x == t).ok_or("a view in a sampler table")?;
    // The console reads the view at the layout's dword offset (8 dwords a view); the position
    // in the embedded table must name the same slot.
    if bind.dword % 8 != 0 || at as u32 != bind.dword / 8 {
        return refuse(format!("table {k}: range position {at} but layout dword {}", bind.dword));
    }
    let n = format!("{prefix}{k}_{at}");
    let decl = format!("    {ty} {n} = ResourceDescriptorHeap[lane_c_start({k}) + {at}u];");
    if c.views.contains(&decl) {
        return Ok((n, k, at, false));
    }
    if c.views.iter().any(|d| d.contains(&format!(" {n} ="))) {
        return refuse(format!("table {k} view {at} used as two types"));
    }
    writeln!(c.pre, "{decl}").unwrap();
    c.views.push(decl);
    c.view_list.push(View { name: n.clone(), ty: ty.to_string(), table: k, index: at as u32 });
    Ok((n, k, at, true))
}

pub(super) fn table_view(c: &mut Ctx, b: usize, name: &str) -> Result<(String, String), String> {
    {
        let bind = c.bindings[b].clone();
        // Constant buffers (0x302) are raw views at tN space S+1000; SRV buffers (0x300) raw
        // views at their own register (lane C: every buffer view raw, remainder per slot).
        let want = match bind.kind {
            // Real constants: a constant buffer at the game's own b(n) space(s), read by dword
            // through a view with the raw view's loads (no remainder). 4096 x 16 bytes is
            // Direct3D 12's largest constant buffer (lane C stops on a bigger one).
            0x302 if real_constants() => {
                let (_, space, _) = range_of(c, &bind, Range::Cbv)?;
                let reg = bind.register;
                let cb = format!("cb{reg}_{space}");
                let decl = format!(
                    "cbuffer {cb} : register(b{reg}, space{space}) {{ uint4 {cb}_c[4096]; }};\n\
struct {cb}_view {{ uint pad_; uint Load(uint a) {{ return {cb}_c[a >> 4][(a >> 2) & 3u]; }} uint2 Load2(uint a) {{ return uint2(Load(a), Load(a + 4u)); }} uint3 Load3(uint a) {{ return uint3(Load(a), Load(a + 4u), Load(a + 8u)); }} uint4 Load4(uint a) {{ return uint4(Load(a), Load(a + 4u), Load(a + 8u), Load(a + 12u)); }} }};"
                );
                if !c.decls.contains(&decl) {
                    c.decls.push(decl);
                    writeln!(c.pre, "    {cb}_view {cb}_v = ({cb}_view)0;").unwrap();
                }
                return Ok((format!("{cb}_v"), String::new()));
            }
            0x302 => Range::Cbv,
            0x300 => Range::Srv,
            // Lane H: a UAV (kind 0x303) is lane C's raw RW view, remainder as for the others.
            0x303 => Range::Uav,
            k => return refuse(format!("{name} through a kind {k:#x} descriptor")),
        };
        let (ty, pre) = if want == Range::Uav { ("RWByteAddressBuffer", "uv") } else { ("ByteAddressBuffer", "tv") };
        let (buf, k, at, new) = heap_view(c, &bind, want, ty, pre)?;
        if new {
            // At the top of main: the first use may be inside a branch.
            writeln!(c.pre, "    uint {buf}_rem = lane_c_rem.Load((lane_c_start({k}) + {at}u) * 4u);").unwrap();
        }
        Ok((buf.clone(), format!(" + {buf}_rem")))
    }
}

/// RDNA 2 guide 13.6 (MUBUF fields), 8.1 (address: index, offset; Table 35 range checks;
/// Table 37 the resource). Vector buffer loads through a raw view: the byte address is offset12 + soffset + the
/// vector offset (offen). Index addressing (idxen), loads to LDS and tfe are refused.
/// ponytail: a misaligned address loads the aligned dword (ByteAddressBuffer drops the low bits).
pub(super) fn mubuf(c: &mut Ctx, i: &Inst) -> Result<(), String> {
    let name = i.name().unwrap();
    let n: u32 = match name {
        "buffer_load_dword" => 1,
        "buffer_load_dwordx2" => 2,
        "buffer_load_dwordx3" => 3,
        "buffer_load_dwordx4" => 4,
        "buffer_load_format_x" | "buffer_load_format_xy" | "buffer_load_format_xyz" | "buffer_load_format_xyzw" => return mubuf_format(c, i),
        n if n.starts_with("buffer_atomic_") || n.starts_with("buffer_store_") && !n.contains("format") => return compute::buffer_write(c, i),
        n if n.starts_with("buffer_store_format_") => return compute::buffer_store_format(c, i),
        _ => return refuse(format!("memory: {name} (not lifted yet)")),
    };
    let (off12, offen, idxen, lds) = (i.f(11, 0), i.f(12, 12) == 1, i.f(13, 13) == 1, i.f(16, 16) == 1);
    let (vaddr, vdata, srsrc, tfe, soff) = (i.f(39, 32), i.f(47, 40), i.f(52, 48) * 4, i.f(55, 55) == 1, i.f(63, 56));
    if lds || tfe {
        return refuse(format!("{name} with lds or tfe"));
    }
    // A vertex fetch: input slot n's buffer through lane C's raw heap view (guide 8.1, linear
    // addressing: index * stride + offset; Table 35: an index at or past num_records = size /
    // stride reads 0).
    if let Some(Sym::VbDesc(slot, 0)) = c.sym.get(&srsrc).copied() {
        if !idxen {
            return refuse(format!("{name} from a vertex buffer without an index"));
        }
        c.vslots.insert(slot);
        let idx = c.src(256 + vaddr, None)?;
        let mut off = format!("{off12}u");
        if offen {
            off = format!("{off} + {}", c.src(256 + vaddr + 1, None)?);
        }
        if soff != 0x7d {
            off = format!("{off} + {}", c.src(soff, None)?);
        }
        let (ty, ld) = if n == 1 { ("uint".to_string(), "Load".to_string()) } else { (format!("uint{n}"), format!("Load{n}")) };
        writeln!(c.body, "    {{ uint4 vb_ = lane_c_vb[{slot}]; {ty} r_ = ({ty})0; if ({idx} < (vb_.z == 0u ? vb_.w : vb_.w / vb_.z)) {{ ByteAddressBuffer b_ = ResourceDescriptorHeap[vb_.x]; r_ = b_.{ld}(vb_.y + {idx} * vb_.z + {off}); }}").unwrap();
        for j in 0..n {
            let d = c.vdst(vdata + j);
            let f = if n == 1 { String::new() } else { format!(".{}", ["x", "y", "z", "w"][j as usize]) };
            writeln!(c.body, "      {d} = r_{f};").unwrap();
        }
        writeln!(c.body, "    }}").unwrap();
        return Ok(());
    }
    if idxen {
        return refuse(format!("{name} with idxen"));
    }
    let (buf, rem) = raw_view(c, srsrc, name)?;
    let mut addr = format!("{off12}u");
    if soff != 0x7d {
        addr = format!("{addr} + {}", c.src(soff, None)?);
    }
    if offen {
        addr = format!("{addr} + {}", c.src(256 + vaddr, None)?);
    }
    let (ty, ld) = if n == 1 { ("uint".to_string(), "Load".to_string()) } else { (format!("uint{n}"), format!("Load{n}")) };
    writeln!(c.body, "    {{ {ty} r_ = {buf}.{ld}({addr}{rem});").unwrap();
    for j in 0..n {
        let d = c.vdst(vdata + j);
        let f = if n == 1 { String::new() } else { format!(".{}", ["x", "y", "z", "w"][j as usize]) };
        writeln!(c.body, "      {d} = r_{f};").unwrap();
    }
    writeln!(c.body, "    }}").unwrap();
    Ok(())
}

/// BUFFER_LOAD_FORMAT_X..XYZW (RDNA 2 guide 13.6 MUBUF fields; 8.1 linear addressing, index *
/// stride + offset; Table 35, an index at or past num_records reads 0) through a typed buffer
/// view from a user table. The console descriptor is the driver's build of the game's view, so
/// its stride, records, format and swizzle are that view's: lane C's facts (element bytes,
/// element count, DXGI format, component mapping), converted as D3D converts the format
/// (inferred). An unknown format reads 0.
pub(super) fn mubuf_format(c: &mut Ctx, i: &Inst) -> Result<(), String> {
    let name = i.name().unwrap();
    let n = name.len() as u32 - "buffer_load_format_".len() as u32;
    let (off12, offen, idxen, lds) = (i.f(11, 0), i.f(12, 12) == 1, i.f(13, 13) == 1, i.f(16, 16) == 1);
    let (vaddr, vdata, srsrc, tfe, soff) = (i.f(39, 32), i.f(47, 40), i.f(52, 48) * 4, i.f(55, 55) == 1, i.f(63, 56));
    if lds || tfe {
        return refuse(format!("{name} with lds or tfe"));
    }
    // Lane H: a descriptor from the view heap (bindless).
    if let Some(Sym::HeapDesc(h, 0, false)) = c.sym.get(&srsrc).copied() {
        if lds || tfe {
            return refuse(format!("{name} with lds or tfe"));
        }
        return compute::heap_format_load(c, i, h);
    }
    let Some(Sym::Desc(b, 0)) = c.sym.get(&srsrc).copied() else {
        return refuse(format!("{name} through s{srsrc} ({:?}), not a table view", c.sym.get(&srsrc)));
    };
    // Lane H: a UAV (0x303) reads the same way through its RW view (lane C's facts 0x101).
    let want = match c.bindings[b].kind {
        0x300 => Range::Srv,
        0x303 => Range::Uav,
        k => return refuse(format!("{name} through a kind {k:#x} view")),
    };
    c.h.rw_fmt |= want == Range::Uav;
    let (buf, rem) = table_view(c, b, name)?;
    let bind = c.bindings[b].clone();
    let (t, _, at) = range_of(c, &bind, want)?;
    let k = c.cb_tables.iter().position(|&x| x == t).ok_or("a view in a sampler table")?;
    c.facts = true;
    let idx = if idxen { c.src(256 + vaddr, None)? } else { "0u".to_string() };
    let mut off = format!("{off12}u");
    if offen {
        off = format!("{off} + {}", c.src(256 + vaddr + idxen as u32, None)?);
    }
    if soff != 0x7d {
        off = format!("{off} + {}", c.src(soff, None)?);
    }
    writeln!(c.body, "    {{ uint s_ = lane_c_start({k}) + {at}u; uint4 f0_ = lane_c_facts.Load4(s_ * 32u); uint4 f1_ = lane_c_facts.Load4(s_ * 32u + 16u); uint4 r_ = 0u; if ((f0_.x & 0xffu) == 1u && {idx} < f0_.z) r_ = amd_fmt({buf}, {idx} * f0_.y + {off}{rem}, f1_.x, f1_.y);").unwrap();
    for j in 0..n {
        let d = c.vdst(vdata + j);
        writeln!(c.body, "      {d} = r_.{};", ["x", "y", "z", "w"][j as usize]).unwrap();
    }
    writeln!(c.body, "    }}").unwrap();
    Ok(())
}

/// TBUFFER_LOAD_FORMAT_X..XYZW through a vertex-buffer slot (RDNA 2 guide 13.6 MTBUF fields:
/// DFMT 25:19 in Table 47's numbering; 8.1 linear addressing; Table 35 index range). The element
/// is converted per its format; components the format lacks read 0 (x, y, z) or 1 (w), the
/// canonical expansion of 8.2.5. UNORM is x / (2^n - 1), correctly rounded (inferred).
pub(super) fn mtbuf(c: &mut Ctx, i: &Inst) -> Result<(), String> {
    let name = i.name().unwrap();
    let n: u32 = match name {
        "tbuffer_load_format_x" => 1,
        "tbuffer_load_format_xy" => 2,
        "tbuffer_load_format_xyz" => 3,
        "tbuffer_load_format_xyzw" => 4,
        _ => return refuse(format!("memory: {name} (not lifted yet)")),
    };
    let (off12, offen, idxen, dfmt) = (i.f(11, 0), i.f(12, 12) == 1, i.f(13, 13) == 1, i.f(25, 19));
    let (vaddr, vdata, srsrc, tfe, soff) = (i.f(39, 32), i.f(47, 40), i.f(52, 48) * 4, i.f(55, 55) == 1, i.f(63, 56));
    if tfe {
        return refuse(format!("{name} with tfe"));
    }
    // (component count, decode of component k from dwords w0_/w1_, the default for w).
    let (comps, float): (u32, bool) = match dfmt {
        1 | 5 => (1, dfmt == 1),
        14 => (2, true),
        24 => (2, true),
        27 => (2, false),
        50 => (4, true),
        56 => (4, true),
        60 => (4, false),
        71 => (4, true),
        20 | 22 => (1, dfmt == 22),
        29 => (2, true),
        64 => (2, true),
        74 => (3, true),
        77 => (4, true),
        _ => return refuse(format!("{name} with data format {dfmt}")),
    };
    let comp = |k: u32| -> String {
        match dfmt {
            1 | 14 | 56 => format!("asuint((float)((w0_ >> {}u) & 0xffu) / 255.0f)", 8 * k),
            // 16_16_SNORM: x the low half, y the high; -32768 and -32767 both read -1 (as D3D).
            24 => format!("asuint(max((float)(asint(w0_ << {}u) >> 16) / 32767.0f, -1.0f))", 16 - 16 * k),
            27 => format!("((w0_ >> {}u) & 0xffffu)", 16 * k),
            60 => format!("((w0_ >> {}u) & 0xffu)", 8 * k),
            // 2_10_10_10_UNORM: the names list components from the most significant (36 and 43
            // are the two orders of the 10/11-bit floats), so x is bits 9:0 and w bits 31:30
            // (inferred; R10G10B10A2).
            50 if k < 3 => format!("asuint((float)((w0_ >> {}u) & 0x3ffu) / 1023.0f)", 10 * k),
            50 => "asuint((float)(w0_ >> 30u) / 3.0f)".to_string(),
            5 => "(w0_ & 0xffu)".to_string(),
            71 => format!("asuint(f16tof32(w{}_ >> {}u))", k / 2, 16 * (k % 2)),
            29 => format!("asuint(f16tof32(w0_ >> {}u))", 16 * k),
            20 | 22 => "w0_".to_string(),
            _ => format!("w{k}_"),
        }
    };
    // Dwords the element needs: 1 for formats up to 4 bytes, else one per 32-bit component
    // (16_16_16_16 is two).
    let words = match dfmt {
        71 | 64 => 2,
        74 => 3,
        77 => 4,
        _ => 1,
    };
    // Lane G: through a buffer view from a user table or the view heap.
    if let Some(open) = views::tbuffer(c, i, srsrc, words)? {
        c.body.push_str(&open);
        let one = if float { "0x3f800000u" } else { "1u" };
        for k in 0..n {
            let d = c.vdst(vdata + k);
            let v = if k < comps { comp(k) } else if k == 3 { one.to_string() } else { "0u".to_string() };
            writeln!(c.body, "      {d} = in_ ? {v} : 0u;").unwrap();
        }
        writeln!(c.body, "    }}").unwrap();
        return Ok(());
    }
    let Some(Sym::VbDesc(slot, 0)) = c.sym.get(&srsrc).copied() else {
        return refuse(format!("{name} through s{srsrc}, not a vertex-buffer slot"));
    };
    c.vslots.insert(slot);
    if !idxen {
        return refuse(format!("{name} from a vertex buffer without an index"));
    }
    // A fixed place: no vector offset, and a null or constant-0 scalar offset.
    if !offen && matches!(soff, 0x7d | 128) && !c.fetches.contains(&(slot, off12, dfmt)) {
        c.fetches.push((slot, off12, dfmt));
    }
    let idx = c.src(256 + vaddr, None)?;
    let mut off = format!("{off12}u");
    if offen {
        off = format!("{off} + {}", c.src(256 + vaddr + 1, None)?);
    }
    if soff != 0x7d {
        off = format!("{off} + {}", c.src(soff, None)?);
    }
    let mut loads = String::new();
    for k in 0..words {
        write!(loads, " w{k}_ = vb_bytes(b_, a_ + {}u);", 4 * k).unwrap();
    }
    writeln!(c.body, "    {{ uint4 vb_ = lane_c_vb[{slot}]; uint w0_ = 0u, w1_ = 0u, w2_ = 0u, w3_ = 0u; bool in_ = {idx} < (vb_.z == 0u ? vb_.w : vb_.w / vb_.z); if (in_) {{ ByteAddressBuffer b_ = ResourceDescriptorHeap[vb_.x]; uint a_ = vb_.y + {idx} * vb_.z + {off};{loads} }}").unwrap();
    let one = if float { "0x3f800000u" } else { "1u" };
    for k in 0..n {
        let d = c.vdst(vdata + k);
        let v = if k < comps { comp(k) } else if k == 3 { one.to_string() } else { "0u".to_string() };
        // Out of range: the whole element reads 0 (guide Table 35 note 1).
        writeln!(c.body, "      {d} = in_ ? {v} : 0u;").unwrap();
    }
    writeln!(c.body, "    }}").unwrap();
    Ok(())
}
