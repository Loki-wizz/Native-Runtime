//! Root signatures (agreed with lane D). Every constant buffer is a raw buffer view (views.rs), so
//! the game's descriptions change before they are serialized:
//! - a 32-bit-constants parameter at index k becomes b(k) in ROOT_CONST_SPACE (by index, not register);
//! - a CBV range or root CBV becomes an SRV one at the same register, in its space + CONSTANT_SPACE
//!   (with real constant buffers, `crate::real_constants`, they stay CBVs at the game's register);
//! - after the game's parameters come, first, one root constant per view table (every table but
//!   sampler tables), in table order, at b0 in REMAINDER_SPACE: the table's host start, so a
//!   converted shader reads view `i` of the table's remainder and facts at `starts[k] + i`;
//! - then the remainder table itself, a root SRV at t0 in REMAINDER_SPACE, and the view facts
//!   table (views.rs, FACT_WORDS per host slot, same index), a root SRV at t1, and the slot table
//!   (one u32 host slot per game slot, for programs that index the view heap directly) at t2;
//! - before those, the draw constants (draw.rs), a root CBV at b1 in REMAINDER_SPACE;
//! - after the draw constants, the screen-door fade (list slot 142): two root constants at b3 in
//!   REMAINDER_SPACE, the game's u64 per-quad sample mask (all ones: no fade), read by converted
//!   pixel programs into SV_Coverage (lane D).

use crate::params;
use crate::views::REMAINDER_SPACE;
use windows::core::Interface;
use windows::Win32::Graphics::Direct3D::ID3DBlob;
use windows::Win32::Graphics::Direct3D12::*;

/// Where constant buffers' registers move: CBV b(n) space(s) is SRV t(n) space(s + this).
pub const CONSTANT_SPACE: u32 = 1000;
/// Where the game's root constants move (agreed with lanes H and D): the 32-bit-constants parameter
/// at index k of a game root signature is b(k) in this space. The console's programs bind root
/// constants by parameter, and the register a program's own container names differs per program
/// (gate2b: 18 compute pipelines refused), so converted programs read them by index.
pub const ROOT_CONST_SPACE: u32 = 901;

/// What a list needs of a root signature we extended.
#[derive(Default, Debug, PartialEq)]
pub(crate) struct RootInfo {
    /// The remainder table's parameter.
    pub remainder: Option<u32>,
    /// The view facts table's parameter (t1).
    pub facts: Option<u32>,
    /// The slot table's parameter (t2).
    pub slots: Option<u32>,
    /// The draw constants' root constant buffer (b1, draw.rs).
    pub draw: Option<u32>,
    /// The screen-door fade mask's two root constants (b3).
    pub fade: Option<u32>,
    /// The table starts' root-constant parameter.
    pub starts: Option<u32>,
    /// Per parameter: its place among the starts (the view tables).
    pub table: Vec<Option<u32>>,
}

type Param = (D3D12_ROOT_PARAMETER1, Vec<D3D12_DESCRIPTOR_RANGE1>);

/// Version 1.0 parameters as 1.1 ones, with the flags 1.0 means (everything volatile).
unsafe fn from_1_0(ps: &[D3D12_ROOT_PARAMETER]) -> Vec<Param> {
    ps.iter()
        .map(|p| unsafe {
            let mut q = D3D12_ROOT_PARAMETER1 { ParameterType: p.ParameterType, ShaderVisibility: p.ShaderVisibility, ..Default::default() };
            let mut rs = Vec::new();
            match p.ParameterType {
                D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE => {
                    let t = p.Anonymous.DescriptorTable;
                    rs = params(t.pDescriptorRanges, t.NumDescriptorRanges)
                        .iter()
                        .map(|r| D3D12_DESCRIPTOR_RANGE1 {
                            RangeType: r.RangeType,
                            NumDescriptors: r.NumDescriptors,
                            BaseShaderRegister: r.BaseShaderRegister,
                            RegisterSpace: r.RegisterSpace,
                            Flags: if r.RangeType == D3D12_DESCRIPTOR_RANGE_TYPE_SAMPLER {
                                D3D12_DESCRIPTOR_RANGE_FLAG_DESCRIPTORS_VOLATILE
                            } else {
                                D3D12_DESCRIPTOR_RANGE_FLAG_DESCRIPTORS_VOLATILE | D3D12_DESCRIPTOR_RANGE_FLAG_DATA_VOLATILE
                            },
                            OffsetInDescriptorsFromTableStart: r.OffsetInDescriptorsFromTableStart,
                        })
                        .collect();
                }
                D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS => q.Anonymous.Constants = p.Anonymous.Constants,
                _ => {
                    let d = p.Anonymous.Descriptor;
                    q.Anonymous.Descriptor = D3D12_ROOT_DESCRIPTOR1 { ShaderRegister: d.ShaderRegister, RegisterSpace: d.RegisterSpace, Flags: D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE };
                }
            }
            (q, rs)
        })
        .collect()
}

unsafe fn from_1_1(ps: &[D3D12_ROOT_PARAMETER1]) -> Vec<Param> {
    ps.iter()
        .map(|p| {
            let rs = if p.ParameterType == D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE {
                let t = unsafe { p.Anonymous.DescriptorTable };
                unsafe { params(t.pDescriptorRanges, t.NumDescriptorRanges) }
            } else {
                Vec::new()
            };
            (*p, rs)
        })
        .collect()
}

fn ours(space: u32) {
    if space >= REMAINDER_SPACE {
        host::log!("gfx: a game root signature uses register space {space}");
        host::stop!("gfx: a game root signature in the register spaces gfx adds (its registers may meet gfx's)", ());
    }
}

/// The game's parameters, changed and extended as the module says. The ranges are kept in the
/// second vector, which must outlive the serialization.
fn extend(list: Vec<Param>) -> (Vec<D3D12_ROOT_PARAMETER1>, Vec<Vec<D3D12_DESCRIPTOR_RANGE1>>) {
    let (mut out, mut keep, mut k) = (Vec::new(), Vec::new(), 0u32);
    for (index, (mut p, mut rs)) in list.into_iter().enumerate() {
        unsafe {
            match p.ParameterType {
                D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE => {
                    for r in &mut rs {
                        ours(r.RegisterSpace);
                        if r.RangeType == D3D12_DESCRIPTOR_RANGE_TYPE_CBV && !crate::real_constants() {
                            r.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
                            r.RegisterSpace += CONSTANT_SPACE;
                        }
                    }
                    k += rs.iter().any(|r| r.RangeType != D3D12_DESCRIPTOR_RANGE_TYPE_SAMPLER) as u32;
                    p.Anonymous.DescriptorTable = D3D12_ROOT_DESCRIPTOR_TABLE1 { NumDescriptorRanges: rs.len() as u32, pDescriptorRanges: rs.as_ptr() };
                    keep.push(rs);
                }
                D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS => {
                    ours(p.Anonymous.Constants.RegisterSpace);
                    p.Anonymous.Constants.ShaderRegister = index as u32;
                    p.Anonymous.Constants.RegisterSpace = ROOT_CONST_SPACE;
                }
                t => {
                    ours(p.Anonymous.Descriptor.RegisterSpace);
                    if t == D3D12_ROOT_PARAMETER_TYPE_CBV && !crate::real_constants() {
                        p.ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV;
                        p.Anonymous.Descriptor.RegisterSpace += CONSTANT_SPACE;
                    }
                }
            }
        }
        out.push(p);
    }
    if k > 0 {
        out.push(D3D12_ROOT_PARAMETER1 {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
            Anonymous: D3D12_ROOT_PARAMETER1_0 { Constants: D3D12_ROOT_CONSTANTS { ShaderRegister: 0, RegisterSpace: REMAINDER_SPACE, Num32BitValues: k } },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        });
    }
    out.push(D3D12_ROOT_PARAMETER1 {
        ParameterType: D3D12_ROOT_PARAMETER_TYPE_CBV,
        Anonymous: D3D12_ROOT_PARAMETER1_0 { Descriptor: D3D12_ROOT_DESCRIPTOR1 { ShaderRegister: 1, RegisterSpace: REMAINDER_SPACE, Flags: D3D12_ROOT_DESCRIPTOR_FLAG_DATA_STATIC_WHILE_SET_AT_EXECUTE } },
        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
    });
    out.push(D3D12_ROOT_PARAMETER1 {
        ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
        Anonymous: D3D12_ROOT_PARAMETER1_0 { Constants: D3D12_ROOT_CONSTANTS { ShaderRegister: 3, RegisterSpace: REMAINDER_SPACE, Num32BitValues: 2 } },
        ShaderVisibility: D3D12_SHADER_VISIBILITY_PIXEL,
    });
    for register in [0, 1, 2] {
        out.push(D3D12_ROOT_PARAMETER1 {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_SRV,
            Anonymous: D3D12_ROOT_PARAMETER1_0 { Descriptor: D3D12_ROOT_DESCRIPTOR1 { ShaderRegister: register, RegisterSpace: REMAINDER_SPACE, Flags: D3D12_ROOT_DESCRIPTOR_FLAG_NONE } },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        });
    }
    (out, keep)
}

/// Every game root signature lets programs index the view heap (lane D's vertex fetch and slot
/// table need it; X-327: most set it themselves) and the sampler heap (lane D: the static
/// samplers' table at its top, `shader::lift::STATIC_SAMPLER_TOP`).
const HEAP_INDEXED: D3D12_ROOT_SIGNATURE_FLAGS = D3D12_ROOT_SIGNATURE_FLAGS(D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED.0 | D3D12_ROOT_SIGNATURE_FLAG_SAMPLER_HEAP_DIRECTLY_INDEXED.0);

/// Serialize a game description the module's way (1.0 descriptions go out as 1.1).
pub(crate) unsafe fn serialize(d: &D3D12_VERSIONED_ROOT_SIGNATURE_DESC, blob: *mut Option<ID3DBlob>, err: *mut Option<ID3DBlob>) -> windows::core::Result<()> {
    let list = unsafe {
        match d.Version {
            D3D_ROOT_SIGNATURE_VERSION_1_0 => from_1_0(&params(d.Anonymous.Desc_1_0.pParameters, d.Anonymous.Desc_1_0.NumParameters)),
            D3D_ROOT_SIGNATURE_VERSION_1_1 => from_1_1(&params(d.Anonymous.Desc_1_1.pParameters, d.Anonymous.Desc_1_1.NumParameters)),
            D3D_ROOT_SIGNATURE_VERSION_1_2 => from_1_1(&params(d.Anonymous.Desc_1_2.pParameters, d.Anonymous.Desc_1_2.NumParameters)),
            v => {
                host::log!("gfx: root signature version {}", v.0);
                return host::stop!("gfx: a root signature version gfx does not extend (refused: E_INVALIDARG)", Err(windows::Win32::Foundation::E_INVALIDARG.into()));
            }
        }
    };
    // The console's places of the title's own parameters (places.rs), before ours are added.
    let kinds: Vec<(u8, u32)> = list.iter().map(|(p, _)| match p.ParameterType {
        D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE => (crate::places::TABLE, 1),
        D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS => (crate::places::CONSTANTS, unsafe { p.Anonymous.Constants.Num32BitValues }),
        _ => (crate::places::VIEW, 2),
    }).collect();
    let flags = unsafe {
        match d.Version {
            D3D_ROOT_SIGNATURE_VERSION_1_0 => d.Anonymous.Desc_1_0.Flags.0,
            D3D_ROOT_SIGNATURE_VERSION_1_1 => d.Anonymous.Desc_1_1.Flags.0,
            _ => d.Anonymous.Desc_1_2.Flags.0,
        }
    };
    let (ps, _keep) = extend(list);
    let n = ps.len() as u32;
    let out = unsafe {
        match d.Version {
            D3D_ROOT_SIGNATURE_VERSION_1_2 => {
                let mut r = d.Anonymous.Desc_1_2;
                (r.NumParameters, r.pParameters) = (n, ps.as_ptr());
                r.Flags = crate::pcrange::root_flags(r.Flags) | HEAP_INDEXED;
                D3D12_VERSIONED_ROOT_SIGNATURE_DESC { Version: D3D_ROOT_SIGNATURE_VERSION_1_2, Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 { Desc_1_2: r } }
            }
            v => {
                let r = if v == D3D_ROOT_SIGNATURE_VERSION_1_0 {
                    let o = d.Anonymous.Desc_1_0;
                    D3D12_ROOT_SIGNATURE_DESC1 { NumStaticSamplers: o.NumStaticSamplers, pStaticSamplers: o.pStaticSamplers, Flags: o.Flags, ..Default::default() }
                } else {
                    d.Anonymous.Desc_1_1
                };
                let r = D3D12_ROOT_SIGNATURE_DESC1 { NumParameters: n, pParameters: ps.as_ptr(), Flags: crate::pcrange::root_flags(r.Flags) | HEAP_INDEXED, ..r };
                D3D12_VERSIONED_ROOT_SIGNATURE_DESC { Version: D3D_ROOT_SIGNATURE_VERSION_1_1, Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 { Desc_1_1: r } }
            }
        }
    };
    let mut e: Option<ID3DBlob> = None;
    let r = unsafe { D3D12SerializeVersionedRootSignature(&out, blob, Some(&mut e)) };
    if let (true, Some(b)) = (r.is_ok(), unsafe { blob.as_ref() }.and_then(|b| b.as_ref())) {
        let bytes = unsafe { std::slice::from_raw_parts(b.GetBufferPointer() as *const u8, b.GetBufferSize()) };
        crate::places::remember(bytes, crate::places::of(&kinds, flags as u32));
    }
    if let Some(e) = &e {
        let t = unsafe { std::slice::from_raw_parts(e.GetBufferPointer() as *const u8, e.GetBufferSize()) };
        host::log!("gfx: root signature serializer says: {}", String::from_utf8_lossy(t).trim_end_matches(' '));
    }
    if !err.is_null() {
        unsafe { *err = e };
    }
    r
}

/// A serialized signature in words, for `<run>.roots.tsv` (diag): its parameters, then its static
/// samplers (register/space, visibility, filter, address modes, compare, anisotropy, lod range, bias,
/// border colour), `;`-separated.
pub(crate) fn describe(blob: &[u8]) -> (String, String) {
    let vis = |v: D3D12_SHADER_VISIBILITY| ["all", "vs", "hs", "ds", "gs", "ps", "as", "ms"].get(v.0 as usize).copied().unwrap_or("?");
    let kind = |t: D3D12_DESCRIPTOR_RANGE_TYPE| ["t", "u", "b", "s"].get(t.0 as usize).copied().unwrap_or("?");
    let (mut ps, mut ss) = (String::new(), String::new());
    unsafe {
        let mut des = std::ptr::null_mut();
        if D3D12CreateVersionedRootSignatureDeserializer(blob.as_ptr() as *const _, blob.len(), &ID3D12VersionedRootSignatureDeserializer::IID, &mut des).is_err() {
            return ("unreadable".into(), String::new());
        }
        let des = ID3D12VersionedRootSignatureDeserializer::from_raw(des);
        let Ok(v) = des.GetRootSignatureDescAtVersion(D3D_ROOT_SIGNATURE_VERSION_1_1) else { return ("unreadable".into(), String::new()) };
        let r = (*v).Anonymous.Desc_1_1;
        for (i, p) in params(r.pParameters, r.NumParameters).iter().enumerate() {
            let v = vis(p.ShaderVisibility);
            ps += &match p.ParameterType {
                D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE => {
                    let t = p.Anonymous.DescriptorTable;
                    let rs: Vec<String> = params(t.pDescriptorRanges, t.NumDescriptorRanges).iter().map(|r| {
                        let n = if r.NumDescriptors == u32::MAX { "unbounded".to_string() } else { r.NumDescriptors.to_string() };
                        format!("{}{}/{}+{n}", kind(r.RangeType), r.BaseShaderRegister, r.RegisterSpace)
                    }).collect();
                    format!("p{i} table {v} [{}]", rs.join(","))
                }
                D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS => {
                    let c = p.Anonymous.Constants;
                    format!("p{i} constants {v} b{}/{} x{}", c.ShaderRegister, c.RegisterSpace, c.Num32BitValues)
                }
                t => {
                    let d = p.Anonymous.Descriptor;
                    let k = match t { D3D12_ROOT_PARAMETER_TYPE_CBV => "cbv b", D3D12_ROOT_PARAMETER_TYPE_SRV => "srv t", _ => "uav u" };
                    format!("p{i} {k}{}/{} {v}", d.ShaderRegister, d.RegisterSpace)
                }
            };
            ps += "; ";
        }
        for s in params(r.pStaticSamplers, r.NumStaticSamplers) {
            ss += &format!("s{}/{} {} filter {:#x} address {}/{}/{} compare {} aniso {} lod {}..{} bias {} border {}; ", s.ShaderRegister, s.RegisterSpace, vis(s.ShaderVisibility),
                s.Filter.0, s.AddressU.0, s.AddressV.0, s.AddressW.0, s.ComparisonFunc.0, s.MaxAnisotropy, s.MinLOD, s.MaxLOD, s.MipLODBias, s.BorderColor.0);
        }
    }
    (ps, ss)
}

/// Read back from a serialized signature what the lists need (empty for one we did not extend).
pub(crate) fn info(blob: &[u8]) -> RootInfo {
    let mut info = RootInfo::default();
    unsafe {
        let mut des = std::ptr::null_mut();
        if D3D12CreateVersionedRootSignatureDeserializer(blob.as_ptr() as *const _, blob.len(), &ID3D12VersionedRootSignatureDeserializer::IID, &mut des).is_err() {
            return info;
        }
        let des = ID3D12VersionedRootSignatureDeserializer::from_raw(des);
        let Ok(v) = des.GetRootSignatureDescAtVersion(D3D_ROOT_SIGNATURE_VERSION_1_1) else { return info };
        let r = (*v).Anonymous.Desc_1_1;
        let mut k = 0;
        for (i, p) in params(r.pParameters, r.NumParameters).iter().enumerate() {
            let mut constants = false;
            match p.ParameterType {
                D3D12_ROOT_PARAMETER_TYPE_SRV if p.Anonymous.Descriptor.RegisterSpace == REMAINDER_SPACE && p.Anonymous.Descriptor.ShaderRegister == 0 => info.remainder = Some(i as u32),
                D3D12_ROOT_PARAMETER_TYPE_SRV if p.Anonymous.Descriptor.RegisterSpace == REMAINDER_SPACE && p.Anonymous.Descriptor.ShaderRegister == 1 => info.facts = Some(i as u32),
                D3D12_ROOT_PARAMETER_TYPE_SRV if p.Anonymous.Descriptor.RegisterSpace == REMAINDER_SPACE => info.slots = Some(i as u32),
                D3D12_ROOT_PARAMETER_TYPE_CBV if p.Anonymous.Descriptor.RegisterSpace == REMAINDER_SPACE => info.draw = Some(i as u32),
                D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS if p.Anonymous.Constants.RegisterSpace == REMAINDER_SPACE && p.Anonymous.Constants.ShaderRegister == 3 => info.fade = Some(i as u32),
                D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS if p.Anonymous.Constants.RegisterSpace == REMAINDER_SPACE => info.starts = Some(i as u32),
                D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE => {
                    let t = p.Anonymous.DescriptorTable;
                    constants = params(t.pDescriptorRanges, t.NumDescriptorRanges).iter().any(|r| r.RangeType != D3D12_DESCRIPTOR_RANGE_TYPE_SAMPLER);
                }
                _ => {}
            }
            info.table.push(constants.then(|| {
                k += 1;
                k - 1
            }));
        }
    }
    info
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `describe` reads back a signature's root constants and static samplers (for roots.tsv).
    #[test]
    fn describe_names_constants_and_static_samplers() {
        let p = [D3D12_ROOT_PARAMETER1 {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
            Anonymous: D3D12_ROOT_PARAMETER1_0 { Constants: D3D12_ROOT_CONSTANTS { ShaderRegister: 502, RegisterSpace: 0, Num32BitValues: 2 } },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        }];
        let s = [D3D12_STATIC_SAMPLER_DESC { ShaderRegister: 3, RegisterSpace: 1, ShaderVisibility: D3D12_SHADER_VISIBILITY_PIXEL, MaxLOD: 1000.0, AddressU: D3D12_TEXTURE_ADDRESS_MODE_WRAP, AddressV: D3D12_TEXTURE_ADDRESS_MODE_WRAP, AddressW: D3D12_TEXTURE_ADDRESS_MODE_WRAP, ComparisonFunc: D3D12_COMPARISON_FUNC_NEVER, ..Default::default() }];
        let d = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
            Version: D3D_ROOT_SIGNATURE_VERSION_1_1,
            Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 { Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 { NumParameters: 1, pParameters: p.as_ptr(), NumStaticSamplers: 1, pStaticSamplers: s.as_ptr(), Flags: D3D12_ROOT_SIGNATURE_FLAG_NONE } },
        };
        let mut blob = None;
        unsafe { D3D12SerializeVersionedRootSignature(&d, &mut blob, None) }.unwrap();
        let b = blob.unwrap();
        let bytes = unsafe { std::slice::from_raw_parts(b.GetBufferPointer() as *const u8, b.GetBufferSize()) };
        let (ps, ss) = describe(bytes);
        assert_eq!(ps, "p0 constants all b502/0 x2; ");
        // Through gfx's extension, the same constants (parameter 0) become b0 in ROOT_CONST_SPACE.
        let mut ext = None;
        unsafe { serialize(&d, &mut ext, std::ptr::null_mut()) }.unwrap();
        let e = ext.unwrap();
        let (ps, _) = describe(unsafe { std::slice::from_raw_parts(e.GetBufferPointer() as *const u8, e.GetBufferSize()) });
        assert!(ps.starts_with("p0 constants all b0/901 x2; "), "{ps}");
        assert_eq!(ss, "s3/1 ps filter 0x0 address 1/1/1 compare 1 aniso 0 lod 0..1000 bias 0 border 0; ");
    }
}
