//! Direct3D 12's rules for what reaches the card (R11): the console's formats in a geometry
//! description turned into the PC's, and every geometry, build and copy checked against the
//! rules the debug layer checks before it is recorded. What breaks a rule is never recorded:
//! it is counted and named once a reason.

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

/// Direct3D 12's alignment of structures and scratch.
const ALIGN: u64 = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BYTE_ALIGNMENT as u64;

static FORMAT: host::Counter = host::Counter::new("rt: geometries left out: a console index or vertex format with no PC form");
static GEOMETRY: host::Counter = host::Counter::new("rt: geometries left out: against Direct3D 12's rules after translation (a null or misaligned address, a count)");
static BUILD: host::Counter = host::Counter::new("rt: builds not recorded: the description breaks Direct3D 12's rules (the structure reads unbuilt)");
static COPY: host::Counter = host::Counter::new("rt: copies not recorded: an address breaks Direct3D 12's rules");

fn named(c: &'static host::Counter, why: &str) {
    c.hit();
    use std::sync::Mutex;
    static SEEN: Mutex<Vec<String>> = Mutex::new(Vec::new());
    let mut s = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if s.len() < 64 && !s.iter().any(|w| w == why) {
        s.push(why.to_string());
        host::log!("{}: {why}", c.name);
    }
}

/// The PC's index format for the console's: the typeless forms are the unsigned ones.
pub fn index_format(f: DXGI_FORMAT) -> Option<DXGI_FORMAT> {
    match f {
        DXGI_FORMAT_UNKNOWN | DXGI_FORMAT_R16_UINT | DXGI_FORMAT_R32_UINT => Some(f),
        DXGI_FORMAT_R16_TYPELESS => Some(DXGI_FORMAT_R16_UINT),
        DXGI_FORMAT_R32_TYPELESS => Some(DXGI_FORMAT_R32_UINT),
        _ => None,
    }
}

/// The PC's vertex format for the console's (tier 1.1's set): a 32-bit typeless form is the float
/// one (no other 32-bit form is allowed); a 16- or 8-bit typeless one names no single form.
pub fn vertex_format(f: DXGI_FORMAT) -> Option<DXGI_FORMAT> {
    const PC: [DXGI_FORMAT; 13] = [
        DXGI_FORMAT_R32G32_FLOAT, DXGI_FORMAT_R32G32B32_FLOAT, DXGI_FORMAT_R16G16_FLOAT, DXGI_FORMAT_R16G16B16A16_FLOAT,
        DXGI_FORMAT_R16G16_SNORM, DXGI_FORMAT_R16G16B16A16_SNORM, DXGI_FORMAT_R16G16B16A16_UNORM, DXGI_FORMAT_R16G16_UNORM,
        DXGI_FORMAT_R10G10B10A2_UNORM, DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R8G8_UNORM, DXGI_FORMAT_R8G8B8A8_SNORM, DXGI_FORMAT_R8G8_SNORM,
    ];
    match f {
        DXGI_FORMAT_R32G32B32_TYPELESS => Some(DXGI_FORMAT_R32G32B32_FLOAT),
        DXGI_FORMAT_R32G32_TYPELESS => Some(DXGI_FORMAT_R32G32_FLOAT),
        _ => PC.contains(&f).then_some(f),
    }
}

/// A vertex format's component size (the alignment of its address and stride).
fn component(f: DXGI_FORMAT) -> u64 {
    match f {
        DXGI_FORMAT_R32G32_FLOAT | DXGI_FORMAT_R32G32B32_FLOAT | DXGI_FORMAT_R10G10B10A2_UNORM => 4,
        DXGI_FORMAT_R8G8B8A8_UNORM | DXGI_FORMAT_R8G8_UNORM | DXGI_FORMAT_R8G8B8A8_SNORM | DXGI_FORMAT_R8G8_SNORM => 1,
        _ => 2,
    }
}

/// An index format's bytes.
pub fn index_bytes(f: DXGI_FORMAT) -> u64 {
    if f == DXGI_FORMAT_R16_UINT || f == DXGI_FORMAT_R16_TYPELESS { 2 } else { 4 }
}

/// The game's geometry in the PC's formats; false (the geometry to leave out) where one has none.
pub unsafe fn form(d: &mut D3D12_RAYTRACING_GEOMETRY_DESC) -> bool {
    if d.Type != D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES {
        return true;
    }
    let t = &mut d.Anonymous.Triangles;
    match (index_format(t.IndexFormat), vertex_format(t.VertexFormat)) {
        (Some(i), Some(v)) => {
            t.IndexFormat = i;
            t.VertexFormat = v;
            true
        }
        (i, _) => {
            let (what, f) = if i.is_none() { ("index", t.IndexFormat) } else { ("vertex", t.VertexFormat) };
            named(&FORMAT, &format!("{what} format {}", f.0));
            false
        }
    }
}

/// A geometry left out: one inactive primitive of the same kind (NaN positions: Direct3D 12 never
/// hits it) from `nan`, 36 bytes of NaN on the card, so its index keeps its place. Not an empty
/// geometry: WARP's builder divides by zero on one beside others.
pub unsafe fn emptied(d: &mut D3D12_RAYTRACING_GEOMETRY_DESC, nan: u64) {
    if d.Type == D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES {
        d.Anonymous.Triangles = D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC {
            VertexFormat: DXGI_FORMAT_R32G32B32_FLOAT,
            VertexCount: 3,
            VertexBuffer: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE { StartAddress: nan, StrideInBytes: 12 },
            ..Default::default()
        };
    } else {
        d.Anonymous.AABBs = D3D12_RAYTRACING_GEOMETRY_AABBS_DESC { AABBCount: 1, AABBs: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE { StartAddress: nan, StrideInBytes: 24 } };
    }
}

/// Direct3D 12's rules for one geometry in the PC's formats at card addresses.
pub unsafe fn geometry_rule(d: &D3D12_RAYTRACING_GEOMETRY_DESC) -> Result<(), &'static str> {
    if d.Type == D3D12_RAYTRACING_GEOMETRY_TYPE_PROCEDURAL_PRIMITIVE_AABBS {
        let a = &d.Anonymous.AABBs;
        return match () {
            _ if a.AABBCount > 0 && a.AABBs.StartAddress == 0 => Err("AABBs null with a count"),
            _ if a.AABBs.StartAddress % 8 != 0 => Err("AABBs address not 8-byte aligned"),
            _ if a.AABBs.StrideInBytes % 8 != 0 => Err("AABB stride not a multiple of 8"),
            _ => Ok(()),
        };
    }
    if d.Type != D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES {
        return Err("a geometry type Direct3D 12 does not have");
    }
    let t = &d.Anonymous.Triangles;
    let (Some(_), Some(v)) = (index_format(t.IndexFormat).filter(|&f| f == t.IndexFormat), vertex_format(t.VertexFormat).filter(|&f| f == t.VertexFormat)) else {
        return Err("a format outside the PC's set");
    };
    let c = component(v);
    let indexed = t.IndexFormat != DXGI_FORMAT_UNKNOWN;
    match () {
        _ if t.VertexCount > 0 && t.VertexBuffer.StartAddress == 0 => Err("vertex buffer null with a vertex count"),
        _ if t.VertexBuffer.StartAddress % c != 0 => Err("vertex buffer not aligned to its component"),
        _ if t.VertexBuffer.StrideInBytes % c != 0 => Err("vertex stride not a multiple of its component"),
        _ if indexed && t.IndexBuffer == 0 && t.IndexCount > 0 => Err("index buffer null with an index count"),
        _ if indexed && t.IndexBuffer % index_bytes(t.IndexFormat) != 0 => Err("index buffer not aligned to its format"),
        _ if !indexed && (t.IndexBuffer != 0 || t.IndexCount != 0) => Err("an index buffer or count with no index format"),
        _ if t.Transform3x4 % 16 != 0 => Err("transform not 16-byte aligned"),
        _ => Ok(()),
    }
}

/// The geometry checked; a broken one left out (emptied), named. Returns whether it was kept.
pub unsafe fn geometry(d: &mut D3D12_RAYTRACING_GEOMETRY_DESC, nan: u64) -> bool {
    match geometry_rule(d) {
        Ok(()) => true,
        Err(why) => {
            named(&GEOMETRY, why);
            emptied(d, nan);
            false
        }
    }
}

/// Direct3D 12's rules for a whole build as it is recorded (card addresses, the PC's inputs).
pub unsafe fn build_rule(d: &D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC) -> Result<(), &'static str> {
    let i = &d.Inputs;
    if d.DestAccelerationStructureData == 0 || d.DestAccelerationStructureData % ALIGN != 0 {
        return Err("destination null or not 256-byte aligned");
    }
    if d.ScratchAccelerationStructureData == 0 || d.ScratchAccelerationStructureData % ALIGN != 0 {
        return Err("scratch null or not 256-byte aligned");
    }
    let update = i.Flags.0 & D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE.0 != 0;
    if update && (d.SourceAccelerationStructureData == 0 || d.SourceAccelerationStructureData % ALIGN != 0) {
        return Err("an update with its source null or not 256-byte aligned");
    }
    if i.DescsLayout != D3D12_ELEMENTS_LAYOUT_ARRAY {
        return Err("descriptions not an array");
    }
    if i.Type == D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL {
        let a = i.Anonymous.InstanceDescs;
        return if i.NumDescs > 0 && (a == 0 || a % 16 != 0) { Err("instance descriptions null or not 16-byte aligned") } else { Ok(()) };
    }
    if i.Type != D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL {
        return Err("a structure type Direct3D 12 does not have");
    }
    if i.NumDescs > 0 && i.Anonymous.pGeometryDescs.is_null() {
        return Err("geometry descriptions null with a count");
    }
    for k in 0..i.NumDescs as usize {
        geometry_rule(&*i.Anonymous.pGeometryDescs.add(k))?;
    }
    Ok(())
}

/// Whether a build may be recorded; a broken one counted and named.
pub unsafe fn build(d: &D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC) -> bool {
    build_rule(d).map_err(|why| named(&BUILD, why)).is_ok()
}

/// Whether a copy may be recorded (card addresses).
pub fn copy(dest: u64, src: u64) -> bool {
    let ok = dest != 0 && src != 0 && dest % ALIGN == 0 && src % ALIGN == 0;
    if !ok {
        named(&COPY, "destination or source null or not 256-byte aligned");
    }
    ok
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tri(index: DXGI_FORMAT, vertex: DXGI_FORMAT, ib: u64, vb: u64) -> D3D12_RAYTRACING_GEOMETRY_DESC {
        D3D12_RAYTRACING_GEOMETRY_DESC {
            Type: D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES,
            Flags: D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE,
            Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 {
                Triangles: D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC {
                    Transform3x4: 0,
                    IndexFormat: index,
                    VertexFormat: vertex,
                    IndexCount: if index == DXGI_FORMAT_UNKNOWN { 0 } else { 3 },
                    VertexCount: 3,
                    IndexBuffer: ib,
                    VertexBuffer: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE { StartAddress: vb, StrideInBytes: 12 },
                },
            },
        }
    }

    #[test]
    fn the_run_s_geometries_are_formed_or_left_out() {
        unsafe {
            // gate6a: index format 53 (the typeless 16-bit form) is R16_UINT on the PC.
            let mut g = tri(DXGI_FORMAT_R16_TYPELESS, DXGI_FORMAT_R32G32B32_FLOAT, 0x1000, 0x2000);
            assert!(form(&mut g));
            assert_eq!(g.Anonymous.Triangles.IndexFormat, DXGI_FORMAT_R16_UINT);
            assert_eq!(geometry_rule(&g), Ok(()));
            let mut g = tri(DXGI_FORMAT_R32_TYPELESS, DXGI_FORMAT_R32G32B32_TYPELESS, 0x1000, 0x2000);
            assert!(form(&mut g));
            assert_eq!((g.Anonymous.Triangles.IndexFormat, g.Anonymous.Triangles.VertexFormat), (DXGI_FORMAT_R32_UINT, DXGI_FORMAT_R32G32B32_FLOAT));
            // No PC form: left out by name.
            assert!(!form(&mut tri(DXGI_FORMAT_R8_UINT, DXGI_FORMAT_R32G32B32_FLOAT, 0x1000, 0x2000)));
            assert!(!form(&mut tri(DXGI_FORMAT_UNKNOWN, DXGI_FORMAT_R32G32B32A32_FLOAT, 0, 0x2000)));
            assert!(!form(&mut tri(DXGI_FORMAT_UNKNOWN, DXGI_FORMAT_R16G16B16A16_TYPELESS, 0, 0x2000)));
            // gate6a's nulls (a texture's home has no card address).
            assert!(geometry_rule(&tri(DXGI_FORMAT_R16_UINT, DXGI_FORMAT_R32G32B32_FLOAT, 0x1000, 0)).is_err());
            assert!(geometry_rule(&tri(DXGI_FORMAT_R16_UINT, DXGI_FORMAT_R32G32B32_FLOAT, 0, 0x2000)).is_err());
            assert!(geometry_rule(&tri(DXGI_FORMAT_R16_TYPELESS, DXGI_FORMAT_R32G32B32_FLOAT, 0x1000, 0x2000)).is_err());
            assert!(geometry_rule(&tri(DXGI_FORMAT_R32_UINT, DXGI_FORMAT_R32G32B32_FLOAT, 0x1002, 0x2000)).is_err());
            let mut g = tri(DXGI_FORMAT_R16_UINT, DXGI_FORMAT_R32G32B32_FLOAT, 0, 0);
            assert!(!geometry(&mut g, 0x3000));
            assert_eq!(geometry_rule(&g), Ok(()), "an emptied geometry is valid");
            assert!(FORMAT.get() >= 3 && GEOMETRY.get() >= 1);
        }
    }

    #[test]
    fn builds_and_copies_with_broken_addresses_are_refused() {
        unsafe {
            let g = [tri(DXGI_FORMAT_R16_UINT, DXGI_FORMAT_R32G32B32_FLOAT, 0x1000, 0x2000)];
            let mut d = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
                DestAccelerationStructureData: 0x10000,
                ScratchAccelerationStructureData: 0x20000,
                SourceAccelerationStructureData: 0,
                Inputs: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
                    Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL,
                    NumDescs: 1,
                    DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
                    Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 { pGeometryDescs: g.as_ptr() },
                    ..Default::default()
                },
            };
            assert!(build(&d));
            d.ScratchAccelerationStructureData = 0x20010;
            assert!(!build(&d));
            d.ScratchAccelerationStructureData = 0x20000;
            d.Inputs.Flags = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE;
            assert!(!build(&d));
            d.Inputs.Flags = Default::default();
            let bad = [tri(DXGI_FORMAT_R16_TYPELESS, DXGI_FORMAT_R32G32B32_FLOAT, 0x1000, 0x2000)];
            d.Inputs.Anonymous.pGeometryDescs = bad.as_ptr();
            assert!(!build(&d));
            d.Inputs.Type = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL;
            d.Inputs.Anonymous.InstanceDescs = 0;
            assert!(!build(&d));
            assert!(copy(0x10000, 0x20000));
            assert!(!copy(0, 0x20000) && !copy(0x10000, 0x20040));
        }
    }
}
