//! Input and output signatures of a game container, from its ISG1/OSG1 chunks (names,
//! registers, masks) and its PSV0 chunk (packed rows and columns, interpolation modes). Both
//! are the public DXBC/DXIL container formats (DirectXShaderCompiler's DxilContainer.h and
//! DxilPipelineStateValidation.h).

fn u32at(b: &[u8], o: usize) -> Result<u32, String> {
    b.get(o..o + 4).map(|x| u32::from_le_bytes(x.try_into().unwrap())).ok_or_else(|| format!("signature: read past the end at {o}"))
}

fn cstr(b: &[u8], o: usize) -> String {
    let s = b.get(o..).unwrap_or(&[]);
    String::from_utf8_lossy(&s[..s.iter().position(|&c| c == 0).unwrap_or(s.len())]).into_owned()
}

/// One ISG1/OSG1 element.
#[derive(Debug, Clone)]
pub struct Element {
    pub name: String,
    pub index: u32,
    pub system_value: u32,
    pub component_type: u32,
    pub register: u32,
    pub mask: u8,
    pub rw_mask: u8,
}

/// ISG1/OSG1 data: u32 count, u32 element offset, then 32-byte elements {stream, name
/// offset, semantic index, system value, component type, register, mask, rw mask, pad,
/// min precision}; names are offsets from the chunk data's start.
pub fn elements(d: &[u8]) -> Result<Vec<Element>, String> {
    let n = u32at(d, 0)? as usize;
    let at = u32at(d, 4)? as usize;
    (0..n)
        .map(|k| {
            let o = at + 32 * k;
            Ok(Element {
                name: cstr(d, u32at(d, o + 4)? as usize),
                index: u32at(d, o + 8)?,
                system_value: u32at(d, o + 12)?,
                component_type: u32at(d, o + 16)?,
                register: u32at(d, o + 20)?,
                mask: *d.get(o + 24).ok_or("signature: element cut")?,
                rw_mask: *d.get(o + 25).ok_or("signature: element cut")?,
            })
        })
        .collect()
}

/// One PSV0 signature element: where the element is packed and how it is interpolated.
#[derive(Debug, Clone)]
pub struct Packed {
    pub name: String,
    pub indexes: Vec<u32>,
    pub rows: u32,
    pub start_row: u32,
    pub cols: u32,
    pub start_col: u32,
    pub kind: u32,
    pub component_type: u32,
    /// DXIL interpolation mode: 0 undefined, 1 constant, 2 linear, 3 linear centroid,
    /// 4 noperspective, 5 noperspective centroid, 6 linear sample, 7 noperspective sample.
    pub interpolation: u32,
}

pub struct Psv {
    pub stage: u32,
    pub inputs: Vec<Packed>,
    pub outputs: Vec<Packed>,
}

/// PSV0: u32 runtime-info size, the info, u32 resource count (then u32 bind-info size and
/// the resources), then for info version 1 and up: string table (u32 size, bytes), semantic
/// index table (u32 count, u32s), u32 element size and the input, output and patch-constant
/// elements. Counts come from the info (bytes 24.. of version 1).
/// A compute program's thread-group size: PSV0 runtime info version 2 (48 bytes or more) holds
/// NumThreadsX/Y/Z at info +36 (public DXIL container format).
pub fn psv_numthreads(d: &[u8]) -> Option<[u32; 3]> {
    let info = u32at(d, 0).ok()? as usize;
    (info >= 48).then(|| Some([u32at(d, 40).ok()?, u32at(d, 44).ok()?, u32at(d, 48).ok()?])).flatten()
}

/// A mesh program's PSV0 facts (public DXIL container format, PSVRuntimeInfo0..1; stage 13):
/// the union's MSInfo (group-shared bytes, view-ID-dependent bytes, payload bytes, then u16 max
/// output vertices and primitives at +12/+14) and PSVRuntimeInfo1's MS1Info (primitive
/// signature vectors at +26, output topology at +27: 1 lines, 2 triangles).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Mesh {
    pub groupshared: u32,
    pub payload: u32,
    pub max_vertices: u32,
    pub max_primitives: u32,
    pub prim_vectors: u32,
    pub topology: u32,
}

pub fn psv_mesh(d: &[u8]) -> Option<Mesh> {
    let info = u32at(d, 0).ok()? as usize;
    if info < 36 || *d.get(4 + 24)? != 13 {
        return None;
    }
    let h = |o: usize| d.get(4 + o..4 + o + 2).map(|b| u16::from_le_bytes([b[0], b[1]]) as u32);
    Some(Mesh { groupshared: u32at(d, 4).ok()?, payload: u32at(d, 12).ok()?, max_vertices: h(12)?, max_primitives: h(14)?, prim_vectors: *d.get(4 + 26)? as u32, topology: *d.get(4 + 27)? as u32 })
}

pub fn psv(d: &[u8]) -> Result<Psv, String> {
    let info = u32at(d, 0)? as usize;
    if info < 36 {
        return Err(format!("psv: runtime info of {info} bytes has no signature counts"));
    }
    let i = 4;
    let stage = d[i + 24] as u32;
    let (n_in, n_out, n_pc) = (d[i + 28] as usize, d[i + 29] as usize, d[i + 30] as usize);
    let mut o = 4 + info;
    let resources = u32at(d, o)? as usize;
    o += 4;
    if resources > 0 {
        let size = u32at(d, o)? as usize;
        o += 4 + resources * size;
    }
    let strings_size = u32at(d, o)? as usize;
    let strings = o + 4;
    o = strings + strings_size;
    let index_count = u32at(d, o)? as usize;
    let index_at = o + 4;
    o = index_at + 4 * index_count;
    let mut inputs = Vec::new();
    let mut outputs = Vec::new();
    if n_in + n_out + n_pc > 0 {
        let size = u32at(d, o)? as usize;
        o += 4;
        if size < 16 {
            return Err(format!("psv: element size {size}"));
        }
        for k in 0..n_in + n_out {
            let q = p_from(d, o + k * size, strings, index_at)?;
            if k < n_in {
                inputs.push(q);
            } else {
                outputs.push(q);
            }
        }
    }
    Ok(Psv { stage, inputs, outputs })
}

/// PSVSignatureElement0 (16 bytes): u32 name (string table), u32 first semantic index entry,
/// u8 rows, u8 start row, u8 cols:4 | start col:2 | allocated:1, u8 semantic kind, u8
/// component type, u8 interpolation mode, u8 dynamic mask:4 | stream:2, u8 reserved.
fn p_from(d: &[u8], e: usize, strings: usize, index_at: usize) -> Result<Packed, String> {
    let b = d.get(e..e + 16).ok_or("psv: element cut")?;
    let rows = b[8] as u32;
    let first = u32at(d, e + 4)? as usize;
    Ok(Packed {
        name: cstr(d, strings + u32at(d, e)? as usize),
        indexes: (0..rows as usize).map(|r| u32at(d, index_at + 4 * (first + r))).collect::<Result<_, _>>()?,
        rows,
        start_row: b[9] as u32,
        cols: b[10] as u32 & 0xf,
        start_col: (b[10] as u32 >> 4) & 3,
        kind: b[11] as u32,
        component_type: b[12] as u32,
        interpolation: b[13] as u32,
    })
}
