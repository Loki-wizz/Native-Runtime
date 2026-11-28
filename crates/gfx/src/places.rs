//! Where the console keeps a list's root arguments (lane I1, Task E; lanes/i1-handback.md;
//! exe: X-720): not by parameter but at places in the stage's user data, which the console's
//! compiler gives each parameter of a root signature in order. A table takes one dword, 32-bit
//! constants their count, a root view (CBV, SRV, UAV) two. Graphics places start at dword 8 with
//! registers up to 32, compute places at 4 with registers up to 16; a parameter that would cross
//! the register end starts at it (it and the rest are in the spill table, kept the same way), and
//! the console flag 0x1000000 starts every parameter there. After the parameters, the flags
//! 0x400 and 0x800 (heaps indexed directly) take one place each, the view and the sampler heap's
//! base, which the console writes there at every signature set. A signature change swaps the
//! map; a bind writes its value at its parameter's place under the signature set then, and a
//! draw reads each parameter at its place under the signature set now (engine.rs ListState).

use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::sync::{Arc, Mutex};

/// The user-data dwords a list keeps per side: places are bytes, constants reach 64 past one.
pub(crate) const DWORDS: usize = 256 + 64;

pub(crate) const TABLE: u8 = 1;
pub(crate) const CONSTANTS: u8 = 2;
pub(crate) const VIEW: u8 = 3;
/// A heap base the signature set writes (after the parameters; not a parameter).
pub(crate) const HEAP: u8 = 4;

/// One parameter of a title root signature on one side: its kind, its dwords, its place.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Slot {
    pub kind: u8,
    pub n: u8,
    pub place: u8,
}

/// A title root signature's places, graphics and compute: its parameters, then its heap bases.
#[derive(Debug, PartialEq)]
pub(crate) struct Places {
    pub graphics: Arc<[Slot]>,
    pub compute: Arc<[Slot]>,
}

/// The places of parameters (kind, dwords) in order under root-signature flags `flags`.
pub(crate) fn of(params: &[(u8, u32)], flags: u32) -> Places {
    let heaps: Vec<(u8, u32)> = [0x400, 0x800].iter().filter(|&&f| flags & f != 0).map(|_| (HEAP, 1)).collect();
    let side = |start: u32, cap: u32| -> Arc<[Slot]> {
        let mut cursor = if flags & 0x100_0000 != 0 { cap } else { start };
        params.iter().chain(&heaps).map(|&(kind, n)| {
            let place = if cursor < cap && cap < cursor + n { cap } else { cursor };
            cursor = place + n;
            // The console's place is a byte.
            Slot { kind, n: n.min(255) as u8, place: place as u8 }
        }).collect()
    };
    Places { graphics: side(8, 32), compute: side(4, 16) }
}

static MADE: Mutex<Option<HashMap<u64, Arc<Places>>>> = Mutex::new(None);

fn key(blob: &[u8]) -> u64 {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    blob.hash(&mut h);
    h.finish()
}

/// The places of the signature serialized as `blob` (roots.rs `serialize`, from the title's own
/// description), for its creation.
pub(crate) fn remember(blob: &[u8], p: Places) {
    MADE.lock().unwrap().get_or_insert_with(HashMap::new).insert(key(blob), Arc::new(p));
}

static UNMAPPED: host::Counter = host::Counter::new("gfx: title root signatures with no place map (a blob gfx did not serialize: their root arguments kept by parameter)");

/// The places of a signature made from `blob` (None: not one gfx serialized; counted).
pub(crate) fn recall(blob: &[u8]) -> Option<Arc<Places>> {
    let p = MADE.lock().unwrap().as_ref().and_then(|m| m.get(&key(blob)).cloned());
    if p.is_none() {
        UNMAPPED.hit();
    }
    p
}

#[cfg(test)]
#[test]
fn places_as_the_console_compiler_gives_them() {
    let at = |s: &[Slot]| s.iter().map(|s| s.place).collect::<Vec<_>>();
    // The game's commonest shape: three tables, a root view, constants.
    let p = of(&[(TABLE, 1), (TABLE, 1), (TABLE, 1), (VIEW, 2), (CONSTANTS, 3)], 0);
    assert_eq!((at(&p.graphics), at(&p.compute)), (vec![8, 9, 10, 11, 13], vec![4, 5, 6, 7, 9]));
    // Past the registers: tables one by one, constants after them.
    let mut ps = vec![(TABLE, 1); 30];
    ps.extend([(CONSTANTS, 4), (VIEW, 2)]);
    let p = of(&ps, 0);
    assert_eq!((&at(&p.graphics)[28..], &at(&p.compute)[28..]), (&[36, 37, 38, 42][..], &[32, 33, 34, 38][..]));
    // A root view that would cross the compute register end starts at it.
    let mut ps = vec![(TABLE, 1); 11];
    ps.extend([(VIEW, 2), (CONSTANTS, 3), (TABLE, 1)]);
    let p = of(&ps, 0);
    assert_eq!((&at(&p.graphics)[10..], &at(&p.compute)[10..]), (&[18, 19, 21, 24][..], &[14, 16, 18, 21][..]));
    // Constants larger than the registers: in the spill from its start; the flag puts all there.
    let p = of(&[(CONSTANTS, 40), (VIEW, 2), (TABLE, 1)], 0);
    assert_eq!((at(&p.graphics), at(&p.compute)), (vec![32, 72, 74], vec![16, 56, 58]));
    let p = of(&[(TABLE, 1), (VIEW, 2)], 0x100_0000);
    assert_eq!((at(&p.graphics), at(&p.compute)), (vec![32, 33], vec![16, 17]));
    // The heap bases after the parameters.
    let p = of(&[(TABLE, 1), (VIEW, 2)], 0xc00);
    assert_eq!((at(&p.graphics), p.graphics[3].kind), (vec![8, 9, 11, 12], HEAP));
}

#[cfg(test)]
#[test]
fn the_title_description_serialized_gives_its_creation_the_places() {
    use windows::Win32::Graphics::Direct3D12::*;
    let range = D3D12_DESCRIPTOR_RANGE1 { RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_SRV, NumDescriptors: 2, ..Default::default() };
    let ps = [
        D3D12_ROOT_PARAMETER1 { ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE, Anonymous: D3D12_ROOT_PARAMETER1_0 { DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE1 { NumDescriptorRanges: 1, pDescriptorRanges: &range } }, ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL },
        D3D12_ROOT_PARAMETER1 { ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS, Anonymous: D3D12_ROOT_PARAMETER1_0 { Constants: D3D12_ROOT_CONSTANTS { ShaderRegister: 0, RegisterSpace: 0, Num32BitValues: 3 } }, ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL },
        D3D12_ROOT_PARAMETER1 { ParameterType: D3D12_ROOT_PARAMETER_TYPE_CBV, Anonymous: D3D12_ROOT_PARAMETER1_0 { Descriptor: D3D12_ROOT_DESCRIPTOR1 { ShaderRegister: 1, ..Default::default() } }, ShaderVisibility: D3D12_SHADER_VISIBILITY_PIXEL },
    ];
    let d = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
        Version: D3D_ROOT_SIGNATURE_VERSION_1_1,
        Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 { Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 { NumParameters: 3, pParameters: ps.as_ptr(), ..Default::default() } },
    };
    let (mut blob, mut err) = (None, None);
    unsafe { crate::roots::serialize(&d, &mut blob, &mut err) }.unwrap();
    let b = blob.unwrap();
    let bytes = unsafe { std::slice::from_raw_parts(b.GetBufferPointer() as *const u8, b.GetBufferSize()) };
    let p = recall(bytes).expect("the places of what serialize made");
    // Only the title's own three parameters (ours come after them and have no place).
    assert_eq!(*p, of(&[(TABLE, 1), (CONSTANTS, 3), (VIEW, 2)], 0));
    assert_eq!(p.graphics.iter().map(|s| s.place).collect::<Vec<_>>(), vec![8, 9, 12]);
}
