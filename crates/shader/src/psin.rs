//! Pixel program inputs. On RDNA 2 a pixel program receives its per-pixel inputs in the first
//! vector registers, in a fixed order, one block for each bit set in the SPI_PS_INPUT_ADDR
//! register (values are loaded only for the bits also set in SPI_PS_INPUT_ENA). Order and
//! sizes are AMD's public register specification (as in Mesa's and LLVM's AMDGPU code).

use crate::isa::{Enc, Inst};

/// (bit name, vector registers) for SPI_PS_INPUT_ADDR/ENA bits 0..15.
pub const BLOCKS: [(&str, u32); 16] = [
    ("persp_sample", 2),
    ("persp_center", 2),
    ("persp_centroid", 2),
    ("persp_pull_model", 3),
    ("linear_sample", 2),
    ("linear_center", 2),
    ("linear_centroid", 2),
    ("line_stipple", 1),
    ("pos_x", 1),
    ("pos_y", 1),
    ("pos_z", 1),
    ("pos_w", 1),
    ("front_face", 1),
    ("ancillary", 1),
    ("sample_coverage", 1),
    ("pos_fixed_pt", 1),
];

/// The input block each vector register holds for an ADDR value: (bit, index in block).
pub fn layout(addr: u32) -> Vec<(usize, u32)> {
    let mut v = Vec::new();
    for (bit, (_, n)) in BLOCKS.iter().enumerate() {
        if addr >> bit & 1 == 1 {
            v.extend((0..*n).map(|k| (bit, k)));
        }
    }
    v
}

/// Vector registers a memory instruction reads (address, store data) and writes (loaded data).
/// The loaded count comes from the name (or the image dmask); it may over-count a little.
fn memory(i: &Inst) -> (Vec<u32>, Vec<u32>) {
    let name = i.name().unwrap_or("");
    let ds = i.enc == Enc::Ds;
    let flat = matches!(i.enc, Enc::Flat | Enc::Global | Enc::Scratch);
    let addr = i.f(39, 32);
    let data = i.f(47, 40);
    let loads = ["load", "sample", "gather", "read", "_rtn", "bvh", "get_"].iter().any(|p| name.contains(p));
    let n = if i.enc == Enc::Mimg {
        if name.contains("gather") || name.contains("bvh") { 4 } else { (i.f(11, 8).count_ones()).max(1) }
    } else if ["x4", "xyzw", "b128"].iter().any(|p| name.contains(p)) {
        4
    } else if ["x3", "xyz", "b96"].iter().any(|p| name.contains(p)) {
        3
    } else if ["x2", "xy", "b64", "2st64"].iter().any(|p| name.contains(p)) || name.ends_with("2_b32") {
        2
    } else {
        1
    };
    // DS and flat loads write vdst (bits 63:56); buffer and image loads write vdata.
    let dst = if ds || flat { i.f(63, 56) } else { data };
    let mut r = vec![addr];
    if !loads {
        r.extend(data..data + n);
        if ds {
            r.push(i.f(55, 48));
        }
    }
    let w = if loads { (dst..dst + n).collect() } else { vec![] };
    (r, w)
}

/// Vector registers read before any instruction writes them, in program order (control flow
/// ignored: a register read on a later path after a write on an earlier one is missed).
/// Covers VALU operands, interpolation weights and image addresses.
pub fn inputs_read(code: &[Inst]) -> Vec<u32> {
    let mut written = [false; 256];
    let mut read = std::collections::BTreeSet::new();
    for i in code {
        let (r, w) = match i.enc {
            Enc::Vintrp => {
                // v_interp_mov_f32 (op 2) selects a vertex, not a register.
                let r = if i.op == 2 { vec![] } else { vec![i.f(7, 0)] };
                (r, vec![i.f(25, 18)])
            }
            Enc::Mimg | Enc::Mubuf | Enc::Mtbuf | Enc::Ds | Enc::Flat | Enc::Global | Enc::Scratch => memory(i),
            // Only the sources the enable mask names (compressed exports pack two per source).
            Enc::Exp => {
                let (en, compr) = (i.f(3, 0), i.f(10, 10) == 1);
                let on = |k: u32| if compr { k < 2 && en >> (2 * k) & 3 != 0 } else { en >> k & 1 == 1 };
                ((0..4).filter(|&k| on(k)).map(|k| i.f(39 + 8 * k, 32 + 8 * k)).collect(), vec![])
            }
            // The v_nops at the top of a program carry its hash in their operand fields.
            _ if i.name() == Some("v_nop") => (vec![], vec![]),
            _ => crate::mask::vgprs(i),
        };
        for v in r {
            if v < 256 && !written[v as usize] {
                read.insert(v);
            }
        }
        for v in w {
            if v < 256 {
                written[v as usize] = true;
            }
        }
    }
    read.into_iter().collect()
}
