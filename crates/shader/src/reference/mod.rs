//! The reference executor (lane F): a console program run on the processor, lane by lane, as
//! the console GPU runs it. Scalar and vector registers, the execution mask and its saves, scc,
//! vcc, branches and exports. Each converted program is checked against it: the same inputs
//! through this and through the converted HLSL on WARP, outputs compared (plan 7's check).
//!
//! What it does not know it refuses by name, never guesses. Not yet: flat and scratch memory,
//! stores, atomics, LDS, filtered or mipmapped sampling, 16-bit interpolation, and packed math
//! other than the fma_mix forms.
//!
//! Source of every meaning: AMD's "RDNA 2 Instruction Set Architecture Reference Guide"
//! (2020-11-30), chapter 12, the instruction of each match arm's name (PDF pages: SOP2 111-115,
//! SOPK 116-117, SOP1 120-127, SOPC 132, SOPP 133-134, VOP2 140-144, VOP1 146-152, VOPC 162-,
//! VOP3 178-194; exports 107-108 and 292). Four opcodes the RDNA 2 guide lacks come from AMD's
//! "RDNA Instruction Set Architecture" guide (2019): v_mac/madmk/madak_f32 (page 143) and
//! v_mad_f32 (page 178). Nothing is taken from the lifter. Inferred, where the guide is silent
//! (each marked `inferred` at its arm):
//! - compare results of inactive lanes are 0;
//! - `v_bfe_i32` sign-extends from the field width (its pseudocode omits it; the name and
//!   `s_bfe_i32`'s signext say so);
//! - `v_mad_f32`/`v_mac_f32`/`madmk`/`madak` round the product, then the sum (the guide gives
//!   1 ULP accuracy, denormals flushed; the fused forms are separate opcodes);
//! - fp32 denormals: flushed on input and output of arithmetic, as the programs' float-mode
//!   words say (census; for graphics stages assumed); moves and bit operations keep bits;
//! - IEEE mode is off (min/max return the non-NaN operand); a signalling NaN into min/max is
//!   refused, since IEEE mode would quiet it.

use crate::isa::{Enc, Ext, Inst};
use crate::walks::{Hit as HitForm, Mask, Region};

pub mod group;
pub mod scene;
pub use scene::Scene;

/// A walk region answered by the processor ray reference: at `entry` each active lane's ray
/// (the region's registers) is traced in `scene`, the region's outputs are written as the
/// emitted RayQuery writes them, and execution goes on at `exit`.
pub struct WalkRegion<'a> {
    pub entry: u32,
    pub exit: u32,
    pub region: &'a Region,
    pub scene: &'a Scene,
}
use std::collections::HashMap;

pub const VCC: u32 = 106;
pub const M0: u32 = 124;
pub const EXEC: u32 = 126;

/// One wave's registers.
#[derive(Clone, Debug)]
pub struct Wave {
    /// 32 or 64.
    pub lanes: u32,
    /// Scalar registers by operand code: s0..s105, vcc 106/107, m0 124, exec 126/127.
    pub s: [u32; 128],
    pub scc: bool,
    /// Vector registers: `v[n][lane]`.
    pub v: Vec<[u32; 64]>,
    /// Per vector register, the lanes whose value derives from an approximate operation
    /// (v_rcp_f32 and the other transcendentals the guide gives as 1 ULP, not exact): their
    /// outputs are compared within a tolerance, not bit for bit.
    pub approx: Vec<u64>,
    /// Per vector register, the lanes whose value derives from a filtered (bilinear) sample:
    /// the filter's weight precision is the hardware's (the guide does not give it), so these
    /// are compared within a coarser, separately counted tolerance.
    pub filtered: Vec<u64>,
}

impl Wave {
    /// All lanes active, every register 0.
    pub fn new(lanes: u32) -> Wave {
        assert!(lanes == 32 || lanes == 64);
        let mut w = Wave { lanes, s: [0; 128], scc: false, v: vec![[0; 64]; 256], approx: vec![0; 256], filtered: vec![0; 256] };
        w.set_mask(EXEC, u64::MAX);
        w
    }
    fn full(&self) -> u64 {
        if self.lanes == 64 { u64::MAX } else { 0xffff_ffff }
    }
    /// A lane mask (exec, vcc or an SGPR pair): one register in a 32-lane wave, two in 64.
    pub fn mask(&self, r: u32) -> u64 {
        let lo = self.s[r as usize] as u64;
        if self.lanes == 64 { lo | (self.s[r as usize + 1] as u64) << 32 } else { lo }
    }
    pub fn set_mask(&mut self, r: u32, m: u64) {
        let m = m & self.full();
        self.s[r as usize] = m as u32;
        if self.lanes == 64 {
            self.s[r as usize + 1] = (m >> 32) as u32;
        }
    }
    pub fn exec(&self) -> u64 {
        self.mask(EXEC)
    }
}

/// One export instruction as executed: per lane, the four data dwords as the instruction reads
/// them (`compr`: two packed f16 pairs in the first two), and which lanes were active.
#[derive(Clone, Debug)]
pub struct Export {
    pub target: u32,
    pub en: u32,
    pub compr: bool,
    pub exec: u64,
    pub data: Vec<[u32; 4]>,
    /// Per lane, which of the four data registers hold an approximate value.
    pub approx: Vec<[bool; 4]>,
    /// Per lane, which of the four data registers hold a value derived from a filtered sample.
    pub filtered: Vec<[bool; 4]>,
}

impl Export {
    /// Component k of a lane as the f32 bit pattern the target receives; None when disabled.
    /// Whether component k of a lane derives from an approximate operation.
    pub fn approximate(&self, lane: usize, k: usize) -> bool {
        self.approx[lane][if self.compr { k / 2 } else { k }]
    }
    /// Whether component k of a lane derives from a filtered sample.
    pub fn filtered(&self, lane: usize, k: usize) -> bool {
        self.filtered[lane][if self.compr { k / 2 } else { k }]
    }
    pub fn component(&self, lane: usize, k: usize) -> Option<u32> {
        if self.compr {
            // EXP, COMPR == 1: EN[0] enables VSRC0 (R low, G high), EN[2] enables VSRC1 (B, A).
            (self.en >> (k / 2 * 2) & 1 != 0).then(|| f16_to_f32(self.data[lane][k / 2] >> (k % 2 * 16) & 0xffff))
        } else {
            (self.en >> k & 1 == 1).then(|| self.data[lane][k])
        }
    }
}

/// Memory as the program sees it: byte ranges at console addresses, supplied by the test.
/// A read outside every range is refused, never answered with zeros.
#[derive(Default, Clone)]
pub struct Memory {
    ranges: Vec<(u64, Vec<u8>)>,
    /// Pixel parameters, per attribute and channel: (P0, P10, P20) as f32 bits, for the one
    /// primitive the wave covers. inferred: the guide leaves the parameters' LDS layout to the
    /// hardware (10.4.2), so they are supplied by value, not as LDS bytes.
    pub params: Vec<[[u32; 3]; 4]>,
}

impl Memory {
    pub fn map(&mut self, addr: u64, bytes: Vec<u8>) {
        self.ranges.push((addr, bytes));
    }
    pub fn dword(&self, addr: u64) -> Result<u32, String> {
        self.ranges
            .iter()
            .find(|(a, b)| addr >= *a && addr + 4 <= a + b.len() as u64)
            .map(|(a, b)| {
                let o = (addr - a) as usize;
                u32::from_le_bytes(b[o..o + 4].try_into().unwrap())
            })
            .ok_or_else(|| format!("read of unmapped memory at {addr:#x}"))
    }
}

pub struct Done {
    pub wave: Wave,
    pub exports: Vec<Export>,
    pub steps: u64,
}

fn refuse<T>(why: impl Into<String>) -> Result<T, String> {
    Err(why.into())
}

const INLINE_F: [u32; 9] = [0x3f00_0000, 0xbf00_0000, 0x3f80_0000, 0xbf80_0000, 0x4000_0000, 0xc000_0000, 0x4080_0000, 0xc080_0000, 0x3e22_f983];

/// Runs from the first instruction to `s_endpgm`, at most `max_steps` instructions.
pub fn run(code: &[Inst], w: Wave, mem: &Memory, max_steps: u64) -> Result<Done, String> {
    run_regions(code, w, mem, &[], max_steps)
}

fn walk(w: &mut Wave, r: &WalkRegion) -> Result<(), String> {
    let g = &r.region;
    let reg = |w: &Wave, x: u32, lane: usize| if x >= 256 { w.v[(x - 256) as usize][lane] } else { w.s[x as usize] };
    let exec = w.exec();
    for lane in 0..w.lanes as usize {
        if exec >> lane & 1 == 0 {
            continue;
        }
        let f = |x: u32| f32::from_bits(reg(w, x, lane));
        let mask = match g.mask {
            Mask::Known(m) => m,
            Mask::Computed(x) => (reg(w, x, lane) >> 24) as u8,
        };
        let mut flags = g.flags.map_or(0, |x| reg(w, x, lane));
        if g.hit == HitForm::First {
            flags |= scene::ACCEPT_FIRST_HIT;
        }
        if flags & !(scene::ACCEPT_FIRST_HIT | scene::CULL_BACK | scene::CULL_FRONT) != 0 {
            return refuse(format!("ray flags {flags:#x} the scene does not answer"));
        }
        let hit = r.scene.trace(g.origin.map(f), g.dir.map(f), g.tmin.map_or(0.0, f), f(g.tmax), mask, flags);
        let mut put = |x: Option<u32>, v: u32| {
            if let Some(x) = x {
                if x >= 256 {
                    w.v[(x - 256) as usize][lane] = v;
                } else {
                    w.s[x as usize] = v;
                }
            }
        };
        if let Some(h) = hit {
            put(Some(g.tmax), h.t.to_bits());
        }
        let h = hit.unwrap_or(scene::Hit { t: 0.0, instance: 0, geometry: 0, primitive: 0, bary: [0.0; 2] });
        let z = |v: u32| if hit.is_some() { v } else { 0 };
        put(g.hit_out, z(1));
        put(g.instance, z(h.instance));
        put(g.geometry, z(h.geometry));
        put(g.primitive, z(h.primitive));
        if let Some([a, b]) = g.bary {
            put(Some(a), z(h.bary[0].to_bits()));
            put(Some(b), z(h.bary[1].to_bits()));
        }
    }
    Ok(())
}

/// `run`, with walk regions answered by the processor ray reference.
pub fn run_regions(code: &[Inst], mut w: Wave, mem: &Memory, regions: &[WalkRegion], max_steps: u64) -> Result<Done, String> {
    let at: HashMap<u32, usize> = code.iter().enumerate().map(|(k, i)| (i.off, k)).collect();
    let mut exports = Vec::new();
    let mut k = 0usize;
    let mut steps = 0u64;
    loop {
        let i = code.get(k).ok_or("ran off the end of the program")?;
        steps += 1;
        if steps > max_steps {
            return refuse(format!("more than {max_steps} instructions"));
        }
        if let Some(r) = regions.iter().find(|r| r.entry == i.off) {
            walk(&mut w, r).map_err(|e| format!("walk region at {:#x}: {e}", r.entry))?;
            k = *at.get(&r.exit).ok_or_else(|| format!("walk region exit {:#x} is not an instruction", r.exit))?;
            continue;
        }
        let name = i.name().ok_or_else(|| format!("{:?} opcode {} (undocumented)", i.enc, i.op))?;
        let at_err = |e: String| format!("{name} at {:#x}: {e}", i.off);
        let mut next = k + 1;
        match i.enc {
            Enc::Sopp => match name {
                "s_endpgm" => return Ok(Done { wave: w, exports, steps }),
                "s_nop" | "s_waitcnt" | "s_inst_prefetch" | "s_clause" | "s_setprio" | "s_waitcnt_depctr" | "s_barrier" => {}
                _ => {
                    let take = match name {
                        "s_branch" => true,
                        "s_cbranch_scc0" => !w.scc,
                        "s_cbranch_scc1" => w.scc,
                        "s_cbranch_vccz" => w.mask(VCC) == 0,
                        "s_cbranch_vccnz" => w.mask(VCC) != 0,
                        "s_cbranch_execz" => w.exec() == 0,
                        "s_cbranch_execnz" => w.exec() != 0,
                        _ => return refuse(at_err("not executed yet".into())),
                    };
                    if take {
                        let t = i.branch_target().unwrap();
                        next = *at.get(&t).ok_or_else(|| at_err(format!("branch to {t:#x}, not an instruction")))?;
                    }
                }
            },
            Enc::Sopk if name.starts_with("s_waitcnt_") => {}
            Enc::Vop1 | Enc::Vop3 if name == "v_nop" => {}
            Enc::Sop1 | Enc::Sop2 | Enc::Sopk | Enc::Sopc => salu(&mut w, i, name).map_err(at_err)?,
            Enc::Vop1 | Enc::Vop2 | Enc::Vop3 | Enc::Vopc => valu(&mut w, i, name).map_err(at_err)?,
            Enc::Vop3p => vop3p(&mut w, i, name).map_err(at_err)?,
            Enc::Exp => exports.push(export(&w, i)),
            Enc::Vintrp => vintrp(&mut w, i, name, mem).map_err(at_err)?,
            Enc::Smem => smem(&mut w, i, name, mem).map_err(at_err)?,
            Enc::Mubuf | Enc::Mtbuf => vmem_buffer(&mut w, i, name, mem).map_err(at_err)?,
            Enc::Mimg => mimg(&mut w, i, name, mem).map_err(at_err)?,
            Enc::Global => global(&mut w, i, name, mem).map_err(at_err)?,
            _ => return refuse(at_err(format!("{:?} not executed yet", i.enc))),
        }
        k = next;
    }
}

/// A 32-bit source operand for one lane.
fn src(w: &Wave, i: &Inst, code: u32, lane: usize) -> Result<u32, String> {
    Ok(match code {
        0..=105 | VCC | 107 | M0 | EXEC | 127 => w.s[code as usize],
        125 => 0,
        128..=192 => code - 128,
        193..=208 => (-((code - 192) as i32)) as u32,
        240..=248 => INLINE_F[(code - 240) as usize],
        251 => (w.mask(VCC) == 0) as u32,
        252 => (w.exec() == 0) as u32,
        253 => w.scc as u32,
        255 => i.lit.ok_or("literal missing")?,
        256..=511 => w.v[(code - 256) as usize][lane],
        _ => return refuse(format!("source operand code {code}")),
    })
}

/// A 64-bit scalar source.
fn src64(w: &Wave, i: &Inst, code: u32) -> Result<u64, String> {
    Ok(match code {
        0..=104 | VCC | EXEC => w.s[code as usize] as u64 | (w.s[code as usize + 1] as u64) << 32,
        128..=192 => (code - 128) as u64,
        193..=208 => (-((code - 192) as i64)) as u64,
        255 => i.lit.ok_or("literal missing")? as i32 as i64 as u64,
        _ => return refuse(format!("64-bit source operand code {code}")),
    })
}

fn sdst(w: &mut Wave, code: u32, v: u32) -> Result<(), String> {
    match code {
        0..=105 | VCC | 107 | M0 | EXEC | 127 => w.s[code as usize] = v,
        125 => {}
        _ => return refuse(format!("destination operand code {code}")),
    }
    Ok(())
}

fn sdst64(w: &mut Wave, code: u32, v: u64) -> Result<(), String> {
    match code {
        0..=104 | VCC | EXEC => {
            w.s[code as usize] = v as u32;
            w.s[code as usize + 1] = (v >> 32) as u32;
        }
        125 => {}
        _ => return refuse(format!("64-bit destination operand code {code}")),
    }
    Ok(())
}

/// Parameter interpolation, VINTRP (guide 10.4.2, PDF pages 102-103; fields page 279;
/// V_INTERP_* page 175): P1: D = P10 * I + P0; P2: D = P20 * J + D; MOV: D = {P10, P20, P0}[S].
/// M0 holds {new_prim_mask[15:1], lds_param_offset}; a wave over more than one primitive (a
/// nonzero mask) is refused. inferred: p1 and p2 round the product, then the sum.
fn vintrp(w: &mut Wave, i: &Inst, name: &str, mem: &Memory) -> Result<(), String> {
    let (vsrc, chan, attr, vdst) = (i.f(7, 0) as usize, i.f(9, 8) as usize, i.f(15, 10) as usize, i.f(25, 18) as usize);
    if w.s[M0 as usize] >> 16 & 0x7fff != 0 {
        return refuse("more than one primitive in the wave (new_prim_mask)");
    }
    let p = mem.params.get(attr).ok_or_else(|| format!("no parameters for attribute {attr}"))?[chan];
    let f = |x: u32| ftz(f32::from_bits(x));
    let exec = w.exec();
    for lane in 0..w.lanes as usize {
        if exec >> lane & 1 == 0 {
            continue;
        }
        w.v[vdst][lane] = match name {
            "v_interp_mov_f32" => match vsrc {
                0 => p[1],
                1 => p[2],
                2 => p[0],
                _ => return refuse(format!("parameter select {vsrc}")),
            },
            "v_interp_p1_f32" => ftz(ftz(f(p[1]) * f(w.v[vsrc][lane])) + f(p[0])).to_bits(),
            "v_interp_p2_f32" => ftz(ftz(f(p[2]) * f(w.v[vsrc][lane])) + f(w.v[vdst][lane])).to_bits(),
            _ => return refuse("not executed yet"),
        };
    }
    // The guide does not give p1/p2's rounding: their results are marked approximate.
    if name == "v_interp_mov_f32" {
        w.approx[vdst] &= !exec;
    } else {
        w.approx[vdst] |= exec;
    }
    w.filtered[vdst] &= !exec;
    Ok(())
}

/// A buffer resource (V#), guide 8.1.8 table 37 (PDF page 74).
struct Vsharp {
    base: u64,
    stride: u64,
    swizzle: bool,
    records: u64,
    dst_sel: [u32; 4],
    format: u32,
    index_stride: u64,
    add_tid: bool,
    oob: u32,
}

fn vsharp(w: &Wave, r: u32) -> Vsharp {
    let d = |k: u32| w.s[(r + k) as usize] as u64;
    let (d1, d3) = (d(1), d(3));
    Vsharp {
        base: d(0) | (d1 & 0xffff) << 32,
        stride: d1 >> 16 & 0x3fff,
        swizzle: d1 >> 31 & 1 == 1,
        records: d(2),
        dst_sel: [0, 3, 6, 9].map(|k| (d3 >> k & 7) as u32),
        format: (d3 >> 12 & 0x7f) as u32,
        index_stride: 8 << (d3 >> 21 & 3),
        add_tid: d3 >> 23 & 1 == 1,
        oob: (d3 >> 28 & 3) as u32,
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Unorm,
    Snorm,
    Uint,
    Sint,
    Float,
}

/// The packed 2_10_10_10 formats (table 47: 50 UNORM, 51 SNORM, 54 UINT, 55 SINT), as (0, 4,
/// kind): one dword. inferred: AMD's names list the widths from the most significant bit, so x
/// is bits 9:0 and w bits 31:30 (DXGI's R10G10B10A2); the guide names the formats, not the order.
fn packed(f: u32) -> Option<(u32, u32, Kind)> {
    Some((0, 4, match f {
        50 => Kind::Unorm,
        51 => Kind::Snorm,
        54 => Kind::Uint,
        55 => Kind::Sint,
        _ => return None,
    }))
}

/// A data format (guide 8.2.8 table 47): (bits per component, components, kind). Formats not
/// listed are refused.
fn format(f: u32) -> Option<(u32, u32, Kind)> {
    use Kind::*;
    Some(match f {
        1 => (8, 1, Unorm),
        2 => (8, 1, Snorm),
        5 => (8, 1, Uint),
        6 => (8, 1, Sint),
        7 => (16, 1, Unorm),
        8 => (16, 1, Snorm),
        11 => (16, 1, Uint),
        12 => (16, 1, Sint),
        13 => (16, 1, Float),
        14 => (8, 2, Unorm),
        15 => (8, 2, Snorm),
        18 => (8, 2, Uint),
        19 => (8, 2, Sint),
        20 => (32, 1, Uint),
        21 => (32, 1, Sint),
        22 => (32, 1, Float),
        23 => (16, 2, Unorm),
        24 => (16, 2, Snorm),
        27 => (16, 2, Uint),
        28 => (16, 2, Sint),
        29 => (16, 2, Float),
        56 => (8, 4, Unorm),
        57 => (8, 4, Snorm),
        60 => (8, 4, Uint),
        61 => (8, 4, Sint),
        62 => (32, 2, Uint),
        63 => (32, 2, Sint),
        64 => (32, 2, Float),
        65 => (16, 4, Unorm),
        66 => (16, 4, Snorm),
        69 => (16, 4, Uint),
        70 => (16, 4, Sint),
        71 => (16, 4, Float),
        72 => (32, 3, Uint),
        73 => (32, 3, Sint),
        74 => (32, 3, Float),
        75 => (32, 4, Uint),
        76 => (32, 4, Sint),
        77 => (32, 4, Float),
        _ => return None,
    })
}

/// One component of `bits` (8, 16 or 32) to its VGPR value: "float or normalized data is
/// returned as floats; integer formats are returned as integers" (8.1.3). inferred: UNORM is
/// x / (2^n - 1), SNORM max(x / (2^(n-1) - 1), -1), as the D3D formats of the same names;
/// components are packed from the lowest address up.
fn convert(x: u32, bits: u32, kind: Kind) -> u32 {
    let max = if bits == 32 { u32::MAX } else { (1u32 << bits) - 1 };
    let sext = |x: u32| if bits == 32 { x as i32 } else { ((x << (32 - bits)) as i32) >> (32 - bits) };
    match kind {
        Kind::Unorm => ((x as f64 / max as f64) as f32).to_bits(),
        Kind::Snorm => ((sext(x) as f64 / (max >> 1) as f64) as f32).max(-1.0).to_bits(),
        Kind::Uint => x,
        Kind::Sint => sext(x) as u32,
        Kind::Float => if bits == 16 { f16_to_f32(x) } else { x },
    }
}

/// Buffer loads, MUBUF and MTBUF (guide 8.1, PDF pages 64-74; fields pages 282-283).
/// Linear address: base + sgpr_offset + index * stride + offset; swizzled as 8.1.5 gives.
/// Range checking by OOB_SELECT (table 35): out of range reads 0 (1 where dst_sel is 1);
/// format loads all or nothing, dword loads per component.
fn vmem_buffer(w: &mut Wave, i: &Inst, name: &str, mem: &Memory) -> Result<(), String> {
    if i.f(16, 16) == 1 && i.enc == Enc::Mubuf || i.f(55, 55) == 1 {
        return refuse("LDS or TFE form");
    }
    let (inst_off, offen, idxen) = (i.f(11, 0) as u64, i.f(12, 12) == 1, i.f(13, 13) == 1);
    let (vaddr, vdata, srsrc) = (i.f(39, 32) as usize, i.f(47, 40) as usize, i.f(52, 48) * 4);
    let soff = src(w, i, i.f(63, 56), 0)? as u64;
    let v = vsharp(w, srsrc);
    let identity = |n: u32| [4u32, 5, 6, 7].map(|s| if s - 4 < n { s } else { 0 });
    // (VGPRs written, the format of a format or sub-dword load, dst_sel)
    let (n, fmt, sel): (usize, Option<(u32, u32, Kind)>, [u32; 4]) = match name {
        "buffer_load_dword" => (1, None, identity(1)),
        "buffer_load_dwordx2" => (2, None, identity(2)),
        "buffer_load_dwordx3" => (3, None, identity(3)),
        "buffer_load_dwordx4" => (4, None, identity(4)),
        "buffer_load_ubyte" => (1, Some((8, 1, Kind::Uint)), identity(1)),
        "buffer_load_sbyte" => (1, Some((8, 1, Kind::Sint)), identity(1)),
        "buffer_load_ushort" => (1, Some((16, 1, Kind::Uint)), identity(1)),
        "buffer_load_sshort" => (1, Some((16, 1, Kind::Sint)), identity(1)),
        _ if name.starts_with("buffer_load_format_") || name.starts_with("tbuffer_load_format_") => {
            let comps = name.rsplit('_').next().unwrap().len();
            if name.contains("_d16_hi_") || !(1..=4).contains(&comps) {
                return refuse("not executed yet");
            }
            let fcode = if i.enc == Enc::Mtbuf { i.f(25, 19) } else { v.format };
            // An all-zero V# is unbound and reads 0 whatever its (INVALID) format says.
            let unbound = (0..4).all(|k| w.s[(srsrc + k) as usize] == 0);
            let f = if unbound { (32, 4, Kind::Uint) } else { format(fcode).or(packed(fcode)).ok_or_else(|| format!("data format {fcode} not executed yet"))? };
            let sel = if i.enc == Enc::Mtbuf { identity(f.1) } else { v.dst_sel };
            (comps, Some(f), sel)
        }
        _ => return refuse("not executed yet"),
    };
    // "A resource set to all zeros acts as an unbound texture or buffer (return 0,0,0,0)."
    let unbound = (0..4).all(|k| w.s[(srsrc + k) as usize] == 0);
    let exec = w.exec();
    for lane in 0..w.lanes as usize {
        if exec >> lane & 1 == 0 {
            continue;
        }
        let index = if idxen { w.v[vaddr][lane] as u64 } else { 0 } + if v.add_tid { lane as u64 & 63 } else { 0 };
        let offset = if offen { w.v[vaddr + idxen as usize][lane] as u64 } else { 0 } + inst_off;
        let buffer_offset = if v.swizzle {
            let es = 4; // element_size is fixed at 4 bytes
            ((index / v.index_stride) * v.stride + (offset / es) * es) * v.index_stride + (index % v.index_stride) * es + offset % es
        } else {
            index * v.stride + offset
        };
        let in_range = |extra: u64, payload: u64| -> bool {
            match v.oob {
                0 => index < v.records && offset + extra < v.stride,
                1 => index < v.records,
                2 => v.records != 0,
                _ if v.swizzle && v.stride != 0 => index < v.records && offset + extra + payload <= v.stride,
                // Raw: num_records is reduced by sgpr_offset.
                _ => soff <= v.records && offset + extra + payload <= v.records - soff,
            }
        };
        let addr = v.base + soff + buffer_offset;
        let mut out = [0u32; 4];
        match fmt {
            None => {
                for (k, o) in out.iter_mut().enumerate().take(n) {
                    *o = if unbound || !in_range(4 * k as u64, 4) { 0 } else { mem.dword((addr + 4 * k as u64) & !3)? };
                }
            }
            Some((0, _, kind)) => {
                // A packed 2_10_10_10 dword (`packed`): x 9:0, y 19:10, z 29:20, w 31:30.
                let ok = !unbound && in_range(0, 4);
                let mut c = [0u32; 4];
                if ok {
                    if addr & 3 != 0 {
                        return refuse("a packed format at an unaligned address");
                    }
                    let d = mem.dword(addr)?;
                    for (k, (sh, bits)) in [(0, 10), (10, 10), (20, 10), (30, 2)].into_iter().enumerate() {
                        c[k] = convert(d >> sh & ((1 << bits) - 1), bits, kind);
                    }
                }
                for k in 0..n {
                    out[k] = match sel[k] {
                        0 => 0,
                        1 => if matches!(kind, Kind::Uint | Kind::Sint) { 1 } else { 0x3f80_0000 },
                        s @ 4..=7 => if ok { c[(s - 4) as usize] } else { 0 },
                        s => return refuse(format!("dst_sel {s}")),
                    };
                }
            }
            Some((bits, comps, kind)) => {
                let ok = !unbound && in_range(0, (bits * comps / 8) as u64);
                let mut c = [0u32; 4];
                if ok {
                    for k in 0..comps as u64 {
                        let at = addr + k * bits as u64 / 8;
                        if (at & 3) * 8 + bits as u64 > 32 {
                            return refuse("a component across a dword boundary");
                        }
                        let d = mem.dword(at & !3)?;
                        let raw = if bits == 32 { d } else { d >> ((at & 3) * 8) & ((1 << bits) - 1) };
                        c[k as usize] = convert(raw, bits, kind);
                    }
                }
                let one = if matches!(kind, Kind::Uint | Kind::Sint) { 1 } else { 0x3f80_0000 };
                for k in 0..n {
                    out[k] = match sel[k] {
                        0 => 0,
                        1 => one, // also out of range: "except components with dst_sel = SEL_1"
                        s @ 4..=7 => if ok { c[(s - 4) as usize] } else { 0 },
                        s => return refuse(format!("dst_sel {s}")),
                    };
                }
            }
        }
        if name.contains("_d16_") {
            // 8.1.4: "data returned from the texture unit is converted to 16 bits, and a pair
            // of data are stored in each 32-bit VGPR (LSBs first, then MSBs)"; float, UNORM and
            // SNORM data to f16 (inferred: round to nearest even), integers to their low 16
            // bits. inferred: an odd last element leaves its VGPR's high half as it was.
            let ints = matches!(fmt, Some((_, _, Kind::Uint | Kind::Sint)));
            let h = |x: u32| if ints { x & 0xffff } else { f64_to_f16(f32::from_bits(x) as f64) };
            for k in (0..n).step_by(2) {
                let r = &mut w.v[vdata + k / 2][lane];
                *r = if k + 1 < n { h(out[k]) | h(out[k + 1]) << 16 } else { *r & 0xffff_0000 | h(out[k]) };
            }
            continue;
        }
        for (k, o) in out.iter().enumerate().take(n) {
            w.v[vdata + k][lane] = *o;
        }
    }
    Ok(())
}

/// Global loads (guide 9.1 table 51-52, 9.3; PDF pages 92-95): with SADDR NULL (or 0x7f) the
/// address is the 64-bit VGPR pair at ADDR, else the SGPR pair at SADDR plus the 32-bit VGPR
/// at ADDR; plus the signed 12-bit OFFSET. Memory outside the test's ranges is refused (flat
/// memory has no range check to fall back on). Unaligned dword loads are refused (the guide
/// leaves alignment to a configuration register).
fn global(w: &mut Wave, i: &Inst, name: &str, mem: &Memory) -> Result<(), String> {
    if i.f(13, 13) == 1 {
        return refuse("LDS form");
    }
    let (n, sub): (usize, Option<(u32, bool)>) = match name {
        "global_load_dword" => (1, None),
        "global_load_dwordx2" => (2, None),
        "global_load_dwordx3" => (3, None),
        "global_load_dwordx4" => (4, None),
        "global_load_ubyte" => (1, Some((8, false))),
        "global_load_sbyte" => (1, Some((8, true))),
        "global_load_ushort" => (1, Some((16, false))),
        "global_load_sshort" => (1, Some((16, true))),
        _ => return refuse("not executed yet"),
    };
    let off = ((i.f(11, 0) << 20) as i32 >> 20) as i64;
    let (addr_v, vdst, saddr) = (i.f(39, 32) as usize, i.f(63, 56) as usize, i.f(54, 48));
    let exec = w.exec();
    for lane in 0..w.lanes as usize {
        if exec >> lane & 1 == 0 {
            continue;
        }
        let base = if saddr == 125 || saddr == 127 {
            w.v[addr_v][lane] as u64 | (w.v[addr_v + 1][lane] as u64) << 32
        } else {
            (w.s[saddr as usize] as u64 | (w.s[saddr as usize + 1] as u64) << 32) + w.v[addr_v][lane] as u64
        };
        let a = (base as i64 + off) as u64;
        match sub {
            None => {
                if a & 3 != 0 {
                    return refuse(format!("unaligned dword load at {a:#x}"));
                }
                for k in 0..n {
                    w.v[vdst + k][lane] = mem.dword(a + 4 * k as u64)?;
                }
            }
            Some((bits, signed)) => {
                if (a & 3) * 8 + bits as u64 > 32 {
                    return refuse("a load across a dword boundary");
                }
                let x = mem.dword(a & !3)? >> ((a & 3) * 8) & ((1 << bits) - 1);
                w.v[vdst][lane] = if signed { ((x << (32 - bits)) as i32 >> (32 - bits)) as u32 } else { x };
            }
        }
    }
    Ok(())
}

/// Image sampling, MIMG (guide 8.2, PDF pages 76-87; fields page 285-286; T# table 45, S#
/// table 46). Executed: image_sample, _lz, _l, _c, _c_lz on a 2D surface with point filtering
/// (S# xy mag and min filter 0), wrap (0) or clamp-last-texel (2) addressing, mip level 0.
/// Address VGPRs are { z-compare } { body: x, y, [lod] } (8.2.5). Data: the canonical RGBA
/// through T#.dst_sel, then the DMASK components to consecutive VGPRs.
/// inferred: T#.SW mode 0 is a linear surface, rows of width texels packed tightly (the guide
/// names the field, not the modes); missing components of a format read 0 (1 for alpha), as
/// in D3D; a point sample takes texel floor(u * width); PCF passes when `ref FUNC texel.r`.
/// Bilinear (S# mag and min filter both 1): the four texels around (u * size - 0.5), weighted by
/// the fractions, in f64; the results are marked filtered (inferred: the guide names the filter,
/// not its weight precision, so a filtered value is compared within a tolerance).
/// 3D (DIM 2, "bits [3:1] of the resource type" read as type - 8; 256-bit T# only): address
/// x, y, z (8.2.5 table 43); DEPTH is T# bits 140:128 (table 45), Z addressing S# bits 8:6.
/// inferred: a linear 3D surface stores its slices one after another, each width x height.
/// IMAGE_GATHER4_LZ (8.2 table 40: "four texels where each texel contains a single component"),
/// 2D: the bilinear footprint's four texels, the one DMASK component of each (after dst_sel).
/// inferred: the order is D3D's Gather order, (x0, y1), (x1, y1), (x1, y0), (x0, y0); the guide
/// gives none.
/// A filtered 3D sample weights the eight texels around (u, v, w) * size - 0.5 the same way.
/// 1D (DIM 0): image_load only, x alone, row 0 of the surface. D16: [`put_mimg`].
/// Refused: aniso and mixed mag/min filters, bilinear compare (PCF), mip levels
/// other than 0, other dimensions, offsets, bias, derivatives, A16 (but a 2D image_load's), D16,
/// TFE, LWE.
fn mimg(w: &mut Wave, i: &Inst, name: &str, mem: &Memory) -> Result<(), String> {
    // image_load (guide 12.17): integer x, y at the surface's level 0, no sampler; with A16
    // (8.2 "A16 Instructions", PDF page 74) both are 16-bit UINT in one VGPR, x in 15:0.
    let load = name == "image_load";
    let gather = name == "image_gather4_lz";
    let (pcf, lod) = match name {
        "image_sample" | "image_sample_lz" | "image_load" | "image_gather4_lz" => (false, false),
        "image_sample_l" => (false, true),
        "image_sample_c" | "image_sample_c_lz" => (true, false),
        _ => return refuse("not executed yet"),
    };
    let (dim, dmask, unrm, r128) = (i.f(5, 3), i.f(11, 8), i.f(12, 12) == 1, i.f(15, 15) == 1);
    let a16 = i.f(62, 62) == 1;
    // 2D array (DIM 5): image_load only, address x, y, slice (table 42); the T#'s DEPTH is the
    // last array slice (table 45). inferred: slices are stored one after another, as 3D's.
    let three = dim == 2;
    let array = dim == 5;
    // 1D (DIM 0): image_load only, address x alone (table 42); it reads row 0.
    let one = dim == 0;
    let d16 = i.f(63, 63) == 1;
    if !(dim == 1 || one && load || (three || array && load) && !r128 && !gather) || i.f(16, 16) == 1 || i.f(17, 17) == 1 || a16 && (!load || three || i.f(2, 1) > 0) || d16 && gather {
        return refuse(format!("dimension {dim} (2D, or 3D or a 2D-array load with a 256-bit T#), or TFE, LWE, A16 (but a 2D image_load's) or D16"));
    }
    if gather && dmask.count_ones() != 1 {
        return refuse(format!("a gather with DMASK {dmask:#x}"));
    }
    let (vdata, srsrc, ssamp) = (i.f(47, 40) as usize, i.f(52, 48) * 4, i.f(57, 53) * 4);
    // Address VGPRs: VADDR, then the NSA bytes, else consecutive.
    let mut addr = vec![i.f(39, 32) as usize];
    if i.f(2, 1) > 0 {
        for &x in &i.w[2..] {
            addr.extend((0..4).map(|k| (x >> (8 * k) & 0xff) as usize));
        }
    } else {
        let a0 = addr[0];
        addr.extend((1..8).map(|k| a0 + k));
    }
    let t = |k: u32| w.s[(srsrc + k) as usize] as u64;
    // 8.1.x: "A resource set to all zeros acts as an unbound texture or buffer (return
    // 0,0,0,0)": each DMASK component reads 0, whatever the sampler.
    if (0..if r128 { 4 } else { 8 }).all(|k| t(k) == 0) {
        let exec = w.exec();
        let n = if gather { 4 } else { dmask.count_ones() as usize };
        for lane in (0..w.lanes as usize).filter(|l| exec >> l & 1 == 1) {
            put_mimg(w, lane, vdata, &vec![0; n], d16, true, false);
        }
        return Ok(());
    }
    let tq = t(0) | t(1) << 32;
    let tq2 = t(2) | t(3) << 32;
    let base = (tq & 0xff_ffff_ffff) << 8;
    let format_code = (tq >> 52 & 0x1ff) as u32;
    let width = (tq >> 62 | (tq2 & 0x3fff) << 2) + 1;
    let height = (tq2 >> 14 & 0xffff) + 1;
    let dst_sel = [0, 3, 6, 9].map(|k| (tq2 >> (32 + k) & 7) as u32);
    let (base_level, last_level, sw_mode) = (tq2 >> 44 & 0xf, tq2 >> 48 & 0xf, tq2 >> 52 & 0x1f);
    let depth = if three || array { (t(4) & 0x1fff) + 1 } else { 1 };
    if array && t(4) >> 16 & 0x1fff != 0 {
        return refuse("a 2D array view with a base array slice other than 0");
    }
    if sw_mode != 0 || base_level != 0 {
        return refuse(format!("surface SW mode {sw_mode} or base level {base_level} (only linear, level 0)"));
    }
    // A load reads no sampler: its S# fields are left as point, wrap, no compare.
    let s = |k: u32| if load { 0 } else { w.s[(ssamp + k) as usize] as u64 };
    let (s0, s2) = (s(0) | s(1) << 32, s(2) | s(3) << 32);
    let clamp = [s0 & 7, s0 >> 3 & 7, if three { s0 >> 6 & 7 } else { 0 }];
    let func = s0 >> 12 & 7;
    let unnorm = unrm || s0 >> 15 & 1 == 1;
    let (mag, min, mip) = (s2 >> 20 & 3, s2 >> 22 & 3, s2 >> 26 & 3);
    if mag != min || mag > 1 {
        return refuse(format!("filters mag {mag} min {min} (point or bilinear only)"));
    }
    let bilinear = mag == 1 && !load && !gather;
    if bilinear && pcf {
        return refuse("a filtered depth compare");
    }
    if clamp.iter().any(|&c| c != 0 && c != 2) {
        return refuse(format!("addressing modes {clamp:?}"));
    }
    let (bits, comps, kind) = format(format_code).ok_or_else(|| format!("data format {format_code} not executed yet"))?;
    let texel_bytes = (bits * comps / 8) as u64;
    let exec = w.exec();
    for lane in 0..w.lanes as usize {
        if exec >> lane & 1 == 0 {
            continue;
        }
        let a = |k: usize| f32::from_bits(w.v[addr[k + pcf as usize]][lane]);
        if lod || name == "image_sample" {
            // The level chosen must be 0: an explicit lod of 0, or no mip filtering, or one level.
            let one_level = mip == 0 || last_level == 0;
            if lod && a(2 + three as usize) != 0.0 && !one_level || !lod && !one_level {
                return refuse("a mip level other than 0 (computed or explicit)");
            }
        }
        let wrap = |x: i64, size: u64, mode: u64| if mode == 0 { x.rem_euclid(size as i64) } else { x.clamp(0, size as i64 - 1) };
        let coord = |u: f32, size: u64, mode: u64| -> i64 {
            let x = if unnorm { u.floor() as i64 } else { (u * size as f32).floor() as i64 };
            wrap(x, size, mode)
        };
        let texel3 = |x: i64, y: i64, z: i64| -> Result<[u32; 4], String> {
            let at = base + ((z as u64 * height + y as u64) * width + x as u64) * texel_bytes;
            let mut c = [0u32, 0, 0, if matches!(kind, Kind::Uint | Kind::Sint) { 1 } else { 0x3f80_0000 }];
            for k in 0..comps as u64 {
                let b = at + k * bits as u64 / 8;
                if (b & 3) * 8 + bits as u64 > 32 {
                    return refuse("a component across a dword boundary");
                }
                let d = mem.dword(b & !3)?;
                c[k as usize] = convert(if bits == 32 { d } else { d >> ((b & 3) * 8) & ((1 << bits) - 1) }, bits, kind);
            }
            Ok(c)
        };
        let (x, y, z) = if load {
            let (x, y) = if a16 { let v = w.v[addr[0]][lane]; (v & 0xffff, if one { 0 } else { v >> 16 }) } else { (w.v[addr[0]][lane], if one { 0 } else { w.v[addr[1]][lane] }) };
            let z = if three || array { w.v[addr[2]][lane] } else { 0 };
            // inferred: the guide gives no value for an address past the surface; it reads 0 in
            // every component, D3D's rule for an out-of-bounds Load (the HLSL side's).
            if x as u64 >= width || y as u64 >= height || z as u64 >= depth {
                put_mimg(w, lane, vdata, &vec![0; dmask.count_ones() as usize], d16, true, false);
                continue;
            }
            (x as i64, y as i64, z as i64)
        } else {
            (coord(a(0), width, clamp[0]), coord(a(1), height, clamp[1]), if three { coord(a(2), depth, clamp[2]) } else { 0 })
        };
        let texel = |x: i64, y: i64| texel3(x, y, z);
        let one = if matches!(kind, Kind::Uint | Kind::Sint) && !pcf { 1 } else { 0x3f80_0000 };
        let swizzle = |c: [u32; 4]| -> Result<[u32; 4], String> {
            let mut o = [0; 4];
            for k in 0..4 {
                o[k] = match dst_sel[k] {
                    0 => 0,
                    1 => one,
                    s @ 4..=7 => c[(s - 4) as usize],
                    s => return refuse(format!("dst_sel {s}")),
                };
            }
            Ok(o)
        };
        if gather {
            if !a(0).is_finite() || !a(1).is_finite() {
                return refuse("a gather at a coordinate that is not finite");
            }
            let at = |u: f32, size: u64| (if unnorm { u as f64 } else { u as f64 * size as f64 } - 0.5).floor() as i64;
            let (x0, y0) = (at(a(0), width), at(a(1), height));
            if [x0, y0].iter().any(|v| v.unsigned_abs() >= 1 << 31) {
                return refuse("a gather past 2^31 texels (the guide gives no answer there)");
            }
            let (xa, xb, ya, yb) = (wrap(x0, width, clamp[0]), wrap(x0 + 1, width, clamp[0]), wrap(y0, height, clamp[1]), wrap(y0 + 1, height, clamp[1]));
            let comp = dmask.trailing_zeros() as usize;
            for (n, (tx, ty)) in [(xa, yb), (xb, yb), (xb, ya), (xa, ya)].into_iter().enumerate() {
                w.v[vdata + n][lane] = swizzle(texel(tx, ty)?)?[comp];
                w.approx[vdata + n] &= !(1 << lane);
                w.filtered[vdata + n] &= !(1 << lane);
            }
            continue;
        }
        let mut c = texel(x, y)?;
        if bilinear {
            if matches!(kind, Kind::Uint | Kind::Sint) {
                return refuse("a filtered integer format");
            }
            let at = |u: f32, size: u64| { let f = if unnorm { u as f64 } else { u as f64 * size as f64 } - 0.5; (f.floor() as i64, f - f.floor()) };
            if !a(0).is_finite() || !a(1).is_finite() || three && !a(2).is_finite() {
                return refuse("a filtered sample at a coordinate that is not finite (the guide does not give the filter's answer)");
            }
            let ((x0, fx), (y0, fy)) = (at(a(0), width), at(a(1), height));
            if [x0, y0, if three { at(a(2), depth).0 } else { 0 }].iter().any(|v| v.unsigned_abs() >= 1 << 31) {
                return refuse("a filtered sample past 2^31 texels (the guide gives no answer there)");
            }
            let (xa, xb, ya, yb) = (wrap(x0, width, clamp[0]), wrap(x0 + 1, width, clamp[0]), wrap(y0, height, clamp[1]), wrap(y0 + 1, height, clamp[1]));
            // 3D: the same in z over two slices, eight texels (inferred, as the 2D weights).
            let ((z0, fz), slices) = if three { (at(a(2), depth), 2) } else { ((0, 0.0), 1) };
            let mut acc = [0f64; 4];
            for s in 0..slices {
                let (z, wz) = if three { (wrap(z0 + s, depth, clamp[2]), if s == 0 { 1.0 - fz } else { fz }) } else { (z, 1.0) };
                let t = [texel3(xa, ya, z)?, texel3(xb, ya, z)?, texel3(xa, yb, z)?, texel3(xb, yb, z)?];
                let wts = [(1.0 - fx) * (1.0 - fy), fx * (1.0 - fy), (1.0 - fx) * fy, fx * fy];
                for k in 0..4 {
                    acc[k] += (0..4).map(|n| f32::from_bits(t[n][k]) as f64 * wts[n] * wz).sum::<f64>();
                }
            }
            for k in 0..4 {
                c[k] = (acc[k] as f32).to_bits();
            }
        }
        if pcf {
            let (r, t) = (f32::from_bits(w.v[addr[0]][lane]), f32::from_bits(c[0]));
            let pass = match func {
                0 => false,
                1 => r < t,
                2 => r == t,
                3 => r <= t,
                4 => r > t,
                5 => r != t,
                6 => r >= t,
                _ => true,
            };
            c = [if pass { 0x3f80_0000 } else { 0 }; 4];
        }
        let sel = swizzle(c)?;
        let vals: Vec<u32> = (0..4).filter(|k| dmask >> k & 1 == 1).map(|k| sel[k]).collect();
        put_mimg(w, lane, vdata, &vals, d16, matches!(kind, Kind::Uint | Kind::Sint) && !pcf, bilinear);
    }
    Ok(())
}

/// An image instruction's results for one lane: the DMASK components from VGPR `vdata` on, one
/// per VGPR, or with D16 (8.2 DMASK, the D16 field) two per VGPR, the first in bits 15:0;
/// float and normalized data as f16 (inferred: round to nearest even, as the buffer forms),
/// integers their low 16 bits. inferred: an odd last component leaves its VGPR's high half as it
/// was (as buffer D16 loads). `filtered`: the values are a filter's (compared within a
/// tolerance).
fn put_mimg(w: &mut Wave, lane: usize, vdata: usize, vals: &[u32], d16: bool, ints: bool, filtered: bool) {
    let mut set = |w: &mut Wave, v: usize, x: u32| {
        w.v[v][lane] = x;
        w.approx[v] &= !(1 << lane);
        w.filtered[v] = w.filtered[v] & !(1 << lane) | (filtered as u64) << lane;
    };
    if !d16 {
        for (k, &x) in vals.iter().enumerate() {
            set(w, vdata + k, x);
        }
        return;
    }
    let h = |x: u32| if ints { x & 0xffff } else { f64_to_f16(f32::from_bits(x) as f64) };
    for k in (0..vals.len()).step_by(2) {
        let v = vdata + k / 2;
        let x = if k + 1 < vals.len() { h(vals[k]) | h(vals[k + 1]) << 16 } else { w.v[v][lane] & 0xffff_0000 | h(vals[k]) };
        set(w, v, x);
    }
}

/// `(x >> off[4:0]) & ((1 << width) - 1)`, sign-extended from `width` when `signed`. The
/// vector form takes width[4:0]; the scalar form width[22:16], where 32 and more keep all bits.
/// Scalar memory reads (guide 7.2.1, PDF page 61; SMEM fields page 255). S_LOAD:
/// addr = SGPR-pair[base] + OFFSET (signed) + SOFFSET (unsigned), two LSBs ignored.
/// S_BUFFER_LOAD: the V# in four SGPRs gives base (48 bits), stride and num_records;
/// addr = (base + OFFSET + SOFFSET) & ~3. Dword k comes from addr + 4k.
fn smem(w: &mut Wave, i: &Inst, name: &str, mem: &Memory) -> Result<(), String> {
    let n = match name.trim_start_matches("s_buffer_load_").trim_start_matches("s_load_") {
        "dword" => 1,
        "dwordx2" => 2,
        "dwordx4" => 4,
        "dwordx8" => 8,
        "dwordx16" => 16,
        _ => return refuse("not executed yet"),
    };
    let (sbase, sdata) = (i.f(5, 0) * 2, i.f(12, 6));
    let imm = ((i.f(52, 32) << 11) as i32 >> 11) as i64;
    let soff = match i.f(63, 57) {
        125 => 0,
        c @ (0..=105 | M0) => w.s[c as usize] as u64,
        c => return refuse(format!("SOFFSET operand code {c}")),
    };
    let addr = if name.starts_with("s_buffer_") {
        if imm < 0 {
            return refuse("negative OFFSET in a buffer read");
        }
        let (d0, d1, d2) = (w.s[sbase as usize] as u64, w.s[sbase as usize + 1] as u64, w.s[sbase as usize + 2] as u64);
        let base = d0 | (d1 & 0xffff) << 32;
        let (stride, records) = (d1 >> 16, d2);
        let off = imm as u64 + soff;
        // Guide 7.5: "If the memory address is out-of-range (clamped), the operation is not
        // performed for any Dwords that are out-of-range." inferred: such a dword reads 0 (D3D's
        // rule for an out-of-bounds buffer read, the HLSL side's); num_records counts bytes, or
        // records of `stride` bytes when the stride is not 0 (inferred: the range the guide's
        // buffer chapter gives a strided resource, num_records x stride; 7.5 states none).
        let range = if stride == 0 { records } else { records * stride };
        let at = (base + off) & !3;
        for k in 0..n {
            let v = if (off & !3) + 4 * k as u64 + 4 > range { 0 } else { mem.dword(at + 4 * k as u64)? };
            sdst(w, sdata + k, v)?;
        }
        return Ok(());
    } else {
        let base = w.s[sbase as usize] as u64 | (w.s[sbase as usize + 1] as u64) << 32;
        (base as i64 + imm) as u64 + soff & !3
    };
    for k in 0..n {
        let v = mem.dword(addr + 4 * k as u64)?;
        sdst(w, sdata + k, v)?;
    }
    Ok(())
}

fn bfe(x: u32, off: u32, width: u32, signed: bool) -> u32 {
    let (off, width) = (off & 31, width.min(32));
    if width == 0 {
        return 0;
    }
    let v = (x >> off) & (u32::MAX >> (32 - width));
    if signed && width < 32 && v >> (width - 1) & 1 == 1 { v | (u32::MAX << width) } else { v }
}

fn salu(w: &mut Wave, i: &Inst, name: &str) -> Result<(), String> {
    let wide = w.lanes == 64;
    match i.enc {
        Enc::Sopk => {
            let d = i.f(22, 16);
            let imm = i.f(15, 0) as u16 as i16 as i32;
            match name {
                "s_movk_i32" => sdst(w, d, imm as u32)?,
                // S_SETREG(_IMM32)_B32 (5.8): SIMM16 = {size, offset, hwRegId}. Writes to
                // FLAT_SCRATCH_LO/HI (ids 20, 21, table 16) set a base only flat and scratch
                // instructions read, which this executor refuses by name, so they are kept as
                // nothing; any other register is refused.
                "s_setreg_imm32_b32" | "s_setreg_b32" if matches!(i.f(5, 0), 20 | 21) => {}
                "s_addk_i32" => {
                    let a = src(w, i, d, 0)? as i32;
                    let (r, o) = a.overflowing_add(imm);
                    w.scc = o;
                    sdst(w, d, r as u32)?;
                }
                "s_mulk_i32" => {
                    let a = src(w, i, d, 0)? as i32;
                    sdst(w, d, a.wrapping_mul(imm) as u32)?;
                }
                // S_CMPK_*: SCC = S0 (the SDST field read as a source) OP SIMM16, sign-extended
                // for the _I32 forms, zero-extended for _U32.
                n if n.starts_with("s_cmpk_") => {
                    let a = src(w, i, d, 0)?;
                    let (x, ui, ii) = (a as i32, i.f(15, 0), imm);
                    w.scc = match n {
                        "s_cmpk_eq_i32" => x == ii,
                        "s_cmpk_lg_i32" => x != ii,
                        "s_cmpk_gt_i32" => x > ii,
                        "s_cmpk_ge_i32" => x >= ii,
                        "s_cmpk_lt_i32" => x < ii,
                        "s_cmpk_le_i32" => x <= ii,
                        "s_cmpk_eq_u32" => a == ui,
                        "s_cmpk_lg_u32" => a != ui,
                        "s_cmpk_gt_u32" => a > ui,
                        "s_cmpk_ge_u32" => a >= ui,
                        "s_cmpk_lt_u32" => a < ui,
                        "s_cmpk_le_u32" => a <= ui,
                        _ => return refuse("not executed yet"),
                    };
                }
                "s_cmovk_i32" => {
                    if w.scc {
                        sdst(w, d, imm as u32)?
                    }
                }
                _ => return refuse("not executed yet"),
            }
        }
        Enc::Sopc => {
            let (a, b) = (src(w, i, i.f(7, 0), 0)?, src(w, i, i.f(15, 8), 0)?);
            let (x, y) = (a as i32, b as i32);
            w.scc = match name {
                "s_cmp_eq_u32" | "s_cmp_eq_i32" => a == b,
                "s_cmp_lg_u32" | "s_cmp_lg_i32" => a != b,
                "s_cmp_gt_u32" => a > b,
                "s_cmp_ge_u32" => a >= b,
                "s_cmp_lt_u32" => a < b,
                "s_cmp_le_u32" => a <= b,
                "s_cmp_gt_i32" => x > y,
                "s_cmp_ge_i32" => x >= y,
                "s_cmp_lt_i32" => x < y,
                "s_cmp_le_i32" => x <= y,
                "s_bitcmp0_b32" => a >> (b & 31) & 1 == 0,
                "s_bitcmp1_b32" => a >> (b & 31) & 1 == 1,
                _ => return refuse("not executed yet"),
            };
        }
        Enc::Sop1 => {
            let (d, s0) = (i.f(22, 16), i.f(7, 0));
            let saveexec = |w: &mut Wave, f: &dyn Fn(u64, u64) -> u64| -> Result<(), String> {
                let old = w.exec();
                let s = if wide { src64(w, i, s0)? } else { src(w, i, s0, 0)? as u64 };
                let e = f(s, old);
                w.set_mask(EXEC, e);
                w.scc = w.exec() != 0;
                if wide { sdst64(w, d, old) } else { sdst(w, d, old as u32) }
            };
            match name {
                "s_mov_b32" => sdst(w, d, src(w, i, s0, 0)?)?,
                "s_mov_b64" => sdst64(w, d, src64(w, i, s0)?)?,
                "s_cmov_b32" => {
                    if w.scc {
                        sdst(w, d, src(w, i, s0, 0)?)?
                    }
                }
                "s_not_b32" => {
                    let r = !src(w, i, s0, 0)?;
                    w.scc = r != 0;
                    sdst(w, d, r)?
                }
                "s_not_b64" => {
                    let r = !src64(w, i, s0)?;
                    w.scc = r != 0;
                    sdst64(w, d, r)?
                }
                "s_brev_b32" => sdst(w, d, src(w, i, s0, 0)?.reverse_bits())?,
                "s_bcnt1_i32_b32" => {
                    let r = src(w, i, s0, 0)?.count_ones();
                    w.scc = r != 0;
                    sdst(w, d, r)?
                }
                "s_bcnt1_i32_b64" => {
                    let r = src64(w, i, s0)?.count_ones();
                    w.scc = r != 0;
                    sdst(w, d, r)?
                }
                "s_ff1_i32_b32" => {
                    let x = src(w, i, s0, 0)?;
                    sdst(w, d, if x == 0 { u32::MAX } else { x.trailing_zeros() })?
                }
                // S_FF1_I32_B64 (12.3 SOP1 opcode 20): the first one from the LSB, or -1.
                "s_ff1_i32_b64" => {
                    let x = src64(w, i, s0)?;
                    sdst(w, d, if x == 0 { u32::MAX } else { x.trailing_zeros() })?
                }
                // S_ABS_I32 (opcode 52): D.i = S.i < 0 ? -S.i : S.i; SCC = D != 0. abs(0x80000000)
                // stays 0x80000000 (the guide's example).
                "s_abs_i32" => {
                    let r = (src(w, i, s0, 0)? as i32).wrapping_abs() as u32;
                    w.scc = r != 0;
                    sdst(w, d, r)?
                }
                // S_BITREPLICATE_B64_B32 (opcode 59): D.u64[2i] = D.u64[2i + 1] = S0.u32[i].
                "s_bitreplicate_b64_b32" => {
                    let x = src(w, i, s0, 0)?;
                    sdst64(w, d, (0..32).fold(0u64, |m, k| m | ((x >> k & 1) as u64 * 3) << (2 * k)))?
                }
                // S_BITSET0/1_B32/B64 (opcodes 27-30): D.u[S0.u[4:0]] (or D.u64[S0.u[5:0]]) = 0 or 1;
                // the other bits of D are kept.
                "s_bitset0_b32" | "s_bitset1_b32" => {
                    let (b, old) = (src(w, i, s0, 0)? & 31, src(w, i, d, 0)?);
                    sdst(w, d, if name == "s_bitset1_b32" { old | 1 << b } else { old & !(1 << b) })?
                }
                "s_bitset0_b64" | "s_bitset1_b64" => {
                    let (b, old) = (src(w, i, s0, 0)? & 63, src64(w, i, d)?);
                    sdst64(w, d, if name == "s_bitset1_b64" { old | 1 << b } else { old & !(1 << b) })?
                }
                // S_ANDN2_WREXEC_B32/B64: EXEC = S0 & ~EXEC; D = EXEC; SCC = EXEC != 0.
                "s_andn2_wrexec_b32" | "s_andn2_wrexec_b64" => {
                    if name.ends_with("_b64") != wide {
                        return refuse(format!("{name} in a {}-lane wave", w.lanes));
                    }
                    let s = if wide { src64(w, i, s0)? } else { src(w, i, s0, 0)? as u64 };
                    let e = s & !w.exec();
                    w.set_mask(EXEC, e);
                    w.scc = w.exec() != 0;
                    let e = w.exec();
                    if wide { sdst64(w, d, e)? } else { sdst(w, d, e as u32)? }
                }
                // S_WQM_B32/B64: each bit of a quad is set when any bit of that quad is set.
                "s_wqm_b32" | "s_wqm_b64" => {
                    let x = if name.ends_with("64") { src64(w, i, s0)? } else { src(w, i, s0, 0)? as u64 };
                    let r = (0..64).filter(|q| x >> (q & !3) & 0xf != 0).fold(0u64, |m, q| m | 1 << q);
                    let r = if name.ends_with("64") { r } else { r & 0xffff_ffff };
                    w.scc = r != 0;
                    if name.ends_with("64") { sdst64(w, d, r)? } else { sdst(w, d, r as u32)? }
                }
                "s_and_saveexec_b32" | "s_and_saveexec_b64" => saveexec(w, &|s, e| s & e)?,
                "s_or_saveexec_b32" | "s_or_saveexec_b64" => saveexec(w, &|s, e| s | e)?,
                "s_andn2_saveexec_b32" | "s_andn2_saveexec_b64" => saveexec(w, &|s, e| s & !e)?,
                _ => return refuse("not executed yet"),
            }
            if name.contains("saveexec") && name.ends_with("_b64") != wide {
                return refuse(format!("{name} in a {}-lane wave", w.lanes));
            }
        }
        Enc::Sop2 => {
            let (d, c0, c1) = (i.f(22, 16), i.f(7, 0), i.f(15, 8));
            if name.ends_with("_b64") {
                let (a, b) = (src64(w, i, c0)?, src64(w, i, c1)?);
                let r = match name {
                    "s_and_b64" => a & b,
                    "s_or_b64" => a | b,
                    "s_xor_b64" => a ^ b,
                    "s_andn2_b64" => a & !b,
                    "s_orn2_b64" => a | !b,
                    "s_nand_b64" => !(a & b),
                    "s_nor_b64" => !(a | b),
                    "s_xnor_b64" => !(a ^ b),
                    // reviewed by lane A: S0 and S1 are 32-bit operands, D 64-bit; no SCC.
                    "s_bfm_b64" => {
                        let (a, b) = (src(w, i, c0, 0)? & 63, src(w, i, c1, 0)? & 63);
                        return sdst64(w, d, ((1u64 << a).wrapping_sub(1)) << b);
                    }
                    "s_cselect_b64" => {
                        sdst64(w, d, if w.scc { a } else { b })?;
                        return Ok(());
                    }
                    "s_lshl_b64" | "s_lshr_b64" => {
                        let b = src(w, i, c1, 0)? & 63;
                        let r = if name == "s_lshl_b64" { a << b } else { a >> b };
                        w.scc = r != 0;
                        sdst64(w, d, r)?;
                        return Ok(());
                    }
                    _ => return refuse("not executed yet"),
                };
                w.scc = r != 0;
                return sdst64(w, d, r);
            }
            let (a, b) = (src(w, i, c0, 0)?, src(w, i, c1, 0)?);
            let (x, y) = (a as i32, b as i32);
            let (r, scc) = match name {
                "s_and_b32" => (a & b, None),
                "s_or_b32" => (a | b, None),
                "s_xor_b32" => (a ^ b, None),
                "s_andn2_b32" => (a & !b, None),
                "s_orn2_b32" => (a | !b, None),
                "s_nand_b32" => (!(a & b), None),
                "s_nor_b32" => (!(a | b), None),
                "s_xnor_b32" => (!(a ^ b), None),
                "s_lshl_b32" => (a << (b & 31), None),
                "s_lshr_b32" => (a >> (b & 31), None),
                "s_ashr_i32" => ((x >> (b & 31)) as u32, None),
                "s_bfe_u32" => (bfe(a, b, b >> 16 & 0x7f, false), None),
                "s_bfe_i32" => (bfe(a, b, b >> 16 & 0x7f, true), None),
                "s_add_u32" => {
                    let (r, c) = a.overflowing_add(b);
                    (r, Some(c))
                }
                "s_sub_u32" => {
                    let (r, c) = a.overflowing_sub(b);
                    (r, Some(c))
                }
                "s_addc_u32" => {
                    let s = a as u64 + b as u64 + w.scc as u64;
                    (s as u32, Some(s >> 32 != 0))
                }
                "s_subb_u32" => {
                    let s = (a as u64).wrapping_sub(b as u64).wrapping_sub(w.scc as u64);
                    (s as u32, Some(s >> 32 != 0))
                }
                "s_add_i32" => {
                    let (r, o) = x.overflowing_add(y);
                    (r as u32, Some(o))
                }
                "s_sub_i32" => {
                    let (r, o) = x.overflowing_sub(y);
                    (r as u32, Some(o))
                }
                "s_mul_i32" => {
                    sdst(w, d, x.wrapping_mul(y) as u32)?;
                    return Ok(());
                }
                "s_min_u32" => (a.min(b), Some(a < b)),
                "s_max_u32" => (a.max(b), Some(a > b)),
                "s_min_i32" => (x.min(y) as u32, Some(x < y)),
                "s_max_i32" => (x.max(y) as u32, Some(x > y)),
                "s_cselect_b32" => {
                    sdst(w, d, if w.scc { a } else { b })?;
                    return Ok(());
                }
                "s_mul_hi_u32" => {
                    sdst(w, d, ((a as u64 * b as u64) >> 32) as u32)?;
                    return Ok(());
                }
                "s_pack_ll_b32_b16" | "s_pack_lh_b32_b16" | "s_pack_hh_b32_b16" => {
                    let lo = if name == "s_pack_hh_b32_b16" { a >> 16 } else { a & 0xffff };
                    let hi = if name == "s_pack_ll_b32_b16" { b & 0xffff } else { b >> 16 };
                    sdst(w, d, hi << 16 | lo)?;
                    return Ok(());
                }
                "s_bfm_b32" => {
                    sdst(w, d, (((1u64 << (a & 31)) - 1) << (b & 31)) as u32)?;
                    return Ok(());
                }
                "s_lshl1_add_u32" | "s_lshl2_add_u32" | "s_lshl3_add_u32" | "s_lshl4_add_u32" => {
                    let k = name.as_bytes()[6] - b'0';
                    let s = ((a as u64) << k) + b as u64;
                    (s as u32, Some(s >> 32 != 0))
                }
                _ => return refuse("not executed yet"),
            };
            w.scc = scc.unwrap_or(r != 0);
            sdst(w, d, r)?;
        }
        _ => unreachable!(),
    }
    Ok(())
}

// ---- floats ----

/// The class V_CMP_CLASS tests (12.9): 0 signalling NaN, 1 quiet NaN, 2 -inf, 3 -normal, 4
/// -denormal, 5 -0, 6 +0, 7 +denormal, 8 +normal, 9 +inf; `x` holds `e` exponent and `m`
/// mantissa bits under its sign.
fn fclass(x: u32, e: u32, m: u32) -> u32 {
    let (ex, man, emax) = (x >> m & ((1 << e) - 1), x & ((1 << m) - 1), (1 << e) - 1);
    if ex == emax && man != 0 {
        return man >> (m - 1) & 1;
    }
    // Magnitude: 0 zero, 1 denormal, 2 normal, 3 infinity.
    let k = if ex == emax { 3 } else if ex != 0 { 2 } else { (man != 0) as u32 };
    if x >> (e + m) & 1 == 1 { 5 - k } else { 6 + k }
}

fn ftz(x: f32) -> f32 {
    if x.is_subnormal() { 0.0f32.copysign(x) } else { x }
}

fn snan(x: f32) -> bool {
    x.is_nan() && x.to_bits() & 0x40_0000 == 0
}

/// V_MIN_F32, IEEE mode off: a NaN operand gives the other; -0 is below +0.
fn fmin(a: f32, b: f32) -> Result<f32, String> {
    if snan(a) || snan(b) {
        return refuse("a signalling NaN into min (IEEE mode not known)");
    }
    Ok(if a.is_nan() { b } else if b.is_nan() { a } else if a == 0.0 && b == 0.0 { if a.is_sign_negative() { a } else { b } } else if a < b { a } else { b })
}

/// V_MAX_F32, IEEE mode off: a NaN operand gives the other; +0 is above -0.
fn fmax(a: f32, b: f32) -> Result<f32, String> {
    if snan(a) || snan(b) {
        return refuse("a signalling NaN into max (IEEE mode not known)");
    }
    Ok(if a.is_nan() { b } else if b.is_nan() { a } else if a == 0.0 && b == 0.0 { if a.is_sign_positive() { a } else { b } } else if a > b { a } else { b })
}

/// f32 to f16, rounding toward zero (`v_cvt_pkrtz_f16_f32`); f32 denormals are flushed.
pub fn f32_to_f16_rtz(x: u32) -> u32 {
    let s = x >> 16 & 0x8000;
    let (e, m) = (x >> 23 & 0xff, x & 0x7f_ffff);
    if e == 0xff {
        return s | if m != 0 { 0x7e00 } else { 0x7c00 };
    }
    if e == 0 {
        return s;
    }
    let ub = e as i32 - 127;
    if ub > 15 {
        return s | 0x7bff; // toward zero: the largest finite
    }
    if ub >= -14 {
        return s | ((ub + 15) as u32) << 10 | m >> 13;
    }
    // f16 subnormal: value * 2^24 = (1.m) * 2^(ub + 24), truncated.
    let sh = (-(ub + 1)) as u32; // 23 - (ub + 24)
    s | if sh >= 32 { 0 } else { (0x80_0000 | m) >> sh }
}

/// f16 to f32, exact (f16 subnormals kept).
pub fn f16_to_f32(h: u32) -> u32 {
    let s = (h & 0x8000) << 16;
    let (e, m) = (h >> 10 & 0x1f, h & 0x3ff);
    match (e, m) {
        (0, 0) => s,
        (0, _) => s | (m as f32 * 2f32.powi(-24)).to_bits(),
        (0x1f, 0) => s | 0x7f80_0000,
        (0x1f, _) => s | 0x7fc0_0000 | m << 13,
        _ => s | (e + 112) << 23 | m << 13,
    }
}

/// V_FMA_MIX_F32, V_FMA_MIXLO_F16, V_FMA_MIXHI_F16 (guide 12.10 VOP3P opcodes 32-34, PDF pages
/// 174-175; fields 13.3.5, page 272-273): "a single MAD operation on a mixture of 16- and 32-bit
/// inputs" (6.7). Per source, {OPSEL_HI, OPSEL}: 0 or 1 = the 32-bit value, 2 = an f16 in bits
/// 15:0, 3 = an f16 in bits 31:16. NEG negates a source; for the mix forms NEG_HI is an absolute
/// value. CLMP clamps the result to [0, 1].
/// inferred: OPSEL_HI's bits by field name (bit 59 source 0, bit 60 source 1, OPSEL_HI2 bit 14
/// source 2; the table's description line names them otherwise and reads garbled); the sum is
/// fused, rounded once to the result's size, to nearest even; f16 denormals are kept, f32
/// sources and results flushed as elsewhere; MIXLO/MIXHI keep the other half of the
/// destination.
/// Packed f16 arithmetic (12.x VOP3P: V_PK_ADD/MUL/MIN/MAX/FMA_F16): the low result from the
/// sources' halves OPSEL picks, negated by NEG; the high result from the halves OPSEL_HI picks,
/// negated by NEG_HI. Each half is computed exactly (in f64: an f16 product or sum needs at
/// most 40 significant bits) and rounded once to f16 (round to nearest even; f16 denormals kept,
/// the guide's "denormals are supported" for F16 ops). MIN and MAX return the non-NaN operand
/// (IEEE mode off, as the compute programs run) and order -0 below +0 (as V_MIN/MAX_F32 here).
/// Inline float constants are refused (which half form applies is not stated).
fn vop3p_f16(w: &mut Wave, i: &Inst, op: &str) -> Result<(), String> {
    let (dst, neg_hi, opsel, clamp, neg) = (i.f(7, 0) as usize, i.f(10, 8), i.f(13, 11), i.f(15, 15) == 1, i.f(63, 61));
    let opsel_hi = i.f(59, 59) | i.f(60, 60) << 1 | i.f(14, 14) << 2;
    let n = if op == "fma" { 3 } else { 2 };
    let srcs = [i.f(40, 32), i.f(49, 41), i.f(58, 50)];
    if srcs[..n].iter().any(|&c| (129..256).contains(&c) && !(106..=127).contains(&c)) {
        return refuse("a packed f16 operation with an inline constant other than 0");
    }
    let exec = w.exec();
    let (mut tainted, mut filt) = (0u64, 0u64);
    for &c in &srcs[..n] {
        if c >= 256 {
            tainted |= w.approx[(c - 256) as usize];
            filt |= w.filtered[(c - 256) as usize];
        }
    }
    let pick = |a: f64, b: f64, max: bool| -> f64 {
        if a.is_nan() {
            return b;
        }
        if b.is_nan() {
            return a;
        }
        if a == b {
            // -0 against +0: max takes +0, min -0.
            return if (a.is_sign_negative() == max) { b } else { a };
        }
        if (a > b) == max { a } else { b }
    };
    for lane in 0..w.lanes as usize {
        if exec >> lane & 1 == 0 {
            continue;
        }
        let mut out = 0u32;
        for (half, sel, negs) in [(0, opsel, neg), (1, opsel_hi, neg_hi)] {
            let mut x = [0f64; 3];
            for k in 0..n {
                let raw = src(w, i, srcs[k], lane)?;
                let h = if sel >> k & 1 == 1 { raw >> 16 } else { raw & 0xffff };
                let v = f32::from_bits(f16_to_f32(h)) as f64;
                x[k] = if negs >> k & 1 == 1 { -v } else { v };
            }
            let mut r = match op {
                "add" => x[0] + x[1],
                "mul" => x[0] * x[1],
                "fma" => x[0] * x[1] + x[2],
                "min" => pick(x[0], x[1], false),
                _ => pick(x[0], x[1], true),
            };
            if clamp {
                if r.is_nan() {
                    return refuse("clamp of a NaN");
                }
                r = r.clamp(0.0, 1.0);
            }
            out |= f64_to_f16(r) << (16 * half);
        }
        w.v[dst][lane] = out;
    }
    w.approx[dst] = (w.approx[dst] & !exec) | (tainted & exec);
    w.filtered[dst] = (w.filtered[dst] & !exec) | (filt & exec);
    Ok(())
}

fn vop3p(w: &mut Wave, i: &Inst, name: &str) -> Result<(), String> {
    if let Some(op) = name.strip_prefix("v_pk_").and_then(|n| n.strip_suffix("_f16")).filter(|o| ["add", "mul", "min", "max", "fma"].contains(o)) {
        return vop3p_f16(w, i, op);
    }
    let out = match name {
        "v_fma_mix_f32" => 0,
        "v_fma_mixlo_f16" => 1,
        "v_fma_mixhi_f16" => 2,
        _ => return refuse("not executed yet"),
    };
    let (dst, neg_hi, opsel, clamp, neg) = (i.f(7, 0) as usize, i.f(10, 8), i.f(13, 11), i.f(15, 15) == 1, i.f(63, 61));
    let opsel_hi = i.f(59, 59) | i.f(60, 60) << 1 | i.f(14, 14) << 2;
    let srcs = [i.f(40, 32), i.f(49, 41), i.f(58, 50)];
    let exec = w.exec();
    let (mut tainted, mut filt) = (0u64, 0u64);
    for &c in &srcs {
        if c >= 256 {
            tainted |= w.approx[(c - 256) as usize];
            filt |= w.filtered[(c - 256) as usize];
        }
    }
    for lane in 0..w.lanes as usize {
        if exec >> lane & 1 == 0 {
            continue;
        }
        let mut x = [0f64; 3];
        for k in 0..3 {
            let raw = src(w, i, srcs[k], lane)?;
            let v = if opsel_hi >> k & 1 == 0 {
                ftz(f32::from_bits(raw))
            } else {
                if (240..=248).contains(&srcs[k]) {
                    // Operands 240-248 are "single, double, or half-precision inline floats"
                    // (6.2, page 51); 1/(2*PI) as a half is 0x3118. inferred: an f16 source takes
                    // the half form (the guide says the forms exist, not which applies), and
                    // OPSEL does not apply to a constant.
                    const HALF: [u32; 9] = [0x3800, 0xb800, 0x3c00, 0xbc00, 0x4000, 0xc000, 0x4400, 0xc400, 0x3118];
                    f32::from_bits(f16_to_f32(HALF[(srcs[k] - 240) as usize]))
                } else {
                    f32::from_bits(f16_to_f32(if opsel >> k & 1 == 1 { raw >> 16 } else { raw & 0xffff }))
                }
            } as f64;
            let v = if neg_hi >> k & 1 == 1 { v.abs() } else { v };
            x[k] = if neg >> k & 1 == 1 { -v } else { v };
        }
        // The product of two values of at most 24 significant bits is exact in f64.
        // ponytail: the f64 sum can round before the final rounding (a double rounding on rare
        // ties); exact sum via two-sum if a disagreement ever points here.
        let mut r = x[0] * x[1] + x[2];
        if clamp {
            if r.is_nan() {
                return refuse("clamp of a NaN");
            }
            r = r.clamp(0.0, 1.0);
        }
        let d = &mut w.v[dst][lane];
        *d = match out {
            0 => ftz(r as f32).to_bits(),
            1 => *d & 0xffff_0000 | f64_to_f16(r),
            _ => *d & 0xffff | f64_to_f16(r) << 16,
        };
    }
    w.approx[dst] = (w.approx[dst] & !exec) | (tainted & exec);
    w.filtered[dst] = (w.filtered[dst] & !exec) | (filt & exec);
    Ok(())
}

/// f64 to f16, rounding to nearest even; f16 subnormals kept, overflow to infinity.
fn f64_to_f16(x: f64) -> u32 {
    let s = if x.is_sign_negative() { 0x8000 } else { 0 };
    let a = x.abs();
    if a.is_nan() {
        return s | 0x7e00;
    }
    if a < 2f64.powi(-14) {
        return s | (a * 2f64.powi(24)).round_ties_even() as u32; // 0x400 is the smallest normal
    }
    let mut e = ((a.to_bits() >> 52) as i32) - 1023;
    let mut m = ((a / 2f64.powi(e) - 1.0) * 1024.0).round_ties_even() as u32;
    if m == 1024 {
        (e, m) = (e + 1, 0);
    }
    if e > 15 {
        return s | 0x7c00;
    }
    s | ((e + 15) as u32) << 10 | m
}

fn valu(w: &mut Wave, i: &Inst, name: &str) -> Result<(), String> {
    // SDWA (guide 13.3.7 table 88, PDF page 274-275) on VOP1/VOP2: the real SRC0 (VGPR, or SGPR
    // when S0), byte/word selects with sign or zero extension per source, and DST_SEL with
    // DST_U (pad zeros, sign-extend, preserve). SDWAB (13.3.8 table 89, PDF pages 266-267) on
    // VOPC: the same source fields, with SDST [46:40] and SD [47] (0 = VCC) in place of DST_SEL,
    // DST_U, CLAMP and OMOD. Refused: clamp and omod, sub-dword selects on float operands.
    let sdwa = if i.ext == Ext::Sdwa {
        if i.enc != Enc::Vopc && (!matches!(i.enc, Enc::Vop1 | Enc::Vop2) || i.f(45, 45) == 1 || i.f(47, 46) != 0) {
            return refuse("SDWA with clamp or omod");
        }
        Some(i.f(63, 32))
    } else if i.ext == Ext::Dpp16 {
        if !matches!(i.enc, Enc::Vop1 | Enc::Vop2) {
            return refuse("DPP on a compare");
        }
        None
    } else if i.ext != Ext::None {
        return refuse(format!("with {:?}", i.ext));
    } else {
        None
    };
    let dpp = (i.ext == Ext::Dpp16).then(|| i.f(63, 32));
    // Operands: (dst, srcs, abs, neg, omod, clamp, sdst of the VOP3b and compare forms).
    let vop3b = matches!(name, "v_add_co_u32" | "v_sub_co_u32" | "v_subrev_co_u32" | "v_add_co_ci_u32" | "v_sub_co_ci_u32" | "v_subrev_co_ci_u32");
    let (dst, srcs, abs, neg, omod, clamp, sd) = match i.enc {
        Enc::Vop1 => (i.f(24, 17), vec![i.f(8, 0)], 0, 0, 0, false, None),
        Enc::Vop2 => (i.f(24, 17), vec![i.f(8, 0), 256 + i.f(16, 9), VCC], 0, 0, 0, false, Some(VCC)),
        Enc::Vopc => (0, vec![i.f(8, 0), 256 + i.f(16, 9)], 0, 0, 0, false, Some(VCC)),
        Enc::Vop3 if vop3b => (i.f(7, 0), vec![i.f(40, 32), i.f(49, 41), i.f(58, 50)], 0, i.f(63, 61), i.f(60, 59), i.f(15, 15) == 1, Some(i.f(14, 8))),
        Enc::Vop3 => {
            // OPSEL (13.3.4 table 82): [11] src0, [12] src1 high half. Executed only for the
            // 16-bit multiplies of V_MAD_U32_U16 / V_MAD_I32_I16.
            // V_PERMLANE16/X16 overload OPSEL[0] as FI and OPSEL[1] as BOUND_CTRL (12.12).
            let halves = matches!(name, "v_mad_u32_u16" | "v_mad_i32_i16" | "v_permlane16_b32" | "v_permlanex16_b32");
            if i.f(14, 11) != 0 && !(halves && i.f(14, 13) == 0) {
                return refuse("with opsel");
            }
            (i.f(7, 0), vec![i.f(40, 32), i.f(49, 41), i.f(58, 50)], i.f(10, 8), i.f(63, 61), i.f(60, 59), i.f(15, 15) == 1, Some(i.f(7, 0)))
        }
        _ => unreachable!(),
    };
    let (srcs, abs, neg) = match (sdwa, dpp) {
        (None, Some(x)) => {
            let mut v = srcs;
            v[0] = 256 + (x & 0xff);
            (v, (x >> 21 & 1) | (x >> 23 & 1) << 1, (x >> 20 & 1) | (x >> 22 & 1) << 1)
        }
        _ => match sdwa {
        Some(x) => {
            let mut v = srcs;
            v[0] = (x & 0xff) + if x >> 23 & 1 == 1 { 0 } else { 256 };
            if v.len() > 1 && x >> 31 & 1 == 1 {
                v[1] -= 256;
            }
            (v, (x >> 21 & 1) | (x >> 29 & 1) << 1, (x >> 20 & 1) | (x >> 28 & 1) << 1)
        }
        None => (srcs, abs, neg),
        },
    };
    // DPP16 (guide 13.3.9 tables 90-91, PDF pages 276-277): SRC0 comes from another lane of the
    // same row of 16 (quad permute, row shift left/right, rotate right, mirror, half mirror).
    // Out of range: BC = 1 writes (inferred: with a source of 0), BC = 0 leaves the lane. An
    // inactive source lane reads 0 unless FI. BANK_MASK and ROW_MASK disable destination lanes.
    // Other DPP_CTRL values are refused.
    let mut dpp_src = [None::<u32>; 64];
    let mut dpp_write = u64::MAX;
    if let Some(x) = dpp {
        let (ctrl, fi, bc, bank, row) = (x >> 8 & 0x1ff, x >> 18 & 1 == 1, x >> 19 & 1 == 1, x >> 24 & 0xf, x >> 28 & 0xf);
        let exec = w.exec();
        for n in 0..w.lanes as usize {
            let c = (ctrl & 0xf) as usize;
            let from = match ctrl {
                0..=0xff => Some((n & 0x3c) + (ctrl as usize >> (n % 4 * 2) & 3)),
                0x101..=0x10f => ((n & 0xf) < 16 - c).then(|| n + c),
                0x111..=0x11f => ((n & 0xf) >= c).then(|| n - c),
                0x121..=0x12f => Some(if (n & 0xf) >= c { n - c } else { n + 16 - c }),
                0x140 => Some((n & !0xf) + 15 - (n & 0xf)),
                0x141 => Some((n & !7) + 7 - (n & 7)),
                _ => return refuse(format!("DPP_CTRL {ctrl:#x}")),
            };
            let src0 = (srcs[0] - 256) as usize;
            dpp_src[n] = match from {
                None if bc => Some(0),
                None => {
                    dpp_write &= !(1 << n);
                    None
                }
                Some(s) if exec >> s & 1 == 0 && !fi => Some(0),
                Some(s) => Some(w.v[src0][s]),
            };
            if bank >> (n >> 2 & 3) & 1 == 0 || row >> (n >> 4) & 1 == 0 {
                dpp_write &= !(1 << n);
            }
        }
    }
    let sel = |x: u32, sel: u32, sext: bool| -> Result<u32, String> {
        let (sh, bits) = match sel {
            0..=3 => (8 * sel, 8),
            4 => (0, 16),
            5 => (16, 16),
            6 => return Ok(x),
            _ => return refuse("SDWA select 7"),
        };
        let v = x >> sh & ((1 << bits) - 1);
        Ok(if sext { ((v << (32 - bits)) as i32 >> (32 - bits)) as u32 } else { v })
    };
    let is_cmp = i.enc == Enc::Vopc || i.enc == Enc::Vop3 && i.op < 256;
    let sd = match sdwa {
        Some(d) if i.enc == Enc::Vopc && d >> 15 & 1 == 1 => Some(d >> 8 & 0x7f),
        _ => sd,
    };
    let opsel = if i.enc == Enc::Vop3 && !vop3b { i.f(12, 11) } else { 0 };
    let class = name.contains("_class_");
    if let (true, Some(d)) = (is_cmp, sdwa) {
        // A float operand takes no sub-dword select (the class mask in S1 is an integer).
        let float_src = |k: u32| (name.ends_with("_f32") || name.ends_with("_f16")) && !(class && k == 1);
        if (0..2).any(|k| float_src(k) && d >> (16 + 8 * k) & 7 != 6) {
            return refuse("SDWA sub-dword select on a float compare operand");
        }
    }
    if class && (abs >> 1 & 1 == 1 || neg >> 1 & 1 == 1) {
        return refuse("abs or neg on the class mask");
    }
    let float = name.ends_with("_f32") && !name.starts_with("v_cvt_f32_") && name != "v_cvt_pkrtz_f16_f32" || name.starts_with("v_cvt_u32_f32") || name.starts_with("v_cvt_i32_f32") || name == "v_cvt_pkrtz_f16_f32";
    // V_MOV_B32 and V_CNDMASK_B32 take abs and neg when their data are floats: sign bit
    // operations, no flush.
    let sign_ok = matches!(name, "v_mov_b32" | "v_cndmask_b32") && omod == 0 && !clamp;
    // Integer to float converts: a float result, so OMOD and CLAMP apply (13.3.4); inputs are
    // integers, so no ABS or NEG.
    let int_to_float = matches!(name, "v_cvt_f32_u32" | "v_cvt_f32_i32" | "v_cvt_f32_ubyte0" | "v_cvt_f32_ubyte1" | "v_cvt_f32_ubyte2" | "v_cvt_f32_ubyte3");
    if !float && !sign_ok && (abs != 0 || neg != 0 || (omod != 0 || clamp) && !int_to_float) {
        return refuse("integer operation with input or output modifiers");
    }
    if name == "v_readfirstlane_b32" {
        let e = w.exec();
        let lane = if e == 0 { 0 } else { e.trailing_zeros() as usize };
        let v = src(w, i, srcs[0], lane)?;
        let d = if i.enc == Enc::Vop1 { i.f(24, 17) } else { i.f(7, 0) };
        return sdst(w, d, v);
    }
    // V_READLANE_B32 / V_WRITELANE_B32: one lane, S1 % wave size, ignoring exec.
    if name == "v_readlane_b32" || name == "v_writelane_b32" {
        let lane = (src(w, i, srcs[1], 0)? % w.lanes) as usize;
        if name == "v_readlane_b32" {
            let v = src(w, i, srcs[0], lane)?;
            return sdst(w, i.f(7, 0), v);
        }
        let v = src(w, i, srcs[0], 0)?;
        w.v[dst as usize][lane] = v;
        return Ok(());
    }
    // V_PERMLANE16_B32 / V_PERMLANEX16_B32 (12.12 opcodes 887, 888): lane i
    // of each row of 16 takes S0 from lane lanesel[4i + 3:4i] of its own row (X16: of the other
    // row of its pair), lanesel = {S2, S1}. inferred: an inactive source lane reads 0 unless FI
    // (OPSEL[0]), as DPP's FI (13.3.9); BOUND_CTRL has no lane out of range to act on.
    if name == "v_permlane16_b32" || name == "v_permlanex16_b32" {
        if !(256..512).contains(&srcs[0]) {
            return refuse("a permlane source 0 that is not a VGPR");
        }
        let (src0, fi) = ((srcs[0] - 256) as usize, i.f(11, 11) == 1);
        let sel = src(w, i, srcs[1], 0)? as u64 | (src(w, i, srcs[2], 0)? as u64) << 32;
        let exec = w.exec();
        let (old, taint, filt) = (w.v[src0], w.approx[src0], w.filtered[src0]);
        for lane in (0..w.lanes as usize).filter(|l| exec >> l & 1 == 1) {
            let row = if name == "v_permlanex16_b32" { (lane >> 4) ^ 1 } else { lane >> 4 };
            let from = row * 16 + (sel >> (4 * (lane & 15)) & 15) as usize;
            let live = exec >> from & 1 == 1 || fi;
            w.v[dst as usize][lane] = if live { old[from] } else { 0 };
            let bit = |m: u64| (live && m >> from & 1 == 1) as u64;
            w.approx[dst as usize] = w.approx[dst as usize] & !(1 << lane) | bit(taint) << lane;
            w.filtered[dst as usize] = w.filtered[dst as usize] & !(1 << lane) | bit(filt) << lane;
        }
        return Ok(());
    }
    // V_SWAP_B32 (12.8 VOP1 opcode 101): D and S0 (VGPRs) trade values, with their taints.
    if name == "v_swap_b32" {
        if !(256..512).contains(&srcs[0]) || sdwa.is_some() || dpp.is_some() {
            return refuse("a swap with a source that is not a VGPR, or SDWA or DPP");
        }
        let (a, b, exec) = (dst as usize, (srcs[0] - 256) as usize, w.exec());
        for lane in (0..w.lanes as usize).filter(|l| exec >> l & 1 == 1) {
            (w.v[a][lane], w.v[b][lane]) = (w.v[b][lane], w.v[a][lane]);
        }
        for m in [&mut w.approx, &mut w.filtered] {
            let (x, y) = (m[a], m[b]);
            (m[a], m[b]) = (x & !exec | y & exec, y & !exec | x & exec);
        }
        return Ok(());
    }
    // V_LSHLREV_B64 / V_LSHRREV_B64 / V_ASHRREV_I64: D.u64 = S1.u64 shifted by S0[5:0].
    if matches!(name, "v_lshlrev_b64" | "v_lshrrev_b64" | "v_ashrrev_i64") {
        let exec = w.exec();
        for lane in 0..w.lanes as usize {
            if exec >> lane & 1 == 0 {
                continue;
            }
            let k = src(w, i, srcs[0], lane)? & 63;
            let x = match srcs[1] {
                c @ 256..=510 => w.v[(c - 256) as usize][lane] as u64 | (w.v[(c - 255) as usize][lane] as u64) << 32,
                c => src64(w, i, c)?,
            };
            let r = match name {
                "v_lshlrev_b64" => x << k,
                "v_lshrrev_b64" => x >> k,
                _ => ((x as i64) >> k) as u64,
            };
            w.v[dst as usize][lane] = r as u32;
            w.v[dst as usize + 1][lane] = (r >> 32) as u32;
        }
        return Ok(());
    }
    let exec = w.exec();
    let mut mask_out = 0u64;
    let mut out = [0u32; 64];
    let carry_in = if matches!(name, "v_add_co_ci_u32" | "v_sub_co_ci_u32" | "v_subrev_co_ci_u32" | "v_cndmask_b32") {
        Some(w.mask(if i.enc == Enc::Vop2 { VCC } else { srcs[2] }))
    } else {
        None
    };
    for lane in 0..w.lanes as usize {
        if exec >> lane & 1 == 0 {
            continue;
        }
        let r = |k: usize| -> Result<u32, String> {
            let x = if dpp.is_some() && k == 0 { Ok(dpp_src[lane].unwrap_or(0)) } else { src(w, i, srcs[k], lane) };
            let x = x.map(|x| if sign_ok { (x & !((abs >> k & 1) << 31)) ^ ((neg >> k & 1) << 31) } else { x })?;
            match sdwa {
                Some(d) if k < 2 => sel(x, d >> (16 + 8 * k as u32) & 7, d >> (19 + 8 * k as u32) & 1 == 1),
                _ => Ok(x),
            }
        };
        let fa = |k: usize| -> Result<f32, String> {
            let mut x = ftz(f32::from_bits(r(k)?));
            if abs >> k & 1 == 1 {
                x = x.abs();
            }
            if neg >> k & 1 == 1 {
                x = -x;
            }
            Ok(x)
        };
        let lit = || f32::from_bits(i.lit.unwrap_or(0));
        let fres = |x: f32| -> u32 {
            let x = match omod {
                1 => x * 2.0,
                2 => x * 4.0,
                3 => x * 0.5,
                _ => x,
            };
            let x = if clamp { if x.is_nan() { 0.0 } else { x.clamp(0.0, 1.0) } } else { x };
            ftz(x).to_bits()
        };
        let cin = carry_in.map(|m| (m >> lane & 1) as u32);
        if is_cmp {
            let base = name.trim_start_matches("v_cmpx_").trim_start_matches("v_cmp_");
            let (op, ty) = base.split_once('_').ok_or("compare form")?;
            let t = match ty {
                // V_CMP_CLASS_F32 / _F16 (12.9 VOPC opcodes 136, 143, PDF page 164): true if S0 is
                // any class S1.u selects. inferred: the raw value, not flushed (a class test
                // reports denormals); ABS and NEG act on its sign bit.
                "f32" | "f16" if op == "class" => {
                    let (x, sign) = if ty == "f32" { (r(0)?, 31) } else { (r(0)? & 0xffff, 15) };
                    let x = (x & !((abs & 1) << sign)) ^ ((neg & 1) << sign);
                    let c = if ty == "f32" { fclass(x, 8, 23) } else { fclass(x, 5, 10) };
                    r(1)? >> c & 1 == 1
                }
                "f32" => {
                    let (a, b) = (fa(0)?, fa(1)?);
                    match op {
                        "f" => false,
                        "lt" => a < b,
                        "eq" => a == b,
                        "le" => a <= b,
                        "gt" => a > b,
                        "lg" => a < b || a > b,
                        "ge" => a >= b,
                        "o" => !a.is_nan() && !b.is_nan(),
                        "u" => a.is_nan() || b.is_nan(),
                        "nge" => !(a >= b),
                        "nlg" => !(a < b || a > b),
                        "ngt" => !(a > b),
                        "nle" => !(a <= b),
                        "neq" => !(a == b),
                        "nlt" => !(a < b),
                        "tru" => true,
                        _ => return refuse("not executed yet"),
                    }
                }
                // V_CMP_*_I16 / _U16 (12.9 opcodes 137-175): the low halves, signed or not.
                "u32" | "i32" | "u16" | "i16" => {
                    let (a, b) = match ty {
                        "u16" => (r(0)? & 0xffff, r(1)? & 0xffff),
                        "i16" => (r(0)? as u16 as i16 as i32 as u32, r(1)? as u16 as i16 as i32 as u32),
                        _ => (r(0)?, r(1)?),
                    };
                    let (x, y) = (a as i32, b as i32);
                    let s = ty.starts_with('i');
                    match op {
                        "f" => false,
                        "lt" => if s { x < y } else { a < b },
                        "eq" => a == b,
                        "le" => if s { x <= y } else { a <= b },
                        "gt" => if s { x > y } else { a > b },
                        "ne" => a != b,
                        "ge" => if s { x >= y } else { a >= b },
                        "t" => true,
                        _ => return refuse("not executed yet"),
                    }
                }
                _ => return refuse("not executed yet"),
            };
            mask_out |= (t as u64) << lane;
            continue;
        }
        let v = match name {
            "v_mov_b32" => r(0)?,
            "v_not_b32" => !r(0)?,
            "v_bfrev_b32" => r(0)?.reverse_bits(),
            "v_ffbh_u32" => {
                let x = r(0)?;
                if x == 0 { u32::MAX } else { x.leading_zeros() }
            }
            "v_ffbl_b32" => {
                let x = r(0)?;
                if x == 0 { u32::MAX } else { x.trailing_zeros() }
            }
            "v_cvt_f32_u32" => fres(r(0)? as f32),
            "v_cvt_f32_i32" => fres(r(0)? as i32 as f32),
            // V_CVT_F32_UBYTE0-3 (12.8 VOP1 opcodes 17-20): D.f = (float)S0.u[8n + 7:8n].
            "v_cvt_f32_ubyte0" | "v_cvt_f32_ubyte1" | "v_cvt_f32_ubyte2" | "v_cvt_f32_ubyte3" => {
                let n = (name.as_bytes()[name.len() - 1] - b'0') as u32;
                fres((r(0)? >> (8 * n) & 0xff) as f32)
            }
            // V_MUL_HI_I32 (12.12 opcode 364): D.i = (S0.i * S1.i) >> 32.
            // V_MAD_U32_U24 / V_MAD_I32_I24 (opcodes 323, 322): D = S0[23:0] * S1[23:0] + S2.
            "v_mad_u32_u24" => (r(0)? & 0xff_ffff).wrapping_mul(r(1)? & 0xff_ffff).wrapping_add(r(2)?),
            "v_mad_i32_i24" => ((r(0)? << 8) as i32 >> 8).wrapping_mul((r(1)? << 8) as i32 >> 8).wrapping_add(r(2)? as i32) as u32,
            "v_mul_hi_i32" => ((r(0)? as i32 as i64 * r(1)? as i32 as i64) >> 32) as u32,
            // V_MAD_U32_U16 / V_MAD_I32_I16 (opcodes 883, 885): D = S0.16 * S1.16 + S2.32, the
            // halves by OPSEL.
            // reviewed by lane A: CLAMP is refused above (an integer operation's modifier); an
            // inline float constant (240-248) as a 16-bit source has no stated form, refused.
            "v_mad_u32_u16" | "v_mad_i32_i16" => {
                if srcs[..2].iter().any(|c| (240..=248).contains(c)) {
                    return refuse("an inline float constant as a 16-bit integer source");
                }
                let h = |x: u32, k: u32| if opsel >> k & 1 == 1 { x >> 16 } else { x & 0xffff };
                let (a, b) = (h(r(0)?, 0), h(r(1)?, 1));
                if name == "v_mad_u32_u16" {
                    (a * b).wrapping_add(r(2)?)
                } else {
                    ((a as u16 as i16 as i32) * (b as u16 as i16 as i32)).wrapping_add(r(2)? as i32) as u32
                }
            }
            "v_cvt_u32_f32" => fa(0)? as u32,
            "v_cvt_i32_f32" => fa(0)? as i32 as u32,
            "v_and_b32" => r(0)? & r(1)?,
            "v_or_b32" => r(0)? | r(1)?,
            "v_xor_b32" => r(0)? ^ r(1)?,
            "v_lshlrev_b32" => r(1)? << (r(0)? & 31),
            "v_lshrrev_b32" => r(1)? >> (r(0)? & 31),
            "v_ashrrev_i32" => ((r(1)? as i32) >> (r(0)? & 31)) as u32,
            "v_add_nc_u32" => r(0)?.wrapping_add(r(1)?),
            "v_sub_nc_u32" => r(0)?.wrapping_sub(r(1)?),
            "v_subrev_nc_u32" => r(1)?.wrapping_sub(r(0)?),
            "v_min_u32" => r(0)?.min(r(1)?),
            "v_max_u32" => r(0)?.max(r(1)?),
            "v_min_i32" => (r(0)? as i32).min(r(1)? as i32) as u32,
            "v_max_i32" => (r(0)? as i32).max(r(1)? as i32) as u32,
            "v_mul_lo_u32" => r(0)?.wrapping_mul(r(1)?),
            // reviewed by lane A
            "v_mul_hi_u32" => ((r(0)? as u64 * r(1)? as u64) >> 32) as u32,
            "v_mul_u32_u24" => (r(0)? & 0xff_ffff).wrapping_mul(r(1)? & 0xff_ffff),
            "v_mul_i32_i24" => ((r(0)? << 8) as i32 >> 8).wrapping_mul((r(1)? << 8) as i32 >> 8) as u32,
            // V_MBCNT_LO/HI_U32_B32: S1 plus the bits of S0 below this lane (low or high half).
            "v_mbcnt_lo_u32_b32" => r(1)?.wrapping_add((r(0)? & ((1u64 << lane) - 1) as u32).count_ones()),
            "v_mbcnt_hi_u32_b32" => r(1)?.wrapping_add((r(0)? & (((1u128 << lane) - 1) >> 32) as u32).count_ones()),
            "v_bcnt_u32_b32" => r(1)?.wrapping_add(r(0)?.count_ones()),
            "v_bfm_b32" => (((1u64 << (r(0)? & 31)) - 1) << (r(1)? & 31)) as u32,
            "v_bfe_u32" => bfe(r(0)?, r(1)?, r(2)? & 31, false),
            "v_bfe_i32" => bfe(r(0)?, r(1)?, r(2)? & 31, true), // inferred: the sign extension
            "v_bfi_b32" => {
                let m = r(0)?;
                (m & r(1)?) | (!m & r(2)?)
            }
            "v_alignbit_b32" => ((((r(0)? as u64) << 32) | r(1)? as u64) >> (r(2)? & 31)) as u32,
            "v_lshl_or_b32" => (r(0)? << (r(1)? & 31)) | r(2)?,
            "v_and_or_b32" => (r(0)? & r(1)?) | r(2)?,
            "v_or3_b32" => r(0)? | r(1)? | r(2)?,
            "v_xor3_b32" => r(0)? ^ r(1)? ^ r(2)?,
            "v_lshl_add_u32" => (r(0)? << (r(1)? & 31)).wrapping_add(r(2)?),
            // V_PACK_B32_F16 (12.x): "D[31:16].f16 = S1.f16; D[15:0].f16 = S0.f16", the halves
            // OPSEL picks (bit 0 source 0's high half, bit 1 source 1's).
            "v_pack_b32_f16" => {
                let opsel = i.f(14, 11);
                let half = |v: u32, hi: bool| if hi { v >> 16 } else { v & 0xffff };
                half(r(0)?, opsel & 1 == 1) | half(r(1)?, opsel & 2 == 2) << 16
            }
            // V_PERM_B32 (12.x): each byte of D picks a byte of {S0, S1} (S1 the low dword) by
            // the selector byte of S2: 0-7 that byte, 8-11 the sign of bytes 1, 3, 5, 7 spread,
            // 12 zero, 13 and above 0xff.
            "v_perm_b32" => {
                let b = (r(0)? as u64) << 32 | r(1)? as u64;
                let byte = |k: u32| (b >> (8 * k) & 0xff) as u32;
                let sel = r(2)?;
                (0..4).map(|j| {
                    let s = sel >> (8 * j) & 0xff;
                    let v = match s {
                        13.. => 0xff,
                        12 => 0,
                        8..=11 => (byte(2 * (s - 8) + 1) >> 7) * 0xff,
                        _ => byte(s),
                    };
                    v << (8 * j)
                }).fold(0, |a, x| a | x)
            }
            "v_add_lshl_u32" => r(0)?.wrapping_add(r(1)?) << (r(2)? & 31),
            "v_add3_u32" => r(0)?.wrapping_add(r(1)?).wrapping_add(r(2)?),
            "v_min3_u32" => r(0)?.min(r(1)?).min(r(2)?),
            "v_max3_u32" => r(0)?.max(r(1)?).max(r(2)?),
            "v_med3_u32" => {
                let (a, b, c) = (r(0)?, r(1)?, r(2)?);
                a.max(b).min(a.min(b).max(c))
            }
            "v_min3_i32" => (r(0)? as i32).min(r(1)? as i32).min(r(2)? as i32) as u32,
            "v_max3_i32" => (r(0)? as i32).max(r(1)? as i32).max(r(2)? as i32) as u32,
            "v_med3_i32" => {
                let (a, b, c) = (r(0)? as i32, r(1)? as i32, r(2)? as i32);
                a.max(b).min(a.min(b).max(c)) as u32
            }
            // reviewed by lane A: ABS and NEG as sign-bit operations (`sign_ok`), OMOD and CLAMP refused.
            "v_cndmask_b32" => {
                if cin.unwrap() == 1 { r(1)? } else { r(0)? }
            }
            "v_add_co_u32" | "v_add_co_ci_u32" => {
                let s = r(0)? as u64 + r(1)? as u64 + cin.unwrap_or(0) as u64;
                mask_out |= (s >> 32 & 1) << lane;
                s as u32
            }
            "v_sub_co_u32" | "v_sub_co_ci_u32" | "v_subrev_co_u32" | "v_subrev_co_ci_u32" => {
                let (a, b) = if name.starts_with("v_subrev") { (r(1)?, r(0)?) } else { (r(0)?, r(1)?) };
                let s = (a as u64).wrapping_sub(b as u64).wrapping_sub(cin.unwrap_or(0) as u64);
                mask_out |= (s >> 32 & 1) << lane;
                s as u32
            }
            "v_add_f32" => fres(fa(0)? + fa(1)?),
            "v_sub_f32" => fres(fa(0)? - fa(1)?),
            "v_subrev_f32" => fres(fa(1)? - fa(0)?),
            "v_mul_f32" => fres(fa(0)? * fa(1)?),
            "v_mul_legacy_f32" => {
                let (a, b) = (fa(0)?, fa(1)?);
                fres(if a == 0.0 || b == 0.0 { 0.0 } else { a * b })
            }
            "v_min_f32" => fres(fmin(fa(0)?, fa(1)?)?),
            "v_max_f32" => fres(fmax(fa(0)?, fa(1)?)?),
            "v_min3_f32" => fres(fmin(fmin(fa(0)?, fa(1)?)?, fa(2)?)?),
            "v_max3_f32" => fres(fmax(fmax(fa(0)?, fa(1)?)?, fa(2)?)?),
            "v_med3_f32" => {
                // With a NaN: min3. Else the max of the two that are not the max3.
                let (a, b, c) = (fa(0)?, fa(1)?, fa(2)?);
                let m3 = fmax(fmax(a, b)?, c)?;
                fres(if a.is_nan() || b.is_nan() || c.is_nan() {
                    fmin(fmin(a, b)?, c)?
                } else if m3 == a {
                    fmax(b, c)?
                } else if m3 == b {
                    fmax(a, c)?
                } else {
                    fmax(a, b)?
                })
            }
            // inferred for the four mad forms: product rounded, then the sum.
            "v_mad_f32" => fres(ftz(fa(0)? * fa(1)?) + fa(2)?),
            "v_fma_f32" => fres(fa(0)?.mul_add(fa(1)?, fa(2)?)),
            // V_FMA_LEGACY_F32 (VOP3 320) and V_FMAC_LEGACY_F32 (VOP2 6): "DX9 rules, 0.0 * x
            // = 0.0", else fused (inferred: the product of a zero is +0.0 before the add).
            "v_fma_legacy_f32" | "v_fmac_legacy_f32" => {
                let (a, b) = (fa(0)?, fa(1)?);
                let c = if name == "v_fma_legacy_f32" { fa(2)? } else { ftz(f32::from_bits(w.v[dst as usize][lane])) };
                fres(if a == 0.0 || b == 0.0 { 0.0 + c } else { a.mul_add(b, c) })
            }
            "v_mac_f32" => fres(ftz(fa(0)? * fa(1)?) + ftz(f32::from_bits(w.v[dst as usize][lane]))),
            "v_fmac_f32" => fres(fa(0)?.mul_add(fa(1)?, ftz(f32::from_bits(w.v[dst as usize][lane])))),
            "v_madmk_f32" => fres(ftz(fa(0)? * lit()) + fa(1)?),
            "v_madak_f32" => fres(ftz(fa(0)? * fa(1)?) + lit()),
            "v_fmamk_f32" => fres(fa(0)?.mul_add(lit(), fa(1)?)),
            "v_fmaak_f32" => fres(fa(0)?.mul_add(fa(1)?, lit())),
            "v_floor_f32" => fres(fa(0)?.floor()),
            "v_ceil_f32" => fres(fa(0)?.ceil()),
            "v_trunc_f32" => fres(fa(0)?.trunc()),
            "v_rndne_f32" => fres(fa(0)?.round_ties_even()),
            "v_fract_f32" => {
                // D = S0 + -floor(S0), as the guide writes it (no clamp below 1 is stated).
                let x = fa(0)?;
                fres(x + -x.floor())
            }
            // V_RCP/RSQ/SQRT/EXP/LOG_F32 (PDF pages 150-151): "1ULP accuracy, denormals are
            // flushed"; V_SIN/COS_F32 (151-152): sin/cos(S0 * 2 * PI), denormals supported. The
            // correctly rounded value stands in; the lane is marked approximate.
            // V_RCP_IFLAG_F32: "D.f = 1.0 / S0.f" (12.x), the integer-divide form of V_RCP_F32.
            "v_rcp_f32" | "v_rcp_iflag_f32" => fres(ftz((1.0 / fa(0)? as f64) as f32)),
            "v_rsq_f32" => fres(ftz((1.0 / (fa(0)? as f64).sqrt()) as f32)),
            "v_sqrt_f32" => fres(ftz((fa(0)? as f64).sqrt() as f32)),
            "v_exp_f32" => fres(ftz((fa(0)? as f64).exp2() as f32)),
            "v_log_f32" => fres(ftz((fa(0)? as f64).log2() as f32)),
            // V_SIN/COS_F32 (12.8): "D.f = sin(S0.f * 2 * PI)", denormals supported (no flush);
            // the VOP3 form's ABS and NEG apply. Taken over the input's fraction, exact in f64
            // (the guide's examples: sin(-MaxFloat) = 0, sin(-0) = -0).
            "v_sin_f32" | "v_cos_f32" => {
                let mut x = f32::from_bits(r(0)?);
                if abs & 1 == 1 {
                    x = x.abs();
                }
                if neg & 1 == 1 {
                    x = -x;
                }
                let f = x as f64;
                let turns = if f.is_finite() { f - f.floor() } else { f64::NAN };
                fres(if name == "v_sin_f32" { if x == 0.0 { x } else { (turns * std::f64::consts::TAU).sin() as f32 } } else { (turns * std::f64::consts::TAU).cos() as f32 })
            }
            // V_CVT_F32_F16: D.f32 = f16_to_f32(S0.f16), exact; denormal results flushed.
            "v_cvt_f32_f16" => ftz(f32::from_bits(f16_to_f32(r(0)? & 0xffff))).to_bits(),
            // V_CVT_F16_F32 (12.8 VOP1 opcode 10): D.f16 = flt32_to_flt16(S0.f), "0.5ULP accuracy
            // ... creates FP16 denormals"; the current rounding mode (V_CVT_PKRTZ's text).
            // inferred: the mode is round to nearest even (the default) and the high half is 0.
            "v_cvt_f16_f32" => f64_to_f16(fa(0)? as f64),
            "v_cvt_pkrtz_f16_f32" => f32_to_f16_rtz(fa(0)?.to_bits()) | f32_to_f16_rtz(fa(1)?.to_bits()) << 16,
            _ => return refuse("not executed yet"),
        };
        out[lane] = v;
    }
    if is_cmp {
        // A v_cmpx writes exec only (VOPC: EXEC[threadId] = ...). inferred: inactive lanes read 0.
        if name.starts_with("v_cmpx_") {
            w.set_mask(EXEC, mask_out);
        } else {
            w.set_mask(sd.unwrap(), mask_out);
        }
        return Ok(());
    }
    if let Some(d) = sdwa {
        // A float to integer convert's result is an integer: its DST_SEL applies.
        // So is a half result's: V_CVT_F16_F32 writes a 16-bit value, DST_SEL places it.
        let int_out = matches!(name, "v_cvt_u32_f32" | "v_cvt_i32_f32" | "v_cvt_f16_f32");
        // A VOP1 has no source 1: its SRC1_SEL is not read.
        if float && (d >> 16 & 7 != 6 || i.enc == Enc::Vop2 && d >> 24 & 7 != 6 || !int_out && d >> 8 & 7 != 6) {
            return refuse("SDWA sub-dword select on a float operation");
        }
    }
    let exec = exec & dpp_write;
    let transcendental = matches!(name, "v_rcp_f32" | "v_rcp_iflag_f32" | "v_rsq_f32" | "v_sqrt_f32" | "v_exp_f32" | "v_log_f32" | "v_sin_f32" | "v_cos_f32");
    let mut tainted = if transcendental { u64::MAX } else { 0 };
    let mut filt = 0u64;
    for &c in &srcs {
        if (256..512).contains(&c) {
            tainted |= w.approx[(c - 256) as usize];
            filt |= w.filtered[(c - 256) as usize];
        }
    }
    if matches!(name, "v_mac_f32" | "v_fmac_f32") {
        tainted |= w.approx[dst as usize];
        filt |= w.filtered[dst as usize];
    }
    w.approx[dst as usize] = (w.approx[dst as usize] & !exec) | (tainted & exec);
    w.filtered[dst as usize] = (w.filtered[dst as usize] & !exec) | (filt & exec);
    for lane in 0..w.lanes as usize {
        if exec >> lane & 1 == 1 {
            w.v[dst as usize][lane] = match sdwa {
                None => out[lane],
                Some(d) => {
                    let (dsel, unused) = (d >> 8 & 7, d >> 11 & 3);
                    let (sh, bits) = match dsel {
                        0..=3 => (8 * dsel, 8),
                        4 => (0, 16),
                        5 => (16, 16),
                        6 => (0, 32),
                        _ => return refuse("SDWA DST_SEL 7"),
                    };
                    if bits == 32 {
                        out[lane]
                    } else {
                        let m = ((1u64 << bits) - 1) as u32;
                        let v = (out[lane] & m) << sh;
                        match unused {
                            0 => v,
                            1 => {
                                // Sign-extend upper, zero lower.
                                let neg = out[lane] >> (bits - 1) & 1 == 1;
                                v | if neg { !((m << sh) | ((1u32 << sh) - 1)) } else { 0 }
                            }
                            2 => (w.v[dst as usize][lane] & !(m << sh)) | v,
                            _ => return refuse("SDWA DST_U 3"),
                        }
                    }
                }
            };
        }
    }
    if matches!(name, "v_add_co_u32" | "v_sub_co_u32" | "v_subrev_co_u32" | "v_add_co_ci_u32" | "v_sub_co_ci_u32" | "v_subrev_co_ci_u32") {
        w.set_mask(sd.unwrap(), mask_out);
    }
    Ok(())
}

fn export(w: &Wave, i: &Inst) -> Export {
    let vs: Vec<usize> = (0..4).map(|k| i.f(39 + 8 * k, 32 + 8 * k) as usize).collect();
    let data = (0..64).map(|l| [w.v[vs[0]][l], w.v[vs[1]][l], w.v[vs[2]][l], w.v[vs[3]][l]]).collect();
    let approx = (0..64).map(|l| [0, 1, 2, 3].map(|k| w.approx[vs[k]] >> l & 1 == 1)).collect();
    let filtered = (0..64).map(|l| [0, 1, 2, 3].map(|k| w.filtered[vs[k]] >> l & 1 == 1)).collect();
    Export { target: i.f(9, 4), en: i.f(3, 0), compr: i.f(10, 10) == 1, exec: w.exec(), data, approx, filtered }
}

#[cfg(test)]
mod tests;
