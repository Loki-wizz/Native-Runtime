//! The lifter: console machine code to HLSL for pixel, vertex and compute programs (straight
//! walk, or lane A's structurer for control flow). Anything not covered is refused with a named
//! reason, never guessed.
//!
//! Registers are `uint` (bit-exact); float operations go through asfloat/asuint.
//! Compiled with `-Gis` (strict IEEE: no contraction of a * b + c) and `-denorm ftz`: fp32 denormals flush, as the compute
//! programs' float-mode words say (census); for graphics stages that is still an assumption.

use crate::isa::{self, Enc, Ext, Inst};
use crate::layout::{self, Binding};
use crate::rootsig::{Param, Range, RootSig};
use crate::store::Program;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fmt::Write as _;

/// Lane G: the mesh stage's pieces of the lifter.
#[path = "ngg/mesh.rs"]
mod mesh;
/// Lane H's compute pieces (shared memory, barriers, console-wave questions).
#[path = "compute.rs"]
mod compute;

pub const PIXEL: u32 = 0;
pub const VERTEX: u32 = 1;
/// The combined vertex-and-primitive stage, lifted as a mesh shader through lane B's `ngg::emit`.
pub const NGG: u32 = 2;
pub const COMPUTE: u32 = 7;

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
    /// The entry's inputs: (name, semantic) — its parameters, or for a pixel program the `In`
    /// struct's members (read as `i.<name>`).
    pub inputs: Vec<(String, String)>,
    /// Every global register-bound declaration (lane C's tables, root constants, root views,
    /// static samplers).
    pub registers: Vec<Reg>,
    /// Table views, read from the view heap by table position at the top of main.
    pub views: Vec<View>,
    /// lane_c_vb slots the program fetches from.
    pub vertex_slots: Vec<u32>,
    /// Some descriptor-heap index is computed (ResourceDescriptorHeap[hdN] /
    /// SamplerDescriptorHeap[hdN]).
    pub heap_by_index: bool,
}

/// A register-bound global: `name : register(<kind><reg>, space<space>)`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Reg {
    pub name: String,
    pub kind: char,
    pub reg: u32,
    pub space: u32,
}

/// A table view: `ty name = ResourceDescriptorHeap[lane_c_start(table) + index]`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct View {
    pub name: String,
    pub ty: String,
    pub table: usize,
    pub index: u32,
}

/// What the lifter knows about a program beyond its code: the game's root signature and the
/// container's packed input signature.
#[derive(Default)]
pub struct Env {
    pub rootsig: Option<RootSig>,
    pub psv_inputs: Option<Vec<crate::sig::Packed>>,
    /// A compute program's thread-group size (container PSV0).
    pub numthreads: Option<[u32; 3]>,
    /// A pixel program's SV_Position read mask (ISG1 element with system value 1: the rw mask
    /// at +25), which decides its position input blocks (lane X, X-589).
    pub pos_read: Option<u8>,
    /// A mesh program's output limits (lane B, `ngg::emit::psv_mesh`): vertices, primitives,
    /// topology.
    pub mesh: Option<[u32; 3]>,
}

impl Env {
    /// From a program's container (DXBC): the root signature in its PRIV chunk (`priv_tag`
    /// from the sites file), the packed input signature and the thread-group size in PSV0.
    pub fn from_container(dxbc: &[u8], priv_tag: u16) -> Env {
        let chunk = |t: &[u8; 4]| crate::container::chunk(dxbc, t);
        Env {
            rootsig: chunk(b"PRIV").and_then(|c| crate::rootsig::decode(c, priv_tag).ok()),
            psv_inputs: chunk(b"PSV0").and_then(|c| crate::sig::psv(c).ok()).map(|p| p.inputs),
            numthreads: chunk(b"PSV0").and_then(crate::sig::psv_numthreads),
            mesh: chunk(b"PSV0").and_then(crate::ngg::emit::psv_mesh),
            pos_read: chunk(b"ISG1").and_then(|c| crate::sig::elements(c).ok()).and_then(|e| e.iter().find(|x| x.system_value == 1).map(|x| x.rw_mask)),
        }
    }
}

/// What a scalar register holds when it is not a number the HLSL computes.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Sym {
    /// The pointer of user table T (a 32-bit address).
    Table(u32),
    /// Dword k of the descriptor named by binding b.
    Desc(usize, u32),
    /// Half h (0 low, 1 high) of the 64-bit address of root descriptor parameter p.
    Root(u32, u32),
    /// The high half of root parameter p's address OR'd with descriptor bits (stride, swizzle):
    /// dword 1 of a buffer descriptor the program builds itself.
    RootW1(u32, u32),
    /// The 32-bit pointer of a directly indexed heap (true: the sampler heap).
    Heap(bool),
    /// A pixel program's {bc_optimize, prim_mask, lds_offset} word (guide 3.12, the first SGPR
    /// after the user data): only ever moved into m0 for v_interp, which the HLSL inputs replace.
    PrimMask,
    /// Half h of the legacy vertex program's vertex-buffer table pointer (s0:s1; D-05, inferred).
    Vb(u32),
    /// Dword k of input slot n's vertex-buffer descriptor, loaded from that table.
    VbDesc(u32, u32),
    /// Step k of the raw-view rewrite of binding b's buffer descriptor (see desc_part): 1 the
    /// stride, 2 max(1, stride), 3 records in bytes, 4 dword 3 with OOB_SELECT cleared, 5 dword 3
    /// with OOB_SELECT 3, 6 dword 1 with stride 0. Only good as a descriptor dword again.
    DescPart(usize, u8),
    /// Dword k of descriptor number n loaded from a heap (HLSL index variable hd{n}).
    HeapDesc(u32, u32, bool),
}

pub const DXC_ARGS: &[&str] = &["-Gis", "-denorm", "ftz", "-HV", "2021", "-O3"];
/// The reference check's arguments on WARP: the same program, with the exact fused multiply-add
/// (WARP does not fuse FMad; the card does, see the prelude's fmaf).
pub const CHECK_ARGS: &[&str] = &["-Gis", "-denorm", "ftz", "-HV", "2021", "-O3", "-DEXACT_FMA"];

struct Ctx {
    body: String,
    written_v: BTreeSet<u32>,
    written_s: BTreeSet<u32>,
    outs: Vec<(String, String)>, // (declaration, assignment target)
    max_v: u32,
    max_s: u32,
    /// Scalar pairs holding a copy of exec (saved around whole-quad mode).
    exec_saves: BTreeSet<u32>,
    sym: HashMap<u32, Sym>,
    bindings: Vec<Binding>,
    /// The root signature's descriptor tables in parameter order: (space, ranges).
    tables: Vec<(u32, Vec<(Range, u32)>)>,
    /// Resource declarations, in order of first use (text) and the HLSL names used.
    decls: Vec<String>,
    /// Constant-buffer tables in parameter order (index into `tables`), for lane C's
    /// per-table host starts at b0 space900.
    cb_tables: Vec<usize>,
    /// Table views declared at the top of main, from the view heap by table position.
    views: Vec<String>,
    view_list: Vec<View>,
    /// Vertex-buffer slots fetched.
    vslots: BTreeSet<u32>,
    /// Pixel inputs: attribute -> (read interpolated, read flat).
    attrs: std::collections::BTreeMap<u32, (bool, bool)>,
    /// A v_interp_p1 waiting for its p2: destination -> (attribute, channel).
    p1: HashMap<u32, (u32, u32)>,
    /// The scalar condition code has been written (it is the HLSL variable `scc`).
    scc: bool,
    /// Scalar registers holding a known constant (set by s_mov_b32 outside any branch).
    konst: HashMap<u32, u32>,
    /// Open forward branches: the offsets where their `if` blocks close, innermost last.
    cond: Vec<u32>,
    /// The root signature's parameters (root descriptors are named by index).
    params: Vec<Param>,
    /// Statements for the top of main, before the body (values that depend only on bindings).
    pre: String,
    /// Heap descriptors loaded so far (names hd0, hd1, ...).
    nheap: u32,
    /// The program reads lane C's game-slot to host-slot table.
    slot_remap: bool,
    /// Vertex parameter exports written (attribute numbers).
    vparams: BTreeSet<u32>,
    /// The program exchanges values between threads through groupshared lane_x (DPP, permlane).
    exchange: bool,
    /// The root signature's static samplers.
    statics: Vec<crate::rootsig::Sampler>,
    /// Threads in a compute group (0 for other stages): lane exchange needs whole rows.
    group: u32,
    /// The compute program's wave size (32 or 64; 0 unknown).
    wave: u32,
    /// VCC holds a lane mask from a vector compare: each thread's own bit is the HLSL bool vcc_l.
    vcc: bool,
    /// The program reads lane C's per-draw constants (b1 space900).
    draw: bool,
    /// SCC was last set by an op on a descriptor part: its value is not known.
    scc_junk: bool,
    /// Pixel: v2 may hold the fixed-point position (see the pixel setup); word_ok lets the
    /// current source read it, pos_used records that one did.
    fixed: Option<u32>,
    /// Vertex: v3 is SV_InstanceID.
    iid: bool,
    /// Pixel: f16 interpolation rebuilt from SV_Barycentrics (bary_) and the attributes'
    /// per-vertex values.
    bary: bool,
    word_ok: bool,
    pos_used: bool,
    /// Tree mode (lane A's structurer): nesting depth of the current code, lane-mask registers
    /// held as this thread's bit (`m{r}`), and the structurer's lane-scc instructions.
    tree: bool,
    /// Tree mode: enclosing lane-divergent constructs (lane or wave ifs, blocks and loops left
    /// by a break under one): implicit derivatives are refused inside them.
    lane_depth: u32,
    /// The program reads lane C's view facts (t1 space900).
    facts: bool,
    depth: u32,
    masks: BTreeSet<u32>,
    lane_scc: BTreeSet<usize>,
    /// VGPRs whose value is the same in every thread (G2b: readfirstlane of one is a copy).
    uni: BTreeSet<u32>,
    /// Tree mode: every wave test proven to take its "some thread" side (no wave operation).
    never_skip: bool,
    /// The structurer's vote points (instruction, register), wave scc reads and their writers.
    votes: BTreeSet<(usize, u32)>,
    wave_scc: BTreeSet<usize>,
    wave_any_at: BTreeSet<usize>,
    w64: bool,
    cur: usize,
    /// The current instruction's byte offset, for refusals.
    off: u32,
    /// Vector registers with only their low half defined (v_fma_mixlo_f16 into a fresh
    /// register): reading them whole is refused until the high half is written.
    half: BTreeSet<u32>,
    /// Every refusal of the straight walk so far, in program order (it keeps going after one).
    errs: Vec<String>,
    /// Registers (structure::regs numbering) written by a refused instruction: a later refusal
    /// that reads one is its consequence, not a reason of its own.
    dead: BTreeSet<u32>,
    /// The source being read is an f16 (its low half only).
    low_ok: bool,
    /// NGG (lane B's skeleton): what the program exported and asked for.
    ngg: Option<crate::ngg::emit::State>,
    /// Lane G: the mesh stage's group-level state (`ngg::group`).
    gl: crate::ngg::group::Lift,
    /// The program's stage slot.
    stage: u32,
    /// Tree mode: instructions whose lane-test copies t{at}_{reg} have been taken.
    snapped: BTreeSet<usize>,
    /// Lane H's state (compute.rs).
    h: compute::State,
}

/// A scalar register is about to take a number: it stops being a symbol or a known constant.
/// Inside a branch a symbol would then hold on one path only, so that is refused.
fn clobber(c: &mut Ctx, r: u32) -> Result<(), String> {
    if !c.cond.is_empty() && c.sym.contains_key(&r) {
        return refuse(format!("s{r} ({:?}) overwritten inside a branch", c.sym[&r]));
    }
    c.sym.remove(&r);
    c.konst.remove(&r);
    c.masks.remove(&r);
    // Lane H: in wave32 compute r is not the high half of a mask in r - 1.
    if r > 0 && c.wave != 32 {
        c.masks.remove(&(r - 1));
    }
    Ok(())
}

/// A scalar register becomes a symbol (outside branches only).
fn set_sym(c: &mut Ctx, r: u32, x: Sym) -> Result<(), String> {
    if !c.cond.is_empty() {
        return refuse("a descriptor set up inside a branch");
    }
    c.sym.insert(r, x);
    c.written_s.remove(&r);
    c.konst.remove(&r);
    // A lane mask held in this register (or the pair it starts) is gone (lane G).
    c.masks.remove(&r);
    if r > 0 {
        c.masks.remove(&(r - 1));
    }
    Ok(())
}

/// The value of a scalar source when it is a constant: inline, literal, or a register set to one.
fn konst_of(c: &Ctx, code: u32, lit: Option<u32>) -> Option<u32> {
    match code {
        0..=105 => c.konst.get(&code).copied(),
        128..=192 => Some(code - 128),
        193..=208 => Some((-((code - 192) as i32)) as u32),
        240..=248 => Some(INLINE_F[(code - 240) as usize]),
        255 => lit,
        _ => None,
    }
}

/// One step of the raw-view rewrite of a buffer descriptor (Sym::DescPart), or None.
fn desc_part(c: &Ctx, name: &str, s0: u32, s1: u32, lit: Option<u32>) -> Option<Sym> {
    // Lane H: a view-heap descriptor's words take the same steps, under a binding number past any
    // real binding (compute::HEAP_PART + h); only its word 0 is read as a view (heap_raw).
    let g = |r: u32| if r <= 105 { c.sym.get(&r).copied().map(|x| if let Sym::HeapDesc(h, k, false) = x { Sym::Desc(compute::HEAP_PART + h as usize, k) } else { x }) } else { None };
    let k = |r: u32| if r <= 105 && c.sym.contains_key(&r) { None } else { konst_of(c, r, lit) };
    let either = |f: &dyn Fn(Option<Sym>, Option<u32>) -> Option<Sym>| f(g(s0), k(s1)).or_else(|| f(g(s1), k(s0)));
    match name {
        "s_bfe_u32" => match (g(s0), k(s1)) {
            (Some(Sym::Desc(b, 1)), Some(0xe0010)) => Some(Sym::DescPart(b, 1)),
            _ => None,
        },
        "s_max_u32" => either(&|x, y| match (x, y) {
            (Some(Sym::DescPart(b, 1)), Some(1)) => Some(Sym::DescPart(b, 2)),
            _ => None,
        }),
        "s_mul_i32" => match (g(s0), g(s1)) {
            (Some(Sym::Desc(b, 2)), Some(Sym::DescPart(e, 2))) | (Some(Sym::DescPart(e, 2)), Some(Sym::Desc(b, 2))) if b == e => Some(Sym::DescPart(b, 3)),
            _ => None,
        },
        "s_and_b32" => either(&|x, y| match (x, y) {
            (Some(Sym::Desc(b, 3)), Some(0xcfffffff)) => Some(Sym::DescPart(b, 4)),
            (Some(Sym::Desc(b, 1)), Some(0xc000ffff)) => Some(Sym::DescPart(b, 6)),
            _ => None,
        }),
        "s_or_b32" => either(&|x, y| match (x, y) {
            (Some(Sym::DescPart(b, 4)), Some(0x30000000)) => Some(Sym::DescPart(b, 5)),
            _ => None,
        }),
        _ => None,
    }
}

/// Lane C's space for the remainder table, the per-table starts and the per-draw constants.
const LANE_C_SPACE: u32 = 900;

fn refuse<T>(why: impl Into<String>) -> Result<T, String> {
    Err(why.into())
}

const INLINE_F: [u32; 9] = [0x3f00_0000, 0xbf00_0000, 0x3f80_0000, 0xbf80_0000, 0x4000_0000, 0xc000_0000, 0x4080_0000, 0xc080_0000, 0x3e22_f983];

impl Ctx {
    /// Record a refused instruction and carry on: its results are unknown from here.
    fn refused(&mut self, i: &Inst, e: String) {
        let (r, w) = crate::structure::regs::regs(i);
        if !r.iter().any(|x| self.dead.contains(x)) && !self.errs.contains(&e) {
            self.errs.push(e);
        }
        self.dead.extend(w);
    }
    /// A refusal the walk cannot go past, after the ones recorded before it.
    fn stop<T>(&self, why: impl Into<String>) -> Result<T, String> {
        let mut v = self.errs.clone();
        v.push(why.into());
        Err(v.join(ALSO))
    }
    /// A 32-bit source operand as an HLSL `uint` expression.
    fn src(&mut self, code: u32, lit: Option<u32>) -> Result<String, String> {
        Ok(match code {
            0..=105 => {
                if self.exec_saves.contains(&code) || code > 0 && self.exec_saves.contains(&(code - 1)) {
                    return refuse("a copy of exec used as data");
                }
                if let Some(x) = self.sym.get(&code) {
                    return refuse(format!("s{code} holds {x:?}, used as a number"));
                }
                if self.masks.contains(&code) || code > 0 && self.wave != 32 && self.masks.contains(&(code - 1)) {
                    // Lane H: the console wave's mask, asked of the group.
                    return compute::mask_value(self, code);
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
                if self.half.contains(&v) && !self.low_ok {
                    return refuse(format!("reads v{v} with only its low half written"));
                }
                if self.fixed == Some(v) && !self.written_v.contains(&v) {
                    if !self.word_ok {
                        return refuse(format!("reads input v{v} (the fixed-point position, inferred) other than as a 16-bit half (at {:#x})", self.off));
                    }
                    self.pos_used = true;
                    return Ok("pos_fixed_".to_string());
                }
                if !self.written_v.contains(&v) {
                    return refuse(format!("reads input register v{v}"));
                }
                format!("v{v}")
            }
            // SCC as a source (VOP3 / SOP code 253): 0 or 1, when it is known data.
            253 if self.scc && !self.scc_junk => "scc".to_string(),
            106 | 107 => return refuse("vcc as an operand"),
            124 if self.ngg.is_some() && self.written_s.contains(&124) => "s124".to_string(),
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
        1 => format!("(({e}) * 2.0f)"),
        2 => format!("(({e}) * 4.0f)"),
        3 => format!("(({e}) * 0.5f)"),
        _ => e,
    };
    let e = if clamp { format!("saturate({e})") } else { e };
    format!("asuint({e})")
}

fn valu(c: &mut Ctx, i: &Inst) -> Result<(), String> {
    let name = i.name().unwrap();
    if compute::carry(c, i)? {
        return Ok(());
    }
    // SDWA (VOP1/VOP2): the extension dword selects a byte or word of each source (zero or sign
    // extended) and where the result goes (RDNA 2 guide, SDWA fields).
    let sdwa = i.ext == Ext::Sdwa && matches!(i.enc, Enc::Vop1 | Enc::Vop2);
    let dpp = i.ext == Ext::Dpp16 && matches!(i.enc, Enc::Vop1 | Enc::Vop2);
    if c.ngg.is_some() && mesh::valu(c, i)? {
        return Ok(());
    }
    if i.ext != Ext::None && !sdwa && !dpp {
        return refuse(format!("{name} with {:?}", i.ext));
    }
    if sdwa && matches!(name, "v_mac_f32" | "v_fmac_f32") {
        return refuse(format!("{name} with Sdwa"));
    }
    // V_LSHRREV_B64 / V_LSHLREV_B64 (RDNA 2 guide 12.12): D.u64 = S1.u64 >> (or <<) S0.u[5:0];
    // VOP3 only, no modifiers. A 64-bit source is a register pair or an inline integer (sign
    // extended); a literal is refused.
    // V_PERMLANE16_B32 / V_PERMLANEX16_B32 (RDNA 2 guide 12.12): lanesel = {S2, S1}; lane i of a
    // row takes S0 from lane lanesel[4i+3:4i] of the same row (X16: of the other row of the
    // pair). OP_SEL[0]/[1] are FI and BOUND_CTRL, which change nothing when all lanes are present.
    if matches!(name, "v_permlane16_b32" | "v_permlanex16_b32") && i.enc == Enc::Vop3 {
        if i.f(14, 13) != 0 || i.f(10, 8) != 0 || i.f(63, 59) != 0 || i.f(15, 15) != 0 {
            return refuse(format!("{name} with modifiers"));
        }
        let (dst, s0, s1, s2) = (i.f(7, 0), i.f(40, 32), i.f(49, 41), i.f(58, 50));
        if s0 < 256 {
            return refuse(format!("{name} with a scalar first source"));
        }
        let (v, a, b) = (c.src(s0, None)?, c.src(s1, i.lit)?, c.src(s2, i.lit)?);
        let x16 = name == "v_permlanex16_b32";
        exchange(c, name, &v, if x16 { 32 } else { 16 })?;
        let sel = format!("((((gi & 15u) < 8u) ? {a} : {b}) >> ((gi & 7u) * 4u) & 15u)");
        let base = if x16 { "((gi & ~31u) | (~gi & 16u))" } else { "(gi & ~15u)" };
        let d = c.vdst(dst);
        writeln!(c.body, "    {d} = lane_x[{base} | {sel}];").unwrap();
        return Ok(());
    }
    if name.starts_with("v_cmp") && i.enc == Enc::Vop3 {
        return vopc(c, i);
    }
    // V_ADD_CO_CI_U32 / V_SUB_CO_CI_U32 / V_SUBREV_CO_CI_U32 and V_ADD_CO_U32 / V_SUB_CO_U32 /
    // V_SUBREV_CO_U32 (guide 12.7 VOP2 page 133, 12.12): the carry-in is this thread's bit of VCC
    // (VOP2) or of the SGPR pair at S2 (VOP3b); the carry-out is this thread's bit of VCC or of
    // SDST [14:8] (VOP3b, guide 6.1 page 40 and table 84).
    if matches!(name, "v_add_co_ci_u32" | "v_sub_co_ci_u32" | "v_subrev_co_ci_u32" | "v_add_co_u32" | "v_sub_co_u32" | "v_subrev_co_u32") && i.ext == Ext::None && c.tree {
        let ci = name.contains("_ci_");
        let (dst, s0, s1, cin, cout) = match i.enc {
            Enc::Vop2 => (i.f(24, 17), i.f(8, 0), 256 + i.f(16, 9), 106, 106),
            Enc::Vop3 => {
                if i.f(15, 15) != 0 || i.f(63, 59) != 0 {
                    return refuse(format!("{name} with clamp or modifiers"));
                }
                (i.f(7, 0), i.f(40, 32), i.f(49, 41), i.f(58, 50), i.f(14, 8))
            }
            _ => return refuse(format!("{name} in {:?}", i.enc)),
        };
        let (a, b) = (c.src(s0, i.lit)?, c.src(s1, i.lit)?);
        let k = if ci { format!("({} ? 1u : 0u)", mask_src(c, cin, i.lit)?) } else { "0u".to_string() };
        let (x, y) = if name.starts_with("v_subrev") { (b, a) } else { (a, b) };
        let (val, carry) = if name.starts_with("v_add") {
            (format!("({x} + {y} + {k})"), format!("((uint64_t){x} + (uint64_t){y} + (uint64_t){k} >= 0x100000000ull)"))
        } else {
            (format!("({x} - {y} - {k})"), format!("((uint64_t){y} + (uint64_t){k} > (uint64_t){x})"))
        };
        writeln!(c.body, "    {{ bool co_ = {carry};").unwrap();
        let d = c.vdst(dst);
        writeln!(c.body, "    {d} = {val};").unwrap();
        match cout {
            125 => {}
            106 => {
                use_vcc(c);
                writeln!(c.body, "    vcc_l = co_;").unwrap();
            }
            r => {
                set_mask(c, r)?;
                writeln!(c.body, "    m{r} = co_;").unwrap();
            }
        }
        writeln!(c.body, "    }}").unwrap();
        return Ok(());
    }
    if matches!(name, "v_interp_p1ll_f16" | "v_interp_p2_f16" | "v_interp_p1lv_f16") {
        return interp_f16(c, i);
    }
    // V_READFIRSTLANE_B32 (guide 12.8 VOP1): the SGPR takes S0 of the first lane set in exec.
    // Wave32 compute in groups of whole waves: the 32-lane PC wave's first active lane
    // (inferred, as for wave tests). ponytail: assumes 32-lane PC waves in flat order (RTX 3080).
    if name == "v_readfirstlane_b32" && i.enc == Enc::Vop1 && i.ext == Ext::None && !(i.f(8, 0) >= 256 && c.uni.contains(&(i.f(8, 0) - 256))) {
        if !(c.wave == 32 && c.group % 32 == 0 && c.group > 0) {
            return refuse("v_readfirstlane_b32 outside wave32 compute");
        }
        let (d, s0) = (i.f(24, 17), i.f(8, 0));
        if d > 105 {
            return refuse(format!("v_readfirstlane_b32 into s{d}"));
        }
        let v = c.src(s0, i.lit)?;
        clobber(c, d)?;
        c.written_s.insert(d);
        c.max_s = c.max_s.max(d);
        writeln!(c.body, "    s{d} = WaveReadLaneFirst({v});").unwrap();
        return Ok(());
    }
    // V_CNDMASK_B32 (RDNA 2 guide 12.7): D = VCC ? S1 : S0; in VOP3 the mask is S2 (here only
    // VCC, held as the thread's own bit vcc_l).
    // Its VOP3 abs and neg on S0/S1 (guide 12.7, PDF page 139: float modifiers are valid when the
    // sources are 32-bit floats, to negate or take the absolute value): the sign bit cleared, then
    // flipped. Opsel, clamp, omod and modifiers on the mask are refused.
    if name == "v_cndmask_b32" && i.ext == Ext::None {
        let (dst, s0, s1, mask, abs, neg) = match i.enc {
            Enc::Vop2 => (i.f(24, 17), i.f(8, 0), 256 + i.f(16, 9), 106, 0, 0),
            _ => {
                if i.f(15, 11) != 0 || i.f(60, 59) != 0 || i.f(10, 10) != 0 || i.f(63, 63) != 0 {
                    return refuse("v_cndmask_b32 with opsel, clamp, omod or a mask modifier");
                }
                (i.f(7, 0), i.f(40, 32), i.f(49, 41), i.f(58, 50), i.f(9, 8), i.f(62, 61))
            }
        };
        let m = if mask == 106 && c.vcc {
            "vcc_l".to_string()
        } else if c.masks.contains(&mask) {
            // Lane H: in the straight walk too (exec is the whole group there, so a mask register is
            // this thread's bit as in tree mode).
            format!("m{mask}")
        } else if mask < 106 {
            // Lane H: a number as the mask, this thread's bit of it.
            compute::data_mask(c, mask)?
        } else {
            return refuse(format!("v_cndmask_b32 with mask s{mask} (only VCC from a compare is lifted)"));
        };
        let sign = |x: String, k: u32| {
            let x = if abs >> k & 1 == 1 { format!("({x} & 0x7fffffffu)") } else { x };
            if neg >> k & 1 == 1 { format!("({x} ^ 0x80000000u)") } else { x }
        };
        let (a, b) = (sign(c.src(s0, i.lit)?, 0), sign(c.src(s1, i.lit)?, 1));
        let d = c.vdst(dst);
        writeln!(c.body, "    {d} = {m} ? {b} : {a};").unwrap();
        return Ok(());
    }
    // V_SWAP_B32 (RDNA 2 guide 12.8): tmp = D; D = S0; S0 = tmp (S0 a VGPR).
    if name == "v_swap_b32" && i.enc == Enc::Vop1 && i.ext == Ext::None {
        let (dst, s0) = (i.f(24, 17), i.f(8, 0));
        if s0 < 256 {
            return refuse("v_swap_b32 with a scalar source");
        }
        let (a, b) = (c.src(256 + dst, None)?, c.src(s0, None)?);
        let (d0, d1) = (c.vdst(dst), c.vdst(s0 - 256));
        writeln!(c.body, "    {{ uint t_ = {a}; {d0} = {b}; {d1} = t_; }}").unwrap();
        return Ok(());
    }
    if name == "v_readfirstlane_b32" {
        return readfirstlane(c, i, None);
    }
    // V_MBCNT_LO/HI_U32_B32 (guide 12.12): D = S1 + the bits of mask S0 below this lane, in
    // lanes 0-31 (lo) or 32-63 (hi). All ones: the lane's own index, which in compute is the flat
    // index mod the wave size (inferred, as for exchange). Exec: the active threads before this
    // one, WavePrefixCountBits, where the PC wave is the console's (wave32 compute in whole waves).
    if matches!(name, "v_mbcnt_lo_u32_b32" | "v_mbcnt_hi_u32_b32") && i.enc == Enc::Vop3 {
        if i.f(15, 8) != 0 || i.f(63, 59) != 0 {
            return refuse(format!("{name} with modifiers"));
        }
        let (d, s0, s1) = (i.f(7, 0), i.f(40, 32), i.f(49, 41));
        let hi = name.contains("_hi_");
        let x = c.src(s1, i.lit)?;
        let ones = s0 == 193 || s0 == 255 && i.lit == Some(u32::MAX);
        let e = if ones && c.wave != 0 && c.group != 0 {
            let lane = format!("(gi & {}u)", c.wave - 1);
            if hi { format!("({x} + ({lane} > 32u ? {lane} - 32u : 0u))") } else { format!("({x} + min({lane}, 32u))") }
        } else if s0 == 126 && !hi && c.wave == 32 && c.group % 32 == 0 && c.group > 0 && !c.tree {
            // Straight code only: in tree mode threads the console runs together can sit in
            // different copies, which the structurer does not model for this read.
            format!("({x} + WavePrefixCountBits(true))")
        } else if s0 == 127 && hi && c.wave == 32 && c.group % 32 == 0 && c.group > 0 && !c.tree {
            // Exec's high half in wave32 is 0.
            x
        } else {
            return refuse(format!("{name} of operand {s0} (lane masks other than exec and all ones, or outside compute)"));
        };
        let d = c.vdst(d);
        writeln!(c.body, "    {d} = {e};").unwrap();
        return Ok(());
    }
    // V_READLANE_B32 (RDNA 2 guide 12.12): an SGPR takes S0 of lane S1 mod the wave size,
    // whatever exec holds. Through the lane exchange: the wave's first thread is gi rounded down
    // to the wave size.
    if name == "v_readlane_b32" && i.enc == Enc::Vop3 {
        if i.f(15, 8) != 0 || i.f(63, 59) != 0 {
            return refuse(format!("{name} with modifiers"));
        }
        let (d, s0, s1) = (i.f(7, 0), i.f(40, 32), i.f(49, 41));
        if s0 < 256 || d > 105 {
            return refuse(format!("{name} from a non-VGPR or into a special register"));
        }
        if c.wave == 0 || c.group % c.wave != 0 {
            return refuse(format!("{name}: wave size unknown or the group is not whole waves"));
        }
        let (v, l) = (c.src(s0, None)?, c.src(s1, i.lit)?);
        let wv = c.wave;
        exchange(c, name, &v, wv)?;
        clobber(c, d)?;
        c.written_s.insert(d);
        c.max_s = c.max_s.max(d);
        writeln!(c.body, "    s{d} = lane_x[(gi & ~{}u) | ({l} & {}u)];", wv - 1, wv - 1).unwrap();
        return Ok(());
    }
    if matches!(name, "v_lshrrev_b64" | "v_lshlrev_b64") && i.enc == Enc::Vop3 {
        if i.f(15, 8) != 0 || i.f(63, 59) != 0 {
            return refuse(format!("{name} with modifiers or opsel"));
        }
        let (dst, s0, s1) = (i.f(7, 0), i.f(40, 32), i.f(49, 41));
        let sh = c.src(s0, i.lit)?;
        let (lo, hi) = match s1 {
            0..=105 | 256..=511 => (c.src(s1, None)?, c.src(s1 + 1, None)?),
            128..=192 => (format!("{}u", s1 - 128), "0u".to_string()),
            193..=208 => (format!("{}u", (-((s1 - 192) as i32)) as u32), "0xffffffffu".to_string()),
            // Lane H: a literal below 2^31 (zero and sign extension agree, guide 6.2.1, as s_mov_b64).
            255 if i.lit.is_some_and(|l| l < 0x8000_0000) => (format!("0x{:08x}u", i.lit.unwrap()), "0u".to_string()),
            _ => return refuse(format!("{name} with 64-bit source {s1}")),
        };
        let op = if name == "v_lshrrev_b64" { ">>" } else { "<<" };
        let (d0, d1) = (c.vdst(dst), c.vdst(dst + 1));
        writeln!(c.body, "    {{ uint64_t x_ = (((uint64_t){hi}) << 32 | (uint64_t){lo}) {op} ({sh} & 63u); {d0} = (uint)x_; {d1} = (uint)(x_ >> 32); }}").unwrap();
        return Ok(());
    }
    // Operands as (dst vgpr, [src codes], abs, neg, omod, clamp).
    let (dst, srcs, abs, neg, omod, clamp): (u32, Vec<u32>, u32, u32, u32, bool) = match i.enc {
        // DPP16 fields (RDNA 2 guide 13.3.9 Table 90): src0 39:32, ctrl 48:40, FI 50, BC 51,
        // src0 neg/abs 52/53, src1 neg/abs 54/55, bank mask 59:56, row mask 63:60.
        _ if dpp => {
            let mut v = vec![256 + i.f(39, 32)];
            if i.enc == Enc::Vop2 {
                v.push(256 + i.f(16, 9));
            }
            (i.f(24, 17), v, i.f(53, 53) | i.f(55, 55) << 1, i.f(52, 52) | i.f(54, 54) << 1, 0, false)
        }
        _ if sdwa => {
            let s0 = if i.f(55, 55) == 1 { i.f(39, 32) } else { 256 + i.f(39, 32) };
            let mut v = vec![s0];
            if i.enc == Enc::Vop2 {
                v.push(if i.f(63, 63) == 1 { i.f(16, 9) } else { 256 + i.f(16, 9) });
            }
            (i.f(24, 17), v, i.f(53, 53) | i.f(61, 61) << 1, i.f(52, 52) | i.f(60, 60) << 1, i.f(47, 46), i.f(45, 45) == 1)
        }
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
    let float_ops = ["v_add_f32", "v_sub_f32", "v_subrev_f32", "v_mul_f32", "v_mac_f32", "v_mad_f32", "v_madmk_f32", "v_madak_f32", "v_min_f32", "v_max_f32", "v_mul_legacy_f32", "v_floor_f32", "v_ceil_f32", "v_trunc_f32", "v_fract_f32", "v_rndne_f32", "v_fma_f32", "v_fmac_f32", "v_fmamk_f32", "v_fmaak_f32", "v_min3_f32", "v_max3_f32", "v_log_f32", "v_exp_f32", "v_rcp_f32", "v_rsq_f32", "v_sqrt_f32", "v_sin_f32", "v_cos_f32"];
    let is_float = float_ops.contains(&name);
    let is_float = is_float || compute::FLOAT_OPS.contains(&name);
    // Lane H: integer-to-float converts take output modifiers on their float result (guide 6.2.2).
    let out_mods = matches!(name, "v_cvt_f32_u32" | "v_cvt_f32_i32") && abs == 0 && neg == 0;
    if !is_float && !out_mods && (abs != 0 || neg != 0 || omod != 0 || clamp) {
        return refuse(format!("{name} with input or output modifiers"));
    }
    let mut s = Vec::new();
    let nsrc = match (i.enc, name) {
        (_, "v_mov_b32" | "v_bfrev_b32" | "v_not_b32" | "v_floor_f32" | "v_ceil_f32" | "v_trunc_f32" | "v_fract_f32" | "v_rndne_f32" | "v_cvt_f32_u32" | "v_cvt_f32_i32" | "v_cvt_i32_f32" | "v_cvt_u32_f32" | "v_log_f32" | "v_exp_f32" | "v_rcp_f32" | "v_rsq_f32" | "v_sqrt_f32" | "v_sin_f32" | "v_cos_f32" | "v_cvt_f32_ubyte0" | "v_cvt_f32_ubyte1" | "v_cvt_f32_ubyte2" | "v_cvt_f32_ubyte3" | "v_cvt_f32_f16" | "v_cvt_f16_f32") => 1,
        (_, "v_mad_f32" | "v_fma_f32" | "v_lshl_add_u32" | "v_lshl_or_b32" | "v_and_or_b32" | "v_or3_b32" | "v_xor3_b32" | "v_bfe_u32" | "v_bfe_i32" | "v_bfi_b32" | "v_min3_f32" | "v_max3_f32" | "v_mad_u32_u16" | "v_add3_u32" | "v_mad_u32_u24" | "v_add_lshl_u32") => 3,
        (_, "v_mac_f32" | "v_fmac_f32") => 2,
        _ => compute::nsrc(name),
    };
    // A VOP1 has one source whatever the name; unknown names are refused below.
    for k in 0..nsrc.min(srcs.len()) {
        let code = srcs[k];
        // A 16-bit half: an SDWA word select, a shift right by 16, an AND with 0xffff, or a
        // 16-bit field at 0 or 16.
        let other = |j: usize| srcs.get(j).copied();
        let lit16 = |code: Option<u32>| code == Some(255) && i.lit == Some(0xffff);
        c.word_ok = sdwa && k < 2 && matches!(if k == 0 { i.f(50, 48) } else { i.f(58, 56) }, 4 | 5)
            || !sdwa && !dpp && match name {
                "v_lshrrev_b32" => k == 1 && other(0) == Some(128 + 16),
                "v_and_b32" => lit16(other(1 - k.min(1))),
                "v_bfe_u32" => k == 0 && matches!(other(1), Some(128) | Some(144)) && other(2) == Some(144),
                _ => false,
            };
        // An f16 source reads only the low half (a register with only that half written is fine).
        c.low_ok = name == "v_cvt_f32_f16" && !(i.enc == Enc::Vop3 && i.w[0] >> 11 & 1 == 1);
        let r = c.src(code, i.lit);
        c.word_ok = false;
        c.low_ok = false;
        s.push(r?);
    }
    if s.len() < nsrc {
        return refuse(format!("{name} not lifted yet"));
    }
    // DPP16: src0 comes from another lane of the row (Table 91, DPP_CTRL). Out of the row (row
    // shifts), BOUND_CTRL 1 reads 0 and 0 leaves the destination unwritten.
    let mut dpp_keep: Option<String> = None;
    if dpp {
        if matches!(name, "v_mac_f32" | "v_fmac_f32") {
            return refuse(format!("{name} with Dpp16"));
        }
        if i.f(63, 60) != 0xf || i.f(59, 56) != 0xf {
            return refuse(format!("{name}: DPP row or bank mask"));
        }
        let (ctrl, bc) = (i.f(48, 40), i.f(51, 51) == 1);
        let k = ctrl & 15;
        let (from, valid) = match ctrl {
            0x000..=0x0ff => (format!("((gi & ~3u) | ({ctrl}u >> ((gi & 3u) * 2u) & 3u))"), None),
            0x101..=0x10f => (format!("(gi + {k}u)"), Some(format!("((gi & 15u) < {}u)", 16 - k))),
            0x111..=0x11f => (format!("(gi - {k}u)"), Some(format!("((gi & 15u) >= {k}u)"))),
            0x121..=0x12f => (format!("(((gi & 15u) >= {k}u) ? gi - {k}u : gi + {}u)", 16 - k), None),
            0x140 => ("((gi & ~15u) | (15u - (gi & 15u)))".to_string(), None),
            0x141 => ("((gi & ~7u) | (7u - (gi & 7u)))".to_string(), None),
            _ => return refuse(format!("{name}: DPP control {ctrl:#x}")),
        };
        let v0 = s[0].clone();
        // A pixel program's quad_perm: the 2x2 pixel quad (lanes 0 top-left, 1 top-right,
        // 2 bottom-left, 3 bottom-right on both machines) read with the PC's quad reads, exact.
        // Every lane of the quad must be live: straight code only.
        if c.stage == PIXEL && ctrl <= 0xff && c.cond.is_empty() && c.depth == 0 && c.lane_depth == 0 {
            let sel: Vec<u32> = (0..4).map(|j| ctrl >> (2 * j) & 3).collect();
            if sel.iter().all(|&x| x == sel[0]) {
                writeln!(c.body, "    {{ uint dpp_ = QuadReadLaneAt({v0}, {}u);", sel[0]).unwrap();
            } else {
                writeln!(c.body, "    {{ uint q_[4] = {{ QuadReadLaneAt({v0}, 0u), QuadReadLaneAt({v0}, 1u), QuadReadLaneAt({v0}, 2u), QuadReadLaneAt({v0}, 3u) }}; uint dpp_ = q_[{ctrl}u >> ((WaveGetLaneIndex() & 3u) * 2u) & 3u];").unwrap();
            }
            s[0] = "dpp_".to_string();
        } else {
        exchange(c, name, &v0, 16)?;
        let fetch = match &valid {
            Some(ok) => format!("({ok} ? lane_x[{from}] : 0u)"),
            None => format!("lane_x[{from}]"),
        };
        writeln!(c.body, "    {{ uint dpp_ = {fetch};").unwrap();
        s[0] = "dpp_".to_string();
        if let (Some(ok), false) = (valid, bc) {
            if !c.written_v.contains(&dst) {
                return refuse(format!("{name}: DPP leaves v{dst} unwritten out of the row, and it has no value"));
            }
            dpp_keep = Some(ok);
        }
        }
    }
    if sdwa {
        for k in 0..s.len() {
            let (sel, sext) = if k == 0 { (i.f(50, 48), i.f(51, 51)) } else { (i.f(58, 56), i.f(59, 59)) };
            s[k] = sdwa_sel(&s[k], sel, sext == 1)?;
        }
    }
    let a = |k: usize| fmod(&s[k], abs >> k & 1 == 1, neg >> k & 1 == 1);
    let lit = || format!("asfloat(0x{:08x}u)", i.lit.unwrap_or(0));
    // Semantics: RDNA 2 guide, 12.7 VOP2, 12.8 VOP1, 12.9 VOP3 (pseudocode read 2026-11-27).
    // v_mad/mac/madmk/madak_f32 are not in the RDNA 2 guide's tables: unverified here.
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
        "v_lshl_add_u32" => format!("(({} << ({} & 31u)) + {})", s[0], s[1], s[2]),
        // Guide 12.12 VOP3: V_LSHL_OR_B32, V_AND_OR_B32, V_OR3_B32.
        "v_lshl_or_b32" => format!("(({} << ({} & 31u)) | {})", s[0], s[1], s[2]),
        "v_and_or_b32" => format!("(({} & {}) | {})", s[0], s[1], s[2]),
        "v_or3_b32" => format!("({} | {} | {})", s[0], s[1], s[2]),
        // V_XOR3_B32 (guide 12.12 VOP3, opcode 376): bitwise XOR of three inputs.
        "v_xor3_b32" => format!("({} ^ {} ^ {})", s[0], s[1], s[2]),
        // Guide 12.12 VOP3 V_BFE_U32 / V_BFE_I32: the field at S1[4:0], S2[4:0] bits wide (0
        // gives 0). The guide's V_BFE_I32 line shows no sign extension; S_BFE_I32's does, and
        // the signed form is the compiler's signed extract: sign extended (inferred).
        "v_bfe_u32" => format!("bfe_u({}, {} & 31u, {} & 31u)", s[0], s[1], s[2]),
        "v_bfe_i32" => format!("bfe_i({}, {} & 31u, {} & 31u)", s[0], s[1], s[2]),
        // V_BFI_B32: D = (S0 & S1) | (~S0 & S2).
        "v_bfi_b32" => format!("(({0} & {1}) | (~{0} & {2}))", s[0], s[1], s[2]),
        "v_mul_lo_u32" => format!("({} * {})", s[0], s[1]),
        // Guide 12.12 VOP3 V_MAD_U32_U24 (page 167): the low 24 bits of S0 and S1 multiplied,
        // plus S2, as an unsigned 32-bit result.
        "v_mad_u32_u24" => format!("((({} & 0xffffffu) * ({} & 0xffffffu)) + {})", s[0], s[1], s[2]),
        // Guide 12.12 VOP3 V_ADD_LSHL_U32 (page 181): (S0 + S1) shifted left by S2[4:0].
        "v_add_lshl_u32" => format!("(({} + {}) << ({} & 31u))", s[0], s[1], s[2]),
        // Guide 12.8 VOP1 V_CVT_F32_UBYTE0-3 (pages 138-139): byte N of S0 as a float.
        "v_cvt_f32_ubyte0" => format!("asuint((float)({} & 0xffu))", s[0]),
        "v_cvt_f32_ubyte1" => format!("asuint((float)(({} >> 8) & 0xffu))", s[0]),
        "v_cvt_f32_ubyte2" => format!("asuint((float)(({} >> 16) & 0xffu))", s[0]),
        "v_cvt_f32_ubyte3" => format!("asuint((float)({} >> 24))", s[0]),
        // Guide 12.12 VOP3 V_BCNT_U32_B32 (page 183): S1 plus the count of S0's one bits.
        "v_bcnt_u32_b32" => format!("({} + countbits({}))", s[1], s[0]),
        // Guide 12.12 VOP3 V_BFM_B32 (page 183): ((1 << S0[4:0]) - 1) << S1[4:0].
        "v_bfm_b32" => format!("(((1u << ({} & 31u)) - 1u) << ({} & 31u))", s[0], s[1]),
        // Guide 12.12 VOP3 V_ADD3_U32 (page 184): the sum of three unsigned integers.
        "v_add3_u32" => format!("({} + {} + {})", s[0], s[1], s[2]),
        // Guide 12.7 VOP2 V_MIN/MAX_I32/U32 (page 133): the smaller / larger, signed or not.
        "v_min_u32" => format!("min({}, {})", s[0], s[1]),
        "v_max_u32" => format!("max({}, {})", s[0], s[1]),
        "v_min_i32" => format!("asuint(min(asint({}), asint({})))", s[0], s[1]),
        "v_max_i32" => format!("asuint(max(asint({}), asint({})))", s[0], s[1]),
        // Guide 12.12 VOP3, PDF page 182: V_MUL_HI_U32, D.u = (S0.u * S1.u) >> 32 (the 64-bit
        // product's high half).
        "v_mul_hi_u32" => format!("(uint)(((uint64_t){} * (uint64_t){}) >> 32)", s[0], s[1]),
        // Guide 12.12 VOP3, PDF page 193: V_MAD_U32_U16, D.u32 = S0.u16 * S1.u16 + S2.u32 (the
        // low halves; opsel, which picks high halves, is refused above).
        "v_mad_u32_u16" => format!("((({} & 0xffffu) * ({} & 0xffffu)) + {})", s[0], s[1], s[2]),
        "v_sub_nc_u32" => format!("({} - {})", s[0], s[1]),
        "v_subrev_nc_u32" => format!("({} - {})", s[1], s[0]),
        // V_CNDMASK_B32 with SDWA (VOP2: the mask is VCC): D = VCC ? S1 : S0.
        "v_cndmask_b32" if i.enc == Enc::Vop2 && c.vcc => format!("(vcc_l ? {} : {})", s[1], s[0]),
        "v_cvt_f32_u32" => fres(format!("(float){}", s[0]), omod, clamp),
        // Guide 12.8 VOP1 V_CVT_F32_F16 / V_CVT_F16_F32; VOP3 op_sel (bits 14:11): bit 0 reads the
        // source's high half, bit 3 writes the result to the destination's high half; the other
        // half of the destination is kept (guide 12.12, op_sel[3]).
        // ponytail: f32 to f16 rounds to nearest even; the programs whose float mode rounds f16
        // toward zero (lane X D-10, 0xcc) need f16rtz when the mode reaches Env.
        "v_cvt_f32_f16" => format!("asuint(f16tof32({} >> {}u))", s[0], if i.enc == Enc::Vop3 && i.w[0] >> 11 & 1 == 1 { 16 } else { 0 }),
        "v_cvt_f16_f32" => {
            let hi = i.enc == Enc::Vop3 && i.w[0] >> 14 & 1 == 1;
            let h = format!("f16rne({})", s[0]);
            match (hi, c.written_v.contains(&dst) || c.half.contains(&dst)) {
                (false, false) => {
                    c.half.insert(dst);
                    h
                }
                (false, true) => format!("((v{dst} & 0xffff0000u) | {h})"),
                (true, true) => {
                    c.half.remove(&dst);
                    format!("((v{dst} & 0xffffu) | ({h} << 16))")
                }
                (true, false) => return refuse(format!("v_cvt_f16_f32 into the high half of v{dst}, whose low half is not written")),
            }
        }
        "v_cvt_f32_i32" => fres(format!("(float)asint({})", s[0]), omod, clamp),
        // Guide 12.8 VOP1 V_CVT_I32_F32 / V_CVT_U32_F32: truncate; out of range (and infinity)
        // saturates, NaN gives 0.
        "v_cvt_i32_f32" => format!("amd_cvt_i32(asfloat({}))", s[0]),
        "v_cvt_u32_f32" => format!("amd_cvt_u32(asfloat({}))", s[0]),
        // Guide 12.7 VOP2 V_MUL_U32_U24 / V_MUL_HI_U32_U24: the 48-bit product of the low 24 bits,
        // its low or high 32 bits.
        "v_mul_u32_u24" => format!("(({} & 0xffffffu) * ({} & 0xffffffu))", s[0], s[1]),
        "v_mul_hi_u32_u24" => format!("(uint)(((uint64_t)({} & 0xffffffu) * ({} & 0xffffffu)) >> 32)", s[0], s[1]),
        "v_add_f32" => fres(format!("{} + {}", a(0), a(1)), omod, clamp),
        "v_sub_f32" => fres(format!("{} - {}", a(0), a(1)), omod, clamp),
        "v_subrev_f32" => fres(format!("{} - {}", a(1), a(0)), omod, clamp),
        "v_mul_f32" => fres(format!("{} * {}", a(0), a(1)), omod, clamp),
        // Not fused: the product is rounded, then the sum (-Gis forbids contraction).
        "v_mad_f32" => fres(format!("(float)({} * {}) + {}", a(0), a(1), a(2)), omod, clamp),
        "v_mac_f32" => {
            if dst > 255 || !c.written_v.contains(&dst) {
                return refuse(format!("reads input register v{dst}"));
            }
            fres(format!("(float)({} * {}) + asfloat(v{dst})", a(0), a(1)), omod, clamp)
        }
        // Fused: fmaf (the prelude: mad() on the card, the exact emulation in the WARP check).
        "v_fma_f32" => fres(format!("fmaf({}, {}, {})", a(0), a(1), a(2)), omod, clamp),
        "v_fmac_f32" => {
            if dst > 255 || !c.written_v.contains(&dst) {
                return refuse(format!("reads input register v{dst}"));
            }
            fres(format!("fmaf({}, {}, asfloat(v{dst}))", a(0), a(1)), omod, clamp)
        }
        "v_fmamk_f32" => fres(format!("fmaf({}, {}, {})", a(0), lit(), a(1)), 0, false),
        "v_fmaak_f32" => fres(format!("fmaf({}, {}, {})", a(0), a(1), lit()), 0, false),
        "v_madmk_f32" => fres(format!("(float)({} * {}) + {}", a(0), lit(), a(1)), 0, false),
        "v_madak_f32" => fres(format!("(float)({} * {}) + {}", a(0), a(1), lit()), 0, false),
        "v_min_f32" => fres(format!("min({}, {})", a(0), a(1)), omod, clamp),
        // Transcendentals (guide 12.8 VOP1): 1 ULP on the console, denormals flushed; the HLSL
        // intrinsics keep the special cases (log(-0) = -inf, rcp(-0) = -inf, ...) but may differ
        // in the last bits: approximate, checked with a tolerance (lane F's reference).
        "v_log_f32" => fres(format!("log2({})", a(0)), omod, clamp),
        // Guide 12.8 VOP1 V_SIN_F32 / V_COS_F32 (pages 142-143): sin / cos of S0 * 2 pi; its
        // examples give 0 and 1 for -MaxFloat, which taking the fraction first matches
        // (inferred; the sign of a zero result is not kept).
        "v_sin_f32" => fres(format!("sin(6.28318548f * frac({}))", a(0)), omod, clamp),
        "v_cos_f32" => fres(format!("cos(6.28318548f * frac({}))", a(0)), omod, clamp),
        "v_exp_f32" => fres(format!("exp2({})", a(0)), omod, clamp),
        "v_rcp_f32" => fres(format!("(1.0f / {})", a(0)), omod, clamp),
        "v_rsq_f32" => fres(format!("rsqrt({})", a(0)), omod, clamp),
        "v_sqrt_f32" => fres(format!("sqrt({})", a(0)), omod, clamp),
        // V_MIN3/MAX3_F32 (guide 12.12): V_MIN_F32(V_MIN_F32(S0, S1), S2).
        "v_min3_f32" => fres(format!("min(min({}, {}), {})", a(0), a(1), a(2)), omod, clamp),
        "v_max3_f32" => fres(format!("max(max({}, {}), {})", a(0), a(1), a(2)), omod, clamp),
        "v_max_f32" => fres(format!("max({}, {})", a(0), a(1)), omod, clamp),
        "v_mul_legacy_f32" => fres(format!("(({0} == 0.0f || {1} == 0.0f) ? 0.0f : {0} * {1})", a(0), a(1)), omod, clamp),
        "v_floor_f32" => fres(format!("floor({})", a(0)), omod, clamp),
        "v_ceil_f32" => fres(format!("ceil({})", a(0)), omod, clamp),
        "v_trunc_f32" => fres(format!("trunc({})", a(0)), omod, clamp),
        "v_rndne_f32" => fres(format!("round({})", a(0)), omod, clamp),
        // V_FRACT_F32: D = S0 + -floor(S0), no clamp (RDNA 2 guide, VOP1; to be re-read from the
        // guide). Round to nearest even gives 1.0 for tiny negatives, as on the console.
        "v_fract_f32" => fres(format!("({0} - floor({0}))", a(0)), omod, clamp),
        "v_cvt_pkrtz_f16_f32" => format!("pkrtz({}, {})", s[0], s[1]),
        // Lane H: the operations compute.rs holds.
        _ => match compute::valu_more(name, &s, &a, &|e| fres(e, omod, clamp)) {
            Some(e) => e,
            None => return refuse(format!("{name} not lifted yet")),
        },
    };
    let (dsel, unused) = (i.f(42, 40), i.f(44, 43));
    let expr = if !sdwa || dsel == 6 {
        expr
    } else {
        let (sh, mask) = match dsel {
            0..=3 => (8 * dsel, 0xffu32),
            4 | 5 => (16 * (dsel - 4), 0xffffu32),
            _ => return refuse(format!("{name}: SDWA dst_sel {dsel}")),
        };
        let placed = format!("((({expr}) & 0x{mask:x}u) << {sh}u)");
        match unused {
            0 => placed,
            2 => {
                let old = c.src(256 + dst, None)?;
                format!("(({old} & 0x{:08x}u) | {placed})", !(mask << sh))
            }
            _ => return refuse(format!("{name}: SDWA dst_unused {unused} (sign extend)")),
        }
    };
    let expr = match dpp_keep {
        Some(ok) => format!("({ok} ? {expr} : v{dst})"),
        None => expr,
    };
    let d = c.vdst(dst);
    writeln!(c.body, "    {d} = {expr};").unwrap();
    if dpp {
        writeln!(c.body, "    }}").unwrap();
    }
    Ok(())
}

/// RDNA 2 guide 13.3.7 Table 88 (SDWA fields) and 6.8. An SDWA source select: byte 0-3, word 0-1 (zero or sign extended), or the dword.
fn sdwa_sel(x: &str, sel: u32, sext: bool) -> Result<String, String> {
    let (sh, bits) = match sel {
        0..=3 => (8 * sel, 8),
        4 | 5 => (16 * (sel - 4), 16),
        6 => return Ok(x.to_string()),
        _ => return refuse(format!("SDWA source select {sel}")),
    };
    Ok(if sext { format!("asuint(asint({x} << {}u) >> {}u)", 32 - sh - bits, 32 - bits) } else { format!("(({x} >> {sh}u) & 0x{:x}u)", (1u32 << bits) - 1) })
}

fn salu(c: &mut Ctx, i: &Inst) -> Result<(), String> {
    let name = i.name().unwrap();
    if c.group > 0 && compute::mask_count(c, i)? {
        return Ok(());
    }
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
        (Enc::Sop1, "s_mov_b64") if d < 104 && s0 < 104 && matches!((c.sym.get(&s0), c.sym.get(&(s0 + 1))), (Some(Sym::Vb(0)), Some(Sym::Vb(1)))) => {
            set_sym(c, d, Sym::Vb(0))?;
            set_sym(c, d + 1, Sym::Vb(1))?;
            return Ok(());
        }
        // The compiler's raw-view rewrite of a loaded buffer descriptor (guide 8.1.8 Table 35/37:
        // STRIDE dword 1 29:16, NUM_RECORDS dword 2, OOB_SELECT dword 3 29:28): stride = max(1,
        // dword1[29:16]); dword 2 *= stride; OOB_SELECT = 3 (raw, bytes); dword 1 stride = 0. The
        // range is the same bytes, and lane C's view is raw already: the parts stay the binding.
        (Enc::Sop2, _) if d <= 105 && desc_part(c, name, s0, s1, i.lit).is_some() => {
            let part = desc_part(c, name, s0, s1, i.lit).unwrap();
            set_sym(c, d, part)?;
            c.scc_junk = true;
            return Ok(());
        }
        // The program masks the table pointer's high half to its 40-bit address: still the pointer.
        (Enc::Sop2, "s_bfe_u32") if d <= 105 && matches!(c.sym.get(&s0), Some(Sym::Vb(1))) && konst_of(c, s1, i.lit).is_some_and(|b| b & 31 == 0 && (b >> 16 & 0x7f) >= 8) => {
            set_sym(c, d, Sym::Vb(1))?;
            c.scc = true;
        c.scc_junk = false;
            writeln!(c.body, "    scc = 1u;").unwrap();
            return Ok(());
        }
        (Enc::Sop1, "s_mov_b64") if d < 104 => {
            // A data pair: two 32-bit moves (64-bit inline integers sign-extend).
            let (lo, hi) = match s0 {
                0..=104 => (c.src(s0, None)?, c.src(s0 + 1, None)?),
                128..=192 => (format!("{}u", s0 - 128), "0u".to_string()),
                193..=208 => (format!("{}u", (-((s0 - 192) as i32)) as u32), "0xffffffffu".to_string()),
                // RDNA 2 guide 6.2.1, literal expansion to 64 bits: zero extended for unsigned,
                // sign extended for signed operands; both agree below 0x80000000 (B64 is
                // neither, so larger literals are refused).
                255 if i.lit.is_some_and(|l| l < 0x8000_0000) => (format!("0x{:08x}u", i.lit.unwrap()), "0u".to_string()),
                _ => return refuse(format!("s_mov_b64 from operand {s0}")),
            };
            let consts = match s0 {
                128..=192 => Some((s0 - 128, 0)),
                193..=208 => Some(((-((s0 - 192) as i32)) as u32, u32::MAX)),
                255 => i.lit.map(|l| (l, 0)),
                _ => None,
            };
            for (k, e) in [(d, lo), (d + 1, hi)] {
                clobber(c, k)?;
                if let (Some((l, h)), true) = (consts, c.cond.is_empty()) {
                    c.konst.insert(k, if k == d { l } else { h });
                }
                c.written_s.insert(k);
                c.max_s = c.max_s.max(k);
                writeln!(c.body, "    s{k} = {e};").unwrap();
            }
            return Ok(());
        }
        // S_BFM_B64 (guide 12.1 SOP2, PDF page 113): D.u64 = ((1 << S0.u[5:0]) - 1) << S1.u[5:0],
        // from two 32-bit sources into a pair; SCC is not written.
        (Enc::Sop2, "s_bfm_b64") if d < 104 => {
            let (a, b) = (c.src(s0, i.lit)?, c.src(s1, i.lit)?);
            let k = konst_of(c, s0, i.lit).zip(konst_of(c, s1, i.lit)).map(|(a, b)| ((1u64 << (a & 63)).wrapping_sub(1)) << (b & 63));
            for r in [d, d + 1] {
                clobber(c, r)?;
                if let (Some(m), true) = (k, c.cond.is_empty()) {
                    c.konst.insert(r, if r == d { m as u32 } else { (m >> 32) as u32 });
                }
                c.written_s.insert(r);
                c.max_s = c.max_s.max(r);
            }
            writeln!(c.body, "    {{ uint64_t m_ = (((uint64_t)1 << ({a} & 63u)) - 1) << ({b} & 63u); s{d} = (uint)m_; s{} = (uint)(m_ >> 32); }}", d + 1).unwrap();
            return Ok(());
        }
        // A copy of a table pointer or a descriptor dword stays symbolic.
        (Enc::Sop1, "s_mov_b32") if s0 <= 105 && c.sym.contains_key(&s0) && d <= 105 => {
            let x = c.sym[&s0];
            set_sym(c, d, x)?;
            return Ok(());
        }
        // Dword 1 of a buffer descriptor built over a root address: the high half OR'd with
        // constant bits. SCC = result != 0, which holds when the bits are not 0.
        (Enc::Sop2, "s_or_b32") if d <= 105 && matches!(c.sym.get(&s0), Some(Sym::Root(_, 1))) => {
            let Some(&Sym::Root(p, _)) = c.sym.get(&s0) else { unreachable!() };
            let bits = konst_of(c, s1, i.lit).filter(|&b| b != 0).ok_or("s_or_b32 of a root address with a non-constant or zero")?;
            set_sym(c, d, Sym::RootW1(p, bits))?;
            c.scc = true;
        c.scc_junk = false;
            writeln!(c.body, "    scc = 1u;").unwrap();
            return Ok(());
        }
        // m0 carries the primitive's attribute offset for v_interp; HLSL inputs need none.
        (Enc::Sop1, "s_mov_b32") if d == 124 && c.ngg.is_none() => return Ok(()),
        _ => {}
    }
    if d > 105 && !(d == 124 && c.ngg.is_some()) {
        return refuse(format!("{name} writing special register {d}"));
    }
    // Each op: the result, and the SCC it sets (RDNA 2 guide, 12.1 SOP2, 12.2 SOPK, 12.3 SOP1,
    // 12.4 SOPC pseudocode, read 2026-11-27). S_BFE widths >= 32: not stated, taken as all bits.
    let simm = w as u16 as i16 as i32 as u32;
    let old = |c: &mut Ctx| c.src(d, None);
    let need_scc = |c: &Ctx| if c.scc_junk { refuse(format!("{name} reads SCC set by a descriptor op")) } else if c.scc { Ok(()) } else { refuse(format!("{name} reads SCC before it is set")) };
    let (expr, scc): (Option<String>, Option<String>) = match i.enc {
        Enc::Sopc => {
            let (a, b) = (c.src(s0, i.lit)?, c.src(s1, i.lit)?);
            let cmp = |op: &str, signed: bool| if signed { format!("(asint({a}) {op} asint({b}))") } else { format!("({a} {op} {b})") };
            let e = match name {
                "s_cmp_eq_i32" | "s_cmp_eq_u32" => cmp("==", false),
                "s_cmp_lg_i32" | "s_cmp_lg_u32" => cmp("!=", false),
                "s_cmp_gt_i32" => cmp(">", true),
                "s_cmp_ge_i32" => cmp(">=", true),
                "s_cmp_lt_i32" => cmp("<", true),
                "s_cmp_le_i32" => cmp("<=", true),
                "s_cmp_gt_u32" => cmp(">", false),
                "s_cmp_ge_u32" => cmp(">=", false),
                "s_cmp_lt_u32" => cmp("<", false),
                "s_cmp_le_u32" => cmp("<=", false),
                "s_bitcmp0_b32" => format!("((({a} >> ({b} & 31u)) & 1u) == 0u)"),
                "s_bitcmp1_b32" => format!("((({a} >> ({b} & 31u)) & 1u) == 1u)"),
                _ => return refuse(format!("{name} not lifted yet")),
            };
            (None, Some(format!("{e} ? 1u : 0u")))
        }
        Enc::Sopk => match name {
            // Lane H: S_SETREG_IMM32_B32 (guide 5.8, hardware registers; SIMM16: id 5:0, offset
            // 10:6, size - 1 15:11). FLAT_SCRATCH_LO/HI (20, 21) set the base only flat and scratch
            // memory use (both refused by name); MODE round fields (bits 3:0) set to 0 are round to
            // nearest even, HLSL's own rounding. Other writes are refused naming the register.
            "s_setreg_imm32_b32" => {
                let (id, off, size) = (w & 0x3f, w >> 6 & 0x1f, (w >> 11 & 0x1f) + 1);
                let v = i.lit.ok_or("literal missing")?;
                let field = if size >= 32 { u32::MAX } else { ((1u32 << size) - 1) << off };
                return match id {
                    20 | 21 => Ok(()),
                    1 if field & !0xf == 0 && v & ((1u32 << size.min(31)) - 1) == 0 => Ok(()),
                    _ => refuse(format!("{name} of hardware register {id} (bits {off}..{}, value {v:#x})", off + size - 1)),
                };
            }
            "s_movk_i32" => (Some(format!("{simm}u")), None),
            "s_cmovk_i32" => {
                need_scc(c)?;
                let o = old(c)?;
                (Some(format!("(scc != 0u ? {simm}u : {o})")), None)
            }
            "s_addk_i32" => {
                let o = old(c)?;
                (Some(format!("({o} + {simm}u)")), Some(format!("((({o} ^ ({o} + {simm}u)) & ({simm}u ^ ({o} + {simm}u))) >> 31)")))
            }
            "s_mulk_i32" => {
                let o = old(c)?;
                (Some(format!("({o} * {simm}u)")), None)
            }
            n if n.starts_with("s_cmpk_") => {
                let o = old(c)?;
                let (op, signed, imm) = match n {
                    "s_cmpk_eq_i32" | "s_cmpk_eq_u32" => ("==", false, if n.ends_with("i32") { simm } else { w & 0xffff }),
                    "s_cmpk_lg_i32" | "s_cmpk_lg_u32" => ("!=", false, if n.ends_with("i32") { simm } else { w & 0xffff }),
                    "s_cmpk_gt_i32" => (">", true, simm),
                    "s_cmpk_ge_i32" => (">=", true, simm),
                    "s_cmpk_lt_i32" => ("<", true, simm),
                    "s_cmpk_le_i32" => ("<=", true, simm),
                    "s_cmpk_gt_u32" => (">", false, w & 0xffff),
                    "s_cmpk_ge_u32" => (">=", false, w & 0xffff),
                    "s_cmpk_lt_u32" => ("<", false, w & 0xffff),
                    "s_cmpk_le_u32" => ("<=", false, w & 0xffff),
                    _ => return refuse(format!("{name} not lifted yet")),
                };
                let e = if signed { format!("(asint({o}) {op} asint({imm}u))") } else { format!("({o} {op} {imm}u)") };
                c.scc = true;
        c.scc_junk = false;
                writeln!(c.body, "    scc = {e} ? 1u : 0u;").unwrap();
                return Ok(());
            }
            _ => return refuse(format!("{name} not lifted yet")),
        },
        Enc::Sop1 => {
            let a = c.src(s0, i.lit)?;
            match name {
                "s_mov_b32" => (Some(a), None),
                "s_not_b32" => (Some(format!("(~{a})")), Some(format!("(~{a}) != 0u ? 1u : 0u"))),
                "s_brev_b32" => (Some(format!("reversebits({a})")), None),
                "s_bcnt1_i32_b32" => (Some(format!("countbits({a})")), Some(format!("{a} != 0u ? 1u : 0u"))),
                "s_bcnt0_i32_b32" => (Some(format!("countbits(~{a})")), Some(format!("~{a} != 0u ? 1u : 0u"))),
                "s_ff1_i32_b32" => (Some(format!("firstbitlow({a})")), None),
                "s_ff0_i32_b32" => (Some(format!("firstbitlow(~{a})")), None),
                "s_flbit_i32_b32" => (Some(format!("({a} == 0u ? 0xffffffffu : 31u - firstbithigh({a}))")), None),
                "s_sext_i32_i8" => (Some(format!("asuint((asint({a}) << 24) >> 24)")), None),
                "s_sext_i32_i16" => (Some(format!("asuint((asint({a}) << 16) >> 16)")), None),
                "s_abs_i32" => (Some(format!("asuint(abs(asint({a})))")), Some(format!("{a} != 0u ? 1u : 0u"))),
                "s_cmov_b32" => {
                    need_scc(c)?;
                    let o = old(c)?;
                    (Some(format!("(scc != 0u ? {a} : {o})")), None)
                }
                // Lane H (guide 12.3 SOP1): one bit of D, at S0[4:0], set to 0 or 1; SCC kept.
                "s_bitset0_b32" => {
                    let o = old(c)?;
                    (Some(format!("({o} & ~(1u << ({a} & 31u)))")), None)
                }
                "s_bitset1_b32" => {
                    let o = old(c)?;
                    (Some(format!("({o} | (1u << ({a} & 31u)))")), None)
                }
                _ => return refuse(format!("{name} not lifted yet")),
            }
        }
        _ => {
            let (a, b) = (c.src(s0, i.lit)?, c.src(s1, i.lit)?);
            let nz = |e: &str| Some(format!("({e}) != 0u ? 1u : 0u"));
            let wide = |e: String| format!("((uint64_t){e})");
            match name {
                "s_and_b32" => (Some(format!("({a} & {b})")), nz(&format!("{a} & {b}"))),
                "s_or_b32" => (Some(format!("({a} | {b})")), nz(&format!("{a} | {b}"))),
                "s_xor_b32" => (Some(format!("({a} ^ {b})")), nz(&format!("{a} ^ {b}"))),
                "s_andn2_b32" => (Some(format!("({a} & ~{b})")), nz(&format!("{a} & ~{b}"))),
                "s_orn2_b32" => (Some(format!("({a} | ~{b})")), nz(&format!("{a} | ~{b}"))),
                "s_nand_b32" => (Some(format!("~({a} & {b})")), nz(&format!("~({a} & {b})"))),
                "s_nor_b32" => (Some(format!("~({a} | {b})")), nz(&format!("~({a} | {b})"))),
                "s_xnor_b32" => (Some(format!("~({a} ^ {b})")), nz(&format!("~({a} ^ {b})"))),
                "s_lshl_b32" => (Some(format!("({a} << ({b} & 31u))")), nz(&format!("{a} << ({b} & 31u)"))),
                "s_lshr_b32" => (Some(format!("({a} >> ({b} & 31u))")), nz(&format!("{a} >> ({b} & 31u)"))),
                "s_ashr_i32" => (Some(format!("asuint(asint({a}) >> ({b} & 31u))")), nz(&format!("asuint(asint({a}) >> ({b} & 31u))"))),
                "s_add_u32" => (Some(format!("({a} + {b})")), Some(format!("({a} + {b}) < {a} ? 1u : 0u"))),
                "s_sub_u32" => (Some(format!("({a} - {b})")), Some(format!("{b} > {a} ? 1u : 0u"))),
                "s_add_i32" => (Some(format!("({a} + {b})")), Some(format!("((({a} ^ ({a} + {b})) & ({b} ^ ({a} + {b}))) >> 31)"))),
                "s_sub_i32" => (Some(format!("({a} - {b})")), Some(format!("((({a} ^ {b}) & ({a} ^ ({a} - {b}))) >> 31)"))),
                "s_addc_u32" => {
                    need_scc(c)?;
                    let sum = format!("({} + {} + (uint64_t)scc)", wide(a.clone()), wide(b.clone()));
                    (Some(format!("(uint){sum}")), Some(format!("(uint)({sum} >> 32)")))
                }
                "s_subb_u32" => {
                    need_scc(c)?;
                    let dif = format!("({} - {} - (uint64_t)scc)", wide(a.clone()), wide(b.clone()));
                    (Some(format!("(uint){dif}")), Some(format!("(uint)(({dif} >> 32) & 1u)")))
                }
                "s_mul_i32" => (Some(format!("({a} * {b})")), None),
                "s_mul_hi_u32" => (Some(format!("(uint)(({} * {}) >> 32)", wide(a.clone()), wide(b.clone()))), None),
                "s_mul_hi_i32" => (Some(format!("(uint)(((int64_t)asint({a}) * (int64_t)asint({b})) >> 32)")), None),
                "s_min_u32" => (Some(format!("min({a}, {b})")), Some(format!("{a} < {b} ? 1u : 0u"))),
                "s_max_u32" => (Some(format!("max({a}, {b})")), Some(format!("{a} > {b} ? 1u : 0u"))),
                "s_min_i32" => (Some(format!("asuint(min(asint({a}), asint({b})))")), Some(format!("asint({a}) < asint({b}) ? 1u : 0u"))),
                "s_max_i32" => (Some(format!("asuint(max(asint({a}), asint({b})))")), Some(format!("asint({a}) > asint({b}) ? 1u : 0u"))),
                "s_bfm_b32" => (Some(format!("(((1u << ({a} & 31u)) - 1u) << ({b} & 31u))")), None),
                "s_bfe_u32" => {
                    let e = format!("bfe_u({a}, {b} & 31u, ({b} >> 16) & 0x7fu)");
                    (Some(e.clone()), nz(&e))
                }
                "s_bfe_i32" => {
                    let e = format!("bfe_i({a}, {b} & 31u, ({b} >> 16) & 0x7fu)");
                    (Some(e.clone()), nz(&e))
                }
                "s_cselect_b32" => {
                    need_scc(c)?;
                    (Some(format!("(scc != 0u ? {a} : {b})")), None)
                }
                "s_lshl1_add_u32" | "s_lshl2_add_u32" | "s_lshl3_add_u32" | "s_lshl4_add_u32" => {
                    let n = name.as_bytes()[6] - b'0';
                    let sum = format!("(({} << {n}) + {})", wide(a.clone()), wide(b.clone()));
                    (Some(format!("(uint){sum}")), Some(format!("(uint)({sum} >> 32) != 0u ? 1u : 0u")))
                }
                "s_pack_ll_b32_b16" => (Some(format!("(({a} & 0xffffu) | ({b} << 16))")), None),
                "s_pack_lh_b32_b16" => (Some(format!("(({a} & 0xffffu) | ({b} & 0xffff0000u))")), None),
                "s_pack_hh_b32_b16" => (Some(format!("(({a} >> 16) | ({b} & 0xffff0000u))")), None),
                _ => return refuse(format!("{name} not lifted yet")),
            }
        }
    };
    // Both from the old values (an op may read SCC and the register it writes).
    let Some(expr) = expr else {
        if let Some(e) = scc {
            c.scc = true;
        c.scc_junk = false;
            writeln!(c.body, "    scc = {e};").unwrap();
        }
        return Ok(());
    };
    let expr = if let Some(e) = scc {
        c.scc = true;
        c.scc_junk = false;
        clobber(c, d)?;
        writeln!(c.body, "    {{ uint r_ = {expr}; scc = {e}; s{d} = r_; }}").unwrap();
        c.written_s.insert(d);
        c.max_s = c.max_s.max(d);
        return Ok(());
    } else {
        expr
    };
    clobber(c, d)?;
    c.written_s.insert(d);
    c.max_s = c.max_s.max(d);
    // Constants fold through the moves and bit-field ops that build descriptors in registers
    // (a static sampler's S#, for one). Semantics as emitted above.
    if c.cond.is_empty() {
        let (a, b) = (konst_of(c, s0, i.lit), konst_of(c, s1, i.lit));
        let v = match (i.enc, name) {
            (Enc::Sop1, "s_mov_b32") => a,
            (Enc::Sopk, "s_movk_i32") => Some(simm),
            (Enc::Sop2, "s_bfm_b32") => a.zip(b).map(|(a, b)| ((1u32 << (a & 31)).wrapping_sub(1)) << (b & 31)),
            (Enc::Sop2, "s_or_b32") => a.zip(b).map(|(a, b)| a | b),
            (Enc::Sop2, "s_and_b32") => a.zip(b).map(|(a, b)| a & b),
            (Enc::Sop2, "s_lshl_b32") => a.zip(b).map(|(a, b)| a << (b & 31)),
            _ => None,
        };
        if let Some(v) = v {
            c.konst.insert(d, v);
        }
    }
    writeln!(c.body, "    s{d} = {expr};").unwrap();
    Ok(())
}

/// Find the root-signature range of a binding: (table index, space, offset in the table).
fn range_of(c: &Ctx, b: &Binding, want: Range) -> Result<(usize, u32, usize), String> {
    let t = b.table as usize;
    let (space, ranges) = c.tables.get(t).ok_or_else(|| format!("binding in user table {t}, root signature has {} tables", c.tables.len()))?;
    let i = ranges.iter().position(|(k, r)| *k == want && *r == b.register).ok_or_else(|| format!("register {} ({want:?}) not in root table {t}", b.register))?;
    Ok((t, *space, i))
}

/// Scalar memory: descriptor loads from user tables, and constant loads through them.
fn smem(c: &mut Ctx, i: &Inst) -> Result<(), String> {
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
        let Some(Sym::Table(t)) = c.sym.get(&base).copied() else {
            return refuse(format!("{name} from s{base}, not a user table"));
        };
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
        let dynamic = if soff == 0x7d { String::new() } else { format!(" + ({} & ~3u)", c.src(soff, None)?) };
        for j in 0..n {
            let d = sdata + j;
            clobber(c, d)?;
            c.written_s.insert(d);
            c.max_s = c.max_s.max(d);
            writeln!(c.body, "    s{d} = {buf}.Load({}u{dynamic}{rem});", imm + 4 * j).unwrap();
        }
        return Ok(());
    }
    refuse(format!("{name} not lifted yet"))
}

/// A descriptor load from a directly indexed heap: byte offset = soffset + imm. Sampler records
/// are 16 bytes and the host sampler heap is assumed to keep the game's slots; view records are
/// 32 bytes (X-241) and go through lane C's game-slot to host-slot table (t2 space900).
fn heap_load(c: &mut Ctx, name: &str, samp: bool, sdata: u32, n: u32, imm: u32, soff: u32) -> Result<(), String> {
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
fn raw_view(c: &mut Ctx, r: u32, name: &str) -> Result<(String, String), String> {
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
fn heap_view(c: &mut Ctx, bind: &Binding, want: Range, ty: &str, prefix: &str) -> Result<(String, usize, usize, bool), String> {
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

fn table_view(c: &mut Ctx, b: usize, name: &str) -> Result<(String, String), String> {
    {
        let bind = c.bindings[b].clone();
        // Constant buffers (0x302) are raw views at tN space S+1000; SRV buffers (0x300) raw
        // views at their own register (lane C: every buffer view raw, remainder per slot).
        let want = match bind.kind {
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
fn mubuf(c: &mut Ctx, i: &Inst) -> Result<(), String> {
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
fn mubuf_format(c: &mut Ctx, i: &Inst) -> Result<(), String> {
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

/// RDNA 2 guide 13.7 (MIMG fields; DIM 0-7), 8.2.4 Table 43 and 8.2.5 (address order {offset}
/// {bias} {z-compare} {derivatives} {body}, the level last in the body). Image sampling: image_sample (implicit derivatives, pixel programs), _lz (level 0), _l
/// (explicit level), _b (bias). Addresses are the vector registers from vaddr, or the NSA list;
/// the order is bias, coordinates, level. dmask picks the channels written, in order.
fn mimg(c: &mut Ctx, i: &Inst, stage: u32) -> Result<(), String> {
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
            let n = format!("ss{}_{}", st.reg, st.space);
            let decl = format!("SamplerState {n} : register(s{}, space{});", st.reg, st.space);
            if !c.decls.contains(&decl) {
                c.decls.push(decl);
            }
            n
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
fn mimg_addr(c: &mut Ctx, i: &Inst, n: u32, float: bool) -> Result<Vec<String>, String> {
    let (nsa, vaddr, a16) = (i.f(2, 1), i.f(39, 32), i.f(62, 62) == 1);
    let nregs = if a16 { n.div_ceil(2) } else { n };
    let regs: Vec<u32> = if nsa == 0 { (0..nregs).map(|k| vaddr + k).collect() } else { std::iter::once(vaddr).chain((0..nregs - 1).map(|k| i.w[2 + k as usize / 4] >> (8 * (k % 4)) & 0xff)).collect() };
    let mut v = Vec::new();
    for r in regs {
        v.push(c.src(256 + r, None)?);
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

fn mimg_load(c: &mut Ctx, i: &Inst) -> Result<(), String> {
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

/// V_FMA_MIX_F32 / V_FMA_MIXLO_F16 / V_FMA_MIXHI_F16 (RDNA 2 guide, 12.10 VOP3P): a fused
/// multiply-add; each source is f32 or the f16 half that OPSEL picks (op_sel_hi 0: 32 bits; 1:
/// op_sel chooses the low or high half); NEG_HI acts as abs. The f16 forms write one half of D
/// and keep the other.
fn fma_mix(c: &mut Ctx, i: &Inst) -> Result<(), String> {
    let name = i.name().unwrap();
    let (dst, abs, opsel, clamp) = (i.f(7, 0), i.f(10, 8), i.f(13, 11), i.f(15, 15) == 1);
    let hi = i.f(60, 59) | i.f(14, 14) << 2;
    let neg = i.f(63, 61);
    let mut a = Vec::new();
    for k in 0..3 {
        let code = i.f(40 + 9 * k, 32 + 9 * k);
        let x = c.src(code, i.lit)?;
        // Guide 6.2 (operands 240-248): inline floats are half-precision values for an f16
        // source (OPSEL then has nothing to select; inferred).
        const HALF: [u32; 9] = [0x3800, 0xb800, 0x3c00, 0xbc00, 0x4000, 0xc000, 0x4400, 0xc400, 0x3118];
        let v = if hi >> k & 1 == 1 && (240..=248).contains(&code) {
            format!("f16tof32(0x{:04x}u)", HALF[(code - 240) as usize])
        } else if hi >> k & 1 == 1 {
            format!("f16tof32({x} >> {}u)", 16 * (opsel >> k & 1))
        } else {
            format!("ftz(asfloat({x}))")
        };
        let v = if abs >> k & 1 == 1 { format!("abs({v})") } else { v };
        a.push(if neg >> k & 1 == 1 { format!("(-{v})") } else { v });
    }
    let f = format!("fmaf({}, {}, {})", a[0], a[1], a[2]);
    let f = if clamp { format!("saturate({f})") } else { f };
    // The f16 forms are one fused operation into f16 (one rounding), not f32 then f16.
    // ponytail: clamp on the f16 forms clamps the f16 result (saturate of its f32 value).
    let h16 = {
        let g = format!("amd_fma_f16({}, {}, {})", a[0], a[1], a[2]);
        if clamp { format!("f16rne(asuint(saturate(f16tof32({g}))))") } else { g }
    };
    let d = format!("v{dst}");
    let e = match name {
        "v_fma_mix_f32" => format!("asuint((float)({f}))"),
        "v_fma_mixlo_f16" if !c.written_v.contains(&dst) => {
            c.half.insert(dst);
            h16.clone()
        }
        "v_fma_mixlo_f16" => format!("({d} & 0xffff0000u) | {h16}"),
        "v_fma_mixhi_f16" if c.half.remove(&dst) || c.written_v.contains(&dst) => format!("({d} & 0xffffu) | ({h16} << 16)"),
        "v_fma_mixhi_f16" => return refuse(format!("v_fma_mixhi_f16 into v{dst}, whose low half is not written")),
        _ => return refuse(format!("{name} not lifted yet")),
    };
    if name == "v_fma_mix_f32" {
        c.half.remove(&dst);
    }
    let d = c.vdst(dst);
    writeln!(c.body, "    {d} = {e};").unwrap();
    Ok(())
}

/// The root signature's static sampler an S# built from constants stands for: the one whose
/// address modes, filters, reduction and comparison match (RDNA 2 guide 8.2.7 Table 46 for the
/// S#; D3D12_STATIC_SAMPLER_DESC for the other side). Exactly one must match.
fn static_sampler<'a>(st: &'a [crate::rootsig::Sampler], w: &[u32]) -> Result<&'a crate::rootsig::Sampler, String> {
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
fn mimg_store(c: &mut Ctx, i: &Inst) -> Result<(), String> {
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

/// Lane exchange: every thread of the group writes `val` at its flat index and reads lane
/// `from` (an HLSL expression of gi). The console's lanes are the flat thread index mod the wave
/// size (threads fill waves in flat order; inferred, the standard layout), and the 16-lane rows
/// DPP16 and permlane work in never cross a wave, so wave32 and wave64 agree. Needs every thread
/// present: outside branches, in a compute group of whole rows.
fn exchange(c: &mut Ctx, name: &str, val: &str, row: u32) -> Result<(), String> {
    if c.group == 0 || c.group % row != 0 {
        return refuse(format!("{name}: lane exchange outside a compute group of whole {row}-lane rows"));
    }
    if !c.cond.is_empty() || c.depth > 0 {
        return refuse(format!("{name}: lane exchange inside a branch"));
    }
    c.exchange = true;
    writeln!(c.body, "    GroupMemoryBarrierWithGroupSync(); lane_x[gi] = {val}; GroupMemoryBarrierWithGroupSync();").unwrap();
    Ok(())
}

/// V_READFIRSTLANE_B32 (RDNA 2 guide 12.8 VOP1, PDF page 137; the same opcode in VOP3): an
/// SGPR takes S0 of lane FindFirst1fromLSB(exec), lane 0 when exec is zero, whatever exec
/// says of that lane. A scalar or constant S0 is the value itself. Straight code (exec is every
/// live thread): in compute with a known wave size of whole waves, the wave's first thread
/// through the lane exchange (exact); elsewhere WaveReadLaneFirst. Tree mode (`active` is this
/// thread's exec bit): every thread takes part, a ballot of the bits picks the lane, so the
/// SGPR reaches inactive threads too, as on the console.
/// inferred: outside known-size compute the PC wave may be smaller than the console's, so the
/// lane is the first of the PC wave: exact for a wave-uniform value and for the one-value-at-a-
/// time loops the instruction is used in; a different value for a non-uniform one in waves
/// over the PC wave's size. ponytail: helper pixels, which the console's exec holds, take no
/// part in HLSL's wave operations.
fn readfirstlane(c: &mut Ctx, i: &Inst, active: Option<&str>) -> Result<(), String> {
    let name = "v_readfirstlane_b32";
    if i.ext != Ext::None {
        return refuse(format!("{name} with {:?}", i.ext));
    }
    let (d, s0) = match i.enc {
        Enc::Vop1 => (i.f(24, 17), i.f(8, 0)),
        Enc::Vop3 if i.f(15, 8) == 0 && i.f(63, 59) == 0 => (i.f(7, 0), i.f(40, 32)),
        _ => return refuse(format!("{name} with modifiers")),
    };
    if d > 105 {
        return refuse(format!("{name} into s{d} (a special register)"));
    }
    let v = c.src(s0, i.lit)?;
    // A scalar or a VGPR known uniform (computed from scalars only, in every thread present):
    // every lane holds the value, so this thread's copy is the first lane's.
    let e = if s0 < 256 || c.uni.contains(&(s0 - 256)) {
        v
    } else if let Some(a) = active {
        writeln!(c.body, "    {{ uint4 b_ = WaveActiveBallot({a}); uint l_ = b_.x != 0u ? firstbitlow(b_.x) : b_.y != 0u ? 32u + firstbitlow(b_.y) : b_.z != 0u ? 64u + firstbitlow(b_.z) : b_.w != 0u ? 96u + firstbitlow(b_.w) : WaveReadLaneFirst(WaveGetLaneIndex()); rfl_ = WaveReadLaneAt({v}, l_); }}").unwrap();
        if !c.pre.contains("uint rfl_") {
            writeln!(c.pre, "    uint rfl_ = 0u;").unwrap();
        }
        "rfl_".to_string()
    } else if c.wave != 0 && c.group != 0 && c.group % c.wave == 0 && c.cond.is_empty() && c.depth == 0 {
        let wv = c.wave;
        exchange(c, name, &v, wv)?;
        format!("lane_x[gi & ~{}u]", wv - 1)
    } else {
        format!("WaveReadLaneFirst({v})")
    };
    clobber(c, d)?;
    c.written_s.insert(d);
    c.max_s = c.max_s.max(d);
    writeln!(c.body, "    s{d} = {e};").unwrap();
    Ok(())
}

/// Vector compares into VCC (RDNA 2 guide 12.6 VOPC, 12.12 in VOP3): D[threadId] = the test;
/// the result is each thread's own bit, the HLSL bool vcc_l. V_CMPX (writes exec), other
/// destinations and the 16-bit compares other than CLASS are refused.
fn vopc(c: &mut Ctx, i: &Inst) -> Result<(), String> {
    let name = i.name().unwrap();
    // Lane H: VOPC with SDWA (guide 13.3.8 SDWAB, Table 89): SRC0 39:32 (S0 bit 55: an SGPR),
    // SDST 46:40 when SD (47) is set, else VCC; selects 50:48 / 58:56, sign extend 51 / 59, neg
    // 52 / 60, abs 53 / 61; src1 is VSRC1 (an SGPR when S1, bit 63).
    let sd = i.ext == Ext::Sdwa && i.enc == Enc::Vopc;
    if i.ext != Ext::None && !sd {
        return refuse(format!("{name} with {:?}", i.ext));
    }
    let (s0, s1, abs, neg) = match i.enc {
        _ if sd => (if i.f(55, 55) == 1 { i.f(39, 32) } else { 256 + i.f(39, 32) }, if i.f(63, 63) == 1 { i.f(16, 9) } else { 256 + i.f(16, 9) }, i.f(53, 53) | i.f(61, 61) << 1, i.f(52, 52) | i.f(60, 60) << 1),
        Enc::Vopc => (i.f(8, 0), 256 + i.f(16, 9), 0, 0),
        _ => {
            let cmpx = name.starts_with("v_cmpx");
            if !(i.f(7, 0) == 106 || cmpx && c.tree || i.f(7, 0) < 104) || i.f(15, 15) != 0 || i.f(14, 11) != 0 {
                return refuse(format!("{name} into s{} (only VCC is lifted)", i.f(7, 0)));
            }
            (i.f(40, 32), i.f(49, 41), i.f(10, 8), i.f(63, 61))
        }
    };
    let parts: Vec<&str> = name.split('_').collect();
    // V_CMPX (guide 12.6): the result goes to EXEC: per thread, the thread's act bit (tree
    // mode, active code only).
    let cmpx = parts.get(1) == Some(&"cmpx");
    if parts.len() != 4 || !(parts[1] == "cmp" || cmpx && c.tree) {
        return refuse(format!("{name} not lifted yet"));
    }
    // Lane H: the sources are read before the destination becomes a mask (it may be one of them).
    let (a, b) = (c.src(s0, i.lit)?, c.src(s1, i.lit)?);
    let (a, b) = if sd { (sdwa_sel(&a, i.f(50, 48), i.f(51, 51) == 1)?, sdwa_sel(&b, i.f(58, 56), i.f(59, 59) == 1)?) } else { (a, b) };
    let dst = if cmpx {
        "act_".to_string()
    } else if sd && i.f(47, 47) == 1 && i.f(46, 40) != 106 {
        let r = i.f(46, 40);
        set_mask(c, r)?;
        format!("m{r}")
    } else if i.enc == Enc::Vop3 && i.f(7, 0) != 106 {
        let r = i.f(7, 0);
        set_mask(c, r)?;
        format!("m{r}")
    } else {
        "vcc_l".to_string()
    };
    let (op, ty) = (parts[2], parts[3]);
    if ty == "f16" && op == "class" && matches!(s0, 240..=248) {
        return refuse(format!("{name} with an inline float constant (f16 value)"));
    }
    if (abs | neg) != 0 && ty != "f32" {
        return refuse(format!("{name} with modifiers"));
    }
    let (fa, fb) = (fmod(&a, abs & 1 == 1, neg & 1 == 1), fmod(&b, abs >> 1 & 1 == 1, neg >> 1 & 1 == 1));
    let e = match (ty, op) {
        (_, "f") => "false".to_string(),
        (_, "t" | "tru") => "true".to_string(),
        ("f32", "lt") => format!("({fa} < {fb})"),
        ("f32", "eq") => format!("({fa} == {fb})"),
        ("f32", "le") => format!("({fa} <= {fb})"),
        ("f32", "gt") => format!("({fa} > {fb})"),
        ("f32", "lg") => format!("({fa} < {fb} || {fa} > {fb})"),
        ("f32", "ge") => format!("({fa} >= {fb})"),
        ("f32", "o") => format!("(!isnan({fa}) && !isnan({fb}))"),
        ("f32", "u") => format!("(isnan({fa}) || isnan({fb}))"),
        ("f32", "nge") => format!("!({fa} >= {fb})"),
        ("f32", "nlg") => format!("!({fa} < {fb} || {fa} > {fb})"),
        ("f32", "ngt") => format!("!({fa} > {fb})"),
        ("f32", "nle") => format!("!({fa} <= {fb})"),
        ("f32", "neq") => format!("!({fa} == {fb})"),
        ("f32", "nlt") => format!("!({fa} < {fb})"),
        ("f32", "class") => format!("amd_class32({a}, {b})"),
        ("f16", "class") => format!("amd_class16({a} & 0xffffu, {b})"),
        ("i32" | "u32", _) => {
            let (x, y) = if ty == "i32" { (format!("asint({a})"), format!("asint({b})")) } else { (a.clone(), b.clone()) };
            let o = match op {
                "lt" => "<",
                "eq" => "==",
                "le" => "<=",
                "gt" => ">",
                "ne" => "!=",
                "ge" => ">=",
                _ => return refuse(format!("{name} not lifted yet")),
            };
            format!("({x} {o} {y})")
        }
        _ => return refuse(format!("{name} not lifted yet")),
    };
    if dst == "vcc_l" {
        use_vcc(c);
    }
    writeln!(c.body, "    {dst} = {e};").unwrap();
    Ok(())
}

fn use_vcc(c: &mut Ctx) {
    if !c.vcc {
        c.vcc = true;
        writeln!(c.pre, "    bool vcc_l = false;").unwrap();
    }
}

/// Register r (and its pair half in wave64) now holds this thread's bit of a lane mask: `m{r}`.
fn set_mask(c: &mut Ctx, r: u32) -> Result<(), String> {
    if r >= 104 || c.w64 && r % 2 == 1 {
        return refuse(format!("a lane mask into s{r}"));
    }
    // The pair's high half too (wave64; in straight-line code the size may be unknown).
    clobber(c, r)?;
    c.written_s.remove(&r);
    // Lane H: a wave32 compute program's mask is one register; the next keeps its value.
    if c.wave != 32 {
        clobber(c, r + 1)?;
        c.written_s.remove(&(r + 1));
    }
    if c.masks.insert(r) {
        let decl = format!("    bool m{r} = false;");
        if !c.pre.contains(&decl) {
            writeln!(c.pre, "{decl}").unwrap();
        }
    }
    Ok(())
}

/// TBUFFER_LOAD_FORMAT_X..XYZW through a vertex-buffer slot (RDNA 2 guide 13.6 MTBUF fields:
/// DFMT 25:19 in Table 47's numbering; 8.1 linear addressing; Table 35 index range). The element
/// is converted per its format; components the format lacks read 0 (x, y, z) or 1 (w), the
/// canonical expansion of 8.2.5. UNORM is x / (2^n - 1), correctly rounded (inferred).
fn mtbuf(c: &mut Ctx, i: &Inst) -> Result<(), String> {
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
        56 => (4, true),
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
            5 => "(w0_ & 0xffu)".to_string(),
            71 => format!("asuint(f16tof32(w{}_ >> {}u))", k / 2, 16 * (k % 2)),
            29 => format!("asuint(f16tof32(w0_ >> {}u))", 16 * k),
            20 | 22 => "w0_".to_string(),
            _ => format!("w{k}_"),
        }
    };
    let Some(Sym::VbDesc(slot, 0)) = c.sym.get(&srsrc).copied() else {
        return refuse(format!("{name} through s{srsrc}, not a vertex-buffer slot"));
    };
    c.vslots.insert(slot);
    if !idxen {
        return refuse(format!("{name} from a vertex buffer without an index"));
    }
    let idx = c.src(256 + vaddr, None)?;
    let mut off = format!("{off12}u");
    if offen {
        off = format!("{off} + {}", c.src(256 + vaddr + 1, None)?);
    }
    if soff != 0x7d {
        off = format!("{off} + {}", c.src(soff, None)?);
    }
    // Dwords the element needs: 1 for formats up to 4 bytes, else one per 32-bit component
    // (16_16_16_16 is two).
    let words = match dfmt {
        71 | 64 => 2,
        74 => 3,
        77 => 4,
        _ => 1,
    };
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

/// Interpolation: attribute N becomes input ATTR{N} (interpolated) or ATTRFLAT{N} (read with
/// v_interp_mov from the provoking vertex). The weights must be persp_center in v0/v1.
fn vintrp(c: &mut Ctx, i: &Inst, weights_ok: bool) -> Result<(), String> {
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
fn ngg_msg(c: &mut Ctx, i: &Inst) -> Result<(), String> {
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
fn interp_f16(c: &mut Ctx, i: &Inst) -> Result<(), String> {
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

fn export(c: &mut Ctx, i: &Inst, stage: u32) -> Result<(), String> {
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

pub(super) const PKRTZ: &str = "// f32 pair to f16 pair, rounding toward zero; fp32 denormals are flushed (float mode)\n\
uint f16rtz(uint x) {\n\
    uint s = (x >> 16) & 0x8000u, e = (x >> 23) & 0xffu, m = x & 0x7fffffu;\n\
    if (e == 0xffu) return s | (m != 0u ? 0x7e00u : 0x7c00u);\n\
    if (e == 0u) return s;\n\
    int h = int(e) - 127 + 15;\n\
    if (h >= 31) return s | 0x7bffu;\n\
    if (h <= 0) { uint sh = uint(14 - h); return sh > 24u ? s : s | ((m | 0x800000u) >> sh); }\n\
    return s | (uint(h) << 10) | (m >> 13);\n\
}\n\
uint pkrtz(uint a, uint b) { return f16rtz(a) | (f16rtz(b) << 16); }\n\
// f32 to f16, round to nearest even; f16 denormals kept, fp32 denormals are already flushed.\n\
uint f16rne(uint x) {\n\
    uint s = (x >> 16) & 0x8000u, e = (x >> 23) & 0xffu, m = (x & 0x7fffffu) | 0x800000u;\n\
    if (e == 0xffu) return s | ((x & 0x7fffffu) != 0u ? 0x7e00u : 0x7c00u);\n\
    if (e == 0u) return s;\n\
    int h = int(e) - 112;\n\
    if (h >= 31) return s | 0x7c00u;\n\
    uint sh = h > 0 ? 13u : uint(14 - h);\n\
    if (sh > 24u) return s;\n\
    uint q = m >> sh, rem = m & ((1u << sh) - 1u), hf = 1u << (sh - 1u);\n\
    if (rem > hf || (rem == hf && (q & 1u) != 0u)) q += 1u;\n\
    return h > 0 ? s | ((uint(h) << 10) + q - 0x400u) : s | q;\n\
}\n\
// Bit-field extracts (RDNA 2 guide, S_BFE/V_BFE): width 0 gives 0, width >= 32 the rest.\n\
uint bfe_u(uint x, uint off, uint width) { if (width == 0u) return 0u; uint v = x >> off; return width >= 32u ? v : v & ((1u << width) - 1u); }\n\
uint bfe_i(uint x, uint off, uint width) { if (width == 0u) return 0u; if (width >= 32u) return asuint(asint(x) >> off); uint v = bfe_u(x, off, width); uint s = 32u - width; return asuint(asint(v << s) >> s); }\n\
float ftz(float x) { return abs(x) < 1.17549435e-38f ? asfloat(asuint(x) & 0x80000000u) : x; }\n\
// V_FMA_F32: one rounding. On the card mad() (DXIL FMad, fused by the driver: proven by the
// reference check run on the card, REF_CARD=1). WARP does not fuse FMad, so the WARP check
// compiles with -DEXACT_FMA: the product exact in double; when the double sum lands on a float
// tie that the exact sum is not on (its TwoSum error is not 0), it is moved one double ulp
// toward the exact value before the float rounding (fp32 denormals flushed in and out).\n\
#ifdef EXACT_FMA\n\
float fmaf(float a, float b, float c) {\n\
    a = ftz(a); b = ftz(b); c = ftz(c);\n\
    double p = (double)a * (double)b, dc = (double)c, sm = p + dc, bb = sm - p;\n\
    double e = (p - (sm - bb)) + (dc - bb);\n\
    uint lo, hi; asuint(sm, lo, hi);\n\
    if (e != 0.0 && (lo & 0x1fffffffu) == 0x10000000u) { lo = ((e > 0.0) == (sm > 0.0)) ? lo + 1u : lo - 1u; sm = asdouble(lo, hi); }\n\
    return ftz((float)sm);\n\
}\n\
#else\n\
#define fmaf(a, b, c) mad(a, b, c)\n\
#endif\n\
// V_FMA_MIXLO/HI_F16: the exact a * b + c rounded once to f16. The double sum and its TwoSum
// error give the exact value; rounding it toward zero to f32 and setting the last bit when inexact
// (round to odd, 24 bits >= 11 + 2) makes the f16 rounding the single one.\n\
uint amd_fma_f16(float a, float b, float c) {\n\
    a = ftz(a); b = ftz(b); c = ftz(c);\n\
    double p = (double)a * (double)b, dc = (double)c, sm = p + dc, bb = sm - p;\n\
    double e = (p - (sm - bb)) + (dc - bb);\n\
    float f = (float)sm;\n\
    if (abs((double)f) > abs(sm) || ((double)f == sm && e != 0.0 && ((e > 0.0) != (sm > 0.0)))) f = asfloat(asuint(f) - 1u);\n\
    if ((double)f != sm || e != 0.0) f = asfloat(asuint(f) | 1u);\n\
    return f16rne(asuint(f));\n\
}\n\
// V_CMP_CLASS (guide 12.6): bit 0 signaling NaN, 1 quiet NaN, 2 -inf, 3 -normal, 4 -denormal,
// 5 -0, 6 +0, 7 +denormal, 8 +normal, 9 +inf; tested on the raw bits.\n\
bool amd_class(uint s, uint e, uint f, uint emax, uint quiet, uint m) {\n\
    uint k;\n\
    if (e == emax) k = f != 0u ? ((f & quiet) != 0u ? 1u : 0u) : (s != 0u ? 2u : 9u);\n\
    else if (e == 0u) k = f == 0u ? (s != 0u ? 5u : 6u) : (s != 0u ? 4u : 7u);\n\
    else k = s != 0u ? 3u : 8u;\n\
    return (m >> k & 1u) != 0u;\n\
}\n\
bool amd_class32(uint x, uint m) { return amd_class(x >> 31, (x >> 23) & 0xffu, x & 0x7fffffu, 0xffu, 0x400000u, m); }\n\
bool amd_class16(uint x, uint m) { return amd_class((x >> 15) & 1u, (x >> 10) & 0x1fu, x & 0x3ffu, 0x1fu, 0x200u, m); }\n\
// 32 bits starting at any byte address of a raw view (vertex data need not be dword aligned).\n\
uint vb_bytes(ByteAddressBuffer b, uint a) { uint s = (a & 3u) * 8u; uint lo = b.Load(a & ~3u); if (s == 0u) return lo; return (lo >> s) | (b.Load((a & ~3u) + 4u) << (32u - s)); }\n\
uint amd_cvt_i32(float x) { return isnan(x) ? 0u : x >= 2147483648.0f ? 0x7fffffffu : x < -2147483648.0f ? 0x80000000u : asuint((int)x); }\n\
uint amd_cvt_u32(float x) { return isnan(x) ? 0u : x >= 4294967296.0f ? 0xffffffffu : x <= 0.0f ? 0u : (uint)x; }\n\
// Typed buffer element (DXGI format f at byte a; D3D's conversions: UNORM x / (2^n - 1), SNORM
// max(x / (2^(n-1) - 1), -1), FLOAT16 widened), then the view's component mapping (3 bits per
// component: 0-3 a channel, 4 zero, 5 one). Missing channels read 0, 0, 0, 1.\n\
uint amd_un(uint x, uint n) { return asuint((float)(x & ((1u << n) - 1u)) / (float)((1u << n) - 1u)); }\n\
uint amd_sn(uint x, uint n) { int v = asint(x << (32u - n)) >> (32u - n); return asuint(max((float)v / (float)((1u << (n - 1u)) - 1u), -1.0f)); }\n\
uint amd_si(uint x, uint n) { return asuint(asint(x << (32u - n)) >> (32u - n)); }\n\
uint amd_f1x(uint x, uint m) { uint e = (x >> m) & 31u, f = x & ((1u << m) - 1u); if (e == 31u) return f != 0u ? 0x7fc00000u : 0x7f800000u; if (e == 0u) return asuint((float)f * exp2(-14.0f - (float)m)); return ((e + 112u) << 23) | (f << (23u - m)); }\n\
uint4 amd_fmt(ByteAddressBuffer b, uint a, uint f, uint map) {\n\
    uint w0 = vb_bytes(b, a), w1 = 0u, w2 = 0u, w3 = 0u;\n\
    uint4 r = uint4(0u, 0u, 0u, 0x3f800000u);\n\
    bool ints = false;\n\
    if (f >= 2u && f <= 4u) { w1 = vb_bytes(b, a + 4u); w2 = vb_bytes(b, a + 8u); w3 = vb_bytes(b, a + 12u); r = uint4(w0, w1, w2, w3); ints = f != 2u; }\n\
    else if (f >= 6u && f <= 8u) { w1 = vb_bytes(b, a + 4u); w2 = vb_bytes(b, a + 8u); r.xyz = uint3(w0, w1, w2); ints = f != 6u; }\n\
    else if (f >= 16u && f <= 18u) { w1 = vb_bytes(b, a + 4u); r.xy = uint2(w0, w1); ints = f != 16u; }\n\
    else if (f >= 41u && f <= 43u) { r.x = w0; ints = f != 41u; }\n\
    else if (f >= 10u && f <= 14u) { w1 = vb_bytes(b, a + 4u); uint4 h = uint4(w0 & 0xffffu, w0 >> 16, w1 & 0xffffu, w1 >> 16);\n\
        if (f == 10u) r = uint4(asuint(f16tof32(h.x)), asuint(f16tof32(h.y)), asuint(f16tof32(h.z)), asuint(f16tof32(h.w)));\n\
        else if (f == 11u) r = uint4(amd_un(h.x, 16u), amd_un(h.y, 16u), amd_un(h.z, 16u), amd_un(h.w, 16u));\n\
        else if (f == 12u) { r = h; ints = true; }\n\
        else if (f == 13u) r = uint4(amd_sn(h.x, 16u), amd_sn(h.y, 16u), amd_sn(h.z, 16u), amd_sn(h.w, 16u));\n\
        else { r = uint4(amd_si(h.x, 16u), amd_si(h.y, 16u), amd_si(h.z, 16u), amd_si(h.w, 16u)); ints = true; } }\n\
    else if (f >= 34u && f <= 38u) { uint2 h = uint2(w0 & 0xffffu, w0 >> 16);\n\
        if (f == 34u) r.xy = uint2(asuint(f16tof32(h.x)), asuint(f16tof32(h.y)));\n\
        else if (f == 35u) r.xy = uint2(amd_un(h.x, 16u), amd_un(h.y, 16u));\n\
        else if (f == 36u) { r.xy = h; ints = true; }\n\
        else if (f == 37u) r.xy = uint2(amd_sn(h.x, 16u), amd_sn(h.y, 16u));\n\
        else { r.xy = uint2(amd_si(h.x, 16u), amd_si(h.y, 16u)); ints = true; } }\n\
    else if (f >= 54u && f <= 59u && f != 55u) { uint h = w0 & 0xffffu;\n\
        if (f == 54u) r.x = asuint(f16tof32(h)); else if (f == 56u) r.x = amd_un(h, 16u); else if (f == 57u) { r.x = h; ints = true; }\n\
        else if (f == 58u) r.x = amd_sn(h, 16u); else { r.x = amd_si(h, 16u); ints = true; } }\n\
    else if ((f >= 28u && f <= 32u && f != 29u) || f == 87u) { uint4 q = uint4(w0 & 0xffu, (w0 >> 8) & 0xffu, (w0 >> 16) & 0xffu, w0 >> 24);\n\
        if (f == 87u) q = q.zyxw;\n\
        if (f == 28u || f == 87u) r = uint4(amd_un(q.x, 8u), amd_un(q.y, 8u), amd_un(q.z, 8u), amd_un(q.w, 8u));\n\
        else if (f == 30u) { r = q; ints = true; }\n\
        else if (f == 31u) r = uint4(amd_sn(q.x, 8u), amd_sn(q.y, 8u), amd_sn(q.z, 8u), amd_sn(q.w, 8u));\n\
        else { r = uint4(amd_si(q.x, 8u), amd_si(q.y, 8u), amd_si(q.z, 8u), amd_si(q.w, 8u)); ints = true; } }\n\
    else if (f >= 49u && f <= 52u) { uint2 q = uint2(w0 & 0xffu, (w0 >> 8) & 0xffu);\n\
        if (f == 49u) r.xy = uint2(amd_un(q.x, 8u), amd_un(q.y, 8u)); else if (f == 50u) { r.xy = q; ints = true; }\n\
        else if (f == 51u) r.xy = uint2(amd_sn(q.x, 8u), amd_sn(q.y, 8u)); else { r.xy = uint2(amd_si(q.x, 8u), amd_si(q.y, 8u)); ints = true; } }\n\
    else if (f >= 61u && f <= 64u) { uint q = w0 & 0xffu;\n\
        if (f == 61u) r.x = amd_un(q, 8u); else if (f == 62u) { r.x = q; ints = true; } else if (f == 63u) r.x = amd_sn(q, 8u); else { r.x = amd_si(q, 8u); ints = true; } }\n\
    else if (f == 24u) r = uint4(amd_un(w0, 10u), amd_un(w0 >> 10, 10u), amd_un(w0 >> 20, 10u), amd_un(w0 >> 30, 2u));\n\
    else if (f == 25u) { r = uint4(w0 & 0x3ffu, (w0 >> 10) & 0x3ffu, (w0 >> 20) & 0x3ffu, w0 >> 30); ints = true; }\n\
    else if (f == 26u) r.xyz = uint3(amd_f1x(w0 & 0x7ffu, 6u), amd_f1x((w0 >> 11) & 0x7ffu, 6u), amd_f1x(w0 >> 22, 5u));\n\
    else return uint4(0u, 0u, 0u, 0u);\n\
    uint one = ints ? 1u : 0x3f800000u;\n\
    if (ints && r.w == 0x3f800000u && !(f == 3u || f == 4u || f == 12u || f == 14u || f == 25u || f == 30u || f == 32u)) r.w = 1u;\n\
    uint4 o;\n\
    [unroll] for (uint i = 0u; i < 4u; i++) { uint s = (map >> (3u * i)) & 7u; o[i] = s < 4u ? r[s] : s == 5u ? one : 0u; }\n\
    return o;\n\
}\n";

pub fn lift(key: &str, p: &Program) -> Result<Lifted, String> {
    lift_with(key, p, &Env::default())
}

/// Separates a refusal from the tree walk's own reason.
pub const TREE_WHY: &str = " [tree: ";
/// Separates the refusals of one program (the straight walk records every one it meets; the
/// tree walk stops at its first).
pub const ALSO: &str = " ;; ";

pub fn lift_with(key: &str, p: &Program, env: &Env) -> Result<Lifted, String> {
    // Mesh programs are cut at their barriers on the structurer's tree (lane G).
    if p.stage == NGG {
        return lift_mode(key, p, env, true);
    }
    match lift_mode(key, p, env, false) {
        Ok(l) => Ok(l),
        Err(e) => {
            // Control flow beyond forward scalar branches: lane A's structurer (tree mode).
            // Only where the straight walk stopped at control flow (the structurer is slow).
            let cf = ["exec", "branch", "vcc", "SCC", "v_cmpx", "special register 126", "special register 106", "only VCC", "s_endpgm"];
            if !cf.iter().any(|w| e.contains(w)) {
                return Err(e);
            }
            let Ok(code) = isa::decode(&p.code) else { return Err(e) };
            if !code.iter().any(|i| crate::structure::ops::branch(i).is_some() || crate::structure::ops::writes_exec(i)) {
                return Err(e);
            }
            // The tree walk's refusal for this program and this build of the crate, remembered
            // (the structurer is the slow part, and it runs again for every program it accepts).
            let tk = key.bytes().map(u32::from).chain(p.code.chunks(4).map(|w| u32::from_le_bytes([w[0], w[1], *w.get(2).unwrap_or(&0), *w.get(3).unwrap_or(&0)])))
                .fold(0x84222325cbf29ce4u64, |h, w| (h ^ w as u64).wrapping_mul(0x100000001b3));
            let tc = &caches()[1];
            let tree = match tc.get(tk) {
                Some(t) => Err(t),
                None => lift_mode(key, p, env, true).inspect_err(|t| tc.put(tk, t)),
            };
            match tree {
                Ok(l) => Ok(l),
                // Why the tree walk did not take it, after TREE_WHY (its own column in lift.tsv).
                Err(t) if t.starts_with("structure: ") || t.starts_with("STRUCTURE-NONE") => Err(format!("{e}{TREE_WHY}{}", t.lines().next().unwrap_or(""))),
                Err(t) => Err(t),
            }
        }
    }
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
fn pixel_prologue(c: &mut Ctx, env: &Env, code: &[Inst], weights_ok: bool) -> Result<(), String> {
    if code.iter().any(|i| i.name().is_some_and(|n| n.starts_with("v_interp") && n.ends_with("f16"))) {
        if !weights_ok {
            return refuse("f16 interpolation with inputs other than persp_center ones");
        }
        c.bary = true;
        for (k, comp) in [(0, "y"), (1, "z")] {
            let d = c.vdst(k);
            writeln!(c.body, "    {d} = asuint(bary_.{comp});").unwrap();
        }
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
            if m & 3 != 0 {
                c.fixed = Some(r);
            }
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

/// Vertex entry registers.
// A vertex program whose container declares SV_VertexID (PSV semantic kind 1) reads it in
// v0: the console code was compiled from that input, so v0 holds its value.
// Legacy vertex programs (D-05, inferred, ledger X-418/X-419): v0 = the vertex index (0, 1, 2..
// for Draw, the raw index for DrawIndexed: SV_VertexID as measured on WARP by lane B); s[0:1]
// = the table of 16-byte vertex-buffer descriptors, one per input slot; s2 = the start vertex
// (Draw) or base vertex (DrawIndexed): SV_StartVertexLocation (SM 6.8; lane B measured both on
// WARP and the 3080).
fn vertex_prologue(c: &mut Ctx, env: &Env, code: &[Inst]) -> Result<(), String> {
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
fn compute_prologue(c: &mut Ctx, p: &Program, env: &Env) -> Result<[u32; 3], String> {
    let nt = env.numthreads.ok_or("compute program without a thread-group size (PSV0)")?;
    let b = p.extra.first().filter(|b| b.len() >= 28).ok_or("compute program without its dispatch blob")?;
    let w = |k: usize| u32::from_le_bytes(b[4 * k..4 * k + 4].try_into().unwrap());
    let (r1, r2) = (w(5), w(6));
    if p.stage == COMPUTE {
        compute::setup(c, r2);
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

fn lift_mode(key: &str, p: &Program, env: &Env, tree: bool) -> Result<Lifted, String> {
    if p.stage != PIXEL && p.stage != VERTEX && p.stage != COMPUTE && p.stage != NGG {
        return refuse(format!("stage {} is not in slice 1", crate::census::STAGES[p.stage as usize]));
    }
    let code = isa::decode(&p.code).map_err(|e| format!("decode: {}", e.why))?;
    let mut c = Ctx { body: String::new(), written_v: BTreeSet::new(), written_s: BTreeSet::new(), outs: Vec::new(), max_v: 0, max_s: 0, exec_saves: BTreeSet::new(),
        sym: HashMap::new(), bindings: Vec::new(), tables: Vec::new(), decls: Vec::new(), cb_tables: Vec::new(), views: Vec::new(), view_list: Vec::new(), vslots: BTreeSet::new(), attrs: Default::default(), p1: HashMap::new(), scc: false,
        konst: HashMap::new(), cond: Vec::new(), params: Vec::new(), pre: String::new(), nheap: 0, slot_remap: false, vparams: BTreeSet::new(), half: BTreeSet::new(), exchange: false, statics: Vec::new(), group: 0, wave: 0, vcc: false, draw: false, scc_junk: false, fixed: None, iid: false, bary: false, word_ok: false, pos_used: false, tree: false, lane_depth: 0, facts: false, depth: 0, masks: BTreeSet::new(), lane_scc: BTreeSet::new(), uni: BTreeSet::new(), never_skip: false, votes: BTreeSet::new(), wave_scc: BTreeSet::new(), wave_any_at: BTreeSet::new(), w64: false, cur: 0, off: 0, low_ok: false, errs: Vec::new(), dead: BTreeSet::new(), stage: p.stage, snapped: BTreeSet::new(), ngg: None, gl: Default::default(), h: Default::default() };
    let lay = layout::parse(&p.layout);
    if let Some(rs) = &env.rootsig {
        c.tables = rs.params.iter().filter_map(|x| if let Param::Table { space, ranges } = x { Some((*space, ranges.clone())) } else { None }).collect();
        // lane C: one start per view table (sampler-only tables have none), in parameter order.
        c.cb_tables = (0..c.tables.len()).filter(|&x| !c.tables[x].1.iter().all(|r| r.0 == Range::Sampler)).collect();
        if let Some(base) = layout::table_base(p.stage) {
            for b in &lay.bindings {
                c.sym.insert(base + b.table, Sym::Table(b.table));
            }
        }
        c.bindings = lay.bindings.clone();
        c.params = rs.params.clone();
        c.statics = rs.samplers.clone();
        // Root descriptors (layout kind 0x100): the 64-bit address of the root SRV or UAV whose
        // register is w3, in user registers base + byte 2 of w5 and the next.
        // A parameter's first user register: the sizes of the parameters before it (a table one,
        // root constants one per dword, a root descriptor two). The layout records name the
        // parameter by index (w5 byte 2; lane X, X-541..543: the index in all 13,022 constant
        // records, the register offset in only 590).
        let size = |x: &Param| match x { Param::Table { .. } => 1, Param::Constants { num, .. } => *num, _ => 2 };
        let first = |idx: usize| rs.params[..idx.min(rs.params.len())].iter().map(size).sum::<u32>();
        if let Some(base) = layout::table_base(p.stage) {
            for w in lay.other.iter().filter(|w| w[1] == 0x100) {
                let m: Vec<usize> = rs.params.iter().enumerate().filter(|(_, x)| matches!(x, Param::Srv { reg, .. } | Param::Uav { reg, .. } if *reg == w[3])).map(|(k, _)| k).collect();
                let [pi] = m[..] else { return refuse(format!("root descriptor record for register {}: {} root parameters match", w[3], m.len())) };
                if (w[5] >> 16 & 0xff) as usize != pi {
                    return refuse(format!("root descriptor record for register {} names parameter {}, the register is parameter {pi}", w[3], w[5] >> 16 & 0xff));
                }
                let r = base + first(pi);
                c.sym.insert(r, Sym::Root(pi as u32, 0));
                c.sym.insert(r + 1, Sym::Root(pi as u32, 1));
            }
            // Directly indexed heaps (root flags 0x400 views, 0x800 samplers): their 32-bit
            // pointers follow the root parameters' user registers (a table takes one, root
            // constants one per dword, a root descriptor two), the view heap first. Fitted on
            // the corpus: the indexed loads of every graphics stage come from these registers.
            let mut r = base + first(rs.params.len());
            for (bit, samp) in [(0x400, false), (0x800, true)] {
                if rs.flags & bit != 0 {
                    c.sym.entry(r).or_insert(Sym::Heap(samp));
                    r += 1;
                }
            }
            // The first SGPR after the user data (lane X, X-541: U = base + parameters + heaps).
            if p.stage == PIXEL {
                c.sym.entry(r).or_insert(Sym::PrimMask);
            }
        }
        // Root constants arrive in user registers: dword j of root constant bR in base + off + j.
        if let Some(base) = layout::table_base(p.stage) {
            for &(reg, idx) in &lay.constants {
                let Some(&Param::Constants { reg: r0, num }) = rs.params.get(idx as usize) else {
                    return refuse(format!("root constants b{reg}: parameter {idx} is not root constants"));
                };
                if r0 != reg {
                    return refuse(format!("root constants b{reg}: parameter {idx} is b{r0}"));
                }
                let off = first(idx as usize);
                let names: Vec<String> = (0..num).map(|j| format!("rc{reg}_{j}")).collect();
                c.decls.push(format!("cbuffer rc{reg} : register(b{reg}, space0) {{ uint {}; }};", names.join(", ")));
                for j in 0..num {
                    let r = base + off + j;
                    c.sym.remove(&r);
                    c.written_s.insert(r);
                    c.max_s = c.max_s.max(r);
                    writeln!(c.body, "    s{r} = rc{reg}_{j};").unwrap();
                }
            }
        }
    }
    // persp_center in v0/v1 is the first block when the container's pixel inputs are only
    // linear or constant: no sample or centroid block comes before it. SV_Position (PSV kind
    // 3) is allowed: the position blocks come after every interpolation block.
    let weights_ok = env.psv_inputs.as_ref().is_some_and(|ins| ins.iter().all(|x| (x.kind == 0 && matches!(x.interpolation, 1 | 2)) || x.kind == 3));
    // The stage's launch state: what its entry registers hold (one function per stage).
    let numthreads = match p.stage {
        PIXEL => { pixel_prologue(&mut c, env, &code, weights_ok)?; None }
        VERTEX => { vertex_prologue(&mut c, env, &code)?; None }
        _ => Some(compute_prologue(&mut c, p, env)?),
    };
    if p.stage == NGG {
        let nt = env.numthreads.ok_or("mesh program without a thread-group size (PSV0)")?;
        let [v, pr, topo] = env.mesh.ok_or("mesh program without its output limits (PSV0)")?;
        c.ngg = Some(crate::ngg::emit::State::new(nt[0] * nt[1] * nt[2], v, pr, topo)?);
    }
    let vid = p.stage == VERTEX;
    let mut ended = false;
    let mut ops = BTreeSet::new();
    if tree {
        for i in &code {
            ops.insert(i.name().ok_or_else(|| format!("{:?} opcode {} (undocumented)", i.enc, i.op))?);
        }
        tree_body(&mut c, &code, p.stage, weights_ok)?;
        ended = true;
    }
    for i in code.iter().filter(|_| !tree) {
        c.off = i.off;
        if ended {
            return c.stop("code after s_endpgm");
        }
        let name = i.name().ok_or_else(|| format!("{:?} opcode {} (undocumented)", i.enc, i.op));
        let name = match name { Ok(n) => n, Err(e) => { c.refused(i, e); continue } };
        if i.via_pc {
            return c.stop("code reached by computed jump");
        }
        ops.insert(name);
        // Close the if blocks of forward branches that land here.
        while c.cond.last() == Some(&i.off) {
            c.cond.pop();
            writeln!(c.body, "    }}").unwrap();
        }
        if c.cond.last().is_some_and(|&t| t < i.off) {
            return c.stop("a branch into the middle of an instruction");
        }
        writeln!(c.body, "#line {} \"console\"", i.off / 4 + 1).unwrap();
        match i.enc {
            Enc::Vintrp if !c.cond.is_empty() => return c.stop("interpolation inside a branch"),
            Enc::Sopp => match name {
                "s_endpgm" if !c.cond.is_empty() => return c.stop("s_endpgm inside a branch"),
                "s_endpgm" => ended = true,
                "s_sendmsg" if p.stage == NGG => ngg_msg(&mut c, i)?,
                // A forward scalar branch skips to its target: the code between is an if block.
                // RDNA 2 guide 12.5 SOPP: PC = PC + signext(SIMM16 * 4) + 4 when SCC is 0 / 1.
                "s_cbranch_scc0" | "s_cbranch_scc1" => {
                    if !c.scc || c.scc_junk {
                        return c.stop(format!("{name} before SCC is set (or set by a descriptor op)"));
                    }
                    let t = (i.off as i64 + 4 + 4 * (i.w[0] as u16 as i16 as i64)) as u32;
                    if t <= i.off || c.cond.last().is_some_and(|&o| t > o) {
                        return c.stop(format!("{name}: a backward or crossing branch"));
                    }
                    writeln!(c.body, "    if (scc {} 0u) {{", if name == "s_cbranch_scc1" { "==" } else { "!=" }).unwrap();
                    c.cond.push(t);
                }
                "s_nop" | "s_waitcnt" | "s_inst_prefetch" | "s_clause" | "s_setprio" | "s_waitcnt_depctr" => {}
                "s_barrier" => {
                    if let Err(e) = compute::barrier(&mut c) {
                        c.refused(i, e);
                    }
                }
                _ => return c.stop(format!("{name}")),
            },
            _ => match compute::wave_inst(&mut c, i, crate::structure::Act::On).and_then(|w| if w { Ok(()) } else { step(&mut c, i, p.stage, weights_ok) }) {
                Err(e) => c.refused(i, e),
                Ok(()) if !c.dead.is_empty() => {
                    for x in crate::structure::regs::regs(i).1 {
                        c.dead.remove(&x);
                    }
                }
                Ok(()) => {}
            },
        }
    }
    if !c.errs.is_empty() {
        return Err(c.errs.join(ALSO));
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
    h.push_str(compute::VALU_HELPERS);
    if !c.decls.is_empty() || !c.views.is_empty() {
        writeln!(h, "ByteAddressBuffer lane_c_rem : register(t0, space{LANE_C_SPACE});").unwrap();
        writeln!(h, "cbuffer lane_c_starts : register(b0, space{LANE_C_SPACE}) {{ uint4 lane_c_start4[{}]; }};", c.cb_tables.len().div_ceil(4).max(1)).unwrap();
        writeln!(h, "#define lane_c_start(k) lane_c_start4[(k) / 4][(k) % 4]").unwrap();
        for d in &c.decls {
            writeln!(h, "{d}").unwrap();
        }
    }
    if c.facts {
        // Lane C's view facts, 8 words per host slot: buffers [1, element bytes, elements, bytes,
        // DXGI format, component mapping, flags, 0].
        writeln!(h, "ByteAddressBuffer lane_c_facts : register(t1, space{LANE_C_SPACE});").unwrap();
    }
    if c.slot_remap {
        writeln!(h, "ByteAddressBuffer lane_c_slot : register(t2, space{LANE_C_SPACE});").unwrap();
    }
    if c.draw {
        // Lane C's per-draw constants: per input slot (heap index, byte offset, stride, size).
        writeln!(h, "cbuffer lane_c_draw : register(b1, space{LANE_C_SPACE}) {{ uint4 lane_c_vb[16]; uint lane_c_s2; uint lane_c_v0_bias; uint2 lane_c_pad; }};").unwrap();
    }
    let ngg_ins = c.ngg.as_ref().map(|st| format!("uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID, uint gi : SV_GroupIndex, {}", crate::ngg::emit::params(st)));
    let ins = if let Some(n) = ngg_ins {
        n
    } else if numthreads.is_some() {
        "uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID, uint gi : SV_GroupIndex".to_string()
    } else if vid {
        format!("uint vid : SV_VertexID, int svl : SV_StartVertexLocation{}", if c.iid { ", uint iid : SV_InstanceID" } else { "" })
    } else if c.attrs.is_empty() && !c.pos_used {
        String::new()
    } else {
        // The same order as the vertex side's outputs (SV_Position, then ATTR N and ATTRFLAT N
        // for every N up to the highest read), so the stages link register for register.
        writeln!(h, "struct In {{\n    float4 pos_ : SV_Position;").unwrap();
        for a in 0..c.attrs.keys().last().map_or(0, |l| l + 1) {
            writeln!(h, "    float4 a{a} : ATTR{a};\n    nointerpolation float4 af{a} : ATTRFLAT{a};").unwrap();
        }
        writeln!(h, "}};").unwrap();
        if c.bary { "In i, float3 bary_ : SV_Barycentrics".to_string() } else { "In i".to_string() }
    };
    // Vertex parameters after the position, every N up to the highest (unwritten ones stay 0).
    if let Some(&last) = c.vparams.last() {
        for n in 0..=last {
            c.outs.push((format!("float4 p{n} : ATTR{n};"), format!("p{n}")));
            c.outs.push((format!("nointerpolation float4 pf{n} : ATTRFLAT{n};"), format!("pf{n}")));
        }
    }
    // A pixel program with no colour export (null export only) declares no colour output.
    let void = c.outs.is_empty();
    // Lane H: groupshared memory and helpers (typed image access serves every stage).
    compute::decls(&c, &mut h)?;
    if let Some(st) = &c.ngg {
        mesh::decls(&c, &mut h);
        h.push_str(&crate::ngg::emit::header(st));
        let [x, y, z] = env.numthreads.unwrap();
        writeln!(h, "[numthreads({x}, {y}, {z})]").unwrap();
    }
    if let Some([x, y, z]) = numthreads {
        if c.exchange {
            writeln!(h, "groupshared uint lane_x[{}];", x * y * z).unwrap();
        }
        writeln!(h, "[numthreads({x}, {y}, {z})]").unwrap();
    }
    if void {
        writeln!(h, "void main({ins}) {{").unwrap();
    } else {
        writeln!(h, "struct Out {{").unwrap();
        for (d, _) in &c.outs {
            writeln!(h, "    {d}").unwrap();
        }
        writeln!(h, "}};\nOut main({ins}) {{\n    Out o = (Out)0;").unwrap();
    }
    // Every register up to the highest written (a register can be written as a number and
    // later become a descriptor symbol, so the written set is not the declared set).
    if !c.written_v.is_empty() {
        for v in 0..=c.max_v {
            writeln!(h, "    uint v{v} = 0u;").unwrap();
        }
    }
    for s in 0..=c.max_s {
        writeln!(h, "    uint s{s} = 0u;").unwrap();
    }
    // Declared when any path wrote it (a join can leave c.scc false after one side set it).
    if c.scc || c.body.contains(" scc = ") {
        writeln!(h, "    uint scc = 0u;").unwrap();
    }
    if c.pos_used {
        writeln!(h, "    uint pos_fixed_ = (uint(i.pos_.x) & 0xffffu) | (uint(i.pos_.y) << 16);").unwrap();
    }
    h.push_str(&c.pre);
    if c.tree {
        let end = match p.stage {
            PIXEL if void => "    if (!exp_ || !alive_) discard;\n    return;",
            PIXEL => "    if (!exp_ || !alive_) discard;\n    return o;",
            COMPUTE => "    return;",
            VERTEX => "    return o;",
            NGG => "",
            _ => return refuse(format!("stage {} in tree mode", crate::census::STAGES[p.stage as usize])),
        };
        c.body = c.body.replace("@@END@@", end);
    }
    if let Some(st) = &c.ngg {
        h.push_str(&crate::ngg::emit::prologue(st, "gi"));
        h.push_str(&c.body);
        h.push_str(&crate::ngg::emit::epilogue(st, "gi")?);
        h.push_str("}\n");
    } else {
        h.push_str(&c.body);
        writeln!(h, "{}}}", if void { "" } else { "    return o;\n" }).unwrap();
    }
    let outputs = c.outs.iter().map(|(decl, field)| (field.clone(), decl.clone())).collect();
    // The public surface (lane F's check reads these, not the text).
    let mut registers = Vec::new();
    for line in h.lines().filter(|l| !l.starts_with(' ') && l.contains(" : register(")) {
        let (left, right) = line.split_once(" : register(").unwrap();
        let name = left.split(|ch: char| ch == ' ' || ch == '<' || ch == '>').filter(|x| !x.is_empty()).last().unwrap_or("").to_string();
        let r = right.split(')').next().unwrap_or("");
        let mut it = r.split(',').map(str::trim);
        let first = it.next().unwrap_or("");
        let space = it.next().and_then(|x| x.strip_prefix("space")).and_then(|x| x.parse().ok()).unwrap_or(0);
        let kind = first.chars().next().unwrap_or('?');
        registers.push(Reg { name, kind, reg: first[1..].parse().unwrap_or(0), space });
    }
    let inputs: Vec<(String, String)> = if ins.starts_with("In ") {
        let mut v = vec![("pos_".to_string(), "SV_Position".to_string())];
        for a in 0..c.attrs.keys().last().map_or(0, |l| l + 1) {
            v.push((format!("a{a}"), format!("ATTR{a}")));
            v.push((format!("af{a}"), format!("ATTRFLAT{a}")));
        }
        if c.bary {
            v.push(("bary_".to_string(), "SV_Barycentrics".to_string()));
        }
        v
    } else {
        ins.split(',').filter_map(|x| x.split_once(':')).map(|(l, r)| (l.split_whitespace().last().unwrap_or("").to_string(), r.trim().to_string())).collect()
    };
    Ok(Lifted {
        hlsl: h,
        profile: match p.stage { PIXEL => "ps_6_6", COMPUTE => "cs_6_6", NGG => "ms_6_6", _ => "vs_6_8" },
        ops,
        void,
        outputs,
        inputs,
        registers,
        views: c.view_list.clone(),
        vertex_slots: c.vslots.iter().copied().collect(),
        heap_by_index: c.nheap > 0,
    })
}

/// One instruction other than a scalar branch or stop (SOPP), as either walk runs it.
fn step(c: &mut Ctx, i: &Inst, stage: u32, weights_ok: bool) -> Result<(), String> {
    let name = i.name().unwrap();
    match i.enc {
        Enc::Smem => smem(c, i)?,
        Enc::Vintrp => vintrp(c, i, weights_ok)?,
        Enc::Sopp => return refuse(format!("{name}")),
        Enc::Sopk if matches!(name, "s_waitcnt_vscnt" | "s_waitcnt_vmcnt" | "s_waitcnt_expcnt" | "s_waitcnt_lgkmcnt") => {}
        Enc::Vop3 if name == "v_nop" => {} // carries the program's hash in its fields
        Enc::Vop1 if name == "v_nop" => {}
        Enc::Sop1 | Enc::Sop2 | Enc::Sopk | Enc::Sopc => salu(c, i)?,
        Enc::Vop1 | Enc::Vop2 | Enc::Vop3 => {
            let u = uniform_inputs(c, i);
            valu(c, i)?;
            uniform_after(c, i, u);
            return Ok(());
        }
        Enc::Exp => export(c, i, stage)?,
        Enc::Vopc => vopc(c, i)?,
        Enc::Mubuf => mubuf(c, i)?,
        Enc::Mtbuf => mtbuf(c, i)?,
        Enc::Mimg if name == "image_store" => mimg_store(c, i)?,
        Enc::Mimg if name == "image_load" => mimg_load(c, i)?,
        Enc::Mimg => mimg(c, i, stage)?,
        Enc::Ds if c.ngg.is_some() => mesh::ds(c, i)?,
        Enc::Ds => compute::ds(c, i)?,
        Enc::Flat | Enc::Global | Enc::Scratch => return refuse(format!("memory: {name} (resource layout not lifted yet)")),
        Enc::Vop3p if name.starts_with("v_fma_mix") => fma_mix(c, i)?,
        Enc::Vop3p => compute::vop3p(c, i)?,
    }
    // Any other vector write (loads, interpolation, compares into VGPRs): not known uniform.
    uniform_after(c, i, false);
    Ok(())
}

/// Whether a vector instruction's result is the same in every thread that runs it: it reads
/// only scalar registers, constants and VGPRs already known uniform, takes no other lane's
/// value, and runs in every thread present (not under a lane test or predicate).
fn uniform_inputs(c: &Ctx, i: &Inst) -> bool {
    let name = i.name().unwrap_or("");
    if i.ext != Ext::None || name.contains("lane") || name.contains("mbcnt") || c.tree && c.lane_depth > 0 || !c.cond.is_empty() {
        return false;
    }
    crate::structure::regs::regs(i).0.iter().all(|&r| match r {
        106 | 107 | 126 | 127 | 253 => false,
        // A lane mask held per thread (tree mode's m{r}).
        r if c.masks.contains(&r) || r > 0 && c.masks.contains(&(r - 1)) => false,
        r if r >= 256 => c.uni.contains(&(r - 256)),
        _ => true,
    })
}

/// Record which VGPRs `i` wrote as uniform (`u`) or not.
fn uniform_after(c: &mut Ctx, i: &Inst, u: bool) {
    for r in crate::structure::regs::regs(i).1.into_iter().filter(|&r| r >= 256) {
        if u {
            c.uni.insert(r - 256);
        } else {
            c.uni.remove(&(r - 256));
        }
    }
}

/// An open block or loop of the tree: whether it is a loop, and the scalar state of every
/// break out of it and continue to it.
struct Frame {
    is_loop: bool,
    /// A node of this frame's body broke or continued under a lane test: the rest is divergent.
    diverged: bool,
    breaks: Vec<Snap>,
    conts: Vec<Snap>,
}

/// The scalar state a join must agree on (tree mode): every path into it leaves the same.
#[derive(Clone, PartialEq)]
struct Snap {
    sym: HashMap<u32, Sym>,
    konst: HashMap<u32, u32>,
    masks: BTreeSet<u32>,
    half: BTreeSet<u32>,
    exec_saves: BTreeSet<u32>,
    scc: bool,
    scc_junk: bool,
}

/// The state after a join: what every path agrees on. A register that is a descriptor or a lane
/// mask on one path and something else on another is poisoned (its data counts as unwritten),
/// so any later read is refused; constants that differ are only forgotten (both paths assigned
/// the HLSL variable).
fn merge(c: &mut Ctx, states: &[Snap]) {
    let mut m = states[0].clone();
    let mut poison = BTreeSet::new();
    for x in &states[1..] {
        for (k, v) in m.sym.clone() {
            if x.sym.get(&k) != Some(&v) {
                m.sym.remove(&k);
                poison.insert(k);
            }
        }
        poison.extend(x.sym.keys().filter(|k| m.sym.get(k).is_none()));
        m.konst.retain(|k, v| x.konst.get(k) == Some(v));
        for r in m.masks.clone() {
            if !x.masks.contains(&r) {
                m.masks.remove(&r);
                poison.insert(r);
            }
        }
        poison.extend(x.masks.difference(&m.masks));
        m.half.extend(x.half.iter().copied());
        m.exec_saves.extend(x.exec_saves.iter().copied());
        m.scc &= x.scc;
        m.scc_junk |= x.scc_junk;
    }
    for r in &poison {
        m.sym.remove(r);
        m.masks.remove(r);
        m.konst.remove(r);
    }
    restore(c, &m);
    for r in poison {
        c.written_s.remove(&r);
        c.written_s.remove(&(r + 1));
    }
}

/// The first difference between two states, for a refusal.
fn snap_diff(a: &Snap, b: &Snap) -> String {
    let keys: BTreeSet<u32> = a.sym.keys().chain(b.sym.keys()).copied().collect();
    if let Some(k) = keys.iter().find(|k| a.sym.get(k) != b.sym.get(k)) {
        return format!("s{k}: {:?} / {:?}", a.sym.get(k), b.sym.get(k));
    }
    let keys: BTreeSet<u32> = a.konst.keys().chain(b.konst.keys()).copied().collect();
    if let Some(k) = keys.iter().find(|k| a.konst.get(k) != b.konst.get(k)) {
        return format!("constant s{k}: {:?} / {:?}", a.konst.get(k), b.konst.get(k));
    }
    if a.masks != b.masks {
        return format!("masks {:?} / {:?}", a.masks, b.masks);
    }
    if a.half != b.half || a.exec_saves != b.exec_saves {
        return "half-written or exec copies".to_string();
    }
    format!("scc known {} / {}, junk {} / {}", a.scc, b.scc, a.scc_junk, b.scc_junk)
}

fn snap(c: &Ctx) -> Snap {
    Snap { sym: c.sym.clone(), konst: c.konst.clone(), masks: c.masks.clone(), half: c.half.clone(), exec_saves: c.exec_saves.clone(), scc: c.scc, scc_junk: c.scc_junk }
}

fn restore(c: &mut Ctx, s: &Snap) {
    c.sym = s.sym.clone();
    c.konst = s.konst.clone();
    c.masks = s.masks.clone();
    c.half = s.half.clone();
    c.exec_saves = s.exec_saves.clone();
    c.scc = s.scc;
    c.scc_junk = s.scc_junk;
}

/// Lane A's structurer, with its refusals remembered (process-wide, and on disk when
/// LIFT_STRUCT_CACHE names a file: `save_structure_cache` writes it). The cache is keyed by the
/// code and wave size and void when lane A's structure/ sources change (their hash heads it).
fn structured(code: &[Inst], w64: bool, seeds: u32) -> Result<crate::structure::Structured, String> {
    let key = code.iter().flat_map(|i| i.w.iter().copied()).fold(0xcbf29ce484222325u64 ^ w64 as u64 ^ (seeds as u64) << 1, |h, w| (h ^ w as u64).wrapping_mul(0x100000001b3));
    let c = &caches()[0];
    if let Some(why) = c.get(key) {
        return refuse(why);
    }
    crate::structure::structure(code, w64, seeds).map_err(|e| {
        let why = format!("structure: {}", e.why);
        c.put(key, &why);
        why
    })
}

/// A refusal cache on disk, first line the tag of the code its answers came from (a different
/// tag empties it). [0]: the structurer's refusals, at LIFT_STRUCT_CACHE, tagged by structure/'s
/// sources. [1]: whole tree-mode refusals, at the same path + ".tree", tagged by every source of
/// the crate (build.rs), so any change to the lifter forgets them.
struct RefusalCache {
    tag: u64,
    path: Option<std::path::PathBuf>,
    m: std::sync::Mutex<HashMap<u64, String>>,
}

impl RefusalCache {
    fn open(tag: u64, suffix: &str) -> RefusalCache {
        let path = std::env::var_os("LIFT_STRUCT_CACHE").map(|p| {
            let mut p = p;
            p.push(suffix);
            std::path::PathBuf::from(p)
        });
        let mut m = HashMap::new();
        if let Some(t) = path.as_ref().and_then(|p| std::fs::read_to_string(p).ok()) {
            let mut lines = t.lines();
            if lines.next() == Some(format!("{tag:016x}").as_str()) {
                for l in lines {
                    if let Some((k, why)) = l.split_once(char::from(9)) {
                        if let Ok(k) = u64::from_str_radix(k, 16) {
                            m.insert(k, why.to_string());
                        }
                    }
                }
            }
        }
        RefusalCache { tag, path, m: std::sync::Mutex::new(m) }
    }
    fn get(&self, k: u64) -> Option<String> {
        self.m.lock().unwrap().get(&k).cloned()
    }
    /// Remembered, and appended at once so an interrupted census keeps what it found.
    fn put(&self, k: u64, why: &str) {
        let why = why.replace([char::from(9), char::from(10)], " ");
        let mut m = self.m.lock().unwrap();
        m.insert(k, why.clone());
        if let Some(p) = &self.path {
            use std::io::Write as _;
            let fresh = !p.exists();
            if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(p) {
                if fresh {
                    let _ = writeln!(f, "{:016x}", self.tag);
                }
                let _ = writeln!(f, "{k:016x}{}{why}", char::from(9));
            }
        }
    }
    /// Rewritten with every remembered refusal under the current tag (drops a stale one).
    fn save(&self) {
        let Some(p) = &self.path else { return };
        let m = self.m.lock().unwrap();
        let mut t = format!("{:016x}{}", self.tag, char::from(10));
        for (k, why) in m.iter() {
            writeln!(t, "{k:016x}{}{why}", char::from(9)).unwrap();
        }
        let _ = std::fs::write(p, t);
    }
}

fn structure_tag() -> u64 {
    let src = [
        include_str!("structure/check.rs"),
        include_str!("structure/mod.rs"),
        include_str!("structure/ops.rs"),
        include_str!("structure/region.rs"),
        include_str!("structure/regs.rs"),
        include_str!("structure/sim.rs"),
        include_str!("structure/thread.rs"),
        include_str!("structure/tree.rs"),
    ];
    src.iter().flat_map(|t| t.bytes()).fold(0xcbf29ce484222325u64, |h, b| (h ^ b as u64).wrapping_mul(0x100000001b3))
}

fn caches() -> &'static [RefusalCache; 2] {
    static C: std::sync::OnceLock<[RefusalCache; 2]> = std::sync::OnceLock::new();
    C.get_or_init(|| [RefusalCache::open(structure_tag(), ""), RefusalCache::open(u64::from_str_radix(env!("SHADER_SRC_HASH"), 16).unwrap(), ".tree")])
}

/// Rewrite the refusal caches (if LIFT_STRUCT_CACHE is set), dropping stale tags.
pub fn save_structure_cache() {
    for c in caches() {
        c.save();
    }
}

/// Tree mode: lane A's structurer (structure/, checked lane for lane on synthetic lanes)
/// gives blocks and ifs; exec is this thread's `act_` bit, vcc `vcc_l`, scc of a mask op
/// `scc_l`, a saved mask `m{r}`. Loops, wave-level tests and predicated code (Act::Run) are
/// refused by name for now.
fn tree_body(c: &mut Ctx, code: &[Inst], stage: u32, weights_ok: bool) -> Result<(), String> {
    use crate::structure::{self, Node, Test};
    // Wave size: compute from its dispatch word; graphics from the width of its exec writes
    // (64-bit exec ops only in wave64 code), all of one width or refused. 8 seeds per check
    // (lane A's corpus runs use 6).
    const SEEDS: u32 = 8;
    if stage == COMPUTE {
        c.w64 = c.wave == 64;
    } else {
        let widths: BTreeSet<bool> = code.iter().filter(|i| structure::ops::writes_exec(i) && structure::sim::vmask_dst(i).is_none()).map(structure::ops::wide).collect();
        let [w64] = widths.iter().copied().collect::<Vec<_>>()[..] else { return refuse(format!("structure: exec writes of {} widths", widths.len())) };
        c.w64 = w64;
    }
    // Lane G: in a mesh program each barrier is one place in the tree (activity decided at run
    // time there), so the group cut can put it at the top level.
    let st = if stage == NGG { crate::structure::structure_with(code, c.w64, SEEDS, crate::ngg::group::meets(code)).map_err(|e| format!("structure: {}", e.why))? } else { structured(code, c.w64, SEEDS)? };
    c.tree = true;
    c.lane_scc = st.lane_scc.clone();
    // Lane tests read a register as it stood after an instruction: a copy taken there.
    let mut conds: BTreeMap<usize, BTreeSet<u32>> = BTreeMap::new();
    fn walk(ns: &[Node], f: &mut dyn FnMut(&Node)) {
        for n in ns {
            f(n);
            match n {
                Node::If { then, els, .. } => {
                    walk(then, f);
                    walk(els, f);
                }
                Node::Block(b) | Node::Loop(b) => walk(b, f),
                _ => {}
            }
        }
    }
    let mut wave = !st.wave_votes.is_empty() || !st.wave_scc.is_empty();
    walk(&st.body, &mut |n| match n {
        Node::If { test: Test::Lane(k), .. } => {
            conds.entry(k.at).or_default().insert(k.reg);
        }
        Node::If { test: Test::Wave(k), .. } => {
            // Lane G's mesh path reads the register's copy (mesh::wave).
            if stage == NGG {
                conds.entry(k.at).or_default().insert(k.reg);
            }
            wave = true;
        }
        _ => {}
    });
    // Lane H: compute asks the wave through compute::mask_value (group-shared ballot).
    if !st.mask_data.is_empty() && stage != NGG && stage != COMPUTE {
        return refuse("a lane mask read as data (a ballot, not lifted yet)");
    }
    if stage == NGG {
        mesh::conds(code, &c.lane_scc, &mut conds);
    }
    // Where the wave is asked, the PC wave must give the console's answer. Compute: a PC wave
    // is 32 threads in flat order (inferred, as for exchange), the console's own in wave32;
    // wave64 asks the whole group-shared ballot of its 64 (compute::wave_any). Graphics: the card groups pixels
    // and vertices its own way and leaves helper pixels out of wave operations, so the tree is
    // proven with every thread alone (its votes its own bits), wave64 also as two 32s.
    // First choice: the PC never skips. Every wave test takes its "some thread has its bit"
    // side, proven against the console wave: no wave operation, whatever the card's grouping.
    c.never_skip = wave && stage != NGG && st.wave_scc.is_empty() && structure::regrouped(&st, code, c.w64, SEEDS, structure::check::NEVER_SKIP).is_ok();
    if wave && stage != NGG && !c.never_skip {
        let mut groups = Vec::new();
        // Wave64 compute asks the console's whole wave (lane H's compute::wave_any).
        if c.w64 && stage != COMPUTE {
            groups.push(32);
        }
        if stage != COMPUTE {
            groups.push(1);
        }
        for g in groups {
            structure::regrouped(&st, code, c.w64, SEEDS, g).map_err(|e| format!("structure: the tree as {g}-thread waves: {e}"))?;
        }
    }
    // Lane G's mesh path answers its own wave tests (mesh::wave).
    if stage != NGG && !c.never_skip {
        c.votes = st.wave_votes.clone();
        c.wave_scc = st.wave_scc.clone();
        c.wave_any_at = st.wave_any_at.clone();
    }
    writeln!(c.pre, "    bool act_ = true;\n    bool scc_l = false;\n    bool scc_any_ = false;\n    uint jt = 0;\n    bool exp_ = false;\n    bool alive_ = true;").unwrap();
    for r in st.wave_votes.iter().map(|x| x.1).collect::<BTreeSet<u32>>() {
        writeln!(c.pre, "    bool v{r}_ = false;\n    bool hv{r}_ = false;").unwrap();
    }
    for (at, regs) in &conds {
        for r in regs {
            writeln!(c.pre, "    bool t{at}_{r} = false;").unwrap();
        }
    }
    let mut frames: Vec<Frame> = Vec::new();
    if stage == NGG {
        return mesh::tree(c, code, &st.body, &mut frames, weights_ok, &conds);
    }
    tnodes(c, code, &st.body, &mut frames, stage, weights_ok, &conds)?;
    Ok(())
}

/// Emit nodes; Ok(true) when control falls off the end.
fn tnodes(c: &mut Ctx, code: &[Inst], ns: &[crate::structure::Node], frames: &mut Vec<Frame>, stage: u32, weights_ok: bool, conds: &BTreeMap<usize, BTreeSet<u32>>) -> Result<bool, String> {
    use crate::structure::{ops, Node, Test};
    fn lane_jump(ns: &[Node], under: bool) -> bool {
        ns.iter().any(|n| match n {
            Node::Break(_) | Node::Continue(_) => under,
            Node::If { test, then, els } => {
                let u = under || !matches!(test, Test::Uniform(_));
                lane_jump(then, u) || lane_jump(els, u)
            }
            Node::Block(b) | Node::Loop(b) => lane_jump(b, under),
            _ => false,
        })
    }
    for n in ns {
        // After a node that leaves this frame (or an outer one) under a lane test, the rest of
        // the frame's body runs on fewer threads.
        if let Some(f) = frames.last_mut() {
            if !f.diverged && lane_jump(std::slice::from_ref(n), false) {
                f.diverged = true;
                c.lane_depth += 1;
            }
            compute::frame_node(c, n);
        }
        match n {
            Node::Code(v) => {
                for &(k, act) in v {
                    if stage == NGG && mesh::flag(c, code, k) {
                        continue;
                    }
                    // The wave's scc read here: whether any thread present had its bit (the
                    // structurer's wave_scc / wave_any_at, as check.rs runs them).
                    if c.wave_scc.contains(&k) {
                        writeln!(c.body, "    scc = scc_any_ ? 1u : 0u;").unwrap();
                        c.scc = true;
                        c.scc_junk = false;
                    }
                    tinst(c, code, k, act, stage, weights_ok)?;
                    if c.wave_any_at.contains(&k) {
                        let e = if c.w64 && stage == COMPUTE { compute::wave_any(c, "scc_l")? } else { "WaveActiveAnyTrue(scc_l)".to_string() };
                        writeln!(c.body, "    scc_any_ = {e};").unwrap();
                    }
                    // A vote taken right after its writer, with every thread present.
                    for reg in c.votes.range((k, 0)..=(k, u32::MAX)).map(|x| x.1).collect::<Vec<_>>() {
                        let b = mask_bit(c, reg)?;
                        let e = if c.w64 && stage == COMPUTE { compute::wave_any(c, &b)? } else { format!("WaveActiveAnyTrue({b})") };
                        writeln!(c.body, "    v{reg}_ = {e}; hv{reg}_ = true;").unwrap();
                    }
                    if let Some(regs) = conds.get(&k) {
                        for &r in regs {
                            let b = mask_bit(c, r)?;
                            writeln!(c.body, "    t{k}_{r} = {b};").unwrap();
                        }
                        c.snapped.insert(k);
                    }
                }
            }
            Node::If { test, then, els } => {
                // A test taken at the branch itself (the branch is not in a Code node): the
                // registers are as the branch saw them right here, so the copy is taken now.
                if let Test::Lane(k) | Test::Wave(k) = test {
                    if !c.snapped.contains(&k.at) {
                        if ops::branch(&code[k.at]).is_none() {
                            return refuse(format!("a lane test reads the state after instruction {} before it runs", k.at));
                        }
                        let b = mask_bit(c, k.reg)?;
                        writeln!(c.body, "    t{}_{} = {b};", k.at, k.reg).unwrap();
                    }
                }
                let e = match test {
                    Test::Lane(k) => format!("t{}_{}", k.at, k.reg),
                    Test::Uniform(k) => {
                        let b = &code[*k];
                        let mut e = |c: &mut Ctx| -> Result<String, String> {
                            if !c.scc || c.scc_junk {
                                return refuse("a uniform branch on scc that is not known data");
                            }
                            match ops::branch(b).map(|x| x.0) {
                                Some(ops::SCC0) => Ok("(scc == 0u)".to_string()),
                                Some(ops::SCC1) => Ok("(scc != 0u)".to_string()),
                                _ => refuse(format!("uniform branch {} (not lifted yet)", ops::name(b))),
                            }
                        };
                        if stage == NGG { mesh::uniform(c, *k, &mut e)? } else { e(c)? }
                    }
                    Test::Wave(k) if stage == NGG => mesh::wave(k.at, k.reg),
                    // The wave's answer: any thread present, with the vote taken where the
                    // register was made (its bit now where no vote was taken yet), as check.rs.
                    Test::Wave(_) if c.never_skip => "true".to_string(),
                    Test::Wave(k) => {
                        let b = mask_bit(c, k.reg)?;
                        let x = format!("(hv{0}_ ? v{0}_ : {b})", k.reg);
                        if c.w64 && stage == COMPUTE { compute::wave_any(c, &x)? } else { format!("WaveActiveAnyTrue({x})") }
                    }
                };
                let s0 = snap(c);
                c.depth += 1;
                let lane = !matches!(test, Test::Uniform(_));
                c.lane_depth += lane as u32;
                let hk = compute::enter_if(c, test);
                writeln!(c.body, "    if ({e}) {{").unwrap();
                let u0 = c.uni.clone();
                let r1 = tnodes(c, code, then, frames, stage, weights_ok, conds)?;
                let s1 = snap(c);
                restore(c, &s0);
                let u1 = std::mem::replace(&mut c.uni, u0);
                writeln!(c.body, "    }} else {{").unwrap();
                compute::else_part(c);
                let r2 = tnodes(c, code, els, frames, stage, weights_ok, conds)?;
                c.uni = c.uni.intersection(&u1).copied().collect();
                let s2 = snap(c);
                writeln!(c.body, "    }}").unwrap();
                c.depth -= 1;
                c.lane_depth -= lane as u32;
                compute::leave_if(c, hk);
                match (r1, r2) {
                    (true, true) => merge(c, &[s1, s2]),
                    (true, false) => restore(c, &s1),
                    (false, true) => {}
                    (false, false) => return Ok(false),
                }
            }
            Node::Block(b) | Node::Loop(b) => {
                let is_loop = matches!(n, Node::Loop(_));
                if is_loop {
                    // Every iteration starts from the same scalar state: what the body writes
                    // is not a known constant at the head.
                    let mut w = BTreeSet::new();
                    fn writes(ns: &[Node], code: &[Inst], w: &mut BTreeSet<u32>) {
                        for n in ns {
                            match n {
                                Node::Code(v) => v.iter().for_each(|&(k, _)| w.extend(crate::sin::writes(&code[k]))),
                                Node::If { then, els, .. } => {
                                    writes(then, code, w);
                                    writes(els, code, w);
                                }
                                Node::Block(b) | Node::Loop(b) => writes(b, code, w),
                                _ => {}
                            }
                        }
                    }
                    writes(b, code, &mut w);
                    for r in &w {
                        c.konst.remove(r);
                    }
                }
                // A loop's body is emitted from the state every iteration starts in: the entry
                // merged with every continue, repeated until it no longer changes.
                let mark = c.body.len();
                let mut tries = 0;
                // VGPRs the body writes: not known uniform at the head (a later iteration sees
                // the last one's value) nor after it (a uniform break may skip the write).
                fn vwrites(ns: &[Node], code: &[Inst], w: &mut BTreeSet<u32>) {
                    for n in ns {
                        match n {
                            Node::Code(v) => v.iter().for_each(|&(k, _)| w.extend(crate::structure::regs::regs(&code[k]).1.into_iter().filter(|&r| r >= 256).map(|r| r - 256))),
                            Node::If { then, els, .. } => {
                                vwrites(then, code, w);
                                vwrites(els, code, w);
                            }
                            Node::Block(b) | Node::Loop(b) => vwrites(b, code, w),
                            _ => {}
                        }
                    }
                }
                let mut vw = BTreeSet::new();
                vwrites(b, code, &mut vw);
                let (r, f) = loop {
                    c.uni.retain(|v| !vw.contains(v));
                    let entry = snap(c);
                    frames.push(Frame { is_loop, diverged: false, breaks: Vec::new(), conts: Vec::new() });
                    compute::enter_frame(c, is_loop, b);
                    c.depth += 1;
                    writeln!(c.body, "    {}", if is_loop { "[loop] for (;;) {" } else { "do {" }).unwrap();
                    let r = tnodes(c, code, b, frames, stage, weights_ok, conds)?;
                    if is_loop && r {
                        writeln!(c.body, "    break;").unwrap();
                    }
                    writeln!(c.body, "    {}", if is_loop { "}" } else { "} while (false);" }).unwrap();
                    c.depth -= 1;
                    let f = frames.pop().unwrap();
                    compute::leave_frame(c);
                    if f.conts.iter().all(|x| *x == entry) {
                        break (r, f);
                    }
                    tries += 1;
                    if tries > 8 {
                        return refuse(format!("a loop's iterations start from different scalar state ({})", snap_diff(&entry, f.conts.iter().find(|x| **x != entry).unwrap())));
                    }
                    let w = c.written_s.clone();
                    let mut all = vec![entry];
                    all.extend(f.conts);
                    merge(c, &all);
                    let head = snap(c);
                    let poisoned: BTreeSet<u32> = w.difference(&c.written_s).copied().collect();
                    c.body.truncate(mark);
                    restore(c, &head);
                    for r in poisoned {
                        c.written_s.remove(&r);
                    }
                };
                c.uni.retain(|v| !vw.contains(v));
                if f.diverged {
                    c.lane_depth -= 1;
                }
                let mut states = f.breaks;
                if r {
                    states.push(snap(c));
                }
                if states.is_empty() {
                    return Ok(false);
                }
                merge(c, &states);
                // A jump aimed further out: this frame's parent takes it or passes it on.
                if let Some(parent) = frames.last() {
                    let level = frames.len() - 1;
                    let cont = if parent.is_loop { format!("if (jt == {}u) {{ jt = 0u; continue; }} ", level * 2 + 3) } else { String::new() };
                    writeln!(c.body, "    if (jt != 0u) {{ if (jt == {}u) {{ jt = 0u; break; }} {cont}break; }}", level * 2 + 2).unwrap();
                }
            }
            Node::Break(m) | Node::Continue(m) => {
                let cont = matches!(n, Node::Continue(_));
                let t = frames.len().checked_sub(1 + *m as usize).ok_or("a jump out of no frame")?;
                if cont && !frames[t].is_loop {
                    return refuse("a continue to a block");
                }
                let st = snap(c);
                if cont {
                    frames[t].conts.push(st);
                } else {
                    frames[t].breaks.push(st);
                }
                let kw = if cont { "continue" } else { "break" };
                if *m == 0 {
                    writeln!(c.body, "    {kw};").unwrap();
                } else {
                    writeln!(c.body, "    jt = {}u; break;", t * 2 + 2 + cont as usize).unwrap();
                }
                return Ok(false);
            }
            Node::End if stage == NGG && c.depth > 0 => return refuse("s_endpgm inside a branch in a mesh program (the epilogue is reached by the whole group)"),
            Node::End if stage == NGG => return Ok(false),
            Node::End => {
                compute::end(c);
                writeln!(c.body, "@@END@@").unwrap();
                return Ok(false);
            }
        }
    }
    Ok(true)
}

/// This thread's bit of mask register r now (exec, vcc, scc of a mask op, or a saved mask).
fn mask_bit(c: &mut Ctx, r: u32) -> Result<String, String> {
    Ok(match r {
        126 => "act_".to_string(),
        106 => {
            use_vcc(c);
            "vcc_l".to_string()
        }
        253 => "scc_l".to_string(),
        r if c.masks.contains(&r) => format!("m{r}"),
        r => return refuse(format!("a lane test on s{r}, not a lane mask")),
    })
}

/// A mask operand: exec, vcc, a mask register, or the constants 0 and all ones.
fn mask_src(c: &mut Ctx, code: u32, lit: Option<u32>) -> Result<String, String> {
    match code {
        126 | 106 => mask_bit(c, code),
        r if r < 106 && c.masks.contains(&r) => Ok(format!("m{r}")),
        x if c.ngg.is_some() && c.w64 && mesh::mask_const(x).is_some() => Ok(mesh::mask_const(x).unwrap()),
        128 => Ok("false".to_string()),
        193 => Ok("true".to_string()),
        255 if !c.w64 && lit == Some(u32::MAX) => Ok("true".to_string()),
        r if c.ngg.is_some() && c.w64 && r < 105 => mesh::mask_data(c, r),
        // Lane H: other inline integers, bit by bit.
        129..=192 | 194..=208 => Ok(compute::const_mask(c, code).unwrap()),
        // Lane H: a scalar value as a lane mask: each thread takes its own bit.
        r if r < 106 => compute::data_mask(c, r),
        _ => refuse(format!("a lane-mask operation on operand {code}")),
    }
}

fn is_mask_operand(c: &Ctx, code: u32) -> bool {
    code == 126 || code == 106 && c.vcc || code < 106 && c.masks.contains(&code)
}

/// Exec writers and operations on lane masks, per thread (RDNA 2 guide 12.3 SOP1 saveexec and
/// wrexec forms, 12.2 SOP2 bit-wise ops, 12.4 SOPC; the structurer's per-thread model).
fn mask_op(c: &mut Ctx, i: &Inst) -> Result<(), String> {
    use crate::structure::ops;
    c.gl.mask_scc = Some(c.cur);
    let name = i.name().unwrap();
    if compute::mask_count(c, i)? {
        return Ok(());
    }
    let w = ops::wide(i);
    // Lane G: a 32-bit compare of a copied lane scc (one bit per thread) is not a mask op of
    // the other width.
    let scc_cmp = i.enc == Enc::Sopc && [ops::ssrc0(i), ops::ssrc1(i)].iter().any(|r| c.gl.scc_copies.contains(r));
    if w != c.w64 && !scc_cmp {
        return refuse(format!("{name}: a lane-mask op of the other wave width"));
    }
    let (s0, s1) = (ops::ssrc0(i), ops::ssrc1(i));
    let f = |op: &str, a: &str, b: &str| -> Option<String> {
        Some(match op {
            "and" => format!("({a} && {b})"),
            "or" => format!("({a} || {b})"),
            "xor" => format!("({a} != {b})"),
            "andn2" => format!("({a} && !{b})"),
            "orn2" => format!("({a} || !{b})"),
            "andn1" => format!("(!{a} && {b})"),
            "orn1" => format!("(!{a} || {b})"),
            "nand" => format!("!({a} && {b})"),
            "nor" => format!("!({a} || {b})"),
            "xnor" => format!("({a} == {b})"),
            _ => return None,
        })
    };
    let base = name.trim_start_matches("s_");
    let op = base.split('_').next().unwrap_or("");
    if i.enc == Enc::Sopc {
        // s_cmp_lg/eq of a mask with 0 whose scc is the thread's bit (lane_scc).
        let m = if s1 == 128 { s0 } else if s0 == 128 { s1 } else { return refuse(format!("{name} of two lane masks")) };
        if !c.lane_scc.contains(&c.cur) {
            return refuse(format!("{name}: a wave-level test of a lane mask"));
        }
        let b = mask_src(c, m, i.lit)?;
        let lg = name.contains("_lg_");
        writeln!(c.body, "    scc_l = {}{b};", if lg { "" } else { "!" }).unwrap();
        c.scc_junk = true;
        return Ok(());
    }
    let d = ops::sdst(i).ok_or_else(|| format!("{name} on a lane mask"))?;
    let (dst_val, exec_val): (Option<String>, Option<String>) = if name.contains("saveexec") {
        let a = mask_src(c, s0, i.lit)?;
        (Some("act_".to_string()), Some(f(op, &a, "act_").ok_or_else(|| format!("{name} not lifted yet"))?))
    } else if name.contains("wrexec") {
        let a = mask_src(c, s0, i.lit)?;
        let e = f(op, &a, "act_").ok_or_else(|| format!("{name} not lifted yet"))?;
        (Some("act_".to_string()), Some(e)) // D takes the new exec: written after exec below
    } else if i.enc == Enc::Sop1 && name.starts_with("s_wqm") && d == 126 && s0 != 126 {
        // Whole quad mode from a live-pixel mask (the alpha-test discard: exec copied, the
        // failing pixels removed with andn2, then s_wqm exec, sN). The thread stays on while any
        // pixel of its quad is live, so its neighbours' derivatives see its values; a dead one
        // is discarded at the end (the console's exec at the export leaves it out the same way).
        // Quad reads need the whole quad here: top level only.
        if c.lane_depth > 0 {
            return refuse(format!("{name} from a mask under a lane test"));
        }
        let a = mask_src(c, s0, i.lit)?;
        writeln!(c.body, "    alive_ = {a};\n    {{ uint q_ = alive_ ? 1u : 0u; act_ = (QuadReadLaneAt(q_, 0u) | QuadReadLaneAt(q_, 1u) | QuadReadLaneAt(q_, 2u) | QuadReadLaneAt(q_, 3u)) != 0u; }}").unwrap();
        writeln!(c.body, "    scc_l = act_;").unwrap();
        c.scc_junk = true;
        c.scc = true;
        return Ok(());
    } else if i.enc == Enc::Sop1 && name.starts_with("s_wqm") && d == 126 && s0 == 126 {
        // Whole quad mode: this thread's own bit is kept (its helpers are the runtime's); scc
        // is that bit, as check.rs has it.
        writeln!(c.body, "    scc_l = act_;").unwrap();
        c.scc_junk = true;
        c.scc = true;
        return Ok(());
    } else if i.enc == Enc::Sop1 && name.starts_with("s_mov") {
        (Some(mask_src(c, s0, i.lit)?), None)
    } else if i.enc == Enc::Sop1 && name.starts_with("s_not") {
        (Some(format!("!{}", mask_src(c, s0, i.lit)?)), None)
    } else if i.enc == Enc::Sop2 && name.starts_with("s_cselect") {
        // S_CSELECT (guide 12.2): D = SCC ? S0 : S1, scc being wave-uniform data here.
        if !c.scc || c.scc_junk {
            return refuse(format!("{name} on scc that is not known data"));
        }
        let (a, b) = (mask_src(c, s0, i.lit)?, mask_src(c, s1, i.lit)?);
        (Some(format!("((scc != 0u) ? {a} : {b})")), None)
    } else if i.enc == Enc::Sop2 {
        let (a, b) = (mask_src(c, s0, i.lit)?, mask_src(c, s1, i.lit)?);
        (Some(f(op, &a, &b).ok_or_else(|| format!("{name} on a lane mask"))?), None)
    } else {
        return refuse(format!("{name} on a lane mask"));
    };
    let wrexec = name.contains("wrexec");
    let assign = |c: &mut Ctx, r: u32, v: &str| -> Result<(), String> {
        let t = match r {
            126 => "act_".to_string(),
            106 => {
                use_vcc(c);
                "vcc_l".to_string()
            }
            r => {
                set_mask(c, r)?;
                format!("m{r}")
            }
        };
        writeln!(c.body, "    {t} = {v};").unwrap();
        Ok(())
    };
    match (exec_val, wrexec) {
        (Some(e), false) => {
            // saveexec: D = old exec, then exec = op.
            writeln!(c.body, "    {{ bool old_ = act_; act_ = {e};").unwrap();
            assign(c, d, "old_")?;
            writeln!(c.body, "    }}").unwrap();
            writeln!(c.body, "    scc_l = act_;").unwrap();
        }
        (Some(e), true) => {
            writeln!(c.body, "    act_ = {e};").unwrap();
            assign(c, d, "act_")?;
            writeln!(c.body, "    scc_l = act_;").unwrap();
        }
        (None, _) => {
            let v = dst_val.unwrap();
            writeln!(c.body, "    {{ bool r_ = {v};").unwrap();
            assign(c, d, "r_")?;
            // S_MOV and S_CSELECT leave SCC; the bit-wise ops set it from the result.
            let sets = !name.starts_with("s_mov") && !name.starts_with("s_cselect");
            writeln!(c.body, "    {}}}", if sets { "scc_l = r_; " } else { "" }).unwrap();
        }
    }
    // scc as data (the wave's "any lane") is not known per thread.
    if !name.starts_with("s_mov") && !name.starts_with("s_cselect") {
        c.scc_junk = true;
        c.scc = true;
    }
    Ok(())
}

/// One instruction of a tree's code, active (On) or not (Off).
fn tinst(c: &mut Ctx, code: &[Inst], k: usize, act: crate::structure::Act, stage: u32, weights_ok: bool) -> Result<(), String> {
    use crate::structure::{ops, sim, Act};
    let i = &code[k];
    let name = i.name().ok_or_else(|| format!("{:?} opcode {} (undocumented)", i.enc, i.op))?;
    if i.via_pc {
        return refuse("code reached by computed jump");
    }
    c.cur = k;
    c.off = i.off;
    writeln!(c.body, "#line {} \"console\"", i.off / 4 + 1).unwrap();
    if i.enc == Enc::Sopp {
        return match name {
            "s_endpgm" | "s_nop" | "s_waitcnt" | "s_inst_prefetch" | "s_clause" | "s_setprio" | "s_waitcnt_depctr" => Ok(()),
            "s_sendmsg" if stage == NGG => ngg_msg(c, i),
            "s_barrier" if stage == NGG => refuse("s_barrier outside the group cut"),
            "s_barrier" => compute::barrier(c),
            _ if ops::branch(i).is_some() => Ok(()),
            _ => refuse(name.to_string()),
        };
    }
    if compute::wave_inst(c, i, act)? {
        return Ok(());
    }
    // A wave-level read: every thread takes part, with its own exec bit.
    if name == "v_readfirstlane_b32" {
        let a = match act {
            Act::Off => "false",
            Act::On => "true",
            Act::Run => "act_",
        };
        return readfirstlane(c, i, Some(a));
    }
    if stage == NGG && mesh::inst(c, i, stage, weights_ok)? {
        return Ok(());
    }
    if sim::vector(i) {
        if act == Act::Off {
            uniform_after(c, i, false);
            // An inactive thread: a mask written per lane gets this thread's bit 0.
            return match sim::vmask_dst(i) {
                Some(126) => Ok(()),
                Some(r) => {
                    let t = match r {
                        106 => {
                            use_vcc(c);
                            "vcc_l".to_string()
                        }
                        r => {
                            set_mask(c, r)?;
                            format!("m{r}")
                        }
                    };
                    writeln!(c.body, "    {t} = false;").unwrap();
                    Ok(())
                }
                None if matches!(name, "v_nop") => Ok(()),
                None => refuse(format!("{name} on an inactive thread")),
            };
        }
        if act == Act::Run {
            // Predicated: the instruction runs where the thread's act bit is set; a lane mask it
            // writes gets bit 0 elsewhere.
            c.depth += 1;
            writeln!(c.body, "    if (act_) {{").unwrap();
            step(c, i, stage, weights_ok)?;
            match sim::vmask_dst(i) {
                Some(126) | None => {}
                Some(106) => writeln!(c.body, "    }} else {{ vcc_l = false;").unwrap(),
                Some(r) => {
                    set_mask(c, r)?;
                    writeln!(c.body, "    }} else {{ m{r} = false;").unwrap();
                }
            }
            writeln!(c.body, "    }}").unwrap();
            c.depth -= 1;
            uniform_after(c, i, false);
            return Ok(());
        }
        return step(c, i, stage, weights_ok);
    }
    let lane_copy = c.lane_scc.contains(&k) && i.enc == Enc::Sop1;
    if lane_copy {
        let d = ops::sdst(i).unwrap();
        if stage == NGG {
            return mesh::scc_copy(c, d);
        }
        set_mask(c, d)?;
        writeln!(c.body, "    m{d} = scc_l;").unwrap();
        return Ok(());
    }
    let s1_used = matches!(i.enc, Enc::Sop2 | Enc::Sopc);
    let touches = ops::writes_exec(i)
        || matches!(i.enc, Enc::Sop1 | Enc::Sop2) && ops::sdst(i) == Some(106)
        || matches!(i.enc, Enc::Sop1 | Enc::Sop2 | Enc::Sopc) && (is_mask_operand(c, ops::ssrc0(i)) || s1_used && is_mask_operand(c, ops::ssrc1(i)))
        // S_CSELECT_B64 of all-ones and zero (guide 12.2 SOP2): a mask every lane of the wave
        // gets alike from scc; in tree mode a mask register (lane G: mesh programs use it in
        // v_cndmask and mask ops).
        || c.tree && name == "s_cselect_b64" && [ops::ssrc0(i), ops::ssrc1(i)].iter().all(|x| matches!(x, 128 | 193));
    if touches {
        return mask_op(c, i).map_err(|e| if e.starts_with("a lane-mask operation") { format!("{e} in {name}") } else { e });
    }
    step(c, i, stage, weights_ok).map_err(|e| if e.starts_with("lane mask") { format!("{e} in {name}") } else { e })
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

    /// Lane E's emitters (guide pages in each arm): each lifts and compiles, with its semantics.
    #[test]
    fn lane_e_emitters_lift() {
        let exp = [0xf800_180f, 0x0303_0303, 0xbf81_0000, isa::S_CODE_END];
        let d = crate::dxc::Dxc::new().unwrap();
        let lifts = |words: &[u32], want: &[&str]| {
            let w: Vec<u32> = words.iter().chain(exp.iter()).copied().collect();
            let l = lift("t", &prog(PIXEL, &w)).unwrap();
            for x in want {
                assert!(l.hlsl.contains(x), "{x} missing in
{}", l.hlsl);
            }
            d.compile(&l.hlsl, l.profile, DXC_ARGS).unwrap();
        };
        // v_mul_hi_u32 v3, -1, -1 (VOP3 op 362)
        lifts(&[0xd56a_0003, 0x0001_82c1], &["v3 = (uint)(((uint64_t)4294967295u * (uint64_t)4294967295u) >> 32);"]);
        // v_mad_u32_u16 v3, 3, 5, 7 (VOP3 op 883)
        lifts(&[0xd773_0003, 0x021d_0a83], &["v3 = (((3u & 0xffffu) * (5u & 0xffffu)) + 7u);"]);
        // v_mov v2, 2 ; v_cmp_eq_u32 vcc, 1, v2 ; v_cndmask_b32 v3, |-1.0|, -(2.0), vcc (VOP3 op 257)
        lifts(&[0x7e04_0282, 0x7d84_0481, 0xd501_0103, 0x41a9_e8f3], &["v3 = vcc_l ? (0x40000000u ^ 0x80000000u) : (0xbf800000u & 0x7fffffffu);"]);
        // s_bfm_b64 s[4:5], 8, 4 ; v_mov_b32 v3, s5 ; v_mov_b32 v3, s4
        lifts(&[0x9284_8488, 0x7e06_0205, 0x7e06_0204], &["uint64_t m_ = (((uint64_t)1 << (8u & 63u)) - 1) << (4u & 63u); s4 = (uint)m_; s5 = (uint)(m_ >> 32);"]);
    }

    // Tree mode, polarity: v_mov v2, 2 ; v_cmp_eq_u32 vcc, 1, v2 ; s_and_saveexec_b64 s[0:1], vcc ;
    // s_cbranch_execz +1 ; v_mov v3, 1.0 (the body) ; s_mov_b64 exec, s[0:1] ; exp mrt0 v3 x4 ;
    // s_endpgm. The body must sit under the thread's compare bit, the export after the join.
    // G2b: s_mov_b32 s16, 1.0 ; v_cvt_u32_f32 v4, s16 ; v_readfirstlane_b32 s20, v4 ;
    // v_mov_b32 v3, s20 ; exp mrt0 v3 x4 ; s_endpgm. v4 comes from scalars only: a copy, in any
    // stage. After a select on a lane's compare bit it stays refused outside compute.
    #[test]
    fn readfirstlane_of_a_uniform_vgpr_is_a_copy() {
        let tail = [0x7e28_0504, 0x7e06_0214, 0xf800_180f, 0x0303_0303, 0xbf81_0000, isa::S_CODE_END];
        let w: Vec<u32> = [0xbe90_03f2, 0x7e08_0e10].iter().chain(tail.iter()).copied().collect();
        let l = lift("t", &prog(PIXEL, &w)).unwrap();
        assert!(l.hlsl.contains("s20 = v4;"), "{}", l.hlsl);
        crate::dxc::Dxc::new().unwrap().compile(&l.hlsl, l.profile, DXC_ARGS).unwrap();
        // v_cmp_eq_u32 vcc, 1, v4 ; v_cndmask_b32 v4, 0, v4, vcc: a lane's own bit decides.
        let w: Vec<u32> = [0xbe90_03f2, 0x7e08_0e10, 0x7d84_0881, 0x0208_0880].iter().chain(tail.iter()).copied().collect();
        let e = lift("t", &prog(PIXEL, &w)).err().unwrap();
        assert!(e.starts_with("v_readfirstlane_b32 outside wave32 compute"), "{e}");
    }

    // The alpha-test discard: v_mov v2, 2 ; v_cmp_eq_u32 vcc, 1, v2 ; s_mov_b64 s[12:13], exec ;
    // s_andn2_b64 s[12:13], s[12:13], vcc ; s_wqm_b64 exec, s[12:13] ; s_cbranch_execz +1 ;
    // v_mov v3, 1.0 ; exp mrt0 v3 x4 ; s_endpgm. The thread stays on for its quad, a dead one is
    // discarded at the end, and the execz is proven never to need skipping.
    #[test]
    fn tree_mode_lifts_the_discard_idiom() {
        let p = prog(PIXEL, &[0x7e04_0282, 0x7d84_0481, 0xbe8c_047e, 0x8a8c_6a0c, 0xbefe_0a0c, 0xbf88_0001, 0x7e06_02f2, 0xf800_180f, 0x0303_0303, 0xbf81_0000, isa::S_CODE_END]);
        let l = lift("t", &p).unwrap();
        let h = &l.hlsl;
        assert!(h.contains("alive_ = m12;") && h.contains("QuadReadLaneAt(q_, 3u)") && h.contains("if (!exp_ || !alive_) discard;"), "{h}");
        assert!(!h.contains("WaveActiveAnyTrue"), "{h}");
        crate::dxc::Dxc::new().unwrap().compile(h, l.profile, DXC_ARGS).unwrap();
    }

    // The same branch in a vertex program exporting the position (B6: the vertex tree end).
    #[test]
    fn tree_mode_lifts_a_vertex_program() {
        let p = prog(VERTEX, &[0x7e04_0282, 0x7d84_0481, 0xbe80_246a, 0xbf88_0001, 0x7e06_02f2, 0xbefe_0400, 0xf800_18cf, 0x0303_0303, 0xbf81_0000, isa::S_CODE_END]);
        let l = lift("t", &p).unwrap();
        assert!(l.hlsl.contains("if (t2_126) {") && l.hlsl.contains("    return o;"), "{}", l.hlsl);
        crate::dxc::Dxc::new().unwrap().compile(&l.hlsl, l.profile, DXC_ARGS).unwrap();
    }

    #[test]
    fn tree_mode_puts_the_body_under_the_compare_bit() {
        let p = prog(PIXEL, &[0x7e04_0282, 0x7d84_0481, 0xbe80_246a, 0xbf88_0001, 0x7e06_02f2, 0xbefe_0400, 0xf800_180f, 0x0303_0303, 0xbf81_0000, isa::S_CODE_END]);
        let l = lift("t", &p).unwrap();
        let h = &l.hlsl;
        let at = |x: &str| h.find(x).unwrap_or_else(|| panic!("{x} missing in
{h}"));
        assert!(at("vcc_l = (1u == v2);") < at("act_ = (vcc_l && act_);"), "{h}");
        assert!(at("t2_126 = act_;") < at("if (t2_126) {"), "{h}");
        let body = at("v3 = 0x3f800000u;");
        assert!(at("if (t2_126) {") < body && body < at("} else {"), "{h}");
        assert!(at("{ bool r_ = m0;") < at("} else {"), "{h}");
        assert!(at("} while (false);") < at("o.o0 ="), "{h}");
        crate::dxc::Dxc::new().unwrap().compile(h, l.profile, DXC_ARGS).unwrap();
    }

    // f16 interpolation: v_interp_p1ll_f16 v2, attr0.x (low half), v0 ; v_interp_p2_f16 v2,
    // attr0.x, v1, v2 ; exp mrt0 v2 ; s_endpgm. Rebuilt from the per-vertex values and
    // SV_Barycentrics; DXC must accept it.
    #[test]
    fn f16_interpolation_from_barycentrics() {
        let p = prog(PIXEL, &[0xd742_0002, 0x0002_0000, 0xd75a_0002, 0x040a_0200, 0xf800_1801, 0x0000_0002, 0xbf81_0000, isa::S_CODE_END]);
        let e = Env { psv_inputs: Some(vec![]), ..Default::default() };
        let l = lift_with("t", &p, &e).unwrap();
        let h = &l.hlsl;
        assert!(h.contains("float3 bary_ : SV_Barycentrics") && h.contains("v0 = asuint(bary_.y);") && h.contains("v1 = asuint(bary_.z);"), "{h}");
        assert!(h.contains("GetAttributeAtVertex(i.af0, 2).x") && h.contains("amd_fma_f16("), "{h}");
        assert!(l.inputs.iter().any(|(n, s)| n == "bary_" && s == "SV_Barycentrics"));
        crate::dxc::Dxc::new().unwrap().compile(h, l.profile, DXC_ARGS).unwrap();
    }

    // The public surface lane F's check reads (Lifted's fields, Env::from_container): a change
    // to any of them fails here first.
    #[test]
    fn public_surface_shapes() {
        // v_mov_b32 v1, 1.0 ; exp pos0 v1 x4 (done) ; s_endpgm
        let p = prog(VERTEX, &[0x7e02_02f2, 0xf800_08cf, 0x0101_0101, 0xbf81_0000, isa::S_CODE_END]);
        let l = lift("t", &p).unwrap();
        assert_eq!(l.profile, "vs_6_8");
        assert_eq!(l.inputs, vec![("vid".to_string(), "SV_VertexID".to_string()), ("svl".to_string(), "SV_StartVertexLocation".to_string())]);
        assert!(l.registers.contains(&Reg { name: "lane_c_draw".into(), kind: 'b', reg: 1, space: LANE_C_SPACE }), "{:?}", l.registers);
        assert!(l.views.is_empty() && l.vertex_slots.is_empty() && !l.heap_by_index);
        assert!(l.outputs.iter().any(|(f, d)| f == "pos" && d.contains("SV_Position")), "{:?}", l.outputs);
        let e = Env::from_container(&[], 0);
        assert!(e.rootsig.is_none() && e.psv_inputs.is_none() && e.numthreads.is_none());
        let _: (&Vec<View>, &String, usize, u32) = (&l.views, &String::new(), 0usize, 0u32);
        let View { name: _, ty: _, table: _, index: _ } = View { name: String::new(), ty: String::new(), table: 0, index: 0 };
    }

    // fmaf's exact steps (EXACT_FMA), in Rust: equal to a fused f32 multiply-add (normal range; the HLSL also
    // flushes denormals). Ties are made likely by products with few significant bits.
    #[test]
    fn exact_fma_algorithm_rounds_once() {
        thread_local!(static NUDGES: std::cell::Cell<u32> = const { std::cell::Cell::new(0) });
        fn fma(a: f32, b: f32, c: f32) -> f32 {
            let (p, dc) = (a as f64 * b as f64, c as f64);
            let mut s = p + dc;
            let bb = s - p;
            let e = (p - (s - bb)) + (dc - bb);
            let bits = s.to_bits();
            if e != 0.0 && bits & 0x1fff_ffff == 0x1000_0000 {
                NUDGES.with(|n| n.set(n.get() + 1));
                s = f64::from_bits(if (e > 0.0) == (s > 0.0) { bits + 1 } else { bits - 1 });
            }
            s as f32
        }
        let mut x: u64 = 0x9e37_79b9_7f4a_7c15;
        let mut next = || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        for k in 0..2_000_000u32 {
            let r = next();
            let m = |v: u64, e: i32| f32::from_bits(((v as u32) & 0x807f_0000) | (((127 + e) as u32) << 23));
            let (a, b) = (m(r, (r >> 40) as i32 % 8), m(r >> 20, (r >> 48) as i32 % 8));
            let c = if k % 2 == 0 { -(a * b) + m(r >> 8, -30 + (r >> 56) as i32 % 8) } else { f32::from_bits(next() as u32 & 0xbfff_ffff) };
            if !c.is_finite() {
                continue;
            }
            let (got, want) = (fma(a, b, c), a.mul_add(b, c));
            assert!(got.to_bits() == want.to_bits() || (got == 0.0 && want == 0.0), "{a:e} * {b:e} + {c:e}: {got:e} vs {want:e}");
        }
        // Double-rounding cases: c with an odd mantissa, a * b = half an ulp of c times
        // (1 - 2^-2m), so the exact sum is just inside the tie and the double sum is the tie.
        for k in 0..200_000u32 {
            let r = next();
            let c = f32::from_bits((r as u32 & 0x807f_ffff) | 1 | (((100 + (r >> 32) as u32 % 50) as u32) << 23));
            let m = 15 + (r >> 40) as i32 % 9;
            let half = f32::from_bits(c.to_bits() & 0xff80_0000) * f32::EPSILON / 2.0;
            let (a, b) = (half.abs() * (1.0 + (2.0f32).powi(-m)), (1.0 - (2.0f32).powi(-m)) * if k % 2 == 0 { 1.0 } else { -1.0 });
            let (got, want) = (fma(a, b, c), a.mul_add(b, c));
            assert_eq!(got.to_bits(), want.to_bits(), "{a:e} * {b:e} + {c:e}");
        }
        // The tie correction must have been exercised (without it those cases round twice).
        assert!(NUDGES.with(|n| n.get()) > 100, "nudges {}", NUDGES.with(|n| n.get()));
    }

    // f16rne's steps, in Rust, against the nearest f16 found by search (ties to even mantissa),
    // over random f32 bit patterns and every f16 value and midpoint.
    #[test]
    fn f16rne_rounds_to_nearest_even() {
        fn f16rne(x: u32) -> u32 {
            let (s, e, m) = ((x >> 16) & 0x8000, (x >> 23) & 0xff, (x & 0x7f_ffff) | 0x80_0000);
            if e == 0xff {
                return s | if x & 0x7f_ffff != 0 { 0x7e00 } else { 0x7c00 };
            }
            if e == 0 {
                return s;
            }
            let h = e as i32 - 112;
            if h >= 31 {
                return s | 0x7c00;
            }
            let sh = if h > 0 { 13 } else { (14 - h) as u32 };
            if sh > 24 {
                return s;
            }
            let (mut q, rem, hf) = (m >> sh, m & ((1 << sh) - 1), 1 << (sh - 1));
            if rem > hf || (rem == hf && q & 1 != 0) {
                q += 1;
            }
            if h > 0 { s | (((h as u32) << 10) + q - 0x400) } else { s | q }
        }
        let val = |h: u32| -> f64 {
            let (e, m) = ((h >> 10) & 0x1f, (h & 0x3ff) as f64);
            if e == 0 { m * 2f64.powi(-24) } else { (1.0 + m / 1024.0) * 2f64.powi(e as i32 - 15) }
        };
        let want = |x: f32| -> u32 {
            let s = if x.is_sign_negative() { 0x8000 } else { 0 };
            let a = (x as f64).abs();
            // Largest finite f16 is 0x7bff; at or past halfway to 2^16 it rounds to infinity.
            if a >= 65520.0 {
                return s | 0x7c00;
            }
            let (mut k, mut top) = (0u32, 0x7c00u32);
            while top - k > 1 {
                let mid = (k + top) / 2;
                if val(mid) <= a { k = mid } else { top = mid }
            }
            let (lo, hi) = (val(k), val(k + 1));
            let up = a - lo > hi - a || (a - lo == hi - a && k & 1 == 1);
            s | if up { k + 1 } else { k }
        };
        let mut xs: Vec<f32> = Vec::new();
        for h in 0..0x7c00u32 {
            xs.push(val(h) as f32);
            xs.push(((val(h) + val(h + 1)) / 2.0) as f32);
        }
        let mut r: u64 = 0x1234_5678_9abc_def1;
        for _ in 0..20_000 {
            r ^= r << 13;
            r ^= r >> 7;
            r ^= r << 17;
            let x = f32::from_bits(r as u32 & 0x7fff_ffff);
            if x.is_finite() && x.is_normal() && x < 70000.0 {
                xs.push(x);
                xs.push(-x);
            }
        }
        for x in xs {
            assert_eq!(f16rne(x.to_bits()), want(x), "{x:e}");
        }
    }

    // amd_fma_f16's steps, in Rust, against the exact a * b + c (integers scaled by 2^110)
    // rounded once to the nearest f16, ties to even.
    #[test]
    fn amd_fma_f16_rounds_once() {
        fn f16rne(x: u32) -> u32 {
            let (s, e, m) = ((x >> 16) & 0x8000, (x >> 23) & 0xff, (x & 0x7f_ffff) | 0x80_0000);
            if e == 0 {
                return s;
            }
            let h = e as i32 - 112;
            if h >= 31 {
                return s | 0x7c00;
            }
            let sh = if h > 0 { 13 } else { (14 - h) as u32 };
            if sh > 24 {
                return s;
            }
            let (mut q, rem, hf) = (m >> sh, m & ((1 << sh) - 1), 1 << (sh - 1));
            if rem > hf || (rem == hf && q & 1 != 0) {
                q += 1;
            }
            if h > 0 { s | (((h as u32) << 10) + q - 0x400) } else { s | q }
        }
        fn mine(a: f32, b: f32, c: f32) -> u32 {
            let (p, dc) = (a as f64 * b as f64, c as f64);
            let sm = p + dc;
            let bb = sm - p;
            let e = (p - (sm - bb)) + (dc - bb);
            let mut f = sm as f32;
            if (f as f64).abs() > sm.abs() || (f as f64 == sm && e != 0.0 && (e > 0.0) != (sm > 0.0)) {
                f = f32::from_bits(f.to_bits() - 1);
            }
            if f as f64 != sm || e != 0.0 {
                f = f32::from_bits(f.to_bits() | 1);
            }
            f16rne(f.to_bits())
        }
        const K: i32 = 110;
        let exact = |x: f32| -> i128 {
            let (m, e) = ((x.to_bits() & 0x7f_ffff | 0x80_0000) as i128, ((x.to_bits() >> 23) & 0xff) as i32 - 150);
            let v = if e + K >= 0 { m << (e + K) } else { m >> -(e + K) };
            if x < 0.0 { -v } else { v }
        };
        let val = |h: u32| -> i128 {
            let (e, m) = ((h >> 10) & 0x1f, (h & 0x3ff) as i128);
            if e == 0 { m << (K - 24) } else { (m | 0x400) << (e as i32 - 25 + K) }
        };
        let want = |x: i128| -> u32 {
            let (s, a) = (if x < 0 { 0x8000 } else { 0 }, x.abs());
            if a >= val(0x7bff) + (val(0x7bff) - val(0x7bfe)) / 2 {
                return s | 0x7c00;
            }
            let (mut k, mut top) = (0u32, 0x7c00u32);
            while top - k > 1 {
                let mid = (k + top) / 2;
                if val(mid) <= a { k = mid } else { top = mid }
            }
            let (lo, hi) = (val(k), val(k + 1));
            s | if a - lo > hi - a || (a - lo == hi - a && k & 1 == 1) { k + 1 } else { k }
        };
        let mut r: u64 = 0x2545_f491_4f6c_dd1d;
        let mut next = || {
            r ^= r << 13;
            r ^= r >> 7;
            r ^= r << 17;
            r
        };
        let (mut ties, mut checked) = (0u32, 0u32);
        for k in 0..300_000u32 {
            let g = |v: u64, lo: i32, span: u64| f32::from_bits((v as u32 & 0x807f_ffff) | (((127 + lo + (v >> 40 % 64) as i32 % span as i32) as u32) << 23));
            let (a, b) = (g(next(), -24, 32), g(next(), -24, 32));
            // c near -a*b half the time, so sums cancel and land near f16 ties.
            let c = if k % 2 == 0 { -(a * b) * (1.0 + f32::EPSILON * (next() % 64) as f32 / 8.0) } else { g(next(), -24, 32) };
            // The product from the mantissas: m_a * m_b * 2^(e_a + e_b), scaled by 2^K (exact).
            let parts = |x: f32| ((x.to_bits() & 0x7f_ffff | 0x80_0000) as i128, ((x.to_bits() >> 23) & 0xff) as i32 - 150);
            let ((ma, ea), (mb, eb)) = (parts(a), parts(b));
            let sh = ea + eb + K;
            let mut prod = if sh >= 0 { (ma * mb) << sh } else { (ma * mb) >> -sh };
            if sh < 0 && (ma * mb) & ((1i128 << -sh) - 1) != 0 {
                continue;
            }
            if (a < 0.0) != (b < 0.0) {
                prod = -prod;
            }
            let x = prod + exact(c);
            let w = want(x);
            assert_eq!(mine(a, b, c), w, "{a:e} * {b:e} + {c:e}");
            checked += 1;
            // The old way: a fused f32 result, then a second rounding to f16.
            ties += (f16rne(a.mul_add(b, c).to_bits()) != w) as u32;
        }
        assert!(checked > 100_000 && ties > 0, "checked {checked}, double-rounding cases {ties}");
    }

    #[test]
    fn a_forward_scalar_branch_becomes_an_if_block() {
        // Synthetic: s_mov_b32 s0, 1 ; s_cmp_eq_u32 s0, 1 ; s_cbranch_scc1 +1 ;
        // v_mov_b32 v0, 1.0 ; exp mrt0 v0 (en 1) ; s_endpgm
        let p = prog(PIXEL, &[0xbe80_0381, 0xbf06_8100, 0xbf85_0001, 0x7e00_02f2, 0xf800_0801, 0x8080_8000, 0xbf81_0000, isa::S_CODE_END]);
        let l = lift("t", &p).unwrap();
        let body: String = l.hlsl.lines().filter(|x| !x.starts_with("#line")).collect::<Vec<_>>().join("\n");
        assert!(body.contains("if (scc == 0u) {\n    v0 = 0x3f800000u;\n    }\n    o.o0"), "{body}");
        crate::dxc::Dxc::new().unwrap().compile(&l.hlsl, l.profile, DXC_ARGS).unwrap();
        // A backward branch is refused.
        let q = prog(PIXEL, &[0xbe80_0381, 0xbf06_8100, 0xbf85_fffe, 0xbf81_0000, isa::S_CODE_END]);
        assert!(lift("t", &q).err().unwrap().contains("backward"));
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

    // The straight walk records every independent refusal: v_mov v1, v5 ; v_mov v2, v6 ;
    // v_add_f32 v3, v1, v1 (reads a refused result: not a reason of its own) ; exp v3 ; s_endpgm.
    #[test]
    fn every_independent_refusal_is_recorded() {
        let p = prog(PIXEL, &[0x7e02_0305, 0x7e04_0306, 0x0606_0301, 0xf800_0801, 0x8080_8003, 0xbf81_0000, isa::S_CODE_END]);
        let e = lift("t", &p).err().unwrap();
        assert_eq!(e.split(ALSO).collect::<Vec<_>>(), ["reads input register v5", "reads input register v6"], "{e}");
    }

    // v_mov_b32 v0, 2.0 ; v_cvt_f16_f32 v1, v0 ; v_cvt_f32_f16 v2, v1 (reads only v1's written
    // low half) ; exp mrt0 v2 ; s_endpgm.
    #[test]
    fn f16_converts_round_trip() {
        let p = prog(PIXEL, &[0x7e00_02f4, 0x7e02_1500, 0x7e04_1701, 0xf800_0801, 0x8080_8002, 0xbf81_0000, isa::S_CODE_END]);
        let l = lift("t", &p).unwrap();
        assert!(l.hlsl.contains("v1 = f16rne(v0);") && l.hlsl.contains("v2 = asuint(f16tof32(v1 >> 0u));"), "{}", l.hlsl);
        crate::dxc::Dxc::new().unwrap().compile(&l.hlsl, l.profile, DXC_ARGS).unwrap();
    }

    // Pixel quad_perm: v_mov_b32 v1, 1.0 ; v_subrev_f32 v2, v1 (DPP quad_perm 0x55: every lane
    // reads quad lane 1), v1 ; exp mrt0 v2 ; s_endpgm. The quad read, compiled by DXC.
    #[test]
    fn pixel_quad_perm_is_a_quad_read() {
        let p = prog(PIXEL, &[0x7e02_02f2, 0x0a04_02fa, 0xff00_5501, 0xf800_0801, 0x8080_8002, 0xbf81_0000, isa::S_CODE_END]);
        let l = lift("t", &p).unwrap();
        assert!(l.hlsl.contains("QuadReadLaneAt(v1, 1u)"), "{}", l.hlsl);
        crate::dxc::Dxc::new().unwrap().compile(&l.hlsl, l.profile, DXC_ARGS).unwrap();
    }

    // A fused multiply-add is one FMad in DXIL (the PC multiply-add), with no double arithmetic.
    #[test]
    fn fma_is_one_fmad_in_dxil() {
        // v_fma_f32 v4, v1, v2, v3 (VOP3 0x14b) in place of the v_mad_f32 above.
        let p = prog(PIXEL, &[0x7e02_02f0, 0x7e04_02f4, 0x7e06_02f7, 0xd54b_0004, 0x040e_0501, 0xf800_0801, 0x8080_8004, 0xbf81_0000, isa::S_CODE_END]);
        let l = lift("t", &p).unwrap();
        assert!(l.hlsl.contains("fmaf("), "{}", l.hlsl);
        let d = crate::dxc::Dxc::new().unwrap();
        let h = l.hlsl.replace("v1 = 0x3f000000u;", "v1 = WaveReadLaneFirst(0x3f000000u);").replace("v2 = 0x40000000u;", "v2 = WaveReadLaneFirst(0x40000000u);").replace("v3 = 0xc0800000u;", "v3 = WaveReadLaneFirst(0xc0800000u);");
        let dis = d.disassemble(&d.compile(&h, l.profile, DXC_ARGS).unwrap()).unwrap();
        assert!(dis.contains("FMad"), "{dis}");
        assert!(!dis.contains("double") && !dis.contains(" fmul "), "{dis}");
        let dis = d.disassemble(&d.compile(&h, l.profile, CHECK_ARGS).unwrap()).unwrap();
        assert!(dis.contains("double") && !dis.contains("FMad"), "{dis}");
    }
}
