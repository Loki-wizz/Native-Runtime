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

// One file per owner (the audit's independence map); a lane edits its own file and one line here.
mod valu;
use valu::*;
mod salu;
use salu::*;
mod memory;
use memory::*;
mod image;
use image::*;
mod tree;
use tree::*;
mod stage;
use stage::*;
mod prelude;
// Lane F: walk regions as ray queries.
mod rt;
/// Lane G: descriptor forms built in scalar registers (G13).
mod views;
use prelude::*;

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
    /// The container's static samplers the program declares (as `s{reg}, space{space}`), and its
    /// root constants (register, dwords, root parameter index; space 0): what the pipeline's root
    /// signature must hold. The game sets root constants by parameter index, so a runtime
    /// signature with them at another register needs that parameter moved to this register.
    /// gfx builds a variant of the game's root signature with the missing ones (audit A8: the
    /// game may create the pipeline with another program's root signature).
    pub statics: Vec<crate::rootsig::Sampler>,
    pub root_constants: Vec<(u32, u32, u32)>,
    /// Vertex fetches at a fixed place: (input slot, byte offset in the vertex, buffer data
    /// format). gfx picks among a container's store variants by matching them to the pipeline's
    /// input layout (lane X D-04: legacy-vertex variants follow the input layout).
    pub fetches: Vec<(u32, u32, u32)>,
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
    /// A pixel program's input enable word from its container's program blob (fssm.rs; bit 12
    /// the front face, bits 8..11 the position components; D-12).
    pub ps_ena: Option<u32>,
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
            ps_ena: crate::container::fssm(dxbc).and_then(|m| crate::fssm::stage(&m, 5)).and_then(|s| s.ps_ena),
            pos_read: chunk(b"ISG1").and_then(|c| crate::sig::elements(c).ok()).and_then(|e| e.iter().find(|x| x.system_value == 1).map(|x| x.rw_mask)),
        }
    }
}

/// What a scalar register holds when it is not a number the HLSL computes.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Sym {
    /// The pointer of user table T (a 32-bit address).
    Table(u32),
    /// Lane H: user table T's pointer plus a byte offset (`s_add_u32 d, table, k`): loads through
    /// it read the table at that offset.
    TableAt(u32, u32),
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

/// The register space root constants are declared in, at b{root parameter index} (gfx roots.rs
/// moves the game's constants parameters there).
pub const ROOT_CONSTANT_SPACE: u32 = 901;

/// Static samplers: entry k of the cache-wide table (statics.tsv) sits at the shader-visible
/// sampler heap's slot STATIC_SAMPLER_TOP - k (gfx makes that heap 2048 slots, the most a
/// shader-visible sampler heap may have; the game asks for 128).
pub const STATIC_SAMPLER_TOP: u32 = 2047;
static STATIC_TABLE: std::sync::OnceLock<Vec<[u32; 10]>> = std::sync::OnceLock::new();

/// A static sampler's state without its register: filter, address u v w, compare, anisotropy,
/// border, and the bits of mip bias, min lod and max lod.
pub fn sampler_key(s: &crate::rootsig::Sampler) -> [u32; 10] {
    [s.filter, s.address[0], s.address[1], s.address[2], s.compare, s.anisotropy, s.border, s.mip_bias.to_bits(), s.min_lod.to_bits(), s.max_lod.to_bits()]
}

/// Set once, before lifting: the static samplers are then read from the sampler heap's table.
/// Without it (unit tests) they stay `register(s, space)` declarations.
pub fn set_static_samplers(t: Vec<[u32; 10]>) {
    let _ = STATIC_TABLE.set(t);
}
pub fn static_samplers() -> Option<&'static Vec<[u32; 10]>> {
    STATIC_TABLE.get()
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
    /// f16 results round toward zero (s_round_mode), else to nearest even.
    f16_rtz: bool,
    /// Static samplers and root constants the program declares (Lifted::statics, root_constants).
    used_statics: Vec<crate::rootsig::Sampler>,
    used_rc: Vec<(u32, u32, u32)>,
    fetches: Vec<(u32, u32, u32)>,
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
    // A wave64 mask pair starting one below holds r too; a wave32 mask is one register (tree
    // mode knows the size).
    if r > 0 && !(c.tree && !c.w64) {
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
    // A lane mask held in this register (or the wave64 pair it ends) is gone (lane G); a wave32
    // mask is one register (tree mode knows the size).
    c.masks.remove(&r);
    if r > 0 && !(c.tree && !c.w64) {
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
                if let Some(x) = self.sym.get(&code).copied() {
                    // Lane H: an image descriptor's size words, from lane C's view facts.
                    if let Some(e) = compute::tsharp_word(self, x) {
                        return e;
                    }
                    return refuse(format!("s{code} holds {x:?}, used as a number"));
                }
                // The high word of a wave64 mask pair too; a wave32 mask is one register (tree
                // mode knows the size).
                if self.masks.contains(&code) || code > 0 && !(self.tree && !self.w64) && self.masks.contains(&(code - 1)) {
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
                    return refuse(format!("reads v{v} with only its low half written (at {:#x})", self.off));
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

pub fn lift(key: &str, p: &Program) -> Result<Lifted, String> {
    lift_with(key, p, &Env::default())
}

/// VICTORY_REAL_CONSTANTS=1 at conversion: constant buffers are read as real constant buffers
/// at the game's own register (lane C binds CBVs there; the game's constants are on the 256-byte
/// line by lane X's patch). Off: raw views plus a remainder. The cache records which
/// (index.tsv's first line, `constants=real` / `constants=raw`), and gfx stops on a mismatch.
pub fn real_constants() -> bool {
    std::env::var("VICTORY_REAL_CONSTANTS").is_ok_and(|v| v == "1")
}

/// S_ROUND_MODE (guide 12.5 SOPP; MODE.FP_ROUND: bits 1:0 fp32, 3:2 fp16 and fp64; 0 nearest
/// even, 3 toward zero): the f16 results after it round toward zero (`c.f16_rtz`). fp32 rounding
/// other than nearest even, and toward +/- infinity, are refused by name.
fn round_mode(c: &mut Ctx, i: &Inst) -> Result<(), String> {
    let m = i.w[0] & 0xffff;
    if m & 3 != 0 || !matches!(m >> 2 & 3, 0 | 3) || m >> 4 != 0 {
        return refuse(format!("s_round_mode {m:#x} (fp32 rounding other than nearest even, or f16 toward an infinity)"));
    }
    c.f16_rtz = m >> 2 & 3 == 3;
    Ok(())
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
                .fold(0x84222325cbf29ce4u64 ^ real_constants() as u64, |h, w| (h ^ w as u64).wrapping_mul(0x100000001b3));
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

fn lift_mode(key: &str, p: &Program, env: &Env, tree: bool) -> Result<Lifted, String> {
    if p.stage != PIXEL && p.stage != VERTEX && p.stage != COMPUTE && p.stage != NGG {
        return refuse(format!("stage {} is not in slice 1", crate::census::STAGES[p.stage as usize]));
    }
    let code = isa::decode(&p.code).map_err(|e| format!("decode: {}", e.why))?;
    let mut c = Ctx { body: String::new(), written_v: BTreeSet::new(), written_s: BTreeSet::new(), outs: Vec::new(), max_v: 0, max_s: 0, exec_saves: BTreeSet::new(),
        sym: HashMap::new(), bindings: Vec::new(), tables: Vec::new(), decls: Vec::new(), cb_tables: Vec::new(), views: Vec::new(), view_list: Vec::new(), vslots: BTreeSet::new(), attrs: Default::default(), p1: HashMap::new(), scc: false,
        konst: HashMap::new(), cond: Vec::new(), params: Vec::new(), pre: String::new(), nheap: 0, slot_remap: false, vparams: BTreeSet::new(), half: BTreeSet::new(), exchange: false, statics: Vec::new(), group: 0, wave: 0, vcc: false, draw: false, scc_junk: false, fixed: None, iid: false, bary: false, word_ok: false, pos_used: false, tree: false, lane_depth: 0, facts: false, depth: 0, masks: BTreeSet::new(), lane_scc: BTreeSet::new(), uni: BTreeSet::new(), never_skip: false, votes: BTreeSet::new(), wave_scc: BTreeSet::new(), wave_any_at: BTreeSet::new(), w64: false, cur: 0, off: 0, low_ok: false, errs: Vec::new(), dead: BTreeSet::new(), stage: p.stage, snapped: BTreeSet::new(), f16_rtz: false, used_statics: Vec::new(), used_rc: Vec::new(), fetches: Vec::new(), ngg: None, gl: Default::default(), h: Default::default() };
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
        // Every root constants parameter arrives, layout record or not: the program's own blob
        // (fssm.rs, root row kind 0) puts b500's four dwords at the same first register in
        // programs whose layout has no 0x41 record for it.
        let mut consts = lay.constants.clone();
        for (k, x) in rs.params.iter().enumerate() {
            if let Param::Constants { reg, .. } = x {
                if !consts.iter().any(|&(_, i)| i as usize == k) {
                    consts.push((*reg, k as u32));
                }
            }
        }
        if let Some(base) = layout::table_base(p.stage) {
            for &(reg, idx) in &consts {
                let Some(&Param::Constants { reg: r0, num }) = rs.params.get(idx as usize) else {
                    return refuse(format!("root constants b{reg}: parameter {idx} is not root constants"));
                };
                if r0 != reg {
                    return refuse(format!("root constants b{reg}: parameter {idx} is b{r0}"));
                }
                let off = first(idx as usize);
                // By parameter index, the game's own key for root constants (it sets them with
                // SetGraphicsRoot32BitConstants(index)): gfx rewrites each game constants
                // parameter k to b{k} in ROOT_CONSTANT_SPACE (lanes H and C), so the register the
                // program's own root signature names (which differs from the pipeline's) is unused.
                let names: Vec<String> = (0..num).map(|j| format!("rc{idx}_{j}")).collect();
                c.decls.push(format!("cbuffer rc{idx} : register(b{idx}, space{ROOT_CONSTANT_SPACE}) {{ uint {}; }};", names.join(", ")));
                c.used_rc.push((reg, num, idx));
                for j in 0..num {
                    let r = base + off + j;
                    c.sym.remove(&r);
                    c.written_s.insert(r);
                    c.max_s = c.max_s.max(r);
                    writeln!(c.body, "    s{r} = rc{idx}_{j};").unwrap();
                }
            }
        }
    }
    // persp_center in v0/v1 is the first block when the container's pixel inputs are only
    // linear or constant: no sample or centroid block comes before it. SV_Position (PSV kind
    // 3) is allowed: the position blocks come after every interpolation block.
    // SV_ClipDistance read by a pixel program (PSV kind 6) is an interpolated attribute like any
    // other; SV_IsFrontFace (13) is a block after the position ones (stage.rs).
    let weights_ok = env.psv_inputs.as_ref().is_some_and(|ins| ins.iter().all(|x| (matches!(x.kind, 0 | 6) && matches!(x.interpolation, 1 | 2)) || matches!(x.kind, 3 | 13)));
    // The stage's launch state: what its entry registers hold (one function per stage).
    let numthreads = match p.stage {
        PIXEL => { pixel_prologue(&mut c, env, &code, weights_ok)?; None }
        VERTEX => { vertex_prologue(&mut c, env, &code)?; None }
        // Lane G: the mesh stage's launch registers are set where its tree is cut (ngg::mesh).
        NGG => None,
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
                "s_round_mode" => {
                    if let Err(e) = round_mode(&mut c, i) {
                        c.refused(i, e);
                    }
                }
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
    // Screen-door fade (list slot 142; lane C's root constants at b3): the game's per-quad sample
    // mask, 16 bits a pixel, pixel (x & 1, y & 1) at bit 16 * ((y & 1) * 2 + (x & 1)) (AMD's
    // PA_SC_AA_MASK layout), written as the pixel's coverage. All ones (lane C's default) is no
    // fade. VICTORY_FADE_MASK=0: not declared (a root signature without the parameter).
    let fade = p.stage == PIXEL && c.ngg.is_none() && std::env::var("VICTORY_FADE_MASK").map_or(true, |v| v != "0");
    let ins = if fade {
        writeln!(h, "cbuffer lane_c_fade : register(b3, space{LANE_C_SPACE}) {{ uint2 fade_; }};").unwrap();
        let pos = if ins.starts_with("In ") { String::new() } else { format!("{}float4 fpos_ : SV_Position", if ins.is_empty() { "" } else { ", " }) };
        format!("{ins}{pos}{}out uint cov_ : SV_Coverage", if ins.is_empty() && pos.is_empty() { "" } else { ", " })
    } else {
        ins
    };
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
    if fade {
        let q = if ins.starts_with("In ") { "i.pos_" } else { "fpos_" };
        writeln!(h, "    cov_ = (((uint({q}.y) & 1u) != 0u ? fade_.y : fade_.x) >> ((uint({q}.x) & 1u) * 16u)) & 0xffffu;").unwrap();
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
        statics: c.used_statics.clone(),
        root_constants: c.used_rc.clone(),
        fetches: c.fetches.clone(),
    })
}

/// One instruction other than a scalar branch or stop (SOPP), as either walk runs it.
fn step(c: &mut Ctx, i: &Inst, stage: u32, weights_ok: bool) -> Result<(), String> {
    let uni_load = uniform_load(c, i);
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
    // Any other vector write (interpolation, compares into VGPRs, loads from per-thread
    // addresses): not known uniform.
    uniform_after(c, i, uni_load);
    Ok(())
}

/// Rewrite the refusal caches (if LIFT_STRUCT_CACHE is set), dropping stale tags.
pub fn save_structure_cache() {
    for c in caches() {
        c.save();
    }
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
        assert!(ln.hlsl.contains("void main(float4 fpos_ : SV_Position, out uint cov_ : SV_Coverage)") && !ln.hlsl.contains("SV_Target"), "{}", ln.hlsl);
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

    // v_mov_b32 v1, 1.0 ; v_mov_b32_sdwa v8, v1 (dst_sel WORD_0, dst_unused PRESERVE: v8 was
    // never written, so only its low half is defined) ; v_cvt_f32_f16 v2, v8 (low half: fine) ;
    // exp mrt0 v2 ; s_endpgm. A full read of v8 instead is refused.
    #[test]
    fn sdwa_word0_kept_into_an_unwritten_register() {
        let p = prog(PIXEL, &[0x7e02_02f2, 0x7e10_02f9, 0x0006_1401, 0x7e04_1708, 0xf800_0801, 0x8080_8002, 0xbf81_0000, isa::S_CODE_END]);
        let l = lift("t", &p).unwrap();
        assert!(l.hlsl.contains("v8 = ((("), "{}", l.hlsl);
        crate::dxc::Dxc::new().unwrap().compile(&l.hlsl, l.profile, DXC_ARGS).unwrap();
        let q = prog(PIXEL, &[0x7e02_02f2, 0x7e10_02f9, 0x0006_1401, 0xf800_0801, 0x8080_8008, 0xbf81_0000, isa::S_CODE_END]);
        assert!(lift("t", &q).err().unwrap().contains("reads v8 with only its low half written"));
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

    // v_mov v1, 0xffff ; v_mov v2, 1 ; v_cmp_le_i16 vcc, v1, v2 (-1 <= 1 as i16) ;
    // v_mov v4, 1.0 ; v_cndmask v3, 0, v4, vcc ; exp mrt0 v3 ; s_endpgm.
    #[test]
    fn i16_compare_reads_signed_low_halves() {
        let p = prog(PIXEL, &[0x7e02_02ff, 0x0000_ffff, 0x7e04_0281, 0x7d16_0501, 0x7e08_02f2, 0x0206_0880, 0xf800_0801, 0x8080_8003, 0xbf81_0000, isa::S_CODE_END]);
        let l = lift("t", &p).unwrap();
        assert!(l.hlsl.contains("asint(asuint(asint(v1 << 16u) >> 16)) <= asint(asuint(asint(v2 << 16u) >> 16))"), "{}", l.hlsl);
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
