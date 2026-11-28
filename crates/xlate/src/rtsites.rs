//! Ported from our own night base (batch-night 35337113 and later, its final state).
//!
//! The title's inlined ray-tracing traversal loops, found in a program's machine code
//! (native ray tracing, `crate::nativert`; `scratch/nativedxr/FINDINGS.md` §3).
//!
//! The console compiler lowers each inline `RayQuery` to one of two routines:
//!
//! - **Shape A**: a per-lane walk with `image_bvh64_intersect_ray`, a lane-interleaved LDS short
//!   stack popped with `ds_wrxchg_rtn_b32`, a status register (3 = going on);
//! - **Shape B**: a wave-coherent top level (`image_bvh_intersect_ray` on an SGPR node, a vote
//!   on the children, `v_lshl_or_b32 _, s, 3, 6`), with a per-lane bottom level below it like
//!   shape A's, with `image_bvh_intersect_ray`.
//!
//! A site is one traversal: one stack pop. The native path needs none of this (the loops walk
//! the image as written); the finder is what verify mode copies loops by, and what reports
//! how many traversals a program has.

use crate::gfx10::{self, Fields, Flow, Instruction, Operand};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Shape {
    A,
    B,
}

/// The ray operand registers of a node test: the node pointer (1 or 2 VGPRs), the extent (the
/// committed distance), origin, direction, inverse direction.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RayRegs {
    pub node: Vec<u8>,
    pub extent: u8,
    pub origin: [u8; 3],
    pub direction: [u8; 3],
    pub inverse: [u8; 3],
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Site {
    pub shape: Shape,
    /// The per-lane loop: its first instruction and its last back edge (byte offsets).
    pub lane_loop: (usize, usize),
    /// Shape B's top-level loop.
    pub top_loop: Option<(usize, usize)>,
    /// Where the traversal goes when it is done: the loop's (shape B: the top loop's) exit.
    pub exit: usize,
    /// The stack pop.
    pub pop: usize,
    /// The node tests of the traversal (shape B: the top level's first).
    pub tests: Vec<usize>,
    /// The world ray: the per-lane test's operands (shape A, as they are at the loop's entry),
    /// the top-level test's (shape B).
    pub ray: RayRegs,
    /// The SGPRs of the node test's descriptor (shape A: base 0, the structure's address in
    /// the 64-bit pointer; shape B: the structure's address in dwords 0-1).
    pub descriptor: u8,
    /// The accept code: from the reciprocal of the triangle's denominator to the last write of
    /// the committed distance in the loop.
    pub accept: Option<(usize, usize)>,
    /// The committed-result VGPRs: written by the accept code and read after the exit before
    /// being written again (the committed distance first).
    pub committed: Vec<u8>,
    /// The ray's minimum distance, if the accept code compares the distance with one.
    pub tmin: Option<u8>,
    /// The instance mask the traversal's own code tests instance records against
    /// ([`instance_mask`]).
    pub mask: Mask,
}

/// What a traversal tests an instance's mask with: the console's instance record holds
/// `ID:24, Mask:8` at +48 (`scratch/nativedxr/FINDINGS.md` §3), and the title's code goes
/// into an instance only if `(+48 & L) != 0` for a mask `L` of the top byte alone.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mask {
    /// Every test in the traversal is against this byte, a literal (`L = byte << 24`).
    Literal(u8),
    /// Every test is against this SGPR (a value not known from the code alone).
    Scalar(u8),
    /// No such test found, tests of other forms, or tests that differ.
    Unknown,
}

/// The instance mask the instructions of `range` test instance records against: each
/// `v_cmp_ne_u32 D, 0, X` where `X = v_and_b32 L, Y`, `Y` the first dword a `global_load`
/// read at `A` (no offset) with `A = v_or_b32 48, _` (a 64-byte-aligned record's +48), `L` a
/// literal of the top byte alone or an SGPR, and `D` gating the instance: `s_and_b32 E, _, D`
/// (or `D` itself) taken into EXEC by the next `s_and_saveexec_b32 _, E`. The lanes that fail
/// leave the instance with no node to go to (the title's code: none is set before the gate),
/// so an instance that fails the test gives the traversal nothing. Every such read of a
/// record's +48 in `range` must be tested (it is what holds the instance's BLAS pointer, +56):
/// one that is not leaves the traversal [`Mask::Unknown`]; so do tests that differ. What this
/// does not see: a path into an instance that reads its record by another address form.
fn instance_mask(range: &[Instruction], jumps: &[(usize, usize)], wave64: bool) -> Mask {
    use std::collections::HashMap;
    let name = |i: &Instruction| i.name().unwrap_or("");
    const ZERO: u8 = 128;
    const FORTY_EIGHT: u8 = 128 + 48;
    // VGPR -> what it holds: the record's address at +48, the +48 dword, that dword masked.
    #[derive(Clone, Copy, PartialEq)]
    enum Holds {
        At48,
        Field48(usize),
        Masked(Mask, usize),
    }
    let mut holds: HashMap<u8, Holds> = HashMap::new();
    let mut found: Vec<Mask> = Vec::new();
    let mut other = false;
    // Per +48 load: whether its dword reaches a gated test (every one must: else a path takes
    // the record without the test).
    let mut tested: Vec<bool> = Vec::new();
    for (k, inst) in range.iter().enumerate() {
        let n = name(inst);
        let fields = inst.fields(wave64);
        let mut set = None;
        match &fields {
            Fields::Valu(v) if v.sdwa.is_none() && v.dpp.is_none() => match (n, v.src.as_slice()) {
                ("v_or_b32", [Operand::Const(FORTY_EIGHT), Operand::Vector { .. }]) => set = Some(Holds::At48),
                ("v_and_b32", [a, Operand::Vector { reg, .. }]) | ("v_and_b32", [Operand::Vector { reg, .. }, a])
                    if matches!(holds.get(reg), Some(Holds::Field48(_))) =>
                {
                    let Some(&Holds::Field48(id)) = holds.get(reg) else { unreachable!() };
                    set = match *a {
                        Operand::Literal(l) if l & 0x00FF_FFFF == 0 && l != 0 => Some(Holds::Masked(Mask::Literal((l >> 24) as u8), id)),
                        Operand::Scalar { code, .. } if code < 106 => Some(Holds::Masked(Mask::Scalar(code), id)),
                        // (the ID's bits and the like: no mask)
                        _ => None,
                    };
                }
                ("v_cmp_ne_u32", [Operand::Const(ZERO), Operand::Vector { reg, .. }]) => {
                    if let Some(Holds::Masked(m, id)) = holds.get(reg).copied() {
                        let gated = match v.dst {
                            Some(Operand::Scalar { code: d, .. }) => gates(&range[k + 1..], d, wave64),
                            _ => false,
                        };
                        if gated {
                            found.push(m);
                            tested[id] = true;
                        } else {
                            other = true
                        }
                    }
                }
                _ => {}
            },
            Fields::Flat { addr: Some(Operand::Vector { reg, .. }), offset: 0, saddr, .. }
                if n == "global_load_dwordx4"
                    && holds.get(reg) == Some(&Holds::At48)
                    && saddr.is_none_or(|s| matches!(s, Operand::Scalar { code: 125, .. })) =>
            {
                tested.push(false);
                set = Some(Holds::Field48(tested.len() - 1));
            }
            _ => {}
        }
        let (written, _) = vector_use(inst, wave64);
        for w in &written {
            holds.remove(w);
        }
        if let (Some(h), Some(&first)) = (set, written.first()) {
            holds.insert(first, h);
        }
    }
    let (scalar, scalar_other) = scalar_tests(range, jumps, wave64);
    found.extend(scalar);
    let untested = tested.contains(&false);
    match found.first() {
        Some(&m) if !other && !scalar_other && !untested && found.iter().all(|&f| f == m) => m,
        _ => Mask::Unknown,
    }
}

/// The SGPRs an instruction writes.
fn sgprs_written(fields: &Fields) -> Vec<u8> {
    let scalar = |o: &Option<Operand>| match *o {
        Some(Operand::Scalar { code, dwords }) => (0..dwords).map(|k| code + k).collect(),
        _ => Vec::new(),
    };
    match fields {
        Fields::Sop { dst, .. } => scalar(dst),
        Fields::Smem { data, .. } => scalar(data),
        Fields::Valu(v) => [scalar(&v.dst), scalar(&v.carry)].concat(),
        _ => Vec::new(),
    }
}

/// The wave-coherent form of the instance mask test (shape B's top level), as the title's
/// code has it: with `B` the record's address (an SGPR pair),
///
/// ```text
/// s_cmp_eq_u32 k, 6 ; s_cselect_b32 C, exec_lo, 0      C: the lanes if the node is an instance
/// s_or_b32 X, B, 48 ; v_mov_b32 R, X
/// v_cndmask_b32 Q, B, R, C ; v_readfirstlane_b32 P, Q  P: B + 48 for an instance
/// s_mov_b32 P+1, B+1 ; s_load_dwordx4 D, P[0:1]        D: the record's +48 dword
/// s_and_b32 A, D, lit(L) ; s_cmp_lg_u32 A, 0 ; s_cselect_b32 E, exec_lo, 0
/// s_and_b32 ..E.. (any number) ; s_cmp_lg_u32 G, 0 ; s_cbranch_scc0     skips the instance
/// ```
///
/// For an instance node, the code past the branch (going into it) runs only if
/// `(+48 & L) != 0`. Returns the masks of such tests, and whether a test of this form had a
/// link missing or a read of the record is not under a test (then the traversal's mask is not
/// taken).
fn scalar_tests(range: &[Instruction], jumps: &[(usize, usize)], wave64: bool) -> (Vec<Mask>, bool) {
    use std::collections::HashMap;
    const ZERO: u8 = 128;
    const FORTY_EIGHT: u8 = 128 + 48;
    const SIX: u8 = 128 + 6;
    const EXEC: u8 = 126;
    const NULL: u8 = 125;
    const VCC: u8 = 106;
    #[derive(Clone, Copy, PartialEq)]
    enum S {
        At48(u8),
        // (with the move's or the pick's number: one value of the register)
        Hi(u8, u32),
        Picked(u8, u32),
        Instance,
        // (the loads' ids, a bit each: which loads of +48 the value comes from)
        Field48(u64),
        Masked(u8, u64),
        Lanes(u8, u64),
        // (VCC: the lanes of an instance node, `s_and_b32 vcc_lo, exec_lo, C`)
        InstanceVcc,
    }
    #[derive(Clone, Copy, PartialEq)]
    enum V {
        Mov48(u8),
        Sel(u8),
    }
    let mut s: HashMap<u8, S> = HashMap::new();
    let mut v: HashMap<u8, V> = HashMap::new();
    let (mut found, mut other) = (Vec::new(), false);
    // The +48 loads (a bit each) and those whose dword reaches a branch on the test; each
    // load's offset and address (the numbers of its registers' values); each branch on a test,
    // its target and the loads it tests.
    let (mut loads, mut tested) = (0u32, 0u64);
    let mut reads: Vec<(usize, (u32, u32))> = Vec::new();
    let mut branches: Vec<(usize, usize, u64)> = Vec::new();
    let mut picks = 0u32;
    // The branches taken only for a node that is no instance.
    let mut skips: Vec<usize> = Vec::new();
    // The last scalar compare and what it compared (`None`: anything else since).
    let mut cmp: Option<(&str, Option<S>)> = None;
    let sc = |o: &Operand| match *o {
        Operand::Scalar { code, .. } => Some(code),
        _ => None,
    };
    for inst in range {
        let n = inst.name().unwrap_or("");
        if n == "s_nop" || n == "s_waitcnt" {
            continue;
        }
        let fields = inst.fields(wave64);
        let (mut set_s, mut set_v) = (None, None);
        let mut next_cmp = None;
        match &fields {
            Fields::Sop { src, .. } => match (n, src.as_slice()) {
                ("s_or_b32", [Operand::Scalar { code: b, .. }, Operand::Const(FORTY_EIGHT)])
                | ("s_or_b32", [Operand::Const(FORTY_EIGHT), Operand::Scalar { code: b, .. }]) => set_s = Some(S::At48(*b)),
                // (the high half of the pair `code - 1`, if that is what it is: the load checks)
                ("s_mov_b32", [Operand::Scalar { code, .. }]) if *code > 0 => {
                    picks += 1;
                    set_s = Some(S::Hi(code - 1, picks));
                }
                ("s_and_b32", [a, Operand::Literal(l)]) | ("s_and_b32", [Operand::Literal(l), a])
                    if matches!(sc(a).and_then(|c| s.get(&c)), Some(S::Field48(_))) && l & 0x00FF_FFFF == 0 && *l != 0 =>
                {
                    let Some(&S::Field48(ids)) = sc(a).and_then(|c| s.get(&c)) else { unreachable!() };
                    set_s = Some(S::Masked((l >> 24) as u8, ids));
                }
                ("s_and_b32", [Operand::Scalar { code: EXEC, .. }, Operand::Scalar { code: c, .. }])
                    if s.get(c) == Some(&S::Instance) && matches!(fields, Fields::Sop { dst: Some(Operand::Scalar { code: VCC, .. }), .. }) =>
                {
                    set_s = Some(S::InstanceVcc);
                }
                ("s_and_b32", [a, b]) => {
                    let lanes: Vec<(u8, u64)> = [a, b]
                        .iter()
                        .filter_map(|o| match sc(o).and_then(|c| s.get(&c)) {
                            Some(S::Lanes(l, ids)) => Some((*l, *ids)),
                            _ => None,
                        })
                        .collect();
                    match lanes[..] {
                        [(l, ids)] => set_s = Some(S::Lanes(l, ids)),
                        [(l, i), (m, j)] if l == m => set_s = Some(S::Lanes(l, i | j)),
                        [_, _] => other = true,
                        _ => {}
                    }
                }
                ("s_cmp_eq_u32", [Operand::Scalar { .. }, Operand::Const(SIX)]) | ("s_cmp_eq_u32", [Operand::Const(SIX), Operand::Scalar { .. }]) => {
                    next_cmp = Some(("instance", None));
                }
                ("s_cmp_lg_u32", [a, Operand::Const(ZERO)]) => {
                    next_cmp = Some(("nonzero", sc(a).and_then(|c| s.get(&c).copied())));
                }
                ("s_cselect_b32", [Operand::Scalar { code: EXEC, .. }, Operand::Const(ZERO)]) => match cmp {
                    Some(("instance", _)) => set_s = Some(S::Instance),
                    Some(("nonzero", Some(S::Masked(l, ids)))) => set_s = Some(S::Lanes(l, ids)),
                    _ => {}
                },
                _ => {}
            },
            // (taken only for a node that is no instance: the pick then is the node, not its record)
            Fields::Sopp { .. } if n == "s_cbranch_vccz" && s.get(&VCC) == Some(&S::InstanceVcc) => skips.push(inst.offset),
            Fields::Sopp { imm } if n == "s_cbranch_scc0" => {
                if let Some(("nonzero", Some(S::Lanes(l, ids)))) = cmp {
                    found.push(Mask::Literal(l));
                    tested |= ids;
                    let target = (inst.offset as i64 + 4 + 4 * i64::from(*imm as i16)) as usize;
                    branches.push((inst.offset, target, ids));
                }
            }
            Fields::Smem { data: Some(Operand::Scalar { dwords: 4, .. }), base: Operand::Scalar { code: p, .. }, offset: 0, soffset, .. }
                if n == "s_load_dwordx4" && matches!(soffset, Operand::Scalar { code: NULL, .. }) =>
            {
                match (s.get(p), s.get(&(p + 1))) {
                    (Some(&S::Picked(b, pick)), Some(&S::Hi(h, hi))) if b == h => {
                        if loads == 64 {
                            other = true;
                        } else {
                            set_s = Some(S::Field48(1 << loads));
                            loads += 1;
                            reads.push((inst.offset, (pick, hi)));
                        }
                    }
                    // (the same shape with a link this does not know: not taken)
                    (Some(S::Picked(..)), _) => other = true,
                    _ => {}
                }
            }
            Fields::Valu(x) if x.sdwa.is_none() && x.dpp.is_none() => match (n, x.src.as_slice()) {
                ("v_mov_b32", [Operand::Scalar { code, .. }]) => {
                    if let Some(S::At48(b)) = s.get(code) {
                        set_v = Some(V::Mov48(*b));
                    }
                }
                ("v_cndmask_b32", [Operand::Scalar { code: b, .. }, Operand::Vector { reg, .. }, Operand::Scalar { code: c, .. }]) => {
                    if v.get(reg) == Some(&V::Mov48(*b)) && s.get(c) == Some(&S::Instance) {
                        set_v = Some(V::Sel(*b));
                    }
                }
                ("v_readfirstlane_b32", [Operand::Vector { reg, .. }]) => {
                    if let Some(V::Sel(b)) = v.get(reg) {
                        picks += 1;
                        set_s = Some(S::Picked(*b, picks));
                    }
                }
                _ => {}
            },
            _ => {}
        }
        for w in sgprs_written(&fields) {
            s.remove(&w);
        }
        if let (Some(h), Fields::Sop { dst: Some(Operand::Scalar { code, .. }), .. } | Fields::Smem { data: Some(Operand::Scalar { code, .. }), .. }) = (set_s, &fields) {
            s.insert(*code, h);
        }
        if let (Some(h), Fields::Valu(x)) = (set_s, &fields)
            && let Some(Operand::Scalar { code, .. }) = x.dst
        {
            s.insert(code, h);
        }
        let (written, _) = vector_use(inst, wave64);
        for w in &written {
            v.remove(w);
        }
        if let (Some(h), Some(&first)) = (set_v, written.first()) {
            v.insert(first, h);
        }
        // SCC lives on past what does not write it (moves, selects, vector and memory work).
        let keeps_scc = matches!(fields, Fields::Valu(_) | Fields::Smem { .. })
            || matches!(n, "s_mov_b32" | "s_movk_i32" | "s_mov_b64" | "s_cselect_b32");
        cmp = if next_cmp.is_some() || !keeps_scc { next_cmp } else { cmp };
    }
    // Every +48 load must reach a branch on its test, or read the same address again where
    // only such a branch's taken-in side gets to: after it, before its target, no branch of the
    // program landing in between but those taken only for a node that is no instance (whose
    // pick is the node itself). Else a path takes the record without the test.
    let covered = |k: usize| {
        let (at, address) = reads[k];
        branches.iter().any(|&(b, target, ids)| {
            b < at
                && at < target
                && (0..reads.len()).any(|t| ids & 1 << t != 0 && reads[t].1 == address)
                && !jumps.iter().any(|&(from, j)| b < j && j <= at && !skips.contains(&from))
        })
    };
    let untested = (0..reads.len()).any(|k| tested & 1 << k == 0 && !covered(k));
    (found, other || untested)
}

/// Whether the lane mask in SGPR `d` gates EXEC at once: before `d` is written again, an
/// `s_and_b32 e, x, d` (or `d` itself) is the source of an `s_and_saveexec_b32`.
fn gates(after: &[Instruction], d: u8, wave64: bool) -> bool {
    let mut e = d;
    for inst in after.iter().take(8) {
        let n = inst.name().unwrap_or("");
        let Fields::Sop { dst, src, .. } = inst.fields(wave64) else { continue };
        let reads = |code: u8| src.iter().any(|o| matches!(o, Operand::Scalar { code: c, .. } if *c == code));
        match n {
            "s_and_b32" if reads(e) => match dst {
                Some(Operand::Scalar { code, .. }) => e = code,
                _ => return false,
            },
            "s_and_saveexec_b32" => return reads(e),
            _ if matches!(dst, Some(Operand::Scalar { code, .. }) if code == e) => return false,
            _ => {}
        }
    }
    false
}

fn vgprs_of(op: &Operand) -> Vec<u8> {
    match *op {
        Operand::Vector { reg, dwords } => (0..dwords).map(|k| reg + k).collect(),
        _ => Vec::new(),
    }
}

/// VGPRs an instruction writes and reads (roughly: destinations and sources of its fields).
fn vector_use(inst: &Instruction, wave64: bool) -> (Vec<u8>, Vec<u8>) {
    let (mut w, mut r) = (Vec::new(), Vec::new());
    match inst.fields(wave64) {
        Fields::Valu(v) => {
            if let Some(d) = &v.dst {
                w.extend(vgprs_of(d));
            }
            for s in &v.src {
                r.extend(vgprs_of(s));
            }
            // v_cndmask and friends keep the old value in lanes that do not run.
        }
        Fields::Flat { dst, addr, data, .. } => {
            if let Some(d) = dst {
                w.extend(vgprs_of(&d));
            }
            for o in [addr, data].into_iter().flatten() {
                r.extend(vgprs_of(&o));
            }
        }
        Fields::Buffer { data, addr, .. } => {
            r.extend(vgprs_of(&addr));
            if let Some(d) = data {
                if inst.name().unwrap_or("").contains("store") {
                    r.extend(vgprs_of(&d));
                } else {
                    w.extend(vgprs_of(&d));
                }
            }
        }
        Fields::Image { data, addr, .. } => {
            w.extend(vgprs_of(&data));
            for a in &addr {
                r.extend(vgprs_of(a));
            }
        }
        Fields::Ds { dst, addr, data, .. } => {
            if let Some(d) = dst {
                w.extend(vgprs_of(&d));
            }
            for o in addr.iter().chain(&data) {
                r.extend(vgprs_of(o));
            }
        }
        _ => {}
    }
    (w, r)
}

fn regs(addr: &[Operand]) -> Vec<u8> {
    addr.iter().flat_map(vgprs_of).collect()
}

/// The traversal sites of `code`.
pub fn find(code: &[u8], wave64: bool) -> Result<Vec<Site>, crate::ShaderError> {
    let list = gfx10::decode(code)?;
    let name = |i: &Instruction| i.name().unwrap_or("");
    let at = |off: usize| list.partition_point(|i| i.offset < off);
    // Loops by their back edges: (first instruction, last back edge), merged by target.
    let mut loops: Vec<(usize, usize)> = Vec::new();
    // Branches out of a range, by target.
    let mut jumps: Vec<(usize, usize)> = Vec::new();
    for inst in &list {
        let flow = gfx10::control(inst, code.len(), |a| list[..at(a)].last())?;
        if let Flow::Jump(t) | Flow::Branch(t) = flow {
            jumps.push((inst.offset, t));
            if t <= inst.offset {
                match loops.iter_mut().find(|l| l.0 == t) {
                    Some(l) => l.1 = l.1.max(inst.offset),
                    None => loops.push((t, inst.offset)),
                }
            }
        }
    }
    let innermost = |off: usize, outside: Option<(usize, usize)>| {
        loops
            .iter()
            .copied()
            .filter(|l| l.0 <= off && off <= l.1 && outside.is_none_or(|o| o.0 <= l.0 && l.1 <= o.1 && *l != o))
            .min_by_key(|l| l.1 - l.0)
    };
    // The loops around `inner`, innermost first.
    let enclosing = |inner: (usize, usize)| {
        let mut v: Vec<(usize, usize)> = loops
            .iter()
            .copied()
            .filter(|l| l.0 <= inner.0 && inner.1 <= l.1 && *l != inner)
            .collect();
        v.sort_by_key(|l| l.1 - l.0);
        v
    };
    let tests_in = |l: (usize, usize)| -> Vec<&Instruction> {
        list[at(l.0)..at(l.1 + 1)]
            .iter()
            .filter(|i| name(i).starts_with("image_bvh"))
            .collect()
    };
    let size = |off: usize| list.get(at(off)).map_or(4, |i| 4 * i.words.len());
    // The exit of loop `l`: the target most branches out of it take, else its fall-through.
    let exit_of = |l: (usize, usize)| {
        let mut out: Vec<usize> = jumps
            .iter()
            .filter(|(from, to)| l.0 <= *from && *from <= l.1 && (*to > l.1 + size(l.1) || *to < l.0))
            .map(|j| j.1)
            .collect();
        out.sort_unstable();
        let fall = l.1 + size(l.1);
        let mut best = (0, fall);
        let mut k = 0;
        while k < out.len() {
            let n = out[k..].iter().take_while(|&&x| x == out[k]).count();
            if n > best.0 {
                best = (n, out[k]);
            }
            k += n;
        }
        // A fall-through counts as one way out.
        if best.0 <= 1 { fall } else { best.1 }
    };
    let ray_of = |t: &Instruction| -> Option<(RayRegs, u8)> {
        let Fields::Image { addr, rsrc, .. } = t.fields(wave64) else {
            return None;
        };
        let r = regs(&addr);
        let wide = name(t) == "image_bvh64_intersect_ray";
        let n = if wide { 2 } else { 1 };
        if r.len() != n + 10 {
            return None;
        }
        let Operand::Scalar { code, .. } = rsrc else { return None };
        Some((
            RayRegs {
                node: r[..n].to_vec(),
                extent: r[n],
                origin: [r[n + 1], r[n + 2], r[n + 3]],
                direction: [r[n + 4], r[n + 5], r[n + 6]],
                inverse: [r[n + 7], r[n + 8], r[n + 9]],
            },
            code,
        ))
    };
    let mut sites = Vec::new();
    for pop in list.iter().filter(|i| name(i) == "ds_wrxchg_rtn_b32") {
        let Some(lane) = innermost(pop.offset, None) else { continue };
        let lane_tests = tests_in(lane);
        let Some(&lane_test) = lane_tests.first() else { continue };
        // Shape B: an enclosing loop with a node test of its own and the wave vote.
        let top = enclosing(lane).into_iter().find(|t| {
            let range = &list[at(t.0)..at(t.1 + 1)];
            let own_test = tests_in(*t).iter().any(|i| i.offset < lane.0 || i.offset > lane.1);
            let vote = range.iter().any(|i| {
                name(i) == "v_lshl_or_b32"
                    && matches!(&i.fields(wave64), Fields::Valu(v)
                        if matches!(v.src.as_slice(), [Operand::Scalar { .. }, Operand::Const(131), Operand::Const(134)]))
            });
            own_test && vote
        });
        let shape = if top.is_some() { Shape::B } else { Shape::A };
        let mut tests: Vec<usize> = Vec::new();
        if let Some(t) = top {
            tests.extend(tests_in(t).iter().filter(|i| i.offset < lane.0 || i.offset > lane.1).map(|i| i.offset));
        }
        tests.extend(lane_tests.iter().map(|i| i.offset));
        let world = match top {
            Some(t) => tests_in(t).into_iter().find(|i| i.offset < lane.0 || i.offset > lane.1).unwrap_or(lane_test),
            None => lane_test,
        };
        let Some((ray, descriptor)) = ray_of(world) else { continue };
        let Some((lane_ray, _)) = ray_of(lane_test) else { continue };
        let Fields::Image { data, .. } = lane_test.fields(wave64) else { continue };
        let Operand::Vector { reg: result, .. } = data else { continue };
        // The accept code: the reciprocal of the result's denominator, to the last write of
        // the committed distance in the loop.
        let body = &list[at(lane_test.offset)..at(lane.1 + 1)];
        let start = body.iter().find(|i| {
            name(i) == "v_rcp_f32" && vector_use(i, wave64).1.contains(&(result + 1))
        });
        let accept = start.and_then(|s| {
            let last = body
                .iter()
                .filter(|i| i.offset >= s.offset && vector_use(i, wave64).0.contains(&lane_ray.extent))
                .map(|i| i.offset)
                .max()?;
            Some((s.offset, last))
        });
        let exit = exit_of(top.unwrap_or(lane));
        let mut committed = Vec::new();
        let mut tmin = None;
        if let Some((a, b)) = accept {
            let region = &list[at(a)..at(b + 1)];
            let mut written: Vec<u8> = region.iter().flat_map(|i| vector_use(i, wave64).0).collect();
            written.sort_unstable();
            written.dedup();
            let mut seen = Vec::new();
            for i in &list[at(exit)..] {
                let (w, r) = vector_use(i, wave64);
                for x in r {
                    if !seen.contains(&x) {
                        seen.push(x);
                        if written.contains(&x) && !committed.contains(&x) {
                            committed.push(x);
                        }
                    }
                }
                seen.extend(w);
            }
            committed.sort_unstable_by_key(|&x| (x != lane_ray.extent, x));
            // The distance compared with something other than the committed distance.
            tmin = region.iter().find_map(|i| {
                let n = name(i);
                if !(n.starts_with("v_cmp") && n.ends_with("_f32")) {
                    return None;
                }
                let Fields::Valu(v) = i.fields(wave64) else { return None };
                let vs: Vec<u8> = v.src.iter().flat_map(vgprs_of).collect();
                (vs.len() == 2 && !vs.contains(&lane_ray.extent)).then(|| vs[1])
            });
        }
        let whole = top.unwrap_or(lane);
        let mask = instance_mask(&list[at(whole.0)..at(whole.1 + 1)], &jumps, wave64);
        sites.push(Site {
            mask,
            shape,
            lane_loop: lane,
            top_loop: top,
            exit,
            pop: pop.offset,
            tests,
            ray,
            descriptor,
            accept,
            committed,
            tmin,
        });
    }
    Ok(sites)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bytes(w: &[u32]) -> Vec<u8> {
        w.iter().flat_map(|w| w.to_le_bytes()).collect()
    }

    /// `image_bvh64_intersect_ray v[39:42], [v39,v40,v18,v21,v23,v26,v19,v22,v24,v41,v42,v43],
    /// s[0:3]` as the title encodes it.
    const BVH64: [u32; 5] = [0xF19C_9F07, 0x0000_2727, 0x1715_1228, 0x1816_131A, 0x002B_2A29];

    /// A shape-A loop: a pop, the node test, the triangle's accept code, the back edge.
    fn shape_a() -> Vec<u32> {
        shape_a_with(&[])
    }

    /// [`shape_a`] with `extra` after the pop.
    fn shape_a_with(extra: &[u32]) -> Vec<u32> {
        let mut w = vec![
            0x7E42_0280 | 0x12 << 17, // v_mov_b32 v18, 0 (extent before the loop) -- placeholder
        ];
        w[0] = 0x7E24_0280; // v_mov_b32 v18, 0
        let header = 4 * w.len() as u32;
        // ds_wrxchg_rtn_b32 v35, v33, v35
        w.extend([0xD8B4_0000, 0x2300_2321]);
        w.extend(extra);
        w.extend(BVH64);
        // v_rcp_f32 v33, v40
        w.push(0x7E42_5528);
        // v_mul_legacy_f32 v36, v33, v39 (VOP2 0x07)
        w.push(0x0E48_4F21);
        // v_cmp_lt_f32 s0, v36, v7 (VOP3 0x401... use VOPC v_cmp_lt_f32 vcc, v36, v7: 0x7C02_0F24)
        w.push(0x7C02_0F24);
        // v_cndmask_b32 v18, v36, v18, vcc
        w.push(0x0224_2524);
        // s_cbranch_scc1 header
        let here = 4 * w.len() as u32;
        let simm = (header as i32 - (here as i32 + 4)) / 4;
        w.push(0xBF85_0000 | (simm as u32 & 0xFFFF));
        // after the loop: a store of v18
        w.extend([0xE070_1000, 0x8003_1200]); // buffer_store_dword v18, v0, s[12:15]
        w.push(0xBF81_0000);
        w
    }

    #[test]
    fn a_shape_a_loop_is_one_site_with_its_registers() {
        let code = bytes(&shape_a());
        let names: Vec<_> = gfx10::decode(&code).unwrap().iter().map(|i| i.name().unwrap_or("?")).collect();
        assert!(names.contains(&"ds_wrxchg_rtn_b32") && names.contains(&"image_bvh64_intersect_ray"), "{names:?}");
        let sites = find(&code, false).unwrap();
        assert_eq!(sites.len(), 1, "{sites:#?}");
        let s = &sites[0];
        assert_eq!(s.shape, Shape::A);
        assert_eq!(s.ray.node, vec![39, 40]);
        assert_eq!(s.ray.extent, 18);
        assert_eq!(s.ray.origin, [21, 23, 26]);
        assert_eq!(s.ray.direction, [19, 22, 24]);
        assert_eq!(s.ray.inverse, [41, 42, 43]);
        assert_eq!(s.descriptor, 0);
        assert!(s.accept.is_some());
        assert_eq!(s.committed.first(), Some(&18));
        assert_eq!(s.tmin, Some(7));
        assert_eq!(s.exit, s.lane_loop.1 + 4);
    }

    /// `s_cbranch_*` (SOPP `op`) from the end of `w` back to dword `to`.
    fn back(w: &mut Vec<u32>, op: u32, to: usize) {
        let simm = to as i32 - (w.len() as i32 + 1);
        w.push(0xBF80_0000 | op << 16 | (simm as u32 & 0xFFFF));
    }

    /// A shape-B traversal: the top level's node test on the wave's node and its vote, a
    /// per-lane loop below it with a pop, a node test and the accept code.
    fn shape_b() -> Vec<u32> {
        shape_b_with(&[])
    }

    /// [`shape_b`] with `extra` after the top level's vote.
    fn shape_b_with(extra: &[u32]) -> Vec<u32> {
        let mut w = vec![0x7E08_0280]; // v_mov_b32 v4, 0
        let top = w.len();
        // image_bvh_intersect_ray v[17:20], [v17,v4,v1,v2,v3,v6,v9,v11,v8,v10,v12], s[0:3]
        w.extend([0xF198_9F07, 0x0000_1111, 0x0302_0104, 0x080B_0906, 0x0000_0C0A]);
        // v_lshl_or_b32 v22, s0, 3, 6
        w.extend([0xD76F_0016, 0x0219_0600]);
        w.extend(extra);
        let lane = w.len();
        // ds_wrxchg_rtn_b32 v30, v30, v35
        w.extend([0xD8B4_0000, 0x1E00_231E]);
        // image_bvh_intersect_ray v[41:44], [v30,v4,v20,v46,v22,v18,v19,v21,v24,v25,v26], s[4:7]
        w.extend([0xF198_9F07, 0x0001_291E, 0x162E_1404, 0x1815_1312, 0x0000_1A19]);
        w.push(0x7E3C_552A); // v_rcp_f32 v30, v42
        w.push(0x0E3C_531E); // v_mul_legacy_f32 v30, v30, v41
        w.push(0x7C02_0F1E); // v_cmp_lt_f32 vcc, v30, v7
        w.push(0x0208_091E); // v_cndmask_b32 v4, v30, v4, vcc
        back(&mut w, 5, lane); // s_cbranch_scc1
        back(&mut w, 4, top); // s_cbranch_scc0
        w.extend([0xE070_1000, 0x8003_0400]); // buffer_store_dword v4, v0, s[12:15]
        w.push(0xBF81_0000);
        w
    }

    #[test]
    fn a_shape_b_traversal_is_one_site_with_its_top_level() {
        let code = bytes(&shape_b());
        let sites = find(&code, false).unwrap();
        assert_eq!(sites.len(), 1, "{sites:#?}");
        let s = &sites[0];
        assert_eq!(s.shape, Shape::B);
        assert!(s.top_loop.is_some_and(|t| t.0 < s.lane_loop.0 && s.lane_loop.1 < t.1));
        assert_eq!(s.tests.len(), 2);
        // The world ray is the top level's.
        assert_eq!(s.ray.node, vec![17]);
        assert_eq!(s.ray.extent, 4);
        assert_eq!(s.ray.origin, [1, 2, 3]);
        assert_eq!(s.ray.direction, [6, 9, 11]);
        assert_eq!(s.descriptor, 0);
        assert_eq!(s.committed.first(), Some(&4));
        assert_eq!(s.tmin, Some(7));
        assert_eq!(s.exit, s.top_loop.unwrap().1 + 4);
    }

    /// The per-lane instance test as the title's code has it: the record's +48 dword masked,
    /// compared with 0 and taken into EXEC.
    fn lane_test(mask: u32, gate: bool) -> Vec<u32> {
        vec![
            0x3848_48B0, // v_or_b32 v36, 48, v36
            0xDC38_8000,
            0x247D_0024, // global_load_dwordx4 v[36:39], v[36:37], null
            0x3654_48FF,
            mask, // v_and_b32 v42, lit(mask), v36
            0x7D8A_5480, // v_cmp_ne_u32 vcc_lo, 0, v42
            0x8700_6A00, // s_and_b32 s0, s0, vcc_lo
            if gate { 0xBE80_3C00 } else { 0xBF80_0000 }, // s_and_saveexec_b32 s0, s0 (or s_nop)
        ]
    }

    #[test]
    fn a_shape_a_instance_test_gives_its_mask() {
        let mask = |extra: &[u32]| find(&bytes(&shape_a_with(extra)), false).unwrap()[0].mask;
        assert_eq!(mask(&lane_test(0x5800_0000, true)), Mask::Literal(0x58));
        assert_eq!(mask(&[]), Mask::Unknown, "no test");
        assert_eq!(mask(&lane_test(0x5800_0000, false)), Mask::Unknown, "a test that gates nothing");
        assert_eq!(mask(&lane_test(0x0000_03FF, true)), Mask::Unknown, "the ID's bits are no mask");
        let two = [lane_test(0x5800_0000, true), lane_test(0x0100_0000, true)].concat();
        assert_eq!(mask(&two), Mask::Unknown, "two masks");
        let untested = [lane_test(0x5800_0000, true), lane_test(0x5800_0000, true)[..3].to_vec()].concat();
        assert_eq!(mask(&untested), Mask::Unknown, "a +48 read no test gates");
    }

    /// The wave-coherent instance test as the title's code has it (`scalar_tests`); `high`:
    /// the SGPR the address's high half is moved from (35 is the record's).
    fn top_test(mask: u32, high: u32) -> Vec<u32> {
        vec![
            0xBF06_8603, // s_cmp_eq_u32 s3, 6
            0x851E_807E, // s_cselect_b32 s30, exec_lo, 0
            0x8808_B022, // s_or_b32 s8, s34, 48
            0x7E74_0208, // v_mov_b32 v58, s8
            0xD501_003A,
            0x007A_7422, // v_cndmask_b32 v58, s34, v58, s30
            0x7E34_053A, // v_readfirstlane_b32 s26, v58
            0xBE9B_0300 | high, // s_mov_b32 s27, s<high>
            0xF408_020D,
            0xFA00_0000, // s_load_dwordx4 s[8:11], s[26:27], null
            0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
            0x8703_FF08,
            mask, // s_and_b32 s3, s8, lit(mask)
            0xBF07_8003, // s_cmp_lg_u32 s3, 0
            0x8503_807E, // s_cselect_b32 s3, exec_lo, 0
            0x8725_0F03, // s_and_b32 s37, s3, s15
            0xBF07_8025, // s_cmp_lg_u32 s37, 0
            0xBF84_0000, // s_cbranch_scc0 (the next instruction)
        ]
    }

    #[test]
    fn a_shape_b_instance_test_gives_its_mask() {
        let mask = |extra: &[u32]| {
            let sites = find(&bytes(&shape_b_with(extra)), false).unwrap();
            assert_eq!(sites[0].shape, Shape::B);
            sites[0].mask
        };
        assert_eq!(mask(&top_test(0xE500_0000, 35)), Mask::Literal(0xE5));
        assert_eq!(mask(&[]), Mask::Unknown);
        assert_eq!(mask(&top_test(0xE500_0000, 36)), Mask::Unknown, "an address not the record's");
        let mut no_branch = top_test(0xE500_0000, 35);
        *no_branch.last_mut().unwrap() = 0xBF80_0000; // s_nop
        assert_eq!(mask(&no_branch), Mask::Unknown, "a test no branch takes");
        let untested = [top_test(0xE500_0000, 35), top_test(0xE500_0000, 35)[..11].to_vec()].concat();
        assert_eq!(mask(&untested), Mask::Unknown, "a +48 read no branch tests");
        // The record read again where only the test's taken-in side gets to: the same mask.
        const LOAD: [u32; 2] = [0xF408_020D, 0xFA00_0000]; // s_load_dwordx4 s[8:11], s[26:27], null
        let mut over = top_test(0xE500_0000, 35);
        *over.last_mut().unwrap() = 0xBF84_0002; // s_cbranch_scc0 over the read
        let again = [over.clone(), LOAD.to_vec()].concat();
        assert_eq!(mask(&again), Mask::Literal(0xE5));
        let after = [top_test(0xE500_0000, 35), LOAD.to_vec()].concat();
        assert_eq!(mask(&after), Mask::Unknown, "a read past the branch's target");
        // A branch of the program into the read, past the test.
        let n = over.len() as u32;
        let around = [vec![0xBF82_0000 | n], over.clone(), LOAD.to_vec()].concat(); // s_branch to the read
        assert_eq!(mask(&around), Mask::Unknown, "a branch around the test");
        // ...unless it is taken only for a node that is no instance (`s_cbranch_vccz` on the
        // instance's lanes), whose pick is the node.
        let mut skip = over[..2].to_vec();
        skip.push(0x876A_1E7E); // s_and_b32 vcc_lo, exec_lo, s30
        skip.push(0xBF86_0000 | (over.len() - 2) as u32); // s_cbranch_vccz to the read
        skip.extend_from_slice(&over[2..]);
        skip.extend_from_slice(&LOAD);
        assert_eq!(mask(&skip), Mask::Literal(0xE5));
    }

    /// Where each site's minimum distance (`Site::tmin`, the register the accept code compares
    /// the hit distance with) gets its value, in the programs `VICTORY_RT_PROGRAMS` names: the
    /// definitions behind the compare's operand, through moves and joins, by kind of leaf.
    #[test]
    fn the_title_s_minimum_distances_when_given() {
        use crate::ir::{Reg, Value};
        use std::collections::{BTreeMap, HashMap};
        let Some(dir) = std::env::var_os("VICTORY_RT_PROGRAMS") else { return };
        let mut kinds: BTreeMap<String, usize> = BTreeMap::new();
        for e in std::fs::read_dir(dir).unwrap() {
            let path = e.unwrap().path();
            let bytes = std::fs::read(&path).unwrap();
            let Ok(c) = crate::Container::parse(&bytes) else { continue };
            let part = c.part(crate::dxbc::FourCC::DXIL).or(c.part(crate::dxbc::FourCC::ACCC));
            let Ok(ps) = crate::native_programs(part.map_or(&[][..], |p| p.data)) else { continue };
            for p in ps {
                let sites = find(&p.code, p.wave64).unwrap();
                if sites.iter().all(|s| s.tmin.is_none()) {
                    continue;
                }
                let Ok(ir) = crate::ir::build(&p.code, p.wave64, p.vgprs) else {
                    *kinds.entry("no IR".into()).or_default() += sites.len();
                    continue;
                };
                // value -> its definition: (block, inst) or a join's arguments
                enum Def<'a> { Inst(&'a crate::ir::Inst), Phi(&'a [Value]), Input }
                let mut defs: HashMap<Value, Def> = HashMap::new();
                for &(_, v) in &ir.inputs {
                    defs.insert(v, Def::Input);
                }
                for b in &ir.blocks {
                    for phi in &b.phis {
                        defs.insert(phi.value, Def::Phi(&phi.args));
                    }
                    for inst in &b.insts {
                        for &(_, v) in &inst.writes {
                            defs.insert(v, Def::Inst(inst));
                        }
                    }
                }
                let leaf = |v: Value| -> String {
                    let mut seen = std::collections::HashSet::new();
                    let mut todo = vec![v];
                    let mut out = std::collections::BTreeSet::new();
                    while let Some(v) = todo.pop() {
                        if !seen.insert(v) {
                            continue;
                        }
                        match defs.get(&v) {
                            Some(Def::Phi(args)) => todo.extend(args.iter().copied()),
                            Some(Def::Input) | None => {
                                out.insert("input".to_string());
                            }
                            Some(Def::Inst(i)) => {
                                let n = i.machine.name().unwrap_or("?");
                                if n == "v_mov_b32" || n == "s_mov_b32" || n == "v_readfirstlane_b32" {
                                    match i.reads.first() {
                                        Some(&(_, r)) => todo.push(r),
                                        None => {
                                            // an inline constant or a literal
                                            out.insert(format!("constant {:#x}", i.machine.words.get(1).copied().unwrap_or(i.machine.words[0] & 0x1FF)));
                                        }
                                    }
                                } else {
                                    out.insert(n.to_string());
                                }
                            }
                        }
                    }
                    out.into_iter().collect::<Vec<_>>().join(" + ")
                };
                for site in &sites {
                    let (Some(t), Some((a0, a1))) = (site.tmin, site.accept) else { continue };
                    let cmp = ir.blocks.iter().flat_map(|b| &b.insts).find(|i| {
                        let n = i.machine.name().unwrap_or("");
                        (a0..=a1).contains(&i.machine.offset) && n.starts_with("v_cmp") && n.ends_with("_f32") && i.read(Reg::V(t)).is_some()
                    });
                    let k = match cmp.and_then(|i| i.read(Reg::V(t))) {
                        Some(v) => leaf(v),
                        None => "no compare found".into(),
                    };
                    *kinds.entry(k).or_default() += 1;
                    // the same value through the whole traversal: defined by an instruction
                    // before it, and the register written nowhere in it
                    let whole = site.top_loop.unwrap_or(site.lane_loop);
                    let at_loop = |o: usize| (whole.0..=whole.1).contains(&o);
                    let x = cmp.and_then(|i| i.read(Reg::V(t)));
                    let before = x.and_then(|x| match defs.get(&x) {
                        Some(Def::Inst(i)) => Some(!at_loop(i.machine.offset)),
                        _ => None,
                    });
                    let written = ir.blocks.iter().flat_map(|b| &b.insts).any(|i| at_loop(i.machine.offset) && i.write(Reg::V(t)).is_some());
                    let n = cmp.map(|i| i.machine.name().unwrap_or("?").to_string()).unwrap_or_default();
                    let fixed = if before == Some(true) && !written { "the same through the traversal" } else { "changing in the traversal" };
                    *kinds.entry(format!("~ {fixed}, compared by {n}")).or_default() += 1;
                }
            }
        }
        for (k, n) in &kinds {
            println!("tmin from {k}: {n} sites");
        }
    }

    /// The scratch listings' programs, when `VICTORY_RT_PROGRAMS` names their directory of
    /// containers (the user's own cache, read in place; nothing is copied here).
    #[test]
    fn the_title_programs_when_given() {
        let Some(dir) = std::env::var_os("VICTORY_RT_PROGRAMS") else { return };
        let mut total = [0usize; 2];
        let mut programs = [0usize; 2];
        let mut masks = [0usize; 3];
        let mut tmin = 0;
        for e in std::fs::read_dir(dir).unwrap() {
            let path = e.unwrap().path();
            let bytes = std::fs::read(&path).unwrap();
            let Ok(c) = crate::Container::parse(&bytes) else { continue };
            let part = c.part(crate::dxbc::FourCC::DXIL).or(c.part(crate::dxbc::FourCC::ACCC));
            let Ok(ps) = crate::native_programs(part.map_or(&[][..], |p| p.data)) else { continue };
            for p in ps {
                let sites = find(&p.code, p.wave64).unwrap();
                if sites.is_empty() {
                    continue;
                }
                let a = sites.iter().filter(|s| s.shape == Shape::A).count();
                let b = sites.len() - a;
                programs[usize::from(b > 0)] += 1;
                total[0] += a;
                total[1] += b;
                println!(
                    "{} wave64={} A={a} B={b} accept={} committed={:?} masks={:?}",
                    path.file_name().unwrap().to_string_lossy(),
                    p.wave64,
                    sites.iter().filter(|s| s.accept.is_some()).count(),
                    sites.iter().map(|s| s.committed.len()).collect::<Vec<_>>(),
                    sites.iter().map(|s| s.mask).collect::<Vec<_>>()
                );
                for s in &sites {
                    masks[match s.mask { Mask::Literal(_) => 0, Mask::Scalar(_) => 1, Mask::Unknown => 2 }] += 1;
                    tmin += usize::from(s.tmin.is_some());
                }
            }
        }
        println!("programs A {} B {}; sites A {} B {}", programs[0], programs[1], total[0], total[1]);
        println!("instance masks: literal {}, scalar {}, unknown {}; a minimum distance in the accept code: {tmin}", masks[0], masks[1], masks[2]);
    }
}
