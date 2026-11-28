//! Group-level pieces of the NGG stage (lane G): what one 128-thread group of the console's
//! mesh programs shares between its two 64-lane waves, made sound for a Direct3D 12 mesh shader
//! whose PC waves are 32 lanes.
//!
//! The structurer (lane A) proves its tree per console wave. A barrier, and every exchange of
//! values between threads, needs more: all 128 threads must reach the same HLSL statement once,
//! outside any branch. On the console a wave-index branch carries one `s_barrier` in each arm
//! (guide 12.5 SOPP, S_BARRIER: synchronises the waves of a thread group; page 124), and a
//! `v_readfirstlane_b32` reads the first lane set in exec, or lane 0 when exec is 0 (guide 12.8
//! VOP1, page 137), of a 64-lane wave that the PC splits in two.
//!
//! So the tree is cut into segments at group-level points (`cut`), and the lifter emits each
//! segment, then the point's HLSL, at the top level of the entry:
//! - `Barrier`: a console barrier. An if whose arms both reach barriers becomes one if per
//!   segment, on the same condition (the lifter evaluates a duplicated uniform test once).
//!   The arms must reach the same number of console barriers, else refused by name.
//! - `Sync`: our own exchange point, placed so the value is published before it is read:
//!   `Read`: before a lane read, every thread stores the source register in its slot;
//!   `Vote`: after the instruction a wave test reads, every thread ORs its bit into its console
//!   wave's word. Arms may have different numbers of these; the shorter is padded.
//!
//! Refused by name: a barrier or exchange inside a loop; a jump that leaves an if whose arms
//! were cut (the code after the cut would run anyway); `s_endpgm` before the last cut.

use crate::isa::Inst;
use crate::structure::{Node, Test};
use std::collections::BTreeSet;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Op {
    /// Before `v_readfirstlane_b32` / `v_readlane_b32` at `at`: publish VGPR `src`.
    Read { at: usize, src: u32 },
    /// After instruction `at`: publish this thread's bit of `reg` (its copy `t{at}_{reg}`).
    Vote { at: usize, reg: u32 },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Point {
    Barrier,
    Sync(Vec<Op>),
}

/// The program cut at its group-level points: (segment, the point after it).
pub type Segments = Vec<(Vec<Node>, Option<Point>)>;

fn name(i: &Inst) -> &'static str {
    i.name().unwrap_or("")
}

fn lane_read(i: &Inst) -> Option<u32> {
    match name(i) {
        // VOP1 SRC0 [8:0]; VOP3 SRC0 [40:32] (guide 13.3 tables 77, 82).
        "v_readfirstlane_b32" if i.enc == crate::isa::Enc::Vop1 => Some(i.f(8, 0)),
        "v_readfirstlane_b32" | "v_readlane_b32" => Some(i.f(40, 32)),
        _ => None,
    }
}

/// Drop jumps that change nothing (a break or end in tail position of what it leaves), then
/// flatten blocks no jump leaves.
pub fn simplify(body: &[Node]) -> Vec<Node> {
    // `tail`: the break depths that are no-ops at the end of this list; `end`: whether `End`
    // there is a no-op (the program's own end: the lifter falls through to the epilogue).
    fn strip(ns: &[Node], tail: &BTreeSet<u32>, end: bool) -> Vec<Node> {
        let n = ns.len();
        let mut out = Vec::new();
        for (i, x) in ns.iter().enumerate() {
            let last = i + 1 == n;
            let none = BTreeSet::new();
            let t = if last { tail } else { &none };
            match x {
                Node::Break(d) if last && tail.contains(d) => {}
                Node::End if last && end => {}
                Node::If { test, then, els } => out.push(Node::If { test: *test, then: strip(then, t, last && end), els: strip(els, t, last && end) }),
                Node::Block(b) => {
                    let mut inner: BTreeSet<u32> = t.iter().map(|d| d + 1).collect();
                    inner.insert(0);
                    out.push(Node::Block(strip(b, &inner, last && end)));
                }
                Node::Loop(b) => out.push(Node::Loop(strip(b, &BTreeSet::new(), false))),
                other => out.push(other.clone()),
            }
        }
        out
    }
    // Whether a jump inside `ns` (at frame depth `d` below the list's frame) leaves to it.
    fn targets(ns: &[Node], d: u32) -> bool {
        ns.iter().any(|x| match x {
            Node::Break(n) | Node::Continue(n) => *n == d,
            Node::If { then, els, .. } => targets(then, d) || targets(els, d),
            Node::Block(b) | Node::Loop(b) => targets(b, d + 1),
            _ => false,
        })
    }
    // Jumps past a removed frame name one frame fewer.
    fn lower(ns: &[Node], d: u32) -> Vec<Node> {
        ns.iter()
            .map(|x| match x {
                Node::Break(n) if *n > d => Node::Break(n - 1),
                Node::Continue(n) if *n > d => Node::Continue(n - 1),
                Node::If { test, then, els } => Node::If { test: *test, then: lower(then, d), els: lower(els, d) },
                Node::Block(b) => Node::Block(lower(b, d + 1)),
                Node::Loop(b) => Node::Loop(lower(b, d + 1)),
                o => o.clone(),
            })
            .collect()
    }
    // A break to the block in a direct if arm (not inside a frame of its own).
    fn breaks_here(ns: &[Node]) -> bool {
        ns.iter().any(|x| match x {
            Node::Break(0) => true,
            Node::If { then, els, .. } => breaks_here(then) || breaks_here(els),
            _ => false,
        })
    }
    // The block's body with the rest of the block (`k`) placed in every arm that does not leave
    // it, so no jump to the block is left: `if (c) { a; break; } else { b; } y;` becomes
    // `if (c) { a; } else { b; y; }`. `budget` bounds the copies.
    fn place(ns: &[Node], k: &[Node], budget: &mut usize) -> Option<Vec<Node>> {
        let mut out = Vec::new();
        for (i, x) in ns.iter().enumerate() {
            match x {
                Node::Break(0) => return Some(out),
                Node::If { test, then, els } if breaks_here(then) || breaks_here(els) => {
                    // The arms and the rest of this list are at the block's own level: each arm
                    // goes on with the rest, then with `k` (already placed).
                    let tail = &ns[i + 1..];
                    *budget = budget.checked_sub(tail.len() + k.len())?;
                    let arm = |a: &[Node], budget: &mut usize| place(&a.iter().chain(tail).cloned().collect::<Vec<_>>(), k, budget);
                    let (t, e) = (arm(then, budget)?, arm(els, budget)?);
                    out.push(Node::If { test: *test, then: t, els: e });
                    return Some(out);
                }
                o => {
                    if targets(std::slice::from_ref(o), 0) {
                        return None; // left from inside a frame of its own: kept
                    }
                    out.extend(lower(std::slice::from_ref(o), 0));
                }
            }
        }
        out.extend(k.iter().cloned());
        Some(out)
    }
    fn flatten(ns: Vec<Node>) -> Vec<Node> {
        let mut out = Vec::new();
        for x in ns {
            match x {
                Node::Block(b) => {
                    let b = flatten(b);
                    let mut budget = 4096;
                    if !targets(&b, 0) {
                        out.extend(lower(&b, 0));
                    } else if let Some(p) = place(&b, &[], &mut budget) {
                        out.extend(flatten(p));
                    } else {
                        out.push(Node::Block(b));
                    }
                }
                Node::Loop(b) => out.push(Node::Loop(flatten(b))),
                Node::If { test, then, els } => out.push(Node::If { test, then: flatten(then), els: flatten(els) }),
                Node::Code(v) => match out.last_mut() {
                    // Runs of code that flattening put side by side are one run.
                    Some(Node::Code(w)) => w.extend(v),
                    _ => out.push(Node::Code(v)),
                },
                o => out.push(o),
            }
        }
        out
    }
    flatten(strip(body, &BTreeSet::new(), true))
}

/// A jump or end anywhere in `ns` that leaves `ns` (frames inside it may be left freely).
fn escapes(ns: &[Node], d: u32) -> bool {
    ns.iter().any(|x| match x {
        Node::Break(n) | Node::Continue(n) => *n >= d,
        Node::End => true,
        Node::If { then, els, .. } => escapes(then, d) || escapes(els, d),
        Node::Block(b) | Node::Loop(b) => escapes(b, d + 1),
        _ => false,
    })
}

fn has_point(ns: &[Node], code: &[Inst], votes: &BTreeSet<(usize, u32)>) -> bool {
    ns.iter().any(|x| match x {
        Node::Code(v) => v.iter().any(|&(k, _)| name(&code[k]) == "s_barrier" || lane_read(&code[k]).is_some() || votes.iter().any(|&(a, _)| a == k)),
        Node::If { then, els, .. } => has_point(then, code, votes) || has_point(els, code, votes),
        Node::Block(b) | Node::Loop(b) => has_point(b, code, votes),
        _ => false,
    })
}

/// Cut a (simplified) node list at its group-level points. `votes`: the (instruction,
/// register) pairs some wave test reads.
fn split(ns: &[Node], code: &[Inst], votes: &BTreeSet<(usize, u32)>) -> Result<Segments, String> {
    let mut segs: Segments = vec![(Vec::new(), None)];
    let push = |segs: &mut Segments, n: Node| {
        let cur = &mut segs.last_mut().unwrap().0;
        match (cur.last_mut(), n) {
            (_, Node::Code(v)) if v.is_empty() => {}
            (Some(Node::Code(w)), Node::Code(v)) => w.extend(v),
            (_, n) => cur.push(n),
        }
    };
    let close = |segs: &mut Segments, p: Point| {
        segs.last_mut().unwrap().1 = Some(p);
        segs.push((Vec::new(), None));
    };
    for x in ns {
        match x {
            Node::Code(v) => {
                let mut run = Vec::new();
                for &(k, act) in v {
                    let i = &code[k];
                    if name(i) == "s_barrier" {
                        push(&mut segs, Node::Code(std::mem::take(&mut run)));
                        close(&mut segs, Point::Barrier);
                        continue;
                    }
                    if let Some(src) = lane_read(i) {
                        if src < 256 {
                            return Err(format!("{} from a scalar source in a mesh program", name(i)));
                        }
                        push(&mut segs, Node::Code(std::mem::take(&mut run)));
                        close(&mut segs, Point::Sync(vec![Op::Read { at: k, src: src - 256 }]));
                    }
                    run.push((k, act));
                    for &(a, reg) in votes.iter().filter(|v| v.0 == k) {
                        push(&mut segs, Node::Code(std::mem::take(&mut run)));
                        close(&mut segs, Point::Sync(vec![Op::Vote { at: a, reg }]));
                    }
                }
                if !run.is_empty() {
                    push(&mut segs, Node::Code(run));
                }
            }
            Node::If { test, then, els } => {
                if !has_point(then, code, votes) && !has_point(els, code, votes) {
                    push(&mut segs, x.clone());
                    continue;
                }
                if matches!(test, Test::Wave(_)) {
                    return Err("a group-level point inside a wave-level branch".into());
                }
                let (a, b) = (split(then, code, votes)?, split(els, code, votes)?);
                if a.iter().chain(&b).any(|s| escapes(&s.0, 0)) {
                    return Err("a jump or end inside an if cut at a group-level point".into());
                }
                let joined = join(a, b)?;
                let n = joined.len();
                for (k, (sa, sb, p)) in joined.into_iter().enumerate() {
                    if !(sa.is_empty() && sb.is_empty()) {
                        push(&mut segs, Node::If { test: *test, then: sa, els: sb });
                    }
                    if k + 1 < n {
                        close(&mut segs, p.unwrap());
                    }
                }
            }
            Node::Block(b) | Node::Loop(b) => {
                if has_point(b, code, votes) {
                    return Err(format!("a group-level point inside a {}", if matches!(x, Node::Loop(_)) { "loop" } else { "block left by a jump" }));
                }
                push(&mut segs, x.clone());
            }
            o => push(&mut segs, o.clone()),
        }
    }
    // A segment that is not the last may not end the program.
    if segs[..segs.len() - 1].iter().any(|s| escapes(&s.0, 0)) {
        return Err("a jump or end before a group-level point".into());
    }
    Ok(segs)
}

/// Line up two arms' segments: console barriers one to one, our own syncs merged in order
/// between them (the arm with fewer gets empty segments).
fn join(a: Segments, b: Segments) -> Result<Vec<(Vec<Node>, Vec<Node>, Option<Point>)>, String> {
    // Group each arm by console barriers: intervals of (segment, sync after it).
    fn intervals(s: Segments) -> Vec<Vec<(Vec<Node>, Option<Vec<Op>>)>> {
        let mut out = vec![Vec::new()];
        for (seg, p) in s {
            match p {
                Some(Point::Barrier) => {
                    out.last_mut().unwrap().push((seg, None));
                    out.push(Vec::new());
                }
                Some(Point::Sync(o)) => out.last_mut().unwrap().push((seg, Some(o))),
                None => out.last_mut().unwrap().push((seg, None)),
            }
        }
        out
    }
    let (ia, ib) = (intervals(a), intervals(b));
    if ia.len() != ib.len() {
        return Err(format!("the arms of an if reach {} and {} barriers", ia.len() - 1, ib.len() - 1));
    }
    let mut out = Vec::new();
    let n = ia.len();
    for (j, (xa, xb)) in ia.into_iter().zip(ib).enumerate() {
        let m = xa.len().max(xb.len());
        let mut xa = xa.into_iter();
        let mut xb = xb.into_iter();
        for k in 0..m {
            let (sa, pa) = xa.next().unwrap_or_default();
            let (sb, pb) = xb.next().unwrap_or_default();
            let point = if k + 1 < m {
                // The same instruction's point in both arms (a lane test's two copies) is one.
                let mut ops = pa.unwrap_or_default();
                for o in pb.unwrap_or_default() {
                    if !ops.contains(&o) {
                        ops.push(o);
                    }
                }
                Some(Point::Sync(ops))
            } else if j + 1 < n {
                Some(Point::Barrier)
            } else {
                None
            };
            out.push((sa, sb, point));
        }
    }
    Ok(out)
}

/// The instructions where every thread of a group must meet: the barriers. The structurer
/// decides activity at run time there (`structure_with`), so each has one place in the tree.
pub fn meets(code: &[Inst]) -> std::collections::HashSet<usize> {
    code.iter().enumerate().filter(|(_, i)| name(i) == "s_barrier").map(|(k, _)| k).collect()
}

/// The program as segments between group-level points; wave tests left after `known_waves`
/// get votes.
pub fn cut(code: &[Inst], body: &[Node]) -> Result<Segments, String> {
    let b = simplify(&known_waves(code, body));
    split(&b, code, &wave_tests(&b))
}

/// Wave tests of exec where exec is known at lift time (`exec_at`): the wave's answer is
/// whether it is nonzero, so the if is the side taken.
pub fn known_waves(code: &[Inst], ns: &[Node]) -> Vec<Node> {
    let mut out = Vec::new();
    for x in ns {
        match x {
            Node::If { test: Test::Wave(c), then, els } if c.reg == 126 && exec_at(code, c.at).is_some() => {
                let side = if exec_at(code, c.at) != Some(0) { then } else { els };
                out.extend(known_waves(code, side));
            }
            Node::If { test, then, els } => out.push(Node::If { test: *test, then: known_waves(code, then), els: known_waves(code, els) }),
            Node::Block(b) => out.push(Node::Block(known_waves(code, b))),
            Node::Loop(b) => out.push(Node::Loop(known_waves(code, b))),
            o => out.push(o.clone()),
        }
    }
    out
}

/// What the lifter keeps for the group-level pieces while it emits a mesh program.
#[derive(Default)]
pub struct Lift {
    /// Uniform tests evaluated once and kept (`u{k}_`): those cut into several segments.
    pub rep: BTreeSet<usize>,
    /// Kept answers from segments already emitted, and those of the current one.
    pub settled: BTreeSet<usize>,
    pub seen: BTreeSet<usize>,
    /// Each `v_readfirstlane_b32`'s lane, or why it is not known.
    pub first: std::collections::BTreeMap<usize, Result<u32, String>>,
    /// Declarations before the entry (point storage, group-shared memory).
    pub decl: String,
    pub lds: bool,
    /// Instructions that read s3 as it was at launch.
    pub s3_launch: BTreeSet<usize>,
}

/// Dwords of group-shared memory a mesh program's LDS gets. ponytail: fixed 16 KiB (the
/// program's own LDS size is in pipeline state not read yet); out-of-range indices clamp.
pub const LDS_DWORDS: u32 = 4096;

impl Lift {
    pub fn new(code: &[Inst], segs: &Segments, threads: u32) -> Lift {
        let first = code.iter().enumerate().filter(|(_, i)| name(i) == "v_readfirstlane_b32").map(|(k, _)| (k, first_lane(code, k))).collect();
        let s3_launch = code
            .iter()
            .enumerate()
            .filter(|(_, i)| crate::structure::ops::sreads(i).contains(&3) && crate::mask::reaching_writes(code, i.off, 3).contains(&u32::MAX))
            .map(|(k, _)| k)
            .collect();
        Lift { rep: repeated_uniform(segs), first, decl: decls(segs, threads), s3_launch, ..Default::default() }
    }
}

/// LDS by byte address (DS fields, guide 13 table 94: ADDR [39:32], DATA0 [47:40], VDST
/// [63:56]; a one-address instruction's offset is {OFFSET1, OFFSET0}, 16 bits of bytes, guide
/// 10.4 table 54, page 94). DS_WRITE_B32: the dword at the address takes DATA0; DS_READ_B32:
/// VDST takes it (guide 12.13, page 195).
/// `v(n)` names VGPR n as a source; returns the HLSL statement and the VGPR written.
pub fn lds(i: &Inst, v: &mut dyn FnMut(u32) -> Result<String, String>) -> Result<(String, Option<u32>), String> {
    let (addr, data, vdst, off) = (i.f(39, 32), i.f(47, 40), i.f(63, 56), i.f(15, 0));
    let at = format!("min(({} + {off}u) >> 2u, {}u)", v(addr)?, LDS_DWORDS - 1);
    match name(i) {
        "ds_write_b32" => Ok((format!("    ngg_lds[{at}] = {};\n", v(data)?), None)),
        "ds_read_b32" => Ok((format!("    v{vdst} = ngg_lds[{at}];\n"), Some(vdst))),
        n => Err(format!("{n} in a mesh program (not lifted yet)")),
    }
}

/// The (instruction, register) pairs the tree's wave tests read.
pub fn wave_tests(body: &[Node]) -> BTreeSet<(usize, u32)> {
    let mut out = BTreeSet::new();
    fn walk(ns: &[Node], out: &mut BTreeSet<(usize, u32)>) {
        for n in ns {
            match n {
                Node::If { test, then, els } => {
                    if let Test::Wave(c) = test {
                        out.insert((c.at, c.reg));
                    }
                    walk(then, out);
                    walk(els, out);
                }
                Node::Block(b) | Node::Loop(b) => walk(b, out),
                _ => {}
            }
        }
    }
    walk(body, &mut out);
    out
}

/// Uniform tests that appear in more than one segment: the lifter evaluates each once, where it
/// first appears, and keeps the answer.
pub fn repeated_uniform(segs: &Segments) -> BTreeSet<usize> {
    let mut seen: std::collections::BTreeMap<usize, BTreeSet<usize>> = Default::default();
    fn walk(ns: &[Node], s: usize, seen: &mut std::collections::BTreeMap<usize, BTreeSet<usize>>) {
        for n in ns {
            match n {
                Node::If { test, then, els } => {
                    if let Test::Uniform(k) = test {
                        seen.entry(*k).or_default().insert(s);
                    }
                    walk(then, s, seen);
                    walk(els, s, seen);
                }
                Node::Block(b) | Node::Loop(b) => walk(b, s, seen),
                _ => {}
            }
        }
    }
    for (s, (ns, _)) in segs.iter().enumerate() {
        walk(ns, s, &mut seen);
    }
    seen.into_iter().filter(|(_, s)| s.len() > 1).map(|(k, _)| k).collect()
}

/// The console wave's exec at instruction `k`, when every write reaching it is a constant or a
/// copy of a saved constant (`s_mov_b64 exec, 1 / -1 / sN` with `s_mov_b64 sN, exec`).
pub fn exec_at(code: &[Inst], k: usize) -> Option<u64> {
    fn of(code: &[Inst], k: usize, r: u32, depth: u32) -> Option<u64> {
        if depth > 8 {
            return None;
        }
        let index: std::collections::HashMap<u32, usize> = code.iter().enumerate().map(|(k, i)| (i.off, k)).collect();
        let mut val = None;
        for w in crate::mask::reaching_writes(code, code[k].off, r) {
            let j = *index.get(&w)?;
            let i = &code[j];
            // SOP1 S_MOV_B64: SDST [22:16], SSRC0 [7:0] (guide 13.1 table 67).
            if name(i) != "s_mov_b64" || i.enc != crate::isa::Enc::Sop1 || i.f(22, 16) != r {
                return None;
            }
            let v = match i.f(7, 0) {
                // Inline integers 0..64 and -1 (guide 13.1, SSRC0 128-192, 193).
                c @ 128..=192 => (c - 128) as u64,
                193 => u64::MAX,
                126 => of(code, j, 126, depth + 1)?,
                s @ 0..=104 => of(code, j, s, depth + 1)?,
                _ => return None,
            };
            if val.is_some_and(|x| x != v) {
                return None;
            }
            val = Some(v);
        }
        val
    }
    of(code, k, 126, 0)
}

/// The lane `v_readfirstlane_b32` at `k` reads: the first set in a known exec (lane 0 when
/// exec is 0, guide 12.8 VOP1 page 137).
pub fn first_lane(code: &[Inst], k: usize) -> Result<u32, String> {
    let e = exec_at(code, k).ok_or_else(|| "v_readfirstlane_b32 under an exec not known at lift time".to_string())?;
    Ok(if e == 0 { 0 } else { e.trailing_zeros() })
}

/// Declarations for the points' storage: one 128-slot array per lane read, one word per
/// console wave per vote (set before the group starts: the prologue zeroes them).
pub fn decls(segs: &Segments, threads: u32) -> String {
    let mut h = String::new();
    for (_, p) in segs {
        if let Some(Point::Sync(ops)) = p {
            for o in ops {
                match o {
                    Op::Read { at, .. } => h += &format!("groupshared uint ngg_x{at}[{threads}];\n"),
                    Op::Vote { at, reg } => h += &format!("groupshared uint ngg_w{at}_{reg}[{}];\n", threads.div_ceil(64)),
                }
            }
        }
    }
    h
}

/// Zero the vote words (in the prologue, before its barrier).
pub fn clear(segs: &Segments, gi: &str) -> String {
    let mut h = String::new();
    for (_, p) in segs {
        if let Some(Point::Sync(ops)) = p {
            for o in ops {
                if let Op::Vote { at, reg } = o {
                    h += &format!("    if ({gi} < 2u) ngg_w{at}_{reg}[{gi}] = 0u;\n");
                }
            }
        }
    }
    h
}

/// A point's HLSL, at the top level. `vreg(n)` names VGPR n (the lifter's name, or an error
/// when the thread never wrote it: then 0 is published, which only lanes no read selects hold).
pub fn point(p: &Point, gi: &str, vreg: &mut dyn FnMut(u32) -> Option<String>) -> String {
    let bar = "    GroupMemoryBarrierWithGroupSync();\n";
    match p {
        Point::Barrier => bar.to_string(),
        Point::Sync(ops) => {
            let mut h = String::from(bar);
            for o in ops {
                match o {
                    Op::Read { at, src } => h += &format!("    ngg_x{at}[{gi}] = {};\n", vreg(*src).unwrap_or_else(|| "0u".into())),
                    Op::Vote { at, reg } => h += &format!("    if (t{at}_{reg}) InterlockedOr(ngg_w{at}_{reg}[{gi} >> 6u], 1u);\n"),
                }
            }
            h + bar
        }
    }
}

/// The value a lane read at `k` takes, after its point: lane `lane` of the thread's console
/// wave (threads `gi & ~63` and up; inferred: console lane = group index mod 64).
pub fn read_lane(k: usize, gi: &str, lane: &str) -> String {
    format!("ngg_x{k}[({gi} & ~63u) | (({lane}) & 63u)]")
}

/// The answer of a wave test on (at, reg): whether any thread of the console wave had its bit.
pub fn wave_answer(at: usize, reg: u32, gi: &str) -> String {
    format!("(ngg_w{at}_{reg}[{gi} >> 6u] != 0u)")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::structure::{Act, Cond};

    fn code(names: &[&str]) -> Vec<Inst> {
        // Instructions by name only (the cut looks at names and, for lane reads, SRC0).
        names
            .iter()
            .enumerate()
            .map(|(k, n)| {
                use crate::isa::Enc::*;
                let (enc, op) = [Sop2, Sop1, Sopc, Sopp, Vop1, Vopc, Ds]
                    .iter()
                    .find_map(|&e| (0..512u16).find(|&o| crate::isa::name(e, o) == Some(*n)).map(|o| (e, o)))
                    .unwrap();
                let w = if *n == "v_readfirstlane_b32" { vec![0x7e00_0400 | 261, 0] } else { vec![0, 0] };
                Inst { off: 4 * k as u32, enc, op, w, ext: crate::isa::Ext::None, lit: None, via_pc: false }
            })
            .collect()
    }

    fn on(ks: &[usize]) -> Node {
        Node::Code(ks.iter().map(|&k| (k, Act::On)).collect())
    }

    /// The wave-index pattern: if (wave 0) { write; barrier; } else { barrier; read; } inside a
    /// block left at its end. It becomes two ifs on the same test with the barrier between.
    #[test]
    fn a_wave_branch_is_cut_at_its_barriers() {
        let c = code(&["s_and_b32", "ds_write_b32", "s_barrier", "s_barrier", "ds_read_b32", "s_endpgm"]);
        let body = vec![
            Node::Block(vec![on(&[0]), Node::If { test: Test::Uniform(0), then: vec![on(&[1, 2]), Node::Break(0)], els: vec![on(&[3, 4]), Node::Break(0)] }]),
            on(&[5]),
            Node::End,
        ];
        let s = cut(&c, &body).unwrap();
        assert_eq!(s.len(), 2, "{s:?}");
        assert_eq!(s[0].1, Some(Point::Barrier));
        assert!(matches!(&s[0].0[1], Node::If { then, els, .. } if matches!(&then[..], [Node::Code(v)] if v.len() == 1) && els.is_empty()));
        assert!(matches!(&s[1].0[0], Node::If { then, els, .. } if then.is_empty() && matches!(&els[..], [Node::Code(v)] if v[0].0 == 4)));
        assert_eq!(repeated_uniform(&s), BTreeSet::from([0]), "the test is in both segments: evaluated once");
    }

    /// Arms reaching different numbers of barriers are refused; a lane read in one arm only is
    /// padded; a barrier inside a loop is refused.
    #[test]
    fn unequal_arms_and_loops() {
        let c = code(&["s_barrier", "v_readfirstlane_b32", "v_mov_b32"]);
        let uneven = vec![Node::If { test: Test::Uniform(2), then: vec![on(&[0])], els: vec![on(&[2])] }];
        assert!(cut(&c, &uneven).unwrap_err().contains("barriers"));
        let padded = vec![Node::If { test: Test::Uniform(2), then: vec![on(&[1, 2])], els: vec![on(&[2])] }];
        let s = cut(&c, &padded).unwrap();
        assert_eq!(s.len(), 2);
        assert_eq!(s[0].1, Some(Point::Sync(vec![Op::Read { at: 1, src: 5 }])));
        assert_eq!(repeated_uniform(&s), BTreeSet::from([2]));
        let looped = vec![Node::Loop(vec![on(&[0]), Node::Break(0)])];
        assert!(cut(&c, &looped).unwrap_err().contains("loop"));
    }

    /// Every NGG program's tree (wave64) cut at its points; refusals counted by reason, and the
    /// lane reads whose first lane is not known. NGG_CLASS limits to one census class.
    #[test]
    #[ignore]
    fn corpus_cut() {
        let dir = host::paths::cache_dir().join("shader");
        let only = std::env::var("NGG_CLASS").ok();
        let keys: Vec<String> = std::fs::read_to_string(dir.join("ngg.tsv"))
            .unwrap()
            .lines()
            .skip(1)
            .filter_map(|l| {
                let c: Vec<&str> = l.split('\t').collect();
                only.as_ref().is_none_or(|o| o == c[1]).then(|| c[0].to_string())
            })
            .collect();
        let next = std::sync::atomic::AtomicUsize::new(0);
        let why = std::sync::Mutex::new(std::collections::BTreeMap::<String, Vec<String>>::new());
        std::thread::scope(|sc| {
            for _ in 0..8 {
                sc.spawn(|| loop {
                    let n = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let Some(k) = keys.get(n) else { break };
                    let b = std::fs::read(crate::programs_dir().join(format!("{k}.prog"))).unwrap();
                    let code = crate::isa::decode(&crate::store::Program::from_bytes(&b).unwrap().code).unwrap();
                    let r = crate::structure::structure_with(&code, true, 16, meets(&code)).map_err(|e| format!("structure: {}", e.why)).and_then(|t| {
                        let s = cut(&code, &t.body)?;
                        for (_, p) in &s {
                            if let Some(Point::Sync(ops)) = p {
                                for o in ops {
                                    if let Op::Read { at, .. } = o {
                                        if name(&code[*at]) == "v_readfirstlane_b32" {
                                            first_lane(&code, *at)?;
                                        }
                                    }
                                }
                            }
                        }
                        Ok(s.len())
                    });
                    let key = match r {
                        Ok(n) => format!("ok, {n} segments"),
                        Err(e) => e,
                    };
                    why.lock().unwrap().entry(key).or_default().push(k.clone());
                });
            }
        });
        for (w, ks) in why.into_inner().unwrap() {
            println!("{:5}  {w}  (e.g. {})", ks.len(), ks[0]);
        }
    }

    /// Print one program's simplified tree with offsets (NGG_KEY).
    #[test]
    #[ignore]
    fn show() {
        let k = std::env::var("NGG_KEY").unwrap();
        let b = std::fs::read(crate::programs_dir().join(format!("{k}.prog"))).unwrap();
        let code = crate::isa::decode(&crate::store::Program::from_bytes(&b).unwrap().code).unwrap();
        let t = crate::structure::structure_with(&code, true, 16, meets(&code)).unwrap();
        fn pr(ns: &[Node], code: &[Inst], d: usize) {
            let p = "  ".repeat(d);
            for n in ns {
                match n {
                    Node::Code(v) => println!("{p}code {:x}..{:x} ({}) {}", code[v[0].0].off, code[v[v.len() - 1].0].off, v.len(), v.iter().filter(|x| matches!(name(&code[x.0]), "s_barrier" | "v_readfirstlane_b32")).map(|x| format!("{}@{:x}", name(&code[x.0]), code[x.0].off)).collect::<Vec<_>>().join(" ")),
                    Node::If { test, then, els } => {
                        println!("{p}if {test:?}");
                        pr(then, code, d + 1);
                        println!("{p}else");
                        pr(els, code, d + 1);
                    }
                    Node::Block(b) => { println!("{p}block"); pr(b, code, d + 1); }
                    Node::Loop(b) => { println!("{p}loop"); pr(b, code, d + 1); }
                    o => println!("{p}{o:?}"),
                }
            }
        }
        pr(&simplify(&known_waves(&code, &t.body)), &code, 0);
    }

    /// A wave test's vote comes right after the instruction it reads.
    #[test]
    fn a_vote_follows_its_instruction() {
        let c = code(&["v_cmpx_gt_u32", "v_mov_b32", "s_endpgm"]);
        let cond = Cond { reg: 126, at: 0 };
        let body = vec![on(&[0]), Node::If { test: Test::Wave(cond), then: vec![on(&[1])], els: vec![] }, on(&[2]), Node::End];
        let s = cut(&c, &body).unwrap();
        assert_eq!(s[0].1, Some(Point::Sync(vec![Op::Vote { at: 0, reg: 126 }])));
        assert!(point(s[0].1.as_ref().unwrap(), "gi", &mut |_| None).contains("InterlockedOr(ngg_w0_126[gi >> 6u], 1u)"));
    }
}
