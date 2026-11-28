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
    /// Before `v_readfirstlane_b32` / `v_readlane_b32` at `at`: publish VGPR `src`. `paths`:
    /// the tests (and sides) that lead to the read, one list per copy of it; with `ballot`
    /// (a first-lane read whose exec is not known at lift time) the threads on a path that are
    /// active also publish their bit, and the first one set is the lane read.
    Read { at: usize, src: u32, paths: Vec<Vec<(Test, bool)>>, ballot: bool },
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

/// The register number of our own flags: `Test::Lane(Cond { reg: FLAG, at })` reads flag `at`
/// (`t{at}_{FLAG}` in the lifter), and a `Code` entry whose index is `at` (past the program's
/// last instruction) sets it.
pub const FLAG: u32 = 4096;

/// Drop jumps that change nothing (a break or end in tail position of what it leaves), then
/// flatten blocks no jump leaves. `base`: the program's instruction count (flags are numbered
/// from it).
pub fn simplify(body: &[Node], base: usize) -> Vec<Node> {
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
                // Leaving further out: what follows here, and `k`, never runs.
                Node::Break(_) | Node::Continue(_) | Node::End => {
                    out.extend(lower(std::slice::from_ref(x), 0));
                    return Some(out);
                }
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
    // The same without copies: a break sets the block's flag `f`, and what follows anything
    // that may break runs under `if (!f)`: `if (c) { a; break; } y;` becomes
    // `if (c) { a; f = true; } if (!f) { y; }`. Linear in size; for blocks outside loops (the
    // flag starts false once).
    fn guard(ns: &[Node], f: usize) -> Option<Vec<Node>> {
        let mut out = Vec::new();
        for (i, x) in ns.iter().enumerate() {
            match x {
                Node::Break(0) => {
                    out.push(Node::Code(vec![(f, crate::structure::Act::On)]));
                    return Some(out);
                }
                Node::Break(_) | Node::Continue(_) | Node::End => {
                    out.extend(lower(std::slice::from_ref(x), 0));
                    return Some(out);
                }
                Node::If { test, then, els } if breaks_here(then) || breaks_here(els) => {
                    out.push(Node::If { test: *test, then: guard(then, f)?, els: guard(els, f)? });
                    let rest = guard(&ns[i + 1..], f)?;
                    if !rest.is_empty() {
                        out.push(Node::If { test: Test::Lane(crate::structure::Cond { reg: FLAG, at: f }), then: Vec::new(), els: rest });
                    }
                    return Some(out);
                }
                o => {
                    if targets(std::slice::from_ref(o), 0) {
                        return None;
                    }
                    out.extend(lower(std::slice::from_ref(o), 0));
                }
            }
        }
        Some(out)
    }
    fn flatten(ns: Vec<Node>, next: &mut usize, in_loop: bool) -> Vec<Node> {
        let mut out = Vec::new();
        for x in ns {
            match x {
                Node::Block(b) => {
                    let b = flatten(b, next, in_loop);
                    // ponytail: copies first (they keep wave-index arms aligned at barriers),
                    // flags past 256 copied nodes.
                    let mut budget = 256;
                    if !targets(&b, 0) {
                        out.extend(lower(&b, 0));
                    } else if let Some(p) = place(&b, &[], &mut budget) {
                        out.extend(flatten(p, next, in_loop));
                    } else if let Some(p) = (!in_loop).then(|| guard(&b, *next)).flatten() {
                        *next += 1;
                        out.extend(flatten(p, next, in_loop));
                    } else {
                        out.push(Node::Block(b));
                    }
                }
                Node::Loop(b) => out.push(Node::Loop(flatten(b, next, true))),
                Node::If { test, then, els } => out.push(Node::If { test, then: flatten(then, next, in_loop), els: flatten(els, next, in_loop) }),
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
    let mut next = base;
    flatten(strip(body, &BTreeSet::new(), true), &mut next, false)
}

/// The flags a cut program uses (to declare, false at the start).
pub fn flags(segs: &Segments) -> BTreeSet<usize> {
    fn walk(ns: &[Node], out: &mut BTreeSet<usize>) {
        for n in ns {
            match n {
                Node::If { test, then, els } => {
                    if let Test::Lane(c) = test {
                        if c.reg == FLAG {
                            out.insert(c.at);
                        }
                    }
                    walk(then, out);
                    walk(els, out);
                }
                Node::Block(b) | Node::Loop(b) => walk(b, out),
                _ => {}
            }
        }
    }
    let mut out = BTreeSet::new();
    for (ns, _) in segs {
        walk(ns, &mut out);
    }
    out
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
        Node::Code(v) => v.iter().any(|&(k, _)| code.get(k).is_some_and(|i| name(i) == "s_barrier" || lane_read(i).is_some()) || votes.iter().any(|&(a, _)| a == k)),
        Node::If { then, els, .. } => has_point(then, code, votes) || has_point(els, code, votes),
        Node::Block(b) | Node::Loop(b) => has_point(b, code, votes),
        _ => false,
    })
}

/// A group-level point inside a loop, at any depth.
fn in_loop(ns: &[Node], code: &[Inst], votes: &BTreeSet<(usize, u32)>) -> bool {
    ns.iter().any(|n| match n {
        Node::Loop(b) => has_point(b, code, votes),
        Node::If { then, els, .. } => in_loop(then, code, votes) || in_loop(els, code, votes),
        Node::Block(b) => in_loop(b, code, votes),
        _ => false,
    })
}

/// Cut a (simplified) node list at its group-level points. `votes`: the (instruction,
/// register) pairs some wave test reads.
fn split(ns: &[Node], code: &[Inst], votes: &BTreeSet<(usize, u32)>, path: &[(Test, bool)]) -> Result<Segments, String> {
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
                    let Some(i) = code.get(k) else {
                        run.push((k, act)); // one of our flags
                        continue;
                    };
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
                        let ballot = name(i) == "v_readfirstlane_b32" && exec_at(code, k).is_none();
                        close(&mut segs, Point::Sync(vec![Op::Read { at: k, src: src - 256, paths: vec![path.to_vec()], ballot }]));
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
                // A voted wave test has one answer per console wave, kept in group-shared
                // memory: it can be cut like a uniform test.
                if matches!(test, Test::Wave(c) if !votes.contains(&(c.at, c.reg))) {
                    return Err("a group-level point inside a wave-level branch".into());
                }
                let with = |side: bool| path.iter().copied().chain([(*test, side)]).collect::<Vec<_>>();
                let (a, b) = (split(then, code, votes, &with(true))?, split(els, code, votes, &with(false))?);
                if a.iter().chain(&b).any(|s| escapes(&s.0, 0)) {
                    return Err("a jump or end inside an if cut at a group-level point".into());
                }
                let joined = join(a, b)?;
                let n = joined.len();
                for (k, (sa, sb, p)) in joined.into_iter().enumerate() {
                    // The first part always stands, so a kept uniform answer is taken where the
                    // test is (later parts reuse it).
                    if k == 0 || !(sa.is_empty() && sb.is_empty()) {
                        push(&mut segs, Node::If { test: *test, then: sa, els: sb });
                    }
                    if k + 1 < n {
                        close(&mut segs, p.unwrap());
                    }
                }
            }
            Node::Block(b) | Node::Loop(b) => {
                if has_point(b, code, votes) {
                    return Err(format!("a group-level point inside a {}", if in_loop(std::slice::from_ref(x), code, votes) { "loop" } else { "block left by a jump" }));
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
/// Add an op to a sync's list; a read already there from another copy takes this copy's paths.
fn merge_op(ops: &mut Vec<Op>, o: Op) {
    if let Op::Read { at, paths, .. } = &o {
        if let Some(Op::Read { paths: p, .. }) = ops.iter_mut().find(|x| matches!(x, Op::Read { at: a, .. } if a == at)) {
            p.extend(paths.iter().cloned());
            return;
        }
    }
    if !ops.contains(&o) {
        ops.push(o);
    }
}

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
    // The reads a sync publishes, by instruction.
    fn reads(o: &Option<Vec<Op>>) -> BTreeSet<usize> {
        o.iter().flatten().filter_map(|x| if let Op::Read { at, .. } = x { Some(*at) } else { None }).collect()
    }
    for (j, (xa, xb)) in ia.into_iter().zip(ib).enumerate() {
        // Each arm's syncs in order; a lane read's two copies (one per arm) must meet at one
        // sync, so an arm whose next sync holds a read the other arm reaches later waits (an
        // empty segment) while the other goes on.
        let (mut xa, mut xb) = (std::collections::VecDeque::from(xa), std::collections::VecDeque::from(xb));
        loop {
            let (more_a, more_b) = (xa.len() > 1, xb.len() > 1);
            if !more_a && !more_b {
                break;
            }
            let later = |x: &std::collections::VecDeque<(Vec<Node>, Option<Vec<Op>>)>, r: &BTreeSet<usize>| x.iter().skip(1).any(|e| !reads(&e.1).is_disjoint(r));
            let (ra, rb) = (xa.front().map(|e| reads(&e.1)).unwrap_or_default(), xb.front().map(|e| reads(&e.1)).unwrap_or_default());
            let wait_a = !more_a || more_b && !ra.is_empty() && ra.is_disjoint(&rb) && later(&xb, &ra);
            let wait_b = !more_b || more_a && !rb.is_empty() && ra.is_disjoint(&rb) && later(&xa, &rb) && !wait_a;
            let (sa, pa) = if wait_a { Default::default() } else { xa.pop_front().unwrap() };
            let (sb, pb) = if wait_b { Default::default() } else { xb.pop_front().unwrap() };
            let mut ops = pa.unwrap_or_default();
            for o in pb.unwrap_or_default() {
                merge_op(&mut ops, o);
            }
            out.push((sa, sb, Some(Point::Sync(ops))));
        }
        let (sa, _) = xa.pop_front().unwrap_or_default();
        let (sb, _) = xb.pop_front().unwrap_or_default();
        out.push((sa, sb, if j + 1 < n { Some(Point::Barrier) } else { None }));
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
    cut_with(code, body, &BTreeSet::new())
}

/// `cut`, with the structurer's lane-scc instructions (`scc_votes`).
pub fn cut_with(code: &[Inst], body: &[Node], lane_scc: &BTreeSet<usize>) -> Result<Segments, String> {
    let b = simplify(&branch_copies(code, &known_waves(code, body)), code.len());
    let mut votes = wave_tests(&b);
    votes.extend(scc_votes(code, lane_scc).into_iter().map(|k| (k, 253)));
    let segs = split(&b, code, &votes, &[])?;
    // Copies of one lane read padded to different syncs would publish twice: refused.
    let mut seen = BTreeSet::new();
    for (_, p) in &segs {
        if let Some(Point::Sync(ops)) = p {
            for o in ops {
                if let Op::Read { at, .. } = o {
                    if !seen.insert(*at) {
                        return Err("copies of one lane read at different sync points".into());
                    }
                }
            }
        }
    }
    Ok(segs)
}

/// Whether skipping the code an execz branch at `at` jumps over changes nothing a thread can see
/// when no lane of the wave is active: what it writes in scalar registers (and VCC, M0) is read
/// nowhere after it before being written again, its exec writes keep exec 0 (they AND with exec
/// or are compares, which write 0 for inactive lanes), and it holds no barrier, message, scalar
/// store or end. Then an inactive thread may run it as if some lane were active: the console's
/// answer to the wave test does not matter to it.
pub fn dead_when_idle(code: &[Inst], at: usize) -> bool {
    idle_use(code, at).is_none()
}

/// Why `dead_when_idle` fails: (register or u32::MAX, instruction) of the first use found.
pub fn idle_use(code: &[Inst], at: usize) -> Option<(u32, usize)> {
    let index: std::collections::HashMap<u32, usize> = code.iter().enumerate().map(|(k, i)| (i.off, k)).collect();
    let Some(&tgt) = code[at].branch_target().and_then(|t| index.get(&t)) else { return Some((u32::MAX, at)) };
    if tgt <= at {
        return Some((u32::MAX, at));
    }
    let region = at + 1..tgt;
    let mut written = BTreeSet::new();
    for k in region.clone() {
        let i = &code[k];
        let n = name(i);
        if matches!(n, "s_barrier" | "s_sendmsg" | "s_endpgm") || n.starts_with("s_store") || n.starts_with("s_buffer_store") || n.starts_with("s_atomic") {
            return Some((u32::MAX, k));
        }
        if crate::structure::ops::writes_exec(i) && !(n.starts_with("v_cmpx") || n.contains("and") && crate::structure::ops::sreads(i).contains(&126) || n.contains("and") && n.contains("saveexec")) {
            return Some((126, k));
        }
        for r in (0..108).chain([124]) {
            if crate::mask::writes(i, r) {
                written.insert(r);
            }
        }
    }
    // Forward from every way out of the region: a read of a written register before it is
    // written again outside the region is a use.
    // SCC (253 here) written by scalar ALU work other than moves; read by selects, carries,
    // scc branches and VOP3 operand 253 (guide 13.1). M0 is read by s_sendmsg too.
    const SCC: u32 = 253;
    let writes_scc = |i: &Inst| matches!(i.enc, crate::isa::Enc::Sop2 | crate::isa::Enc::Sopc | crate::isa::Enc::Sopk) || i.enc == crate::isa::Enc::Sop1 && !name(i).starts_with("s_mov");
    let reads_scc = |i: &Inst| {
        let n = name(i);
        n.starts_with("s_cselect") || n.starts_with("s_cbranch_scc") || n.starts_with("s_addc") || n.starts_with("s_subb") || n.starts_with("s_cmov")
            || i.enc == crate::isa::Enc::Vop3 && [i.f(40, 32), i.f(49, 41), i.f(58, 50)].contains(&SCC)
            || matches!(i.enc, crate::isa::Enc::Sop1 | crate::isa::Enc::Sop2 | crate::isa::Enc::Sopc) && (i.f(7, 0) == SCC || i.f(15, 8) == SCC)
    };
    if region.clone().any(|k| writes_scc(&code[k])) {
        written.insert(SCC);
    }
    let reads = |i: &Inst, r: u32| if r == SCC { reads_scc(i) } else { crate::structure::ops::sreads(i).contains(&r) || r == 124 && name(i) == "s_sendmsg" };
    let kills = |i: &Inst, r: u32| if r == SCC { writes_scc(i) } else { crate::mask::writes(i, r) };
    for r in written {
        let mut seen = vec![false; code.len()];
        let mut work: Vec<usize> = region.clone().flat_map(|k| crate::mask::successors(code, &index, k)).filter(|s| !region.contains(s)).collect();
        while let Some(k) = work.pop() {
            if std::mem::replace(&mut seen[k], true) {
                continue;
            }
            if reads(&code[k], r) {
                return Some((r, k));
            }
            if kills(&code[k], r) {
                continue;
            }
            work.extend(crate::mask::successors(code, &index, k).into_iter().filter(|s| !region.contains(s)));
        }
    }
    None
}

/// A lane or wave test taken at a branch reads its register as it stands at the branch, which
/// no `Code` holds: the branch itself goes into the code before the if (it emits nothing; the
/// lifter takes the test's copy after it, and a vote stands right there).
pub fn branch_copies(code: &[Inst], ns: &[Node]) -> Vec<Node> {
    let mut out = Vec::new();
    for x in ns {
        match x {
            Node::If { test, then, els } => {
                if let Test::Lane(c) | Test::Wave(c) = test {
                    if code.get(c.at).is_some_and(|i| crate::structure::ops::branch(i).is_some()) {
                        let entry = (c.at, crate::structure::Act::On);
                        match out.last_mut() {
                            Some(Node::Code(v)) => v.push(entry),
                            _ => out.push(Node::Code(vec![entry])),
                        }
                    }
                }
                out.push(Node::If { test: *test, then: branch_copies(code, then), els: branch_copies(code, els) });
            }
            Node::Block(b) => out.push(Node::Block(branch_copies(code, b))),
            Node::Loop(b) => out.push(Node::Loop(branch_copies(code, b))),
            o => out.push(o.clone()),
        }
    }
    out
}

/// Wave tests of exec where exec is known at lift time (`exec_at`): the wave's answer is
/// whether it is nonzero, so the if is the side taken. Wave tests whose skipped code is dead
/// when the wave is idle (`dead_when_idle`) take the side that runs it.
pub fn known_waves(code: &[Inst], ns: &[Node]) -> Vec<Node> {
    let mut out = Vec::new();
    for x in ns {
        match x {
            Node::If { test: Test::Wave(c), then, els } if c.reg == 126 && exec_at(code, c.at).is_some() => {
                let side = if exec_at(code, c.at) != Some(0) { then } else { els };
                out.extend(known_waves(code, side));
            }
            Node::If { test: Test::Wave(c), then, .. } if c.reg == 126 && crate::structure::ops::branch(&code[c.at]).is_some_and(|b| b.0 == crate::structure::ops::EXECZ) && dead_when_idle(code, c.at) => {
                out.extend(known_waves(code, then));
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
    pub first: std::collections::BTreeMap<usize, Result<String, String>>,
    /// Declarations before the entry (point storage, group-shared memory).
    pub decl: String,
    pub lds: bool,
    /// Mask ops whose SCC is a console-wave vote (`scc_votes`).
    pub scc_votes: BTreeSet<usize>,
    /// The last mask op the lifter ran (its SCC is per thread).
    pub mask_scc: Option<usize>,
    /// Registers holding a copied lane scc (one bit per thread).
    pub scc_copies: BTreeSet<u32>,
    /// Instructions that read s3 as it was at launch.
    pub s3_launch: BTreeSet<usize>,
}

/// Dwords of group-shared memory a mesh program's LDS gets. ponytail: fixed 16 KiB (the
/// program's own LDS size is in pipeline state not read yet); out-of-range indices clamp.
pub const LDS_DWORDS: u32 = 4096;

impl Lift {
    pub fn new(code: &[Inst], segs: &Segments, threads: u32, lane_scc: &BTreeSet<usize>) -> Lift {
        // A first lane not known at lift time comes from the read's ballot (`ngg_f{k}`).
        let first = code.iter().enumerate().filter(|(_, i)| name(i) == "v_readfirstlane_b32").map(|(k, _)| (k, Ok(first_lane(code, k).map_or(format!("ngg_f{k}"), |l| format!("{l}u"))))).collect();
        let s3_launch = code
            .iter()
            .enumerate()
            .filter(|(_, i)| crate::structure::ops::sreads(i).contains(&3) && crate::mask::reaching_writes(code, i.off, 3).contains(&u32::MAX))
            .map(|(k, _)| k)
            .collect();
        let mut rep = repeated_uniform(segs);
        rep.extend(path_uniforms(segs));
        Lift { rep, first, decl: decls(segs, threads), s3_launch, scc_votes: scc_votes(code, lane_scc), ..Default::default() }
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

/// 64-lane mask ops whose SCC (result not zero: some lane of the console wave set, guide 12.1
/// SOP2 / 12.3 SOP1 pseudocode) is read as data by `s_cselect`, `s_cmov`, `s_addc` or `s_subb`
/// before anything else could write SCC, with no branch, branch target or barrier between: the
/// answer is the console wave's vote on each thread's bit (`scc_l`, register 253), published
/// right after the op. So is a compare with 0 of a copied lane scc (`lane_scc`, the structurer's
/// per-thread SCC instructions): the copy's SCC was such a vote on the console.
pub fn scc_votes(code: &[Inst], lane_scc: &BTreeSet<usize>) -> BTreeSet<usize> {
    let targets: BTreeSet<u32> = code.iter().filter_map(|i| i.branch_target()).collect();
    let mut out = BTreeSet::new();
    for (k, i) in code.iter().enumerate() {
        let n = name(i);
        let op = n.trim_start_matches("s_").split('_').next().unwrap_or("");
        let bitwise = matches!(op, "and" | "or" | "xor" | "andn2" | "orn2" | "nand" | "nor" | "xnor");
        let mask = n.ends_with("_b64") && (i.enc == crate::isa::Enc::Sop2 && bitwise || n.contains("saveexec") || n.contains("wrexec"))
            || i.enc == crate::isa::Enc::Sopc && lane_scc.contains(&k);
        if !mask {
            continue;
        }
        for j in k + 1..code.len() {
            let x = &code[j];
            if targets.contains(&x.off) {
                break;
            }
            let m = name(x);
            if matches!(m, "s_cselect_b32" | "s_cselect_b64" | "s_cmov_b32" | "s_cmov_b64" | "s_cmovk_i32" | "s_addc_u32" | "s_subb_u32") {
                out.insert(k);
                if m.starts_with("s_add") || m.starts_with("s_sub") {
                    break;
                }
                continue;
            }
            // Vector ops, scalar loads and waits leave SCC; anything else stops the search.
            let quiet = crate::structure::sim::vector(x) || x.enc == crate::isa::Enc::Smem || matches!(m, "s_waitcnt" | "s_nop" | "s_mov_b32" | "s_mov_b64" | "s_movk_i32");
            if !quiet || x.branch_target().is_some() {
                break;
            }
        }
    }
    out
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
    let index: std::collections::HashMap<u32, usize> = code.iter().enumerate().map(|(k, i)| (i.off, k)).collect();
    let mut preds = vec![Vec::new(); code.len()];
    for j in 0..code.len() {
        for s in crate::mask::successors(code, &index, j) {
            preds[s].push(j);
        }
    }
    // The instructions whose write of `r` reaches `k`; for exec every exec writer counts
    // (compares with an x, saveexec and wrexec forms, not only those naming exec as SDST).
    let reaching = |k: usize, r: u32| -> Option<Vec<usize>> {
        let writes = |i: &Inst| if r == 126 { crate::structure::ops::writes_exec(i) } else { crate::mask::writes(i, r) };
        let mut seen = vec![false; code.len()];
        let mut work = preds[k].clone();
        let mut out = Vec::new();
        if work.is_empty() {
            return None; // the launch value
        }
        while let Some(j) = work.pop() {
            if std::mem::replace(&mut seen[j], true) {
                continue;
            }
            if writes(&code[j]) {
                out.push(j);
            } else if preds[j].is_empty() {
                return None;
            } else {
                work.extend(preds[j].iter().copied());
            }
        }
        Some(out)
    };
    fn of(code: &[Inst], k: usize, r: u32, depth: u32, reaching: &dyn Fn(usize, u32) -> Option<Vec<usize>>) -> Option<u64> {
        if depth > 8 {
            return None;
        }
        let mut val = None;
        for j in reaching(k, r)? {
            let i = &code[j];
            // SOP1 S_MOV_B64: SDST [22:16], SSRC0 [7:0] (guide 13.1 table 67); any other writer
            // of the register leaves it unknown.
            if name(i) != "s_mov_b64" || i.enc != crate::isa::Enc::Sop1 || i.f(22, 16) != r {
                return None;
            }
            let v = match i.f(7, 0) {
                // Inline integers 0..64 and -1 (guide 13.1, SSRC0 128-192, 193).
                c @ 128..=192 => (c - 128) as u64,
                193 => u64::MAX,
                126 => of(code, j, 126, depth + 1, reaching)?,
                s @ 0..=104 => of(code, j, s, depth + 1, reaching)?,
                _ => return None,
            };
            if val.is_some_and(|x| x != v) {
                return None;
            }
            val = Some(v);
        }
        val
    }
    of(code, k, 126, 0, &reaching)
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
    let mut done = BTreeSet::new();
    for (_, p) in segs {
        if let Some(Point::Sync(ops)) = p {
            for o in ops {
                let d = match o {
                    Op::Read { at, ballot, .. } => {
                        let mut d = format!("groupshared uint ngg_x{at}[{threads}];\n");
                        if *ballot {
                            d += &format!("groupshared uint ngg_b{at}[{}];\n", 2 * threads.div_ceil(64));
                        }
                        d
                    }
                    Op::Vote { at, reg } => format!("groupshared uint ngg_w{at}_{reg}[{}];\n", threads.div_ceil(64)),
                };
                if done.insert(d.clone()) {
                    h += &d;
                }
            }
        }
    }
    h
}

/// Function-scope variables: the first lane of each balloted read.
pub fn locals(segs: &Segments) -> String {
    let mut h = String::new();
    let mut done = BTreeSet::new();
    for (_, p) in segs {
        if let Some(Point::Sync(ops)) = p {
            for o in ops {
                if let Op::Read { at, ballot: true, .. } = o {
                    if done.insert(*at) {
                        h += &format!("    uint ngg_f{at} = 0u;\n");
                    }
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
                match o {
                    Op::Vote { at, reg } => h += &format!("    if ({gi} < 2u) ngg_w{at}_{reg}[{gi}] = 0u;\n"),
                    Op::Read { at, ballot: true, .. } => h += &format!("    if ({gi} < 4u) ngg_b{at}[{gi}] = 0u;\n"),
                    _ => {}
                }
            }
        }
    }
    h
}

/// A point's HLSL, at the top level. `vreg(n)` names VGPR n (the lifter's name, or an error
/// when the thread never wrote it: then 0 is published, which only lanes no read selects hold).
/// `test(t)` renders a test as the lifter does where the point stands (a cut uniform test by
/// its kept answer); `act` is the thread's exec bit.
pub fn point(p: &Point, gi: &str, act: &str, vreg: &mut dyn FnMut(u32) -> Option<String>, test: &mut dyn FnMut(&Test) -> String) -> String {
    let bar = "    GroupMemoryBarrierWithGroupSync();\n";
    match p {
        Point::Barrier => bar.to_string(),
        Point::Sync(ops) => {
            let mut h = String::from(bar);
            let mut after = String::new();
            for o in ops {
                match o {
                    Op::Read { at, src, paths, ballot } => {
                        h += &format!("    ngg_x{at}[{gi}] = {};\n", vreg(*src).unwrap_or_else(|| "0u".into()));
                        if *ballot {
                            let on: Vec<String> = paths
                                .iter()
                                .map(|p| {
                                    let t: Vec<String> = p.iter().map(|(t, side)| format!("{}{}", if *side { "" } else { "!" }, test(t))).collect();
                                    if t.is_empty() { "true".to_string() } else { format!("({})", t.join(" && ")) }
                                })
                                .collect();
                            h += &format!("    if ({act} && ({})) InterlockedOr(ngg_b{at}[(({gi} >> 6u) << 1u) | (({gi} >> 5u) & 1u)], 1u << ({gi} & 31u));\n", on.join(" || "));
                            // Guide 12.8 VOP1: the first lane set in exec, lane 0 when none is.
                            after += &format!("    {{ uint lo_ = ngg_b{at}[({gi} >> 6u) << 1u], hi_ = ngg_b{at}[(({gi} >> 6u) << 1u) | 1u]; ngg_f{at} = lo_ != 0u ? firstbitlow(lo_) : (hi_ != 0u ? 32u + firstbitlow(hi_) : 0u); }}\n");
                        }
                    }
                    Op::Vote { at, reg } => h += &format!("    if (t{at}_{reg}) InterlockedOr(ngg_w{at}_{reg}[{gi} >> 6u], 1u);\n"),
                }
            }
            h + bar + &after
        }
    }
}

/// Uniform tests that a ballot's paths read (kept like the cut ones).
pub fn path_uniforms(segs: &Segments) -> BTreeSet<usize> {
    let mut out = BTreeSet::new();
    for (_, p) in segs {
        if let Some(Point::Sync(ops)) = p {
            for o in ops {
                if let Op::Read { paths, ballot: true, .. } = o {
                    for (t, _) in paths.iter().flatten() {
                        if let Test::Uniform(k) = t {
                            out.insert(*k);
                        }
                    }
                }
            }
        }
    }
    out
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

    /// A mask op's SCC read as data is voted; one another scalar op rewrites first is not.
    #[test]
    fn a_mask_scc_read_as_data_is_voted() {
        assert_eq!(scc_votes(&code(&["s_and_b64", "v_mov_b32", "s_cselect_b32", "s_cselect_b32"]), &BTreeSet::new()), BTreeSet::from([0]));
        assert!(scc_votes(&code(&["s_and_b64", "s_add_u32", "s_cselect_b32"]), &BTreeSet::new()).is_empty());
        assert!(scc_votes(&code(&["s_and_b32", "s_cselect_b32"]), &BTreeSet::new()).is_empty());
        let c = code(&["s_cmp_lg_i32", "s_cselect_b32"]);
        assert!(scc_votes(&c, &BTreeSet::new()).is_empty());
        assert_eq!(scc_votes(&c, &BTreeSet::from([0])), BTreeSet::from([0]));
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
        assert!(matches!(&s[0].1, Some(Point::Sync(o)) if matches!(&o[..], [Op::Read { at: 1, src: 5, .. }])));
        assert_eq!(repeated_uniform(&s), BTreeSet::from([2]));
        let looped = vec![Node::Loop(vec![on(&[0]), Node::Break(0)])];
        assert!(cut(&c, &looped).unwrap_err().contains("loop"));
    }

    /// An exec a compare narrows is not known at lift time; a saved constant restored is.
    #[test]
    fn exec_after_a_compare_is_unknown() {
        // s_mov_b64 exec, -1; v_cmpx; v_readfirstlane; s_mov_b64 exec, 1; v_readfirstlane.
        let mut c = code(&["s_mov_b64", "v_cmpx_gt_u32", "v_readfirstlane_b32", "s_mov_b64", "v_readfirstlane_b32", "s_endpgm"]);
        // SOP1 words: 0xbe << 24 | sdst << 16 | op << 8 | ssrc0, with the op from the name table.
        let sop1 = |op: u16, d: u32, s: u32| 0xbe80_0000 | d << 16 | (op as u32) << 8 | s;
        let mov = c[0].op;
        c[0].w = vec![sop1(mov, 126, 193)];
        c[3].w = vec![sop1(mov, 126, 129)];
        for (k, i) in c.iter_mut().enumerate() {
            i.w.truncate(1);
            i.off = 4 * k as u32;
        }
        assert_eq!(exec_at(&c, 1), Some(u64::MAX), "the s_mov before the compare reaches it");
        assert_eq!(exec_at(&c, 2), None, "v_cmpx narrows exec");
        assert_eq!(exec_at(&c, 4), Some(1));
        assert_eq!(first_lane(&c, 4), Ok(0));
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
                        let s = cut_with(&code, &t.body, &t.lane_scc)?;
                        for (_, p) in &s {
                            if let Some(Point::Sync(ops)) = p {
                                for o in ops {
                                    if let Op::Read { at, .. } = o {
                                        let _ = at;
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
                    Node::Code(v) => {
                        let v: Vec<_> = v.iter().filter(|x| x.0 < code.len()).collect();
                        if v.is_empty() {
                            println!("{p}set flag");
                            continue;
                        }
                        println!("{p}code {:x}..{:x} ({}) {}", code[v[0].0].off, code[v[v.len() - 1].0].off, v.len(), v.iter().filter(|x| matches!(name(&code[x.0]), "s_barrier" | "v_readfirstlane_b32")).map(|x| format!("{}@{:x}", name(&code[x.0]), code[x.0].off)).collect::<Vec<_>>().join(" "))
                    }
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
        pr(&simplify(&known_waves(&code, &t.body), code.len()), &code, 0);
        for (at, reg) in wave_tests(&t.body) {
            println!("wave test at {:x} reg {reg}: first use {:?}", code[at].off, idle_use(&code, at).map(|(r, k)| (r, format!("{:x} {}", code[k].off, name(&code[k])))));
        }
        fn count(ns: &[Node]) -> usize {
            ns.iter().map(|n| match n {
                Node::Code(v) => v.len(),
                Node::If { then, els, .. } => count(then) + count(els),
                Node::Block(b) | Node::Loop(b) => count(b),
                _ => 0,
            }).sum()
        }
        println!("{:?} tree {} instructions, cut {:?}, program {}", cut(&code, &t.body).map(|s| s.len()), count(&t.body), cut(&code, &t.body).map(|s| s.iter().map(|x| count(&x.0)).sum::<usize>()), code.len());
    }

    /// A wave test's vote comes right after the instruction it reads.
    #[test]
    fn a_vote_follows_its_instruction() {
        let c = code(&["v_cmpx_gt_u32", "v_mov_b32", "s_endpgm"]);
        let cond = Cond { reg: 126, at: 0 };
        let body = vec![on(&[0]), Node::If { test: Test::Wave(cond), then: vec![on(&[1])], els: vec![] }, on(&[2]), Node::End];
        let s = cut(&c, &body).unwrap();
        assert_eq!(s[0].1, Some(Point::Sync(vec![Op::Vote { at: 0, reg: 126 }])));
        assert!(point(s[0].1.as_ref().unwrap(), "gi", "act_", &mut |_| None, &mut |_| String::new()).contains("InterlockedOr(ngg_w0_126[gi >> 6u], 1u)"));
    }
}
