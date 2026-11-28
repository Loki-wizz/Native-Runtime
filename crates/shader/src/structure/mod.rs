//! The control-flow structurer (lane A, for lane D's lifter and lane F's walks): a decoded
//! program's branches, loops and early exits, which the console compiler expressed through the
//! exec mask and its saves and restores, as a tree of blocks, loops and ifs on lane or
//! wave-uniform conditions, that prints as real HLSL (plan 7(b)).
//!
//! How (each step in its module):
//! - `thread`: one thread's view of the program. exec is the thread's own `act` bit; where the
//!   console asks the wave "is this mask empty?", a thread whose own bit is 1 knows the answer,
//!   a thread whose bit is 0 takes the side it would have lived through inactive (checked
//!   statically), and only when neither holds is the wave asked (`Test::Wave`). An exec write
//!   whose result the thread cannot know splits the thread's path: a lane condition.
//! - `tree`: that graph as blocks, loops and ifs (dominator tree; irreducible graphs refused).
//! - `sim` and `check`: the proof. The console's wave runs on synthetic lanes (exec and masks
//!   as N-bit values, every scalar instruction run whatever exec is, compares random per lane,
//!   data hashed); the tree runs as threads of one wave on the PC; each lane must run the same
//!   vector instructions in the same order and read the same mask bits.
//!
//! What the lifter does with the tree:
//! - `Code` runs its instructions in order; each carries whether the thread is active there
//!   (`Act::On`, `Act::Off`, or `Act::Run`: the thread's `act` bit at run time, i.e. vector
//!   instructions under `if (act)`; used only where keeping the two apart would make the flow
//!   irreducible). Inactive entries are scalar instructions (run them: scalar work runs
//!   whatever exec is on the console) and vector instructions that write a lane mask (write
//!   this thread's bit 0).
//!   Exec writers stay in `Code`: they update the thread's `act` bit (and their save register);
//!   a lane mask register is the thread's own bit. Branch instructions never appear in `Code`.
//! - `Test::Lane(c)`: this thread's bit of `c.reg` after instruction `c.at` (exec = `act`; vcc;
//!   scc = whether the mask result of the instruction that set it has this thread's bit).
//!   `Test::Uniform(k)`: `code[k]` (a branch on wave-uniform data) jumps. `Test::Wave(c)`:
//!   the vote on `c.reg` taken at the `Structured::wave_votes` entry that made it
//!   (`WaveActiveAnyTrue` of the thread's bit, every thread present; such instructions are
//!   never split into active and inactive copies).
//! - `Structured::mask_data`: a lane mask read as data (bit counts, scans, arithmetic,
//!   compares other than with 0) reads the wave's mask, `WaveActiveBallot` of the thread's bit.
//! - Wave64 exec written one half at a time by a 32-bit op (`s_mov_b32 exec_lo, ..`): the
//!   threads of that half (lane < 32 for exec_lo) take their bit of the value, the others keep
//!   `act`.
//! - Whole-wave sections (`s_or_saveexec d, -1` .. the next exec write) leave `act` as it was
//!   for every thread: the reductions in them become wave operations over the threads present.

pub mod check;
pub mod ops;
pub mod region;
pub mod regs;
pub mod sim;
pub mod thread;
pub mod tree;

pub use thread::{Act, Cond};

thread_local! {
    /// The opaque regions (first, last instruction index) of the structure_opaque call running
    /// on this thread; empty otherwise. Read by the graph build, the wave run and the per-thread
    /// run, so their signatures stay as they are.
    static OPAQUE: std::cell::RefCell<Vec<(usize, usize)>> = const { std::cell::RefCell::new(Vec::new()) };
    /// Set by the wave run when a region's exit exec differs from its entry exec (its offset).
    static OPAQUE_BAD: std::cell::Cell<Option<u32>> = const { std::cell::Cell::new(None) };
}

/// The last instruction of the opaque region that starts at k, if one does.
pub(crate) fn opaque_at(k: usize) -> Option<usize> {
    OPAQUE.with(|o| o.borrow().iter().find(|r| r.0 == k).map(|r| r.1))
}
pub use tree::{Node, Test};

use crate::isa::Inst;

/// A structured program.
#[derive(Clone, Debug)]
pub struct Structured {
    pub body: Vec<Node>,
    /// Instructions whose scc is the thread's bit of a lane mask (`s_cmp_lg/eq` of a mask with
    /// 0, or `s_mov` of such an scc): the lifter computes them per thread, not as data.
    pub lane_scc: std::collections::BTreeSet<usize>,
    /// Instructions that read the scc of a lane test as data (`s_cselect`, `s_cmov`, `s_addc`
    /// after a mask operation): their scc is `WaveActiveAnyTrue` of the thread's bit.
    pub wave_scc: std::collections::BTreeSet<usize>,
    /// Where those sccs are made: the lifter takes `WaveActiveAnyTrue` of the thread's bit
    /// right after each of these, while every thread that will read it is present.
    pub wave_any_at: std::collections::BTreeSet<usize>,
    /// (instruction, register): right after the instruction the lifter takes
    /// `WaveActiveAnyTrue` of the thread's bit of the register, with every thread present;
    /// the `Test::Wave` tests on that register read it.
    pub wave_votes: std::collections::BTreeSet<(usize, u32)>,
    /// (instruction, register): a lane mask read as data (`s_bcnt1_i32_b64 s, exec`,
    /// `s_ff1_i32_b32 s, s3`, `s_add_u32 s, s3, -1` with s3 a mask): that input is the wave's
    /// mask, `WaveActiveBallot` of the thread's bit (a bit count is WaveActiveCountBits, the
    /// first set bit the first such lane).
    pub mask_data: std::collections::BTreeSet<(usize, u32)>,
    /// Opaque regions (first, last instruction index; `structure_opaque`): each sits in the
    /// tree as its first instruction, which stands for the whole region.
    pub opaque: Vec<(usize, usize)>,
    /// Quad reads (`check::quad_read`: s_wqm of exec, quad_perm, implicit-derivative samples)
    /// where a run of the tree as the console's wave had a thread present without the other
    /// three of its 2x2 quad: the PC's quad reads there would see a missing pixel. Everywhere
    /// else the tree keeps quads whole (shown on every seed compared).
    pub quad_split: std::collections::BTreeSet<usize>,
    /// Which of the structurer's limits were reached, counted (none of them is silent).
    pub caps: Caps,
}

/// The structurer's limits and how often each was met for one program.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Caps {
    /// Seeds whose wave runs ended and were compared lane for lane.
    pub seeds_compared: u32,
    /// Seeds whose wave run reached the 60,000-step cap (not compared).
    pub seeds_capped: u32,
    /// Structuring rounds (a round merges active and inactive copies where they must meet).
    pub rounds: u32,
    /// Past the round cap (4 for cycles, 8 for votes) every instruction was decided at run
    /// time (`Act::Run` everywhere).
    pub all_run: bool,
    /// Instructions the tree runs as `Act::Run` (the thread's bit decided at run time).
    pub run_instructions: u32,
    /// Searches for "the thread stays off until the branch target" cut at 4,000 steps (a wave
    /// test was taken instead).
    pub skip_searches_cut: u32,
}

/// Why a program is not structured, by name, and where.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Refusal {
    pub why: String,
    pub at: u32,
}

/// The structured program, checked on synthetic lanes (`seeds` runs that ended).
pub fn structure(code: &[Inst], w64: bool, seeds: u32) -> Result<Structured, Refusal> {
    structure_with(code, w64, seeds, Default::default())
}

/// The same, with the thread's activity decided at run time at the instructions in `merge`:
/// every thread's path meets there at one node of the tree.
pub fn structure_with(code: &[Inst], w64: bool, seeds: u32, merge: std::collections::HashSet<usize>) -> Result<Structured, Refusal> {
    match check::check_with(code, w64, seeds, merge) {
        Ok((t, _)) => Ok(t),
        Err(e) => {
            let at = e.split("(at ").nth(1).and_then(|x| u32::from_str_radix(x.trim_start_matches("0x").trim_end_matches(')'), 16).ok()).unwrap_or(0);
            Err(Refusal { why: e, at })
        }
    }
}

/// A wave64 program structured and checked as it runs on a 32-wide card: the console's
/// 64-lane wave against the tree run as two independent 32-thread waves (each PC wave's votes
/// and ballots see only its own threads). Ok means the 32-wide form is the console's.
pub fn structure_pc32(code: &[Inst], seeds: u32) -> Result<Structured, Refusal> {
    match check::check_in(code, true, seeds, Default::default(), 32) {
        Ok((t, _)) => Ok(t),
        Err(e) => {
            let at = e.split("(at ").nth(1).and_then(|x| u32::from_str_radix(x.trim_start_matches("0x").trim_end_matches(')'), 16).ok()).unwrap_or(0);
            Err(Refusal { why: e, at })
        }
    }
}

/// The program structured with each region (first, last instruction byte offsets, inclusive)
/// taken as one instruction: one entry at `first`, one exit to the instruction after `last`,
/// lane activity the same at both (lane F's ray walks). The graph treats a region as an
/// instruction that writes every register its instructions may write; the check runs the region
/// on the console's wave for the threads present (its records folded into one at `first`), so
/// the rest of the tree is proven against the console. Whatever the region leaves for later
/// code other than vector registers has to come out the same per thread: a scalar or mask the
/// region computes and later code reads fails the check.
pub fn structure_opaque(code: &[Inst], w64: bool, seeds: u32, merge: std::collections::HashSet<usize>, opaque: &[(u32, u32)]) -> Result<Structured, Refusal> {
    let refuse = |why: String, at: u32| Err(Refusal { why: format!("refused: {why} (at {at:#x})"), at });
    let index: std::collections::HashMap<u32, usize> = code.iter().enumerate().map(|(k, i)| (i.off, k)).collect();
    let mut rs: Vec<(usize, usize)> = Vec::new();
    for &(f, l) in opaque {
        let (Some(&a), Some(&b)) = (index.get(&f), index.get(&l)) else { return refuse(format!("an opaque region {f:#x}..{l:#x} not on instruction starts"), f) };
        // A loop entered by an s_branch just before it past its first instructions (a rotated
        // loop): the branch is the region's entry.
        let mut a = a;
        while a > 0 && ops::branch(&code[a - 1]).is_some_and(|x| !x.1) && code[a - 1].branch_target().and_then(|t| index.get(&t)).is_some_and(|&t| a <= t && t <= b) {
            a -= 1;
        }
        if b < a || b + 1 >= code.len() {
            return refuse(format!("an opaque region {f:#x}..{l:#x} empty or with no instruction after it"), f);
        }
        if let Some(o) = rs.iter().find(|r| r.0 <= b && a <= r.1) {
            return refuse(format!("opaque regions {f:#x}..{l:#x} and {:#x}..{:#x} overlap", code[o.0].off, code[o.1].off), f);
        }
        rs.push((a, b));
    }
    for (k, i) in code.iter().enumerate() {
        let t = i.branch_target().and_then(|t| index.get(&t).copied());
        let inside = |x: usize| rs.iter().find(|r| r.0 <= x && x <= r.1).copied();
        match (inside(k), t) {
            // A way in other than at the first instruction.
            (r, Some(t)) if inside(t).is_some_and(|q| t != q.0 && Some(q) != r) => return refuse(format!("a branch into opaque region {:#x}", code[inside(t).unwrap().0].off), i.off),
            // A way out other than to the instruction after the last.
            (Some(r), Some(t)) if !(r.0 <= t && t <= r.1) && t != r.1 + 1 => return refuse(format!("a branch out of opaque region {:#x} other than to its end", code[r.0].off), i.off),
            (Some(r), _) if ops::ends(i) || ops::computed_jump(i) => return refuse(format!("an end or computed jump inside opaque region {:#x}", code[r.0].off), i.off),
            _ => {}
        }
    }
    OPAQUE.with(|o| *o.borrow_mut() = rs.clone());
    OPAQUE_BAD.with(|b| b.set(None));
    let r = check::check_with(code, w64, seeds, merge);
    OPAQUE.with(|o| o.borrow_mut().clear());
    if let Some(at) = OPAQUE_BAD.with(|b| b.take()) {
        return refuse("exec at an opaque region's exit differs from its entry".into(), at);
    }
    match r {
        Ok((mut t, _)) => {
            t.opaque = rs;
            Ok(t)
        }
        Err(e) => {
            let at = e.split("(at ").nth(1).and_then(|x| u32::from_str_radix(x.trim_start_matches("0x").trim_end_matches(')'), 16).ok()).unwrap_or(0);
            Err(Refusal { why: e, at })
        }
    }
}

/// A structured program's tree checked again as PC waves of `group` threads against the
/// console's wave (votes, ballots and wave scc see only their own group).
pub fn regrouped(st: &Structured, code: &[Inst], w64: bool, seeds: u32, group: u32) -> Result<(), String> {
    check::recheck(&mut st.clone(), code, w64, seeds, group).map(|_| ())
}

/// The first and last instruction offset a node covers.
pub fn span(n: &Node, code: &[Inst]) -> Option<(u32, u32)> {
    let mut lo = u32::MAX;
    let mut hi = 0;
    let mut walk = |k: usize| {
        lo = lo.min(code[k].off);
        hi = hi.max(code[k].off);
    };
    fn each(n: &Node, f: &mut dyn FnMut(usize)) {
        match n {
            Node::Code(v) => v.iter().for_each(|&(k, _)| f(k)),
            Node::If { test, then, els } => {
                if let Test::Uniform(k) = test {
                    f(*k);
                }
                then.iter().chain(els).for_each(|c| each(c, f));
            }
            Node::Block(b) | Node::Loop(b) => b.iter().for_each(|c| each(c, f)),
            _ => {}
        }
    }
    each(n, &mut walk);
    (lo <= hi).then_some((lo, hi))
}

/// The tree as HLSL control flow: blocks as `do { } while (false)`, loops as
/// `[loop] for (;;) { ...; break; }`, a jump past the innermost frame through `uint jt`
/// (declared first). `code` prints a run of instructions, `test` a condition.
pub fn render(body: &[Node], code: &mut dyn FnMut(&[(usize, Act)]) -> String, test: &mut dyn FnMut(&Test) -> String) -> String {
    let mut out = String::from("uint jt = 0;\n");
    let mut frames: Vec<bool> = Vec::new(); // true = loop
    emit(body, code, test, &mut frames, &mut out, 0);
    out
}

fn emit(nodes: &[Node], code: &mut dyn FnMut(&[(usize, Act)]) -> String, test: &mut dyn FnMut(&Test) -> String, frames: &mut Vec<bool>, out: &mut String, ind: usize) {
    let pad = "    ".repeat(ind);
    let jump = |n: u32, cont: bool, frames: &[bool]| -> String {
        if n == 0 {
            return if cont { "continue;".into() } else { "break;".into() };
        }
        let level = frames.len() - 1 - n as usize;
        format!("jt = {}; break;", level * 2 + 2 + cont as usize)
    };
    for n in nodes {
        match n {
            Node::Code(v) => {
                for line in code(v).lines() {
                    out.push_str(&format!("{pad}{line}\n"));
                }
            }
            Node::If { test: t, then, els } => {
                out.push_str(&format!("{pad}if ({}) {{\n", test(t)));
                emit(then, code, test, frames, out, ind + 1);
                if !els.is_empty() {
                    out.push_str(&format!("{pad}}} else {{\n"));
                    emit(els, code, test, frames, out, ind + 1);
                }
                out.push_str(&format!("{pad}}}\n"));
            }
            Node::Block(b) | Node::Loop(b) => {
                let is_loop = matches!(n, Node::Loop(_));
                out.push_str(&format!("{pad}{}\n", if is_loop { "[loop] for (;;) {" } else { "do {" }));
                frames.push(is_loop);
                emit(b, code, test, frames, out, ind + 1);
                if is_loop {
                    out.push_str(&format!("{pad}    break;\n"));
                }
                frames.pop();
                out.push_str(&format!("{pad}{}\n", if is_loop { "}" } else { "} while (false);" }));
                // A jump aimed further out: this frame's parent takes it or passes it on.
                if let Some(&parent_loop) = frames.last() {
                    let level = frames.len() - 1;
                    let mut s = format!("{pad}if (jt != 0) {{ if (jt == {}) {{ jt = 0; break; }} ", level * 2 + 2);
                    if parent_loop {
                        s.push_str(&format!("if (jt == {}) {{ jt = 0; continue; }} ", level * 2 + 3));
                    }
                    s.push_str("break; }\n");
                    out.push_str(&s);
                }
            }
            Node::Break(n) => out.push_str(&format!("{pad}{}\n", jump(*n, false, frames))),
            Node::Continue(n) => out.push_str(&format!("{pad}{}\n", jump(*n, true, frames))),
            Node::End => out.push_str(&format!("{pad}return;\n")),
        }
    }
}

#[cfg(test)]
mod corpus;
#[cfg(test)]
mod tests;
