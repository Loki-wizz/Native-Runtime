//! One thread's view of the program. The console runs a wave on one scalar path with exec
//! saying which lanes take part. A thread on its own can follow that path except where the
//! wave asks about other lanes: "is exec empty?", "is this mask empty?". The rule: a thread
//! whose own bit says "not empty" knows the answer; a thread whose bit is 0 takes the side that
//! skips, which is right when it would have stayed inactive on the other side until the paths
//! meet (checked here statically, and the whole result checked by the simulator).
//!
//! The graph is built over (instruction, what the thread knows): whether it is active, and the
//! own bit of each mask register (0, 1, an unknown named by the instruction that made it, or
//! unknown). Where an exec write makes the thread's activity unknown, the graph splits on it:
//! that is a lane condition. Branches on data are wave-uniform and stay branches.

use super::ops::*;
use super::sim::{vector, vmask_dst, vmask_src};
use crate::isa::{Enc, Inst};
use std::collections::{BTreeMap, HashMap};

/// A thread's own bit of a mask register.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, PartialOrd, Ord)]
pub enum B {
    Zero,
    One,
    /// The unknown that instruction `.0` made, negated when `.1`.
    Var(u32, bool),
    Top,
}

impl B {
    fn not(self) -> B {
        match self {
            B::Zero => B::One,
            B::One => B::Zero,
            B::Var(v, n) => B::Var(v, !n),
            B::Top => B::Top,
        }
    }
    fn known(self) -> Option<bool> {
        match self {
            B::Zero => Some(false),
            B::One => Some(true),
            _ => None,
        }
    }
}

fn op2(base: &str, a: B, b: B) -> Option<B> {
    use B::*;
    let r = match base {
        "and" => match (a, b) {
            (Zero, _) | (_, Zero) => Zero,
            (One, x) | (x, One) => x,
            (x, y) if x == y => x,
            (Var(v, n), Var(w, m)) if v == w && n != m => Zero,
            _ => return None,
        },
        "or" => return op2("and", a.not(), b.not()).map(B::not),
        "xor" => match (a, b) {
            (Zero, x) | (x, Zero) => x,
            (One, x) | (x, One) => x.not(),
            (x, y) if x == y && x != Top => Zero,
            _ => return None,
        },
        "andn2" => return op2("and", a, b.not()),
        "orn2" => return op2("or", a, b.not()),
        "andn1" => return op2("and", a.not(), b),
        "orn1" => return op2("or", a.not(), b),
        "nand" => return op2("and", a, b).map(B::not),
        "nor" => return op2("or", a, b).map(B::not),
        "xnor" => return op2("xor", a, b).map(B::not),
        _ => return None,
    };
    Some(r)
}

/// Whether the thread is active: known, or decided at run time by its own `act` bit (where
/// keeping the two cases apart would make the graph irreducible: the instructions there are
/// predicated).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, PartialOrd, Ord)]
pub enum Act {
    Off,
    On,
    Run,
}

/// What a thread knows before an instruction.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct Abs {
    pub act: Act,
    /// Mask registers (by first register) and their own bits.
    pub bits: BTreeMap<u32, B>,
    /// scc: Some(bit) when it says whether a mask result is nonzero; None for data.
    pub scc: Option<B>,
    /// Unknowns decided on this path.
    pub facts: BTreeMap<u32, bool>,
    /// Mask registers that are data on some path here (a join of a mask with data): their
    /// value is not surely a lane mask.
    pub mixed: std::collections::BTreeSet<u32>,
}

impl Abs {
    fn get(&self, r: u32) -> Option<B> {
        if r == EXEC {
            return Some(match self.act {
                Act::On => B::One,
                Act::Off => B::Zero,
                Act::Run => B::Top,
            });
        }
        self.bits.get(&r).map(|&b| self.resolve(b))
    }
    fn resolve(&self, b: B) -> B {
        match b {
            B::Var(v, n) => match self.facts.get(&v) {
                Some(&x) => if x != n { B::One } else { B::Zero },
                None => b,
            },
            _ => b,
        }
    }
    /// Instruction k makes a new unknown: older copies of k's unknown become plain unknowns.
    fn renew(&mut self, k: u32) {
        for b in self.bits.values_mut() {
            if matches!(b, B::Var(v, _) if *v == k) {
                *b = B::Top;
            }
        }
        if matches!(self.scc, Some(B::Var(v, _)) if v == k) {
            self.scc = Some(B::Top);
        }
        self.facts.remove(&k);
    }
    fn assume(&mut self, b: B, value: bool) -> bool {
        match self.resolve(b) {
            B::Var(v, n) => {
                self.facts.insert(v, value != n);
                true
            }
            B::Top => true,
            x => x.known() == Some(value),
        }
    }
}

/// A per-thread condition: this thread's bit of register `reg` as it stands after
/// instruction `at` (exec after an exec write; vcc or scc at a branch).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Cond {
    pub reg: u32,
    pub at: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Exit {
    Goto(usize),
    /// A lane condition: `on` when the thread's bit is 1.
    Lane { cond: Cond, on: usize, off: usize },
    /// A wave-uniform branch on data: `code[branch]` jumps or not.
    Uniform { branch: usize, taken: usize, not: usize },
    /// The wave's question, answered for the whole wave: `on` when any thread present has
    /// its bit set (a thread whose bit is 0 may still run the `on` side, active).
    Wave { cond: Cond, on: usize, off: usize },
    End,
}

/// A run of instructions a thread executes, each with whether the thread is active there.
#[derive(Clone, Debug)]
pub struct GNode {
    pub insts: Vec<(usize, Act)>,
    pub exit: Exit,
    /// Activity on entry (for the tree's annotations).
    pub act: Act,
    /// The instructions whose states the node covers (branches included).
    pub states: Vec<usize>,
    /// The thread's activity at each of those.
    pub state_acts: Vec<Act>,
}

#[derive(Debug)]
pub struct Graph {
    pub nodes: Vec<GNode>,
    /// Instructions whose scc is the thread's bit of a lane mask (a compare of a mask with
    /// 0, or a copy of such an scc), not wave-uniform data.
    pub lane_scc: std::collections::BTreeSet<usize>,
    /// Instructions that read, as data, the scc of a lane test (s_cselect, s_cmov, s_addc ..
    /// after a mask operation): the wave's answer, `WaveActiveAnyTrue` of the thread's bit.
    pub wave_scc: std::collections::BTreeSet<usize>,
    /// The instructions whose scc those read: where the lifter takes `WaveActiveAnyTrue` of
    /// the thread's bit, while the threads that will ask are all present.
    pub wave_any_at: std::collections::BTreeSet<usize>,
    /// (instruction, register): right after the instruction, the wave's vote on the register
    /// (`WaveActiveAnyTrue` of the thread's bit, all threads present), which the wave tests
    /// on it that follow read: a thread off on one side of a lane split cannot poll the
    /// threads on the other side.
    pub wave_votes: std::collections::BTreeSet<(usize, u32)>,
    /// (instruction, register): a lane mask read as data (`s_bcnt1 s, exec`, `s_ff1`,
    /// `s_add_u32 s, s[mask], -1`, a compare other than with 0): the input is the wave's whole
    /// mask (WaveActiveBallot of the thread's bit), not the thread's bit.
    pub mask_data: std::collections::BTreeSet<(usize, u32)>,
    /// `inactive_until` searches cut at their step cap while building this graph.
    pub skip_searches_cut: u32,
}

thread_local! {
    static CUT: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

pub type Refuse = (&'static str, u32);

const MAX_STATES: usize = 60_000;

/// Is a mask register written by this instruction (its key), as a 64-bit pair or not.
fn mask_key(r: u32) -> u32 {
    r
}

/// Build the thread graph. `w64`: masks are register pairs.
pub fn build(code: &[Inst], w64: bool) -> Result<Graph, Refuse> {
    build_merged(code, w64, &std::collections::HashSet::new())
}

/// The same, with the thread's activity decided at run time at the instructions in `merge`.
pub fn build_merged(code: &[Inst], w64: bool, merge: &std::collections::HashSet<usize>) -> Result<Graph, Refuse> {
    let prof = std::env::var_os("STRUCTURE_TIME").is_some();
    let t0 = std::time::Instant::now();
    let index: HashMap<u32, usize> = code.iter().enumerate().map(|(k, i)| (i.off, k)).collect();
    let target = |k: usize| -> Result<usize, Refuse> {
        index.get(&code[k].branch_target().unwrap()).copied().ok_or(("branch into no instruction", code[k].off))
    };
    let live = liveness(code, &index);
    // The same skip question is asked each time the fixpoint revisits a branch: answer once.
    let skips: std::cell::RefCell<HashMap<(usize, usize, Abs), bool>> = Default::default();
    let skip = |on: usize, off: usize, a0: &Abs| -> bool {
        let key = (on, off, a0.clone());
        if let Some(&v) = skips.borrow().get(&key) {
            return v;
        }
        let v = inactive_until(code, &index, on, off, a0, w64, &live);
        skips.borrow_mut().insert(key, v);
        v
    };
    // One abstract state per (instruction, active): a fixpoint that joins what incoming paths
    // disagree on into unknowns (sound: the lifter evaluates an unknown bit at run time).
    let step_of = |k: usize, a: &Abs| -> Result<(Option<(usize, Act)>, IExit), Refuse> {
        let a = a.clone();
        let Some(i) = code.get(k) else { return Err(("runs past the last instruction", 0)) };
        if computed_jump(i) {
            return Err(("computed jump (s_setpc/s_swappc)", i.off));
        }
        if debug_branch(i) {
            return Err(("debugger branch", i.off));
        }
        let next = |k: usize| -> Result<usize, Refuse> {
            if code.get(k + 1).is_some_and(|n| n.off == code[k].off + code[k].len()) {
                Ok(k + 1)
            } else {
                Err(("falls into data", code[k].off))
            }
        };
        let (inst, exit) = if let Some(last) = super::opaque_at(k) {
            // An opaque region: one instruction from its start to the one after its last,
            // activity unchanged; what it may write is data afterwards.
            let mut b = a.clone();
            for j in k..=last {
                for r in may_write(&code[j]) {
                    if r == SCC {
                        b.scc = None;
                    } else if r != EXEC && r != EXEC + 1 {
                        b.bits.remove(&r);
                        b.mixed.remove(&r);
                    }
                }
            }
            (Some((k, a.act)), IExit::Goto(next(last)?, b))
        } else if ends(i) {
            (None, IExit::End)
        } else if let Some((op, cond)) = branch(i) {
            if !cond {
                (None, IExit::Goto(target(k)?, a.clone()))
            } else {
                let (t, n) = (target(k)?, next(k)?);
                let any = |reg: u32| -> Option<B> { a.get(reg) };
                // The wave's question and what this thread's own bit answers.
                let q: Option<(B, bool, u32)> = match op {
                    EXECZ => Some((any(EXEC).unwrap(), false, EXEC)),
                    EXECNZ => Some((any(EXEC).unwrap(), true, EXEC)),
                    VCCZ | VCCNZ => any(VCC).map(|b| (b, op == VCCNZ, VCC)),
                    SCC0 | SCC1 => a.scc.map(|b| (b, op == SCC1, SCC)),
                    _ => None,
                };
                match q {
                    // `on`: the side the wave takes when the mask is nonzero. Own bit 1
                    // decides it. Own bit 0 takes the other side when the thread would stay
                    // inactive on `on` until it reaches it; else the wave's answer is needed.
                    Some((b, nz, reg)) => {
                        let (on, off) = if nz { (t, n) } else { (n, t) };
                        let cond = Cond { reg, at: k };
                        let b = a.resolve(b);
                        let mut a0 = a.clone();
                        a0.assume(b, false);
                        let safe = b == B::One || skip(on, off, &a0);
                        match b {
                            B::One => (None, IExit::Goto(on, a.clone())),
                            B::Zero if safe => (None, IExit::Goto(off, a.clone())),
                            _ if !safe => (None, IExit::Wave(cond, (on, a.clone()), (off, a.clone()))),
                            b => {
                                let mut a1 = a.clone();
                                a1.assume(b, true);
                                (None, IExit::Lane(cond, (on, a1), (off, a0)))
                            }
                        }
                    }
                    None => (None, IExit::Uniform(k, (t, a.clone()), (n, a.clone()))),
                }
            }
        } else {
            let mut b = a.clone();
            let lane = transfer(&mut b, i, k, w64)?;
            // A register written here is what this instruction made it.
            for r in may_write(i) {
                b.mixed.remove(&r);
            }
            let n = next(k)?;
            let keep = a.act != Act::Off || vmask_dst(i).is_some_and(|d| d != EXEC) || super::sim::vscalar_dst(i).is_some() || !vector(i);
            let inst = keep.then_some((k, a.act));
            match lane {
                Some(c) => {
                    let (mut b1, mut b0) = (b.clone(), b.clone());
                    b1.act = Act::On;
                    b0.act = Act::Off;
                    if let Some(v) = c {
                        b1.assume(v, true);
                        b0.assume(v, false);
                    }
                    (inst, IExit::Lane(Cond { reg: EXEC, at: k }, (n, b1), (n, b0)))
                }
                None => (inst, IExit::Goto(n, b)),
            }
        };
        Ok((inst, exit))
    };
    let targets = |e: &IExit| -> Vec<(usize, Abs)> {
        match e {
            IExit::Goto(t, s) => vec![(*t, s.clone())],
            IExit::Lane(_, (t1, s1), (t0, s0)) | IExit::Uniform(_, (t1, s1), (t0, s0)) | IExit::Wave(_, (t1, s1), (t0, s0)) => vec![(*t1, s1.clone()), (*t0, s0.clone())],
            _ => vec![],
        }
    };
    let mut state: HashMap<(usize, Act), Abs> = HashMap::new();
    let mut s0 = Abs { act: Act::On, bits: BTreeMap::new(), scc: None, facts: BTreeMap::new(), mixed: Default::default() };
    normalise(&mut s0, live.get(0));
    state.insert((0, Act::On), s0);
    // In program order: paths join before they are carried on (fewer visits than last-in
    // first-out).
    let mut work: std::collections::BTreeSet<(usize, Act)> = std::collections::BTreeSet::from([(0usize, Act::On)]);
    let mut rounds = 0usize;
    while let Some(key) = work.pop_first() {
        rounds += 1;
        if rounds > MAX_STATES * 20 {
            return Err(("per-thread states do not settle", 0));
        }
        let a = state[&key].clone();
        let (_, exit) = step_of(key.0, &a)?;
        for (t, mut s) in targets(&exit) {
            normalise(&mut s, live.get(t));
            if merge.contains(&t) {
                s.act = Act::Run;
            }
            let kk = (t, s.act);
            let new = match state.get(&kk) {
                None => s,
                Some(old) => {
                    let j = join(old, &s);
                    if &j == old {
                        continue;
                    }
                    j
                }
            };
            state.insert(kk, new);
            work.insert(kk);
        }
    }
    let t_fix = t0.elapsed().as_secs_f64();
    let mut keys: Vec<(usize, Act)> = state.keys().copied().collect();
    keys.sort();
    let idx: HashMap<(usize, Act), usize> = keys.iter().enumerate().map(|(n, &k)| (k, n)).collect();
    let at: Vec<(usize, Abs)> = keys.iter().map(|k| (k.0, state[k].clone())).collect();
    let entry = idx[&(0, Act::On)];
    let mut step: Vec<Option<(Option<(usize, Act)>, IExit)>> = Vec::new();
    for (k, a) in &at {
        let (inst, exit) = step_of(*k, a)?;
        let id = |t: usize, s: &Abs| idx[&(t, if merge.contains(&t) { Act::Run } else { s.act })];
        let ex = match exit {
            IExit::End => IExit2::End,
            IExit::Goto(t, s) => IExit2::Goto(id(t, &s)),
            IExit::Lane(c, (t1, s1), (t0, s0)) => IExit2::Lane(c, id(t1, &s1), id(t0, &s0)),
            IExit::Uniform(br, (t1, s1), (t0, s0)) => IExit2::Uniform(br, id(t1, &s1), id(t0, &s0)),
            IExit::Wave(c, (t1, s1), (t0, s0)) => IExit2::Wave(c, id(t1, &s1), id(t0, &s0)),
            IExit::Done(_) => unreachable!(),
        };
        step.push(Some((inst, IExit::Done(ex))));
    }
    let t_steps = t0.elapsed().as_secs_f64();
    // Chains of single-successor, single-predecessor states become one node.
    let succ = |id: usize| -> Vec<usize> {
        match &step[id].as_ref().unwrap().1 {
            IExit::Done(IExit2::Goto(t)) => vec![*t],
            IExit::Done(IExit2::Lane(_, a, b)) | IExit::Done(IExit2::Uniform(_, a, b)) | IExit::Done(IExit2::Wave(_, a, b)) => vec![*a, *b],
            _ => vec![],
        }
    };
    let mut preds = vec![0usize; at.len()];
    for id in 0..at.len() {
        for s in succ(id) {
            preds[s] += 1;
        }
    }
    preds[entry] += 1;
    let mut node_of: HashMap<usize, usize> = HashMap::new();
    let mut heads: Vec<usize> = (0..at.len()).filter(|&id| preds[id] != 1 || id == entry).collect();
    // A state whose single predecessor branches also starts a node.
    for id in 0..at.len() {
        let s = succ(id);
        if s.len() == 2 {
            heads.extend(s);
        }
    }
    heads.sort();
    heads.dedup();
    for (n, &h) in heads.iter().enumerate() {
        node_of.insert(h, n);
    }
    let mut nodes = Vec::new();
    for &h in &heads {
        let mut insts = Vec::new();
        let mut states = Vec::new();
        let mut state_acts = Vec::new();
        let mut id = h;
        let exit = loop {
            let (inst, ex) = step[id].as_ref().unwrap();
            insts.extend(*inst);
            states.push(at[id].0);
            state_acts.push(at[id].1.act);
            match ex {
                IExit::Done(IExit2::Goto(t)) if !node_of.contains_key(t) => id = *t,
                IExit::Done(IExit2::Goto(t)) => break Exit::Goto(node_of[t]),
                IExit::Done(IExit2::Lane(c, a, b)) => break Exit::Lane { cond: *c, on: node_of[a], off: node_of[b] },
                IExit::Done(IExit2::Uniform(br, a, b)) => break Exit::Uniform { branch: *br, taken: node_of[a], not: node_of[b] },
                IExit::Done(IExit2::Wave(c, a, b)) => break Exit::Wave { cond: *c, on: node_of[a], off: node_of[b] },
                _ => break Exit::End,
            }
        };
        nodes.push(GNode { insts, exit, act: at[h].1.act, states, state_acts });
    }
    let e = node_of[&entry];
    if e != 0 {
        nodes.swap(0, e);
        for n in &mut nodes {
            let fix = |x: &mut usize| {
                if *x == 0 {
                    *x = e
                } else if *x == e {
                    *x = 0
                }
            };
            match &mut n.exit {
                Exit::Goto(t) => fix(t),
                Exit::Lane { on, off, .. } => {
                    fix(on);
                    fix(off)
                }
                Exit::Uniform { taken, not, .. } => {
                    fix(taken);
                    fix(not)
                }
                Exit::Wave { on, off, .. } => {
                    fix(on);
                    fix(off)
                }
                Exit::End => {}
            }
        }
    }
    // Where scc carries a lane bit rather than data.
    let t_nodes = t0.elapsed().as_secs_f64();
    let mut lane_scc = std::collections::BTreeSet::new();
    let mut wave_scc = std::collections::BTreeSet::new();
    let mut mask_data = std::collections::BTreeSet::new();
    for (k, a) in &at {
        let i = &code[*k];
        let n = name(i);
        let mask = |c: u32| c == SCC && a.scc.is_some() || c < 128 && c != 125 && a.get(c).is_some();
        // Scalar ops whose result is data, not a mask (bitwise ops, moves and selects of
        // masks give masks; saveexec forms write exec; mask compares with 0 are lane tests).
        if matches!(i.enc, Enc::Sop1 | Enc::Sop2 | Enc::Sopc) && !whole_wave(i) && !quad_helpers(i) {
            let base = n.trim_start_matches("s_").rsplit_once('_').map(|x| x.0).unwrap_or("");
            // An op narrower than the wave (b32 in wave64) reads a mask's half as data.
            // A wave32 64-bit op is two words; a word mixing a mask with data reads the mask as
            // data.
            let words_ok = split64(i, w64) && (0..2).all(|k| {
                let m = |c: u32| matches!(c, 128 | 193) || c < 104 && a.get(c + k).is_some();
                let srcs = if i.enc == Enc::Sop1 { vec![ssrc0(i)] } else { vec![ssrc0(i), ssrc1(i)] };
                srcs.iter().all(|&c| m(c)) || srcs.iter().all(|&c| !(c < 104 && a.get(c + k).is_some()))
            });
            let width_ok = i.enc == Enc::Sopc || wide(i) == w64 || ssrc0(i) == SCC || words_ok;
            let masky = width_ok && matches!(base, "and" | "or" | "xor" | "andn2" | "orn2" | "andn1" | "orn1" | "nand" | "nor" | "xnor" | "mov" | "not" | "cselect" | "cmov" | "wqm" | "quadmask")
                || n.contains("saveexec")
                || n.contains("wrexec")
                || i.enc == Enc::Sopc && (n.starts_with("s_cmp_lg_") || n.starts_with("s_cmp_eq_")) && (ssrc0(i) == 128 || ssrc1(i) == 128)
                || n.starts_with("s_bitcmp");
            if !masky {
                let srcs = if i.enc == Enc::Sop1 { vec![ssrc0(i)] } else { vec![ssrc0(i), ssrc1(i)] };
                for c in srcs {
                    // A register last set to a constant (`s_mov_b64 s, 0`, nearest writer in
                    // program order) is the same value whatever the grouping: data, which the
                    // check then proves (a wrong guess fails it, never lifts wrong).
                    let constant = c < 104 && const_set(code, *k, c);
                    if c < 128 && c != 125 && mask(c) && !a.mixed.contains(&c) && !constant {
                        mask_data.insert((*k, c));
                    }
                }
            }
        }
        if i.enc == Enc::Sopc && (n.starts_with("s_cmp_lg_") || n.starts_with("s_cmp_eq_")) && (ssrc1(i) == 128 && mask(ssrc0(i)) || ssrc0(i) == 128 && mask(ssrc1(i))) {
            lane_scc.insert(*k);
        }
        if i.enc == Enc::Sop1 && ssrc0(i) == SCC && a.scc.is_some() {
            lane_scc.insert(*k);
        } else if a.scc.is_some() && reads_scc(i) && branch(i).is_none() {
            wave_scc.insert(*k);
        }
    }
    // Each wave_scc read's scc comes from the nearest scc writers back along every path.
    let mut preds: Vec<Vec<usize>> = vec![Vec::new(); code.len()];
    for (k, i) in code.iter().enumerate() {
        if let Some(t) = i.branch_target().and_then(|t| index.get(&t)) {
            preds[*t].push(k);
        }
        let falls = !ends(i) && !computed_jump(i) && branch(i).is_none_or(|b| b.1);
        if falls && code.get(k + 1).is_some_and(|n| n.off == i.off + i.len()) {
            preds[k + 1].push(k);
        }
    }
    let mut wave_any_at = std::collections::BTreeSet::new();
    for &c in &wave_scc {
        let mut seen = std::collections::HashSet::new();
        let mut work = preds[c].clone();
        while let Some(k) = work.pop() {
            if !seen.insert(k) {
                continue;
            }
            if may_write(&code[k]).contains(&SCC) {
                wave_any_at.insert(k);
            } else {
                work.extend(preds[k].iter().copied());
            }
        }
    }
    // Each wave test's register comes from the nearest writers back from the test.
    let mut wave_votes = std::collections::BTreeSet::new();
    // One search per (test, register), however many copies of the test the graph holds.
    let tests: std::collections::BTreeSet<(usize, u32)> = nodes.iter().filter_map(|node| match &node.exit {
        Exit::Wave { cond, .. } => Some((cond.at, cond.reg)),
        _ => None,
    }).collect();
    for &(at, reg) in &tests {
        let cond = Cond { reg, at };
        let mut seen = std::collections::HashSet::new();
        let mut work = vec![cond.at];
        while let Some(k) = work.pop() {
            if !seen.insert(k) {
                continue;
            }
            if may_write(&code[k]).contains(&cond.reg) {
                wave_votes.insert((k, cond.reg));
            } else {
                work.extend(preds[k].iter().copied());
            }
        }
    }
    if prof {
        eprintln!(
            "BUILD liveness+fixpoint {t_fix:.2} s ({rounds} visits, {} states, {} skip searches), steps {:.2} s, nodes {:.2} s, sets {:.2} s",
            state.len(),
            skips.borrow().len(),
            t_steps - t_fix,
            t_nodes - t_steps,
            t0.elapsed().as_secs_f64() - t_nodes
        );
    }
    Ok(Graph { nodes, lane_scc, wave_scc, wave_any_at, wave_votes, mask_data, skip_searches_cut: CUT.with(|c| c.replace(0)) })
}

enum IExit {
    End,
    Goto(usize, Abs),
    Lane(Cond, (usize, Abs), (usize, Abs)),
    Uniform(usize, (usize, Abs), (usize, Abs)),
    Wave(Cond, (usize, Abs), (usize, Abs)),
    Done(IExit2),
}
enum IExit2 {
    End,
    Goto(usize),
    Lane(Cond, usize, usize),
    Uniform(usize, usize, usize),
    Wave(Cond, usize, usize),
}

/// Apply a non-branch instruction to what the thread knows. Returns Some(cond) when the
/// thread's activity after it is not known (a split: the unknown, if it is one).
fn transfer(a: &mut Abs, i: &Inst, k: usize, w64: bool) -> Result<Option<Option<B>>, Refuse> {
    let n = name(i);
    let kk = k as u32;
    let src = |a: &Abs, c: u32| -> Option<B> {
        match c {
            128 => Some(B::Zero),
            193 => Some(B::One),
            // scc after a mask test is the thread's bit of that result.
            SCC => a.scc,
            _ => a.get(c),
        }
    };
    if vector(i) {
        if let Some(d) = vmask_dst(i) {
            if d == EXEC {
                if a.act == Act::Off {
                    return Ok(None);
                }
                a.renew(kk);
                return Ok(Some(Some(B::Var(kk, false))));
            }
            a.renew(kk);
            let v = if a.act != Act::Off { B::Var(kk, false) } else { B::Zero };
            a.bits.insert(mask_key(d), v);
            a.scc = a.scc.filter(|_| true);
        }
        let _ = vmask_src(i);
        if let Some(d) = super::sim::vscalar_dst(i) {
            a.bits.remove(&d);
        }
        return Ok(None);
    }
    let wr_data = |a: &mut Abs, d: u32, count: u32| {
        for r in d..d + count {
            a.bits.remove(&r);
            if r % 2 == 1 {
                a.bits.remove(&(r - 1));
            }
        }
    };
    match i.enc {
        Enc::Smem => {
            let count = if n.contains("x16") { 16 } else if n.contains("x8") { 8 } else if n.contains("x4") { 4 } else if n.contains("x2") || n.contains("memtime") || n.contains("memrealtime") { 2 } else if n.contains("load") { 1 } else { 0 };
            wr_data(a, i.f(12, 6), count);
            Ok(None)
        }
        Enc::Sopc => {
            // Whole-mask compares against 0 are lane tests; others are data.
            let (s0, s1) = (ssrc0(i), ssrc1(i));
            a.scc = None;
            if n.starts_with("s_cmp_lg_") || n.starts_with("s_cmp_eq_") {
                let m = if s1 == 128 { src(a, s0) } else if s0 == 128 { src(a, s1) } else { None };
                if let Some(b) = m {
                    a.scc = Some(if n.contains("_lg_") { b } else { b.not() });
                }
            }
            Ok(None)
        }
        Enc::Sopk => {
            let d = i.f(22, 16);
            if !n.starts_with("s_cmpk") && n != "s_setreg_b32" && n != "s_setreg_imm32_b32" && !n.starts_with("s_waitcnt") {
                if d == EXEC || d == EXEC + 1 {
                    // A constant lane mask (s_movk_i32 exec, ..): the thread's bit is its lane's.
                    a.renew(kk);
                    if n != "s_cmovk_i32" {
                        a.scc = None;
                    }
                    return Ok(set_exec(a, B::Var(kk, false)));
                }
                wr_data(a, d, 1);
            }
            if n.starts_with("s_cmpk") || n == "s_addk_i32" {
                a.scc = None;
            }
            Ok(None)
        }
        Enc::Sop1 | Enc::Sop2 => {
            let d = sdst(i).unwrap();
            let wide = wide(i);
            if (d == EXEC || d == EXEC + 1 || n.contains("exec")) && wide != w64 {
                if w64 && !n.contains("exec") {
                    // Wave64, one half of exec written by a 32-bit op (`s_mov_b32 exec_lo, ..`):
                    // the threads of that half take its bits, the others keep theirs; the
                    // thread's bit depends on its lane.
                    a.renew(kk);
                    if i.enc == Enc::Sop2 || base_of(n) == "not" {
                        a.scc = None;
                    }
                    return Ok(set_exec(a, B::Var(kk, false)));
                }
                return Err(("an exec write of the other wave width", i.off));
            }
            let base = n.trim_start_matches("s_").rsplit_once('_').map(|x| x.0).unwrap_or("");
            let (b0, b1) = (src(a, ssrc0(i)), src(a, ssrc1(i)));
            let is_mask_op = wide == w64 || ssrc0(i) == SCC;
            if quad_helpers(i) {
                if ssrc0(i) == EXEC {
                    let old = a.get(EXEC).unwrap();
                    a.scc = Some(old);
                    return Ok(None);
                }
                // `s_wqm exec, s`: the thread is on where s has its bit (helpers aside).
                let new = b0.unwrap_or(B::Var(kk, false));
                a.renew(kk);
                let new = if new == B::Top { B::Var(kk, false) } else { new };
                a.scc = Some(new);
                return Ok(set_exec(a, new));
            }
            if whole_wave(i) {
                let old = a.get(EXEC).unwrap();
                a.renew(kk);
                a.bits.insert(d, old);
                a.scc = Some(old);
                return Ok(None);
            }
            if n.contains("saveexec") || n.contains("wrexec") {
                let op = base.trim_end_matches("_saveexec").trim_end_matches("_wrexec");
                let s0 = b0.unwrap_or(B::Top);
                let ex = a.get(EXEC).unwrap();
                let new = match op {
                    "andn2" if n.contains("wrexec") => op2("andn2", s0, ex),
                    "andn1" if n.contains("wrexec") => op2("andn1", s0, ex),
                    _ => op2(op, s0, ex),
                }
                .unwrap_or(B::Var(kk, false));
                let old = ex;
                a.renew(kk);
                let new = if new == B::Top { B::Var(kk, false) } else { new };
                a.bits.insert(d, if n.contains("saveexec") { old } else { new });
                a.scc = Some(new);
                return Ok(set_exec(a, new));
            }
            if split64(i, w64) {
                // Wave32, a 64-bit move or bitwise op: two independent words; a word whose
                // sources are masks (or constants) is that mask op, one of data stays data.
                let word = |a: &Abs, c: u32, k: u32| -> Option<B> {
                    match c {
                        128 => Some(B::Zero),
                        193 => Some(B::One),
                        c if c < 104 => a.get(c + k),
                        _ => None,
                    }
                };
                a.renew(kk);
                for k in 0..2 {
                    let (x, y) = (word(a, ssrc0(i), k), word(a, ssrc1(i), k));
                    let data = |c: u32| word(a, c, k).is_none();
                    let r = match base {
                        "mov" => x,
                        "not" => x.map(B::not),
                        _ if data(ssrc0(i)) || data(ssrc1(i)) => None,
                        _ => op2(base, x.unwrap_or(B::Top), y.unwrap_or(B::Top)).or(Some(B::Var(kk, false))),
                    };
                    match r {
                        Some(r) => {
                            a.bits.insert(d + k, if r == B::Top { B::Var(kk, false) } else { r });
                        }
                        None => wr_data(a, d + k, 1),
                    }
                }
                // scc (when written) is whether the whole 64 bits are nonzero: data.
                if base != "mov" {
                    a.scc = None;
                }
                return Ok(None);
            }
            let result: Option<B> = if !is_mask_op {
                None
            } else if base == "mov" {
                b0
            } else if base == "not" {
                b0.map(B::not)
            } else if base == "cselect" {
                // A mask from a wave-uniform choice: unknown to the thread (a Var of k).
                match (b0, b1) {
                    (Some(x), Some(y)) if x == y => Some(x),
                    _ => Some(B::Var(kk, false)),
                }
            } else if i.enc == Enc::Sop2 {
                match (b0, b1) {
                    (Some(x), Some(y)) => Some(op2(base, x, y).unwrap_or(B::Var(kk, false))),
                    // A mask combined bitwise with wave-uniform data is a mask: the thread's bit
                    // is its lane's bit of the data, which it holds.
                    (Some(_), None) | (None, Some(_)) if matches!(base, "and" | "or" | "xor" | "andn2" | "orn2" | "nand" | "nor" | "xnor") => {
                        Some(op2(base, b0.unwrap_or(B::Top), b1.unwrap_or(B::Top)).unwrap_or(B::Var(kk, false)))
                    }
                    _ => None,
                }
            } else {
                None
            };
            if d == EXEC || d == EXEC + 1 {
                // Exec from data (a lane-count mask, a loaded mask): the thread's bit is unknown.
                let new = result.unwrap_or(B::Var(kk, false));
                a.renew(kk);
                let new = if new == B::Top { B::Var(kk, false) } else { new };
                if i.enc == Enc::Sop2 || base == "not" {
                    a.scc = Some(new);
                }
                return Ok(set_exec(a, new));
            }
            match result {
                Some(r) => {
                    a.renew(kk);
                    let r = if r == B::Top { B::Var(kk, false) } else { r };
                    a.bits.insert(d, r);
                    if i.enc == Enc::Sop2 && base != "cselect" || base == "not" {
                        a.scc = Some(r);
                    }
                }
                None => {
                    wr_data(a, d, if dst_wide(i) { 2 } else { 1 });
                    // Only what writes scc (the guide: SOP2 but S_CSELECT, S_BFM, S_PACK, S_MUL_I32,
                    // S_MUL_HI; SOP1 S_NOT, S_WQM, S_BCNT, S_QUADMASK, S_ABS) clears it.
                    let sop2_keeps = matches!(base, "cselect" | "bfm" | "mul" | "mul_hi") || base.starts_with("pack");
                    let sop1_sets = matches!(base, "not" | "wqm" | "bcnt0_i32" | "bcnt1_i32" | "quadmask" | "abs");
                    if i.enc == Enc::Sop2 && !sop2_keeps || i.enc == Enc::Sop1 && sop1_sets {
                        a.scc = None;
                    }
                }
            }
            Ok(None)
        }
        _ => Ok(None),
    }
}

/// Whether the nearest instruction before k (in program order) that writes s`r` moves a constant
/// into it (an inline constant or literal; S_MOV or S_MOVK).
fn const_set(code: &[Inst], k: usize, r: u32) -> bool {
    (0..k).rev().find(|&j| may_write(&code[j]).contains(&r)).is_some_and(|j| {
        let i = &code[j];
        let n = name(i);
        n == "s_movk_i32" || (n == "s_mov_b32" || n == "s_mov_b64") && matches!(ssrc0(i), 128..=208 | 240..=248 | 255)
    })
}

/// A 64-bit move or bitwise op in a wave32 program on a register pair (not exec): two
/// independent 32-bit words, each a mask or data.
pub(crate) fn split64(i: &Inst, w64: bool) -> bool {
    if w64 || !wide(i) || !matches!(i.enc, Enc::Sop1 | Enc::Sop2) || writes_exec(i) || sdst(i).is_none_or(|d| d >= 104) {
        return false;
    }
    let n = name(i);
    let base = n.trim_start_matches("s_").rsplit_once('_').map(|x| x.0).unwrap_or("");
    if i.enc == Enc::Sop1 {
        return matches!(base, "mov" | "not");
    }
    matches!(base, "and" | "or" | "xor" | "andn2" | "orn2" | "nand" | "nor" | "xnor")
}

/// Exec takes the value `new`: known activity, or a split.
fn set_exec(a: &mut Abs, new: B) -> Option<Option<B>> {
    match a.resolve(new) {
        B::One => {
            a.act = Act::On;
            None
        }
        B::Zero => {
            a.act = Act::Off;
            None
        }
        b => Some(Some(b)),
    }
}

/// Scalar registers live on entry to each instruction (read on some path before a write).
fn liveness(code: &[Inst], index: &HashMap<u32, usize>) -> Vec<std::collections::BTreeSet<u32>> {
    use std::collections::BTreeSet;
    let succ: Vec<Vec<usize>> = (0..code.len())
        .map(|k| {
            let i = &code[k];
            let mut s = Vec::new();
            if let Some(t) = i.branch_target() {
                s.extend(index.get(&t).copied());
            }
            let falls = !ends(i) && !computed_jump(i) && branch(i).is_none_or(|b| b.1);
            if falls && code.get(k + 1).is_some_and(|n| n.off == i.off + i.len()) {
                s.push(k + 1);
            }
            s
        })
        .collect();
    let writes = |i: &Inst| -> Vec<u32> {
        let mut w = Vec::new();
        if let Some(d) = sdst(i).filter(|_| !name(i).starts_with("s_cmpk")) {
            w.push(d);
            if dst_wide(i) {
                w.push(d + 1);
            }
        }
        if let Some(d) = vmask_dst(i).filter(|&d| d != EXEC) {
            w.push(d);
        }
        w
    };
    let mut live = vec![BTreeSet::new(); code.len()];
    let mut changed = true;
    while changed {
        changed = false;
        for k in (0..code.len()).rev() {
            let mut out: BTreeSet<u32> = BTreeSet::new();
            for &s in &succ[k] {
                out.extend(live[s].iter().copied());
            }
            for w in writes(&code[k]) {
                out.remove(&w);
            }
            if writes_scc(&code[k]) {
                out.remove(&SCC);
            }
            out.extend(sreads(&code[k]));
            if reads_scc(&code[k]) {
                out.insert(SCC);
            }
            if out != live[k] {
                live[k] = out;
                changed = true;
            }
        }
    }
    live
}

/// One form for states that behave alike: decided unknowns become 0/1, registers and scc no
/// later instruction reads are dropped, and an unknown held in one place only (nothing to be
/// correlated with) becomes a plain unknown. Precision here only changes how many states
/// there are: a split the thread can never take is a path no thread runs.
fn normalise(a: &mut Abs, live: Option<&std::collections::BTreeSet<u32>>) {
    let facts = std::mem::take(&mut a.facts);
    let res = |b: B| match b {
        B::Var(v, n) => match facts.get(&v) {
            Some(&x) => if x != n { B::One } else { B::Zero },
            None => b,
        },
        _ => b,
    };
    for b in a.bits.values_mut() {
        *b = res(*b);
    }
    a.scc = a.scc.map(res);
    if let Some(l) = live {
        a.bits.retain(|r, _| l.contains(r) || l.contains(&(r + 1)));
        let bits = &a.bits;
        a.mixed.retain(|r| bits.contains_key(r));
        if !l.contains(&SCC) {
            a.scc = None;
        }
    }
    let mut count: HashMap<u32, usize> = HashMap::new();
    for b in a.bits.values().chain(a.scc.iter()) {
        if let B::Var(v, _) = b {
            *count.entry(*v).or_default() += 1;
        }
    }
    let lone = |b: &mut B| {
        if let B::Var(v, _) = *b {
            if count[&v] == 1 {
                *b = B::Top;
            }
        }
    };
    a.bits.values_mut().for_each(lone);
    if let Some(b) = a.scc.as_mut() {
        lone(b);
    }
}

pub(super) fn reads_scc(i: &Inst) -> bool {
    let n = name(i);
    matches!(i.enc, Enc::Sop1 | Enc::Sop2 | Enc::Sopc) && (ssrc0(i) == SCC || i.enc != Enc::Sop1 && ssrc1(i) == SCC) || matches!(branch(i), Some((SCC0 | SCC1, _))) || n.starts_with("s_cselect") || n.starts_with("s_cmov") || n.starts_with("s_addc") || n.starts_with("s_subb") || n == "s_cmovk_i32"
}

/// Writes scc for certain (an under-estimate is safe).
pub(super) fn writes_scc(i: &Inst) -> bool {
    let n = name(i);
    i.enc == Enc::Sopc || n.starts_with("s_cmpk") || n.contains("saveexec") || n.contains("wrexec") || i.enc == Enc::Sop2 && !n.starts_with("s_cselect") && !n.starts_with("s_bfm") && !n.starts_with("s_pack") && !n.starts_with("s_mul_")
}

fn base_of(n: &str) -> &str {
    n.trim_start_matches("s_").rsplit_once('_').map(|x| x.0).unwrap_or("")
}

/// What two paths into one instruction both know.
fn join(a: &Abs, b: &Abs) -> Abs {
    let mut bits = BTreeMap::new();
    let mut mixed: std::collections::BTreeSet<u32> = a.mixed.union(&b.mixed).copied().collect();
    for (&r, &x) in a.bits.iter().chain(b.bits.iter()) {
        let y = match (a.bits.get(&r), b.bits.get(&r)) {
            (Some(p), Some(q)) if p == q => *p,
            (Some(_), Some(_)) => B::Top,
            _ => {
                mixed.insert(r);
                B::Top
            }
        };
        let _ = x;
        bits.insert(r, y);
    }
    let scc = match (a.scc, b.scc) {
        (None, None) => None,
        (Some(p), Some(q)) if p == q => Some(p),
        _ => Some(B::Top),
    };
    let facts = a.facts.iter().filter(|(v, x)| b.facts.get(v) == Some(x)).map(|(v, x)| (*v, *x)).collect();
    mixed.retain(|r| bits.contains_key(r));
    Abs { act: a.act, bits, scc, facts, mixed }
}

/// Does a thread that is inactive at `start` (state `a`) stay inactive on every path until it
/// reaches `goal`? Then skipping straight to `goal` is what it would have lived through.
fn inactive_until(code: &[Inst], index: &HashMap<u32, usize>, start: usize, goal: usize, a: &Abs, w64: bool, live: &[std::collections::BTreeSet<u32>]) -> bool {
    let mut seen = std::collections::HashSet::new();
    // What the skipped path writes (scalar registers, scc, the thread's mask bits) must not be
    // read after the goal: the thread would not have it.
    let mut written = std::collections::BTreeSet::new();
    let mut work = vec![(start, a.clone())];
    let mut steps = 0;
    while let Some((k, mut st)) = work.pop() {
        if k == goal {
            continue;
        }
        steps += 1;
        if steps > 4000 {
            CUT.with(|c| c.set(c.get() + 1));
            return false;
        }
        if st.act != Act::Off {
            return false;
        }
        if !seen.insert(k) {
            continue;
        }
        let Some(i) = code.get(k) else { return false };
        if ends(i) || computed_jump(i) {
            return false;
        }
        let fall = code.get(k + 1).filter(|n| n.off == i.off + i.len()).map(|_| k + 1);
        if let Some((_, cond)) = branch(i) {
            let t = i.branch_target().and_then(|t| index.get(&t).copied());
            work.extend(t.map(|t| (t, st.clone())));
            if cond {
                work.extend(fall.map(|f| (f, st.clone())));
            }
            continue;
        }
        written.extend(may_write(i));
        match transfer(&mut st, i, k, w64) {
            Ok(None) if st.act == Act::Off => work.extend(fall.map(|f| (f, st))),
            _ => return false,
        }
    }
    let l = &live[goal];
    written.iter().all(|r| *r == EXEC || *r == EXEC + 1 || !l.contains(r))
}

/// Registers an instruction may write (scalar destinations, SMEM data, readlane, the lane
/// masks vector compares write, scc).
fn may_write(i: &Inst) -> Vec<u32> {
    let mut w = Vec::new();
    let n = name(i);
    if i.enc == Enc::Smem {
        let count = if n.contains("x16") { 16 } else if n.contains("x8") { 8 } else if n.contains("x4") { 4 } else if n.contains("x2") || n.contains("memtime") || n.contains("memrealtime") { 2 } else if n.contains("load") { 1 } else { 0 };
        let d = i.f(12, 6);
        w.extend(d..d + count);
    }
    if let Some(d) = sdst(i).filter(|_| !n.starts_with("s_cmpk")) {
        w.push(d);
        if dst_wide(i) {
            w.push(d + 1);
        }
    }
    if let Some(d) = vmask_dst(i) {
        w.extend([d, d + 1]);
    }
    if let Some(d) = super::sim::vscalar_dst(i) {
        w.push(d);
    }
    // Saveexec and wrexec write exec besides their destination.
    if writes_exec(i) {
        w.extend([EXEC, EXEC + 1]);
    }
    if matches!(i.enc, Enc::Sop1 | Enc::Sop2 | Enc::Sopc | Enc::Sopk) {
        w.push(SCC);
    }
    w
}
