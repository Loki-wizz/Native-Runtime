//! The comparison: each lane run on its own through the per-thread form must record what it
//! recorded in the console's wave.

use super::ops::*;
use super::sim::{self, bit, lane_bit, mix, set_bit, vector, vmask_dst, vmask_src, Ending, Regs, Trace};
use super::thread::{Act, Exit, Graph};
use crate::isa::{Enc, Inst};
use std::collections::HashMap;

/// One thread's private state.
pub struct Thread {
    pub l: u32,
    /// Wave64: vcc and exec are register pairs (wave32 looks at the low register only).
    pub w64: bool,
    pub r: Regs,
    /// Runs of each instruction so far, by instruction index (sized on first use).
    pub runs: Vec<u32>,
    pub trace: Trace,
    /// The thread's bit of the last mask result an instruction tested (scc of a mask op).
    pub scc_bit: bool,
    /// Whether any thread present had its scc bit set where it was last made (the wave's
    /// answer, taken there).
    pub scc_any: bool,
    /// The wave's last vote on a register (see `Structured::wave_votes`).
    pub votes: HashMap<u32, bool>,
    pub steps: usize,
    /// Every instruction run, with whether the thread was active (STRUCTURE_PATH only).
    pub path: Vec<(u32, bool)>,
}

impl Thread {
    pub fn new(l: u32, seed: u64, w64: bool) -> Thread {
        let mut r = Regs::new(seed);
        // Masks hold only this thread's bit.
        r.v[EXEC as usize] = 0;
        r.v[EXEC as usize + 1] = 0;
        set_bit(&mut r, EXEC, l, true);
        Thread { l, w64, r, runs: Vec::new(), trace: Trace::new(), scc_bit: false, scc_any: false, votes: HashMap::new(), steps: 0, path: Vec::new() }
    }

    pub fn act(&self) -> bool {
        bit(&self.r, EXEC, self.l)
    }

    /// Run instruction k (`active` as the per-thread form says) on this thread.
    pub fn run(&mut self, code: &[Inst], k: usize, active: Act, seed: u64, lane_scc: bool) {
        let i = &code[k];
        let l = self.l;
        let active = match active {
            Act::On => true,
            Act::Off => false,
            Act::Run => self.act(),
        };
        if sim::paths() {
            self.path.push((k as u32, active));
        }
        if let Some((tl, reg)) = sim::trace_at() {
            if tl == l {
                eprintln!("T {:x} {:x} {}", i.off, if reg < 128 { self.r.v[reg as usize] as u64 } else { self.r.scc as u64 }, self.act() as u8);
            }
        }
        debug_assert_eq!(active, self.act());
        if let Some(last) = super::opaque_at(k) {
            // An opaque region, as one instruction: one record where it starts, and every
            // register it may write (exec aside: the same at its exit) becomes data of its own.
            if active {
                self.trace.push((k as u32, 2));
            }
            for j in k..=last {
                for r in super::regs::regs(&code[j]).1 {
                    if r < 128 && r != EXEC && r != EXEC + 1 {
                        self.r.v[r as usize] = mix(seed, j as u64 | (r as u64) << 32 | 7 << 48) as u32;
                        self.r.known[r as usize] = false;
                    } else if r == SCC {
                        self.r.scc = mix(seed, j as u64 | 7 << 48) & 1 == 1;
                        self.r.scc_known = false;
                    }
                }
            }
            return;
        }
        if vector(i) {
            if self.runs.len() < code.len() {
                self.runs.resize(code.len(), 0);
            }
            let read = vmask_src(i).map_or(2, |s| bit(&self.r, s, l) as u8);
            if let Some(d) = vmask_dst(i) {
                let b = if active {
                    let n = &mut self.runs[k];
                    *n += 1;
                    sim::uniform_bit(&self.r, i, k, seed, *n).unwrap_or_else(|| lane_bit(seed, k, l, *n))
                } else {
                    false
                };
                if d == EXEC {
                    if active {
                        set_bit(&mut self.r, EXEC, l, b);
                    }
                } else {
                    set_bit(&mut self.r, d, l, b);
                }
                if active {
                    self.trace.push((k as u32, read));
                }
            } else if active {
                self.runs[k] += 1;
                self.trace.push((k as u32, read));
            }
            // v_readlane / v_readfirstlane write a scalar register whatever exec is.
            {
                if let Some(d) = sim::vscalar_dst(i) {
                    self.r.v[d as usize] = mix(seed, k as u64 | 2 << 40) as u32;
                    self.r.known[d as usize] = false;
                }
            }
            return;
        }
        if quad_helpers(i) {
            // Per thread whole-quad mode changes nothing (helpers are the hardware's); from
            // another mask (`s_wqm exec, s12`) the thread is on where that mask has its bit.
            let s = ssrc0(i);
            if s != EXEC && s < 128 {
                let b = bit(&self.r, s, l);
                set_bit(&mut self.r, EXEC, l, b);
            }
            self.scc_bit = self.act();
            return;
        }
        if whole_wave(i) {
            // Per thread a whole-wave section changes nothing: save = act, act stays.
            let d = sdst(i).unwrap();
            let b = self.act();
            // A 32-bit form writes one register.
            for r in if dst_wide(i) { vec![d, d + 1] } else { vec![d] } {
                if (r as usize) < 128 {
                    self.r.v[r as usize] = 0;
                    self.r.known[r as usize] = true;
                }
            }
            set_bit(&mut self.r, d, l, b);
            self.scc_bit = b;
            return;
        }
        let done = sim::scalar(&mut self.r, i, k, seed);
        // A copy of a mask test's scc holds the thread's bit, in its lane's place.
        if lane_scc && i.enc == Enc::Sop1 {
            let d = sdst(i).unwrap() as usize;
            for r in if dst_wide(i) { vec![d, d + 1] } else { vec![d] } {
                if r < 128 {
                    self.r.v[r] = 0;
                }
            }
            if self.w64 && !dst_wide(i) {
                // One 32-bit register in wave64: the bit in that register (lane mod 32).
                if d < 128 {
                    self.r.v[d] = (self.scc_bit as u32) << (l % 32);
                    self.r.known[d] = true;
                }
            } else {
                set_bit(&mut self.r, d as u32, l, self.scc_bit);
            }
        }
        if done.scc_from_mask {
            let n = name(i);
            let reg = if n.contains("saveexec") || n.contains("wrexec") { EXEC } else { sdst(i).unwrap_or(EXEC) };
            self.scc_bit = bit(&self.r, reg, l);
        } else if lane_scc && i.enc == Enc::Sopc {
            let (s0, s1) = (ssrc0(i), ssrc1(i));
            let m = if s1 == 128 { Some(s0) } else if s0 == 128 { Some(s1) } else { None };
            if let Some(m) = m.filter(|&m| m < 128) {
                let b = if self.w64 && !name(i).ends_with("64") { self.r.v[m as usize] >> (l % 32) & 1 == 1 } else { bit(&self.r, m, l) };
                self.scc_bit = if name(i).contains("_lg_") { b } else { !b };
            }
        }
    }

    /// Does the branch at k jump, for this thread (a wave-uniform branch on data)?
    pub fn uniform(&self, i: &Inst) -> bool {
        match branch(i).unwrap().0 {
            SCC0 => !self.r.scc,
            SCC1 => self.r.scc,
            VCCZ => self.r.v[VCC as usize] == 0 && (!self.w64 || self.r.v[VCC as usize + 1] == 0),
            VCCNZ => self.r.v[VCC as usize] != 0 || (self.w64 && self.r.v[VCC as usize + 1] != 0),
            _ => true,
        }
    }

    pub fn lane(&self, reg: u32) -> bool {
        if reg == SCC { self.scc_bit } else { bit(&self.r, reg, self.l) }
    }
}

/// Run one lane through the thread graph.
pub fn run_graph(g: &Graph, code: &[Inst], l: u32, seed: u64, cap: usize) -> (Trace, Ending) {
    let mut t = Thread::new(l, seed, true);
    let mut n = 0usize;
    loop {
        let node = &g.nodes[n];
        for &(k, active) in &node.insts {
            t.run(code, k, active, seed, g.lane_scc.contains(&k));
            t.steps += 1;
        }
        if t.steps > cap {
            return (t.trace, Ending::Capped);
        }
        n = match &node.exit {
            Exit::End => return (t.trace, Ending::Ended),
            Exit::Goto(x) => *x,
            Exit::Lane { cond, on, off } => if t.lane(cond.reg) { *on } else { *off },
            Exit::Uniform { branch, taken, not } => if t.uniform(&code[*branch]) { *taken } else { *not },
            Exit::Wave { .. } => return (t.trace, Ending::Wave),
        };
    }
}

/// The verdict over several seeds: Ok(runs compared) or the first lane that differs.
/// The verdict over several seeds: Ok((seeds compared, seeds whose wave run hit the step cap))
/// or the first lane that differs.
pub fn compare(code: &[Inst], lanes: u32, seeds: u32, mut per_lane: impl FnMut(u32, u64, usize) -> (Trace, Ending)) -> Result<(u32, u32), String> {
    let cap = 60_000;
    let mut compared = 0;
    let mut capped = 0;
    for s in 0..seeds {
        let seed = mix(0x5eed, s as u64);
        let (wave, end) = sim::wave(code, lanes, seed, cap);
        if end == Ending::Capped {
            capped += 1;
            continue;
        }
        for l in 0..lanes {
            let (t, e) = per_lane(l, seed, cap * 4);
            if e == Ending::Capped {
                if sim::paths() {
                    let tp = THREAD_PATHS.with(|p| p.borrow().get(l as usize).cloned().unwrap_or_default());
                    let tail: Vec<String> = tp[tp.len().saturating_sub(60)..].iter().map(|&(k, a)| format!("{:x}{}", code[k as usize].off, if a { "" } else { "-" })).collect();
                    eprintln!("thread tail: {}", tail.join(" "));
                    let wp: Vec<String> = sim::WAVE_PATH.with(|p| p.borrow().iter().rev().take(30).rev().map(|&(k, _)| format!("{:x}", code[k as usize].off)).collect());
                    eprintln!("wave tail: {}", wp.join(" "));
                    THREAD_PATHS.with(|p| {
                        for (m, tp) in p.borrow().iter().enumerate() {
                            let tail: Vec<String> = tp[tp.len().saturating_sub(24)..].iter().map(|&(k, a)| format!("{:x}{}", code[k as usize].off, if a { "" } else { "-" })).collect();
                            eprintln!("lane {m} ({}): {}", tp.len(), tail.join(" "));
                        }
                    });
                }
                return Err(format!("seed {s} lane {l}: the per-thread form ran on after the wave ended"));
            }
            if t != wave[l as usize] {
                let at = t.iter().zip(&wave[l as usize]).position(|(a, b)| a != b).unwrap_or(t.len().min(wave[l as usize].len()));
                let show = |x: &Trace| x.get(at).map(|&(k, b)| format!("{:#x}{}", code[k as usize].off, if b == 2 { String::new() } else { format!(" bit {b}") })).unwrap_or("end".into());
                if sim::paths() {
                    show_paths(code, l, at);
                }
                return Err(format!("seed {s} lane {l}: record {at} is {} per thread, {} in the wave", show(&t), show(&wave[l as usize])));
            }
        }
        compared += 1;
    }
    Ok((compared, capped))
}

/// STRUCTURE_VOTE=k: print each vote taken after instruction k (debug).
fn vote_watch() -> Option<usize> {
    static P: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    *P.get_or_init(|| std::env::var("STRUCTURE_VOTE").ok()?.parse().ok())
}

/// How a lane leaves a list of nodes.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Out {
    Next,
    Break(u32),
    Continue(u32),
    Ended,
}

struct Simt<'a> {
    code: &'a [Inst],
    lane_scc: &'a std::collections::BTreeSet<usize>,
    wave_scc: &'a std::collections::BTreeSet<usize>,
    wave_any_at: &'a std::collections::BTreeSet<usize>,
    wave_votes: &'a std::collections::BTreeSet<(usize, u32)>,
    mask_data: &'a std::collections::BTreeSet<(usize, u32)>,
    seed: u64,
    t: Vec<Thread>,
    steps: usize,
    cap: usize,
    /// Every wave test answered "some thread has its bit" (the PC never skips; see `NEVER_SKIP`).
    never_skip: bool,
}

thread_local! {
    /// Filled while a tree runs as the console's whole wave (`recheck`, group = lanes).
    static QUAD_SPLIT: std::cell::RefCell<Option<std::collections::BTreeSet<usize>>> = const { std::cell::RefCell::new(None) };
}

/// An instruction that reads the other pixels of its 2x2 quad: s_wqm of exec (whole quad
/// mode: a thread stays on for its quad), a quad_perm DPP move, a sample with implicit
/// derivatives.
pub fn quad_read(i: &Inst) -> bool {
    let n = name(i);
    match i.enc {
        Enc::Sop1 => n.starts_with("s_wqm") && sdst(i) == Some(EXEC),
        Enc::Mimg => n.starts_with("image_sample") && !n.contains("_l") && !n.contains("_d"),
        _ => i.ext == crate::isa::Ext::Dpp16 && i.f(48, 40) <= 0xff,
    }
}

/// `run_tree_in`'s group for the never-skip check: no PC wave is asked anything, every wave
/// test takes its "some thread has its bit" side.
pub const NEVER_SKIP: u32 = 0;

impl Simt<'_> {
    /// Run `nodes` for the lanes in `set`; each lane's way out.
    fn run(&mut self, nodes: &[super::tree::Node], set: &[usize]) -> Vec<(usize, Out)> {
        use super::tree::{Node, Test};
        let mut live: Vec<usize> = set.to_vec();
        let mut out = Vec::new();
        for node in nodes {
            if live.is_empty() || self.steps > self.cap {
                break;
            }
            let res: Vec<(usize, Out)> = match node {
                Node::Code(insts) => {
                    // One instruction across the lanes present, then the next.
                    for &(k, active) in insts {
                        if quad_read(&self.code[k]) && !live.iter().all(|&l| (l & !3..(l & !3) + 4).all(|p| live.contains(&p))) {
                            QUAD_SPLIT.with(|q| {
                                if let Some(q) = q.borrow_mut().as_mut() {
                                    q.insert(k);
                                }
                            });
                        }
                        // A mask read as data is the wave's mask: the bits of the threads here.
                        let srcs: Vec<usize> = self.mask_data.range((k, 0)..=(k, u32::MAX)).map(|x| x.1 as usize).collect();
                        if !srcs.is_empty() {
                            let i = &self.code[k];
                            // The whole mask (a register pair in wave64), from its first register.
                            let w64 = self.t.first().is_some_and(|t| t.w64);
                            let srcs: Vec<usize> = srcs.iter().map(|&c| if w64 { c & !1 } else { c }).collect();
                            let ms: Vec<u64> = srcs.iter().map(|&c| live.iter().filter(|&&l| self.t[l].lane(c as u32)).fold(0u64, |m, &l| m | 1 << self.t[l].l)).collect();
                            let d = sdst(i).map(|d| d as usize);
                            let dw = dst_wide(i);
                            for &l in &live {
                                let t = &mut self.t[l];
                                let regs: Vec<usize> = srcs.iter().flat_map(|&c| [c, c + 1]).filter(|&r| r < 128).collect();
                                let keep: Vec<(usize, u32, bool)> = regs.iter().map(|&r| (r, t.r.v[r], t.r.known[r])).collect();
                                for (&c, &m) in srcs.iter().zip(&ms) {
                                    t.r.v[c] = m as u32;
                                    t.r.known[c] = true;
                                    if c + 1 < 128 {
                                        t.r.v[c + 1] = (m >> 32) as u32;
                                        t.r.known[c + 1] = true;
                                    }
                                }
                                t.run(self.code, k, active, self.seed, false);
                                // Put the sources back, except where the instruction wrote.
                                for (r, v, kn) in keep {
                                    let written = d.is_some_and(|d| r == d || dw && r == d + 1);
                                    if !written {
                                        t.r.v[r] = v;
                                        t.r.known[r] = kn;
                                    }
                                }
                            }
                            continue;
                        }
                        if self.wave_scc.contains(&k) {
                            for &l in &live {
                                self.t[l].r.scc = self.t[l].scc_any;
                            }
                        }
                        let lane_scc = self.lane_scc.contains(&k);
                        for &l in &live {
                            self.t[l].run(self.code, k, active, self.seed, lane_scc);
                        }
                        if self.wave_any_at.contains(&k) {
                            let any = live.iter().any(|&l| self.t[l].scc_bit);
                            for &l in &live {
                                self.t[l].scc_any = any;
                            }
                        }
                        for &(_, reg) in self.wave_votes.range((k, 0)..=(k, u32::MAX)) {
                            let any = live.iter().any(|&l| self.t[l].lane(reg));
                            if vote_watch() == Some(k) {
                                eprintln!("VOTE {k} reg {reg}: live {live:?} bits {:?}", live.iter().map(|&l| self.t[l].lane(reg) as u8).collect::<Vec<_>>());
                            }
                            for &l in &live {
                                self.t[l].votes.insert(reg, any);
                            }
                        }
                    }
                    self.steps += insts.len();
                    live.iter().map(|&l| (l, Out::Next)).collect()
                }
                Node::If { test, then, els } => {
                    let any = match test {
                        // The vote taken where the register was made; at the entry, the threads here.
                        Test::Wave(_) if self.never_skip => true,
                        Test::Wave(c) => live.iter().any(|&l| self.t[l].votes.get(&c.reg).copied().unwrap_or_else(|| self.t[l].lane(c.reg))),
                        _ => false,
                    };
                    let (a, b): (Vec<usize>, Vec<usize>) = live.iter().partition(|&&l| match test {
                        Test::Lane(c) => self.t[l].lane(c.reg),
                        Test::Uniform(k) => self.t[l].uniform(&self.code[*k]),
                        Test::Wave(_) => any,
                    });
                    if !a.is_empty() && !b.is_empty() && matches!(test, Test::Uniform(_)) && std::env::var_os("STRUCTURE_SPLIT").is_some() {
                        if let Test::Uniform(k) = test {
                            eprintln!("SPLIT at {k} ({:#x}): {a:?} / {b:?}", self.code[*k].off);
                        }
                    }
                    let mut r = self.run(then, &a);
                    r.extend(self.run(els, &b));
                    r
                }
                Node::Block(body) => self
                    .run(body, &live)
                    .into_iter()
                    .map(|(l, o)| {
                        (l, match o {
                            Out::Break(0) => Out::Next,
                            Out::Break(n) => Out::Break(n - 1),
                            Out::Continue(n) => Out::Continue(n - 1),
                            o => o,
                        })
                    })
                    .collect(),
                Node::Loop(body) => {
                    let mut inside = live.clone();
                    let mut done = Vec::new();
                    while !inside.is_empty() && self.steps <= self.cap {
                        self.steps += 1;
                        let mut again = Vec::new();
                        for (l, o) in self.run(body, &inside) {
                            match o {
                                Out::Continue(0) => again.push(l),
                                Out::Continue(n) => done.push((l, Out::Continue(n - 1))),
                                Out::Break(n) => done.push((l, Out::Break(n - 1))),
                                o => done.push((l, o)),
                            }
                        }
                        again.sort();
                        inside = again;
                    }
                    done
                }
                Node::Break(n) => live.iter().map(|&l| (l, Out::Break(*n))).collect(),
                Node::Continue(n) => live.iter().map(|&l| (l, Out::Continue(*n))).collect(),
                Node::End => live.iter().map(|&l| (l, Out::Ended)).collect(),
            };
            live.clear();
            for (l, o) in res {
                if o == Out::Next {
                    live.push(l);
                } else {
                    out.push((l, o));
                }
            }
            live.sort();
        }
        out.extend(live.into_iter().map(|l| (l, Out::Next)));
        out
    }
}

/// Run every lane through the tree together (as threads of one wave on the PC).
pub fn run_tree(tree: &[super::tree::Node], g: &super::Structured, code: &[Inst], lanes: u32, seed: u64, cap: usize) -> Vec<(Trace, Ending)> {
    run_tree_in(tree, g, code, lanes, lanes, seed, cap)
}

/// The tree run as PC waves of `group` threads each (a 64-lane program as two 32-thread waves):
/// the threads of one PC wave vote and ballot among themselves only.
pub fn run_tree_in(tree: &[super::tree::Node], g: &super::Structured, code: &[Inst], lanes: u32, group: u32, seed: u64, cap: usize) -> Vec<(Trace, Ending)> {
    let mut s = Simt { code, lane_scc: &g.lane_scc, wave_scc: &g.wave_scc, wave_any_at: &g.wave_any_at, wave_votes: &g.wave_votes, mask_data: &g.mask_data, seed, t: (0..lanes).map(|l| Thread::new(l, seed, lanes == 64)).collect(), steps: 0, cap, never_skip: group == NEVER_SKIP };
    let group = if group == NEVER_SKIP { lanes } else { group };
    let mut end = vec![Ending::Capped; lanes as usize];
    for first in (0..lanes).step_by(group.max(1) as usize) {
        let wave: Vec<usize> = (first..(first + group).min(lanes)).map(|l| l as usize).collect();
        s.steps = 0;
        let outs = s.run(tree, &wave);
        let capped = s.steps > cap;
        for (l, o) in outs {
            end[l] = if capped { Ending::Capped } else if o == Out::Ended { Ending::Ended } else { Ending::Capped };
        }
    }
    if sim::paths() {
        THREAD_PATHS.with(|p| *p.borrow_mut() = s.t.iter().map(|t| t.path.clone()).collect());
    }
    s.t.into_iter().zip(end).map(|(t, e)| (t.trace, e)).collect()
}

thread_local! {
    static THREAD_PATHS: std::cell::RefCell<Vec<Vec<(u32, bool)>>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Where lane l's two runs part: the wave's instructions with the lane's bit, and the thread's.
fn show_paths(code: &[Inst], l: u32, at: usize) {
    let off = |k: u32| code[k as usize].off;
    let wave: Vec<(u32, bool)> = sim::WAVE_PATH.with(|p| p.borrow().iter().map(|&(k, ex)| (k, ex >> l & 1 == 1)).collect());
    let thread = THREAD_PATHS.with(|p| p.borrow().get(l as usize).cloned().unwrap_or_default());
    let cut = |p: &[(u32, bool)]| -> usize {
        let mut n = 0;
        for (j, &(k, a)) in p.iter().enumerate() {
            if a && vector(&code[k as usize]) {
                if n == at {
                    return j;
                }
                n += 1;
            }
        }
        p.len()
    };
    for (name, p) in [("wave", &wave), ("thread", &thread)] {
        let c = cut(p);
        let from = c.saturating_sub(40);
        let s: Vec<String> = p[from..(c + 1).min(p.len())].iter().map(|&(k, a)| format!("{:x}{}", off(k), if a { "" } else { "-" })).collect();
        eprintln!("{name} ({from}..): {}", s.join(" "));
        if let Ok(f) = std::env::var("STRUCTURE_FIND") {
            let f = u32::from_str_radix(&f, 16).unwrap();
            let hits: Vec<String> = p[..c].iter().enumerate().filter(|(_, &(k, _))| off(k) == f).map(|(j, &(_, a))| format!("{j}{}", if a { "" } else { "-" })).collect();
            eprintln!("  {f:x} at {}", hits.join(" "));
        }
    }
}

/// Structure a program and check it on synthetic lanes: Ok(seeds compared) or why not.
pub fn check(code: &[Inst], w64: bool, seeds: u32) -> Result<(super::Structured, u32), String> {
    check_with(code, w64, seeds, std::collections::HashSet::new())
}

/// The same, with the thread's activity decided at run time at the instructions in `merge`
/// from the start (lane G: NGG barriers, so every thread meets each at one place in the tree).
pub fn check_with(code: &[Inst], w64: bool, seeds: u32, merge: std::collections::HashSet<usize>) -> Result<(super::Structured, u32), String> {
    check_in(code, w64, seeds, merge, if w64 { 64 } else { 32 })
}

/// The check with the tree run as PC waves of `group` threads (32 for a wave64 program on a
/// 32-wide card): the console's wave of 64 lanes against two independent 32-thread waves.
pub fn check_in(code: &[Inst], w64: bool, seeds: u32, merge: std::collections::HashSet<usize>, group: u32) -> Result<(super::Structured, u32), String> {
    let mut st = structured_with(code, w64, merge)?;
    let n = recheck(&mut st, code, w64, seeds, group)?;
    Ok((st, n))
}

/// An already structured program checked again with the tree run as PC waves of `group`
/// threads (no new graph build): Ok(seeds compared).
pub fn recheck(st: &mut super::Structured, code: &[Inst], w64: bool, seeds: u32, group: u32) -> Result<u32, String> {
    let lanes = if w64 { 64 } else { 32 };
    // The run as the console's wave also shows where quads are whole (quad_split).
    let whole_wave = group == lanes;
    QUAD_SPLIT.with(|q| *q.borrow_mut() = whole_wave.then(Default::default));
    let mut cache: Option<(u64, Vec<(Trace, Ending)>)> = None;
    let (n, capped) = compare(code, lanes, seeds, |l, seed, cap| {
        if cache.as_ref().is_none_or(|c| c.0 != seed) {
            cache = Some((seed, run_tree_in(&st.body, st, code, lanes, group, seed, cap)));
        }
        cache.as_ref().unwrap().1[l as usize].clone()
    })?;
    st.caps.seeds_compared = n;
    st.caps.seeds_capped = capped;
    if let Some(q) = QUAD_SPLIT.with(|q| q.borrow_mut().take()) {
        st.quad_split = q;
    }
    // A check that compared nothing proves nothing.
    if n == 0 && seeds > 0 {
        return Err(format!("refused: no seed compared: all {capped} wave runs reached the 60,000-step cap (at 0x0)"));
    }
    Ok(n)
}

fn run_count(nodes: &[super::tree::Node]) -> u32 {
    use super::tree::Node;
    nodes
        .iter()
        .map(|n| match n {
            Node::Code(v) => v.iter().filter(|x| x.1 == Act::Run).count() as u32,
            Node::If { then, els, .. } => run_count(then) + run_count(els),
            Node::Block(b) | Node::Loop(b) => run_count(b),
            _ => 0,
        })
        .sum()
}

/// The structured form alone (no check).
pub fn structured(code: &[Inst], w64: bool) -> Result<super::Structured, String> {
    structured_with(code, w64, std::collections::HashSet::new())
}

pub fn structured_with(code: &[Inst], w64: bool, mut merge: std::collections::HashSet<usize>) -> Result<super::Structured, String> {
    // Where keeping active and inactive threads apart makes a cycle with two entries, decide
    // activity at run time there instead (predicated), until the graph is reducible.
    let mut rounds = 0;
    let mut cut = 0;
    let st = loop {
        rounds += 1;
        let g = super::thread::build_merged(code, w64, &merge).map_err(|(w, at)| format!("refused: {w} (at {at:#x})"))?;
        // Where the wave is asked (a vote, a mask read as data), the threads on and off must be
        // at the same place: run such an instruction once for both (predicated).
        let mut acts: HashMap<usize, Vec<Act>> = HashMap::new();
        for node in &g.nodes {
            for (&k, &a) in node.states.iter().zip(&node.state_acts) {
                let v = acts.entry(k).or_default();
                if !v.contains(&a) {
                    v.push(a);
                }
            }
        }
        let asks = g.wave_votes.iter().map(|x| x.0).chain(g.mask_data.iter().map(|x| x.0)).chain(g.wave_any_at.iter().copied());
        let split: std::collections::BTreeSet<usize> = asks.filter(|k| !merge.contains(k) && acts.get(k).is_some_and(|v| v.len() > 1)).collect();
        let tree = super::tree::structure(&g);
        if !split.is_empty() {
            // The vote copies and, when the tree also failed, the cycle: merged in one round.
            cut += g.skip_searches_cut;
            if rounds > 8 {
                merge.extend(0..code.len());
            } else {
                merge.extend(split);
                if let Err(cycle) = &tree {
                    for &n in cycle {
                        merge.extend(g.nodes[n].states.iter().copied());
                    }
                }
            }
            continue;
        }
        match tree {
            Ok(t) => {
                let all_run = merge.len() >= code.len();
                let caps = super::Caps { rounds, all_run, skip_searches_cut: cut + g.skip_searches_cut, run_instructions: run_count(&t), ..Default::default() };
                break super::Structured { body: t, lane_scc: g.lane_scc, wave_scc: g.wave_scc, wave_any_at: g.wave_any_at, wave_votes: g.wave_votes, mask_data: g.mask_data, caps, opaque: Vec::new(), quad_split: Default::default() };
            }
            Err(cycle) => {
                cut += g.skip_searches_cut;
                let before = merge.len();
                if rounds > 4 {
                    // Past a few rounds: every instruction predicated (every thread's activity decided at run time).
                    merge.extend(0..code.len());
                } else {
                    for n in cycle {
                        merge.extend(g.nodes[n].states.iter().copied());
                    }
                }
                if merge.len() == before {
                    return Err("refused: irreducible control flow (at 0x0)".into());
                }
            }
        }
    };
    Ok(st)
}
