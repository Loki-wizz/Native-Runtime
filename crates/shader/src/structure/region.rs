//! A region of a structured program for lane F's walks: a run of sibling nodes covering
//! exactly the instructions in [first, last] (a walk loop), left only by falling out of its
//! end, with the thread's activity the same at its exit as at its entry, plus any set-up
//! instructions before it (the stack set-up, not adjacent to the loop); its live-in and
//! live-out registers over both.

use super::thread::Act;
use super::{Node, Structured};
use crate::isa::Inst;
use std::collections::{BTreeSet, HashMap};

/// Registers: scalar and special registers by their operand code, vector registers 256 + n.
pub type Reg = u32;

#[derive(Clone, Debug)]
pub struct Region {
    /// Indices of the nested node lists down to the list holding the run (each step: sibling
    /// index, then which list of that node: 0 = Block/Loop body or If then, 1 = If else).
    pub path: Vec<(usize, usize)>,
    /// The run: from sibling `first.0` to sibling `last.0` of that list; when the end sibling
    /// is code, `.1` is the instruction within it where the region starts / ends (else 0).
    pub first: (usize, usize),
    pub last: (usize, usize),
    /// The first instruction after the region.
    pub exit_off: u32,
    /// Read in the region before any write, on some path.
    pub live_in: Vec<Reg>,
    /// Written in the region and read after it, on some path.
    pub live_out: Vec<Reg>,
}

fn codes(n: &Node, out: &mut Vec<usize>) {
    match n {
        Node::Code(v) => out.extend(v.iter().map(|x| x.0)),
        Node::If { then, els, .. } => then.iter().chain(els).for_each(|c| codes(c, out)),
        Node::Block(b) | Node::Loop(b) => b.iter().for_each(|c| codes(c, out)),
        _ => {}
    }
}

fn first_code(nodes: &[Node]) -> Option<(usize, Act)> {
    for n in nodes {
        match n {
            Node::Code(v) if !v.is_empty() => return Some(v[0]),
            Node::Block(b) | Node::Loop(b) => {
                if let Some(x) = first_code(b) {
                    return Some(x);
                }
            }
            Node::If { .. } => return None,
            _ => {}
        }
    }
    None
}

/// Does any jump in these nodes leave them (a Break or Continue aimed past them, or an End)?
fn escapes(nodes: &[Node], depth: u32) -> bool {
    nodes.iter().any(|n| match n {
        Node::Break(k) | Node::Continue(k) => *k >= depth,
        Node::End => true,
        Node::If { then, els, .. } => escapes(then, depth) || escapes(els, depth),
        Node::Block(b) | Node::Loop(b) => escapes(b, depth + 1),
        Node::Code(_) => false,
    })
}

/// The region of `st` covering exactly the instructions at offsets [first_off, last_off].
pub fn region(st: &Structured, code: &[Inst], first_off: u32, last_off: u32) -> Result<Region, &'static str> {
    region_with(st, code, first_off, last_off, &[])
}

/// The region [first_off, last_off] together with set-up instructions before it (byte
/// offsets): each must be in the tree once, run with the thread's activity at the region's
/// entry. Registers are counted over the set-up and the region; the instructions between
/// them are passed over (their reads and writes are not the region's).
pub fn region_with(st: &Structured, code: &[Inst], first_off: u32, last_off: u32, setup: &[u32]) -> Result<Region, &'static str> {
    let regs = super::regs::regs;
    let mut all = Vec::new();
    st.body.iter().for_each(|n| codes(n, &mut all));
    let mut count: HashMap<usize, usize> = HashMap::new();
    for &k in &all {
        *count.entry(k).or_default() += 1;
    }
    let want: BTreeSet<usize> = count.keys().copied().filter(|&k| (first_off..=last_off).contains(&code[k].off)).collect();
    if want.is_empty() {
        return Err("no instruction of the range is in the tree");
    }
    if want.iter().any(|k| count[k] > 1) {
        return Err("the region's code appears in more than one place (active and inactive copies)");
    }
    let (path, i, j, list) = find(&st.body, &want, &mut Vec::new()).ok_or("no run of sibling nodes covers exactly the range")?;
    if escapes(&list[i.0..=j.0], 0) {
        return Err("more than one exit (a jump leaves the region, or it can end the program)");
    }
    let at = |n: usize, k: usize| match &list[n] {
        Node::Code(v) => Some(v[k]),
        _ => first_code(&list[n..]),
    };
    let (entry_k, entry_act) = at(i.0, i.1).ok_or("the region does not start with code")?;
    let after = match &list[j.0] {
        Node::Code(v) if j.1 + 1 < v.len() => Some(v[j.1 + 1]),
        _ => first_code(&list[j.0 + 1..]),
    };
    let (exit_k, exit_act) = after.ok_or("no instruction follows the region in its block")?;
    if entry_act == Act::Run || exit_act == Act::Run || entry_act != exit_act {
        return Err("exec at exit is not exec at entry");
    }
    let _ = entry_k;
    let index: HashMap<u32, usize> = code.iter().enumerate().map(|(k, i)| (i.off, k)).collect();
    let mut set: BTreeSet<usize> = BTreeSet::new();
    for off in setup {
        let k = *index.get(off).ok_or("a set-up offset is not an instruction")?;
        if *off >= first_off {
            return Err("a set-up instruction is not before the region");
        }
        if count.get(&k).copied().unwrap_or(0) != 1 {
            return Err("a set-up instruction is not in the tree exactly once");
        }
        if act_of(&st.body, k) != Some(entry_act) {
            return Err("a set-up instruction runs with other activity than the region's entry");
        }
        set.insert(k);
    }
    // Liveness over the program's own control flow (instructions by index).
    let succ = |k: usize| -> Vec<usize> {
        let i = &code[k];
        let mut s = Vec::new();
        if let Some(t) = i.branch_target().and_then(|t| index.get(&t)) {
            s.push(*t);
        }
        let falls = !super::ops::ends(i) && !super::ops::computed_jump(i) && super::ops::branch(i).is_none_or(|b| b.1);
        if falls && code.get(k + 1).is_some_and(|n| n.off == i.off + i.len()) {
            s.push(k + 1);
        }
        s
    };
    let rw: Vec<(Vec<Reg>, Vec<Reg>)> = code.iter().map(&regs).collect();
    let exec = |r: &Reg| *r == super::ops::EXEC || *r == super::ops::EXEC + 1;
    // counts(k): k's reads and writes count (else it is passed over); stop: nothing is live
    // there (the region's exit, for the region's own liveness).
    let flow = |counts: &dyn Fn(usize) -> bool, stop: Option<usize>| -> Vec<BTreeSet<Reg>> {
        let mut live = vec![BTreeSet::new(); code.len()];
        let mut changed = true;
        while changed {
            changed = false;
            for k in (0..code.len()).rev() {
                if Some(k) == stop {
                    continue;
                }
                let mut out: BTreeSet<Reg> = BTreeSet::new();
                for s in succ(k) {
                    out.extend(live[s].iter().copied());
                }
                if counts(k) {
                    for w in &rw[k].1 {
                        out.remove(w);
                    }
                    out.extend(rw[k].0.iter().copied());
                }
                if out != live[k] {
                    live[k] = out;
                    changed = true;
                }
            }
        }
        live
    };
    let in_region = |k: usize| want.contains(&k) || set.contains(&k) || (first_off..=last_off).contains(&code[k].off);
    let local = flow(&in_region, Some(exit_k));
    let first_k = (0..code.len()).find(|&k| in_region(k)).unwrap();
    let live_in: Vec<Reg> = local[first_k].iter().copied().filter(|r| !exec(r)).collect();
    let global = flow(&|_| true, None);
    let written: BTreeSet<Reg> = (0..code.len()).filter(|&k| in_region(k)).flat_map(|k| rw[k].1.iter().copied()).collect();
    let live_out: Vec<Reg> = written.iter().copied().filter(|r| !exec(r) && global[exit_k].contains(r)).collect();
    Ok(Region { path, first: i, last: j, exit_off: code[exit_k].off, live_in, live_out })
}

/// The activity a (single-copy) instruction runs with in the tree.
fn act_of(nodes: &[Node], k: usize) -> Option<Act> {
    nodes.iter().find_map(|n| match n {
        Node::Code(v) => v.iter().find(|x| x.0 == k).map(|x| x.1),
        Node::If { then, els, .. } => act_of(then, k).or_else(|| act_of(els, k)),
        Node::Block(b) | Node::Loop(b) => act_of(b, k),
        _ => None,
    })
}

type Found<'a> = (Vec<(usize, usize)>, (usize, usize), (usize, usize), &'a [Node]);

/// The innermost run of siblings whose code is exactly `want`.
fn find<'a>(list: &'a [Node], want: &BTreeSet<usize>, path: &mut Vec<(usize, usize)>) -> Option<Found<'a>> {
    let cov: Vec<BTreeSet<usize>> = list
        .iter()
        .map(|n| {
            let mut v = Vec::new();
            codes(n, &mut v);
            v.into_iter().collect()
        })
        .collect();
    // Inside one sibling first.
    for (s, n) in list.iter().enumerate() {
        if !want.is_subset(&cov[s]) {
            continue;
        }
        let subs: Vec<&[Node]> = match n {
            Node::Block(b) | Node::Loop(b) => vec![b],
            Node::If { then, els, .. } => vec![then, els],
            _ => vec![],
        };
        for (w, sub) in subs.into_iter().enumerate() {
            path.push((s, w));
            if let Some(f) = find(sub, want, path) {
                return Some(f);
            }
            path.pop();
        }
    }
    // A run of siblings here, code nodes taken instruction by instruction.
    let mut items: Vec<((usize, usize), BTreeSet<usize>)> = Vec::new();
    for (s, n) in list.iter().enumerate() {
        match n {
            Node::Code(v) => items.extend(v.iter().enumerate().map(|(k, x)| ((s, k), BTreeSet::from([x.0])))),
            _ => items.push(((s, 0), cov[s].clone())),
        }
    }
    for i in 0..items.len() {
        let mut got: BTreeSet<usize> = BTreeSet::new();
        for j in i..items.len() {
            got.extend(items[j].1.iter().copied());
            if !got.is_subset(want) {
                break;
            }
            if &got == want {
                return Some((path.clone(), items[i].0, items[j].0, list));
            }
        }
    }
    None
}
