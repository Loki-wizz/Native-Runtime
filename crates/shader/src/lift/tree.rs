//! Tree mode: the structurer's tree as HLSL control flow, execution masks, votes, refusal caches.

use super::*;

/// Whether a vector instruction's result is the same in every thread that runs it: it reads
/// only scalar registers, constants and VGPRs already known uniform, takes no other lane's
/// value, and runs in every thread present (not under a lane test or predicate).
pub(super) fn uniform_inputs(c: &Ctx, i: &Inst) -> bool {
    let name = i.name().unwrap_or("");
    if i.ext != Ext::None || name.contains("lane") || name.contains("mbcnt") || c.tree && c.lane_depth > 0 || !c.cond.is_empty() {
        return false;
    }
    crate::structure::regs::regs(i).0.iter().all(|&r| match r {
        106 | 107 | 126 | 127 | 253 => false,
        // A lane mask held per thread (tree mode's m{r}).
        r if c.masks.contains(&r) || r > 0 && c.masks.contains(&(r - 1)) && !(c.tree && !c.w64) => false,
        r if r >= 256 => c.uni.contains(&(r - 256)),
        _ => true,
    })
}

/// A buffer or image load whose address is uniform (scalar registers, constants, VGPRs known
/// uniform), run in every thread present: every thread reads the same memory, so the value is
/// uniform (the console compiler then reads it with v_readfirstlane_b32, a copy here).
pub(super) fn uniform_load(c: &Ctx, i: &Inst) -> bool {
    let name = i.name().unwrap_or("");
    matches!(i.enc, Enc::Mubuf | Enc::Mtbuf | Enc::Mimg) && name.contains("load") && !name.contains("atomic") && uniform_inputs(c, i)
}

/// Record which VGPRs `i` wrote as uniform (`u`) or not.
pub(super) fn uniform_after(c: &mut Ctx, i: &Inst, u: bool) {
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
pub(super) struct Frame {
    pub(super) is_loop: bool,
    /// A node of this frame's body broke or continued under a lane test: the rest is divergent.
    pub(super) diverged: bool,
    pub(super) breaks: Vec<Snap>,
    pub(super) conts: Vec<Snap>,
}

/// The scalar state a join must agree on (tree mode): every path into it leaves the same.
#[derive(Clone, PartialEq)]
pub(super) struct Snap {
    pub(super) sym: HashMap<u32, Sym>,
    pub(super) konst: HashMap<u32, u32>,
    pub(super) masks: BTreeSet<u32>,
    pub(super) half: BTreeSet<u32>,
    pub(super) exec_saves: BTreeSet<u32>,
    pub(super) scc: bool,
    pub(super) scc_junk: bool,
    /// CONST_MASKS at the snapshot.
    pub(super) cmask: BTreeSet<u32>,
}

thread_local! {
    /// Registers whose data is all ones or zero across the wave width (the last write a
    /// constant: `s_mov_b64 s[32:33], -1`) and whose mask variable m{r} was given the same
    /// value there: at a join, the console mask the other path left in the register is then one
    /// mask on both paths (the per-thread bit of all ones is true, of zero false).
    static CONST_MASKS: std::cell::RefCell<BTreeSet<u32>> = const { std::cell::RefCell::new(BTreeSet::new()) };
}

/// The state after a join: what every path agrees on. A register that is a descriptor or a lane
/// mask on one path and something else on another is poisoned (its data counts as unwritten),
/// so any later read is refused; constants that differ are only forgotten (both paths assigned
/// the HLSL variable).
pub(super) fn merge(c: &mut Ctx, states: &[Snap]) {
    if let Some(r) = std::env::var("LIFT_REG").ok().and_then(|v| v.parse::<u32>().ok()) {
        let v: Vec<String> = states.iter().map(|x| format!("{}{}{}", if x.masks.contains(&r) { "mask" } else { "-" }, if x.cmask.contains(&r) { "+cmask" } else { "" }, x.konst.get(&r).map(|v| format!("={v:#x}")).unwrap_or_default())).collect();
        eprintln!("MERGE at {:#x} s{r}: {} | data now {}", c.off, v.join(" / "), c.written_s.contains(&r));
    }
    let mut m = states[0].clone();
    let mut poison = BTreeSet::new();
    // A lane mask is a register pair in wave64: its high half goes with it; a descriptor dword
    // is one register (lane G, 154dc06).
    let pairs: BTreeSet<u32> = states.iter().flat_map(|x| x.masks.iter().copied()).collect();
    for x in &states[1..] {
        for (k, v) in m.sym.clone() {
            if x.sym.get(&k) != Some(&v) {
                m.sym.remove(&k);
                poison.insert(k);
            }
        }
        poison.extend(x.sym.keys().filter(|k| m.sym.get(k).is_none()));
        m.konst.retain(|k, v| x.konst.get(k) == Some(v));
        // A mask on one path and an all-ones or zero constant held in m{r} too on the other:
        // a mask after the join.
        let joined: Vec<u32> = x.masks.difference(&m.masks).copied().filter(|r| m.cmask.contains(r)).collect();
        for r in m.masks.clone() {
            if !x.masks.contains(&r) && !x.cmask.contains(&r) {
                m.masks.remove(&r);
                poison.insert(r);
            }
        }
        poison.extend(x.masks.difference(&m.masks).filter(|r| !joined.contains(r)));
        m.masks.extend(joined);
        m.cmask = m.cmask.intersection(&x.cmask).copied().filter(|r| !m.masks.contains(r)).collect();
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
        // A wave64 mask's high half goes with it; a wave32 mask is one register.
        if pairs.contains(&r) && !(c.tree && !c.w64) {
            c.written_s.remove(&(r + 1));
        }
    }
}

/// The first difference between two states, for a refusal.
pub(super) fn snap_diff(a: &Snap, b: &Snap) -> String {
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

pub(super) fn snap(c: &Ctx) -> Snap {
    Snap { sym: c.sym.clone(), konst: c.konst.clone(), masks: c.masks.clone(), half: c.half.clone(), exec_saves: c.exec_saves.clone(), scc: c.scc, scc_junk: c.scc_junk, cmask: CONST_MASKS.with(|m| m.borrow().clone()) }
}

pub(super) fn restore(c: &mut Ctx, s: &Snap) {
    c.sym = s.sym.clone();
    c.konst = s.konst.clone();
    c.masks = s.masks.clone();
    c.half = s.half.clone();
    c.exec_saves = s.exec_saves.clone();
    c.scc = s.scc;
    c.scc_junk = s.scc_junk;
    CONST_MASKS.with(|m| *m.borrow_mut() = s.cmask.clone());
}

/// Lane A's structurer, with its refusals remembered (process-wide, and on disk when
/// LIFT_STRUCT_CACHE names a file: `save_structure_cache` writes it). The cache is keyed by the
/// code and wave size and void when lane A's structure/ sources change (their hash heads it).
pub(super) fn structured(code: &[Inst], w64: bool, seeds: u32) -> Result<crate::structure::Structured, String> {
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
pub(super) struct RefusalCache {
    pub(super) tag: u64,
    pub(super) path: Option<std::path::PathBuf>,
    pub(super) m: std::sync::Mutex<HashMap<u64, String>>,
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
    pub(super) fn get(&self, k: u64) -> Option<String> {
        self.m.lock().unwrap().get(&k).cloned()
    }
    /// Remembered, and appended at once so an interrupted census keeps what it found.
    pub(super) fn put(&self, k: u64, why: &str) {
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
    pub(super) fn save(&self) {
        let Some(p) = &self.path else { return };
        let m = self.m.lock().unwrap();
        let mut t = format!("{:016x}{}", self.tag, char::from(10));
        for (k, why) in m.iter() {
            writeln!(t, "{k:016x}{}{why}", char::from(9)).unwrap();
        }
        let _ = std::fs::write(p, t);
    }
}

pub(super) fn structure_tag() -> u64 {
    let src = [
        include_str!("../structure/check.rs"),
        include_str!("../structure/mod.rs"),
        include_str!("../structure/ops.rs"),
        include_str!("../structure/region.rs"),
        include_str!("../structure/regs.rs"),
        include_str!("../structure/sim.rs"),
        include_str!("../structure/thread.rs"),
        include_str!("../structure/tree.rs"),
    ];
    src.iter().flat_map(|t| t.bytes()).fold(0xcbf29ce484222325u64, |h, b| (h ^ b as u64).wrapping_mul(0x100000001b3))
}

pub(super) fn caches() -> &'static [RefusalCache; 2] {
    static C: std::sync::OnceLock<[RefusalCache; 2]> = std::sync::OnceLock::new();
    C.get_or_init(|| [RefusalCache::open(structure_tag(), ""), RefusalCache::open(u64::from_str_radix(env!("SHADER_SRC_HASH"), 16).unwrap(), ".tree")])
}

thread_local! {
    /// Of the lane tests enclosing the node being emitted (`lane_depth`), how many give every
    /// pixel of a 2x2 quad the same answer: a test of exec right after `s_wqm exec` (the
    /// thread's bit is "a pixel of my quad is live") or a wave vote (one answer for the wave).
    static QUAD_SAME: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
    /// The structurer's `quad_split` of the program being lifted.
    static QUAD_SPLIT_AT: std::cell::RefCell<BTreeSet<usize>> = const { std::cell::RefCell::new(BTreeSet::new()) };
}

/// Every enclosing lane test keeps a pixel quad together: quad reads (QuadReadLaneAt) see all
/// four pixels here, as at the top level.
pub(super) fn quads_whole(c: &Ctx) -> bool {
    c.lane_depth == QUAD_SAME.with(|q| q.get())
}

/// A test whose answer is the same for the four pixels of a quad (see QUAD_SAME).
fn quad_same(code: &[Inst], test: &crate::structure::Test) -> bool {
    use crate::structure::Test;
    match test {
        Test::Wave(_) => true,
        Test::Lane(k) => k.reg == 126 && code.get(k.at).is_some_and(|i| i.enc == Enc::Sop1 && i.name().unwrap_or("").starts_with("s_wqm") && crate::structure::ops::sdst(i) == Some(126)),
        Test::Uniform(_) => false,
    }
}

/// Tree mode: lane A's structurer (structure/, checked lane for lane on synthetic lanes)
/// gives blocks and ifs; exec is this thread's `act_` bit, vcc `vcc_l`, scc of a mask op
/// `scc_l`, a saved mask `m{r}`. Loops, wave-level tests and predicated code (Act::Run) are
/// refused by name for now.
pub(super) fn tree_body(c: &mut Ctx, code: &[Inst], stage: u32, weights_ok: bool) -> Result<(), String> {
    use crate::structure::{self, Node, Test};
    QUAD_SAME.with(|q| q.set(0));
    CONST_MASKS.with(|m| m.borrow_mut().clear());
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
    QUAD_SPLIT_AT.with(|q| *q.borrow_mut() = st.quad_split.clone());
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
            // The register's copy where it was made (lane G's mesh::wave and lane H's compute
            // hooks read it).
            conds.entry(k.at).or_default().insert(k.reg);
            wave = true;
        }
        _ => {}
    });
    // A lane mask read as data is the console wave's mask (check.rs substitutes it). Compute:
    // lane H's ballot over the threads present (compute::mask_count; the rest refused at the
    // instruction). Graphics: the card's grouping is not the console's, so refused by name.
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
pub(super) fn tnodes(c: &mut Ctx, code: &[Inst], ns: &[crate::structure::Node], frames: &mut Vec<Frame>, stage: u32, weights_ok: bool, conds: &BTreeMap<usize, BTreeSet<u32>>) -> Result<bool, String> {
    use crate::structure::{ops, Node, Test};
    fn lane_jump(ns: &[Node], under: bool, never_skip: bool) -> bool {
        ns.iter().any(|n| match n {
            Node::Break(_) | Node::Continue(_) => under,
            Node::If { test, then, els } => {
                let u = under || !matches!(test, Test::Uniform(_)) && !(never_skip && matches!(test, Test::Wave(_)));
                lane_jump(then, u, never_skip) || lane_jump(els, u, never_skip)
            }
            Node::Block(b) | Node::Loop(b) => lane_jump(b, under, never_skip),
            _ => false,
        })
    }
    for n in ns {
        // After a node that leaves this frame (or an outer one) under a lane test, the rest of
        // the frame's body runs on fewer threads.
        if let Some(f) = frames.last_mut() {
            if !f.diverged && lane_jump(std::slice::from_ref(n), false, c.never_skip) {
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
                    if let Err(e) = tinst(c, code, k, act, stage, weights_ok) {
                        // LIFT_AT=1: where the tree walk stopped.
                        if std::env::var_os("LIFT_AT").is_some() {
                            let rs: Vec<String> = crate::structure::regs::regs(&code[k]).0.iter().filter(|&&r| r < 106).map(|&r| format!("s{r}{}{}{}{}", if c.masks.contains(&r) { " mask" } else { "" }, if c.written_s.contains(&r) { " data" } else { "" }, c.konst.get(&r).map(|v| format!(" ={v:#x}")).unwrap_or_default(), if CONST_MASKS.with(|m| m.borrow().contains(&r)) { " cmask" } else { "" })).collect();
                            eprintln!("LIFT_AT {:#x} {:?}: {e} [{}]", code[k].off, code[k].name(), rs.join(", "));
                        }
                        return Err(e);
                    }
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
                    // Lane G's flags (past the program) are set where they are written.
                    if k.at < code.len() && !c.snapped.contains(&k.at) {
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
                // Lane G: what is written is part of the state each arm starts from (a register
                // the then arm makes a descriptor is still the entry's data in the else arm).
                let w0 = c.written_s.clone();
                c.depth += 1;
                // A wave test proven never to skip is `if (true)`: every thread takes it together.
                let lane = !matches!(test, Test::Uniform(_)) && !(c.never_skip && matches!(test, Test::Wave(_)));
                c.lane_depth += lane as u32;
                let quad = lane && quad_same(code, test);
                QUAD_SAME.with(|q| q.set(q.get() + quad as u32));
                let hk = compute::enter_if(c, test);
                writeln!(c.body, "    if ({e}) {{").unwrap();
                let u0 = c.uni.clone();
                if stage == NGG {
                    mesh::arm(c, test, true);
                }
                let r1 = tnodes(c, code, then, frames, stage, weights_ok, conds)?;
                if stage == NGG {
                    mesh::arm_done(c, test, true);
                }
                let s1 = snap(c);
                restore(c, &s0);
                let w1 = std::mem::replace(&mut c.written_s, w0);
                if stage == NGG {
                    mesh::arm(c, test, false);
                }
                let u1 = std::mem::replace(&mut c.uni, u0);
                writeln!(c.body, "    }} else {{").unwrap();
                compute::else_part(c);
                let r2 = tnodes(c, code, els, frames, stage, weights_ok, conds)?;
                if stage == NGG {
                    mesh::arm_done(c, test, false);
                }
                c.uni = c.uni.intersection(&u1).copied().collect();
                let s2 = snap(c);
                match (r1, r2) {
                    (true, true) => c.written_s.extend(w1),
                    (true, false) => c.written_s = w1,
                    _ => {}
                }
                writeln!(c.body, "    }}").unwrap();
                c.depth -= 1;
                c.lane_depth -= lane as u32;
                QUAD_SAME.with(|q| q.set(q.get() - quad as u32));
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
                                Node::Code(v) => v.iter().filter_map(|&(k, _)| code.get(k)).for_each(|i| w.extend(crate::sin::writes(i))),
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
                    compute::enter_frame(c, is_loop, b, None);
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
pub(super) fn mask_bit(c: &mut Ctx, r: u32) -> Result<String, String> {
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
pub(super) fn mask_src(c: &mut Ctx, code: u32, lit: Option<u32>) -> Result<String, String> {
    match code {
        126 | 106 => mask_bit(c, code),
        r if r < 106 && c.masks.contains(&r) => Ok(format!("m{r}")),
        // All ones or zero across the wave, held in m{r} too (CONST_MASKS).
        r if r < 104 && CONST_MASKS.with(|m| m.borrow().contains(&r)) => Ok(format!("m{r}")),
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

pub(super) fn is_mask_operand(c: &Ctx, code: u32) -> bool {
    code == 126 || code == 106 && c.vcc || code < 106 && c.masks.contains(&code)
}

/// Exec writers and operations on lane masks, per thread (RDNA 2 guide 12.3 SOP1 saveexec and
/// wrexec forms, 12.2 SOP2 bit-wise ops, 12.4 SOPC; the structurer's per-thread model).
/// Wave32, a 64-bit move or bitwise op on a register pair (structure::thread::split64): each
/// 32-bit word on its own, a word of masks per thread (the console's lane bits of both words are
/// the threads' own), a word of data as data (guide 12.2/12.3: D = S0 op S1 over 64 bits). scc,
/// whether all 64 bits are nonzero, is then data not known per thread.
fn split_op(c: &mut Ctx, i: &Inst) -> Result<(), String> {
    use crate::structure::ops;
    let name = i.name().unwrap();
    let base = name.trim_start_matches("s_").rsplit_once('_').map(|x| x.0).unwrap_or("");
    let d = ops::sdst(i).unwrap();
    let srcs: Vec<u32> = if i.enc == Enc::Sop1 { vec![ops::ssrc0(i)] } else { vec![ops::ssrc0(i), ops::ssrc1(i)] };
    for k in 0..2u32 {
        let mask_word = |c: &Ctx, x: u32| x < 104 && is_mask_operand(c, x + k);
        if srcs.iter().any(|&x| mask_word(c, x)) {
            if srcs.iter().any(|&x| !mask_word(c, x) && !matches!(x, 128 | 193)) {
                return refuse(format!("{name}: word {k} combines a lane mask with data"));
            }
            let mut v = Vec::new();
            for &x in &srcs {
                v.push(match x {
                    128 => "false".to_string(),
                    193 => "true".to_string(),
                    x => mask_src(c, x + k, None)?,
                });
            }
            let e = match (base, v.get(1)) {
                ("mov", _) => v[0].clone(),
                ("not", _) => format!("!{}", v[0]),
                ("and", Some(b)) => format!("({} && {b})", v[0]),
                ("or", Some(b)) => format!("({} || {b})", v[0]),
                ("xor", Some(b)) => format!("({} != {b})", v[0]),
                ("andn2", Some(b)) => format!("({} && !{b})", v[0]),
                ("orn2", Some(b)) => format!("({} || !{b})", v[0]),
                ("nand", Some(b)) => format!("!({} && {b})", v[0]),
                ("nor", Some(b)) => format!("!({} || {b})", v[0]),
                ("xnor", Some(b)) => format!("({} == {b})", v[0]),
                _ => return refuse(format!("{name} on a lane mask")),
            };
            writeln!(c.body, "    {{ bool r_ = {e};").unwrap();
            set_mask(c, d + k)?;
            writeln!(c.body, "    m{} = r_; }}", d + k).unwrap();
        } else {
            let mut v = Vec::new();
            for &x in &srcs {
                v.push(match x {
                    128 => "0u".to_string(),
                    193 => "0xffffffffu".to_string(),
                    x if x < 104 => c.src(x + k, None)?,
                    x => return refuse(format!("{name}: operand {x} in a 64-bit op on a wave32 mask pair")),
                });
            }
            let e = match (base, v.get(1)) {
                ("mov", _) => v[0].clone(),
                ("not", _) => format!("(~{})", v[0]),
                ("and", Some(b)) => format!("({} & {b})", v[0]),
                ("or", Some(b)) => format!("({} | {b})", v[0]),
                ("xor", Some(b)) => format!("({} ^ {b})", v[0]),
                ("andn2", Some(b)) => format!("({} & ~{b})", v[0]),
                ("orn2", Some(b)) => format!("({} | ~{b})", v[0]),
                ("nand", Some(b)) => format!("(~({} & {b}))", v[0]),
                ("nor", Some(b)) => format!("(~({} | {b}))", v[0]),
                ("xnor", Some(b)) => format!("(~({} ^ {b}))", v[0]),
                _ => return refuse(format!("{name} on data")),
            };
            let r = d + k;
            writeln!(c.body, "    {{ uint r_ = {e};").unwrap();
            clobber(c, r)?;
            c.written_s.insert(r);
            c.max_s = c.max_s.max(r);
            writeln!(c.body, "    s{r} = r_; }}").unwrap();
        }
    }
    if base != "mov" {
        c.scc = true;
        c.scc_junk = true;
    }
    Ok(())
}

pub(super) fn mask_op(c: &mut Ctx, i: &Inst) -> Result<(), String> {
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
    if crate::structure::thread::split64(i, c.w64) {
        return split_op(c, i);
    }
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
        // Quad reads need the whole quad here: at the top level, under tests that keep quads
        // together (an earlier discard's own test, wave votes), or where the check's runs as
        // the console's wave had every present thread's quad present (not in `quad_split`).
        if !quads_whole(c) && QUAD_SPLIT_AT.with(|q| q.borrow().contains(&c.cur)) {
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
pub(super) fn tinst(c: &mut Ctx, code: &[Inst], k: usize, act: crate::structure::Act, stage: u32, weights_ok: bool) -> Result<(), String> {
    use crate::structure::{ops, sim, Act};
    let i = &code[k];
    let name = i.name().ok_or_else(|| format!("{:?} opcode {} (undocumented)", i.enc, i.op))?;
    if i.via_pc {
        return refuse("code reached by computed jump");
    }
    c.cur = k;
    c.off = i.off;
    writeln!(c.body, "#line {} \"console\"", i.off / 4 + 1).unwrap();
    // Whatever this writes no longer holds a constant mask (const_mask below sets it again).
    CONST_MASKS.with(|m| {
        let mut m = m.borrow_mut();
        for r in crate::structure::regs::regs(i).1 {
            m.remove(&r);
            if r > 0 {
                m.remove(&(r - 1));
            }
        }
    });
    if i.enc == Enc::Sopp {
        return match name {
            "s_endpgm" | "s_nop" | "s_waitcnt" | "s_inst_prefetch" | "s_clause" | "s_setprio" | "s_waitcnt_depctr" => Ok(()),
            "s_round_mode" => round_mode(c, i),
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
        || c.tree && name == "s_cselect_b64" && [ops::ssrc0(i), ops::ssrc1(i)].iter().all(|x| matches!(x, 128 | 193))
        // A bit-wise op or move of the wave's width on a register all ones or zero whose mask
        // variable holds the same (CONST_MASKS: what a join of a constant and a mask leaves).
        || c.tree && const_mask_operand(c, i)
        // Wave32, a 64-bit op on a pair with a mask in either word (split_op).
        || crate::structure::thread::split64(i, c.w64) && [ops::ssrc0(i), ops::ssrc1(i)].iter().any(|&x| x < 104 && (is_mask_operand(c, x) || is_mask_operand(c, x + 1)));
    if touches {
        return mask_op(c, i).map_err(|e| if e.starts_with("a lane-mask operation") { format!("{e} in {name}") } else { e });
    }
    step(c, i, stage, weights_ok).map_err(|e| if e.starts_with("lane mask") { format!("{e} in {name}") } else { e })?;
    const_mask(c, i);
    Ok(())
}

/// A wave-width move, not or bit-wise op reading a CONST_MASKS register whose data is no longer
/// known (a join of different constants): read as the mask it equals.
fn const_mask_operand(c: &Ctx, i: &Inst) -> bool {
    use crate::structure::ops;
    let name = i.name().unwrap_or("");
    let base = name.trim_start_matches("s_").rsplit_once('_').map(|x| x.0).unwrap_or("");
    let bitwise = matches!(i.enc, Enc::Sop1) && matches!(base, "mov" | "not") || matches!(i.enc, Enc::Sop2) && matches!(base, "and" | "or" | "xor" | "andn2" | "orn2" | "nand" | "nor" | "xnor");
    if !bitwise || ops::wide(i) != c.w64 {
        return false;
    }
    let srcs = if i.enc == Enc::Sop1 { vec![ops::ssrc0(i)] } else { vec![ops::ssrc0(i), ops::ssrc1(i)] };
    CONST_MASKS.with(|m| {
        let m = m.borrow();
        srcs.iter().any(|&r| r < 104 && m.contains(&r) && !c.written_s.contains(&r))
    })
}

/// After a scalar data write: a register now all ones or zero across the wave width also gets
/// the mask value in m{r} (CONST_MASKS), for a join with a path where it is a mask.
fn const_mask(c: &mut Ctx, i: &Inst) {
    let Some(d) = crate::structure::ops::sdst(i) else { return };
    if d >= 104 || c.w64 && d % 2 == 1 {
        return;
    }
    let words: Vec<Option<&u32>> = (0..if c.w64 { 2 } else { 1 }).map(|k| c.konst.get(&(d + k))).collect();
    let v = match words[0] {
        Some(&0) if words.iter().all(|w| w == &Some(&0)) => false,
        Some(&u32::MAX) if words.iter().all(|w| w == &Some(&u32::MAX)) => true,
        _ => return,
    };
    let decl = format!("    bool m{d} = false;");
    if !c.pre.contains(&decl) {
        writeln!(c.pre, "{decl}").unwrap();
    }
    writeln!(c.body, "    m{d} = {v};").unwrap();
    CONST_MASKS.with(|m| m.borrow_mut().insert(d));
}
