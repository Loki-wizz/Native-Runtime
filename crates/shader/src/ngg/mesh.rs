//! Lane G: the mesh stage's pieces of the lifter (a child module of `lift`, on the lifter's own
//! context; `lift.rs` calls in from one line per site). The group-level work (barriers, lane
//! reads and wave tests over the console's 64-lane waves, LDS) is `ngg::group`; this is where
//! the lifter meets it.

use super::*;
use crate::ngg::group;
use crate::structure::{Node, Test};

/// The tree, cut at the group-level points and emitted one segment at a time, each point at
/// the top level of the entry.
pub(super) fn tree(c: &mut Ctx, code: &[Inst], body: &[Node], frames: &mut Vec<Frame>, weights_ok: bool, conds: &BTreeMap<usize, BTreeSet<u32>>) -> Result<(), String> {
    let segs = group::cut_with(code, body, &c.lane_scc)?;
    c.gl = group::Lift::new(code, &segs, c.ngg.as_ref().map_or(128, |s| s.threads), &c.lane_scc);
    c.pre.push_str(&group::clear(&segs, "gi"));
    c.pre.push_str(&group::locals(&segs));
    for k in c.gl.rep.clone() {
        writeln!(c.pre, "    bool u{k}_ = false;").unwrap();
    }
    for f in group::flags(&segs) {
        writeln!(c.pre, "    bool t{f}_{} = false;", group::FLAG).unwrap();
    }
    // s3 at launch: the wave's index in the group at bits 27:24 (guide 3.12.2, page 24); its
    // other fields are refused where read (`launch_s3`). v5: the group's first thread number,
    // group x 128 (lane B, inferred).
    writeln!(c.pre, "    s3 = (gi >> 6u) << 24u;\n    v5 = gid.x * 128u;").unwrap();
    c.written_s.insert(3);
    c.written_v.insert(5);
    c.max_s = c.max_s.max(3);
    c.max_v = c.max_v.max(5);
    // Open group loops: (index of the LoopStart, body mark, head state, kept answers, tries).
    // Like the lifter's own loops, a group loop's body is emitted from the state every
    // iteration starts in: the entry merged with the end of the body, until it stays.
    let mut open: Vec<(usize, usize, Snap, BTreeSet<usize>, u32)> = Vec::new();
    let mut i = 0;
    while i < segs.len() {
        let (seg, p) = &segs[i];
        c.gl.seg = i;
        tnodes(c, code, seg, frames, NGG, weights_ok, conds)?;
        let seen = std::mem::take(&mut c.gl.seen);
        c.gl.settled.extend(seen);
        let Some(p) = p else {
            i += 1;
            continue;
        };
        if c.depth != 0 {
            return refuse("a group-level point below the top level");
        }
        if let group::Point::LoopEnd { .. } = p {
            let (start, mark, entry, settled, tries) = open.pop().ok_or("a group loop's end without its start")?;
            let now = snap(c);
            if now != entry {
                if tries >= 8 {
                    return refuse(format!("a group loop's iterations start from different scalar state ({})", snap_diff(&entry, &now)));
                }
                let w = c.written_s.clone();
                merge(c, &[entry, now]);
                let head = snap(c);
                let poisoned: BTreeSet<u32> = w.difference(&c.written_s).copied().collect();
                c.body.truncate(mark);
                restore(c, &head);
                for r in poisoned {
                    c.written_s.remove(&r);
                }
                c.gl.settled = settled.clone();
                open.push((start, mark, head, settled, tries + 1));
                i = start + 1;
                continue;
            }
        }
        let written = c.written_v.clone();
        let t = group::point(p, "gi", "act_", &mut |v| written.contains(&v).then(|| format!("v{v}")), &mut |t| test(t));
        c.body.push_str(&t);
        if let group::Point::LoopStart { .. } = p {
            // What the loop writes is no known constant at its head.
            let mut depth = 0;
            for (ns, q) in &segs[i + 1..] {
                fn writes(ns: &[Node], code: &[Inst], c: &mut Ctx) {
                    for n in ns {
                        match n {
                            Node::Code(v) => v.iter().filter(|e| e.0 < code.len()).for_each(|&(k, _)| crate::sin::writes(&code[k]).iter().for_each(|r| {
                                c.konst.remove(r);
                            })),
                            Node::If { then, els, .. } => {
                                writes(then, code, c);
                                writes(els, code, c);
                            }
                            Node::Block(b) | Node::Loop(b) => writes(b, code, c),
                            _ => {}
                        }
                    }
                }
                writes(ns, code, c);
                match q {
                    Some(group::Point::LoopStart { .. }) => depth += 1,
                    Some(group::Point::LoopEnd { .. }) if depth == 0 => break,
                    Some(group::Point::LoopEnd { .. }) => depth -= 1,
                    _ => {}
                }
            }
            open.push((i, c.body.len(), snap(c), c.gl.settled.clone(), 0));
        }
        i += 1;
    }
    Ok(())
}

/// An if's arm begins (`then`: the then arm). The cut gives an if one piece per segment, each
/// an if on the same test: a thread runs one arm through all of them. So an arm whose if ended
/// its piece in the segment just before goes on from that arm's own state, not from the join
/// of both arms (which forgets what only one arm made, a descriptor or a lane mask).
pub(super) fn arm(c: &mut Ctx, test: &Test, then: bool) {
    let key = format!("{:?}/{test:?}/{then}", c.gl.path);
    c.gl.path.push(format!("{test:?}/{then}"));
    // Both arms start from the if's entry (the last instruction run, for `inst`'s SCC vote).
    if then {
        c.gl.prevs.push(c.gl.prev);
    } else {
        c.gl.prev = c.gl.prevs.last().copied().flatten();
    }
    let seg = c.gl.seg;
    let kept = c.gl.arms.get(&key).filter(|x| x.0 + 1 == seg).and_then(|x| x.1.downcast_ref::<(Snap, BTreeSet<u32>, Option<usize>)>()).cloned();
    if let Some((snap, w, prev)) = kept {
        restore(c, &snap);
        c.written_s = w;
        c.gl.prev = prev;
    }
}

/// An if's arm ends: its state is kept for the if's next piece.
pub(super) fn arm_done(c: &mut Ctx, test: &Test, then: bool) {
    c.gl.path.pop();
    let key = format!("{:?}/{test:?}/{then}", c.gl.path);
    if !then {
        c.gl.prevs.pop();
    }
    let st: Box<dyn std::any::Any> = Box::new((snap(c), c.written_s.clone(), c.gl.prev));
    c.gl.arms.insert(key, (c.gl.seg, st));
}

/// A test as a point renders it (a cut uniform test by its kept answer).
fn test(t: &Test) -> String {
    match t {
        Test::Lane(k) => format!("t{}_{}", k.at, k.reg),
        Test::Uniform(k) => format!("u{k}_"),
        Test::Wave(k) => group::wave_answer(k.at, k.reg, "gi"),
    }
}

/// A Code entry past the last instruction sets one of the cut's flags: Ok(true).
pub(super) fn flag(c: &mut Ctx, code: &[Inst], k: usize) -> bool {
    if k < code.len() {
        return false;
    }
    if k & group::LOOP != 0 {
        return true;
    }
    let (f, v) = if k & group::CLEAR != 0 { (k & !group::CLEAR, "false") } else { (k, "true") };
    writeln!(c.body, "    t{f}_{} = {v};", group::FLAG).unwrap();
    true
}

/// A uniform test: a kept answer in later segments; where a cut test first stands, the answer
/// is kept as it is evaluated. `e` computes it (scc checks included).
pub(super) fn uniform(c: &mut Ctx, k: usize, e: &mut dyn FnMut(&mut Ctx) -> Result<String, String>) -> Result<String, String> {
    if c.gl.settled.contains(&k) {
        return Ok(format!("u{k}_"));
    }
    let x = e(c)?;
    if !c.gl.rep.contains(&k) {
        return Ok(x);
    }
    writeln!(c.body, "    u{k}_ = {x};").unwrap();
    c.gl.seen.insert(k);
    Ok(format!("u{k}_"))
}

/// A wave test's answer: the console wave's vote.
pub(super) fn wave(at: usize, reg: u32) -> String {
    group::wave_answer(at, reg, "gi")
}

/// Before an instruction in tree mode. Ok(true): handled here. Launch s3 reads are checked;
/// a lane read writes its SGPR whatever exec holds (guide 12.8, 12.12): every thread takes it.
pub(super) fn inst(c: &mut Ctx, i: &Inst, stage: u32, weights_ok: bool) -> Result<bool, String> {
    launch_s3(c, i)?;
    // The first instruction after a voted mask op (its vote published at the point before
    // this; vector ops between may be absent from this copy of the code): SCC is the console
    // wave's answer.
    if let Some(m) = c.gl.prev.filter(|&p| c.scc_junk && c.gl.mask_scc == Some(p) && c.gl.scc_votes.contains(&p)) {
        writeln!(c.body, "    scc = {} ? 1u : 0u;", group::wave_answer(m, 253, "gi")).unwrap();
        c.scc = true;
        c.scc_junk = false;
    }
    c.gl.prev = Some(c.cur);
    if matches!(i.name(), Some("v_readfirstlane_b32" | "v_readlane_b32")) {
        step(c, i, stage, weights_ok)?;
        return Ok(true);
    }
    if i.name() == Some("s_barrier") {
        return refuse("s_barrier outside the group cut");
    }
    Ok(false)
}

/// Launch s3 holds only the wave index (bits 27:24) here; any read of it other than
/// `s_and_b32 s3, 0x0f000000` or `s_bfe_u32 s3, offset 24 width 4` is refused by name.
fn launch_s3(c: &Ctx, i: &Inst) -> Result<(), String> {
    if !c.gl.s3_launch.contains(&c.cur) {
        return Ok(());
    }
    let name = i.name().unwrap_or("");
    let lit = i.lit.unwrap_or(0);
    let other = if i.enc == Enc::Sop2 { if i.f(7, 0) == 3 { i.f(15, 8) } else { i.f(7, 0) } } else { 0 };
    let ok = other == 255 && (name == "s_and_b32" && lit == 0x0f00_0000 || name == "s_bfe_u32" && lit == 0x0004_0018);
    if ok { Ok(()) } else { refuse(format!("{name} reads launch s3 beyond the wave index")) }
}

/// Vector instructions that ask the console wave. Ok(true): handled.
pub(super) fn valu(c: &mut Ctx, i: &Inst) -> Result<bool, String> {
    let name = i.name().unwrap_or("");
    if i.ext != Ext::None {
        return Ok(false);
    }
    // The console wave is 64 lanes over two PC waves: a lane read's value comes through the
    // group cut's storage, from the lane a known exec names or the read's ballot.
    if matches!(name, "v_readfirstlane_b32" | "v_readlane_b32") {
        let (d, lane) = if name == "v_readfirstlane_b32" {
            let d = if i.enc == Enc::Vop1 { i.f(24, 17) } else { i.f(7, 0) };
            let l = c.gl.first.get(&c.cur).cloned().unwrap_or_else(|| Err("v_readfirstlane_b32 not found".into()))?;
            (d, l)
        } else {
            if i.f(15, 8) != 0 || i.f(63, 59) != 0 {
                return refuse(format!("{name} with modifiers"));
            }
            (i.f(7, 0), c.src(i.f(49, 41), i.lit)?)
        };
        if d > 105 {
            return refuse(format!("{name} into s{d}"));
        }
        clobber(c, d)?;
        c.written_s.insert(d);
        c.max_s = c.max_s.max(d);
        writeln!(c.body, "    s{d} = {};", group::read_lane(c.cur, "gi", &lane)).unwrap();
        return Ok(true);
    }
    // V_MBCNT_LO/HI_U32_B32 (guide 12.12, page 183): S1 plus the bits of S0 below this thread's
    // position in the wave, low or high half of the 64-bit thread mask; the position is the
    // group index mod 64 (inferred). S0 as data (a mask register as S0 is refused by c.src).
    if matches!(name, "v_mbcnt_lo_u32_b32" | "v_mbcnt_hi_u32_b32") && i.enc == Enc::Vop3 {
        if i.f(15, 8) != 0 || i.f(63, 59) != 0 {
            return refuse(format!("{name} with modifiers"));
        }
        let (dst, s0, s1) = (i.f(7, 0), i.f(40, 32), i.f(49, 41));
        let (m, a) = (c.src(s0, i.lit)?, c.src(s1, i.lit)?);
        let below = if name.ends_with("lo_u32_b32") {
            "((gi & 63u) >= 32u ? 0xffffffffu : ((1u << (gi & 63u)) - 1u))"
        } else {
            "((gi & 63u) <= 32u ? 0u : ((1u << ((gi & 63u) - 32u)) - 1u))"
        };
        let d = c.vdst(dst);
        writeln!(c.body, "    {d} = {a} + countbits({m} & {below});").unwrap();
        return Ok(true);
    }
    Ok(false)
}

/// A 64-lane mask from an inline integer 1..64 (zero above bit 31): this thread's bit, its
/// console lane being its group index mod 64 (inferred).
pub(super) fn mask_const(code: u32) -> Option<String> {
    (129..=192).contains(&code).then(|| format!("((gi & 63u) < 32u && ((({}u) >> (gi & 63u)) & 1u) != 0u)", code - 128))
}

/// A 64-lane mask from a register pair holding data (one value for the wave, e.g. from
/// `s_cselect_b64 sD, -1, 0`): this thread's bit, its console lane being its group index mod
/// 64 (inferred).
pub(super) fn mask_data(c: &mut Ctx, r: u32) -> Result<String, String> {
    let (lo, hi) = (c.src(r, None)?, c.src(r + 1, None)?);
    Ok(format!("(((((gi & 63u) < 32u) ? ({lo} >> (gi & 63u)) : ({hi} >> ((gi & 63u) - 32u))) & 1u) != 0u)"))
}

/// `s_mov_b32 sD, scc` of a lane test's scc (the structurer's lane_scc): this thread's bit, a
/// single register (not a 64-lane pair), kept as `m{D}`; a compare of it with 0 gives the bit
/// back (mask_op).
pub(super) fn scc_copy(c: &mut Ctx, d: u32) -> Result<(), String> {
    if d >= 104 {
        return refuse(format!("a lane scc copied into s{d}"));
    }
    clobber(c, d)?;
    c.written_s.remove(&d);
    if c.masks.insert(d) {
        let decl = format!("    bool m{d} = false;");
        if !c.pre.contains(&decl) {
            writeln!(c.pre, "{decl}").unwrap();
        }
    }
    c.gl.scc_copies.insert(d);
    writeln!(c.body, "    m{d} = scc_l;").unwrap();
    Ok(())
}

/// LDS instructions.
pub(super) fn ds(c: &mut Ctx, i: &Inst) -> Result<(), String> {
    let (t, w) = group::lds(i, &mut |v| c.src(256 + v, None))?;
    if let Some(w) = w {
        c.written_v.insert(w);
        c.max_v = c.max_v.max(w);
    }
    c.gl.lds = true;
    c.body.push_str(&t);
    Ok(())
}

/// Copies the group cut's SCC votes read (`t{at}_253`), with the tree's lane-test copies.
pub(super) fn conds(code: &[Inst], lane_scc: &BTreeSet<usize>, conds: &mut BTreeMap<usize, BTreeSet<u32>>) {
    for k in group::scc_votes(code, lane_scc) {
        conds.entry(k).or_default().insert(253);
    }
}

/// Declarations before the entry.
pub(super) fn decls(c: &Ctx, h: &mut String) {
    h.push_str(&c.gl.decl);
    if c.gl.lds {
        writeln!(h, "groupshared uint ngg_lds[{}];", group::LDS_DWORDS).unwrap();
    }
}
