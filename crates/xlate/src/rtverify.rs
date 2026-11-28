//! Ported from our own night base (batch-night 35337113 and later, its final state).
//!
//! Verify mode of native ray tracing (`VICTORY_NATIVE_RT_VERIFY=1`): each traversal site
//! ([`crate::rtsites`]) runs twice, first as the title wrote it over the console's BVH at the
//! structure's Dest, then a copy of it over the host's image (`crate::nativert`) at the second
//! address the registry gives for that Dest; the copy's committed distance and hit are compared
//! with the original's and counted (`RT_VERIFY_*` of the fault buffer), and the original's
//! results go on. A rewrite of the machine code before translation:
//!
//! ```text
//! D (the descriptor load the root pointer comes from)  ->  s_branch S1
//! S1: save the region's registers it reads and writes; D; back
//! the region [D, loop end] runs as written; each way out -> S2(k)
//! S2(k): k; save every register the region writes; restore S1's; the copy
//! copy of [D, loop end], with D followed by victory_rt_redirect (the image's address)
//! every way out of the copy -> CMP: victory_rt_check; restore S2's; resume at way out k
//! ```
//!
//! A site is left as it is (and named in [`Rewritten::skipped`]) where any of that cannot be
//! made safe: wave64, no descriptor load found, a way into the region past D, too few free
//! registers, SCC live across a stub.

use crate::ShaderError;
use crate::gfx10::{self, Encoding, Fields, Flow, Instruction, Operand};
use crate::ir::Reg;
use crate::rtsites;

/// The opcodes of the two instructions (MIMG, NSA), named in `gfx10::opcodes`.
const REDIRECT: u32 = 0xF0;
const CHECK: u32 = 0xF1;
/// (translator lane) `victory_rt_trace`: [`trace_stubs`].
const TRACE: u32 = 0xF2;

pub struct Rewritten {
    pub code: Vec<u8>,
    /// VGPRs the rewritten code uses.
    pub vgprs: u16,
    /// Sites rewritten.
    pub sites: usize,
    /// Sites left as they are, by their pop's offset, and why.
    pub skipped: Vec<(usize, &'static str)>,
}

// Encoders.
fn sopp(op: u32, simm: i32) -> u32 {
    0xBF80_0000 | op << 16 | (simm as u32 & 0xFFFF)
}
const S_NOP: u32 = 0xBF80_0000;
const S_BRANCH: u32 = 2;
const S_CBRANCH_SCC0: u32 = 4;
const S_CBRANCH_SCC1: u32 = 5;
const S_CBRANCH_EXECZ: u32 = 8;
const EXEC_LO: u32 = 126;
fn s_mov(d: u32, s: u32) -> u32 {
    0xBE80_0300 | d << 16 | s
}
fn s_mov_lit(d: u32, v: u32) -> [u32; 2] {
    [s_mov(d, 0xFF), v]
}
fn s_cmp_eq_lit(s: u32, v: u32) -> [u32; 2] {
    [0xBF06_FF00 | s, v]
}
/// `v_mov_b32 v<d>, <src code>` (SGPR codes as they are, VGPRs 256 up).
fn v_mov(d: u32, src: u32) -> u32 {
    0x7E00_0200 | d << 17 | src
}
fn v_readfirstlane(d: u32, v: u32) -> u32 {
    0x7E00_0400 | d << 17 | (0x100 + v)
}
/// A verify instruction: `data` (dmask bits), NSA addresses `addr`, descriptor SGPRs `rsrc`.
fn pseudo(op: u32, data: u32, dmask: u32, addr: &[u32], rsrc: u32) -> Vec<u32> {
    let extra = addr.len() - 1;
    let nsa = extra.div_ceil(4) as u32;
    let mut w = vec![
        0xF000_0000 | (op & 0x7F) << 18 | (op >> 7) | nsa << 1 | dmask << 8 | 1 << 15,
        addr[0] | data << 8 | (rsrc >> 2) << 16,
    ];
    for chunk in addr[1..].chunks(4) {
        w.push(chunk.iter().enumerate().map(|(k, &a)| a << (8 * k)).sum());
    }
    w
}

/// The code being appended: words at byte `base` on, branches to labels fixed at the end.
struct Asm {
    base: usize,
    words: Vec<u32>,
    /// (word index of a SOPP branch, label)
    fixups: Vec<(usize, usize)>,
    labels: Vec<Option<usize>>,
    /// A branch to a known offset that did not fit.
    far: bool,
}

impl Asm {
    fn here(&self) -> usize {
        self.base + 4 * self.words.len()
    }
    fn label(&mut self) -> usize {
        self.labels.push(None);
        self.labels.len() - 1
    }
    fn bind(&mut self, l: usize) {
        self.labels[l] = Some(self.here());
    }
    fn branch_to(&mut self, op: u32, l: usize) {
        self.fixups.push((self.words.len(), l));
        self.words.push(sopp(op, 0));
    }
    /// A branch to a byte offset already known.
    fn branch_at(&mut self, op: u32, target: usize) {
        let simm = (target as i64 - (self.here() as i64 + 4)) / 4;
        self.far |= !(i64::from(i16::MIN)..=i64::from(i16::MAX)).contains(&simm);
        self.words.push(sopp(op, simm as i32));
    }
    fn finish(mut self) -> Vec<u32> {
        for &(at, l) in &self.fixups {
            let target = self.labels[l].expect("a bound label");
            let simm = (target as i64 - (self.base as i64 + 4 * at as i64 + 4)) / 4;
            self.words[at] = (self.words[at] & 0xFFFF_0000) | (simm as u32 & 0xFFFF);
        }
        std::mem::take(&mut self.words)
    }
}

fn is_sopp_branch(i: &Instruction) -> bool {
    i.encoding == Encoding::Sopp && i.name().is_some_and(|n| n.starts_with("s_branch") || n.starts_with("s_cbranch_"))
}

fn writes(inst: &Instruction, reg: Reg) -> bool {
    crate::ir::effects_of(inst, false, 256).is_some_and(|(_, w)| w.contains(&reg))
}

/// The scalar load of a descriptor whose dwords 0-1 the root pointer's address comes from:
/// back from `before` to an `s_or_b32 _, _, 48`, then along its sources to a 4-dword load.
fn descriptor_load(list: &[Instruction], before: usize) -> Option<usize> {
    let name = |i: &Instruction| i.name().unwrap_or("");
    let end = list.partition_point(|i| i.offset < before);
    let or48 = (end.saturating_sub(400)..end).rev().find(|&k| {
        name(&list[k]) == "s_or_b32"
            && matches!(&list[k].fields(false), Fields::Sop { src, .. } if src.iter().any(|s| *s == Operand::Const(128 + 48)))
    })?;
    // Along the first operand of each definition: scalar moves and shifts, and through VGPRs
    // (`v_mov_b32 v, s` then `v_readlane_b32 s, v, lane`).
    let data = |inst: &Instruction| -> Option<Reg> {
        let (r, _) = crate::ir::effects_of(inst, false, 256)?;
        r.into_iter().find(|x| match *x {
            Reg::S(c) => c < 106,
            Reg::V(_) => true,
            Reg::Scc => false,
        })
    };
    let mut want = data(&list[or48])?;
    let mut at = or48;
    for _ in 0..24 {
        let def = (0..at).rev().find(|&k| writes(&list[k], want))?;
        let n = name(&list[def]);
        if n == "s_load_dwordx4" || n == "s_buffer_load_dwordx4" {
            return Some(def);
        }
        want = data(&list[def])?;
        at = def;
    }
    None
}

// (translator lane) Option 2 (`VICTORY_RT_COMMIT`, `scratch\port\L4-shaders.md` E3b): the
// walk's trace at its entry, with the title's own minimum distance and instance mask.
/// The walks of `orig` traced at their entry in `code` (`orig` after [`redirect`], the same
/// offsets): the instruction before each walk's loop goes to a stub that runs it, then
/// `victory_rt_trace` on the walk's node pointer, descriptor, ray, minimum distance, extent and
/// mask (`mask << 24`), then back into the loop (a 64-bit node pointer: two result dwords):
///
/// ```text
/// P (the instruction falling into the loop)  ->  s_branch S
/// S: P; v_mov tmp, tmin (or 0); v_mov tmp+1, mask << 24; v_mov tmp+2..3, descriptor 0-1;
///    victory_rt_trace tmp+4, [node, node', tmp+2, tmp+3, origin, direction, tmp, extent, tmp+1]
///    s_branch to the loop
/// ```
///
/// All or nothing: refused, and why, unless every walk of the program can be traced so (wave32,
/// a literal mask, one way into its loop, from an instruction that may move); rewritten, the
/// program's node tests only Proceed (`emit::rt_commit_here`). Six VGPRs past the program's own.
pub fn trace_stubs(orig: &[u8], code: &[u8], wave64: bool, vgprs: u16) -> Result<Result<Rewritten, &'static str>, ShaderError> {
    let sites = rtsites::find(orig, wave64)?;
    if sites.is_empty() || wave64 || u32::from(vgprs) + 6 > 256 {
        return Ok(Err("no sites, wave64 or too few VGPRs"));
    }
    let list = gfx10::decode(code)?;
    let at = |off: usize| list.partition_point(|i| i.offset < off);
    let mut jumps: Vec<(usize, usize)> = Vec::new();
    for inst in &list {
        if let Flow::Jump(t) | Flow::Branch(t) = gfx10::control(inst, code.len(), |a| list[..at(a)].last())? {
            jumps.push((inst.offset, t));
        }
    }
    let mut words: Vec<u32> = code.chunks(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
    let mut asm = Asm { base: code.len(), words: Vec::new(), fixups: Vec::new(), labels: Vec::new(), far: false };
    let tmp = u32::from(vgprs);
    let mut done: Vec<usize> = Vec::new();
    for site in &sites {
        let crate::rtsites::Mask::Literal(mask) = site.mask else { return Ok(Err("a mask not a literal")) };
        if site.ray.node.is_empty() || site.ray.node.len() > 2 {
            return Ok(Err("a node pointer of neither one nor two VGPRs"));
        }
        // Shape B: the wave's top level loop is the walk's way in.
        let outer = site.top_loop.unwrap_or(site.lane_loop);
        let start = outer.0;
        if done.contains(&start) {
            continue;
        }
        // One way in: falling in from the instruction before; no jump from outside the loop.
        if jumps.iter().any(|&(from, t)| t == start && (from < start || from > outer.1)) {
            return Ok(Err("a jump into the loop from outside"));
        }
        let k = at(start);
        if k == 0 || list.get(k).is_none_or(|i| i.offset != start) {
            return Ok(Err("no instruction before the loop"));
        }
        let p = &list[k - 1];
        let n = p.name().unwrap_or("");
        // A conditional branch before the loop (past it, when no lane goes in) is made again in
        // the stub, to its own target.
        let skip = (is_sopp_branch(p) && n.starts_with("s_cbranch_"))
            .then(|| jumps.iter().find(|j| j.0 == p.offset).map(|j| j.1))
            .flatten();
        if (is_sopp_branch(p) && skip.is_none()) || n.starts_with("s_getpc") || n.starts_with("s_setpc") || n.starts_with("s_swappc") || n == "s_endpgm" || n.starts_with("victory_") || p.words.len() > 2 {
            return Ok(Err("the instruction before the loop cannot move"));
        }
        // The redirect's patch already sits there: its stub falls into the loop by a branch.
        if words[p.offset / 4] != p.words[0] {
            return Ok(Err("the redirect's patch is the instruction before the loop"));
        }
        let s = asm.here();
        match skip {
            Some(target) => asm.branch_at((p.words[0] >> 16) & 0x7F, target),
            None => asm.words.extend(&p.words),
        }
        asm.words.push(v_mov(tmp, site.tmin.map_or(128, |r| 256 + u32::from(r))));
        asm.words.push(v_mov(tmp + 1, 0xFF));
        asm.words.push(u32::from(mask) << 24);
        let desc = u32::from(site.descriptor);
        asm.words.push(v_mov(tmp + 2, desc));
        asm.words.push(v_mov(tmp + 3, desc + 1));
        let n0 = u32::from(site.ray.node[0]);
        let n1 = u32::from(*site.ray.node.last().unwrap());
        let r = &site.ray;
        let mut a = vec![n0, n1, tmp + 2, tmp + 3];
        a.extend(r.origin.iter().chain(&r.direction).map(|&v| u32::from(v)));
        a.extend([tmp, u32::from(r.extent), tmp + 1]);
        // Its result: one dword (two with a 64-bit node pointer: the dmask says which).
        asm.words.extend(pseudo(TRACE, tmp + 4, if site.ray.node.len() == 2 { 3 } else { 1 }, &a, desc));
        asm.branch_at(S_BRANCH, start);
        let w0 = p.offset / 4;
        let simm = (s as i64 - (p.offset as i64 + 4)) / 4;
        if !(i64::from(i16::MIN)..=i64::from(i16::MAX)).contains(&simm) {
            return Ok(Err("too far for a branch"));
        }
        words[w0] = sopp(S_BRANCH, simm as i32);
        for w in &mut words[w0 + 1..w0 + p.words.len()] {
            *w = S_NOP;
        }
        done.push(start);
    }
    if done.is_empty() || asm.far {
        return Ok(Err("too far for a branch"));
    }
    words.extend(asm.finish());
    Ok(Ok(Rewritten {
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        vgprs: vgprs + 6,
        sites: done.len(),
        skipped: Vec::new(),
    }))
}

/// Rewrites `code` for verify mode; sites it cannot make safe stay as they are.
pub fn rewrite(code: &[u8], wave64: bool, vgprs: u16) -> Result<Rewritten, ShaderError> {
    Ok(rewrite_with(code, wave64, vgprs, false)?.0)
}

/// (translator lane) [`rewrite`] for `VICTORY_RT_COMMIT` (`emit::rt_commit`): the copy of each
/// walk traced at its loop's entry as [`trace_stubs`] traces it, so the check compares the
/// title's walk with the committed one. All or nothing: `None` unless every site is rewritten
/// and traced (a literal mask, a node pointer of one or two VGPRs).
pub fn rewrite_committed(code: &[u8], wave64: bool, vgprs: u16) -> Result<Option<Rewritten>, ShaderError> {
    let n = rtsites::find(code, wave64)?.len();
    let (r, traced) = rewrite_with(code, wave64, vgprs, true)?;
    Ok((n > 0 && r.sites == n && traced == n && r.skipped.is_empty()).then_some(r))
}

fn rewrite_with(code: &[u8], wave64: bool, vgprs: u16, commit: bool) -> Result<(Rewritten, usize), ShaderError> {
    let mut traced = 0;
    let sites = rtsites::find(code, wave64)?;
    let mut out = Rewritten {
        code: code.to_vec(),
        vgprs,
        sites: 0,
        skipped: Vec::new(),
    };
    if sites.is_empty() {
        return Ok((out, traced));
    }
    if wave64 {
        out.skipped.extend(sites.iter().map(|s| (s.pop, "wave64")));
        return Ok((out, traced));
    }
    let list = gfx10::decode(code)?;
    let index = |off: usize| list.partition_point(|i| i.offset < off);
    let size = |k: usize| 4 * list[k].words.len();
    // Free SGPRs: codes 0-105 nothing names.
    let mut used = [false; 128];
    for i in &list {
        if let Some((r, w)) = crate::ir::effects_of(i, false, vgprs) {
            for x in r.into_iter().chain(w) {
                if let Reg::S(c) = x {
                    used[usize::from(c.min(127))] = true;
                }
            }
        }
    }
    let free: Vec<u32> = (0..106u32).rev().filter(|&c| !used[c as usize]).take(3).collect();
    let [sk, se, sx] = free[..] else {
        out.skipped.extend(sites.iter().map(|s| (s.pop, "no free SGPRs")));
        return Ok((out, traced));
    };
    let mut words: Vec<u32> = code.chunks(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
    let mut asm = Asm {
        base: code.len(),
        words: Vec::new(),
        fixups: Vec::new(),
        labels: Vec::new(),
        far: false,
    };
    let mut top_vgpr = u32::from(vgprs);
    let mut patched: Vec<usize> = Vec::new();
    let mut regions: Vec<(usize, usize)> = Vec::new();
    'site: for site in &sites {
        let skip = |out: &mut Rewritten, why| out.skipped.push((site.pop, why));
        let start = site.top_loop.unwrap_or(site.lane_loop).0;
        let end_off = site.top_loop.unwrap_or(site.lane_loop).1;
        let Some(d) = descriptor_load(&list, start) else {
            skip(&mut out, "no descriptor load");
            continue;
        };
        let (d_idx, end_idx) = (d, index(end_off));
        let region = d_idx..=end_idx;
        let in_region = |off: usize| list[d_idx].offset <= off && off <= end_off;
        let dk = list[d_idx].offset;
        if patched.iter().any(|&p| in_region(p)) || regions.iter().any(|r| r.0 <= end_off && dk <= r.1) {
            skip(&mut out, "shares code with another site");
            continue;
        }
        // Ways in past D, and flow the copy cannot keep.
        let mut exits: Vec<usize> = Vec::new();
        for (k, inst) in list.iter().enumerate() {
            let flow = gfx10::control(inst, code.len(), |a| list[..index(a)].last())?;
            let inside = region.contains(&k);
            match flow {
                Flow::Jump(t) | Flow::Branch(t) => {
                    if !inside && in_region(t) {
                        skip(&mut out, "a way into the region past its start");
                        continue 'site;
                    }
                    if inside && t == dk {
                        skip(&mut out, "a branch back to the descriptor load");
                        continue 'site;
                    }
                    if inside && !is_sopp_branch(inst) {
                        skip(&mut out, "a far jump in the region");
                        continue 'site;
                    }
                    if inside && !in_region(t) && !exits.contains(&t) {
                        exits.push(t);
                    }
                }
                Flow::Stop if inside => {
                    skip(&mut out, "the program ends in the region");
                    continue 'site;
                }
                _ => {}
            }
        }
        let last = &list[end_idx];
        let fall = last.offset + size(end_idx);
        let falls = !(last.name() == Some("s_branch"));
        if falls && !exits.contains(&fall) {
            exits.push(fall);
        }
        // The fall-through's instruction is displaced by a branch to the stub.
        let fall_idx = index(fall);
        if falls && (fall_idx >= list.len() || list[fall_idx].offset != fall) {
            skip(&mut out, "the region's fall-through");
            continue;
        }
        // Registers: read and written in the region, written.
        let (mut rd, mut wr): (Vec<Reg>, Vec<Reg>) = (Vec::new(), Vec::new());
        let mut scc_first_read = None;
        for k in region.clone() {
            if let Some((r, w)) = crate::ir::effects_of(&list[k], false, vgprs) {
                if scc_first_read.is_none() && (r.contains(&Reg::Scc) || w.contains(&Reg::Scc)) {
                    scc_first_read = Some(r.contains(&Reg::Scc));
                }
                rd.extend(r);
                wr.extend(w);
            }
        }
        if scc_first_read == Some(true) {
            skip(&mut out, "SCC live into the region");
            continue;
        }
        // SCC live at a way out (the stubs compare).
        for &x in &exits {
            let first = list[index(x)..].iter().find_map(|i| {
                let (r, w) = crate::ir::effects_of(i, false, vgprs)?;
                (r.contains(&Reg::Scc) || w.contains(&Reg::Scc)).then(|| r.contains(&Reg::Scc))
            });
            if first == Some(true) {
                skip(&mut out, "SCC live out of the region");
                continue 'site;
            }
        }
        let plain = |r: &Reg| match *r {
            Reg::V(_) => true,
            Reg::S(c) => c < 126 && c != 125,
            Reg::Scc => false,
        };
        wr.retain(plain);
        wr.sort_unstable();
        wr.dedup();
        rd.retain(|r| plain(r) && wr.contains(r));
        rd.sort_unstable();
        rd.dedup();
        // (translator lane) with `commit`, six more for the trace's operands and result.
        let need = (wr.len() + rd.len() + 4 + if commit { 6 } else { 0 }) as u32;
        if u32::from(vgprs) + need > 256 {
            skip(&mut out, "too few free VGPRs");
            continue;
        }
        let slot_a = u32::from(vgprs);
        let slot_b = slot_a + rd.len() as u32;
        let tmp = slot_b + wr.len() as u32;
        let src = |r: &Reg| match *r {
            Reg::V(v) => 0x100 + u32::from(v),
            Reg::S(c) => u32::from(c),
            Reg::Scc => unreachable!(),
        };
        let save = |asm: &mut Asm, regs: &[Reg], slot: u32| {
            for (k, r) in regs.iter().enumerate() {
                asm.words.push(v_mov(slot + k as u32, src(r)));
            }
        };
        let restore = |asm: &mut Asm, regs: &[Reg], slot: u32| {
            for (k, r) in regs.iter().enumerate() {
                match *r {
                    Reg::V(v) => asm.words.push(v_mov(u32::from(v), 0x100 + slot + k as u32)),
                    Reg::S(c) => asm.words.push(v_readfirstlane(u32::from(c), slot + k as u32)),
                    Reg::Scc => {}
                }
            }
        };
        let b_slot = |r: Reg| wr.iter().position(|&x| x == r).map(|k| slot_b + k as u32);
        // The committed distance and the hit's register, from the site.
        let t_reg = u32::from(site.committed.first().copied().unwrap_or(site.ray.extent));
        let id_reg = u32::from(site.committed.get(1).copied().unwrap_or(site.committed.first().copied().unwrap_or(site.ray.extent)));
        let (Some(t_orig), Some(id_orig)) = (b_slot(Reg::V(t_reg as u8)), b_slot(Reg::V(id_reg as u8))) else {
            skip(&mut out, "the committed registers are not written in the region");
            continue;
        };
        let Operand::Scalar { code: desc, .. } = (match list[d_idx].fields(false) {
            Fields::Smem { data: Some(d), .. } => d,
            _ => unreachable!(),
        }) else {
            continue;
        };
        let desc = u32::from(desc);

        // What a site that ends out of a branch's reach is undone to.
        let undo = (words.clone(), asm.words.len(), asm.fixups.len(), asm.labels.len(), top_vgpr, patched.len(), regions.len());
        top_vgpr = top_vgpr.max(tmp + 4 + if commit { 6 } else { 0 });
        // S1: before D.
        let s1 = asm.here();
        asm.words.push(s_mov(se, EXEC_LO));
        save(&mut asm, &rd, slot_a);
        asm.words.extend(s_mov_lit(sk, 0xFFFF_FFFF));
        asm.words.extend(&list[d_idx].words);
        asm.branch_at(S_BRANCH, dk + size(d_idx));
        // D -> S1.
        let w0 = dk / 4;
        words[w0] = sopp(S_BRANCH, ((s1 as i64 - (dk as i64 + 4)) / 4) as i32);
        for w in &mut words[w0 + 1..w0 + list[d_idx].words.len()] {
            *w = S_NOP;
        }
        // S2(k) for every way out; the fall-through's first checks it came from the region.
        let copy_start = asm.label();
        let resume: Vec<usize> = exits.iter().map(|_| asm.label()).collect();
        let mut s2 = Vec::new();
        for (k, &x) in exits.iter().enumerate() {
            let here = asm.here();
            s2.push(here);
            if falls && x == fall {
                // From elsewhere: the displaced instruction, and on.
                let from_region = asm.label();
                asm.words.extend(s_cmp_eq_lit(sk, 0xFFFF_FFFF));
                asm.branch_to(S_CBRANCH_SCC1, from_region);
                asm.bind(resume[k]);
                asm.words.extend(s_mov_lit(sk, 0));
                let displaced = &list[fall_idx];
                if is_sopp_branch(displaced) {
                    // A branch: the same, from here.
                    let Ok(Flow::Jump(t) | Flow::Branch(t)) =
                        gfx10::control(displaced, code.len(), |a| list[..index(a)].last())
                    else {
                        unreachable!()
                    };
                    asm.branch_at(displaced.opcode.into(), t);
                } else {
                    asm.words.extend(&displaced.words);
                }
                asm.branch_at(S_BRANCH, fall + size(fall_idx));
                asm.bind(from_region);
            } else {
                // Resuming here goes straight to the way out.
                let l = resume[k];
                let skip_resume = asm.label();
                asm.branch_to(S_BRANCH, skip_resume);
                asm.bind(l);
                asm.words.extend(s_mov_lit(sk, 0));
                asm.branch_at(S_BRANCH, x);
                asm.bind(skip_resume);
            }
            asm.words.extend(s_mov_lit(sk, k as u32));
            asm.words.push(s_mov(sx, EXEC_LO));
            asm.words.push(s_mov(EXEC_LO, se));
            save(&mut asm, &wr, slot_b);
            restore(&mut asm, &rd, slot_a);
            asm.branch_to(S_BRANCH, copy_start);
        }
        // The original's ways out -> S2.
        for k in region.clone() {
            let inst = &list[k];
            if !is_sopp_branch(inst) {
                continue;
            }
            let Ok(Flow::Jump(t) | Flow::Branch(t)) = gfx10::control(inst, code.len(), |a| list[..index(a)].last()) else {
                continue;
            };
            if let Some(e) = exits.iter().position(|&x| x == t) {
                let simm = (s2[e] as i64 - (inst.offset as i64 + 4)) / 4;
                words[inst.offset / 4] = (words[inst.offset / 4] & 0xFFFF_0000) | (simm as u32 & 0xFFFF);
            }
        }
        if falls {
            let e = exits.iter().position(|&x| x == fall).unwrap();
            let fw = fall / 4;
            words[fw] = sopp(S_BRANCH, ((s2[e] as i64 - (fall as i64 + 4)) / 4) as i32);
            for w in &mut words[fw + 1..fw + list[fall_idx].words.len()] {
                *w = S_NOP;
            }
            patched.push(fall);
        }
        patched.push(dk);
        regions.push((dk, fall));
        // The copy.
        asm.bind(copy_start);
        let cmp = asm.label();
        let starts: Vec<usize> = region.clone().map(|_| asm.label()).collect();
        // (translator lane) VICTORY_RT_COMMIT: the copy's walk traced as it falls into its loop
        // (the loop's back edges go past it, to the loop's own first instruction).
        let entry = index(site.top_loop.unwrap_or(site.lane_loop).0);
        let literal = match site.mask {
            rtsites::Mask::Literal(m) => Some(m),
            _ => None,
        };
        for (n, k) in region.clone().enumerate() {
            let inst = &list[k];
            if commit && k == entry && let Some(mask) = literal && (1..=2).contains(&site.ray.node.len()) {
                let t = tmp + 4;
                asm.words.push(v_mov(t, site.tmin.map_or(128, |r| 256 + u32::from(r))));
                asm.words.push(v_mov(t + 1, 0xFF));
                asm.words.push(u32::from(mask) << 24);
                asm.words.push(v_mov(t + 2, desc));
                asm.words.push(v_mov(t + 3, desc + 1));
                let r = &site.ray;
                let mut a = vec![u32::from(r.node[0]), u32::from(*r.node.last().unwrap()), t + 2, t + 3];
                a.extend(r.origin.iter().chain(&r.direction).map(|&v| u32::from(v)));
                a.extend([t, u32::from(r.extent), t + 1]);
                asm.words.extend(pseudo(TRACE, t + 4, if r.node.len() == 2 { 3 } else { 1 }, &a, desc));
                traced += 1;
            }
            asm.bind(starts[n]);
            if k == d_idx {
                asm.words.extend(&inst.words);
                asm.words.push(v_mov(tmp, desc));
                asm.words.push(v_mov(tmp + 1, desc + 1));
                asm.words.extend(pseudo(REDIRECT, tmp, 0x7, &[tmp, tmp + 1], desc));
                asm.words.push(v_readfirstlane(desc, tmp));
                asm.words.push(v_readfirstlane(desc + 1, tmp + 1));
                asm.words.push(v_mov(tmp + 3, 0x100 + tmp + 2));
                continue;
            }
            if is_sopp_branch(inst) {
                let Ok(Flow::Jump(t) | Flow::Branch(t)) = gfx10::control(inst, code.len(), |a| list[..index(a)].last()) else {
                    unreachable!()
                };
                let target = if in_region(t) { starts[index(t) - d_idx] } else { cmp };
                asm.fixups.push((asm.words.len(), target));
                asm.words.push(inst.words[0] & 0xFFFF_0000);
                continue;
            }
            asm.words.extend(&inst.words);
        }
        if falls {
            asm.branch_to(S_BRANCH, cmp);
        }
        // CMP: count, restore the original's state, resume at its way out.
        asm.bind(cmp);
        asm.words.push(s_mov(EXEC_LO, se));
        asm.words.extend(pseudo(
            CHECK,
            tmp + 2,
            0x1,
            &[t_reg, t_orig, id_reg, id_orig, tmp + 3],
            desc,
        ));
        restore(&mut asm, &wr, slot_b);
        asm.words.push(s_mov(EXEC_LO, sx));
        for (k, &l) in resume.iter().enumerate() {
            asm.words.extend(s_cmp_eq_lit(sk, k as u32));
            asm.branch_to(S_CBRANCH_SCC1, l);
        }
        asm.branch_to(S_BRANCH, resume[0]);
        // The whole program (and the stub for its first instruction) within a branch's reach.
        if asm.far || asm.here() + 64 > 4 * 0x7FFF {
            (words, top_vgpr) = (undo.0, undo.4);
            asm.words.truncate(undo.1);
            asm.fixups.truncate(undo.2);
            asm.labels.truncate(undo.3);
            asm.far = false;
            patched.truncate(undo.5);
            regions.truncate(undo.6);
            skip(&mut out, "too far for a branch");
            continue;
        }
        out.sites += 1;
    }
    // `sk` reads 0 until a region sets it: the program's first instruction is displaced.
    if out.sites > 0 {
        let first = &list[0];
        if is_sopp_branch(first) || first.offset != 0 {
            out.sites = 0;
            out.skipped.extend(sites.iter().map(|s| (s.pop, "the program's first instruction")));
            out.code = code.to_vec();
            out.vgprs = vgprs;
            return Ok((out, traced));
        }
        let init = asm.here();
        asm.words.extend(s_mov_lit(sk, 0));
        asm.words.extend(&first.words);
        asm.branch_at(S_BRANCH, 4 * first.words.len());
        words[0] = sopp(S_BRANCH, ((init as i64 - 4) / 4) as i32);
        for w in &mut words[1..first.words.len()] {
            *w = S_NOP;
        }
    }
    // A branch the 16-bit offset cannot reach: the program stays as it was.
    let far = |simm: i64| !(i64::from(i16::MIN)..=i64::from(i16::MAX)).contains(&simm);
    if asm.far || asm.fixups.iter().any(|&(at, l)| {
        far((asm.labels[l].unwrap_or(0) as i64 - (asm.base as i64 + 4 * at as i64 + 4)) / 4)
    }) || asm.here() > 4 * 0x7FFF
    {
        out.skipped.extend(sites.iter().map(|s| (s.pop, "too far for a branch")));
        out.sites = 0;
        out.code = code.to_vec();
        out.vgprs = vgprs;
        return Ok((out, traced));
    }
    let appended = asm.finish();
    words.extend(appended);
    out.code = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    out.vgprs = top_vgpr.min(256) as u16;
    let _ = S_CBRANCH_SCC0;
    Ok((out, traced))
}

/// Second images of native ray tracing (`VICTORY_RT_SECOND`, `emit::rt_second`): in a program
/// that answers its node tests natively, each site's root pointer goes to the host's image of
/// its structure at the second address the registry gives (`victory_rt_redirect`, as verify
/// mode's copy does), so the title's loop walks the image while the DLL's BVH stays at Dest for
/// the programs left on the console's test. A structure with no second image keeps its pointer.
///
/// ```text
/// D (the descriptor load the root pointer comes from)  ->  s_branch S
/// S: D; with no lane active, back (the redirect reads a lane); victory_rt_redirect on its
///    dwords 0-1; back after D
/// ```
///
/// Three VGPRs past the program's own; SCC untouched. Wave64 programs, sites without a
/// descriptor load, or sites that share one, stay as they are (named in [`Rewritten::skipped`]).
pub fn redirect(code: &[u8], wave64: bool, vgprs: u16) -> Result<Rewritten, ShaderError> {
    let sites = rtsites::find(code, wave64)?;
    let mut out = Rewritten { code: code.to_vec(), vgprs, sites: 0, skipped: Vec::new() };
    if sites.is_empty() {
        return Ok(out);
    }
    if wave64 {
        out.skipped.extend(sites.iter().map(|s| (s.pop, "wave64")));
        return Ok(out);
    }
    if u32::from(vgprs) + 3 > 256 {
        out.skipped.extend(sites.iter().map(|s| (s.pop, "too few free VGPRs")));
        return Ok(out);
    }
    let list = gfx10::decode(code)?;
    let mut words: Vec<u32> = code.chunks(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
    let mut asm = Asm { base: code.len(), words: Vec::new(), fixups: Vec::new(), labels: Vec::new(), far: false };
    let tmp = u32::from(vgprs);
    let mut done: Vec<usize> = Vec::new();
    for site in &sites {
        let start = site.top_loop.unwrap_or(site.lane_loop).0;
        let Some(d) = descriptor_load(&list, start) else {
            out.skipped.push((site.pop, "no descriptor load"));
            continue;
        };
        if done.contains(&d) {
            // Its descriptor is redirected already (sites sharing one load).
            out.sites += 1;
            continue;
        }
        let Fields::Smem { data: Some(Operand::Scalar { code: desc, .. }), .. } = list[d].fields(false) else {
            out.skipped.push((site.pop, "a descriptor load without a destination"));
            continue;
        };
        let (desc, dk, len) = (u32::from(desc), list[d].offset, list[d].words.len());
        let s = asm.here();
        asm.words.extend(&list[d].words);
        asm.branch_at(S_CBRANCH_EXECZ, dk + 4 * len);
        asm.words.push(v_mov(tmp, desc));
        asm.words.push(v_mov(tmp + 1, desc + 1));
        asm.words.extend(pseudo(REDIRECT, tmp, 0x7, &[tmp, tmp + 1], desc));
        asm.words.push(v_readfirstlane(desc, tmp));
        asm.words.push(v_readfirstlane(desc + 1, tmp + 1));
        asm.branch_at(S_BRANCH, dk + 4 * len);
        let w0 = dk / 4;
        words[w0] = sopp(S_BRANCH, ((s as i64 - (dk as i64 + 4)) / 4) as i32);
        for w in &mut words[w0 + 1..w0 + len] {
            *w = S_NOP;
        }
        done.push(d);
        out.sites += 1;
    }
    let far = |simm: i64| !(i64::from(i16::MIN)..=i64::from(i16::MAX)).contains(&simm);
    if out.sites == 0 || asm.far || done.iter().any(|&d| far((asm.base as i64 - list[d].offset as i64) / 4)) || asm.here() > 4 * 0x7FFF {
        if out.sites > 0 {
            out.skipped.extend(sites.iter().map(|s| (s.pop, "too far for a branch")));
        }
        out.sites = 0;
        out.code = code.to_vec();
        return Ok(out);
    }
    words.extend(asm.finish());
    out.code = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    out.vgprs = vgprs + 3;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The redirect stub decodes as written: the descriptor load, two moves, the redirect with
    /// its two address operands and three results, two readfirstlanes back, and the branch.
    #[test]
    fn the_redirect_stub_decodes() {
        let d: [u32; 2] = [0xF408_0114, 0xFA00_0000]; // s_load_dwordx4 s[4:7], s[40:41], null
        let mut w = d.to_vec();
        w.push(sopp(S_CBRANCH_EXECZ, -1)); // to after the load (byte 8)
        w.push(v_mov(40, 4));
        w.push(v_mov(41, 5));
        w.extend(pseudo(REDIRECT, 40, 0x7, &[40, 41], 4));
        w.push(v_readfirstlane(4, 40));
        w.push(v_readfirstlane(5, 41));
        w.push(sopp(S_BRANCH, -9)); // back to after the load (byte 8)
        let bytes: Vec<u8> = w.iter().flat_map(|x| x.to_le_bytes()).collect();
        let list = gfx10::decode(&bytes).unwrap();
        let names: Vec<&str> = list.iter().map(|i| i.name().unwrap_or("?")).collect();
        assert_eq!(
            names,
            ["s_load_dwordx4", "s_cbranch_execz", "v_mov_b32", "v_mov_b32", "victory_rt_redirect", "v_readfirstlane_b32", "v_readfirstlane_b32", "s_branch"]
        );
    }

    /// A program without a traversal site comes back as it was.
    #[test]
    fn a_program_without_sites_is_not_redirected() {
        let code: Vec<u8> = [0xBF81_0000u32].iter().flat_map(|x| x.to_le_bytes()).collect(); // s_endpgm
        let r = redirect(&code, false, 24).unwrap();
        assert_eq!((r.code, r.sites, r.vgprs), (code, 0, 24));
    }

    #[test]
    fn the_verify_instructions_decode_with_their_operands() {
        let w = pseudo(CHECK, 40, 1, &[18, 41, 15, 42, 43], 0);
        let code: Vec<u8> = w.iter().chain(&[0xBF81_0000]).flat_map(|w| w.to_le_bytes()).collect();
        let list = gfx10::decode(&code).unwrap();
        assert_eq!(list[0].name(), Some("victory_rt_check"));
        let Fields::Image { data, addr, rsrc, .. } = list[0].fields(false) else { panic!() };
        assert_eq!(data, Operand::Vector { reg: 40, dwords: 1 });
        let regs: Vec<u8> = addr.iter().map(|a| if let Operand::Vector { reg, .. } = a { *reg } else { 0 }).collect();
        assert_eq!(regs, vec![18, 41, 15, 42, 43]);
        assert_eq!(rsrc, Operand::Scalar { code: 0, dwords: 4 });
        let w = pseudo(REDIRECT, 40, 7, &[40, 41], 4);
        let code: Vec<u8> = w.iter().chain(&[0xBF81_0000]).flat_map(|w| w.to_le_bytes()).collect();
        let list = gfx10::decode(&code).unwrap();
        assert_eq!(list[0].name(), Some("victory_rt_redirect"));
        let Fields::Image { data, .. } = list[0].fields(false) else { panic!() };
        assert_eq!(data, Operand::Vector { reg: 40, dwords: 3 });
    }
}
