//! Lane H (wave width, Decision 9): the host's wave operations emulated over the console's wave
//! in group-shared memory, so a translation's meaning does not depend on the host's wave size.
//!
//! The program is lowered as for a host of 64-lane waves (the console's own form, exact there).
//! Every host wave or quad operation it emits is then written as loads and stores of a
//! scratch area in LDS between group barriers, over the thread group's flat ids. That is exact
//! when the thread group is one console wave of 64 threads, in the console's lane order (flat
//! id = lane, as the console numbers the lanes of a group), and every thread of the group runs
//! the operation. That is where the host's own operation and the emulation agree: the host's
//! "active lanes" are then all 64. A barrier that not every thread reaches would hang the group,
//! so an operation in a block where not every thread runs is refused (`group_bad`); the forms
//! that take per-lane branches wave-wide (`widen`) make such blocks every-thread ones.
//!
//! It runs on any device, a software one of 4-lane waves included, and needs no fixed wave size.

use super::bitcode::{Attr, Bin, Cast, Rmw, Ty, V, pred};
use super::shader::Shader;

/// Scratch dwords: 64 lane values, then two ballot words.
pub(super) const DWORDS: u32 = 66;

/// The most wave operations one program emulates (each is up to 64 loads and two barriers): past
/// it the form is refused by name, so its cost stays bounded.
pub(super) const OP_CAP: u32 = 2048;

/// Why a translation in this form was refused.
pub(super) const NOT_ALL: &str = "a wave operation in the group form where not every lane runs";

impl Shader {
    /// `dx.op.<name>` (`opcode` one of the wave and quad operations) over the group's 64 threads.
    pub(super) fn group_wave(&mut self, block: usize, name: &str, ret: Ty, opcode: u32, args: &[V], slot: u32) -> V {
        let i32t = self.t.i32;
        let lane = {
            let e = self.entry;
            self.op(e, "flattenedThreadIdInGroup.i32", Attr::ReadNone, i32t, 96, &[])
        };
        match opcode {
            // WaveIsFirstLane: every thread runs it, so lane 0 is the first.
            110 => {
                let z = self.m.i32(0);
                return self.m.cmp(block, pred::EQ, lane, z);
            }
            111 => return lane,
            112 => return self.m.i32(64),
            _ => {}
        }
        self.group_ops += 1;
        if self.group_ops > OP_CAP {
            self.group_bad.get_or_insert("the group form: more wave operations than its cap");
            return self.m.undef(ret);
        }
        if !self.group_all && block != self.entry {
            self.group_bad.get_or_insert(NOT_ALL);
            if !self.group_need.contains(&self.group_ir) {
                self.group_need.push(self.group_ir);
            }
            return self.m.undef(ret);
        }
        let f32t = self.t.f32;
        let float = name.ends_with(".f32");
        // A sum of doubles (`active_f64_sum`): each lane's two words in two rounds, then the same
        // balanced tree over the lanes in doubles.
        if opcode == 119 && name == "waveActiveOp.f64" && self.m.int_value(args[1]) == Some(0) {
            let f64t = self.m.double();
            let split_ty = self.m.named_struct("dx.types.splitdouble", vec![i32t, i32t]);
            let parts = self.op(block, "splitDouble.f64", Attr::ReadNone, split_ty, 102, &[args[0]]);
            let mut words: [Vec<V>; 2] = [Vec::new(), Vec::new()];
            for (w, out) in words.iter_mut().enumerate() {
                let mine = self.m.extract(block, parts, w as u32);
                self.group_put(block, slot, lane, mine);
                for j in 0..64 {
                    let k = self.m.i32(j);
                    out.push(self.group_get(block, slot, k));
                }
                self.group_sync(block);
            }
            let mut vals: Vec<V> = (0..64).map(|j| self.op(block, "makeDouble.f64", Attr::ReadNone, f64t, 101, &[words[0][j], words[1][j]])).collect();
            while vals.len() > 1 {
                vals = vals.chunks(2).map(|p| self.m.bin(block, Bin::Add, p[0], p[1])).collect();
            }
            return vals[0];
        }
        if name.ends_with(".f64") || name.ends_with(".i64") || name.ends_with(".f16") || name.ends_with(".i16") {
            self.group_bad.get_or_insert("a 64- or 16-bit wave operation in the group form");
            return self.m.undef(ret);
        }
        let bits = |s: &mut Shader, v: V| if float { s.m.cast(block, Cast::Bitcast, v, i32t) } else { v };
        let back = |s: &mut Shader, v: V| if float { s.m.cast(block, Cast::Bitcast, v, f32t) } else { v };
        match opcode {
            // WaveAnyTrue, WaveAllTrue, WaveActiveBallot, WaveAllBitCount
            113 | 114 | 116 | 135 => {
                let mut b = args[0];
                if opcode == 114 {
                    let t = self.m.bool(true);
                    b = self.m.bin(block, Bin::Xor, b, t);
                }
                let (lo, hi) = self.group_ballot(block, slot, lane, b);
                let z = self.m.i32(0);
                match opcode {
                    113 | 114 => {
                        let both = self.m.bin(block, Bin::Or, lo, hi);
                        self.m.cmp(block, if opcode == 113 { pred::NE } else { pred::EQ }, both, z)
                    }
                    116 => {
                        // (the result's words are read with `extract`: folded to these)
                        let key = self.m.bin(block, Bin::Or, lo, z);
                        self.m.fold(key, vec![lo, hi, z, z]);
                        key
                    }
                    _ => {
                        let a = self.op(block, "unaryBits.i32", Attr::ReadNone, i32t, 31, &[lo]);
                        let c = self.op(block, "unaryBits.i32", Attr::ReadNone, i32t, 31, &[hi]);
                        self.m.bin(block, Bin::Add, a, c)
                    }
                }
            }
            // WaveReadLaneAt, WaveReadLaneFirst, QuadReadLaneAt, QuadOp
            117 | 118 | 122 | 123 => {
                let x = bits(self, args[0]);
                self.group_put(block, slot, lane, x);
                let k63 = self.m.i32(63);
                let at = match opcode {
                    117 => self.m.bin(block, Bin::And, args[1], k63),
                    118 => self.m.i32(0),
                    122 => {
                        let (n3, k3) = (self.m.i32(!3), self.m.i32(3));
                        let q = self.m.bin(block, Bin::And, lane, n3);
                        let k = self.m.bin(block, Bin::And, args[1], k3);
                        self.m.bin(block, Bin::Or, q, k)
                    }
                    _ => {
                        // across x (0), y (1), diagonal (2): lane ^ 1, ^ 2, ^ 3
                        let k = self.m.cast(block, Cast::ZExt, args[1], i32t);
                        let o = self.m.i32(1);
                        let x = self.m.bin(block, Bin::Add, k, o);
                        self.m.bin(block, Bin::Xor, lane, x)
                    }
                };
                let v = self.group_get(block, slot, at);
                self.group_sync(block);
                back(self, v)
            }
            // WaveActiveOp (sum, product, min, max), WaveActiveBit (and, or, xor), WavePrefixOp
            119..=121 => {
                let x = bits(self, args[0]);
                self.group_put(block, slot, lane, x);
                let kind = self.m.int_value(args[1]).unwrap_or(-1);
                let unsigned = args.get(2).and_then(|&u| self.m.int_value(u)).unwrap_or(0) == 1;
                let mut vals = Vec::with_capacity(64);
                if opcode != 121 {
                    for j in 0..64 {
                        let k = self.m.i32(j);
                        let v = self.group_get(block, slot, k);
                        vals.push(back(self, v));
                    }
                    self.group_sync(block);
                }
                let combine = |s: &mut Shader, a: V, b: V| -> Option<V> {
                    Some(match (opcode, kind, float) {
                        (119 | 121, 0, _) => s.m.bin(block, Bin::Add, a, b),
                        (119 | 121, 1, _) => s.m.bin(block, Bin::Mul, a, b),
                        (119, 2, true) => s.op(block, "binary.f32", Attr::ReadNone, f32t, 36, &[a, b]),
                        (119, 3, true) => s.op(block, "binary.f32", Attr::ReadNone, f32t, 35, &[a, b]),
                        (119, 2, false) => s.op(block, "binary.i32", Attr::ReadNone, i32t, if unsigned { 40 } else { 38 }, &[a, b]),
                        (119, 3, false) => s.op(block, "binary.i32", Attr::ReadNone, i32t, if unsigned { 39 } else { 37 }, &[a, b]),
                        (120, 0, _) => s.m.bin(block, Bin::And, a, b),
                        (120, 1, _) => s.m.bin(block, Bin::Or, a, b),
                        (120, 2, _) => s.m.bin(block, Bin::Xor, a, b),
                        _ => return None,
                    })
                };
                if opcode == 121 {
                    // Exclusive, in the console compiler's own steps (X-672, read from its
                    // lowering), so a float sum rounds as on the console: an inclusive scan in
                    // each 16-lane row (the lane d below, d = 1, 2, 4, 8, within the row), lane
                    // 15 of each half's first row into its second row, lane 31 into lanes 32-63,
                    // then each lane takes the one below's (the identity in lane 0).
                    if !matches!(kind, 0 | 1) {
                        self.group_bad.get_or_insert("a wave prefix of an operation other than a sum or product");
                        return self.m.undef(ret);
                    }
                    let ident = if kind == 1 { if float { self.m.f32(0x3f80_0000) } else { self.m.i32(1) } } else if float { self.m.f32(0) } else { self.m.i32(0) };
                    let mut acc = back(self, x);
                    let (k15, k16, k31, k32) = (self.m.i32(15), self.m.i32(16), self.m.i32(31), self.m.i32(32));
                    let in_row = self.m.bin(block, Bin::And, lane, k15);
                    for d in [1u32, 2, 4, 8] {
                        let dk = self.m.i32(d);
                        let has = self.m.cmp(block, pred::IUGE, in_row, dk);
                        let below = self.m.bin(block, Bin::Sub, lane, dk);
                        let zero = self.m.i32(0);
                        let at = self.m.select(block, has, below, zero);
                        let w = self.group_get(block, slot, at);
                        let w = back(self, w);
                        let w = self.m.select(block, has, w, ident);
                        self.group_sync(block);
                        acc = combine(self, w, acc).expect("a sum or product");
                        let b = bits(self, acc);
                        self.group_put(block, slot, lane, b);
                    }
                    // lane 15 of the half's first row into its second row
                    let half = self.m.bin(block, Bin::And, lane, k32);
                    let l15 = self.m.bin(block, Bin::Or, half, k15);
                    let w = self.group_get(block, slot, l15);
                    let w = back(self, w);
                    let row1 = self.m.bin(block, Bin::And, lane, k16);
                    let z = self.m.i32(0);
                    let second = self.m.cmp(block, pred::NE, row1, z);
                    let w = self.m.select(block, second, w, ident);
                    self.group_sync(block);
                    acc = combine(self, w, acc).expect("a sum or product");
                    let b = bits(self, acc);
                    self.group_put(block, slot, lane, b);
                    // lane 31 into lanes 32-63
                    let w = self.group_get(block, slot, k31);
                    let w = back(self, w);
                    let upper = self.m.cmp(block, pred::IUGE, lane, k32);
                    let w = self.m.select(block, upper, w, ident);
                    self.group_sync(block);
                    acc = combine(self, w, acc).expect("a sum or product");
                    if std::mem::take(&mut self.group_inclusive) {
                        // inclusive: the scan as it stands (no last shift; X-672)
                        return acc;
                    }
                    let b = bits(self, acc);
                    self.group_put(block, slot, lane, b);
                    // exclusive: the lane below's
                    let one = self.m.i32(1);
                    let first = self.m.cmp(block, pred::EQ, lane, z);
                    let below = self.m.bin(block, Bin::Sub, lane, one);
                    let at = self.m.select(block, first, z, below);
                    let w = self.group_get(block, slot, at);
                    self.group_sync(block);
                    let w = back(self, w);
                    return self.m.select(block, first, ident, w);
                }
                // a balanced tree over the lanes in order (as the console's own steps pair them)
                while vals.len() > 1 {
                    let mut next = Vec::with_capacity(vals.len() / 2);
                    for p in vals.chunks(2) {
                        match combine(self, p[0], p[1]) {
                            Some(r) => next.push(r),
                            None => {
                                self.group_bad.get_or_insert("a wave operation of an unknown kind");
                                return self.m.undef(ret);
                            }
                        }
                    }
                    vals = next;
                }
                vals[0]
            }
            _ => {
                self.group_bad.get_or_insert("a wave operation the group form does not emulate");
                self.m.undef(ret)
            }
        }
    }

    /// A group barrier with an LDS fence.
    fn group_sync(&mut self, block: usize) {
        let mode = self.m.i32(1 | 8);
        let void = self.t.void;
        self.op(block, "barrier", Attr::NoDuplicate, void, 80, &[mode]);
    }

    /// Every thread stores `x` (32 bits) at its lane's dword; then a barrier.
    fn group_put(&mut self, block: usize, slot: u32, lane: V, x: V) {
        let lds = self.lds();
        let base = self.m.i32(slot);
        let at = self.m.bin(block, Bin::Add, base, lane);
        let p = self.m.element(block, lds, at);
        self.m.store(block, p, x);
        self.group_sync(block);
    }

    /// Lane `at`'s dword.
    fn group_get(&mut self, block: usize, slot: u32, at: V) -> V {
        let lds = self.lds();
        let base = self.m.i32(slot);
        let i = self.m.bin(block, Bin::Add, base, at);
        let p = self.m.element(block, lds, i);
        self.m.load(block, p)
    }

    /// The group's ballot of `b` (an i1): (lanes 0..31, lanes 32..63).
    fn group_ballot(&mut self, block: usize, slot: u32, lane: V, b: V) -> (V, V) {
        let i32t = self.t.i32;
        let lds = self.lds();
        let (w0, w1, z) = (self.m.i32(slot + 64), self.m.i32(slot + 65), self.m.i32(0));
        // lane 0 clears the words (after the barrier that ended their last use); the others AND
        // with all ones, leaving them as lane 0 makes them (a plain store of a value read before
        // would race with its clear)
        self.group_sync(block);
        let first = self.m.cmp(block, pred::EQ, lane, z);
        let ones = self.m.i32(u32::MAX);
        let keep = self.m.select(block, first, z, ones);
        for w in [w0, w1] {
            let p = self.m.element(block, lds, w);
            self.m.atomic(block, Rmw::And, p, keep);
        }
        self.group_sync(block);
        let (k5, k31, one) = (self.m.i32(5), self.m.i32(31), self.m.i32(1));
        let word = self.m.bin(block, Bin::LShr, lane, k5);
        let base = self.m.i32(slot + 64);
        let wi = self.m.bin(block, Bin::Add, base, word);
        let p = self.m.element(block, lds, wi);
        let sh = self.m.bin(block, Bin::And, lane, k31);
        let bit = self.m.bin(block, Bin::Shl, one, sh);
        let on = self.m.cast(block, Cast::ZExt, b, i32t);
        let neg = self.m.bin(block, Bin::Sub, z, on);
        let add = self.m.bin(block, Bin::And, bit, neg);
        self.m.atomic(block, Rmw::Or, p, add);
        self.group_sync(block);
        let p0 = self.m.element(block, lds, w0);
        let p1 = self.m.element(block, lds, w1);
        let lo = self.m.load(block, p0);
        let hi = self.m.load(block, p1);
        (lo, hi)
    }
}
