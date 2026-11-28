//! `VICTORY_RT_AFTERHIT` in the lowering (`super::super::afterhit`): a listed read of the hit
//! after a walk, answered from the lane's ray query. Translator lane.

use super::super::afterhit::{CHOSE_CANDIDATE, Field, RT_AFTERHIT_EACH, program_index};
use super::{Attr, Bin, Lower, Term, V, pred};

impl Lower<'_> {
    /// The thread's ray query: the one the node tests made, else made here as `rayquery.rs`
    /// makes it (in verify mode the copied walk that traces it is lowered after the title's own
    /// way out, where the listed reads are). Outside verify mode a program with no query yet
    /// gets none: nothing traced it.
    pub(super) fn afterhit_query(&mut self) -> Option<V> {
        if let Some(q) = self.s.ray_query {
            return Some(q);
        }
        if !super::super::native_rt_verify() {
            return None;
        }
        // RAY_FLAG_FORCE_NON_OPAQUE, as `rayquery.rs` allocates it.
        let (entry, i32t) = (self.s.entry, self.s.t.i32);
        let k = self.s.m.i32(2);
        let q = self.s.op(entry, "allocateRayQuery", Attr::NoUnwind, i32t, 178, &[k]);
        self.s.flags |= super::flags::RAYTRACING;
        self.s.ray_query = Some(q);
        Some(q)
    }

    fn rq_i32(&mut self, q: V, opcode: u32) -> V {
        let (c, i32t) = (self.cur, self.s.t.i32);
        self.s.op(c, "rayQuery_StateScalar.i32", Attr::ReadOnly, i32t, opcode, &[q])
    }

    /// Whether the query holds a committed hit (`CommittedStatus` is not "nothing").
    fn rq_committed(&mut self, q: V) -> V {
        let status = self.rq_i32(q, 184);
        let zero = self.s.m.i32(0);
        self.s.m.cmp(self.cur, pred::NE, status, zero)
    }

    /// The value the title would load for `field` of the lane's hit: the committed hit's when
    /// the query holds one, else the candidate's.
    pub(super) fn afterhit_answer(&mut self, q: V, field: Field) -> V {
        // (committed, candidate): DXIL's RayQuery_Committed* and RayQuery_Candidate* opcodes.
        let (done, cand) = match field {
            Field::Contribution => (215, 214),
            Field::Index => (207, 201),
            Field::Geometry => (209, 203),
            Field::Primitive => (210, 204),
        };
        let committed = self.rq_committed(q);
        let a = self.rq_i32(q, done);
        let b = self.rq_i32(q, cand);
        let c = self.cur;
        let v = self.s.m.select(c, committed, a, b);
        if field == Field::Geometry {
            let k8 = self.s.m.i32(8);
            return self.s.m.bin(c, Bin::Shl, v, k8);
        }
        v
    }

    /// `=check`: counts, for this program, the lane compared, a difference between the loaded
    /// `real` and the query's `answer` in the bits the title keeps, and an answer that was the
    /// candidate.
    pub(super) fn afterhit_compare(&mut self, field: Field, real: V, answer: V) {
        let hash = super::super::program_hash_here();
        let Some(index) = program_index(&hash) else { return };
        let Some(q) = self.s.ray_query else { return };
        let base = super::super::shader::RT_AFTERHIT_BY_PROGRAM + index * RT_AFTERHIT_EACH;
        let (shift, mask) = field.kept();
        let c = self.cur;
        let (ks, km) = (self.s.m.i32(shift), self.s.m.i32(mask));
        let kept = |l: &mut Self, v: V| {
            let v = l.s.m.bin(c, Bin::LShr, v, ks);
            l.s.m.bin(c, Bin::And, v, km)
        };
        let (r, a) = (kept(self, real), kept(self, answer));
        let differ = self.s.m.cmp(c, pred::NE, r, a);
        let committed = self.rq_committed(q);
        let t = self.s.m.bool(true);
        let candidate = self.s.m.bin(self.cur, Bin::Xor, committed, t);
        let one = self.s.m.bool(true);
        self.afterhit_count(base, one);
        self.afterhit_count(base + field.counter(), differ);
        self.afterhit_count(base + CHOSE_CANDIDATE, candidate);
    }

    /// One atomic add of 1 at dword `place` of the faults buffer, on the lanes where `when`.
    fn afterhit_count(&mut self, place: u32, when: V) {
        let c = self.cur;
        let (add, done) = (self.s.m.new_block(), self.s.m.new_block());
        self.s.m.terminate(c, Term::CondBr(when, add, done));
        let i32t = self.s.t.i32;
        let h = self.s.root_uav_handle(super::super::shader::SLOT_FAULTS);
        let (zero, at, iu, one) = (self.s.m.i32(0), self.s.m.i32(4 * place), self.s.m.undef(i32t), self.s.m.i32(1));
        self.s.op(add, "atomicBinOp.i32", Attr::NoUnwind, i32t, 78, &[h, zero, at, iu, iu, one]);
        self.s.m.terminate(add, Term::Br(done));
        self.cur = done;
    }
}
