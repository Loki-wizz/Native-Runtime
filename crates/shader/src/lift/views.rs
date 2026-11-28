//! Lane G: descriptor forms the programs build in scalar registers (audit group G13), on the
//! lifter's own symbols. Each is one call from the owner's table.

use super::*;

/// `s_mov_b64 sD, sS` where the pair holds symbols (descriptor dwords, a root address, a table
/// pointer): the copy holds the same symbols, as `s_mov_b32` keeps them (guide 12.3 SOP1,
/// S_MOV_B64: D = S0, 64 bits). A half that is data is copied as data. Ok(true): handled.
pub(super) fn mov64(c: &mut Ctx, d: u32, s0: u32) -> Result<bool, String> {
    if d >= 104 || s0 >= 104 || !(c.sym.contains_key(&s0) || c.sym.contains_key(&(s0 + 1))) {
        return Ok(false);
    }
    for j in 0..2 {
        match c.sym.get(&(s0 + j)).copied() {
            Some(x) => set_sym(c, d + j, x)?,
            None => {
                let v = c.src(s0 + j, None)?;
                clobber(c, d + j)?;
                c.sym.remove(&(d + j));
                c.konst.remove(&(d + j));
                c.written_s.insert(d + j);
                c.max_s = c.max_s.max(d + j);
                writeln!(c.body, "    s{} = {v};", d + j).unwrap();
            }
        }
    }
    Ok(true)
}

/// A buffer descriptor built over a root descriptor's address whose dword 1 is the address's
/// high half as it is: the same as the high half OR'd with no bits (`Sym::RootW1(p, 0)`).
pub(super) fn root_w1(c: &mut Ctx, r: u32) {
    if let (Some(Sym::Root(p, 0)), Some(Sym::Root(q, 1))) = (c.sym.get(&r).copied(), c.sym.get(&(r + 1)).copied()) {
        if p == q {
            c.sym.insert(r + 1, Sym::RootW1(p, 0));
        }
    }
}
