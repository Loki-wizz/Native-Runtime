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

/// TBUFFER_LOAD_FORMAT_* through a buffer view from a user table or the view heap (guide 13.6
/// MTBUF fields; 8.1 linear addressing, index * stride + offset; Table 35, an index at or past
/// the element count reads 0). The element's format is the instruction's own (DFMT); the stride
/// and count are the view's: lane C's facts (element bytes, element count), as the format
/// loads read them (the console descriptor is the driver's build of the game's view, inferred).
/// Returns the opening of the element's block: `w0_..w3_` and `in_` set, or None for another
/// descriptor. A table UAV view is refused by name; a heap slot holding a UAV reads 0.
pub(super) fn tbuffer(c: &mut Ctx, i: &Inst, srsrc: u32, words: u32) -> Result<Option<String>, String> {
    let name = i.name().unwrap();
    let (off12, offen, idxen) = (i.f(11, 0), i.f(12, 12) == 1, i.f(13, 13) == 1);
    let (vaddr, soff) = (i.f(39, 32), i.f(63, 56));
    let (buf, rem, facts) = match c.sym.get(&srsrc).copied() {
        Some(Sym::Desc(b, 0)) => {
            if c.bindings[b].kind != 0x300 {
                return refuse(format!("{name} through a kind {:#x} view", c.bindings[b].kind));
            }
            let (buf, rem) = table_view(c, b, name)?;
            let bind = c.bindings[b].clone();
            let (t, _, at) = range_of(c, &bind, Range::Srv)?;
            let k = c.cb_tables.iter().position(|&x| x == t).ok_or("a view in a sampler table")?;
            (buf, rem, format!("lane_c_start({k}) + {at}u"))
        }
        Some(Sym::HeapDesc(h, 0, false)) => {
            let (buf, rem) = compute::heap_raw(c, h);
            (buf, rem, format!("(hd{h} == 0xffffffffu ? 0u : hd{h})"))
        }
        // A descriptor the program builds over a root SRV's address, with no index: the root
        // view at a byte address, unbounded (raw_view checks the built dwords).
        Some(Sym::Root(_, 0)) if !idxen => {
            let (buf, rem) = raw_view(c, srsrc, name)?;
            if !buf.starts_with("rt") {
                return refuse(format!("{name} through a root UAV"));
            }
            (buf, rem, String::new())
        }
        Some(Sym::Root(_, 0)) => return refuse(format!("{name} through a root view with an index")),
        _ => return Ok(None),
    };
    if facts.is_empty() {
        let mut a = format!("{off12}u");
        if offen {
            a = format!("{a} + {}", c.src(256 + vaddr, None)?);
        }
        if soff != 0x7d {
            a = format!("{a} + {}", c.src(soff, None)?);
        }
        let loads: String = (0..words).map(|k| format!(" w{k}_ = vb_bytes({buf}, a_ + {}u);", 4 * k)).collect();
        return Ok(Some(format!("    {{ uint w0_ = 0u, w1_ = 0u, w2_ = 0u, w3_ = 0u; bool in_ = true; {{ uint a_ = {a}{rem};{loads} }}
")));
    }
    c.facts = true;
    let idx = if idxen { c.src(256 + vaddr, None)? } else { "0u".to_string() };
    let mut off = format!("{off12}u");
    if offen {
        off = format!("{off} + {}", c.src(256 + vaddr + idxen as u32, None)?);
    }
    if soff != 0x7d {
        off = format!("{off} + {}", c.src(soff, None)?);
    }
    let mut loads = String::new();
    for k in 0..words {
        write!(loads, " w{k}_ = vb_bytes({buf}, a_ + {}u);", 4 * k).unwrap();
    }
    Ok(Some(format!(
        "    {{ uint s_ = {facts}; uint4 f0_ = lane_c_facts.Load4(s_ * 32u); uint w0_ = 0u, w1_ = 0u, w2_ = 0u, w3_ = 0u; bool in_ = (f0_.x & 0xffu) == 1u && {idx} < f0_.z; if (in_) {{ uint a_ = {idx} * f0_.y + {off}{rem};{loads} }}\n"
    )))
}
