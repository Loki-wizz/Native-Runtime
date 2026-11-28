//! The reference executor's thread group (lane E): several waves of one group run on the
//! processor as the console runs them, with the group's LDS, `s_barrier` as a rendezvous, and
//! memory the program writes. Per instruction the wave's own executor (`super`) answers ALU,
//! scalar loads, buffer, global and image loads and exports; this module answers what a single
//! wave cannot: barriers, LDS (DS instructions), stores and atomics to buffers, global, flat and
//! scratch memory, image stores, and the GS-alloc message of the mesh stage.
//!
//! Source of every meaning: AMD's "RDNA 2 Instruction Set Architecture Reference Guide": DS
//! instructions 12.13 (PDF pages 188-207, swizzle 12.13.1), LDS range 3.6.1, MUBUF stores and
//! atomics 12.14, FLAT/GLOBAL/SCRATCH 9 and 12.18, messages 12.5.1, compute launch state
//! 3.12.2. Nothing is taken from any lifter. Inferred, where the guide is silent (each marked at
//! its arm):
//! - waves of a group run one at a time, wave 0 first, each until its next barrier or its end:
//!   one legal order of a program whose LDS traffic is ordered by barriers;
//! - lanes of one wave apply atomics in lane order (the guide gives no order; results that
//!   depend on it are not comparable bit for bit);
//! - a wave that has ended no longer holds a barrier;
//! - flat addresses are global memory (a program reading the LDS or scratch apertures, source
//!   operands 235-238, is refused by the wave's executor);
//! - scratch is each lane's own byte space addressed from 0.
//!
//! Refused by name: GDS, the DS rotate and FFT swizzles, ds_bpermute/ds_permute in wave64,
//! buffer stores of sub-32-bit formats, image stores other than 2D linear level 0, typed
//! buffer atomics, every message but GS alloc.

use super::{format, refuse, src, vsharp, Done, Export, Memory, Wave, EXEC, M0};
use crate::isa::{Enc, Inst};
use std::collections::HashMap;

/// A thread group's waves after `run_group`.
pub struct GroupDone {
    pub waves: Vec<Done>,
    /// The memory as the group left it (every store applied).
    pub mem: Memory,
    pub lds: Vec<u8>,
    /// GS alloc requests (mesh stage), per wave: (vertices, primitives).
    pub gs_alloc: Vec<(usize, u32, u32)>,
    /// Barriers the group passed.
    pub barriers: u32,
}

enum State {
    Run(usize),
    Barrier(usize),
    End,
}

/// Runs a group's waves (each its own registers, all the same program) to their ends, sharing
/// `lds_bytes` of zeroed LDS and `mem`; at most `max_steps` instructions over all waves.
pub fn run_group(code: &[Inst], waves: Vec<Wave>, lds_bytes: usize, mut mem: Memory, max_steps: u64) -> Result<GroupDone, String> {
    let at: HashMap<u32, usize> = code.iter().enumerate().map(|(k, i)| (i.off, k)).collect();
    let n = waves.len();
    let mut ws: Vec<(Wave, Vec<Export>, u64)> = waves.into_iter().map(|w| (w, Vec::new(), 0)).collect();
    let mut state: Vec<State> = (0..n).map(|_| State::Run(0)).collect();
    let mut lds = vec![0u8; lds_bytes];
    let mut scratch: Vec<HashMap<usize, Vec<u8>>> = (0..n).map(|_| HashMap::new()).collect();
    let (mut gs_alloc, mut barriers, mut steps) = (Vec::new(), 0u32, 0u64);
    loop {
        let mut ran = false;
        for k in 0..n {
            let State::Run(mut pc) = state[k] else { continue };
            ran = true;
            // One wave until its barrier or its end.
            state[k] = loop {
                steps += 1;
                if steps > max_steps {
                    return refuse(format!("more than {max_steps} instructions over the group"));
                }
                let i = code.get(pc).ok_or_else(|| format!("wave {k} ran off the end of the program"))?;
                let (w, exports, s) = &mut ws[k];
                *s += 1;
                let name = i.name().ok_or_else(|| format!("{:?} opcode {} (undocumented)", i.enc, i.op))?;
                let at_err = |e: String| format!("wave {k}: {name} at {:#x}: {e}", i.off);
                match step(w, i, name, &mut mem, &mut lds, &mut scratch[k], exports, &mut gs_alloc, k).map_err(at_err)? {
                    Next::Go => pc += 1,
                    Next::Jump(t) => pc = *at.get(&t).ok_or_else(|| at_err(format!("branch to {t:#x}, not an instruction")))?,
                    Next::Barrier => break State::Barrier(pc + 1),
                    Next::End => break State::End,
                }
            };
        }
        if ran {
            continue;
        }
        // Every wave waits or has ended: the barrier releases the waiting ones.
        let waiting: Vec<usize> = (0..n).filter(|&k| matches!(state[k], State::Barrier(_))).collect();
        if waiting.is_empty() {
            break;
        }
        barriers += 1;
        for k in waiting {
            if let State::Barrier(pc) = state[k] {
                state[k] = State::Run(pc);
            }
        }
    }
    let waves = ws.into_iter().map(|(wave, exports, steps)| Done { wave, exports, steps }).collect();
    Ok(GroupDone { waves, mem, lds, gs_alloc, barriers })
}

enum Next {
    Go,
    Jump(u32),
    Barrier,
    End,
}

#[allow(clippy::too_many_arguments)]
fn step(w: &mut Wave, i: &Inst, name: &str, mem: &mut Memory, lds: &mut [u8], scratch: &mut HashMap<usize, Vec<u8>>, exports: &mut Vec<Export>, gs: &mut Vec<(usize, u32, u32)>, wave: usize) -> Result<Next, String> {
    match i.enc {
        Enc::Sopp => match name {
            "s_endpgm" => return Ok(Next::End),
            "s_barrier" => return Ok(Next::Barrier),
            "s_nop" | "s_waitcnt" | "s_inst_prefetch" | "s_clause" | "s_setprio" | "s_waitcnt_depctr" | "s_icache_inv" | "s_dcache_inv" => {}
            "s_sendmsg" => {
                // 12.5.1: GS alloc req (9): M0[9:0] vertices, M0[22:12] primitives.
                let id = i.f(3, 0);
                if id != 9 {
                    return refuse(format!("message {id} (only GS alloc is executed)"));
                }
                let m0 = w.s[M0 as usize];
                gs.push((wave, m0 & 0x3ff, m0 >> 12 & 0x7ff));
            }
            _ => {
                let take = match name {
                    "s_branch" => true,
                    "s_cbranch_scc0" => !w.scc,
                    "s_cbranch_scc1" => w.scc,
                    "s_cbranch_vccz" => w.mask(super::VCC) == 0,
                    "s_cbranch_vccnz" => w.mask(super::VCC) != 0,
                    "s_cbranch_execz" => w.exec() == 0,
                    "s_cbranch_execnz" => w.exec() != 0,
                    _ => return refuse("not executed yet"),
                };
                if take {
                    return Ok(Next::Jump(i.branch_target().unwrap()));
                }
            }
        },
        Enc::Sopk if name.starts_with("s_waitcnt_") => {}
        Enc::Vop1 | Enc::Vop3 if name == "v_nop" => {}
        Enc::Sop1 | Enc::Sop2 | Enc::Sopk | Enc::Sopc => super::salu(w, i, name)?,
        Enc::Vop1 | Enc::Vop2 | Enc::Vop3 | Enc::Vopc => super::valu(w, i, name)?,
        Enc::Vop3p => super::vop3p(w, i, name)?,
        Enc::Exp => exports.push(super::export(w, i)),
        Enc::Smem => super::smem(w, i, name, mem)?,
        Enc::Ds => ds(w, i, name, lds)?,
        Enc::Mubuf | Enc::Mtbuf if name.starts_with("buffer_store") || name.starts_with("tbuffer_store") || name.starts_with("buffer_atomic") => buffer_write(w, i, name, mem)?,
        Enc::Mubuf | Enc::Mtbuf => super::vmem_buffer(w, i, name, mem)?,
        Enc::Global | Enc::Flat if name.contains("_store") || name.contains("_atomic") => global_write(w, i, name, mem)?,
        // inferred: a flat address is global memory (see the head of the module).
        Enc::Flat => super::global(w, i, &name.replacen("flat_", "global_", 1), mem)?,
        Enc::Global => super::global(w, i, name, mem)?,
        Enc::Scratch => scratch_op(w, i, name, scratch)?,
        Enc::Mimg if name.starts_with("image_store") => image_store(w, i, name, mem)?,
        Enc::Mimg => super::mimg(w, i, name, mem)?,
        _ => return refuse(format!("{:?} not executed in a group yet", i.enc)),
    }
    Ok(Next::Go)
}

// ---- LDS -------------------------------------------------------------------------------------

/// The LDS limit (3.6.1): addresses past MIN(lds_size, m0) read 0 and drop writes.
fn lds_limit(w: &Wave, lds: &[u8]) -> usize {
    lds.len().min(w.s[M0 as usize] as usize)
}

fn lds_read(lds: &[u8], limit: usize, a: usize, bytes: usize) -> u32 {
    if a + bytes > limit {
        return 0;
    }
    let mut x = 0u32;
    for k in 0..bytes {
        x |= (lds[a + k] as u32) << (8 * k);
    }
    x
}

fn lds_write(lds: &mut [u8], limit: usize, a: usize, bytes: usize, v: u32) {
    if a + bytes > limit {
        return;
    }
    for k in 0..bytes {
        lds[a + k] = (v >> (8 * k)) as u8;
    }
}

/// A 32-bit read-modify-write (the DS, buffer and global atomics share the meanings, 12.13 and
/// 12.14): the new value from the old `t`, data `d` and second data `d2` (cmpst/cmpswap).
fn atomic(op: &str, t: u32, d: u32, d2: u32) -> Option<u32> {
    Some(match op {
        "add" => t.wrapping_add(d),
        "sub" => t.wrapping_sub(d),
        "rsub" => d.wrapping_sub(t),
        "inc" => if t >= d { 0 } else { t + 1 },
        "dec" => if t == 0 || t > d { d } else { t - 1 },
        "min_i32" | "smin" => (t as i32).min(d as i32) as u32,
        "max_i32" | "smax" => (t as i32).max(d as i32) as u32,
        "min_u32" | "umin" => t.min(d),
        "max_u32" | "umax" => t.max(d),
        "and" => t & d,
        "or" => t | d,
        "xor" => t ^ d,
        "mskor" => (t & !d) | d2,
        "wrxchg" | "swap" => d,
        _ => return None,
    })
}

/// DS instructions (12.13). Fields: OFFSET0 7:0, OFFSET1 15:8, GDS 17, ADDR 39:32, DATA0 47:40,
/// DATA1 55:48, VDST 63:56. One-address forms add {OFFSET1, OFFSET0} in bytes; two-address forms
/// add OFFSET0 and OFFSET1 in elements (x 64 for ST64).
fn ds(w: &mut Wave, i: &Inst, name: &str, lds: &mut [u8]) -> Result<(), String> {
    if i.f(17, 17) == 1 {
        return refuse("GDS");
    }
    let (o0, o1, off) = (i.f(7, 0) as usize, i.f(15, 8) as usize, i.f(15, 0) as usize);
    let (addr, d0, d1, vdst) = (i.f(39, 32) as usize, i.f(47, 40) as usize, i.f(55, 48) as usize, i.f(63, 56) as usize);
    let exec = w.exec();
    let limit = lds_limit(w, lds);
    let lanes = w.lanes as usize;
    let op = name.strip_prefix("ds_").unwrap();
    // Lane operations: no LDS memory.
    match op {
        "swizzle_b32" => {
            let src: Vec<u32> = (0..64).map(|l| w.v[d0][l]).collect();
            for lane in (0..lanes).filter(|l| exec >> l & 1 == 1) {
                let from = if off & 0x8000 != 0 {
                    // QDMode: each lane of a quad takes lane offset[2k+1:2k] of its quad.
                    lane & !3 | off >> (2 * (lane & 3)) & 3
                } else if off >= 0xc000 {
                    return refuse("rotate or FFT swizzle");
                } else {
                    // Bitmask mode in groups of 32: ((lane & and) | or) ^ xor.
                    let (and, or, xor) = (off & 31, off >> 5 & 31, off >> 10 & 31);
                    lane & !31 | ((lane & 31 & and) | or) ^ xor
                };
                // "reading from an invalid thread results in 0x0"
                w.v[vdst][lane] = if exec >> from & 1 == 1 { src[from] } else { 0 };
            }
            return Ok(());
        }
        "bpermute_b32" | "permute_b32" => {
            if lanes != 32 {
                return refuse("ds_bpermute/ds_permute in wave64 (not executed)");
            }
            let (idx, data): (Vec<u32>, Vec<u32>) = (0..32).map(|l| (w.v[addr][l].wrapping_add(off as u32), w.v[d0][l])).unzip();
            let mut out = vec![0u32; 32];
            for lane in (0..32).filter(|l| exec >> l & 1 == 1) {
                let t = (idx[lane] >> 2 & 31) as usize;
                if op == "bpermute_b32" {
                    // inferred: an inactive source lane reads 0, as the swizzle's does.
                    out[lane] = if exec >> t & 1 == 1 { data[t] } else { 0 };
                } else {
                    out[t] = data[lane];
                }
            }
            for lane in (0..32).filter(|l| exec >> l & 1 == 1) {
                w.v[vdst][lane] = out[lane];
            }
            return Ok(());
        }
        _ => {}
    }
    for lane in (0..lanes).filter(|l| exec >> l & 1 == 1) {
        let a = w.v[addr][lane] as usize;
        let one = a + off;
        let two = |el: usize, st64: bool| -> (usize, usize) {
            let m = if st64 { 64 } else { 1 };
            (a + o0 * el * m, a + o1 * el * m)
        };
        match op {
            "write_b8" => lds_write(lds, limit, one, 1, w.v[d0][lane]),
            "write_b16" => lds_write(lds, limit, one, 2, w.v[d0][lane]),
            "write_b32" | "write_b64" | "write_b96" | "write_b128" => {
                let n = match op { "write_b32" => 1, "write_b64" => 2, "write_b96" => 3, _ => 4 };
                for k in 0..n {
                    lds_write(lds, limit, one + 4 * k, 4, w.v[d0 + k][lane]);
                }
            }
            "write2_b32" | "write2st64_b32" => {
                let (x, y) = two(4, op.contains("st64"));
                lds_write(lds, limit, x, 4, w.v[d0][lane]);
                lds_write(lds, limit, y, 4, w.v[d1][lane]);
            }
            "write2_b64" | "write2st64_b64" => {
                let (x, y) = two(8, op.contains("st64"));
                for k in 0..2 {
                    lds_write(lds, limit, x + 4 * k, 4, w.v[d0 + k][lane]);
                    lds_write(lds, limit, y + 4 * k, 4, w.v[d1 + k][lane]);
                }
            }
            "read_b32" | "read_b64" | "read_b96" | "read_b128" => {
                let n = match op { "read_b32" => 1, "read_b64" => 2, "read_b96" => 3, _ => 4 };
                for k in 0..n {
                    w.v[vdst + k][lane] = lds_read(lds, limit, one + 4 * k, 4);
                }
            }
            "read_u8" => w.v[vdst][lane] = lds_read(lds, limit, one, 1),
            "read_i8" => w.v[vdst][lane] = lds_read(lds, limit, one, 1) as u8 as i8 as i32 as u32,
            "read_u16" => w.v[vdst][lane] = lds_read(lds, limit, one, 2),
            "read_i16" => w.v[vdst][lane] = lds_read(lds, limit, one, 2) as u16 as i16 as i32 as u32,
            "read2_b32" | "read2st64_b32" => {
                let (x, y) = two(4, op.contains("st64"));
                w.v[vdst][lane] = lds_read(lds, limit, x, 4);
                w.v[vdst + 1][lane] = lds_read(lds, limit, y, 4);
            }
            "read2_b64" | "read2st64_b64" => {
                let (x, y) = two(8, op.contains("st64"));
                for k in 0..2 {
                    w.v[vdst + k][lane] = lds_read(lds, limit, x + 4 * k, 4);
                    w.v[vdst + 2 + k][lane] = lds_read(lds, limit, y + 4 * k, 4);
                }
            }
            _ => {
                // Atomics: ds_<op>_u32/_i32/_b32 and their _rtn_ forms; cmpst compares DATA0 with
                // memory and stores DATA1 (the opposite order of buffer cmpswap, 12.13).
                let rtn = op.contains("_rtn_");
                let base = op.replace("_rtn", "");
                let (kind, ty) = base.rsplit_once('_').ok_or("not executed yet")?;
                if !matches!(ty, "u32" | "i32" | "b32") {
                    return refuse("not executed yet");
                }
                let t = lds_read(lds, limit, one, 4);
                let (d, d2) = (w.v[d0][lane], w.v[d1][lane]);
                let new = match kind {
                    "cmpst" => if t == d { d2 } else { t },
                    "min" | "max" => atomic(&format!("{kind}_{ty}"), t, d, d2).unwrap(),
                    k => atomic(k, t, d, d2).ok_or("not executed yet")?,
                };
                lds_write(lds, limit, one, 4, new);
                if rtn {
                    w.v[vdst][lane] = t;
                }
            }
        }
    }
    Ok(())
}

// ---- Memory writes ---------------------------------------------------------------------------

fn mem_slot(mem: &mut Memory, addr: u64, bytes: usize) -> Result<&mut [u8], String> {
    mem.ranges
        .iter_mut()
        .find(|(a, b)| addr >= *a && addr + bytes as u64 <= a + b.len() as u64)
        .map(|(a, b)| {
            let o = (addr - *a) as usize;
            &mut b[o..o + bytes]
        })
        .ok_or_else(|| format!("write to unmapped memory at {addr:#x}"))
}

fn mem_write(mem: &mut Memory, addr: u64, bytes: usize, v: u32) -> Result<(), String> {
    let s = mem_slot(mem, addr, bytes)?;
    s.copy_from_slice(&v.to_le_bytes()[..bytes]);
    Ok(())
}

/// MUBUF/MTBUF stores and atomics (12.14; address and range as the loads, 8.1). Fields:
/// OFFSET 11:0, OFFEN 12, IDXEN 13, GLC 14 (atomics: return the old value), VADDR 39:32, VDATA
/// 47:40, SRSRC 52:48, SOFFSET 63:56. Out-of-range writes are dropped (table 35).
fn buffer_write(w: &mut Wave, i: &Inst, name: &str, mem: &mut Memory) -> Result<(), String> {
    if i.f(16, 16) == 1 && i.enc == Enc::Mubuf || i.f(55, 55) == 1 {
        return refuse("LDS or TFE form");
    }
    let (inst_off, offen, idxen, glc) = (i.f(11, 0) as u64, i.f(12, 12) == 1, i.f(13, 13) == 1, i.f(14, 14) == 1);
    let (vaddr, vdata, srsrc) = (i.f(39, 32) as usize, i.f(47, 40) as usize, i.f(52, 48) * 4);
    let soff = src(w, i, i.f(63, 56), 0)? as u64;
    let v = vsharp(w, srsrc);
    if (0..4).all(|k| w.s[(srsrc + k) as usize] == 0) {
        // "A resource set to all zeros acts as an unbound ... buffer": writes go nowhere; an
        // atomic returns 0.
        if glc && name.starts_with("buffer_atomic") {
            let exec = w.exec();
            for lane in (0..w.lanes as usize).filter(|l| exec >> l & 1 == 1) {
                w.v[vdata][lane] = 0;
            }
        }
        return Ok(());
    }
    // A store's dwords, a sub-dword store's bytes, or an atomic's operation.
    enum Form<'a> {
        Dwords(usize),
        // D16 into a 32-bit format: two 16-bit elements per VGPR, LSBs first (8.1.4).
        D16(usize, super::Kind),
        Bytes(usize),
        Atomic(&'a str),
    }
    let form = match name {
        "buffer_store_dword" => Form::Dwords(1),
        "buffer_store_dwordx2" => Form::Dwords(2),
        "buffer_store_dwordx3" => Form::Dwords(3),
        "buffer_store_dwordx4" => Form::Dwords(4),
        "buffer_store_byte" => Form::Bytes(1),
        "buffer_store_short" => Form::Bytes(2),
        _ if name.starts_with("buffer_store_format_") || name.starts_with("tbuffer_store_format_") => {
            let comps = name.rsplit('_').next().unwrap().len();
            let fcode = if i.enc == Enc::Mtbuf { i.f(25, 19) } else { v.format };
            let (bits, have, kind) = format(fcode).ok_or_else(|| format!("data format {fcode} not executed yet"))?;
            // Store-format takes the resource's format (table 31) and the texture unit converts
            // the data to it before the write (8.1.4): components past the format's are dropped.
            let comps = comps.min(have as usize);
            if bits != 32 || !matches!(kind, super::Kind::Uint | super::Kind::Sint | super::Kind::Float) {
                return refuse(format!("a store in data format {fcode} (only 32-bit integer and float formats are executed)"));
            }
            if name.contains("_d16_hi_") {
                return refuse("a D16_HI store-format");
            }
            if name.contains("_d16_") { Form::D16(comps, kind) } else { Form::Dwords(comps) }
        }
        _ => {
            let op = name.strip_prefix("buffer_atomic_").ok_or("not executed yet")?;
            if !["swap", "cmpswap", "add", "sub", "smin", "umin", "smax", "umax", "and", "or", "xor", "inc", "dec"].contains(&op) {
                return refuse("not executed yet");
            }
            Form::Atomic(op)
        }
    };
    let exec = w.exec();
    for lane in (0..w.lanes as usize).filter(|l| exec >> l & 1 == 1) {
        let index = if idxen { w.v[vaddr][lane] as u64 } else { 0 } + if v.add_tid { lane as u64 & 63 } else { 0 };
        let offset = if offen { w.v[vaddr + idxen as usize][lane] as u64 } else { 0 } + inst_off;
        let buffer_offset = if v.swizzle {
            let es = 4;
            ((index / v.index_stride) * v.stride + (offset / es) * es) * v.index_stride + (index % v.index_stride) * es + offset % es
        } else {
            index * v.stride + offset
        };
        let in_range = |extra: u64, payload: u64| -> bool {
            match v.oob {
                0 => index < v.records && offset + extra < v.stride,
                1 => index < v.records,
                2 => v.records != 0,
                _ if v.swizzle && v.stride != 0 => index < v.records && offset + extra + payload <= v.stride,
                _ => soff <= v.records && offset + extra + payload <= v.records - soff,
            }
        };
        let addr = v.base + soff + buffer_offset;
        match form {
            Form::Dwords(n) => {
                for k in 0..n {
                    if in_range(4 * k as u64, 4) {
                        mem_write(mem, (addr + 4 * k as u64) & !3, 4, w.v[vdata + k][lane])?;
                    }
                }
            }
            Form::D16(n, kind) => {
                for k in 0..n {
                    // Widening to 32 bits is exact: a half to its float, an integer extended.
                    let h = w.v[vdata + k / 2][lane] >> (k % 2 * 16) & 0xffff;
                    let x = match kind {
                        super::Kind::Float => super::f16_to_f32(h),
                        super::Kind::Sint => h as u16 as i16 as i32 as u32,
                        _ => h,
                    };
                    if in_range(4 * k as u64, 4) {
                        mem_write(mem, (addr + 4 * k as u64) & !3, 4, x)?;
                    }
                }
            }
            Form::Bytes(b) => {
                if in_range(0, b as u64) {
                    mem_write(mem, addr, b, w.v[vdata][lane])?;
                }
            }
            Form::Atomic(op) => {
                if !in_range(0, 4) {
                    if glc {
                        w.v[vdata][lane] = 0;
                    }
                    continue;
                }
                let a = addr & !3;
                let t = u32::from_le_bytes(mem_slot(mem, a, 4)?.try_into().unwrap());
                // inferred: lanes in lane order (see the head of the module).
                let (d, d2) = (w.v[vdata][lane], w.v[vdata + 1][lane]);
                let new = if op == "cmpswap" { if t == d2 { d } else { t } } else { atomic(op, t, d, d2).unwrap() };
                mem_write(mem, a, 4, new)?;
                if glc {
                    w.v[vdata][lane] = t;
                }
            }
        }
    }
    Ok(())
}

/// GLOBAL and FLAT stores and atomics (9, 12.18): the address as the loads (`super::global`).
/// Fields: OFFSET 11:0 (signed 12 bits; flat: unsigned), GLC 16 (atomics return the old value),
/// ADDR 39:32, DATA 47:40, SADDR 54:48, VDST 63:56.
fn global_write(w: &mut Wave, i: &Inst, name: &str, mem: &mut Memory) -> Result<(), String> {
    if i.f(13, 13) == 1 {
        return refuse("LDS form");
    }
    let flat = i.enc == Enc::Flat;
    let op = name.strip_prefix(if flat { "flat_" } else { "global_" }).unwrap();
    let off = if flat { i.f(11, 0) as i64 } else { ((i.f(11, 0) << 20) as i32 >> 20) as i64 };
    let (addr_v, data, saddr, vdst, glc) = (i.f(39, 32) as usize, i.f(47, 40) as usize, i.f(54, 48), i.f(63, 56) as usize, i.f(16, 16) == 1);
    let exec = w.exec();
    for lane in (0..w.lanes as usize).filter(|l| exec >> l & 1 == 1) {
        let base = if flat || saddr == 125 || saddr == 127 {
            w.v[addr_v][lane] as u64 | (w.v[addr_v + 1][lane] as u64) << 32
        } else {
            (w.s[saddr as usize] as u64 | (w.s[saddr as usize + 1] as u64) << 32) + w.v[addr_v][lane] as u64
        };
        let a = (base as i64 + off) as u64;
        match op {
            "store_byte" => mem_write(mem, a, 1, w.v[data][lane])?,
            "store_short" => mem_write(mem, a, 2, w.v[data][lane])?,
            "store_dword" | "store_dwordx2" | "store_dwordx3" | "store_dwordx4" => {
                if a & 3 != 0 {
                    return refuse(format!("unaligned dword store at {a:#x}"));
                }
                let n = match op { "store_dword" => 1, "store_dwordx2" => 2, "store_dwordx3" => 3, _ => 4 };
                for k in 0..n {
                    mem_write(mem, a + 4 * k as u64, 4, w.v[data + k][lane])?;
                }
            }
            _ => {
                let at = op.strip_prefix("atomic_").ok_or("not executed yet")?;
                if a & 3 != 0 {
                    return refuse(format!("unaligned atomic at {a:#x}"));
                }
                let t = u32::from_le_bytes(mem_slot(mem, a, 4)?.try_into().unwrap());
                let (d, d2) = (w.v[data][lane], w.v[data + 1][lane]);
                let new = if at == "cmpswap" { if t == d2 { d } else { t } } else { atomic(at, t, d, d2).ok_or("not executed yet")? };
                mem_write(mem, a, 4, new)?;
                if glc {
                    w.v[vdst][lane] = t;
                }
            }
        }
    }
    Ok(())
}

/// SCRATCH loads and stores (9.3): each lane's private bytes at (SADDR or 0) + VADDR (if used)
/// + OFFSET. inferred: each lane's scratch is its own space from 0 (the swizzle across lanes is
/// the hardware's and invisible to the program); a read of a byte never written is refused.
fn scratch_op(w: &mut Wave, i: &Inst, name: &str, scratch: &mut HashMap<usize, Vec<u8>>) -> Result<(), String> {
    let op = name.strip_prefix("scratch_").unwrap();
    let off = ((i.f(11, 0) << 20) as i32 >> 20) as i64;
    let (addr_v, data, saddr, vdst) = (i.f(39, 32) as usize, i.f(47, 40) as usize, i.f(54, 48), i.f(63, 56) as usize);
    // SADDR NULL (0x7f, or 0x7d): the address is VADDR; else the SGPR, with no VADDR.
    let no_saddr = saddr == 125 || saddr == 127;
    let exec = w.exec();
    for lane in (0..w.lanes as usize).filter(|l| exec >> l & 1 == 1) {
        let s = if no_saddr { 0 } else { w.s[saddr as usize] as i64 };
        let v = if no_saddr { w.v[addr_v][lane] as i64 } else { 0 };
        let a = s + v + off;
        if a < 0 {
            return refuse(format!("scratch address {a}"));
        }
        let a = a as usize;
        let mine = scratch.entry(lane).or_default();
        let (n, sub) = match op {
            "store_dword" | "load_dword" => (1, None),
            "store_dwordx2" | "load_dwordx2" => (2, None),
            "store_dwordx3" | "load_dwordx3" => (3, None),
            "store_dwordx4" | "load_dwordx4" => (4, None),
            "store_byte" | "load_ubyte" | "load_sbyte" => (1, Some(1usize)),
            "store_short" | "load_ushort" | "load_sshort" => (1, Some(2usize)),
            _ => return refuse("not executed yet"),
        };
        let bytes = sub.unwrap_or(4 * n);
        if op.starts_with("store") {
            if mine.len() < a + bytes {
                mine.resize(a + bytes, 0xa5);
            }
            for k in 0..n {
                let x = w.v[data + k][lane].to_le_bytes();
                let b = sub.unwrap_or(4);
                mine[a + 4 * k..a + 4 * k + b].copy_from_slice(&x[..b]);
            }
        } else {
            if mine.len() < a + bytes {
                return refuse(format!("scratch read at {a} past what the lane wrote"));
            }
            for k in 0..n {
                let mut x = [0u8; 4];
                let b = sub.unwrap_or(4);
                x[..b].copy_from_slice(&mine[a + 4 * k..a + 4 * k + b]);
                let raw = u32::from_le_bytes(x);
                w.v[vdst + k][lane] = match op {
                    "load_sbyte" => raw as u8 as i8 as i32 as u32,
                    "load_sshort" => raw as u16 as i16 as i32 as u32,
                    _ => raw,
                };
            }
        }
    }
    Ok(())
}

/// image_store (12.17): integer x [, y [, z]] at level 0 of a linear surface, data through DMASK,
/// the surface read from the T# exactly as `super::mimg` reads image_load's (rows of width texels
/// packed tightly, 3D slices one after another: inferred there). DIM 0 1D, 1 2D, 2 3D (a 256-bit
/// T#, DEPTH at bits 140:128, table 45). A16 (8.2.1 table 41, 8.2.5): the addresses are 16-bit UINT,
/// two per VGPR, x in 15:0. D16 (8.2.1 table 41): two 16-bit data per VGPR, LSBs first; into a
/// 32-bit format each is widened exactly (a half to its float, an integer extended), into a
/// 16-bit float or integer format copied. Executed formats: 32-bit components, and 16-bit float or
/// integer components from D16 data. inferred: a store past the surface is dropped (D3D's rule for
/// an out-of-bounds store, as an image_load past it reads 0).
fn image_store(w: &mut Wave, i: &Inst, name: &str, mem: &mut Memory) -> Result<(), String> {
    if name != "image_store" {
        return refuse("not executed yet");
    }
    let (dmask, dim, r128, a16, d16) = (i.f(11, 8), i.f(5, 3), i.f(15, 15) == 1, i.f(62, 62) == 1, i.f(63, 63) == 1);
    // DIM 5, a 2D array: x, y, slice, the slices stored as 3D's (inferred, as `super::mimg`).
    let layered = dim == 2 || dim == 5;
    if !(dim <= 2 || dim == 5) || layered && r128 {
        return refuse(format!("an image store of dimension {dim} (1D, 2D, or 3D or a 2D array with a 256-bit T#)"));
    }
    let (vaddr, vdata, srsrc) = (i.f(39, 32) as usize, i.f(47, 40) as usize, i.f(52, 48) * 4);
    // Address VGPRs: VADDR, then the NSA bytes (8.2.2), else consecutive.
    let mut regs = vec![vaddr];
    if i.f(2, 1) > 0 {
        for &x in &i.w[2..] {
            regs.extend((0..4).map(|k| (x >> (8 * k) & 0xff) as usize));
        }
    } else {
        regs.extend((1..4).map(|k| vaddr + k));
    }
    let t = |k: u32| w.s[(srsrc + k) as usize] as u64;
    let (q0, q1) = (t(0) | t(1) << 32, t(2) | t(3) << 32);
    let base = (q0 & 0xff_ffff_ffff) << 8;
    let fcode = (q0 >> 52 & 0x1ff) as u32;
    let width = (q0 >> 62 | (q1 & 0x3fff) << 2) + 1;
    let height = if dim == 0 { 1 } else { (q1 >> 14 & 0xffff) + 1 };
    let depth = if layered { (t(4) & 0x1fff) + 1 } else { 1 };
    if dim == 5 && t(4) >> 16 & 0x1fff != 0 {
        return refuse("a 2D array view with a base array slice other than 0");
    }
    let (base_level, sw_mode) = (q1 >> 44 & 0xf, q1 >> 52 & 0x1f);
    if sw_mode != 0 || base_level != 0 {
        return refuse(format!("an image store to SW mode {sw_mode} or base level {base_level} (only linear, level 0)"));
    }
    let (bits, comps, kind) = format(fcode).ok_or_else(|| format!("image format {fcode} not executed yet"))?;
    let int = matches!(kind, super::Kind::Uint | super::Kind::Sint);
    if !(bits == 32 && (!d16 || int || kind == super::Kind::Float) || bits == 16 && d16 && (int || kind == super::Kind::Float)) {
        return refuse(format!("an image store in format {fcode} with D16 {d16} (32-bit components, or 16-bit float or integer from D16 data)"));
    }
    let exec = w.exec();
    for lane in (0..w.lanes as usize).filter(|l| exec >> l & 1 == 1) {
        let addr = |k: usize| if a16 { w.v[regs[k / 2]][lane] >> (k % 2 * 16) & 0xffff } else { w.v[regs[k]][lane] } as u64;
        let (x, y, z) = (addr(0), if dim >= 1 { addr(1) } else { 0 }, if layered { addr(2) } else { 0 });
        if x >= width || y >= height || z >= depth {
            continue;
        }
        let texel = base + ((z * height + y) * width + x) * (comps * bits / 8) as u64;
        let mut r = 0usize;
        // Guide 8.2.1 table 41, DMASK: "Writes: defines which components are written with data
        // from VGPRs (missing components get 0)."
        for c in 0..4u32 {
            let x = if dmask >> c & 1 == 0 {
                0
            } else {
                let x = if d16 { w.v[vdata + r / 2][lane] >> (r % 2 * 16) & 0xffff } else { w.v[vdata + r][lane] };
                r += 1;
                x
            };
            if c >= comps {
                continue;
            }
            if bits == 16 {
                mem_write(mem, texel + 2 * c as u64, 2, x)?;
            } else {
                let x = match (d16, kind) {
                    (false, _) => x,
                    (true, super::Kind::Float) => super::f16_to_f32(x),
                    (true, super::Kind::Sint) => x as u16 as i16 as i32 as u32,
                    _ => x,
                };
                mem_write(mem, texel + 4 * c as u64, 4, x)?;
            }
        }
    }
    Ok(())
}

// ---- Launch state --------------------------------------------------------------------------

/// A compute group's waves as the console launches them (3.12.2): user data s0.., then the
/// group ids and the thread-group word as COMPUTE_PGM_RSRC2 enables them; v0, v1, v2 the thread
/// id in X, Y, Z (as many as TIDIG_COMP_CNT + 1); exec the threads the wave holds.
/// RSRC2 fields (AMD's register reference, not in the ISA guide; checked against the game's
/// blobs by the compute check): SCRATCH_EN 0, USER_SGPR 5:1, TGID_X/Y/Z_EN 7/8/9, TG_SIZE_EN
/// 10, TIDIG_COMP_CNT 12:11.
pub fn compute_waves(rsrc2: u32, wave_lanes: u32, numthreads: [u32; 3], group: [u32; 3], user: &[u32]) -> Result<Vec<Wave>, String> {
    let n_user = (rsrc2 >> 1 & 31) as usize;
    if user.len() > n_user {
        return refuse(format!("{} user registers given, the program takes {n_user}", user.len()));
    }
    let [nx, ny, nz] = numthreads;
    let total = nx * ny * nz;
    let waves = total.div_ceil(wave_lanes);
    let tid_cnt = rsrc2 >> 11 & 3;
    (0..waves)
        .map(|k| {
            let mut w = Wave::new(wave_lanes);
            // inferred: M0 at launch does not limit LDS (the programs use LDS without setting
            // it; 3.6.1's MIN(lds_size, m0) then is the allocation alone).
            w.s[M0 as usize] = u32::MAX;
            for (r, &v) in user.iter().enumerate() {
                w.s[r] = v;
            }
            let mut r = n_user;
            for d in 0..3 {
                if rsrc2 >> (7 + d) & 1 == 1 {
                    w.s[r] = group[d];
                    r += 1;
                }
            }
            if rsrc2 >> 10 & 1 == 1 {
                // {first_wave 31, wave_id_in_group 24:20, ordered_append_term 17:6, size 5:0}
                w.s[r] = ((k == 0) as u32) << 31 | k << 20 | waves & 63;
                r += 1;
            }
            if rsrc2 & 1 == 1 {
                w.s[r] = 0; // scratch offset: scratch is per lane here
            }
            let mut exec = 0u64;
            for lane in 0..wave_lanes {
                let t = k * wave_lanes + lane;
                if t >= total {
                    continue;
                }
                exec |= 1 << lane;
                let (x, y, z) = (t % nx, t / nx % ny, t / (nx * ny));
                w.v[0][lane as usize] = x;
                if tid_cnt >= 1 {
                    w.v[1][lane as usize] = y;
                }
                if tid_cnt >= 2 {
                    w.v[2][lane as usize] = z;
                }
            }
            w.set_mask(EXEC, exec);
            Ok(w)
        })
        .collect()
}

#[cfg(test)]
#[path = "group_tests.rs"]
mod tests;

/// A mesh (ES+GS) group's waves as the console launches them (3.12.2, page 24): s0 and s1 the
/// user data address, s2 the ordered wave id, s3 {TGsize 31:28, WaveInSubgroup 27:24, GSWaveID
/// 23:16, GSPrimCount 15:8, ESVertCount 7:0}, user data after; EXEC a dummy non-zero value the
/// program replaces (3.12.1 table 6). `user` holds s0.. as the layout places them (its tables
/// from s16); s2 and s3 are set here.
/// inferred (lane G's reading of the programs, lane B's): the waves are 64 lanes; GSWaveID, the
/// counts and s2 are 0 (the programs take their counts from their records); v5 holds the
/// group's first thread number, group x threads; EXEC is every lane.
pub fn mesh_waves(wave_lanes: u32, threads: u32, group: u32, user: &[u32]) -> Result<Vec<Wave>, String> {
    let waves = threads.div_ceil(wave_lanes);
    if waves > 15 {
        return refuse(format!("{waves} waves in a mesh group (TGsize holds 4 bits)"));
    }
    Ok((0..waves)
        .map(|k| {
            let mut w = Wave::new(wave_lanes);
            w.s[M0 as usize] = u32::MAX;
            for (r, &v) in user.iter().enumerate() {
                w.s[r] = v;
            }
            w.s[2] = 0;
            w.s[3] = waves << 28 | k << 24;
            for lane in 0..wave_lanes as usize {
                w.v[5][lane] = group * threads;
            }
            w.set_mask(EXEC, if wave_lanes == 64 { u64::MAX } else { u32::MAX as u64 });
            w
        })
        .collect())
}

/// A mesh group's outputs in the shape the PC mesh shader writes them (lane G's ngg/emit.rs):
/// the GS-alloc counts, each vertex's position (export 12) and parameters (32 + n as ATTR n,
/// components outside the export's EN mask 0), each primitive's three indices (export 20, word
/// bits 9:0, 19:10, 29:20, X-595) and its cull bit 31. Raw bits; vertex and primitive k are
/// group thread k (wave * wave lanes + lane).
#[derive(Debug, Default, PartialEq)]
pub struct MeshOut {
    pub verts: u32,
    pub prims: u32,
    pub pos: Vec<[u32; 4]>,
    pub params: std::collections::BTreeMap<u32, Vec<[u32; 4]>>,
    pub tris: Vec<([u32; 3], bool)>,
}

/// `g`'s outputs (`MeshOut`). Refused: no GS alloc, waves asking different counts, a
/// compressed export, or a vertex or primitive below its count that no lane exported.
pub fn mesh_outputs(g: &GroupDone) -> Result<MeshOut, String> {
    let (verts, prims) = match g.gs_alloc.as_slice() {
        [] => return refuse("the group sent no GS alloc"),
        [(_, v, p), rest @ ..] if rest.iter().all(|x| (x.1, x.2) == (*v, *p)) => (*v, *p),
        _ => return refuse("waves of the group asked different GS-alloc counts"),
    };
    let mut o = MeshOut { verts, prims, pos: vec![[0; 4]; verts as usize], tris: vec![([0; 3], false); prims as usize], ..Default::default() };
    let (mut have_pos, mut have_tri) = (vec![false; verts as usize], vec![false; prims as usize]);
    let mut have_par: std::collections::BTreeMap<u32, Vec<bool>> = Default::default();
    for (k, d) in g.waves.iter().enumerate() {
        let lanes = d.wave.lanes as usize;
        for e in &d.exports {
            if !(e.target == 12 || e.target == 20 || (32..64).contains(&e.target)) {
                continue;
            }
            if e.compr {
                return refuse(format!("a compressed export to target {}", e.target));
            }
            for lane in (0..lanes).filter(|l| e.exec >> l & 1 == 1) {
                let i = k * lanes + lane;
                // Components outside EN are not written: 0 (as the PC side's unset fields).
                let x: [u32; 4] = std::array::from_fn(|c| if e.en >> c & 1 == 1 { e.data[lane][c] } else { 0 });
                match e.target {
                    12 if i < verts as usize => (o.pos[i], have_pos[i]) = (x, true),
                    20 if i < prims as usize => {
                        let w = e.data[lane][0];
                        (o.tris[i], have_tri[i]) = (([w & 0x3ff, w >> 10 & 0x3ff, w >> 20 & 0x3ff], w >> 31 != 0), true);
                    }
                    t @ 32..=63 if i < verts as usize => {
                        let n = t - 32;
                        o.params.entry(n).or_insert_with(|| vec![[0; 4]; verts as usize])[i] = x;
                        have_par.entry(n).or_insert_with(|| vec![false; verts as usize])[i] = true;
                    }
                    _ => {}
                }
            }
        }
    }
    if let Some(i) = have_pos.iter().position(|h| !h) {
        return refuse(format!("vertex {i} of {verts} has no position export"));
    }
    if let Some(i) = have_tri.iter().position(|h| !h) {
        return refuse(format!("primitive {i} of {prims} has no primitive export"));
    }
    if let Some((n, i)) = have_par.iter().find_map(|(n, h)| h.iter().position(|h| !h).map(|i| (n, i))) {
        return refuse(format!("vertex {i} of {verts} has no export of parameter {n}"));
    }
    Ok(o)
}
