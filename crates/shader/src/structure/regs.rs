//! Every register an instruction reads and writes, for liveness (lane F's regions, the
//! lifter): scalar and special registers by operand code (`sin::reads`/`sin::writes`), vector
//! registers as 256 + n. Field positions from the RDNA 2 guide's microcode formats (13.3-13.7).
//! Where a count depends on more than the instruction (image address counts), it errs on the
//! side of more reads.

use crate::isa::{Enc, Inst};

pub type Reg = u32;
const V: u32 = 256;

fn width(name: &str) -> u32 {
    if ["x4", "xyzw", "b128", "dwordx4"].iter().any(|p| name.contains(p)) {
        4
    } else if ["x3", "xyz", "b96"].iter().any(|p| name.contains(p)) {
        3
    } else if ["x2", "xy", "b64", "u64", "i64", "f64"].iter().any(|p| name.contains(p)) {
        2
    } else {
        1
    }
}

/// (reads, writes) of one instruction.
pub fn regs(i: &Inst) -> (Vec<Reg>, Vec<Reg>) {
    let mut r: Vec<Reg> = crate::sin::reads(i);
    let mut w: Vec<Reg> = crate::sin::writes(i);
    let n = i.name().unwrap_or("");
    let vr = |r: &mut Vec<Reg>, base: u32, count: u32| r.extend((0..count).map(|k| V + base + k));
    match i.enc {
        Enc::Vop1 | Enc::Vop2 | Enc::Vopc | Enc::Vop3 | Enc::Vop3p => {
            let (a, b) = crate::mask::vgprs(i);
            r.extend(a.iter().map(|x| V + x));
            w.extend(b.iter().map(|x| V + x));
            // Accumulating forms read their destination.
            if n.starts_with("v_fmac") || n.starts_with("v_mac") || n.starts_with("v_dot2c") || n.starts_with("v_dot4c") || n.starts_with("v_pk_fmac") || n == "v_writelane_b32" {
                r.extend(b.iter().map(|x| V + x));
            }
        }
        Enc::Vintrp => {
            // V_INTERP_MOV_F32's VSRC selects a parameter, not a register.
            if n != "v_interp_mov_f32" {
                vr(&mut r, i.f(7, 0), 1);
            }
            vr(&mut w, i.f(25, 18), 1);
            if n == "v_interp_p2_f32" {
                vr(&mut r, i.f(25, 18), 1);
            }
        }
        Enc::Ds => {
            let k = width(n).max(if n.contains("2st64_b64") || n.contains("2_b64") { 2 } else { 1 });
            let two = n.contains("write2") || n.contains("wrxchg2") || n.contains("cmpst") || n.contains("mskor") || n.contains("condxchg");
            let loads = n.contains("read") || n.contains("_rtn") || n.contains("load") || n.contains("swizzle") || n.contains("permute") || n.contains("consume") || n.contains("append");
            if !n.contains("addtid") && !n.contains("consume") && !n.contains("append") {
                vr(&mut r, i.f(39, 32), 1);
            }
            if !(n.contains("read") || n.contains("consume") || n.contains("append")) {
                vr(&mut r, i.f(47, 40), k);
                if two {
                    vr(&mut r, i.f(55, 48), k);
                }
            }
            if loads || i.name().is_none() {
                let out = if n.contains("read2") { 2 * k } else { k };
                vr(&mut w, i.f(63, 56), out);
            }
        }
        Enc::Mubuf | Enc::Mtbuf => {
            let k = width(n);
            let addrs = i.f(12, 12) + i.f(13, 13);
            vr(&mut r, i.f(39, 32), addrs);
            let data = i.f(47, 40);
            if n.contains("load") {
                vr(&mut w, data, k);
            } else if n.contains("atomic") {
                vr(&mut r, data, if n.contains("cmpswap") { 2 * k } else { k });
                if i.f(14, 14) == 1 {
                    vr(&mut w, data, k);
                }
            } else if n.contains("store") {
                vr(&mut r, data, k);
            }
        }
        Enc::Mimg => {
            let dmask = i.f(11, 8).count_ones().max(1);
            let data = i.f(47, 40);
            // Addresses: NSA lists each register in the extra dwords; else a run from vaddr.
            if i.f(2, 1) != 0 {
                vr(&mut r, i.f(39, 32), 1);
                for &extra in &i.w[2..] {
                    for b in 0..4 {
                        r.push(V + (extra >> (b * 8) & 0xff));
                    }
                }
            } else {
                let count = if n.contains("bvh64") { 12 } else if n.contains("bvh") { 11 } else if n.contains("_d") { 9 } else { 4 };
                vr(&mut r, i.f(39, 32), count);
            }
            if n.contains("store") {
                vr(&mut r, data, dmask);
            } else if n.contains("atomic") {
                vr(&mut r, data, if n.contains("cmpswap") { 2 } else { 1 } * dmask.min(2));
                // MIMG GLC (bit 13): the atomic returns the old value.
                if i.f(13, 13) == 1 {
                    vr(&mut w, data, dmask);
                }
            } else {
                let out = if n.contains("gather") || n.contains("bvh") { 4 } else { dmask };
                vr(&mut w, data, out);
            }
        }
        Enc::Flat | Enc::Global | Enc::Scratch => {
            let k = width(n);
            let saddr_off = i.f(54, 48) == 0x7d || i.f(54, 48) == 0x7f;
            let addrs = match i.enc {
                Enc::Flat => 2,
                Enc::Global if saddr_off => 2,
                _ => 1,
            };
            vr(&mut r, i.f(39, 32), addrs);
            if n.contains("load") {
                vr(&mut w, i.f(63, 56), k);
            } else if n.contains("atomic") {
                vr(&mut r, i.f(47, 40), if n.contains("cmpswap") { 2 * k } else { k });
                if i.f(16, 16) == 1 {
                    vr(&mut w, i.f(63, 56), k);
                }
            } else if n.contains("store") {
                vr(&mut r, i.f(47, 40), k);
            }
        }
        Enc::Exp => {
            let en = i.f(3, 0);
            let compr = i.f(10, 10) == 1;
            let fields = [i.f(39, 32), i.f(47, 40), i.f(55, 48), i.f(63, 56)];
            for (k, f) in fields.into_iter().enumerate() {
                let on = if compr { k < 2 && en >> (k * 2) & 3 != 0 } else { en >> k & 1 == 1 };
                if on {
                    r.push(V + f);
                }
            }
        }
        _ => {}
    }
    // Implicit operands: scc (certain writes only, so liveness never loses a read), vcc as
    // VOP2 carry/select input and V_DIV_FMAS's input, the vcc branches; V_CMPX (VOPC
    // encoding) writes exec only (guide table 23). Exec itself is left to the structurer.
    if super::thread::reads_scc(i) {
        r.push(super::ops::SCC);
    }
    if super::thread::writes_scc(i) {
        w.push(super::ops::SCC);
    }
    let vcc = [super::ops::VCC, super::ops::VCC + 1];
    let vop2_vcc = i.enc == Enc::Vop2 && matches!(n, "v_cndmask_b32" | "v_add_co_ci_u32" | "v_sub_co_ci_u32" | "v_subrev_co_ci_u32");
    if vop2_vcc || n.starts_with("v_div_fmas") || i.enc == Enc::Sopp && matches!(i.op, super::ops::VCCZ | super::ops::VCCNZ) {
        r.extend(vcc);
    }
    if i.enc == Enc::Vop3 && matches!(n, "v_cndmask_b32" | "v_add_co_ci_u32" | "v_sub_co_ci_u32" | "v_subrev_co_ci_u32") {
        // The 64-bit mask source (src2) names a pair.
        let c = i.f(58, 50);
        if c < 106 {
            r.push(c + 1);
        }
    }
    if i.enc == Enc::Vopc {
        // The mask goes where the structurer's compare says (SDWA may name an SGPR pair).
        w.retain(|x| !vcc.contains(x));
        if let Some((false, d)) = super::ops::vcmp(i) {
            w.extend([d, d + 1]);
        }
    }
    r.sort();
    r.dedup();
    w.sort();
    w.dedup();
    (r, w)
}
