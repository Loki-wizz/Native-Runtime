//! Decoder for the console GPU family's machine code (RDNA 2), from AMD's published reference
//! guide, chapter 13 (microcode formats). One decoded stream, shared by the census, the lifter
//! and the walks.

use crate::isa_ops as ops;
use std::collections::HashMap;
use std::sync::OnceLock;

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, PartialOrd, Ord)]
pub enum Enc {
    Sop2,
    Sopk,
    Sop1,
    Sopc,
    Sopp,
    Smem,
    Vop2,
    Vop1,
    Vopc,
    Vop3,
    Vop3p,
    Vintrp,
    Ds,
    Mtbuf,
    Mubuf,
    Mimg,
    Flat,
    Global,
    Scratch,
    Exp,
}

/// Extra dword after a VOP1/VOP2/VOPC word (source 0 code 249, 250, 233 or 234).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, PartialOrd, Ord)]
pub enum Ext {
    None,
    Sdwa,
    Dpp16,
    Dpp8,
}

#[derive(Clone, Debug)]
pub struct Inst {
    /// Byte offset in the program.
    pub off: u32,
    pub enc: Enc,
    pub op: u16,
    /// The instruction's dwords (base words, then extension, literal or extra addresses).
    pub w: Vec<u32>,
    pub ext: Ext,
    pub lit: Option<u32>,
    /// Reached only through a computed jump (see `decode`).
    pub via_pc: bool,
}

impl Inst {
    pub fn w64(&self) -> u64 {
        self.w[0] as u64 | (*self.w.get(1).unwrap_or(&0) as u64) << 32
    }
    /// Bits [hi:lo] of the first two dwords.
    pub fn f(&self, hi: u32, lo: u32) -> u32 {
        ((self.w64() >> lo) & ((1u64 << (hi - lo + 1)) - 1)) as u32
    }
    pub fn name(&self) -> Option<&'static str> {
        name(self.enc, self.op)
    }
    pub fn len(&self) -> u32 {
        self.w.len() as u32 * 4
    }
    /// Target of a SOPP branch, as a byte offset.
    pub fn branch_target(&self) -> Option<u32> {
        (self.enc == Enc::Sopp && (2..=9).contains(&self.op) || self.enc == Enc::Sopp && (23..=26).contains(&self.op))
            .then(|| (self.off as i64 + 4 + (self.w[0] as u16 as i16 as i64) * 4) as u32)
    }
}

fn table(s: &'static str) -> HashMap<u16, &'static str> {
    s.split(',')
        .map(|p| {
            let (n, name) = p.split_once(' ').unwrap();
            (n.parse().unwrap(), name)
        })
        .collect()
}

struct Tables(Vec<(Enc, HashMap<u16, &'static str>)>);

fn tables() -> &'static Tables {
    static T: OnceLock<Tables> = OnceLock::new();
    T.get_or_init(|| {
        use Enc::*;
        let mut v3 = table(ops::VOP3);
        v3.extend(table(ops::VOP3_RDNA1));
        let mut v2 = table(ops::VOP2);
        v2.extend(table(ops::VOP2_RDNA1));
        for (k, n) in table(ops::VOPC) {
            v3.insert(k, n);
        }
        for (&k, &n) in &v2 {
            v3.insert(256 + k, n);
        }
        for (k, n) in table(ops::VOP1) {
            v3.insert(384 + k, n);
        }
        Tables(vec![
            (Sop2, table(ops::SOP2)),
            (Sopk, table(ops::SOPK)),
            (Sop1, table(ops::SOP1)),
            (Sopc, table(ops::SOPC)),
            (Sopp, table(ops::SOPP)),
            (Smem, table(ops::SMEM)),
            (Vop2, v2),
            (Vop1, table(ops::VOP1)),
            (Vopc, table(ops::VOPC)),
            (Vop3, v3),
            (Vop3p, table(ops::VOP3P)),
            (Vintrp, table(ops::VINTRP)),
            // DS 26 and 28 are GDS semaphores in the RDNA 2 guide (DS_GWS_SEMA_V, DS_GWS_SEMA_P),
            // but the console's walk programs use them as per-lane LDS operations (address and
            // data registers; lane F, lane/f-rt 48eb71f). Their console meaning is undocumented,
            // like op 90, so they carry no name and nothing emits them as semaphores.
            (Ds, { let mut t = table(ops::DS); t.remove(&26); t.remove(&28); t }),
            (Mtbuf, table(ops::MTBUF)),
            (Mubuf, table(ops::MUBUF)),
            (Mimg, table(ops::MIMG)),
            (Flat, table(ops::FLAT)),
            (Global, table(ops::GLOBAL)),
            (Scratch, table(ops::SCRATCH)),
            (Exp, [(0u16, "exp")].into_iter().collect()),
        ])
    })
}

pub fn name(e: Enc, op: u16) -> Option<&'static str> {
    // The tables as flat arrays by encoding and opcode (lane B: the structurer asks this per
    // lane per instruction; a hash lookup per call dominated its checks).
    static FLAT: OnceLock<Vec<Vec<Option<&'static str>>>> = OnceLock::new();
    let flat = FLAT.get_or_init(|| {
        let mut f = vec![Vec::new(); Enc::Exp as usize + 1];
        for (enc, t) in &tables().0 {
            let v = &mut f[*enc as usize];
            for (&k, &n) in t {
                if v.len() <= k as usize {
                    v.resize(k as usize + 1, None);
                }
                v[k as usize] = Some(n);
            }
        }
        f
    });
    flat[e as usize].get(op as usize).copied().flatten()
}

#[derive(Debug)]
pub struct DecodeError {
    pub off: u32,
    pub word: u32,
    pub why: &'static str,
}

pub const LITERAL: u32 = 255;
pub const S_CODE_END: u32 = 0xbf9f_0000;

fn words(code: &[u8]) -> Vec<u32> {
    code.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect()
}

/// Where the instructions end: the first `s_code_end` (padding; never an instruction of a
/// program's body). The blob may carry data after that padding: see `trailer`.
fn code_end(words: &[u32]) -> usize {
    words.iter().position(|&w| w == S_CODE_END).unwrap_or(words.len())
}

/// The non-padding words after the code's padding (the blob's trailer).
pub fn trailer(code: &[u8]) -> Vec<u32> {
    let w = words(code);
    w[code_end(&w)..].iter().copied().filter(|&x| x != S_CODE_END).collect()
}

fn stops(i: &Inst) -> bool {
    i.enc == Enc::Sopp && matches!(i.op, 1 | 2 | 27 | 30) || i.enc == Enc::Sop1 && i.op == 32
}

fn walk(words: &[u32], seen: &mut [bool], out: &mut Vec<Inst>, mut work: Vec<usize>, via_pc: bool) -> Result<(), DecodeError> {
    let end = seen.len();
    while let Some(mut i) = work.pop() {
        while i < end && !seen[i] {
            let mut ins = one(&words[..end], i)?;
            ins.via_pc = via_pc;
            for k in i..i + ins.w.len() {
                if seen[k] {
                    return Err(DecodeError { off: k as u32 * 4, word: words[k], why: "paths overlap mid-instruction" });
                }
                seen[k] = true;
            }
            if let Some(t) = ins.branch_target() {
                work.push(t as usize / 4);
            }
            let stop = stops(&ins);
            i += ins.w.len();
            out.push(ins);
            if stop {
                break;
            }
        }
        if i > end {
            return Err(DecodeError { off: end as u32 * 4, word: 0, why: "a path runs into the padding" });
        }
    }
    Ok(())
}

/// Decode every instruction reachable from the entry: straight on, and to each branch target,
/// up to the program's `s_code_end` padding. Words no path reaches are data (the programs keep
/// constant tables after their last `s_endpgm` and read them pc-relative). A program that
/// jumps by computed pc (`s_setpc_b64`, `s_swappc_b64`) can reach code no branch names (jump
/// tables of `s_branch`es after an `s_endpgm`): there each unreached range is decoded straight
/// on, and its longest prefix that decodes and ends in a jump or `s_endpgm` is taken as code
/// (`via_pc`), the rest as data, until nothing changes. An encoding or opcode the guides do not
/// name on a reached path is an error, never skipped. Sorted by offset.
pub fn decode(code: &[u8]) -> Result<Vec<Inst>, DecodeError> {
    let words = words(code);
    let end = code_end(&words);
    let mut seen = vec![false; end];
    let mut out = Vec::new();
    walk(&words, &mut seen, &mut out, vec![0], false)?;
    if out.iter().any(|i| i.enc == Enc::Sop1 && matches!(i.op, 32 | 33)) {
        loop {
            let mut seeds = Vec::new();
            let mut k = 0;
            while k < end {
                if seen[k] {
                    k += 1;
                    continue;
                }
                let (start, mut j, mut good) = (k, k, None);
                while j < end && !seen[j] {
                    match one(&words[..end], j) {
                        Ok(ins) if j + ins.w.len() <= end && (j..j + ins.w.len()).all(|x| !seen[x]) => {
                            j += ins.w.len();
                            if stops(&ins) {
                                good = Some(j);
                            }
                        }
                        _ => break,
                    }
                }
                if good.is_some() {
                    seeds.push(start);
                }
                k = j.max(start + 1);
                while k < end && !seen[k] && good.is_none() {
                    k += 1;
                }
            }
            if seeds.is_empty() {
                break;
            }
            walk(&words, &mut seen, &mut out, seeds, true)?;
        }
    }
    out.sort_by_key(|i| i.off);
    Ok(out)
}

/// Words between the entry and the padding that no path reaches (data).
pub fn data_words(code: &[u8], insts: &[Inst]) -> usize {
    code_end(&words(code)) - insts.iter().map(|i| i.w.len()).sum::<usize>()
}

fn one(words: &[u32], i: usize) -> Result<Inst, DecodeError> {
    use Enc::*;
    let w0 = words[i];
    let off = i as u32 * 4;
    let err = |why| DecodeError { off, word: w0, why };
    let (enc, op, base): (Enc, u16, usize) = if w0 >> 31 == 0 {
        match w0 >> 25 {
            0x3f => (Vop1, (w0 >> 9 & 0xff) as u16, 1),
            0x3e => (Vopc, (w0 >> 17 & 0xff) as u16, 1),
            _ => (Vop2, (w0 >> 25 & 0x3f) as u16, 1),
        }
    } else if w0 >> 30 == 0b10 {
        match w0 >> 23 {
            0x17d => (Sop1, (w0 >> 8 & 0xff) as u16, 1),
            0x17e => (Sopc, (w0 >> 16 & 0x7f) as u16, 1),
            0x17f => (Sopp, (w0 >> 16 & 0x7f) as u16, 1),
            _ if w0 >> 28 == 0b1011 => (Sopk, (w0 >> 23 & 0x1f) as u16, 1),
            _ => (Sop2, (w0 >> 23 & 0x7f) as u16, 1),
        }
    } else {
        let need2 = |e: Enc, op: u16| (e, op, 2usize);
        let w1 = *words.get(i + 1).ok_or_else(|| err("two-dword instruction at the end"))?;
        let w = w0 as u64 | (w1 as u64) << 32;
        match w0 >> 26 {
            0b111101 => need2(Smem, (w0 >> 18 & 0xff) as u16),
            0b110101 => need2(Vop3, (w0 >> 16 & 0x3ff) as u16),
            0b110011 => need2(Vop3p, (w0 >> 16 & 0x7f) as u16),
            0b110010 => (Vintrp, (w0 >> 16 & 3) as u16, 1),
            // DS: the guide's Table 94 gives GDS [16] and OP [24:17]; the programs only read as
            // LDS code one bit higher, GDS [17] and OP [25:18] (a write and a read of the same
            // address and offset across a barrier, lane B's finding): inferred, the table is off
            // by one.
            0b110110 => need2(Ds, (w0 >> 18 & 0xff) as u16),
            0b111010 => need2(Mtbuf, ((w >> 53 & 1) << 3 | (w >> 16 & 7)) as u16),
            0b111000 => need2(Mubuf, (w0 >> 18 & 0xff) as u16),
            0b111100 => need2(Mimg, ((w0 & 1) << 7 | (w0 >> 18 & 0x7f)) as u16),
            0b110111 => match w0 >> 14 & 3 {
                0 => need2(Flat, (w0 >> 18 & 0x7f) as u16),
                1 => need2(Scratch, (w0 >> 18 & 0x7f) as u16),
                2 => need2(Global, (w0 >> 18 & 0x7f) as u16),
                _ => return Err(err("flat segment 3")),
            },
            0b111110 => need2(Exp, 0),
            _ => return Err(err("unknown encoding")),
        }
    };
    // A DS instruction is always two dwords, so one the guides do not name can be sized and
    // stepped over: the census counts it as undocumented and the lifter refuses it.
    if name(enc, op).is_none() && enc != Ds {
        return Err(err("opcode the guide does not name"));
    }
    let mut n = base;
    let mut ext = Ext::None;
    let mut lit = false;
    match enc {
        Sop2 | Sopc => lit = (w0 & 0xff) == LITERAL || (w0 >> 8 & 0xff) == LITERAL,
        Sop1 => lit = (w0 & 0xff) == LITERAL,
        Sopk => lit = op == 21,
        Vop1 | Vop2 | Vopc => {
            match w0 & 0x1ff {
                249 => ext = Ext::Sdwa,
                250 => ext = Ext::Dpp16,
                233 | 234 => ext = Ext::Dpp8,
                LITERAL => lit = true,
                _ => {}
            }
            if enc == Vop2 && matches!(op, 32 | 33 | 44 | 45 | 55 | 56) {
                lit = true;
            }
            if ext != Ext::None {
                n += 1;
            }
        }
        Vop3 | Vop3p => {
            let w1 = words[i + 1];
            lit = [w1 & 0x1ff, w1 >> 9 & 0x1ff, w1 >> 18 & 0x1ff].contains(&LITERAL);
        }
        Mimg => n += (w0 >> 1 & 3) as usize,
        _ => {}
    }
    if lit {
        n += 1;
    }
    let w = words.get(i..i + n).ok_or_else(|| err("instruction runs past the end"))?.to_vec();
    let lit = lit.then(|| w[n - 1]);
    Ok(Inst { off, enc, op, w, ext, lit, via_pc: false })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fnv(s: &str) -> u32 {
        s.bytes().fold(0x811c_9dc5u32, |h, c| (h ^ c as u32).wrapping_mul(0x0100_0193))
    }

    // Hashes of each table as read from the guide's text (opcode tables 64-105, sorted,
    // "n name" joined by commas; VOP3 = 83 and 85 together), so a mistyped entry fails.
    #[test]
    fn opcode_tables_match_the_guide() {
        let want = [
            ("SOP2", ops::SOP2, 0x08d5143c), ("SOPK", ops::SOPK, 0x1aa1f731), ("SOP1", ops::SOP1, 0x0a01e52c),
            ("SOPC", ops::SOPC, 0x3057938f), ("SOPP", ops::SOPP, 0x5345b8c9), ("SMEM", ops::SMEM, 0xd8cc0e8d),
            ("VOP2", ops::VOP2, 0x5b59c8dc), ("VOP1", ops::VOP1, 0xc71845fc), ("VOPC", ops::VOPC, 0x711a3af5),
            ("VOP3", ops::VOP3, 0x65aa6b9c), ("VOP3P", ops::VOP3P, 0x176839c9), ("DS", ops::DS, 0xfe2df207),
            ("MTBUF", ops::MTBUF, 0x437f3e19), ("MUBUF", ops::MUBUF, 0x6e152065), ("MIMG", ops::MIMG, 0xb6bf4535),
            ("FLAT", ops::FLAT, 0xce262ab0), ("GLOBAL", ops::GLOBAL, 0xa396976a), ("SCRATCH", ops::SCRATCH, 0xea31a536),
        ];
        for (n, s, h) in want {
            assert_eq!(fnv(s), h, "table {n}");
        }
    }

    #[test]
    fn decodes_lengths_and_refuses_unknown_words() {
        // s_mov_b32 s0, literal ; v_add_f32 v0, v1, v2 (vop2) ; v_fma_f32 (vop3) ; s_endpgm ; pad
        let words = [0xbe80_03ffu32, 0x3f80_0000, 0x0600_0501, 0xd54b_0000, 0x0406_0501, 0xbf81_0000, S_CODE_END, S_CODE_END];
        let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let d = decode(&code).unwrap();
        let names: Vec<_> = d.iter().map(|i| i.name().unwrap()).collect();
        assert_eq!(names, ["s_mov_b32", "v_add_f32", "v_fma_f32", "s_endpgm"]);
        assert_eq!(d[0].lit, Some(0x3f80_0000));
        assert_eq!(d.iter().map(|i| i.off).collect::<Vec<_>>(), [0, 8, 12, 20]);
        let bad: Vec<u8> = [0xfc00_0000u32, 0].iter().flat_map(|w| w.to_le_bytes()).collect();
        assert!(decode(&bad).is_err());
    }
}
