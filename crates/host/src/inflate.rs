//! zlib (RFC 1950) and DEFLATE (RFC 1951) decoding, written from the two documents (lane E's
//! `stream::inflate`, moved here as the one inflate of the workspace).
//! The destination is the caller's: a request knows its decoded size.

use std::fmt;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Error(pub &'static str);

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "inflate: {}", self.0)
    }
}

/// A zlib stream into `dst`. Returns (bytes of `src` used, bytes written). The Adler-32
/// trailer is checked; a preset dictionary is refused (no request carries one).
pub fn zlib(src: &[u8], dst: &mut [u8]) -> Result<(usize, usize), Error> {
    if src.len() < 2 {
        return Err(Error("no zlib header"));
    }
    let (cmf, flg) = (src[0], src[1]);
    if cmf & 15 != 8 || cmf >> 4 > 7 || (u16::from(cmf) << 8 | u16::from(flg)) % 31 != 0 {
        return Err(Error("not a zlib header"));
    }
    if flg & 0x20 != 0 {
        return Err(Error("preset dictionary"));
    }
    let (used, out) = inflate(&src[2..], dst)?;
    let end = 2 + used;
    let Some(trailer) = src.get(end..end + 4) else {
        return Err(Error("no Adler-32 trailer"));
    };
    if u32::from_be_bytes(trailer.try_into().unwrap()) != adler32(&dst[..out]) {
        return Err(Error("Adler-32 mismatch"));
    }
    Ok((end + 4, out))
}

pub fn adler32(data: &[u8]) -> u32 {
    let (mut a, mut b) = (1u32, 0u32);
    // 5552 is the most bytes before b can pass 2^32 (RFC 1950, section 9).
    for chunk in data.chunks(5552) {
        for &x in chunk {
            a += u32::from(x);
            b += a;
        }
        a %= 65521;
        b %= 65521;
    }
    b << 16 | a
}

const LEN_BASE: [u16; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131,
    163, 195, 227, 258,
];
const LEN_EXTRA: [u8; 29] = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0];
const DIST_BASE: [u16; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
    2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
];
const DIST_EXTRA: [u8; 30] = [0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13];
const CLEN_ORDER: [usize; 19] = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];

/// Bits read LSB first (RFC 1951, 3.1.1). Past the end it reads zeros and counts them, so a
/// short stream is found once at the end instead of at every refill.
struct Bits<'a> {
    src: &'a [u8],
    pos: usize,
    buf: u64,
    n: u32,
}

impl Bits<'_> {
    #[inline(always)]
    fn refill(&mut self) {
        if self.pos + 8 <= self.src.len() {
            let w = u64::from_le_bytes(self.src[self.pos..self.pos + 8].try_into().unwrap());
            self.buf |= w << self.n;
            self.pos += ((63 - self.n) / 8) as usize;
            self.n |= 56;
        } else {
            while self.n <= 56 {
                let b = self.src.get(self.pos).copied().unwrap_or(0);
                self.buf |= u64::from(b) << self.n;
                self.pos += 1;
                self.n += 8;
            }
        }
    }
    #[inline(always)]
    fn take(&mut self, k: u32) -> u32 {
        let v = (self.buf & ((1u64 << k) - 1)) as u32;
        self.buf >>= k;
        self.n -= k;
        v
    }
    /// Bytes of `src` used so far (whole bytes still in the buffer are given back).
    fn used(&self) -> usize {
        self.pos - (self.n / 8) as usize
    }
    fn overrun(&self) -> bool {
        self.used() > self.src.len()
    }
}

const PRIMARY: u32 = 10;

/// A two-level decoding table over reversed codes: 2^10 entries, then a subtable per
/// 10-bit prefix of the longer codes. Entry: symbol << 16 | length; a subtable link has bit 5
/// set, its offset << 16 and its index bits in the low 5. 0 is no code.
struct Table(Vec<u32>);

impl Table {
    fn new() -> Self {
        Table(Vec::with_capacity(1 << 13))
    }

    fn build(&mut self, lens: &[u8]) -> Result<(), Error> {
        let mut count = [0u16; 16];
        for &l in lens {
            count[usize::from(l)] += 1;
        }
        count[0] = 0;
        let mut left = 1i32;
        for c in &count[1..] {
            left = (left << 1) - i32::from(*c);
            if left < 0 {
                return Err(Error("over-subscribed code"));
            }
        }
        let max = (1..16).rev().find(|&l| count[l] != 0).unwrap_or(0) as u32;
        let mut next = [0u32; 16];
        let mut code = 0u32;
        for l in 1..16 {
            code = (code + u32::from(count[l - 1])) << 1;
            next[l] = code;
        }
        let t = &mut self.0;
        t.clear();
        t.resize(1 << PRIMARY, 0);
        let sub_bits = max.saturating_sub(PRIMARY);
        for (sym, &l) in lens.iter().enumerate() {
            let l = u32::from(l);
            if l == 0 {
                continue;
            }
            let r = next[l as usize].reverse_bits() >> (32 - l);
            next[l as usize] += 1;
            let e = (sym as u32) << 16 | l;
            if l <= PRIMARY {
                for k in 0..1u32 << (PRIMARY - l) {
                    t[(r | k << l) as usize] = e;
                }
            } else {
                let p = (r & ((1 << PRIMARY) - 1)) as usize;
                if t[p] & 32 == 0 {
                    let off = t.len() as u32;
                    t.resize(t.len() + (1 << sub_bits), 0);
                    t[p] = off << 16 | 32 | sub_bits;
                }
                let off = t[p] >> 16;
                let rr = r >> PRIMARY;
                for k in 0..1u32 << (max - l) {
                    t[(off + (rr | k << (l - PRIMARY))) as usize] = e;
                }
            }
        }
        Ok(())
    }

    #[inline(always)]
    fn decode(&self, b: &mut Bits) -> Result<u32, Error> {
        let mut e = self.0[(b.buf & ((1 << PRIMARY) - 1)) as usize];
        if e & 32 != 0 {
            let idx = (e >> 16) + ((b.buf >> PRIMARY) as u32 & ((1 << (e & 31)) - 1));
            e = self.0[idx as usize];
        }
        let l = e & 31;
        if l == 0 {
            return Err(Error("invalid code"));
        }
        b.take(l);
        Ok(e >> 16)
    }
}

/// Raw DEFLATE into `dst`. Returns (bytes of `src` used, bytes written).
pub fn inflate(src: &[u8], dst: &mut [u8]) -> Result<(usize, usize), Error> {
    let mut b = Bits { src, pos: 0, buf: 0, n: 0 };
    let mut out = 0usize;
    let (mut lit, mut dist, mut clen) = (Table::new(), Table::new(), Table::new());
    let mut lens = [0u8; 320];
    loop {
        b.refill();
        let last = b.take(1);
        match b.take(2) {
            0 => {
                b.take(b.n % 8);
                let at = b.used();
                b.buf = 0;
                b.n = 0;
                let Some(h) = src.get(at..at + 4) else {
                    return Err(Error("input ends early"));
                };
                let len = usize::from(u16::from_le_bytes([h[0], h[1]]));
                if u16::from_le_bytes([h[2], h[3]]) != !(len as u16) {
                    return Err(Error("stored length check"));
                }
                let Some(data) = src.get(at + 4..at + 4 + len) else {
                    return Err(Error("input ends early"));
                };
                let Some(to) = dst.get_mut(out..out + len) else {
                    return Err(Error("output larger than the destination"));
                };
                to.copy_from_slice(data);
                out += len;
                b.pos = at + 4 + len;
            }
            1 => {
                lens[..288].fill(8);
                lens[144..256].fill(9);
                lens[256..280].fill(7);
                lit.build(&lens[..288])?;
                lens[..30].fill(5);
                dist.build(&lens[..30])?;
                out = codes(&mut b, &lit, &dist, dst, out)?;
            }
            2 => {
                let hlit = b.take(5) as usize + 257;
                let hdist = b.take(5) as usize + 1;
                let hclen = b.take(4) as usize + 4;
                let mut cl = [0u8; 19];
                for &k in &CLEN_ORDER[..hclen] {
                    b.refill();
                    cl[k] = b.take(3) as u8;
                }
                clen.build(&cl)?;
                let mut i = 0;
                while i < hlit + hdist {
                    b.refill();
                    let sym = clen.decode(&mut b)?;
                    let (v, rep) = match sym {
                        0..=15 => (sym as u8, 1),
                        16 => {
                            if i == 0 {
                                return Err(Error("repeat with no length before it"));
                            }
                            (lens[i - 1], 3 + b.take(2) as usize)
                        }
                        17 => (0, 3 + b.take(3) as usize),
                        _ => (0, 11 + b.take(7) as usize),
                    };
                    if i + rep > hlit + hdist {
                        return Err(Error("code lengths run past their count"));
                    }
                    lens[i..i + rep].fill(v);
                    i += rep;
                }
                if lens[256] == 0 {
                    return Err(Error("no end-of-block code"));
                }
                lit.build(&lens[..hlit])?;
                dist.build(&lens[hlit..hlit + hdist])?;
                out = codes(&mut b, &lit, &dist, dst, out)?;
            }
            _ => return Err(Error("reserved block type")),
        }
        if b.overrun() {
            return Err(Error("input ends early"));
        }
        if last == 1 {
            return Ok((b.used(), out));
        }
    }
}

/// One compressed block's symbols up to its end code.
fn codes(b: &mut Bits, lit: &Table, dist: &Table, dst: &mut [u8], mut out: usize) -> Result<usize, Error> {
    loop {
        // One refill covers a length/distance pair: at most 15 + 5 + 15 + 13 bits.
        b.refill();
        let sym = lit.decode(b)?;
        if sym < 256 {
            let Some(d) = dst.get_mut(out) else {
                return Err(Error("output larger than the destination"));
            };
            *d = sym as u8;
            out += 1;
            continue;
        }
        if sym == 256 {
            return Ok(out);
        }
        let k = (sym - 257) as usize;
        if k >= 29 {
            return Err(Error("invalid length code"));
        }
        let len = usize::from(LEN_BASE[k]) + b.take(u32::from(LEN_EXTRA[k])) as usize;
        let k = dist.decode(b)? as usize;
        if k >= 30 {
            return Err(Error("invalid distance code"));
        }
        let d = usize::from(DIST_BASE[k]) + b.take(u32::from(DIST_EXTRA[k])) as usize;
        if d > out {
            return Err(Error("distance before the output's start"));
        }
        if out + len > dst.len() {
            return Err(Error("output larger than the destination"));
        }
        let from = out - d;
        if d >= len {
            dst.copy_within(from..from + len, out);
        } else {
            // Overlapping: the copy repeats the last d bytes.
            for i in 0..len {
                dst[out + i] = dst[from + i];
            }
        }
        out += len;
        if b.overrun() {
            return Err(Error("input ends early"));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn known_streams() {
        // zlib of "" and of "hello" (RFC 1950 checksums: 1 and 0x062c0215).
        let mut d = [0u8; 16];
        assert_eq!(zlib(&[0x78, 0x9c, 0x03, 0x00, 0, 0, 0, 1], &mut d), Ok((8, 0)));
        let hello = [0x78, 0x9c, 0xcb, 0x48, 0xcd, 0xc9, 0xc9, 0x07, 0x00, 0x06, 0x2c, 0x02, 0x15];
        assert_eq!(zlib(&hello, &mut d), Ok((13, 5)));
        assert_eq!(&d[..5], b"hello");
        let mut bad = hello;
        bad[12] ^= 1;
        assert_eq!(zlib(&bad, &mut d), Err(Error("Adler-32 mismatch")));
        assert!(zlib(&hello[..8], &mut d).is_err());
        assert!(zlib(&hello, &mut d[..4]).is_err());
    }

    /// Fixed-code blocks with literals and an overlapping match, written by a small encoder
    /// of the RFC's fixed codes; two stored blocks around them.
    #[test]
    fn stored_and_fixed_blocks() {
        struct W(Vec<u8>, u64, u32);
        impl W {
            fn put(&mut self, v: u32, n: u32) {
                self.1 |= u64::from(v) << self.2;
                self.2 += n;
                while self.2 >= 8 {
                    self.0.push(self.1 as u8);
                    self.1 >>= 8;
                    self.2 -= 8;
                }
            }
            /// A Huffman code goes MSB first.
            fn code(&mut self, c: u32, n: u32) {
                self.put(c.reverse_bits() >> (32 - n), n);
            }
            fn align(&mut self) {
                if self.2 > 0 {
                    self.put(0, 8 - self.2);
                }
            }
        }
        let mut w = W(Vec::new(), 0, 0);
        // Stored "ab".
        w.put(0, 1);
        w.put(0, 2);
        w.align();
        w.0.extend_from_slice(&[2, 0, 0xfd, 0xff, b'a', b'b']);
        // Fixed: 'x' (0x30 + 0x78, 8 bits), then length 10 at distance 1, then end.
        w.put(0, 1);
        w.put(1, 2);
        w.code(0x30 + u32::from(b'x'), 8);
        w.code(264 - 256, 7); // length code 264: 10, no extra bits
        w.code(0, 5); // distance code 0: 1
        w.code(0, 7); // end of block
        // Stored, last, empty.
        w.put(1, 1);
        w.put(0, 2);
        w.align();
        w.0.extend_from_slice(&[0, 0, 0xff, 0xff]);
        let mut d = [0u8; 32];
        let (used, n) = inflate(&w.0, &mut d).unwrap();
        assert_eq!((used, &d[..n]), (w.0.len(), &b"abxxxxxxxxxxx"[..]));
    }

    #[test]
    fn noise_never_panics() {
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        let mut d = vec![0u8; 4096];
        for round in 0..2000 {
            let src: Vec<u8> = (0..round % 300)
                .map(|_| {
                    seed ^= seed << 13;
                    seed ^= seed >> 7;
                    seed ^= seed << 17;
                    seed as u8
                })
                .collect();
            let _ = inflate(&src, &mut d);
        }
    }
}
