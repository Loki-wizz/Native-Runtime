//! zlib (RFC 1950) and DEFLATE (RFC 1951) decoding, written from the RFCs.
//! ponytail: one bit at a time through canonical code tables; a table-driven decoder if
//! extraction time ever matters (it runs once, offline).

struct Bits<'a> {
    b: &'a [u8],
    pos: usize,
    bit: u32,
    n: u32,
}

impl<'a> Bits<'a> {
    fn need(&mut self, k: u32) -> Result<(), String> {
        while self.n < k {
            let byte = *self.b.get(self.pos).ok_or("inflate: input ends early")?;
            self.pos += 1;
            self.bit |= (byte as u32) << self.n;
            self.n += 8;
        }
        Ok(())
    }
    fn get(&mut self, k: u32) -> Result<u32, String> {
        if k == 0 {
            return Ok(0);
        }
        self.need(k)?;
        let v = self.bit & ((1u32 << k) - 1);
        self.bit >>= k;
        self.n -= k;
        Ok(v)
    }
}

/// Canonical Huffman code: counts per length and symbols in code order.
struct Code {
    count: [u16; 16],
    sym: Vec<u16>,
}

impl Code {
    fn new(lens: &[u8]) -> Code {
        let mut count = [0u16; 16];
        for &l in lens {
            count[l as usize] += 1;
        }
        count[0] = 0;
        let mut offs = [0u16; 16];
        for i in 1..16 {
            offs[i] = offs[i - 1] + count[i - 1];
        }
        let mut sym = vec![0u16; lens.len()];
        for (s, &l) in lens.iter().enumerate() {
            if l != 0 {
                sym[offs[l as usize] as usize] = s as u16;
                offs[l as usize] += 1;
            }
        }
        Code { count, sym }
    }
    fn decode(&self, b: &mut Bits) -> Result<u16, String> {
        let (mut code, mut first, mut index) = (0i32, 0i32, 0i32);
        for len in 1..16 {
            code |= b.get(1)? as i32;
            let count = self.count[len] as i32;
            if code - count < first {
                return Ok(self.sym[(index + code - first) as usize]);
            }
            index += count;
            first = (first + count) << 1;
            code <<= 1;
        }
        Err("inflate: bad code".into())
    }
}

const LBASE: [u16; 29] = [3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258];
const LEXT: [u8; 29] = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0];
const DBASE: [u16; 30] = [1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577];
const DEXT: [u8; 30] = [0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13];

/// Inflate one zlib stream (2-byte header, deflate data, Adler-32 checked).
pub fn zlib(input: &[u8]) -> Result<Vec<u8>, String> {
    if input.len() < 6 || input[0] & 0x0f != 8 || ((input[0] as u16) << 8 | input[1] as u16) % 31 != 0 || input[1] & 0x20 != 0 {
        return Err("zlib: bad header".into());
    }
    let mut b = Bits { b: input, pos: 2, bit: 0, n: 0 };
    let out = deflate(&mut b)?;
    let p = b.pos;
    let want = u32::from_be_bytes(input.get(p..p + 4).ok_or("zlib: no checksum")?.try_into().unwrap());
    if adler32(&out) != want {
        return Err("zlib: checksum mismatch".into());
    }
    Ok(out)
}

/// Inflate raw DEFLATE data (no header, no checksum).
// ponytail: kept until host::inflate (lane A, 15f483a) reaches main; then this file goes.
pub fn raw(input: &[u8]) -> Result<Vec<u8>, String> {
    deflate(&mut Bits { b: input, pos: 0, bit: 0, n: 0 })
}

fn adler32(d: &[u8]) -> u32 {
    let (mut a, mut s) = (1u32, 0u32);
    for c in d.chunks(5552) {
        for &x in c {
            a += x as u32;
            s += a;
        }
        a %= 65521;
        s %= 65521;
    }
    s << 16 | a
}

fn deflate(b: &mut Bits) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    loop {
        let last = b.get(1)?;
        match b.get(2)? {
            0 => {
                b.bit = 0;
                b.n = 0;
                let p = b.pos;
                let h = b.b.get(p..p + 4).ok_or("inflate: stored header")?;
                let len = u16::from_le_bytes([h[0], h[1]]) as usize;
                if len != !u16::from_le_bytes([h[2], h[3]]) as usize {
                    return Err("inflate: stored length".into());
                }
                out.extend_from_slice(b.b.get(p + 4..p + 4 + len).ok_or("inflate: stored data")?);
                b.pos = p + 4 + len;
            }
            1 => {
                let mut l = [8u8; 288];
                l[144..256].fill(9);
                l[256..280].fill(7);
                block(b, &mut out, &Code::new(&l), &Code::new(&[5u8; 30]))?;
            }
            2 => {
                let nlen = b.get(5)? as usize + 257;
                let ndist = b.get(5)? as usize + 1;
                let ncode = b.get(4)? as usize + 4;
                const ORD: [usize; 19] = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];
                let mut cl = [0u8; 19];
                for &o in &ORD[..ncode] {
                    cl[o] = b.get(3)? as u8;
                }
                let cc = Code::new(&cl);
                let mut lens = vec![0u8; nlen + ndist];
                let mut i = 0;
                while i < lens.len() {
                    let s = cc.decode(b)?;
                    let (v, rep) = match s {
                        0..=15 => (s as u8, 1),
                        16 => (*lens.get(i.wrapping_sub(1)).ok_or("inflate: repeat at start")?, 3 + b.get(2)?),
                        17 => (0, 3 + b.get(3)?),
                        _ => (0, 11 + b.get(7)?),
                    };
                    for _ in 0..rep {
                        *lens.get_mut(i).ok_or("inflate: too many lengths")? = v;
                        i += 1;
                    }
                }
                block(b, &mut out, &Code::new(&lens[..nlen]), &Code::new(&lens[nlen..]))?;
            }
            _ => return Err("inflate: block type 3".into()),
        }
        if last == 1 {
            return Ok(out);
        }
    }
}

fn block(b: &mut Bits, out: &mut Vec<u8>, lit: &Code, dist: &Code) -> Result<(), String> {
    loop {
        let s = lit.decode(b)? as usize;
        if s < 256 {
            out.push(s as u8);
        } else if s == 256 {
            return Ok(());
        } else {
            let s = s - 257;
            if s >= 29 {
                return Err("inflate: bad length".into());
            }
            let len = LBASE[s] as usize + b.get(LEXT[s] as u32)? as usize;
            let d = dist.decode(b)? as usize;
            if d >= 30 {
                return Err("inflate: bad distance".into());
            }
            let d = DBASE[d] as usize + b.get(DEXT[d] as u32)? as usize;
            if d > out.len() {
                return Err("inflate: distance too far".into());
            }
            let start = out.len() - d;
            for k in 0..len {
                out.push(out[start + k]);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    // Streams made with Python's zlib for this test (no game bytes): stored, fixed, dynamic.
    #[test]
    fn inflates_stored_fixed_and_dynamic_blocks() {
        let stored = [0x78, 0x01, 0x01, 0x05, 0x00, 0xfa, 0xff, b'h', b'e', b'l', b'l', b'o', 0x06, 0x2c, 0x02, 0x15];
        assert_eq!(super::zlib(&stored).unwrap(), b"hello");
        let fixed = [0x78, 0x9c, 0xcb, 0x48, 0xcd, 0xc9, 0xc9, 0x57, 0xc8, 0x40, 0x90, 0x00, 0x3a, 0x2e, 0x06, 0x7d];
        assert_eq!(super::zlib(&fixed).unwrap(), b"hello hello hello");
        let text: Vec<u8> = (0..2000u32).map(|i| b"abcdefghij"[(i * i % 7 + i % 3) as usize]).collect();
        let dynamic = include_bytes!("../tests/dynamic.zlib");
        assert_eq!(super::zlib(dynamic).unwrap(), text);
        let mut bad = fixed;
        bad[15] ^= 1;
        assert!(super::zlib(&bad).is_err());
    }
}
