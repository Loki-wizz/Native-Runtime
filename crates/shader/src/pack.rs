//! Reading the game's RPF9 packs offline: the table of contents, which the game encrypts,
//! and the entries. Every key, table address and name hash comes from the exe at run time
//! through `sites\shader.pack.txt`; this file holds only the format's structure.
//! exe: X-50..X-61 (verified by lane X, request D-01).
//!
//! Known gaps (X-663/X-664; enough for shaders.rpf, which is all the shader path reads):
//! tables with 2-byte cells (cw = 2, row end 0xffff) and chunk kind 0 are not read (common.rpf,
//! data.rpf), nor entries encrypted with kind 0x11 (the .fxc effect files, second white-box
//! cipher). A store-key to container map would need the last; it is parked (X-667).

use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

pub type Res<T> = Result<T, String>;

fn u16at(b: &[u8], o: usize) -> u16 {
    u16::from_le_bytes([b[o], b[o + 1]])
}
fn u32at(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes(b[o..o + 4].try_into().unwrap())
}
fn u64at(b: &[u8], o: usize) -> u64 {
    u64::from_le_bytes(b[o..o + 8].try_into().unwrap())
}
fn align(x: usize, a: usize) -> usize {
    (x + a - 1) / a * a
}

/// `name value` lines with `#` comments, values in hex (0x) or decimal.
pub struct Sites(HashMap<String, u64>);

impl Sites {
    pub fn load(path: &Path) -> Res<Sites> {
        let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let mut m = HashMap::new();
        for line in text.lines() {
            let line = line.split('#').next().unwrap().trim();
            let mut it = line.split_whitespace();
            if let (Some(k), Some(v)) = (it.next(), it.next()) {
                let n = match v.strip_prefix("0x") {
                    Some(h) => u64::from_str_radix(h, 16),
                    None => v.parse(),
                }
                .map_err(|_| format!("{}: bad value for {k}", path.display()))?;
                m.insert(k.to_string(), n);
            }
        }
        Ok(Sites(m))
    }
    pub fn get(&self, k: &str) -> Res<u64> {
        self.0.get(k).copied().ok_or_else(|| format!("sites: {k} missing"))
    }
}

/// The exe's file bytes, read by virtual address through its section table.
pub struct Exe {
    b: Vec<u8>,
    base: u64,
    secs: Vec<(usize, usize, usize, usize)>, // rva, virtual size, file offset, file size
}

impl Exe {
    pub fn load(path: &Path) -> Res<Exe> {
        let b = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let pe = u32at(&b, 0x3c) as usize;
        if b.get(pe..pe + 4) != Some(b"PE\0\0") || u16at(&b, pe + 24) != 0x20b {
            return Err("exe: not PE32+".into());
        }
        let n = u16at(&b, pe + 6) as usize;
        let st = pe + 24 + u16at(&b, pe + 20) as usize;
        let secs = (0..n)
            .map(|i| {
                let s = st + i * 40;
                (u32at(&b, s + 12) as usize, u32at(&b, s + 8) as usize, u32at(&b, s + 20) as usize, u32at(&b, s + 16) as usize)
            })
            .collect();
        let base = u64at(&b, pe + 24 + 24);
        Ok(Exe { b, base, secs })
    }
    pub fn read(&self, va: u64, n: usize) -> Res<&[u8]> {
        let rva = va.checked_sub(self.base).ok_or("exe: address below the image")? as usize;
        for &(va0, vs, ptr, rs) in &self.secs {
            if rva >= va0 && rva < va0 + vs.max(rs) && rva + n <= va0 + rs {
                return Ok(&self.b[ptr + rva - va0..ptr + rva - va0 + n]);
            }
        }
        Err(format!("exe: {n} bytes at {va:#x} are not in the file"))
    }
}

/// The game's table cipher: per-position input byte tables, 13 rounds over 16 word tables,
/// per-key output tables; CBC over the whole range.
pub struct Cipher {
    inb: Vec<u8>,
    t: Vec<[u32; 256]>,
    rk: [u32; 60],
    out: Vec<u8>,
}

impl Cipher {
    /// The cipher for key `id`, with the shared tables and the key's blob read from the exe.
    pub fn from_exe(exe: &Exe, s: &Sites, id: u32) -> Res<Cipher> {
        let inb = exe.read(s.get("cipher_in_tables")?, 4096)?.to_vec();
        let tt = exe.read(s.get("cipher_round_tables")?, 16 * 1024)?;
        let t = (0..16).map(|k| std::array::from_fn(|i| u32at(tt, k * 1024 + i * 4))).collect();
        let (kt, n) = (s.get("key_table")?, s.get("key_table_entries")? as usize);
        let want = (id as u64) << 32 | s.get("key_map_decrypt")?;
        let tab = exe.read(kt, n * 24)?;
        let (va, len) = (0..n)
            .map(|i| (u64at(tab, i * 24), u64at(tab, i * 24 + 8), u64at(tab, i * 24 + 16)))
            .find(|e| e.0 == want)
            .map(|e| (e.1, e.2 as usize))
            .ok_or_else(|| format!("pack: key {id:#x} is not in the exe's key table"))?;
        if len != 4 + 240 + 4096 {
            return Err(format!("pack: key {id:#x} blob is {len} bytes, not the table cipher's"));
        }
        let kb = exe.read(va, len)?;
        if u32at(kb, 0) as u64 != s.get("key_blob_magic")? {
            return Err(format!("pack: key {id:#x} blob magic"));
        }
        Ok(Cipher { inb, t, rk: std::array::from_fn(|i| u32at(kb, 4 + i * 4)), out: kb[244..].to_vec() })
    }

    pub fn from_parts(inb: Vec<u8>, t: Vec<[u32; 256]>, rk: [u32; 60], out: Vec<u8>) -> Cipher {
        Cipher { inb, t, rk, out }
    }

    pub fn block(&self, b: &[u8]) -> [u8; 16] {
        let ib = |p: usize| self.inb[p * 256 + b[p] as usize] as u32;
        let mut s: [u32; 4] = std::array::from_fn(|i| (ib(4 * i) << 24 | ib(4 * i + 1) << 16 | ib(4 * i + 2) << 8 | ib(4 * i + 3)) ^ self.rk[i]);
        for r in 0..13 {
            s = std::array::from_fn(|i| {
                let (a, b, c, d) = (s[i], s[(i + 3) % 4], s[(i + 2) % 4], s[(i + 1) % 4]);
                self.t[4 * i][(a >> 24) as usize]
                    ^ self.t[4 * ((i + 3) % 4) + 1][(b >> 16 & 255) as usize]
                    ^ self.t[4 * ((i + 2) % 4) + 2][(c >> 8 & 255) as usize]
                    ^ self.t[4 * ((i + 1) % 4) + 3][(d & 255) as usize]
                    ^ self.rk[4 + 4 * r + i]
            });
        }
        std::array::from_fn(|k| {
            let (i, j) = (k / 4, k % 4);
            self.out[k * 256 + (s[(i + 4 - j) % 4] >> (24 - 8 * j) & 255) as usize]
        })
    }

    /// Decrypt in place, CBC; `iv` carries over to the next range.
    pub fn cbc(&self, data: &mut [u8], iv: &mut [u8; 16]) -> Res<()> {
        if data.len() % 16 != 0 {
            return Err("pack: encrypted range is not a whole number of blocks".into());
        }
        for c in data.chunks_mut(16) {
            let next: [u8; 16] = c.try_into().unwrap();
            let p = self.block(c);
            for k in 0..16 {
                c[k] = p[k] ^ iv[k];
            }
            *iv = next;
        }
        Ok(())
    }
}

#[derive(Clone, Debug)]
pub struct Entry {
    pub offset: u64,
    pub stored: u64,
    pub size: u64,
    pub name: Option<u64>,
    /// (stored, unpacked) bytes per zlib chunk; empty when the entry is stored whole.
    pub chunks: Vec<(usize, usize)>,
}

pub struct Pack {
    file: File,
    pub entries: Vec<Entry>,
}

/// A key context as the game stores it: {u32 key id, u16 cipher kind, 16-byte IV}.
fn context(b: &[u8], s: &Sites) -> Res<(u32, [u8; 16])> {
    if u16at(b, 4) as u64 != s.get("cipher_kind")? {
        return Err(format!("pack: cipher kind {:#x} is not written", u16at(b, 4)));
    }
    Ok((u32at(b, 0), b[6..22].try_into().unwrap()))
}

impl Pack {
    pub fn open(path: &Path, exe: &Exe, s: &Sites) -> Res<Pack> {
        let mut file = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let mut h = vec![0u8; 16];
        file.read_exact(&mut h).map_err(|e| e.to_string())?;
        if u32at(&h, 0) as u64 != s.get("pack_magic")? {
            return Err("pack: not RPF9".into());
        }
        let (total, main) = (u32at(&h, 4) as usize, u32at(&h, 8) as usize);
        h.resize(total, 0);
        file.read_exact(&mut h[16..]).map_err(|e| e.to_string())?;
        let (nkeys, bag, ncols, ntail) = (u16at(&h, 0x1a) as usize, u32at(&h, 0x1c) as usize, u16at(&h, 0x20) as usize, u16at(&h, 0x22) as usize);
        let (nent, cw, flags, crypt, plain) = (u32at(&h, 0x24) as usize, h[0x2c] as usize, h[0x2d], h[0x2e], u32at(&h, 0x30) as usize);
        if flags & 1 == 0 || cw != 1 || crypt & 1 == 0 || crypt as u64 >> 1 != s.get("header_context_select")? {
            return Err(format!("pack: header variant (flags {flags:#x}, cell {cw}, crypt {crypt:#x}) is not written"));
        }
        let p1 = 0x40;
        let p2 = align(p1 + nkeys * 8, 16);
        let p3 = align(p2 + bag, 16);
        let p4 = p3 + ncols * 0x18;
        let nmain = ncols - ntail;
        let p5 = align(p4 + nmain * nent * cw, 8);
        if !(p5 <= main && main <= total && plain <= bag) {
            return Err("pack: table sizes do not fit".into());
        }

        // Stage 1: the key directory and the key bag, with the context the exe names.
        let id = s.get("header_key_id")? as u32;
        let mut iv: [u8; 16] = exe.read(s.get("header_iv")?, 16)?.try_into().unwrap();
        let c = Cipher::from_exe(exe, s, id)?;
        c.cbc(&mut h[p1..p1 + align(nkeys * 8, 16)], &mut iv)?;
        c.cbc(&mut h[p2..p2 + bag - plain], &mut iv)?;

        // Stage 2: the pack's own type-1 context decrypts the rest of the table and its tail.
        let off = (0..nkeys)
            .find(|&i| u16at(&h, p1 + i * 8) == 1)
            .map(|i| u32at(&h, p1 + i * 8 + 4) as usize)
            .ok_or("pack: no type-1 key in the directory")?;
        let (id2, iv2) = context(&h[p2 + off..p2 + off + 22], s)?;
        let c2 = Cipher::from_exe(exe, s, id2)?;
        c2.cbc(&mut h[p2 + bag - plain..main], &mut iv2.clone())?;
        c2.cbc(&mut h[main..total], &mut iv2.clone())?;

        // Columns: {u64 name hash, u32 type, u32 offset, u16 stride}; cells map (entry, column) to a row.
        let tail = main;
        let tail_base = align(tail + ntail * nent * cw, 8);
        let cols: Vec<(u64, usize, usize)> = (0..ncols).map(|c| (u64at(&h, p3 + c * 0x18), u32at(&h, p3 + c * 0x18 + 0xc) as usize, u16at(&h, p3 + c * 0x18 + 0x10) as usize)).collect();
        let value = |hash: u64, e: usize| -> Option<usize> {
            let c = cols.iter().position(|x| x.0 == hash)?;
            let (cell, base, ci, w) = if c < nmain { (p4, p5, c, nmain) } else { (tail, tail_base, c - nmain, ntail) };
            let row = h[cell + e * w + ci];
            (row != 0xff).then(|| base + cols[c].1 + cols[c].2 * row as usize)
        };
        let (ce, cn, cc) = (s.get("column_entry")?, s.get("column_name")?, s.get("column_chunked")?);
        let mut entries = Vec::new();
        for e in 0..nent {
            let at = value(ce, e).ok_or("pack: an entry has no location column")?;
            // Chunk column value: {u32 records offset from the value, u16 count, u8, u8 mode};
            // mode 3 record r (u64): unpacked 0x10000 - (r & 0xffff), stored 0x10000 - (r>>16 & 0xffff)
            // + (r>>16 & 0xf), kind r>>60 & 3. exe: X-60
            let mut chunks = Vec::new();
            if let Some(v) = value(cc, e) {
                if h[v + 7] != 3 {
                    return Err(format!("pack: chunk record mode {} is not written", h[v + 7]));
                }
                let (o, n) = (v + u32at(&h, v) as usize, u16at(&h, v + 4) as usize);
                for k in 0..n {
                    let r = u64at(h.get(o + 8 * k..o + 8 * k + 8).ok_or("pack: chunk records run past the table")?, 0);
                    let (a, b) = (r & 0xffff, r >> 16 & 0xffff);
                    if r >> 60 & 3 != 3 {
                        return Err(format!("pack: chunk kind {} is not written", r >> 60 & 3));
                    }
                    chunks.push(((0x10000 - b + (b & 0xf)) as usize, (0x10000 - a) as usize));
                }
            }
            entries.push(Entry {
                offset: (u64at(&h, at) & ((1 << 40) - 1)) << 4,
                stored: (u64at(&h, at + 8) & ((1 << 40) - 1)) << 4,
                size: u64at(&h, at + 16) & ((1 << 44) - 1),
                name: value(cn, e).map(|a| u64at(&h, a)),
                chunks,
            });
        }
        Ok(Pack { file, entries })
    }

    pub fn read(&mut self, e: &Entry) -> Res<Vec<u8>> {
        let chunked = !e.chunks.is_empty();
        let mut raw = vec![0u8; if chunked { e.stored } else { e.size } as usize];
        self.file.seek(SeekFrom::Start(e.offset)).map_err(|x| x.to_string())?;
        self.file.read_exact(&mut raw).map_err(|x| x.to_string())?;
        if !chunked {
            return Ok(raw);
        }
        let mut out = Vec::with_capacity(e.size as usize);
        let mut o = 0;
        for (i, &(st, un)) in e.chunks.iter().enumerate() {
            let part = raw.get(o..o + st).ok_or("pack: chunk outside the entry")?;
            let mut d = vec![0u8; un];
            let (_, n) = host::inflate::zlib(part, &mut d).map_err(|x| format!("chunk {i}: {x}"))?;
            if n != un {
                return Err(format!("pack: chunk {i} inflates to {n} bytes, record says {un}"));
            }
            out.extend(d);
            o += st;
        }
        if out.len() as u64 != e.size || o as u64 != e.stored {
            return Err(format!("pack: chunks sum to {o}/{} bytes, entry says {}/{}", out.len(), e.stored, e.size));
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // A synthetic table cipher with identity input tables, xor-only rounds and identity outputs,
    // so a block decrypts to (bytes xor round keys). It checks the byte routing and CBC, not the game's tables.
    #[test]
    fn table_cipher_routes_bytes_and_chains_blocks() {
        let inb: Vec<u8> = (0..4096).map(|i| (i % 256) as u8).collect();
        // Word table k at byte position j of its source word puts the byte back at j: that
        // makes each round the inverse shift rows, so 13 rounds plus the output shift land
        // byte p at a known place, checked against a direct model below.
        let t: Vec<[u32; 256]> = (0..16).map(|k| std::array::from_fn(|v| (v as u32) << (24 - 8 * (k % 4)))).collect();
        let rk: [u32; 60] = std::array::from_fn(|i| (i as u32).wrapping_mul(0x9e3779b9));
        let out: Vec<u8> = (0..4096).map(|i| (i % 256) as u8).collect();
        let c = Cipher::from_parts(inb, t, rk, out);
        let input: [u8; 16] = std::array::from_fn(|i| (i * 17 + 3) as u8);
        // Model: the same state walk written word by word.
        let mut s: [u32; 4] = std::array::from_fn(|i| u32::from_be_bytes(input[4 * i..4 * i + 4].try_into().unwrap()) ^ rk[i]);
        for r in 0..13 {
            s = std::array::from_fn(|i| {
                (s[i] & 0xff00_0000) | (s[(i + 3) % 4] & 0x00ff_0000) | (s[(i + 2) % 4] & 0x0000_ff00) | (s[(i + 1) % 4] & 0xff)
            });
            s = std::array::from_fn(|i| s[i] ^ rk[4 + 4 * r + i]);
        }
        let want: [u8; 16] = std::array::from_fn(|k| (s[(k / 4 + 4 - k % 4) % 4] >> (24 - 8 * (k % 4))) as u8);
        assert_eq!(c.block(&input), want);
        let mut two = [input, input].concat();
        let mut iv = [7u8; 16];
        c.cbc(&mut two, &mut iv).unwrap();
        assert_eq!(&two[..16], &std::array::from_fn::<u8, 16, _>(|k| want[k] ^ 7));
        assert_eq!(&two[16..], &std::array::from_fn::<u8, 16, _>(|k| want[k] ^ input[k]));
        assert_eq!(iv, input);
        assert!(c.cbc(&mut [0u8; 15], &mut iv).is_err());
    }
}
