//! The program store inside shaders.rpf (its one chunked entry, inflated): pipeline records,
//! compute records, metadata blobs and machine-code blobs. Layout read from the data; where
//! the game reads it is open (D-01). And our own program container, one file per program.

use crate::pack::Res;

fn u32at(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes(b[o..o + 4].try_into().unwrap())
}
fn u64at(b: &[u8], o: usize) -> u64 {
    u64::from_le_bytes(b[o..o + 8].try_into().unwrap())
}

pub const NONE: u32 = u32::MAX;
/// Stage of a program: the slot it fills in a graphics record (0..7), or `COMPUTE`.
pub const COMPUTE: u32 = 7;
pub const SLOTS: usize = 7;

pub struct Graphics {
    pub hash: u64,
    pub blobs: [u32; 2],
    pub hashes: [u64; 5],
    /// (code, layout blob) per slot.
    pub slots: [(u32, u32); SLOTS],
}

pub struct Compute {
    pub hash: u64,
    pub blobs: [u32; 2],
    pub code: u32,
    pub layout: u32,
}

pub struct Store<'a> {
    pub b: &'a [u8],
    pub graphics: Vec<Graphics>,
    pub compute: Vec<Compute>,
    blobs: Vec<(usize, usize)>,
    codes: Vec<(usize, usize)>,
}

const HEADER: usize = 0x80;

impl<'a> Store<'a> {
    pub fn parse(b: &'a [u8], magic: u32) -> Res<Store<'a>> {
        if b.len() < HEADER || u32at(b, 0) != magic {
            return Err("store: magic".into());
        }
        let (na, nb, nc, nd) = (u32at(b, 0x50) as usize, u32at(b, 0x54) as usize, u32at(b, 0x58) as usize, u32at(b, 0x5c) as usize);
        let blob_bytes = u32at(b, 0x60) as usize;
        let gt = HEADER;
        let ct = gt + na * 0x70;
        let bt = ct + nb * 0x18;
        let dt = bt + nc * 8;
        let bd = dt + nd * 8;
        let cd = bd + blob_bytes;
        if cd > b.len() {
            return Err("store: tables run past the end".into());
        }
        let graphics = (0..na)
            .map(|i| {
                let o = gt + i * 0x70;
                Graphics {
                    hash: u64at(b, o),
                    blobs: [u32at(b, o + 8), u32at(b, o + 12)],
                    hashes: std::array::from_fn(|k| u64at(b, o + 0x10 + 8 * k)),
                    slots: std::array::from_fn(|k| (u32at(b, o + 0x38 + 8 * k), u32at(b, o + 0x3c + 8 * k))),
                }
            })
            .collect();
        let compute = (0..nb)
            .map(|i| {
                let o = ct + i * 0x18;
                Compute { hash: u64at(b, o), blobs: [u32at(b, o + 8), u32at(b, o + 12)], code: u32at(b, o + 16), layout: u32at(b, o + 20) }
            })
            .collect();
        let pairs = |t: usize, n: usize, base: usize, end: usize| -> Res<Vec<(usize, usize)>> {
            (0..n)
                .map(|i| {
                    let (o, s) = (u32at(b, t + 8 * i) as usize + base, u32at(b, t + 8 * i + 4) as usize);
                    if o + s > end {
                        Err(format!("store: blob {i} runs past its area"))
                    } else {
                        Ok((o, s))
                    }
                })
                .collect()
        };
        let blobs = pairs(bt, nc, bd, cd)?;
        let codes = pairs(dt, nd, cd, b.len())?;
        let s = Store { b, graphics, compute, blobs, codes };
        let bad = |i: u32, n: usize| i != NONE && i as usize >= n;
        for g in &s.graphics {
            if g.blobs.iter().any(|&x| bad(x, nc)) || g.slots.iter().any(|&(c, l)| bad(c, nd) || bad(l, nc)) {
                return Err("store: a graphics record names a missing blob".into());
            }
        }
        for c in &s.compute {
            if c.blobs.iter().any(|&x| bad(x, nc)) || c.code as usize >= nd || bad(c.layout, nc) {
                return Err("store: a compute record names a missing blob".into());
            }
        }
        Ok(s)
    }

    pub fn blob(&self, i: u32) -> &'a [u8] {
        if i == NONE {
            return &[];
        }
        let (o, s) = self.blobs[i as usize];
        &self.b[o..o + s]
    }
    pub fn code(&self, i: u32) -> &'a [u8] {
        let (o, s) = self.codes[i as usize];
        &self.b[o..o + s]
    }
    pub fn code_count(&self) -> usize {
        self.codes.len()
    }
    pub fn blob_count(&self) -> usize {
        self.blobs.len()
    }
}

/// One program as the converter takes it: stage, machine code, resource layout, and for
/// compute the record's two blobs (dispatch words and one more).
pub struct Program {
    pub stage: u32,
    pub code: Vec<u8>,
    pub layout: Vec<u8>,
    pub extra: Vec<Vec<u8>>,
}

const MAGIC: &[u8; 4] = b"VPRG";

/// The 128-bit hash a layout blob ends with: its last 32-byte record, tag 0x43, then the hash.
pub fn layout_hash(layout: &[u8]) -> Option<[u8; 16]> {
    let r = layout.get(layout.len().checked_sub(32)?..)?;
    (u32::from_le_bytes(r[..4].try_into().unwrap()) == 0x43).then(|| r[4..20].try_into().unwrap())
}

impl Program {
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut v = MAGIC.to_vec();
        let put = |v: &mut Vec<u8>, x: u32| v.extend_from_slice(&x.to_le_bytes());
        put(&mut v, 1);
        put(&mut v, self.stage);
        for part in [&self.code, &self.layout].into_iter().chain(self.extra.iter()) {
            put(&mut v, part.len() as u32);
            v.extend_from_slice(part);
        }
        v
    }
    pub fn from_bytes(b: &[u8]) -> Res<Program> {
        if b.get(..8) != Some(&[MAGIC[0], MAGIC[1], MAGIC[2], MAGIC[3], 1, 0, 0, 0]) {
            return Err("program: not a version-1 container".into());
        }
        let stage = u32at(b, 8);
        let mut parts = Vec::new();
        let mut o = 12;
        while o < b.len() {
            let n = u32at(b, o) as usize;
            parts.push(b.get(o + 4..o + 4 + n).ok_or("program: truncated")?.to_vec());
            o += 4 + n;
        }
        if parts.len() < 2 {
            return Err("program: missing parts".into());
        }
        let extra = parts.split_off(2);
        let layout = parts.pop().unwrap();
        Ok(Program { stage, code: parts.pop().unwrap(), layout, extra })
    }
    /// The cache key: FNV-1a 64 over the container's bytes.
    pub fn key(&self) -> u64 {
        self.to_bytes().iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &c| (h ^ c as u64).wrapping_mul(0x100_0000_01b3))
    }
}

/// Every program in the store, by code index, with how many records use it. A code blob used
/// in two stages or with two layouts is refused by name (none is today).
/// Every code blob as a program, with the hashes of the records that use it.
pub fn programs(s: &Store) -> Res<Vec<(Program, Vec<u64>)>> {
    let mut seen: Vec<Option<(u32, u32, [u32; 2])>> = vec![None; s.code_count()];
    let mut uses = vec![Vec::new(); s.code_count()];
    let mut note = |code: u32, stage: u32, layout: u32, extra: [u32; 2], record: u64| -> Res<()> {
        let k = (stage, layout, extra);
        match seen[code as usize] {
            None => seen[code as usize] = Some(k),
            Some(old) if old == k => {}
            Some(_) if stage == COMPUTE => {} // compute records sharing code with other dispatch blobs: first kept
            Some(_) => return Err(format!("store: code {code} is used with two stages or layouts")),
        }
        uses[code as usize].push(record);
        Ok(())
    };
    for g in &s.graphics {
        for (k, &(c, l)) in g.slots.iter().enumerate() {
            if c != NONE {
                note(c, k as u32, l, [NONE; 2], g.hash)?;
            }
        }
    }
    for c in &s.compute {
        note(c.code, COMPUTE, c.layout, c.blobs, c.hash)?;
    }
    seen.iter()
        .enumerate()
        .map(|(i, k)| {
            let (stage, layout, extra) = k.ok_or_else(|| format!("store: code {i} is used by no record"))?;
            let extra = if stage == COMPUTE { extra.iter().map(|&x| s.blob(x).to_vec()).collect() } else { Vec::new() };
            Ok((Program { stage, code: s.code(i as u32).to_vec(), layout: s.blob(layout).to_vec(), extra }, std::mem::take(&mut uses[i])))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn container_round_trips_and_key_follows_content() {
        let p = Program { stage: COMPUTE, code: vec![1, 2, 3, 4], layout: vec![9; 7], extra: vec![vec![5], vec![]] };
        let q = Program::from_bytes(&p.to_bytes()).unwrap();
        assert_eq!((q.stage, &q.code, &q.layout, &q.extra), (p.stage, &p.code, &p.layout, &p.extra));
        assert_eq!(p.key(), q.key());
        let r = Program { layout: vec![9; 6], ..q };
        assert_ne!(p.key(), r.key());
        assert!(Program::from_bytes(b"VPRG\x02\0\0\0").is_err());
    }
}
