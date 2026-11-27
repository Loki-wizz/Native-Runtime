//! The game's shader containers: DXBC files (SFI0, ISG1, OSG1, PSV0, HASH, DXIL, PRIV) kept
//! wrapped and deflated inside the SGD5 entries of the shader pack. Their DXIL is stripped, so
//! they are metadata: signatures, the root signature (PRIV), and the HASH that joins them to a
//! program's layout hash. // exe: X-280..X-283

use crate::pack::Sites;

/// The magics and codec the scan needs, read from the sites file.
pub struct Wrap {
    pub magic: u16,
    pub deflate: u8,
}

impl Wrap {
    pub fn from_sites(s: &Sites) -> Result<Wrap, String> {
        Ok(Wrap { magic: s.get("wrap_magic")? as u16, deflate: s.get("wrap_codec_deflate")? as u8 })
    }
}

fn u32at(b: &[u8], o: usize) -> Option<u32> {
    b.get(o..o + 4).map(|x| u32::from_le_bytes(x.try_into().unwrap()))
}

/// Every wrapped container in an entry: (offset of its wrapper, the inflated DXBC bytes). A
/// candidate counts only if it inflates to exactly its stated size and starts with "DXBC".
/// Wrapper: {u16 magic, u8 codec, u8 0, u32 stored size, u32 inflated size, data}. // exe: X-162
pub fn scan(entry: &[u8], w: &Wrap) -> Vec<(usize, Vec<u8>)> {
    let m = w.magic.to_le_bytes();
    let mut out = Vec::new();
    let mut o = 0;
    while o + 12 <= entry.len() {
        if entry[o..o + 2] == m && entry[o + 2] == w.deflate && entry[o + 3] == 0 {
            let (st, un) = (u32at(entry, o + 4).unwrap() as usize, u32at(entry, o + 8).unwrap() as usize);
            if st > 0 && o + 12 + st <= entry.len() && un > 0 {
                let mut d = vec![0u8; un];
                if let Ok((_, n)) = host::inflate::inflate(&entry[o + 12..o + 12 + st], &mut d) {
                    if n == un && d.starts_with(b"DXBC") {
                        out.push((o, d));
                        o += 12 + st;
                        continue;
                    }
                }
            }
        }
        o += 1;
    }
    out
}

/// Unwrapped DXBC containers in a file (the exe embeds some): "DXBC", total size at +24, and a
/// HASH chunk that parses inside that size.
pub fn scan_raw(data: &[u8]) -> Vec<(usize, Vec<u8>)> {
    let mut out = Vec::new();
    let mut o = 0;
    while let Some(p) = data[o..].windows(4).position(|w| w == b"DXBC") {
        let s = o + p;
        let size = u32at(data, s + 24).unwrap_or(0) as usize;
        match data.get(s..s + size) {
            Some(d) if size >= 32 && hash(d).is_some() => {
                out.push((s, d.to_vec()));
                o = s + size;
            }
            _ => o = s + 4,
        }
    }
    out
}

/// The console compiler's part inside the stripped DXIL chunk: the XBCH block's zlib stream
/// inflated (it starts "FSSM"). Located by searching for "XBCH" (data-fitted: the DXIL chunk
/// has an XDAT directory whose entry points at it); the stream follows its 24-byte header.
pub fn fssm(d: &[u8]) -> Option<Vec<u8>> {
    let c = chunk(d, b"DXIL")?;
    let x = c.windows(4).position(|w| w == b"XBCH")?;
    let size = u32at(c, x + 16)? as usize;
    let z = c.get(x + 24..)?;
    let mut out = vec![0u8; size];
    // zlib: 2-byte header, raw deflate, adler32.
    let (_, n) = host::inflate::inflate(z.get(2..)?, &mut out).ok()?;
    (n == size).then_some(out)
}

/// The name record just before a wrapper, where there is one: {u8 length counting the NUL,
/// printable name, NUL, 5 bytes}. Compute containers carry "<effect>:<entry>_<hash8>_Wrapped".
/// // exe: X-280 (lane X's F-03 names)
pub fn name_before(entry: &[u8], o: usize) -> Option<String> {
    let nul = o.checked_sub(6)?;
    if entry[nul] != 0 {
        return None;
    }
    // Walk back over the printable run; the length byte is the byte before it, or the run's
    // own first byte when the length happens to be printable. (Matching the length at the
    // first byte that fits would stop inside a name.)
    let printable = |c: u8| (0x20..0x7f).contains(&c);
    let mut q = nul;
    while q > 0 && printable(entry[q - 1]) && nul - q < 256 {
        q -= 1;
    }
    let p = [q.checked_sub(1), Some(q)].into_iter().flatten().find(|&p| p < nul && entry[p] as usize == nul - p)?;
    (nul - p >= 2).then(|| String::from_utf8_lossy(&entry[p + 1..nul]).into_owned())
}

/// The chunks of a DXBC container: (four-character code, data).
pub fn chunks(d: &[u8]) -> Vec<([u8; 4], &[u8])> {
    let n = u32at(d, 28).unwrap_or(0) as usize;
    (0..n)
        .filter_map(|k| {
            let co = u32at(d, 32 + 4 * k)? as usize;
            let size = u32at(d, co + 4)? as usize;
            Some((d.get(co..co + 4)?.try_into().ok()?, d.get(co + 8..co + 8 + size)?))
        })
        .collect()
}

pub fn chunk<'a>(d: &'a [u8], code: &[u8; 4]) -> Option<&'a [u8]> {
    chunks(d).into_iter().find(|c| &c.0 == code).map(|c| c.1)
}

/// The 16-byte hash in the HASH chunk (after its u32 flags): equals the program's layout hash.
pub fn hash(d: &[u8]) -> Option<[u8; 16]> {
    chunk(d, b"HASH")?.get(4..20)?.try_into().ok()
}

/// Shader kind and model from the DXIL chunk's program version word (kind << 16 | major << 4
/// | minor), as in the public DXIL container format.
pub fn kind(d: &[u8]) -> Option<(&'static str, u32, u32)> {
    let v = u32at(chunk(d, b"DXIL")?, 0)?;
    let k = match v >> 16 {
        0 => "ps",
        1 => "vs",
        2 => "gs",
        3 => "hs",
        4 => "ds",
        5 => "cs",
        13 => "ms",
        14 => "as",
        _ => "other",
    };
    Some((k, v >> 4 & 0xf, v & 0xf))
}
