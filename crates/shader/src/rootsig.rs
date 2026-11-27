//! The game's compact root signatures (each container's PRIV chunk), decoded into the fields
//! of a Direct3D 12 version 1.1 root signature desc, the way the game does before serializing
//! it. // exe: X-163, X-284..X-286 (format read and checked on every chunk by lane X)

#[derive(Debug, Clone, PartialEq)]
pub enum Range {
    Srv,
    Uav,
    Cbv,
    Sampler,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Param {
    /// One range per register, each of one descriptor, volatile, appended; all in `space`.
    Table { space: u32, ranges: Vec<(Range, u32)> },
    Constants { reg: u32, num: u32 },
    Srv { reg: u32, space: u32 },
    Uav { reg: u32, space: u32 },
}

#[derive(Debug, Clone, PartialEq)]
pub struct Sampler {
    pub filter: u32,
    pub address: [u32; 3],
    pub compare: u32,
    pub anisotropy: u32,
    pub border: u32,
    pub mip_bias: f32,
    pub min_lod: f32,
    pub max_lod: f32,
    pub reg: u32,
    pub space: u32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct RootSig {
    pub flags: u32,
    pub params: Vec<Param>,
    pub samplers: Vec<Sampler>,
}

struct Rd<'a> {
    b: &'a [u8],
    i: usize,
}

impl Rd<'_> {
    fn u8(&mut self) -> Result<u32, String> {
        let v = *self.b.get(self.i).ok_or("priv: ends early")?;
        self.i += 1;
        Ok(v as u32)
    }
    fn u16(&mut self) -> Result<u32, String> {
        Ok(self.u8()? | self.u8()? << 8)
    }
    /// A level-of-detail value: one byte c meaning c * 0.125 - 3, or 0xff then a raw float.
    fn coded(&mut self) -> Result<f32, String> {
        let c = self.u8()?;
        if c == 0xff {
            let bits = self.u16()? | self.u16()? << 16;
            Ok(f32::from_bits(bits))
        } else {
            Ok(c as f32 * 0.125 - 3.0)
        }
    }
}

/// Decode a PRIV chunk's data. `tag` is its first u16 (from the sites file). The game accepts
/// a chunk only if the parse stops within 3 bytes of its end; so does this.
pub fn decode(data: &[u8], tag: u16) -> Result<RootSig, String> {
    let mut r = Rd { b: data, i: 0 };
    if r.u16()? != tag as u32 {
        return Err("priv: tag".into());
    }
    let n = r.u8()?;
    let flags = r.u16()?;
    r.u16()?; // not read by the game's decoder
    let ns = r.u8()?;
    let mut params = Vec::new();
    for _ in 0..n {
        let b = r.u8()?;
        let b1 = r.u8()?;
        params.push(match b & 3 {
            0 => {
                let space = b >> 2 & 3;
                let declared = b1 << 4 | b >> 4;
                let mut ranges = Vec::new();
                for kind in [Range::Srv, Range::Uav, Range::Cbv, Range::Sampler] {
                    let h = r.u8()?;
                    if h == 0 {
                        continue;
                    }
                    let count = r.u8()? << 4 | h >> 4;
                    let width = (h & 0xf) + 3;
                    // `count` values of `width` bits, most significant first, from a fresh byte.
                    let (mut acc, mut bits) = (0u64, 0u32);
                    for _ in 0..count {
                        while bits < width {
                            acc = acc << 8 | r.u8()? as u64;
                            bits += 8;
                        }
                        ranges.push((kind.clone(), (acc >> (bits - width)) as u32 & ((1 << width) - 1)));
                        bits -= width;
                        acc &= (1u64 << bits) - 1;
                    }
                }
                if ranges.len() as u32 != declared {
                    return Err(format!("priv: table declares {declared} ranges, holds {}", ranges.len()));
                }
                Param::Table { space, ranges }
            }
            1 => Param::Constants { reg: b1 << 1 | b >> 7, num: b >> 2 & 0x1f },
            2 => Param::Srv { reg: b1 << 2 | b >> 6, space: b >> 4 & 3 },
            _ => Param::Uav { reg: b1 << 2 | b >> 6, space: b >> 4 & 3 },
        });
    }
    let mut samplers = Vec::new();
    for _ in 0..ns {
        let filter = r.u16()?;
        let (a, c, d) = (r.u8()?, r.u8()?, r.u8()?);
        let (mip_bias, min_lod, max_lod) = (r.coded()?, r.coded()?, r.coded()?);
        let rs = r.u8()?;
        samplers.push(Sampler {
            filter,
            address: [a & 0xf, a >> 4, c & 0xf],
            compare: c >> 4,
            anisotropy: d & 0x1f,
            border: d >> 5,
            mip_bias,
            min_lod,
            max_lod,
            reg: rs & 0x3f,
            space: rs >> 6,
        });
    }
    if !(0..=3).contains(&(data.len() as i64 - r.i as i64)) {
        return Err(format!("priv: parse ends {} bytes from the chunk end", data.len() as i64 - r.i as i64));
    }
    Ok(RootSig { flags, params, samplers })
}

impl RootSig {
    /// One line, for comparing decoders: floats as their f32 bits.
    pub fn canonical(&self) -> String {
        let mut s = format!("flags={}", self.flags);
        for p in &self.params {
            s += &match p {
                Param::Table { space, ranges } => {
                    let r: Vec<String> = ranges.iter().map(|(k, v)| format!("{}{v}", match k { Range::Srv => "t", Range::Uav => "u", Range::Cbv => "b", Range::Sampler => "s" })).collect();
                    format!(";T{space}[{}]", r.join(","))
                }
                Param::Constants { reg, num } => format!(";C{reg}x{num}"),
                Param::Srv { reg, space } => format!(";S{reg}s{space}"),
                Param::Uav { reg, space } => format!(";U{reg}s{space}"),
            };
        }
        for m in &self.samplers {
            s += &format!(
                ";Z{},{},{},{},{},{},{},{:08x},{:08x},{:08x},{},{}",
                m.filter, m.address[0], m.address[1], m.address[2], m.compare, m.anisotropy, m.border, m.mip_bias.to_bits(), m.min_lod.to_bits(), m.max_lod.to_bits(), m.reg, m.space
            );
        }
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // A synthetic chunk built from the format: tag 0xabcd, 3 parameters, flags 1, 1 sampler.
    #[test]
    fn decodes_a_synthetic_chunk() {
        let mut b = vec![0xcd, 0xab, 3, 1, 0, 0, 0, 1];
        // Table, space 1, 3 ranges: SRV t5,t9 (4-bit values), no UAV, CBV b2 (3-bit), no sampler.
        b.extend([0b0011_0100, 0]); // b: ranges low nibble 3, space 1, type 0
        b.extend([0x21, 0x00, 0x59]); // SRV: count 2, width 4 -> 0101 1001
        b.push(0); // UAV none
        b.extend([0x10, 0x00, 0b0100_0000]); // CBV: count 1, width 3 -> 010
        b.push(0); // sampler none
        b.extend([(4 << 2 | 1) | 0x80, 3]); // constants: reg 3 << 1 | 1 = 7, 4 values
        b.extend([2 | 1 << 4 | 1 << 6, 2]); // root SRV: reg 2 << 2 | 1 = 9, space 1
        // Sampler: filter 0x15, address 1/2/3, compare 4, anisotropy 8, border 1, lods.
        b.extend([0x15, 0, 0x21, 0x43, 8 | 1 << 5, 24, 0, 0xff]);
        b.extend(1000.0f32.to_le_bytes());
        b.push(5 | 1 << 6);
        let r = decode(&b, 0xabcd).unwrap();
        assert_eq!(r.flags, 1);
        assert_eq!(r.params[0], Param::Table { space: 1, ranges: vec![(Range::Srv, 5), (Range::Srv, 9), (Range::Cbv, 2)] });
        assert_eq!(r.params[1], Param::Constants { reg: 7, num: 4 });
        assert_eq!(r.params[2], Param::Srv { reg: 9, space: 1 });
        let s = &r.samplers[0];
        assert_eq!((s.filter, s.address, s.compare, s.anisotropy, s.border), (0x15, [1, 2, 3], 4, 8, 1));
        assert_eq!((s.mip_bias, s.min_lod, s.max_lod, s.reg, s.space), (0.0, -3.0, 1000.0, 5, 1));
        // A table whose declared count disagrees, and a chunk with bytes left over, are refused.
        let mut bad = b.clone();
        bad[8] = 0b0100_0100;
        assert!(decode(&bad, 0xabcd).is_err());
        let mut long = b.clone();
        long.extend([0; 4]);
        assert!(decode(&long, 0xabcd).is_err());
    }
}
