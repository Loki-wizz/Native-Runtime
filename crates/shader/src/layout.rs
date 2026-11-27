//! A program's layout blob: what its user registers point at. Data-fitted over the corpus
//! (lane D, shader-sgpr analysis; no exe reading: the game never parses these, X-160..X-166).
//!
//! Blob: u32 kind (2 for graphics), u32 size, u32 ?, then a 4-byte record {0x40, flags,
//! u16 count}, then 32-byte records. A 0x41 record of kinds 0x300/0x302/0x303 names one
//! descriptor that the program loads from a user table:
//!   w1 kind, w2 dword offset in the table, w3 HLSL register,
//!   w5 = size in dwords (byte 0), type (byte 1), user table index (byte 2).
//! The table's 32-bit pointer is in user register (base + table), base s8 for pixel and vertex
//! programs and s16 for NGG. 0x42 records repeat a register with its kind and dimension.

#[derive(Debug, Clone, PartialEq)]
pub struct Binding {
    pub kind: u32,
    pub table: u32,
    pub dword: u32,
    pub dwords: u32,
    pub ty: u32,
    pub register: u32,
    pub raw: [u32; 8],
}

#[derive(Debug, Clone, Default)]
pub struct Layout {
    pub bindings: Vec<Binding>,
    /// 0x41 records of other kinds (vertex inputs 0x401, 0x100, 0x002): kept raw, not read yet.
    pub other: Vec<[u32; 8]>,
    /// Root constants (0x41 kind 0x002): (HLSL register, first user register offset from the
    /// table base = w5 byte 2). Dword j of the constants is in user register base + offset + j.
    pub constants: Vec<(u32, u32)>,
    /// 0x42 records, raw.
    pub resources: Vec<[u32; 8]>,
}

pub fn parse(b: &[u8]) -> Layout {
    let mut l = Layout::default();
    // The 0x40 record header follows a 12-byte header in graphics blobs (kind 2) and a 20-byte
    // one in compute blobs (kind 0x403); data-fitted.
    let start = match (b.get(12), b.get(20)) {
        (Some(0x40), _) => 16,
        (_, Some(0x40)) if b.len() >= 24 => 24,
        _ => return l,
    };
    for c in b[start..].chunks_exact(32) {
        let w: [u32; 8] = std::array::from_fn(|k| u32::from_le_bytes(c[4 * k..4 * k + 4].try_into().unwrap()));
        match w[0] {
            0x41 if matches!(w[1], 0x300 | 0x302 | 0x303) => l.bindings.push(Binding {
                kind: w[1],
                table: w[5] >> 16 & 0xff,
                dword: w[2],
                dwords: w[5] & 0xff,
                ty: w[5] >> 8 & 0xff,
                register: w[3],
                raw: w,
            }),
            0x41 if w[1] == 0x002 => l.constants.push((w[3], w[5] >> 16 & 0xff)),
            0x41 => l.other.push(w),
            0x42 => l.resources.push(w),
            _ => {}
        }
    }
    l
}

/// The first user register of the tables for a stage (census STAGES index).
pub fn table_base(stage: u32) -> Option<u32> {
    match stage {
        0 | 1 => Some(8),
        2 => Some(16),
        // Compute: the first table in s4 (the program's first user registers s0..s3 are not
        // named by any layout record; data-fitted on the corpus).
        7 => Some(4),
        _ => None,
    }
}
