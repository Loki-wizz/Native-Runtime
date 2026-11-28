//! The console compiler's per-program record, the FSSM blob in the container's DXIL part
//! (container::fssm): for each stage the code's place, the wave size, how the root parameters
//! arrive in user scalar registers, the resources the code reads, and the stage's input tables
//! (the pixel input enable word, the vertex inputs' registers). Field positions are leads from
//! the old layer's notes (decision 3, ENTRY-LEADS.md), each checked against the corpus here and
//! by lane X before code rests on it.

fn u32at(b: &[u8], o: usize) -> Option<u32> {
    b.get(o..o + 4).map(|x| u32::from_le_bytes(x.try_into().unwrap()))
}
fn u64at(b: &[u8], o: usize) -> Option<u64> {
    b.get(o..o + 8).map(|x| u64::from_le_bytes(x.try_into().unwrap()))
}

/// One root parameter's arrival: `count` user SGPRs from `first` (the first user-data dword)
/// hold root parameter `slot` (a table's 32-bit address, a root view's 64-bit address, or root
/// constants themselves).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RootRow {
    pub kind: u32,
    pub table_offset: u32,
    pub count: u32,
    pub base_register: u32,
    pub first: u32,
    pub slot: u32,
}

/// A resource the code reads: its type, the root type it comes through, where in that table.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UsedRow {
    pub ty: u32,
    pub root_kind: u32,
    pub table_offset: u32,
    pub lower_bound: u32,
    pub stride: u32,
    pub dwords: u32,
    pub first: u32,
    pub slot: u32,
}

#[derive(Clone, Debug, Default)]
pub struct Stage {
    pub wave32: bool,
    pub roots: Vec<RootRow>,
    pub used: Vec<UsedRow>,
    pub vgprs: u32,
    pub sgprs: u32,
    /// Pixel: the input enable word (SPI_PS_INPUT_ADDR), and the inputs (usage, signature row,
    /// mask, interpolation attribute, flags).
    pub ps_ena: Option<u32>,
    pub ps_inputs: Vec<[u8; 8]>,
    /// Vertex: inputs (usage, row, mask, the VGPR of channel 0, highest channel).
    pub vs_inputs: Vec<[u8; 5]>,
}

/// The record of stage slot `which`: 4 vertex, 5 pixel (graphics slots LS HS ES GS VS PS),
/// 8 mesh, 11 compute (record offset words at payload +0x08 + 8 * which).
pub fn stage(fssm: &[u8], which: usize) -> Option<Stage> {
    if fssm.get(..4)? != b"FSSM" {
        return None;
    }
    let p = fssm.get(16..)?;
    let r = u64at(p, 0x08 + 8 * which)?;
    if r == 0xdead_beef_dead_beef {
        return None;
    }
    let r = r as usize;
    let flags = u32at(p, r + 0x14)?;
    let (lt, ut) = (u64at(p, r + 0x28)? as usize, u64at(p, r + 0x30)? as usize);
    let (ln, un) = (u32at(p, r + 0x38)? as usize, u32at(p, r + 0x3c)? as usize);
    let regs = u32at(p, r + 0x50)?;
    let mut s = Stage { wave32: flags >> 5 & 1 == 1, vgprs: regs & 0x3ff, sgprs: regs >> 20 & 0xff, ..Default::default() };
    for k in 0..ln.min(4096) {
        let o = lt + 20 * k;
        let b = p.get(o..o + 20)?;
        s.roots.push(RootRow { kind: u32at(b, 0)?, table_offset: u32at(b, 4)?, count: u32at(b, 8)?, base_register: u32at(b, 12)?, first: b[16] as u32, slot: b[17] as u32 });
    }
    for k in 0..un.min(4096) {
        let o = ut + 20 * k;
        let b = p.get(o..o + 20)?;
        s.used.push(UsedRow { ty: b[0] as u32, root_kind: b[1] as u32, table_offset: u32at(b, 4)?, lower_bound: u32at(b, 8)?, stride: u32at(b, 12)?, dwords: b[16] as u32, first: b[17] as u32, slot: b[18] as u32 });
    }
    let e = r + 0x54;
    if which == 5 {
        let n = (u32at(p, e + 0x124)? as usize).min(32);
        for k in 0..n {
            s.ps_inputs.push(p.get(e + 0x24 + 8 * k..e + 0x2c + 8 * k)?.try_into().unwrap());
        }
        s.ps_ena = u32at(p, e + 0x134);
    }
    if which == 4 {
        let n = (u32at(p, e + 0xc4)? as usize).min(32);
        for k in 0..n {
            s.vs_inputs.push(p.get(e + 0x24 + 5 * k..e + 0x29 + 5 * k)?.try_into().unwrap());
        }
    }
    Some(s)
}
