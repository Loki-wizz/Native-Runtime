//! (lane G) The console's legacy geometry programs (hardware GS stage, NGG off: the 195
//! `GS_VoxelizeGeneric` containers) as `gs_6_6`. Facts: ledger X-677 (the GS's launch registers,
//! the on-chip ESGS and GSVS layouts in LDS) and X-665 (global-table dword 46, +0xb8: the GSVS
//! base in LDS in 256-byte units; no ring descriptor, so nothing of it survives on PC).
//!
//! On the console the ES half writes each input vertex to LDS, the GS reads its triangle's
//! three from there, writes each vertex it emits to the GSVS region and sends an emit; the copy
//! shader then exports GSVS dword 4r + c as output register r column c. Here each thread of the
//! host's geometry shader is lane 0 of a console wave of its own: its LDS is a thread's array,
//! the prologue stores the three input vertices where the program reads them (vertex k at
//! `k * es_stride`, register r column c at + 4r + c), and an emit stores GSVS dwords 4r + c as
//! the outputs (`emit::lower`'s `gs_prologue`, `gs_message`).

use crate::ir::Reg;
use crate::{Container, FourCC, ShaderError};

/// How a legacy geometry program is set up.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Setup {
    /// Dwords per input vertex in the ESGS region (4 per input register).
    pub es_stride: u32,
    /// The ESGS region's size in 256-byte units: global-table dword 46 (X-677).
    pub esgs_units: u32,
    /// Where GSVS starts, in dwords (`esgs_units << 8` bytes; this wave's offset s2 is 0).
    pub gsvs_dword: u32,
    /// Output registers per emitted vertex.
    pub out_rows: u32,
    /// The program's emits (its maximum vertex count: the program is one straight line).
    pub max_vertices: u32,
    /// The thread's LDS.
    pub lds_dwords: u32,
}

thread_local! {
    static SETUP: std::cell::Cell<Option<Setup>> = const { std::cell::Cell::new(None) };
}

/// The setup of the geometry program being translated, if one is.
pub fn setup() -> Option<Setup> {
    SETUP.with(|s| s.get())
}

/// Runs `f` (a translation) with `g` the geometry program's setup.
pub fn with_setup<T>(g: Setup, f: impl FnOnce() -> T) -> T {
    let was = SETUP.with(|s| s.replace(Some(g)));
    let out = f();
    SETUP.with(|s| s.set(was));
    out
}

fn rows(c: &Container, cc: FourCC) -> Result<u32, ShaderError> {
    let d = c.part(cc).ok_or(ShaderError::Malformed("a geometry program without a signature"))?.data;
    let u = |o: usize| d.get(o..o + 4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).ok_or(ShaderError::Malformed("truncated signature"));
    let (n, base) = (u(0)? as usize, u(4)? as usize);
    let mut top = 0;
    for i in 0..n {
        // (a system value with no register, SV_PrimitiveID's -1, takes no row)
        let reg = u(base + 32 * i + 20)?;
        if reg != u32::MAX {
            top = top.max(reg + 1);
        }
    }
    Ok(top)
}

impl Setup {
    /// The setup of the geometry program `code` of container `c`.
    pub fn of(c: &Container, code: &[u8]) -> Result<Setup, ShaderError> {
        let es_stride = 4 * rows(c, FourCC::ISG1)?;
        let out_rows = rows(c, FourCC::OSG1)?;
        let emits = crate::gfx10::decode(code)?.iter().filter(|i| i.name() == Some("s_sendmsg") && i.words[0] & 0x33F == 0x22).count() as u32;
        let esgs_units = (3 * es_stride * 4).div_ceil(256);
        let gsvs_dword = esgs_units * 64;
        Ok(Setup { es_stride, esgs_units, gsvs_dword, out_rows, max_vertices: emits, lds_dwords: gsvs_dword + emits * out_rows * 4 })
    }

    /// The launch registers (X-677): v0 the offsets of vertices 0 and 1 in dwords (low, high
    /// half), v1 vertex 2's; s2 this wave's GSVS offset (0); s3 one ES lane and one GS lane.
    pub fn launch(&self) -> Vec<(Reg, u32)> {
        vec![(Reg::V(0), self.es_stride << 16), (Reg::V(1), 2 * self.es_stride), (Reg::S(2), 0), (Reg::S(3), 1 << 8 | 1)]
    }

    /// `code` with each load of global-table dword 46 (`s_load_dword sX, s[0:1], 0xb8`) made
    /// `s_mov_b32 sX, esgs_units` (the same 8 bytes; any other load through s[0:1] is refused),
    /// and EXEC set from the GS lane count made all lanes (this thread is that one lane).
    pub fn rewrite(&self, code: &[u8]) -> Result<Vec<u8>, ShaderError> {
        let mut out = code.to_vec();
        for i in crate::gfx10::decode(code)? {
            // EXEC from s3's GS lane count (`s_bfm_b64 exec, sN, 0`): this thread's one lane, lane
            // 0, which every mask the program makes from that count holds
            if i.name() == Some("s_bfm_b64") && i.words[0] >> 16 & 0x7F == 126 && i.words[0] >> 8 & 0xFF == 0x80 {
                out[i.offset..i.offset + 4].copy_from_slice(&0xBEFE_04C1u32.to_le_bytes()); // s_mov_b64 exec, -1
                continue;
            }
            if !i.name().is_some_and(|n| n.starts_with("s_load")) || i.words[0] & 0x3F != 0 {
                continue;
            }
            let sdata = i.words[0] >> 6 & 0x7F;
            if i.name() != Some("s_load_dword") || i.words.get(1).map(|w| w & 0x1F_FFFF) != Some(0xB8) || i.words[1] >> 25 != 0x7D {
                return Err(ShaderError::Unsupported { offset: i.offset, what: "a load from the global table other than dword 46" });
            }
            let mov = [0xBE80_03FF | sdata << 16, self.esgs_units];
            for (k, w) in mov.iter().enumerate() {
                out[i.offset + 4 * k..i.offset + 4 * k + 4].copy_from_slice(&w.to_le_bytes());
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use crate::ir::{self, Reg};
    use crate::{Container, FourCC, HwStage};

    /// `VICTORY_GS_CENSUS=1`: every geometry container of the native cache translates, and
    /// dxil.dll takes it.
    #[test]
    fn every_geometry_container_translates() {
        if std::env::var_os("VICTORY_GS_CENSUS").is_none() {
            return;
        }
        let dir = ::host::paths::cache_dir().join("shader");
        let mut v = crate::emit::validator::Validator::load(crate::emit::validator::Validator::default_path().as_deref()).unwrap();
        let (mut ok, mut why): (usize, std::collections::BTreeMap<String, usize>) = (0, Default::default());
        for l in std::fs::read_to_string(dir.join("containers.tsv")).unwrap().lines().skip(1) {
            let f: Vec<&str> = l.split('\t').collect();
            if !f[2].starts_with("gs") {
                continue;
            }
            let c = std::fs::read(dir.join("containers").join(format!("{}.dxbc", f[4]))).unwrap();
            let r = crate::emit::translate(&c).map_err(|e| e.to_string()).and_then(|mut h| v.validate(&mut h.dxil).map_err(|e| e.lines().find(|l| l.contains("rror")).unwrap_or("").to_string()));
            match r {
                Ok(()) => ok += 1,
                Err(e) => *why.entry(e).or_default() += 1,
            }
        }
        eprintln!("geometry: {ok} translated and valid; not: {why:#?}");
        assert!(why.is_empty());
    }

    /// `VICTORY_GS_CENSUS=1`: every geometry container of the native cache: its signatures, its
    /// emits (count, and whether one sits off the entry's straight line), its loads through
    /// s[0:1] / s[8:9] (the global table) and the system registers it reads.
    #[test]
    fn census() {
        if std::env::var_os("VICTORY_GS_CENSUS").is_none() {
            return;
        }
        let dir = ::host::paths::cache_dir().join("shader");
        let mut shapes: std::collections::BTreeMap<String, usize> = Default::default();
        for l in std::fs::read_to_string(dir.join("containers.tsv")).unwrap().lines().skip(1) {
            let f: Vec<&str> = l.split('\t').collect();
            if !f[2].starts_with("gs") {
                continue;
            }
            let bytes = std::fs::read(dir.join("containers").join(format!("{}.dxbc", f[4]))).unwrap();
            let c = Container::parse(&bytes).unwrap();
            let sig = |cc| {
                c.part(cc).map_or(String::new(), |p| {
                    let d = p.data;
                    let u = |o: usize| u32::from_le_bytes(d[o..o + 4].try_into().unwrap());
                    (0..u(0) as usize)
                        .map(|i| {
                            let at = u(4) as usize + 32 * i;
                            let n = &d[u(at + 4) as usize..];
                            let n = String::from_utf8_lossy(&n[..n.iter().position(|&b| b == 0).unwrap()]).into_owned();
                            format!("{n}{}:r{}:{:x}:t{}", u(at + 8), u(at + 20), d[at + 24], u(at + 16))
                        })
                        .collect::<Vec<_>>()
                        .join(",")
                })
            };
            let n = crate::native_programs(c.part(FourCC::DXIL).unwrap().data).unwrap().into_iter().find(|p| p.stage == HwStage::Gs).unwrap();
            let p = ir::build(&n.patched_code(), n.wave64, n.vgprs).unwrap();
            let mut emits = Vec::new();
            let mut table = Vec::new();
            let mut sys = std::collections::BTreeSet::new();
            let mut ds_max = 0u32;
            for (b, blk) in p.blocks.iter().enumerate() {
                for i in &blk.insts {
                    let name = i.name();
                    if name == "s_sendmsg" {
                        if let crate::gfx10::Fields::Sopp { imm } = i.fields {
                            emits.push(format!("b{b}:{imm:#x}"));
                        }
                    }
                    if name.starts_with("s_load") {
                        table.push(format!("{name}@{:#x}", i.machine.offset));
                    }
                    if name.starts_with("ds_") {
                        if let crate::gfx10::Fields::Ds { offset0, offset1, .. } = i.fields {
                            ds_max = ds_max.max(u32::from(offset0)).max(u32::from(offset1));
                        }
                    }
                    for (r, v) in &i.reads {
                        // values no instruction wrote: the program's inputs
                        let written = p.blocks.iter().flat_map(|b| b.insts.iter()).any(|j| j.writes.iter().any(|w| w.1 == *v));
                        if !written {
                            match r {
                                Reg::S(s) if *s < 8 => {
                                    sys.insert(format!("s{s}"));
                                }
                                Reg::V(x) if *x < 8 => {
                                    sys.insert(format!("v{x}"));
                                }
                                _ => {}
                            }
                        }
                    }
                }
            }
            let shape = format!(
                "blocks {} | in {} | out {} | sendmsg {} | loads {} | inputs {:?} | ds offset max {ds_max}",
                p.blocks.len(),
                sig(FourCC::ISG1),
                sig(FourCC::OSG1),
                emits.join(" "),
                table.len(),
                sys
            );
            *shapes.entry(shape).or_default() += 1;
        }
        for (s, n) in &shapes {
            eprintln!("{n:4} {s}");
        }
        eprintln!("{} shapes", shapes.len());
    }
}
