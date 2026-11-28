//! (lane G) The console's legacy geometry programs (hardware GS stage, NGG off) as `gs_6_6`.

#[cfg(test)]
mod tests {
    use crate::ir::{self, Reg};
    use crate::{Container, FourCC, HwStage};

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
