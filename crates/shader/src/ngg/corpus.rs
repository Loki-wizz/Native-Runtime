//! Corpus runs for the NGG stage (ignored tests; they need the extracted programs).

#[cfg(test)]
mod tests {
    /// The programs of one census class, shortest code first: (key, program).
    pub(crate) fn class(name: &str) -> Vec<(String, crate::store::Program)> {
        let dir = host::paths::cache_dir().join("shader");
        let mut v: Vec<(String, crate::store::Program)> = std::fs::read_to_string(dir.join("ngg.tsv"))
            .unwrap()
            .lines()
            .skip(1)
            .filter_map(|l| {
                let c: Vec<&str> = l.split('\t').collect();
                (c[1] == name).then(|| c[0].to_string())
            })
            .map(|k| {
                let b = std::fs::read(crate::programs_dir().join(format!("{k}.prog"))).unwrap();
                (k, crate::store::Program::from_bytes(&b).unwrap())
            })
            .collect();
        v.sort_by_key(|p| (p.1.code.len(), p.0.clone()));
        v
    }

    /// A program's lifter environment from its container (as shader-tool's lift does).
    pub(crate) fn env(key: &str) -> crate::lift::Env {
        let dir = host::paths::cache_dir().join("shader");
        let sites = crate::pack::Sites::load(&host::paths::sites_dir().join("shader.pack.txt")).unwrap();
        let tag = sites.get("priv_tag").unwrap() as u16;
        let hash = std::fs::read_to_string(dir.join("index.tsv")).unwrap().lines().find_map(|l| l.strip_prefix(&format!("{key}\t")).map(|r| r.split('\t').nth(5).unwrap().to_string())).unwrap();
        let d = std::fs::read(dir.join("containers").join(format!("{hash}.dxbc"))).unwrap();
        let psv = crate::container::chunk(&d, b"PSV0");
        crate::lift::Env {
            rootsig: crate::container::chunk(&d, b"PRIV").and_then(|c| crate::rootsig::decode(c, tag).ok()),
            psv_inputs: psv.and_then(|c| crate::sig::psv(c).ok()).map(|p| p.inputs),
            numthreads: psv.and_then(crate::sig::psv_numthreads),
            // Lane D's wiring adds the mesh limits: `mesh: psv.and_then(crate::ngg::emit::psv_mesh)`.
            ..Default::default()
        }
    }

    /// The ten shortest programs that emit every primitive, lifted through the skeleton and
    /// compiled by DXC as mesh shaders; refusals counted by reason. NGG_N sets how many.
    #[test]
    #[ignore]
    fn lift_every_primitive() {
        let n: usize = std::env::var("NGG_N").map_or(10, |v| v.parse().unwrap());
        let dxc = crate::dxc::Dxc::new().unwrap();
        let mut why: std::collections::BTreeMap<String, Vec<String>> = Default::default();
        let (mut lifted, mut valid) = (0, 0);
        for (k, p) in class("every primitive").iter().take(n) {
            let e = env(k);
            let r = crate::lift::lift_with(k, p, &e).and_then(|l| {
                lifted += 1;
                dxc.compile(&l.hlsl, l.profile, crate::lift::DXC_ARGS).map_err(|e| format!("DXC: {}", e.lines().next().unwrap_or("")))
            });
            match r {
                Ok(_) => valid += 1,
                Err(e) => why.entry(e).or_default().push(k.clone()),
            }
            println!("{k} {} dwords, threads {:?}", p.code.len() / 4, e.numthreads);
        }
        println!("{n} programs: {lifted} lifted, {valid} compiled and validated as mesh shaders");
        let mut v: Vec<_> = why.into_iter().collect();
        v.sort_by_key(|x| std::cmp::Reverse(x.1.len()));
        for (w, ks) in v {
            println!("{:4}  {w}  ({})", ks.len(), ks.iter().take(3).cloned().collect::<Vec<_>>().join(", "));
        }
    }
}

#[cfg(test)]
mod launch {
    /// How the launch registers are read over a class (NGG_CLASS, default every primitive):
    /// each (register, instruction and constants) with the number of programs.
    #[test]
    #[ignore]
    fn launch_reads() {
        let class = std::env::var("NGG_CLASS").unwrap_or("every primitive".into());
        let mut n: std::collections::BTreeMap<(String, String), usize> = Default::default();
        let progs = super::tests::class(&class);
        for (_, p) in &progs {
            for r in crate::ngg::census::launch_reads(&crate::isa::decode(&p.code).unwrap()) {
                *n.entry(r).or_default() += 1;
            }
        }
        let mut v: Vec<_> = n.into_iter().collect();
        v.sort_by(|a, b| a.0 .0.cmp(&b.0 .0).then(b.1.cmp(&a.1)));
        println!("{} programs of {class}", progs.len());
        for ((r, f), c) in v.iter().filter(|x| x.1 * 100 >= progs.len()) {
            println!("{c:5}  {r:4}  {f}");
        }
    }
}
