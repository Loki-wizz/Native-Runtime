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

    /// Each program's container hash (index.tsv), read once.
    pub(crate) fn hashes() -> std::collections::HashMap<String, String> {
        let dir = host::paths::cache_dir().join("shader");
        std::fs::read_to_string(dir.join("index.tsv")).unwrap().lines().skip(1).map(|l| {
            let f: Vec<&str> = l.split('\t').collect();
            (f[0].to_string(), f[6].to_string())
        }).collect()
    }

    /// A program's lifter environment from its container (as shader-tool's lift does), and its
    /// mesh limits.
    pub(crate) fn env(hash: &str, tag: u16) -> (crate::lift::Env, Option<[u32; 3]>) {
        let dir = host::paths::cache_dir().join("shader");
        let d = std::fs::read(dir.join("containers").join(format!("{hash}.dxbc"))).unwrap();
        let psv = crate::container::chunk(&d, b"PSV0");
        let e = crate::lift::Env {
            rootsig: crate::container::chunk(&d, b"PRIV").and_then(|c| crate::rootsig::decode(c, tag).ok()),
            psv_inputs: psv.and_then(|c| crate::sig::psv(c).ok()).map(|p| p.inputs),
            numthreads: psv.and_then(crate::sig::psv_numthreads),
            // Lane D's wiring adds the mesh limits (the second value) as `mesh`.
            ..Default::default()
        };
        (e, psv.and_then(crate::ngg::emit::psv_mesh))
    }

    /// The NGG_N (default 10) shortest programs that emit every primitive, lifted through the
    /// skeleton and compiled by DXC as mesh shaders, over 8 worker threads; refusals counted by
    /// reason.
    #[test]
    #[ignore]
    fn lift_every_primitive() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::Mutex;
        let n: usize = std::env::var("NGG_N").map_or(10, |v| v.parse().unwrap());
        let progs: Vec<_> = class("every primitive").into_iter().take(n).collect();
        let hashes = hashes();
        let tag = crate::pack::Sites::load(&host::paths::sites_dir().join("shader.pack.txt")).unwrap().get("priv_tag").unwrap() as u16;
        let next = AtomicUsize::new(0);
        let (lifted, valid) = (AtomicUsize::new(0), AtomicUsize::new(0));
        let why: Mutex<std::collections::BTreeMap<String, Vec<String>>> = Default::default();
        let t0 = std::time::Instant::now();
        std::thread::scope(|sc| {
            for _ in 0..8 {
                sc.spawn(|| {
                    let dxc = crate::dxc::Dxc::new().unwrap();
                    while let Some((k, p)) = progs.get(next.fetch_add(1, Ordering::Relaxed)) {
                        #[allow(unused_mut)]
                        let (mut e, _mesh) = env(&hashes[k], tag);
                        let r = crate::lift::lift_with(k, p, &e).and_then(|l| {
                            lifted.fetch_add(1, Ordering::Relaxed);
                            dxc.compile(&l.hlsl, l.profile, crate::lift::DXC_ARGS).map_err(|e| format!("DXC: {}", e.lines().next().unwrap_or("")))
                        });
                        match r {
                            Ok(_) => {
                                valid.fetch_add(1, Ordering::Relaxed);
                            }
                            Err(e) => why.lock().unwrap().entry(e).or_default().push(k.clone()),
                        }
                    }
                });
            }
        });
        println!("{} programs in {:.1} s: {} lifted, {} compiled and validated as mesh shaders", progs.len(), t0.elapsed().as_secs_f64(), lifted.into_inner(), valid.into_inner());
        let mut v: Vec<_> = why.into_inner().unwrap().into_iter().collect();
        v.sort_by_key(|x| std::cmp::Reverse(x.1.len()));
        for (w, ks) in v {
            println!("{:5}  {w}  ({})", ks.len(), ks.iter().take(3).cloned().collect::<Vec<_>>().join(", "));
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

#[cfg(test)]
mod timing {
    /// Where the structurer's time goes on mesh programs: the structured form (thread graph and
    /// tree) against the check on synthetic lanes, for both wave sizes as the lifter asks.
    /// NGG_N programs spread over the class by length (default 60).
    #[test]
    #[ignore]
    fn structurer_time() {
        use std::time::Instant;
        let n: usize = std::env::var("NGG_N").map_or(60, |v| v.parse().unwrap());
        let progs = super::tests::class(&std::env::var("NGG_CLASS").unwrap_or("every primitive".into()));
        let step = (progs.len() / n).max(1);
        let (mut t_form, mut t_check, mut count) = (0f64, 0f64, 0);
        let mut slow: Vec<(f64, String, usize)> = Vec::new();
        for (k, p) in progs.iter().step_by(step).take(n) {
            let code = crate::isa::decode(&p.code).unwrap();
            for w64 in [true, false] {
                let a = Instant::now();
                let f = crate::structure::check::structured(&code, w64);
                let b = Instant::now();
                if f.is_ok() {
                    let _ = crate::structure::structure(&code, w64, 64);
                }
                let c = Instant::now();
                t_form += (b - a).as_secs_f64();
                t_check += (c - b).as_secs_f64();
                slow.push(((c - a).as_secs_f64(), format!("{k} w64 {w64} {}", if f.is_ok() { "ok" } else { "refused" }), code.len()));
            }
            count += 1;
        }
        slow.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
        println!("{count} programs: form {t_form:.1} s, check (incl. a second form) {t_check:.1} s; per 1,000 programs {:.0} s", (t_form + t_check) * 1000.0 / count as f64);
        for (t, w, len) in slow.iter().take(8) {
            println!("{t:8.2} s  {w}  {len} instructions");
        }
    }
}

#[cfg(test)]
mod timing_split {
    /// One program (NGG_KEY): the check's two halves per seed, wave simulation and tree run.
    #[test]
    #[ignore]
    fn check_split() {
        use std::time::Instant;
        let key = std::env::var("NGG_KEY").unwrap();
        let b = std::fs::read(crate::programs_dir().join(format!("{key}.prog"))).unwrap();
        let code = crate::isa::decode(&crate::store::Program::from_bytes(&b).unwrap().code).unwrap();
        let st = crate::structure::check::structured(&code, true).unwrap();
        let (mut tw, mut tt) = (0f64, 0f64);
        for s in 0..64u64 {
            let seed = crate::structure::sim::mix(0x5eed, s);
            let a = Instant::now();
            let (w, _) = crate::structure::sim::wave(&code, 64, seed, 60_000);
            let b = Instant::now();
            let t = crate::structure::check::run_tree(&st.body, &st, &code, 64, seed, 240_000);
            let c = Instant::now();
            tw += (b - a).as_secs_f64();
            tt += (c - b).as_secs_f64();
            if s == 0 {
                println!("trace lengths: wave lane0 {}, tree lane0 {}", w[0].len(), t[0].0.len());
            }
        }
        println!("64 seeds: wave {tw:.3} s, tree {tt:.3} s");
    }
}

#[cfg(test)]
mod why_structure {
    /// The structurer's verdict on one program (NGG_KEY) for each wave size.
    #[test]
    #[ignore]
    fn verdict() {
        let key = std::env::var("NGG_KEY").unwrap();
        let b = std::fs::read(crate::programs_dir().join(format!("{key}.prog"))).unwrap();
        let code = crate::isa::decode(&crate::store::Program::from_bytes(&b).unwrap().code).unwrap();
        for w64 in [true, false] {
            println!("w64 {w64}: {:?}", crate::structure::structure(&code, w64, 64).map(|_| "ok").map_err(|e| e.why));
        }
    }
}
