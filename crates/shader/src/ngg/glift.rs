//! Lane G: corpus lift of the mesh stage (ignored test; needs the extracted programs). Refusals
//! by reason, shortest program first. NGG_CLASSES (census classes) or NGG_KEYS (a file of keys).

#[cfg(test)]
mod tests {
    #[test]
    #[ignore]
    fn lift_cull_classes() {
        let dir = host::paths::cache_dir().join("shader");
        let classes: Vec<String> = std::env::var("NGG_CLASSES").unwrap_or("cull in place,cull and compact,every primitive".into()).split(',').map(String::from).collect();
        // NGG_KEYS: a file of program keys (first column) to take instead of the classes.
        let only: Option<std::collections::HashSet<String>> = std::env::var("NGG_KEYS").ok().map(|f| std::fs::read_to_string(f).unwrap().lines().filter_map(|l| l.split(char::from(9)).next().map(String::from)).collect());
        let n: usize = std::env::var("NGG_N").map_or(usize::MAX, |v| v.parse().unwrap());
        let mut keys: Vec<(usize, String)> = std::fs::read_to_string(dir.join("ngg.tsv"))
            .unwrap()
            .lines()
            .skip(1)
            .filter_map(|l| {
                let c: Vec<&str> = l.split('\t').collect();
                (only.as_ref().map_or(classes.iter().any(|x| x == c[1]), |o| o.contains(c[0]))).then(|| c[0].to_string())
            })
            .map(|k| (std::fs::metadata(crate::programs_dir().join(format!("{k}.prog"))).unwrap().len() as usize, k))
            .collect();
        keys.sort();
        keys.truncate(n);
        let sites = crate::pack::Sites::load(&host::paths::sites_dir().join("shader.pack.txt")).unwrap();
        let tag = sites.get("priv_tag").unwrap() as u16;
        let index: std::collections::HashMap<String, String> = std::fs::read_to_string(dir.join("index.tsv")).unwrap().lines().skip(1).map(|l| {
            let f: Vec<&str> = l.split('\t').collect();
            (f[0].to_string(), f[6].to_string())
        }).collect();
        let next = std::sync::atomic::AtomicUsize::new(0);
        let why = std::sync::Mutex::new(std::collections::BTreeMap::<String, Vec<String>>::new());
        let out = dir.join("hlsl");
        std::fs::create_dir_all(&out).unwrap();
        std::thread::scope(|sc| {
            for _ in 0..8 {
                sc.spawn(|| {
                    let dxc = crate::dxc::Dxc::new().unwrap();
                    loop {
                        let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        let Some((_, k)) = keys.get(i) else { break };
                        let b = std::fs::read(crate::programs_dir().join(format!("{k}.prog"))).unwrap();
                        let p = crate::store::Program::from_bytes(&b).unwrap();
                        let d = std::fs::read(dir.join("containers").join(format!("{}.dxbc", index[k]))).unwrap();
                        let env = crate::lift::Env::from_container(&d, tag);
                        let r = crate::lift::lift_with(k, &p, &env).and_then(|l| {
                            std::fs::write(out.join(format!("{k}.hlsl")), &l.hlsl).unwrap();
                            dxc.compile(&l.hlsl, l.profile, crate::lift::DXC_ARGS).map_err(|e| format!("DXC: {}", e.lines().find(|l| l.contains("error")).unwrap_or("")))
                        });
                        let key = match r {
                            Ok(o) if o.get(4..20).is_some_and(|d| d.iter().any(|&b| b != 0)) => "validated".to_string(),
                            Ok(_) => "compiled, not validated".to_string(),
                            Err(e) => e,
                        };
                        why.lock().unwrap().entry(key).or_default().push(k.clone());
                    }
                });
            }
        });
        let mut v: Vec<_> = why.into_inner().unwrap().into_iter().collect();
        v.sort_by_key(|x| std::cmp::Reverse(x.1.len()));
        // NGG_OUT: every key with its reason, one per line.
        if let Ok(f) = std::env::var("NGG_OUT") {
            std::fs::write(f, v.iter().flat_map(|(w, ks)| ks.iter().map(move |k| format!("{k}	{w}
"))).collect::<String>()).unwrap();
        }
        for (w, ks) in v {
            println!("{:5}  {}  (e.g. {})", ks.len(), w.chars().take(200).collect::<String>(), ks[0]);
        }
    }
}

