//! (lane G) What a converted mesh program costs: each mesh program of an `xlate build` output
//! folder, its DXIL disassembled and every instruction put in one class of construct, against the
//! console program's own instruction count (the GFX10 code the console compiler made for the same
//! outputs). `VICTORY_MESH_COST=<xlate out folder>`; `VICTORY_MESH_SET=<file>`: a second tally
//! over the keys (32-hex digests) the file names; `VICTORY_MESH_COST_TSV=<file>`: one row per
//! program. Reads no game files beyond the build's own output.

use std::collections::{BTreeMap, HashSet};

/// The construct an instruction line of a DXIL disassembly belongs to.
fn class(l: &str) -> Option<&'static str> {
    let t = l.trim_start();
    let is_inst = t.starts_with('%') && t.contains(" = ")
        || ["store ", "call ", "br ", "ret ", "switch ", "unreachable"].iter().any(|p| t.starts_with(p));
    if !is_inst || t.starts_with(';') {
        return None;
    }
    let lds = t.contains("addrspace(3)");
    Some(if t.contains("@dx.op.barrier") {
        "group barrier"
    } else if t.contains("@dx.op.wave") || t.contains("@dx.op.quad") {
        "wave op"
    } else if t.contains("@dx.op.storeVertexOutput") || t.contains("@dx.op.storePrimitiveOutput") || t.contains("@dx.op.emitIndices") || t.contains("@dx.op.setMeshOutputCounts") {
        "mesh output"
    } else if t.contains("@dx.op.cbufferLoad") {
        "constant read (root/cbuffer)"
    } else if t.contains("@dx.op.rawBufferLoad") || t.contains("@dx.op.bufferLoad") || t.contains("@dx.op.textureLoad") || t.contains("@dx.op.sample") || t.contains("@dx.op.textureGather") {
        "memory read"
    } else if t.contains("@dx.op.annotateHandle") {
        "handle annotation (free)"
    } else if t.contains("@dx.op.createHandle") {
        "resource handle from heap"
    } else if t.contains("@dx.op.rawBufferStore") || t.contains("@dx.op.bufferStore") || t.contains("@dx.op.textureStore") || t.contains("atomic") {
        "memory write"
    } else if lds && (t.contains(" load ") || t.starts_with("store ") || t.contains("getelementptr") || t.contains("atomicrmw") || t.contains("cmpxchg")) {
        "groupshared (LDS) access"
    } else if t.contains(" alloca ") {
        "per-lane array (alloca)"
    } else if t.contains(" load ") || t.starts_with("store ") || t.contains("getelementptr") {
        "per-lane array access"
    } else if t.contains(" phi ") {
        "phi"
    } else if t.starts_with("br ") || t.starts_with("switch ") || t.starts_with("ret ") || t.starts_with("unreachable") {
        "branch"
    } else if t.contains(" select ") {
        "select"
    } else if t.contains(" icmp ") || t.contains(" fcmp ") {
        "compare"
    } else if t.contains(" bitcast ") {
        "bitcast (free)"
    } else if [" zext ", " sext ", " trunc ", " fptoui ", " fptosi ", " uitofp ", " sitofp ", " fpext ", " fptrunc ", " inttoptr ", " ptrtoint "].iter().any(|c| t.contains(c)) {
        "conversion"
    } else if t.contains("@dx.op.") {
        "other dx.op (math)"
    } else if t.contains(" i1 ") {
        "arithmetic on lane bits (i1)"
    } else if t.contains(" i64 ") {
        "arithmetic i64"
    } else if [" fadd ", " fsub ", " fmul ", " fdiv ", " frem "].iter().any(|o| t.contains(o)) {
        "arithmetic float"
    } else if [" and ", " or ", " xor ", " shl ", " lshr ", " ashr "].iter().any(|o| t.contains(o)) {
        "arithmetic integer bits/shifts"
    } else {
        "arithmetic integer add/mul/other"
    })
}

#[derive(Default, Clone)]
struct Tally {
    programs: usize,
    console: usize,
    dxil: usize,
    by: BTreeMap<&'static str, usize>,
    alloca_dwords: usize,
    lds_dwords: usize,
    with_barrier: usize,
    barriers: usize,
    /// Declared output bytes per group (vertices x rows x 16 + primitives x 16), threads.
    out_bytes: usize,
    threads: usize,
    max_v: usize,
}

impl Tally {
    fn add(&mut self, o: &Tally) {
        self.programs += o.programs;
        self.console += o.console;
        self.dxil += o.dxil;
        for (k, v) in &o.by {
            *self.by.entry(k).or_default() += v;
        }
        self.alloca_dwords += o.alloca_dwords;
        self.lds_dwords += o.lds_dwords;
        self.with_barrier += o.with_barrier;
        self.barriers += o.barriers;
        self.out_bytes += o.out_bytes;
        self.threads += o.threads;
        self.max_v += o.max_v;
    }
    fn print(&self, what: &str) {
        eprintln!(
            "{what}: {} programs; console instructions {} (mean {:.0}), DXIL instructions {} (mean {:.0}, {:.2}x); barriers {} in {} programs; per-lane arrays {} dwords (mean {:.1}); groupshared {} dwords (mean {:.1})",
            self.programs,
            self.console,
            self.console as f64 / self.programs.max(1) as f64,
            self.dxil,
            self.dxil as f64 / self.programs.max(1) as f64,
            self.dxil as f64 / self.console.max(1) as f64,
            self.barriers,
            self.with_barrier,
            self.alloca_dwords,
            self.alloca_dwords as f64 / self.programs.max(1) as f64,
            self.lds_dwords,
            self.lds_dwords as f64 / self.programs.max(1) as f64,
        );
        let n = self.programs.max(1) as f64;
        eprintln!("  declared outputs per group: mean {:.0} bytes; threads per group mean {:.0}; max vertices mean {:.0}", self.out_bytes as f64 / n, self.threads as f64 / n, self.max_v as f64 / n);
        let mut v: Vec<_> = self.by.iter().collect();
        v.sort_by_key(|x| std::cmp::Reverse(*x.1));
        for (k, n) in v {
            eprintln!("  {:>9} {:5.1}%  {k}", n, 100.0 * *n as f64 / self.dxil.max(1) as f64);
        }
    }
}

/// Dwords of the `[N x i32]`-style array types in `t` (nested arrays multiply).
fn array_dwords(t: &str) -> usize {
    let mut n = 1usize;
    let mut rest = t;
    let mut any = false;
    while let Some(at) = rest.find('[') {
        let r = &rest[at + 1..];
        let Some(x) = r.find(" x ") else { break };
        let Ok(k) = r[..x].trim().parse::<usize>() else { break };
        n *= k;
        any = true;
        rest = &r[x + 3..];
    }
    if !any {
        return 1;
    }
    if rest.trim_start().starts_with("double") || rest.trim_start().starts_with("i64") { n * 2 } else { n }
}

fn tally(dis: &str) -> Tally {
    let mut t = Tally { programs: 1, ..Default::default() };
    let mut in_main = false;
    for l in dis.lines() {
        if l.starts_with("@") && l.contains("addrspace(3) global") {
            t.lds_dwords += array_dwords(l.split("global").nth(1).unwrap_or(""));
        }
        if l.starts_with("define ") {
            in_main = true;
            continue;
        }
        if in_main && l.starts_with('}') {
            in_main = false;
        }
        if !in_main {
            continue;
        }
        if let Some(c) = class(l) {
            t.dxil += 1;
            *t.by.entry(c).or_default() += 1;
            if c == "group barrier" {
                t.barriers += 1;
            }
            if c == "per-lane array (alloca)" {
                t.alloca_dwords += array_dwords(l.split(" alloca ").nth(1).unwrap_or(""));
            }
        }
    }
    t.with_barrier = (t.barriers > 0) as usize;
    t
}

#[test]
fn mesh_cost_census() {
    let Some(out) = std::env::var_os("VICTORY_MESH_COST").map(std::path::PathBuf::from) else { return };
    let set: HashSet<String> = std::env::var("VICTORY_MESH_SET")
        .ok()
        .and_then(|f| std::fs::read_to_string(f).ok())
        .map(|s| s.split(|c: char| c.is_whitespace()).filter(|w| w.len() == 32).map(String::from).collect())
        .unwrap_or_default();
    let index = std::fs::read_to_string(out.join("index.tsv")).unwrap();
    // mesh rows: key, layout hash, name (the console container is the native cache's, by layout hash)
    let rows: Vec<(String, String, String)> = index
        .lines()
        .filter_map(|l| {
            let f: Vec<&str> = l.split('\t').collect();
            (f.get(3) == Some(&"ms")).then(|| (f[0].to_string(), f[1].to_string(), f[4].to_string()))
        })
        .collect();
    let containers = host::paths::cache_dir().join("shader").join("containers");
    let next = std::sync::atomic::AtomicUsize::new(0);
    let results: std::sync::Mutex<Vec<(String, String, Tally)>> = Default::default();
    let failed = std::sync::atomic::AtomicUsize::new(0);
    std::thread::scope(|s| {
        for _ in 0..8 {
            s.spawn(|| {
                let dxc = shader::dxc::Dxc::new().unwrap();
                loop {
                    let k = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let Some((key, lh, name)) = rows.get(k) else { break };
                    let r = (|| {
                        let dxil = std::fs::read(out.join("dxil").join(format!("{key}.dxil"))).ok()?;
                        let dis = dxc.disassemble(&dxil).ok()?;
                        let mut t = tally(&dis);
                        let c = std::fs::read(containers.join(format!("{lh}.dxbc"))).ok()?;
                        let c = xlate::Container::parse(&c).ok()?;
                        let n = xlate::native::native_programs(c.part(xlate::FourCC::DXIL)?.data).ok()?.into_iter().find(|n| n.stage == xlate::native::HwStage::Ms)?;
                        t.console = shader::isa::decode(&n.code).ok()?.len();
                        if let xlate::native::StageIo::Ms(m) = &n.io {
                            let rows = m.outputs.iter().map(|o| o.row as usize + 1).max().unwrap_or(0) + 1;
                            t.out_bytes = m.max_vertices as usize * rows * 16 + m.max_primitives as usize * 16;
                            t.threads = m.threads as usize;
                            t.max_v = m.max_vertices as usize;
                        }
                        Some(t)
                    })();
                    match r {
                        Some(t) => results.lock().unwrap().push((key.clone(), name.clone(), t)),
                        None => {
                            failed.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        }
                    }
                }
            });
        }
    });
    let results = results.into_inner().unwrap();
    // declared output bytes per group, by band (all / the set)
    let bands = [8192usize, 16384, 24576, 32768, usize::MAX];
    let mut hist = [[0usize; 5]; 2];
    for (k, _, t) in &results {
        let b = bands.iter().position(|&x| t.out_bytes <= x).unwrap();
        hist[0][b] += 1;
        hist[1][b] += set.contains(k) as usize;
    }
    eprintln!("declared output bytes per group (<=8K, <=16K, <=24K, <=32K, more): all {:?}, set {:?}", hist[0], hist[1]);
    let (mut all, mut scene) = (Tally::default(), Tally::default());
    let mut tsv = String::from("key\tname\tconsole\tdxil\tbarriers\talloca_dwords\tlds_dwords\twave_ops\tarray_access\n");
    for (k, n, t) in &results {
        all.add(t);
        if set.contains(k) {
            scene.add(t);
        }
        tsv += &format!(
            "{k}\t{n}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\n",
            t.console,
            t.dxil,
            t.barriers,
            t.alloca_dwords,
            t.lds_dwords,
            t.by.get("wave op").unwrap_or(&0),
            t.by.get("per-lane array access").unwrap_or(&0)
        );
    }
    eprintln!("mesh rows {}, measured {}, not measured {}", rows.len(), results.len(), failed.into_inner());
    all.print("all mesh programs of the build");
    if !set.is_empty() {
        scene.print("the set's mesh programs");
    }
    if let Ok(f) = std::env::var("VICTORY_MESH_COST_TSV") {
        std::fs::write(f, tsv).unwrap();
    }
}
