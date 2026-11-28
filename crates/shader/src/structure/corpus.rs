//! Runs over the real extracted programs (`programs_dir()`), skipped when the cache is absent.
//! `cargo test --release -p shader structure::corpus -- --ignored --nocapture`.

use super::ops::*;
use crate::isa::{decode, Inst};
use crate::store::{Program, COMPUTE};
use std::collections::BTreeMap;

/// Every program in the cache: (key, program, decoded code), compute only when `compute`.
pub fn programs(compute: bool) -> Vec<(String, Program, Vec<Inst>)> {
    let dir = crate::programs_dir();
    let Ok(rd) = std::fs::read_dir(&dir) else {
        eprintln!("skipped: no programs at {}", dir.display());
        return Vec::new();
    };
    // STRUCTURE_KEYS=<file>: only the keys listed there (one per line), any stage.
    let keys: Option<std::collections::HashSet<String>> = std::env::var("STRUCTURE_KEYS").ok().map(|f| std::fs::read_to_string(f).unwrap().lines().map(|l| l.trim().to_string()).filter(|l| !l.is_empty()).collect());
    let compute = compute && keys.is_none();
    let mut out = Vec::new();
    for e in rd.flatten() {
        let p = e.path();
        if p.extension().is_none_or(|x| x != "prog") {
            continue;
        }
        if keys.as_ref().is_some_and(|k| !k.contains(&*p.file_stem().unwrap().to_string_lossy())) {
            continue;
        }
        let Ok(prog) = Program::from_bytes(&std::fs::read(&p).unwrap()) else { continue };
        if compute && prog.stage != COMPUTE {
            continue;
        }
        let Ok(code) = decode(&prog.code) else { continue };
        out.push((p.file_stem().unwrap().to_string_lossy().into_owned(), prog, code));
    }
    out.sort_by(|a, b| a.0.cmp(&b.0));
    out
}

/// How the compute programs write exec: each writer as "name dst, src0, src1" with registers
/// generalised, counted, with one example program.
#[test]
#[ignore]
fn survey_exec_writers() {
    let mut forms: BTreeMap<String, (usize, String)> = BTreeMap::new();
    let ps = programs(true);
    for (key, _, code) in &ps {
        for (k, i) in code.iter().enumerate() {
            if !writes_exec(i) {
                continue;
            }
            let g = |c: u32| {
                let s = operand(c, i);
                if s.starts_with('s') && s[1..].parse::<u32>().is_ok() { "sN".to_string() } else if s.starts_with("lit") { "lit".into() } else { s }
            };
            let mut f = name(i).to_string();
            if let Some((_, d)) = vcmp(i) {
                f.push_str(&format!(" -> {}", g(d)));
            } else if let Some(d) = sdst(i) {
                f.push_str(&format!(" {}", g(d)));
                f.push_str(&format!(", {}", g(ssrc0(i))));
                if matches!(i.enc, crate::isa::Enc::Sop2) {
                    f.push_str(&format!(", {}", g(ssrc1(i))));
                }
            }
            if let Some(n) = code.get(k + 1).filter(|n| branch(n).is_some()) {
                f.push_str(&format!(" ; {}", name(n)));
            }
            let e = forms.entry(f).or_insert((0, key.clone()));
            e.0 += 1;
        }
    }
    let mut v: Vec<_> = forms.into_iter().collect();
    v.sort_by(|a, b| b.1 .0.cmp(&a.1 .0));
    println!("{} compute programs", ps.len());
    for (f, (n, ex)) in v {
        println!("{n:7} {f:70} {ex}");
    }
}

/// The per-thread graph of every compute program against the console's wave, lane for lane.
#[test]
#[ignore]
fn thread_graphs_match_the_wave() {
    use crate::census::{facts, Wave};
    let ps = programs(true);
    let mut why: BTreeMap<String, (usize, String)> = BTreeMap::new();
    let mut ok = 0;
    for (key, _, code) in &ps {
        let w = facts(code).wave;
        let (w64, lanes) = match w { Wave::W32 => (false, 32), _ => (true, 64) };
        let r = super::thread::build(code, w64).map_err(|(w, at)| format!("refused: {w} (at {at:#x})")).and_then(|g| {
            super::check::compare(code, lanes, 6, |l, seed, cap| super::check::run_graph(&g, code, l, seed, cap)).map(|_| g.nodes.len())
        });
        match r {
            Ok(_) => ok += 1,
            Err(e) => {
                let class = e.split(':').next().unwrap().to_string();
                let class = if class.starts_with("seed") { e.split(": ").nth(1).map(|x| x.split(" is").next().unwrap().replace(|c: char| c.is_ascii_digit(), "#")).unwrap_or(class) } else { e.split(" (at").next().unwrap().to_string() };
                let en = why.entry(class).or_insert((0, String::new()));
                en.0 += 1;
                if en.1.is_empty() {
                    en.1 = format!("{key}: {e}");
                }
            }
        }
    }
    println!("{} compute programs: {ok} match", ps.len());
    for (c, (n, ex)) in why {
        println!("{n:6} {c}
        e.g. {ex}");
    }
}

/// One program (STRUCTURE_KEY), with STRUCTURE_DEBUG set for details.
#[test]
#[ignore]
fn one() {
    use crate::census::{facts, Wave};
    let key = std::env::var("STRUCTURE_KEY").unwrap_or_default();
    let p = Program::from_bytes(&std::fs::read(crate::programs_dir().join(format!("{key}.prog"))).unwrap()).unwrap();
    let code = decode(&p.code).unwrap();
    let w64 = facts(&code).wave != Wave::W32;
    if std::env::var_os("STRUCTURE_TIME").is_some() {
        // Phase times: one graph build, the tree from it, the whole structuring (all rounds).
        let t = std::time::Instant::now();
        let g = super::thread::build(&code, w64);
        let tb = t.elapsed().as_secs_f64();
        let t = std::time::Instant::now();
        let tr = g.as_ref().ok().map(|g| super::tree::structure(g).is_ok());
        let tt = t.elapsed().as_secs_f64();
        let t = std::time::Instant::now();
        let st = super::check::structured(&code, w64);
        let ts = t.elapsed().as_secs_f64();
        println!("TIME build {tb:.2} s ({} nodes), tree {tt:.2} s ({tr:?}), structured {ts:.2} s (rounds {:?})", g.as_ref().map(|g| g.nodes.len()).unwrap_or(0), st.as_ref().map(|s| s.caps.rounds).ok());
    }
    match super::check::check(&code, w64, 6) {
        Ok((t, n)) => {
            if std::env::var_os("STRUCTURE_DEBUG").is_some() {
                println!("{t:#?}");
            }
            println!("Ok({n})");
            // STRUCTURE_SHOW=1: the tree, one line per node, instructions as offset ranges.
            if std::env::var_os("STRUCTURE_SHOW").is_some() {
                use super::tree::{Node, Test};
                fn show(ns: &[Node], d: usize, code: &[Inst]) {
                    let pad = "  ".repeat(d);
                    for n in ns {
                        match n {
                            Node::Code(v) => {
                                let (a, b) = (v.first().map_or(0, |x| code[x.0].off), v.last().map_or(0, |x| code[x.0].off));
                                let acts: std::collections::BTreeSet<String> = v.iter().map(|x| format!("{:?}", x.1)).collect();
                                println!("{pad}code {a:x}..{b:x} {acts:?}");
                            }
                            Node::If { test, then, els } => {
                                let t = match test {
                                    Test::Lane(c) => format!("lane {:x} r{}", code[c.at].off, c.reg),
                                    Test::Wave(c) => format!("wave {:x} r{}", code[c.at].off, c.reg),
                                    Test::Uniform(k) => format!("uniform {:x}", code[*k].off),
                                };
                                println!("{pad}if {t}");
                                show(then, d + 1, code);
                                if !els.is_empty() {
                                    println!("{pad}else");
                                    show(els, d + 1, code);
                                }
                            }
                            Node::Block(b) => {
                                println!("{pad}block");
                                show(b, d + 1, code);
                            }
                            Node::Loop(b) => {
                                println!("{pad}loop");
                                show(b, d + 1, code);
                            }
                            x => println!("{pad}{x:?}"),
                        }
                    }
                }
                show(&t.body, 0, &code);
            }
            // STRUCTURE_GROUP=<n>: the tree proven again as PC waves of n threads.
            if let Some(g) = std::env::var("STRUCTURE_GROUP").ok().and_then(|g| g.parse().ok()) {
                println!("GROUP {g}: {:?}", super::regrouped(&t, &code, w64, 6, g));
            }
        }
        Err(e) => {
            println!("Err({e})");
            if std::env::var_os("STRUCTURE_TREE").is_some() {
                if let Ok(st) = super::check::structured(&code, w64) {
                    println!("TREE {:?}", st.body);
                    println!("LANE_SCC {:?}", st.lane_scc);
                    println!("VOTES {:?}", st.wave_votes);
                    println!("MASK_DATA {:?}", st.mask_data);
                }
            }
            if let Ok(f) = std::env::var("STRUCTURE_TESTS") {
                let f = u32::from_str_radix(&f, 16).unwrap();
                if let Ok(g) = super::thread::build(&code, w64) {
                    for (n, x) in g.nodes.iter().enumerate() {
                        let hit = |k: usize| code[k].off == f;
                        let m = match &x.exit {
                            super::thread::Exit::Lane { cond, .. } | super::thread::Exit::Wave { cond, .. } => hit(cond.at),
                            super::thread::Exit::Uniform { branch, .. } => hit(*branch),
                            _ => false,
                        };
                        if m {
                            println!("node {n} act {:?}: {:?}", x.act, x.exit);
                        }
                    }
                }
            }
            if std::env::var_os("STRUCTURE_DEBUG").is_some() {
                if let Ok(g) = super::thread::build(&code, w64) {
                    for (n, x) in g.nodes.iter().enumerate() {
                        let r = |k: Option<&(usize, super::Act)>| k.map(|k| format!("{:#x}", code[k.0].off)).unwrap_or_default();
                        println!("{n:4} act {:?} [{}..{}] {:?}", x.act, r(x.insts.first()), r(x.insts.last()), x.exit);
                    }
                }
            }
        }
    }
}

/// The tree of every program (compute only unless STRUCTURE_ALL=1) against the console's
/// wave, lane for lane, in parallel. STRUCTURE_OUT=<path.md> writes the summary there and the
/// per-program verdicts beside it (.tsv).
#[test]
#[ignore]
fn trees_match_the_wave() {
    use crate::census::{facts, Wave};
    let all = std::env::var_os("STRUCTURE_ALL").is_some();
    let ps = programs(!all);
    let next = std::sync::atomic::AtomicUsize::new(0);
    let results = std::sync::Mutex::new(Vec::new());
    let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(8).min(8);
    std::thread::scope(|sc| {
        for _ in 0..threads {
            // Deep trees recurse deeply: a big stack per thread.
            std::thread::Builder::new().stack_size(256 << 20).spawn_scoped(sc, || loop {
                let k = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let Some((key, prog, code)) = ps.get(k) else { break };
                let f = facts(code);
                let w64 = f.wave != Wave::W32;
                let t0 = std::time::Instant::now();
                // STRUCTURE_PC32=1: wave64 programs checked as two 32-thread PC waves.
                let group = if w64 && std::env::var_os("STRUCTURE_PC32").is_some() { 32 } else if w64 { 64 } else { 32 };
                let r = std::panic::catch_unwind(|| super::check::check_in(code, w64, 4, Default::default(), group)).unwrap_or_else(|e| {
                    Err(format!("panicked: {}", e.downcast_ref::<&str>().copied().or(e.downcast_ref::<String>().map(|s| s.as_str())).unwrap_or("?")))
                });
                if t0.elapsed().as_secs() > 20 {
                    eprintln!("slow: {key} {:.0} s", t0.elapsed().as_secs_f64());
                }
                let waves = r.as_ref().map(|(t, _)| count_wave(&t.body)).unwrap_or(0);
                results.lock().unwrap().push((key.clone(), prog.stage, format!("{:?}", f.wave), r.map(|(t, _)| t.caps), waves));
                if k % 200 == 0 {
                    eprintln!("{k} of {}", ps.len());
                }
            })
            .unwrap();
        }
    });
    let mut rs = results.into_inner().unwrap();
    rs.sort_by(|a, b| a.0.cmp(&b.0));
    let mut why: BTreeMap<String, (usize, String)> = BTreeMap::new();
    let (mut ok, mut ok_wave) = (0, 0);
    let mut tsv = String::from("key\tstage\twave\tverdict\twave_tests\tseeds_compared\tseeds_capped\trun_instructions\tall_run\tskip_searches_cut\treason\n");
    for (key, stage, wave, r, waves) in &rs {
        match r {
            Ok(c) => {
                ok += 1;
                if *waves > 0 {
                    ok_wave += 1;
                }
                tsv.push_str(&format!("{key}\t{stage}\t{wave}\tstructured\t{waves}\t{}\t{}\t{}\t{}\t{}\t\n", c.seeds_compared, c.seeds_capped, c.run_instructions, c.all_run, c.skip_searches_cut));
            }
            Err(e) => {
                let class = e.split(':').next().unwrap().to_string();
                let class = if class.starts_with("seed") { format!("mismatch: {}", e.split(": ").nth(1).map(|x| x.split(" is").next().unwrap().replace(|c: char| c.is_ascii_digit(), "#")).unwrap_or(class)) } else { e.split(" (at").next().unwrap().to_string() };
                tsv.push_str(&format!("{key}\t{stage}\t{wave}\trefused\t\t\t\t\t\t\t{e}\n"));
                let en = why.entry(class).or_insert((0, String::new()));
                en.0 += 1;
                if en.1.is_empty() {
                    en.1 = format!("{key}: {e}");
                }
            }
        }
    }
    let mut md = format!("{} programs: {ok} structured and checked lane for lane ({ok_wave} of them ask the wave somewhere)\n\n| programs | reason | example |\n|---|---|---|\n", rs.len());
    let mut v: Vec<_> = why.into_iter().collect();
    v.sort_by(|a, b| b.1 .0.cmp(&a.1 .0));
    for (c, (n, ex)) in v {
        md.push_str(&format!("| {n} | {c} | {ex} |\n"));
    }
    println!("{md}");
    if let Some(out) = std::env::var_os("STRUCTURE_OUT") {
        let out = std::path::PathBuf::from(out);
        std::fs::write(&out, &md).unwrap();
        std::fs::write(out.with_extension("tsv"), tsv).unwrap();
    }
}

fn count_wave(t: &[super::Node]) -> usize {
    use super::{Node, Test};
    t.iter()
        .map(|n| match n {
            Node::If { test, then, els } => matches!(test, Test::Wave(_)) as usize + count_wave(then) + count_wave(els),
            Node::Block(b) | Node::Loop(b) => count_wave(b),
            _ => 0,
        })
        .sum()
}


/// Structure every program without checking (fast): which ones panic or are refused.
#[test]
#[ignore]
fn trees_build() {
    use crate::census::{facts, Wave};
    let mut bad = 0;
    for (key, _, code) in programs(std::env::var_os("STRUCTURE_ALL").is_none()) {
        let w64 = facts(&code).wave != Wave::W32;
        match std::panic::catch_unwind(|| super::check::structured(&code, w64)) {
            Ok(_) => {}
            Err(e) => {
                bad += 1;
                println!("{key}: panicked: {}", e.downcast_ref::<&str>().copied().or(e.downcast_ref::<String>().map(|s| s.as_str())).unwrap_or("?"));
            }
        }
    }
    println!("{bad} panicked");
}

/// Lane F's opaque regions: STRUCTURE_OPAQUE="key=first-last,first-last;key=..." (hex byte
/// offsets), each program structured with and without its regions.
#[test]
#[ignore]
fn opaque_regions() {
    use crate::census::{facts, Wave};
    let spec = std::env::var("STRUCTURE_OPAQUE").unwrap_or_default();
    for item in spec.split(';').filter(|s| !s.is_empty()) {
        let (key, ranges) = item.split_once('=').unwrap();
        let rs: Vec<(u32, u32)> = ranges
            .split(',')
            .map(|r| {
                let (a, b) = r.split_once('-').unwrap();
                let h = |x: &str| u32::from_str_radix(x.trim().trim_start_matches("0x"), 16).unwrap();
                (h(a), h(b))
            })
            .collect();
        let p = Program::from_bytes(&std::fs::read(crate::programs_dir().join(format!("{key}.prog"))).unwrap()).unwrap();
        let code = decode(&p.code).unwrap();
        let w64 = facts(&code).wave != Wave::W32;
        let plain = super::structure(&code, w64, 4).map(|_| ()).map_err(|e| e.why);
        let with = super::structure_opaque(&code, w64, 4, Default::default(), &rs).map(|s| s.opaque.len()).map_err(|e| e.why);
        println!("{key} w64 {w64}: plain {plain:?}; with {} regions {with:?}", rs.len());
    }
}

/// Which instructions read a lane mask as data (G2c), by stage, name and source (exec, vcc or
/// another mask): one graph build per program (STRUCTURE_KEYS for a set).
#[test]
#[ignore]
fn mask_data_census() {
    use crate::census::{facts, Wave};
    let ps = programs(false);
    let next = std::sync::atomic::AtomicUsize::new(0);
    let out = std::sync::Mutex::new(std::collections::BTreeMap::<(u32, String, &str), (usize, String)>::new());
    std::thread::scope(|sc| {
        for _ in 0..8 {
            std::thread::Builder::new()
                .stack_size(256 << 20)
                .spawn_scoped(sc, || loop {
                    let n = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let Some((key, p, code)) = ps.get(n) else { break };
                    let w64 = facts(code).wave != Wave::W32;
                    let Ok(Ok(g)) = std::panic::catch_unwind(|| super::thread::build(code, w64)) else { continue };
                    let mut seen = std::collections::BTreeSet::new();
                    for &(k, r) in &g.mask_data {
                        let src = match r {
                            126 | 127 => "exec",
                            106 | 107 => "vcc",
                            _ => "mask",
                        };
                        let name = code[k].name().unwrap_or("?").to_string();
                        if seen.insert((name.clone(), src)) {
                            let mut o = out.lock().unwrap();
                            let e = o.entry((p.stage, name, src)).or_insert((0, key.clone()));
                            e.0 += 1;
                        }
                    }
                })
                .unwrap();
        }
    });
    let mut v: Vec<_> = out.into_inner().unwrap().into_iter().collect();
    v.sort_by_key(|x| std::cmp::Reverse(x.1 .0));
    for ((st, name, src), (n, ex)) in v.iter().take(40) {
        println!("{n:5} stage {st} {name} of {src} ({ex})");
    }
}
