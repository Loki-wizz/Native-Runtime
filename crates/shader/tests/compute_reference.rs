//! The compute check (lane E): the game's compute programs through the reference executor's
//! thread group (`shader::reference::group`), one whole group from the same inputs the HLSL side
//! gets. This first part answers which programs the group runner executes to their end; the
//! compare against the converted HLSL on the software renderer builds on it.
//!
//! Inputs, from the program's own layout and root signature (lane F's pixel check builds the
//! same, `reference.rs`): each user table a 64 KiB table whose bindings are descriptors over
//! their own pattern buffers (64 KiB each; images 2D RGBA32F 1024 x 1024, linear; writable buffers zeroed); root
//! descriptors' addresses and root constants (small integers: they index heaps) in their user
//! registers; heap pointers after them over unbound (all-zero) descriptors.

use shader::reference::{group, Memory};
use shader::rootsig::Param;
use std::collections::{BTreeMap, HashMap};

const SIZE: usize = 1 << 16;
const TEX: u64 = 1024;

/// Buffer contents: a 61-dword cycle, repeated (images are large). Floats in [0, 1), or with
/// `ints` small integers (1 to 61): programs that take heap indices or offsets from their
/// buffers read those as integers.
fn pattern(n: usize, bytes: usize, ints: bool) -> Vec<u8> {
    let cycle: Vec<u8> = (0..61u32)
        .flat_map(|k| if ints { 1 + (k * 37 + n as u32 * 11) % 61 } else { (((n as u32 * 64 + k) as f32 * 0.25 + 1.0) * 1.1).fract().to_bits() }.to_le_bytes())
        .collect();
    cycle.iter().copied().cycle().take(bytes / 4 * 4).collect()
}

/// The scene set's programs of `stage` ("compute", "mesh"): their program keys.
fn scene(stage: &str) -> Vec<String> {
    let path = std::env::var_os("VICTORY_SCENE_PROGRAMS").map(std::path::PathBuf::from).unwrap_or_else(|| std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../../scratch/port/scene-programs.tsv"));
    let Ok(t) = std::fs::read_to_string(&path) else { return vec![] };
    t.lines().skip(1).filter_map(|l| {
        let f: Vec<&str> = l.split('\t').collect();
        (f.get(2) == Some(&stage)).then(|| f[1].to_string())
    }).collect()
}

/// Each program's lift environment from its container, as lane F's check builds it.
fn envs() -> HashMap<String, shader::lift::Env> {
    let dir = host::paths::cache_dir().join("shader");
    let sites = shader::pack::Sites::load(&host::paths::sites_dir().join("shader.pack.txt")).unwrap();
    let tag = sites.get("priv_tag").unwrap() as u16;
    let mut out = HashMap::new();
    for l in std::fs::read_to_string(dir.join("index.tsv")).unwrap().lines().skip(1) {
        let f: Vec<&str> = l.split('\t').collect();
        let Ok(d) = std::fs::read(dir.join("containers").join(format!("{}.dxbc", f[6]))) else { continue };
        out.insert(f[0].to_string(), shader::lift::Env::from_container(&d, tag));
    }
    out
}

/// The dispatch blob's words: (wave lanes, COMPUTE_PGM_RSRC2). Word 4 bit 20 is wave32 (lane
/// H's census), word 6 RSRC2 (X-587).
fn blob(p: &shader::store::Program) -> Option<(u32, u32)> {
    let b = p.extra.first().filter(|b| b.len() >= 28)?;
    let w = |k: usize| u32::from_le_bytes(b[4 * k..4 * k + 4].try_into().unwrap());
    Some((if w(4) >> 20 & 1 == 1 { 32 } else { 64 }, w(6)))
}

/// The console side's user registers and memory.
fn inputs(p: &shader::store::Program, env: &shader::lift::Env, n_user: usize, ints: bool) -> Result<(Vec<u32>, Memory), String> {
    let mut mem = Memory::default();
    let mut user = vec![0u32; n_user];
    let set = |user: &mut Vec<u32>, r: usize, v: u32| -> Result<(), String> {
        *user.get_mut(r).ok_or_else(|| format!("user register s{r} past the {n_user} the program takes"))? = v;
        Ok(())
    };
    // s0..s3 are named by no layout record: a mapped zero page behind each pair.
    mem.map(0x3000_0000, vec![0; SIZE]);
    for r in 0..4.min(n_user) {
        set(&mut user, r, if r % 2 == 0 { 0x3000_0000 } else { 0 })?;
    }
    let Some(rs) = &env.rootsig else { return Ok((user, mem)) };
    let base = shader::layout::table_base(p.stage).ok_or("no table base for the stage")? as usize;
    let lay = shader::layout::parse(&p.layout);
    let at = |n: usize| 0x10_0000u64 * (n as u64 + 1);
    let mut bufs = 0usize;
    // Root constants: small integers.
    for &(reg, idx) in &lay.constants {
        let Some(Param::Constants { num, .. }) = rs.params.get(idx as usize) else { continue };
        let off: u32 = rs.params[..idx as usize].iter().map(|x| match x { Param::Table { .. } => 1, Param::Constants { num, .. } => *num, _ => 2 }).sum();
        for j in 0..*num as usize {
            set(&mut user, base + off as usize + j, 1 + (j as u32 * 37 + reg * 11) % 61)?;
        }
    }
    // Root descriptors: a buffer's address in two user registers.
    for (k, x) in rs.params.iter().enumerate() {
        if matches!(x, Param::Srv { .. } | Param::Uav { .. }) {
            let off: u32 = rs.params[..k].iter().map(|x| match x { Param::Table { .. } => 1, Param::Constants { num, .. } => *num, _ => 2 }).sum();
            let n = bufs;
            bufs += 1;
            mem.map(at(n), if matches!(x, Param::Uav { .. }) { vec![0; SIZE] } else { pattern(n, SIZE, ints) });
            set(&mut user, base + off as usize, at(n) as u32)?;
            set(&mut user, base + off as usize + 1, (at(n) >> 32) as u32)?;
        }
    }
    // Tables: descriptors over their own buffers.
    let tables: Vec<usize> = rs.params.iter().enumerate().filter(|(_, x)| matches!(x, Param::Table { .. })).map(|(k, _)| k).collect();
    let mut bytes = vec![vec![0u8; SIZE]; tables.len()];
    for b in &lay.bindings {
        let Some(t) = bytes.get_mut(b.table as usize) else { continue };
        let o = 4 * b.dword as usize;
        let n = bufs;
        bufs += 1;
        let d: Vec<u32> = if b.dwords >= 8 {
            // A 2D image: T# base / 256, format 77 (32_32_32_32 float), TEX x TEX, dst_sel XYZW,
            // linear (as lane F's check).
            mem.map(at(n), pattern(n, 16 * (TEX * TEX) as usize, false));
            let (b8, m) = (at(n) >> 8, TEX - 1);
            let q0 = b8 | 77 << 52 | (m & 3) << 62;
            let q1 = m >> 2 | m << 14 | (4 | 5 << 3 | 6 << 6 | 7 << 9) << 32;
            vec![q0 as u32, (q0 >> 32) as u32, q1 as u32, (q1 >> 32) as u32, 0, 0, 0, 0]
        } else {
            mem.map(at(n), if b.kind == 0x303 { vec![0; SIZE] } else { pattern(n, SIZE, ints) });
            vec![at(n) as u32, (at(n) >> 32) as u32 & 0xffff, SIZE as u32, 4 | 5 << 3 | 6 << 6 | 7 << 9 | 22 << 12 | 3 << 28]
        };
        for (k, x) in d.iter().enumerate() {
            if o + 4 * k + 4 <= t.len() {
                t[o + 4 * k..o + 4 * k + 4].copy_from_slice(&x.to_le_bytes());
            }
        }
    }
    for (t, (&k, b)) in tables.iter().zip(bytes).enumerate() {
        let off: u32 = rs.params[..k].iter().map(|x| match x { Param::Table { .. } => 1, Param::Constants { num, .. } => *num, _ => 2 }).sum();
        let a = 0x1000_0000 + 0x1_0000 * t as u64;
        mem.map(a, b);
        set(&mut user, base + off as usize, a as u32)?;
    }
    // Heap pointers after the parameters: the view heap, then the sampler heap (as the
    // layout places them), over zeroed (unbound) descriptors.
    let mut r = base + rs.params.iter().map(|x| match x { Param::Table { .. } => 1, Param::Constants { num, .. } => *num as usize, _ => 2 }).sum::<usize>();
    for (flag, a) in [(0x400, 0x2000_0000u64), (0x800, 0x2800_0000)] {
        if rs.flags & flag != 0 {
            mem.map(a, vec![0; 1 << 20]);
            set(&mut user, r, a as u32)?;
            r += 1;
        }
    }
    Ok((user, mem))
}

/// The reason of a refusal without its addresses and numbers, for the tally.
fn reason(e: &str) -> String {
    let e = e.split_once(": ").map_or(e, |x| x.1);
    let e = e.split_once(" at 0x").map_or(e.to_string(), |(a, b)| format!("{a} at{}", b.split_once(':').map_or(String::new(), |x| format!(":{}", x.1))));
    e.chars().map(|c| if c.is_ascii_digit() { '#' } else { c }).collect::<String>().split("0x").next().unwrap().trim().to_string()
}

/// How many of the scene set's compute programs the group runner executes to their end (one
/// group, the inputs above), and why the others stop. Prints the tally; asserts only that the
/// set was read.
#[test]
fn the_group_runner_executes_the_scene_sets_compute_programs() {
    run_set("compute");
}

/// The same for the scene set's mesh programs: one group of 64-lane waves (`group::mesh_waves`),
/// with the GS-alloc messages and exports it sends counted.
#[test]
fn the_group_runner_executes_the_scene_sets_mesh_programs() {
    run_set("mesh");
}

/// Mesh groups get the largest LDS allocation (inferred: the GS stage's LDS size is not read
/// from the program's blob yet).
const MESH_LDS: usize = 64 * 1024;

fn run_set(stage: &str) {
    let mesh = stage == "mesh";
    let keys = scene(stage);
    if keys.is_empty() || !shader::programs_dir().is_dir() {
        eprintln!("SKIPPED: no scene-programs.tsv or no extracted programs");
        return;
    }
    // Mesh: groups that sent a GS alloc, and that exported.
    let (mut alloc, mut exported) = (0usize, 0usize);
    let envs = envs();
    let (mut ran, mut why): (Vec<String>, BTreeMap<String, Vec<String>>) = (vec![], BTreeMap::new());
    let mut with_ints = 0usize;
    // RSRC2 census: [TIDIG_COMP_CNT below the group's dimensions, LDS size disagreeing with
    // the code's use of LDS, programs looked at, with LDS, with a group of 2 or 3 dimensions].
    let mut census = [0usize; 6];
    let only: Option<usize> = std::env::var("VICTORY_COMPUTE_LIMIT").ok().and_then(|v| v.parse().ok());
    // One program, told in full (its refusal and the user registers it was given).
    let one = std::env::var("VICTORY_COMPUTE_KEY").ok();
    for key in keys.iter().filter(|k| one.as_ref().is_none_or(|o| o == *k)).take(only.unwrap_or(usize::MAX)) {
        let mut no = |r: String| why.entry(r).or_default().push(key.clone());
        let Ok(b) = std::fs::read(shader::programs_dir().join(format!("{key}.prog"))) else { no("no extracted program".into()); continue };
        let p = shader::store::Program::from_bytes(&b).unwrap();
        let (lanes, rsrc2) = if mesh {
            (64, 0)
        } else {
            let Some(b) = blob(&p) else { no("no dispatch blob".into()); continue };
            b
        };
        let Some(env) = envs.get(key) else { no("no container".into()); continue };
        let Some(nt) = env.numthreads else { no("no thread-group size".into()); continue };
        let code = match shader::isa::decode(&p.code) {
            Ok(c) => c,
            Err(e) => { no(format!("decode: {e:?}")); continue }
        };
        let lds = if mesh { MESH_LDS } else { (rsrc2 >> 15 & 0x1ff) as usize * 512 };
        // The RSRC2 fields against the program: TIDIG_COMP_CNT covers the group's dimensions;
        // an LDS allocation exactly when the code has LDS (DS, not GDS) instructions.
        let dims = if nt[2] > 1 { 2 } else if nt[1] > 1 { 1 } else { 0 };
        if !mesh && rsrc2 >> 11 & 3 < dims {
            census[0] += 1;
            // Does the code read the thread-id VGPR the count leaves out (v1 or v2)?
            let missing = (rsrc2 >> 11 & 3) + 1;
            // In program order (a first look, ignoring branches): is v1 (v2) read as a VALU
            // source before a VALU writes it? If not, the launch value is never used.
            use shader::isa::Enc;
            let first_read = |v: u32| {
                for i in &code {
                    let (srcs, dst) = match i.enc {
                        Enc::Vop1 => (vec![i.f(8, 0)], Some(i.f(24, 17))),
                        Enc::Vop2 => (vec![i.f(8, 0), 256 + i.f(16, 9)], Some(i.f(24, 17))),
                        Enc::Vop3 => (vec![i.f(40, 32), i.f(49, 41), i.f(58, 50)], Some(i.f(7, 0))),
                        _ => continue,
                    };
                    if srcs.contains(&(256 + v)) {
                        return true;
                    }
                    if dst == Some(v) {
                        return false;
                    }
                }
                false
            };
            let reads = (missing..=dims).any(first_read);
            census[5] += reads as usize;
            eprintln!("  rsrc2 census: {key} TIDIG_COMP_CNT {} for threads {nt:?}; reads the launch v{missing}..v{dims} before writing it: {reads}", rsrc2 >> 11 & 3);
        }
        // DS_SWIZZLE, DS_PERMUTE and DS_BPERMUTE move data between lanes without LDS memory.
        let uses_lds = code.iter().any(|i| i.enc == shader::isa::Enc::Ds && i.f(17, 17) == 0 && !matches!(i.name(), Some("ds_swizzle_b32" | "ds_permute_b32" | "ds_bpermute_b32")));
        if !mesh && (lds > 0) != uses_lds {
            census[1] += 1;
            if census[1] <= 3 {
                eprintln!("  rsrc2 census: {key} has LDS {lds} bytes, LDS instructions {uses_lds}");
            }
        }
        census[2] += !mesh as usize;
        census[3] += (!mesh && lds > 0) as usize;
        census[4] += (!mesh && dims > 0) as usize;
        // Float buffers first; a stop at an address or offset read from the data, again with
        // integer buffers.
        let mut last = Err(String::new());
        for ints in [false, true] {
            // A mesh program's user data: the registers up to its last table or heap pointer.
            let n_user = if mesh { 48 } else { (rsrc2 >> 1 & 31) as usize };
            let (user, mem) = match inputs(&p, env, n_user, ints) {
                Ok(x) => x,
                Err(e) => { last = Err(format!("inputs: {e}")); break }
            };
            let waves = if mesh { group::mesh_waves(lanes, nt[0] * nt[1] * nt[2], 0, &user) } else { group::compute_waves(rsrc2, lanes, nt, [0; 3], &user) };
            let waves = match waves {
                Ok(w) => w,
                Err(e) => { last = Err(format!("launch: {e}")); break }
            };
            if one.is_some() {
                eprintln!("{key}: wave {lanes}, rsrc2 {rsrc2:#x}, threads {nt:?}, lds {lds}, integer buffers {ints}, user {:x?}", user);
            }
            last = group::run_group(&code, waves, lds, mem, 2_000_000).map(|g| {
                if mesh {
                    alloc += !g.gs_alloc.is_empty() as usize;
                    exported += g.waves.iter().any(|d| !d.exports.is_empty()) as usize;
                }
                ints
            });
            match &last {
                Err(e) if ["unmapped memory", "past num_records", "outside the"].iter().any(|x| e.contains(x)) => {
                    if one.is_some() {
                        eprintln!("{key}: {e}");
                    }
                }
                _ => break,
            }
        }
        match last {
            Ok(ints) => {
                ran.push(key.clone());
                with_ints += ints as usize;
            }
            Err(e) => {
                if one.is_some() {
                    eprintln!("{key}: {e}");
                }
                no(if e.starts_with("inputs: ") || e.starts_with("launch: ") { e } else { reason(&e) })
            }
        }
    }
    let total = ran.len() + why.values().map(Vec::len).sum::<usize>();
    if mesh {
        eprintln!("mesh: {alloc} groups sent a GS alloc, {exported} exported");
    } else {
        eprintln!("rsrc2 census over {} programs: {} with TIDIG_COMP_CNT below the group's dimensions ({} of them reading the missing launch VGPR before writing it), {} with an LDS size that disagrees with the code ({} have LDS, {} a 2D or 3D group)", census[2], census[0], census[5], census[1], census[3], census[4]);
    }
    eprintln!("{stage}: {} of {total} executed to their end ({with_ints} of them with integer buffers)", ran.len());
    let mut v: Vec<_> = why.iter().collect();
    v.sort_by_key(|(_, k)| std::cmp::Reverse(k.len()));
    for (r, k) in v.iter().take(40) {
        eprintln!("  {:5}  {r}  (e.g. {})", k.len(), k[0]);
    }
    if let Ok(out) = std::env::var(if mesh { "VICTORY_MESH_TSV" } else { "VICTORY_COMPUTE_TSV" }) {
        let mut s = String::from("key\tresult\n");
        for k in &ran {
            s += &format!("{k}\texecuted\n");
        }
        for (r, ks) in &why {
            for k in ks {
                s += &format!("{k}\t{r}\n");
            }
        }
        std::fs::write(out, s).unwrap();
    }
    assert!(total > 0);
}
