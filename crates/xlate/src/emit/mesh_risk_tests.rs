//! (lane G) Two places where the engine's mesh form may differ from the console, run on WARP.
//! - A console wave64 mesh program hands LDS from wave 0 to wave 1 across an `s_barrier` in each
//!   arm of a branch on the wave index (s3[27:24]). The engine makes that branch a per-lane one
//!   and each arm's barrier a full group barrier (`VICTORY_GROUP_SYNC` 2, the default): a
//!   barrier in divergent flow, which DXIL leaves undefined.
//! - `v_readfirstlane` of a value that differs between lanes, in a mesh program: the engine reads
//!   the host wave's first lane, where the console reads its own wave's first lane.
//!
//! Each draws one triangle whose corners come from what the program computed; the triangle is
//! where the console's would be only if that value is the console's. WARP only (the card is not
//! touched).

use super::container::{self, SigElement};
use super::host::{Draw, Host};
use super::*;
use crate::native::{MeshIo, StageIo};
use windows::Win32::Graphics::Direct3D12::{D3D12_SHADER_VISIBILITY_MESH, D3D12_SHADER_VISIBILITY_PIXEL};

const REACH: f32 = 1.3;

fn element(name: &str, kind: u8, usage: u8) -> SigElement {
    SigElement { name: name.into(), index: 0, kind, comp: 9, interp: 0, row: Some(0), col: 0, cols: 4, usage, half: false }
}

fn lower(native: &NativeProgram, c: &Container) -> Result<HostShader, ShaderError> {
    let p = ir::build(&native.patched_code(), native.wave64, native.vgprs)?;
    let st = structure::structure(&p)?;
    let res = resource::track(&p, &native.layout, native.stage, Some(&st))?;
    let io = io::raise(&p, native)?;
    emit(c, native, &p, &st, &io, &res)
}

/// A wave64 mesh program of `words`: `threads` lanes, as many vertices and primitives, `lds`
/// bytes, a position output.
fn mesh(words: &[u32], threads: u32, lds: u32) -> HostShader {
    let native = NativeProgram {
        stage: HwStage::Ms,
        wave64: true,
        vgprs: 12,
        layout: vec![],
        used: vec![],
        io: StageIo::Ms(MeshIo { outputs: vec![], clip_cntl: 0, threads, max_vertices: threads, max_primitives: threads, topology: 2, lds_bytes: lds }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let osg1 = container::signature(&[element("SV_Position", 3, 0xF)], false);
    let bytes = crate::dxbc::build(&[(FourCC::OSG1, &osg1)]);
    lower(&native, &Container::parse(&bytes).unwrap()).unwrap()
}

/// A pixel program writing 1.0 to target 0.
fn white() -> HostShader {
    let words = [0x7E00_02F2u32, 0xF800_180F, 0x0000_0000, 0xBF81_0000]; // v_mov_b32 v0, 1.0; exp mrt0 v0 x4 done vm
    let native = NativeProgram {
        stage: HwStage::Ps,
        wave64: false,
        vgprs: 4,
        layout: vec![],
        used: vec![],
        io: StageIo::Ps { inputs: vec![], input_addr: 1 << 1, db_shader_control: 0, patches: vec![] },
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let isg1 = container::signature(&[], true);
    let osg1 = container::signature(&[element("SV_Target", 16, 0xF)], false);
    let bytes = crate::dxbc::build(&[(FourCC::ISG1, &isg1), (FourCC::OSG1, &osg1)]);
    lower(&native, &Container::parse(&bytes).unwrap()).unwrap()
}

/// The texels a 16x16 draw of `ms` lights on WARP, or why it did not draw (a timeout counts: a
/// barrier some threads never meet can hang the group).
fn lit_on_warp(ms: &HostShader) -> Result<usize, String> {
    if let Ok(mut v) = super::validator::Validator::load(super::validator::Validator::default_path().as_deref()) {
        v.validate(&mut ms.dxil.clone()).map_err(|e| format!("validator: {e}"))?;
    }
    let (tx, rx) = std::sync::mpsc::channel();
    let ms = ms.clone();
    std::thread::spawn(move || {
        let r = (|| {
            let ps = white();
            let host = Host::new(true)?;
            let root = host.root_signature_for(&[(&ms, D3D12_SHADER_VISIBILITY_MESH), (&ps, D3D12_SHADER_VISIBILITY_PIXEL)])?;
            let pso = host.mesh_pipeline_with(&root, &ms.dxil, &ps.dxil)?;
            let texels = host.draw(
                &root,
                &pso,
                &Draw { roots: vec![], textures: &[], samplers: &[], vertices: &[], stride: 0, size: (16, 16), mesh_groups: 1 },
            )?;
            Ok::<_, String>(texels.iter().filter(|t| t[0] != 0.0).count())
        })();
        let _ = tx.send(r);
    });
    rx.recv_timeout(std::time::Duration::from_secs(60)).map_err(|_| "no result in 60 s (hung)".to_string())?
}

/// The texels the corners (-1,-1), (-1+REACH,-1), (-1,-1+REACH) cover, drawn the same way.
fn expected() -> usize {
    lit_on_warp(&corners(0)).expect("the plain triangle draws")
}

/// The plain triangle: lane l of the first wave at its corner (l & 1, l & 2), drawn by vertices
/// `first`..`first + 2`.
fn corners(first: u32) -> HostShader {
    let mut w = vec![
        0xD765_0001, 0x0001_00C1, // v_mbcnt_lo_u32_b32 v1, -1, 0
        0xD766_0001, 0x0002_02C1, // v_mbcnt_hi_u32_b32 v1, -1, v1
    ];
    w.extend(corner_code());
    w.extend(tail(first));
    mesh(&w, 64, 0)
}

/// v3, v4: lane v1's corner; v6, v7: 0.5, 1.0.
fn corner_code() -> Vec<u32> {
    vec![
        0x3606_0281, // v_and_b32 v3, 1, v1
        0x3608_0282, // v_and_b32 v4, 2, v1
        0x7E06_0D03, // v_cvt_f32_u32 v3, v3
        0x7E08_0D04, // v_cvt_f32_u32 v4, v4
        0x1006_06FF, // v_mul_f32 v3, REACH, v3
        REACH.to_bits(),
        0x0606_06F3, // v_add_f32 v3, -1.0, v3
        0x1008_08FF, // v_mul_f32 v4, REACH / 2, v4 (v4 is 2 x the bit)
        (REACH / 2.0).to_bits(),
        0x0608_08F3, // v_add_f32 v4, -1.0, v4
        0x7E0C_02F0, // v_mov_b32 v6, 0.5
        0x7E0E_02F2, // v_mov_b32 v7, 1.0
    ]
}

/// Every lane: primitive (first, first + 1, first + 2) and position (v3, v4, v6, v7).
fn tail(first: u32) -> Vec<u32> {
    vec![
        0x7E12_02FF, // v_mov_b32 v9, prim
        first | (first + 1) << 10 | (first + 2) << 20,
        0xF800_0941, // exp prim v9, off, off, off done
        0x0000_0009,
        0xF800_08CF, // exp pos0 v3, v4, v6, v7 done
        0x0706_0403,
        0xBF81_0000, // s_endpgm
    ]
}

/// Wave 0 computes the corners and writes them to LDS, then meets the barrier; wave 1 meets the
/// barrier in the other arm, reads them and draws the triangle (vertices 64..66). As the console
/// runs it, the triangle is the plain one. This checks the hand-off's data path only: WARP draws
/// the same with `VICTORY_GROUP_SYNC` 0 and 1 (no group wait at all), so it cannot tell whether
/// barriers in divergent arms hold. That needs the card (lane G, 2026-11-28).
/// `write`: wave 0 writes the corners (else it leaves LDS as it was: zeros, no triangle).
fn handoff(write: bool) -> HostShader {
    let mut w = vec![
        0xD765_0001, 0x0001_00C1, // v_mbcnt_lo_u32_b32 v1, -1, 0
        0xD766_0001, 0x0002_02C1, // v_mbcnt_hi_u32_b32 v1, -1, v1
        0x9380_FF03, 0x0004_0018, // s_bfe_u32 s0, s3, 4 bits at 24: the wave index
        0x3404_0283,              // v_lshlrev_b32 v2, 3, v1
        0xBF06_8000,              // s_cmp_eq_u32 s0, 0
        0xBF84_0000,              // s_cbranch_scc0 ELSE (patched below)
    ];
    let branch = w.len() - 1;
    w.extend(corner_code());
    w.extend([
        if write { 0xD838_0100 } else { 0xBF80_0000 }, // ds_write2_b32 v2, v3, v4 offset1:1 (or s_nop)
        if write { 0x0004_0302 } else { 0xBF80_0000 },
        0xBF8C_C07F,              // s_waitcnt lgkmcnt(0)
        0xBF8A_0000,              // s_barrier
        0xBF82_0000,              // s_branch END (patched below)
    ]);
    let jump = w.len() - 1;
    let els = w.len();
    w.extend([
        0xBF8A_0000,              // ELSE: s_barrier
        0xD8DC_0100, 0x0300_0002, // ds_read2_b32 v[3:4], v2 offset1:1
        0xBF8C_C07F,              // s_waitcnt lgkmcnt(0)
        0x7E0C_02F0,              // v_mov_b32 v6, 0.5
        0x7E0E_02F2,              // v_mov_b32 v7, 1.0
    ]);
    let end = w.len();
    w[branch] |= (els - branch - 1) as u32;
    w[jump] |= (end - jump - 1) as u32;
    w.extend(tail(64));
    mesh(&w, 128, 512)
}

#[test]
fn lds_handed_across_barriers_in_wave_index_arms() {
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let want = expected();
    // (the check can fail: without wave 0's write, wave 1 draws nothing)
    assert_eq!(lit_on_warp(&handoff(false)), Ok(0));
    let got = lit_on_warp(&handoff(true));
    eprintln!("LDS hand-off across wave-index barriers (VICTORY_GROUP_SYNC {}): {got:?} texels, the console's {want}", super::group_sync());
    assert_eq!(got, Ok(want));
}

/// Vertices 32..34 are in the console wave's upper half (the second host wave of 32). Their x
/// is moved by `v_readfirstlane` of the lane number: 0 on the console (lane 0 is first), so the
/// triangle is the plain one. A host wave's own first lane (32) moves it off the target.
#[test]
#[ignore = "known defect (lane G, 2026-11-28): WARP draws 0 of 55 texels; the engine reads the host wave's first lane"]
fn readfirstlane_in_a_mesh_program_reads_the_console_waves_first_lane() {
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let mut w = vec![
        0xD765_0001, 0x0001_00C1, // v_mbcnt_lo_u32_b32 v1, -1, 0
        0xD766_0001, 0x0002_02C1, // v_mbcnt_hi_u32_b32 v1, -1, v1
        0x7E02_0501,              // v_readfirstlane_b32 s1, v1
    ];
    w.extend(corner_code());
    w.extend([
        0x7E10_0C01, // v_cvt_f32_u32 v8, s1
        0x0606_1103, // v_add_f32 v3, v3, v8
    ]);
    w.extend(tail(32));
    let ms = mesh(&w, 64, 0);
    let want = expected();
    let got = lit_on_warp(&ms);
    eprintln!("readfirstlane in a mesh program, upper half's triangle: {got:?} texels, the console's {want}");
    assert_eq!(got, Ok(want));
}

/// `with_packed_halves`: two 16-bit rows the console packs per dword (`fp16_pack2`) come out
/// as one constant uint4 row of the exported dwords, smaller by a row, and both forms validate.
#[test]
fn packed_halves_are_one_uint_row_of_the_console_dwords() {
    let half = |name: &str, row: u32| SigElement { row: Some(row), ..element(name, 0, 0xF) };
    let mut w = vec![0xD765_0001, 0x0001_00C1, 0xD766_0001, 0x0002_02C1];
    w.extend(corner_code());
    w.extend([0xF800_020F, 0x0706_0403]); // exp param0 v3, v4, v6, v7
    w.extend(tail(0));
    let native = NativeProgram {
        stage: HwStage::Ms,
        wave64: true,
        vgprs: 12,
        layout: vec![],
        used: vec![],
        io: StageIo::Ms(MeshIo {
            outputs: vec![crate::native::VsOutput { usage: crate::native::Usage::Generic, row: 1, param: 0, fp16: true, pack2: true }],
            clip_cntl: 0,
            threads: 64,
            max_vertices: 64,
            max_primitives: 64,
            topology: 2,
            lds_bytes: 0,
        }),
        code: w.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let mut t1 = half("TEXCOORD", 2);
    t1.index = 1;
    let mut osg1 = container::signature(&[element("SV_Position", 3, 0xF), half("TEXCOORD", 1), t1], false);
    // (the writer declares every float 32-bit: the two TEXCOORD rows, records 1 and 2 by row, as
    // the console's containers declare them, f16)
    for at in [8 + 32 + 16, 8 + 64 + 16] {
        osg1[at..at + 4].copy_from_slice(&6u32.to_le_bytes());
    }
    let bytes = crate::dxbc::build(&[(FourCC::OSG1, &osg1)]);
    let c = Container::parse(&bytes).unwrap();
    let plain = lower(&native, &c).unwrap();
    let packed = with_packed_halves(|| lower(&native, &c)).unwrap();
    let rows = |h: &HostShader| signature(Container::parse(&h.dxil).unwrap().part(FourCC::OSG1).unwrap().data).unwrap();
    let (a, b) = (rows(&plain), rows(&packed));
    assert_eq!(a.iter().filter(|e| e.kind == 0).count(), 2, "{a:?}");
    let p: Vec<_> = b.iter().filter(|e| e.kind == 0).collect();
    assert_eq!(p.len(), 1, "{b:?}");
    assert_eq!((p[0].row, p[0].comp, p[0].cols), (Some(1), 5, 4));
    assert!(mesh_output_bytes_of(&packed.dxil) < mesh_output_bytes_of(&plain.dxil));
    if let Ok(mut v) = super::validator::Validator::load(super::validator::Validator::default_path().as_deref()) {
        v.validate(&mut plain.dxil.clone()).unwrap();
        v.validate(&mut packed.dxil.clone()).unwrap();
    }
}

/// `VICTORY_MESHPAIRS=<xlate build's out folder>`: every made pair of its `meshpairs.tsv`,
/// made again from the native cache's containers (`VICTORY_CACHE`), links: on WARP the mesh
/// pipeline is created (D3D12 checks the mesh outputs against the pixel inputs); every input
/// the pixel program declares is a mesh output of that name and register; a cut pixel program
/// reads what the plain one reads, with the same user data and samplers.
#[test]
fn every_made_mesh_pair_links_on_warp() {
    let Some(dir) = std::env::var_os("VICTORY_MESHPAIRS") else { return };
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let dir = std::path::PathBuf::from(dir);
    let cache = ::host::paths::cache_dir().join("shader").join("containers");
    let mut lh = std::collections::HashMap::new();
    for l in std::fs::read_to_string(dir.join("index.tsv")).unwrap().lines().skip(2) {
        let f: Vec<&str> = l.split('\t').collect();
        lh.insert(f[0].to_string(), f[1].to_string());
    }
    let container = |k: &str| -> Vec<u8> {
        let c = std::fs::read(cache.join(format!("{}.dxbc", lh[k]))).unwrap();
        assert_eq!(crate::meshfit::key(&c), k, "the native cache's container for {k} is another digest");
        c
    };
    let host = Host::new(true).unwrap();
    let rows = |d: &[u8], f| signature(Container::parse(d).unwrap().part(f).unwrap().data).unwrap();
    let (mut ok, mut bad) = (0, Vec::new());
    for l in std::fs::read_to_string(dir.join("meshpairs.tsv")).unwrap().lines().skip(1) {
        let f: Vec<&str> = l.split('\t').collect();
        if f[1] == "-" || f[2] == "error" {
            continue;
        }
        let (m, p) = (f[0], f[1]);
        let (fit, plain) = if p == "none" {
            (crate::meshfit::fit_alone(&container(m)).unwrap(), super::host::stub_ps())
        } else {
            let ps = container(p);
            (crate::meshfit::fit(&container(m), &ps).unwrap(), translate(&ps).unwrap())
        };
        let ms = fit.ms.unwrap();
        let ps = match fit.ps {
            Some(cut) => {
                if input_reads(&cut.dxil) != input_reads(&plain.dxil) {
                    bad.push(format!("{m}.{p}: the cut pixel program reads otherwise"));
                }
                if cut.user_data != plain.user_data || cut.static_samplers != plain.static_samplers {
                    bad.push(format!("{m}.{p}: the cut pixel program binds otherwise"));
                }
                cut
            }
            None => plain,
        };
        let outs: Vec<_> = rows(&ms.dxil, FourCC::OSG1).into_iter().map(|e| (e.name.to_ascii_uppercase(), e.index, e.row)).collect();
        if let Some(part) = Container::parse(&ps.dxil).unwrap().part(FourCC::ISG1) {
            for e in signature(part.data).unwrap().into_iter().filter(|e| e.kind == 0) {
                if !outs.contains(&(e.name.to_ascii_uppercase(), e.index, e.row)) {
                    bad.push(format!("{m}.{p}: pixel input {}{} row {:?} not written", e.name, e.index, e.row));
                }
            }
        }
        let made = host
            .root_signature_for(&[(&ms, D3D12_SHADER_VISIBILITY_MESH), (&ps, D3D12_SHADER_VISIBILITY_PIXEL)])
            .and_then(|root| host.mesh_pipeline_with(&root, &ms.dxil, &ps.dxil));
        match made {
            Ok(_) => ok += 1,
            Err(e) => {
                // which side: the mesh program with a pixel program that reads nothing
                let stub = super::host::stub_ps();
                let alone = host
                    .root_signature_for(&[(&ms, D3D12_SHADER_VISIBILITY_MESH), (&stub, D3D12_SHADER_VISIBILITY_PIXEL)])
                    .and_then(|root| host.mesh_pipeline_with(&root, &ms.dxil, &stub.dxil));
                let outs: Vec<String> = Container::parse(&ps.dxil).ok().and_then(|c| c.part(FourCC::OSG1).map(|p| signature(p.data).unwrap())).unwrap_or_default().iter().map(|e| format!("{}{}k{}", e.name, e.index, e.kind)).collect();
                bad.push(format!("{m}.{p}: pipeline: {e}; with a stub pixel program: {}; pixel outputs {outs:?}", alone.map_or_else(|e| e, |_| "ok".into())));
            }
        }
    }
    eprintln!("mesh pairs: {ok} pipelines made on WARP; problems {}: {bad:#?}", bad.len());
    assert!(bad.is_empty() && ok > 0);
}

/// `VICTORY_MESH_CENSUS=1`: per mesh program of the native cache, its `v_readfirstlane_b32`s and
/// what wrote each one's source (the census behind the readfirstlane defect's reach).
#[test]
fn mesh_readfirstlane_census() {
    if std::env::var_os("VICTORY_MESH_CENSUS").is_none() {
        return;
    }
    let dir = ::host::paths::cache_dir().join("shader");
    let (mut programs, mut with) = (0, 0);
    let mut by_def: std::collections::BTreeMap<String, usize> = Default::default();
    for l in std::fs::read_to_string(dir.join("containers.tsv")).unwrap().lines().skip(1) {
        let f: Vec<&str> = l.split('\t').collect();
        if !f[2].starts_with("ms") {
            continue;
        }
        let Ok(c) = std::fs::read(dir.join("containers").join(format!("{}.dxbc", f[4]))) else { continue };
        let Ok(c) = Container::parse(&c) else { continue };
        let Some(d) = c.part(FourCC::DXIL) else { continue };
        let Some(n) = crate::native_programs(d.data).ok().and_then(|v| v.into_iter().find(|p| p.stage == HwStage::Ms)) else { continue };
        let Ok(p) = ir::build(&n.patched_code(), n.wave64, n.vgprs) else { continue };
        programs += 1;
        let insts: Vec<&ir::Inst> = p.blocks.iter().flat_map(|b| b.insts.iter()).collect();
        let mut any = false;
        for i in insts.iter().filter(|i| i.name() == "v_readfirstlane_b32") {
            any = true;
            let src = i.reads.iter().find(|r| matches!(r.0, ir::Reg::V(_))).map(|r| r.1);
            let def = insts.iter().find(|j| src.is_some_and(|s| j.writes.iter().any(|w| w.1 == s))).map_or("an input or phi".to_string(), |j| j.name().to_string());
            *by_def.entry(def).or_default() += 1;
        }
        with += usize::from(any);
    }
    eprintln!("mesh programs {programs}, with v_readfirstlane {with}; sources by writer {by_def:#?}");
}

/// The compute twin (`translate_mesh_as_compute`) of the plain triangle program stores what the
/// mesh program outputs: the counts, each lane's position, primitive (0, 1, 2) unculled. On WARP.
#[test]
fn a_mesh_programs_compute_twin_stores_its_outputs() {
    use super::host::{Dispatch, Root};
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let mut w = vec![0xD765_0001, 0x0001_00C1, 0xD766_0001, 0x0002_02C1];
    w.extend(corner_code());
    w.extend(tail(0));
    let twin = with_mesh_twin(|| mesh(&w, 64, 0));
    assert_eq!(twin.root_uavs, vec![super::shader::MESH_TWIN_UAV]);
    if let Ok(mut v) = super::validator::Validator::load(super::validator::Validator::default_path().as_deref()) {
        v.validate(&mut twin.dxil.clone()).unwrap();
    }
    let host = Host::new(true).unwrap();
    let (root, pso) = host.compute_pipeline(&twin).unwrap();
    let prims = 16 + 64 * 16;
    let out = host
        .dispatch(&root, &pso, &Dispatch { roots: vec![(0, Root::Constants(vec![0])), (1, Root::Uav((prims + 64 * 16) / 4))], views: &[], samplers: &[], groups: [1, 1, 1] })
        .unwrap();
    let d = &out[0];
    assert_eq!(&d[0..2], &[64, 64], "counts");
    for i in 0..64u32 {
        let at = (16 + 16 * i) as usize / 4;
        let x = REACH * (i & 1) as f32 - 1.0;
        let y = REACH / 2.0 * (i & 2) as f32 - 1.0;
        assert_eq!(&d[at..at + 4], &[x.to_bits(), y.to_bits(), 0.5f32.to_bits(), 1.0f32.to_bits()], "vertex {i}");
        let p = (prims + 16 * i) as usize / 4;
        assert_eq!(&d[p..p + 4], &[0, 1, 2, 0], "primitive {i}");
    }
}

/// `VICTORY_MESH_CENSUS=1`: every mesh program of the native cache makes a compute twin that
/// dxil.dll takes.
#[test]
fn every_mesh_program_makes_a_valid_compute_twin() {
    if std::env::var_os("VICTORY_MESH_CENSUS").is_none() {
        return;
    }
    let dir = ::host::paths::cache_dir().join("shader");
    let mut v = super::validator::Validator::load(super::validator::Validator::default_path().as_deref()).unwrap();
    let (mut ok, mut why): (usize, std::collections::BTreeMap<String, (usize, String)>) = (0, Default::default());
    for l in std::fs::read_to_string(dir.join("containers.tsv")).unwrap().lines().skip(1) {
        let f: Vec<&str> = l.split('\t').collect();
        if !f[2].starts_with("ms") {
            continue;
        }
        let Ok(c) = std::fs::read(dir.join("containers").join(format!("{}.dxbc", f[4]))) else { continue };
        let r = translate_mesh_as_compute(&c).map_err(|e| e.to_string()).and_then(|(mut t, _)| v.validate(&mut t.dxil).map_err(|e| e.lines().next().unwrap_or("").to_string()));
        match r {
            Ok(()) => ok += 1,
            Err(e) => why.entry(e).or_insert((0, f[3].to_string())).0 += 1,
        }
    }
    eprintln!("compute twins: {ok} valid; not: {why:#?}");
}

/// A legacy geometry program (hand-made, as the console's are laid out: X-677) that reads each
/// input vertex's position and TEXCOORD0 from the ESGS region at its v0/v1 offset and writes
/// them to GSVS vertex e, emitting three times; `skew` reads TEXCOORD one dword off.
fn passing_gs(skew: u32) -> HostShader {
    let ds_read2 = |dst: u32, addr: u32, o0: u32, o1: u32| [0xD8DC_0000 | o1 << 8 | o0, dst << 24 | addr];
    let ds_write2 = |addr: u32, d0: u32, d1: u32, o0: u32, o1: u32| [0xD838_0000 | o1 << 8 | o0, d1 << 16 | d0 << 8 | addr];
    let mut w = vec![
        0xF400_0000, 0xFA00_00B8, // s_load_dword s0, s[0:1], 0xb8 (global-table dword 46)
        0xBF8C_C07F,              // s_waitcnt lgkmcnt(0)
        0x8F00_8800,              // s_lshl_b32 s0, s0, 8
        0x8100_0200,              // s_add_i32 s0, s0, s2: GSVS base
        0xD765_0002, 0x0001_00C1, // v_mbcnt_lo_u32_b32 v2, -1, 0
        0xD766_0002, 0x0002_04C1, // v_mbcnt_hi_u32_b32 v2, -1, v2
        0x1606_04FF, 96,          // v_mul_u32_u24 v3, 96, v2: 3 vertices x 2 rows x 16 bytes a lane
        0x4A18_0600,              // v_add_nc_u32 v12, s0, v3
        0x3408_0082,              // v_lshlrev_b32 v4, 2, v0
        0x3608_08FF, 0x3_FFFC,    // v_and_b32 v4, 0x3fffc, v4: vertex 0
        0x2C0A_0090,              // v_lshrrev_b32 v5, 16, v0
        0x340A_0A82,              // v_lshlrev_b32 v5, 2, v5: vertex 1
        0x340C_0282,              // v_lshlrev_b32 v6, 2, v1
        0x360C_0CFF, 0x3_FFFC,    // v_and_b32 v6, 0x3fffc, v6: vertex 2
    ];
    for (k, a) in [4u32, 5, 6].into_iter().enumerate() {
        let k = k as u32;
        w.extend(ds_read2(8, a, 0, 1));
        w.extend(ds_read2(10, a, 2, 3));
        w.extend(ds_read2(14, a, 4 + skew, 5 + skew));
        w.extend(ds_read2(16, a, 6 + skew, 7 + skew));
        w.push(0xBF8C_C07F);
        w.extend(ds_write2(12, 8, 9, 8 * k, 8 * k + 1));
        w.extend(ds_write2(12, 10, 11, 8 * k + 2, 8 * k + 3));
        w.extend(ds_write2(12, 14, 15, 8 * k + 4, 8 * k + 5));
        w.extend(ds_write2(12, 16, 17, 8 * k + 6, 8 * k + 7));
        w.push(0xBF8C_C07F);
        w.push(0xBF90_0022); // s_sendmsg emit, stream 0
    }
    w.extend([0xBF90_0012, 0xBF90_0003, 0xBF81_0000]); // cut, done, s_endpgm
    let native = NativeProgram {
        stage: HwStage::Gs,
        wave64: true,
        vgprs: 18,
        layout: vec![],
        used: vec![],
        io: StageIo::None,
        code: w.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let pos = SigElement { interp: 4, ..element("SV_Position", 3, 0xF) };
    let coord = SigElement { interp: 2, row: Some(1), ..element("TEXCOORD", 0, 0xF) };
    let isg1 = container::signature(&[element("SV_Position", 3, 0xF), SigElement { row: Some(1), ..element("TEXCOORD", 0, 0xF) }], true);
    let osg1 = container::signature(&[pos, coord], false);
    let bytes = crate::dxbc::build(&[(FourCC::ISG1, &isg1), (FourCC::OSG1, &osg1)]);
    let c = Container::parse(&bytes).unwrap();
    let g = crate::legacy_gs::Setup::of(&c, &native.code).unwrap();
    assert_eq!((g.es_stride, g.esgs_units, g.out_rows, g.max_vertices), (8, 1, 2, 3));
    let mut native = native;
    native.code = g.rewrite(&native.code).unwrap();
    crate::legacy_gs::with_setup(g, || lower(&native, &c)).unwrap()
}

/// The legacy geometry form passes its triangle through as the console's GS does: drawn
/// vertex -> geometry -> pixel on WARP, every texel is the one drawn without it; reading
/// TEXCOORD one dword off changes them (the check can fail).
#[test]
fn a_legacy_geometry_program_passes_its_triangle_through_on_warp() {
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let (vs, ps) = super::rect::tests::pass_through();
    let host = Host::new(true).unwrap();
    let root = host.root_signature(&vs, &ps).unwrap();
    let vertex = |(x, y): (f32, f32)| [x, y, 0.5, 1.0, x * 0.5, y * 0.25, 0.75, 1.0];
    let vertices = [(-1.0, -1.0), (1.0, -1.0), (-1.0, 1.0)].map(vertex).concat();
    let draw = |gs: Option<&[u8]>| {
        let pso = host.pipeline_with_gs(&root, &vs.dxil, gs, &ps.dxil).unwrap();
        let d = Draw { roots: Vec::new(), textures: &[], samplers: &[], vertices: &vertices, stride: 32, size: (8, 8), mesh_groups: 0 };
        host.draw(&root, &pso, &d).unwrap()
    };
    let plain = draw(None);
    let lit = plain.iter().filter(|t| t[3] != 0.0).count();
    assert!(lit > 20, "{lit} texels drawn");
    let gs = passing_gs(0);
    if let Ok(mut v) = super::validator::Validator::load(super::validator::Validator::default_path().as_deref()) {
        v.validate(&mut gs.dxil.clone()).unwrap();
    }
    assert_eq!(draw(Some(&gs.dxil)), plain);
    assert_ne!(draw(Some(&passing_gs(1).dxil)), plain);
}
