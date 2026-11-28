//! (lane G) Two places where the engine's mesh form may differ from the console, run on WARP.
//! - A console wave64 mesh program hands LDS from wave 0 to wave 1 across an `s_barrier` in each
//!   arm of a branch on the wave index (s3[27:24]). The engine makes that branch a per-lane one
//!   and each arm's barrier a full group barrier (`VICTORY_GROUP_SYNC` 2, the default): a
//!   barrier in divergent flow, which DXIL leaves undefined.
//! - `v_readfirstlane` in a mesh program: a console wave may be two host waves of 32, so the
//!   engine reads the lane's own value where that is the console wave's first lane's, and
//!   refuses the rest.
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
    lit_on(ms, true)
}

/// As [`lit_on_warp`], on WARP (`warp`) or the card (`Host::card`: "skipped: …" without
/// `VICTORY_CARD=1`).
fn lit_on(ms: &HostShader, warp: bool) -> Result<usize, String> {
    if let Ok(mut v) = super::validator::Validator::load(super::validator::Validator::default_path().as_deref()) {
        v.validate(&mut ms.dxil.clone()).map_err(|e| format!("validator: {e}"))?;
    }
    let (tx, rx) = std::sync::mpsc::channel();
    let ms = ms.clone();
    std::thread::spawn(move || {
        let r = (|| {
            let ps = white();
            let host = if warp { Host::new(true)? } else { Host::card()? };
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
/// What wave 0 writes to LDS for wave 1.
#[derive(Clone, Copy, PartialEq)]
enum Handoff {
    /// The corners: the plain triangle.
    Corners,
    /// Zeros in their place: no triangle (the control).
    Zeros,
    /// Nothing: LDS as the group found it. WARP gives zeros; a card need not (groupshared
    /// memory is not cleared), so this draws whatever was left there.
    Nothing,
    /// The corners, written only after a long chain of dependent integer squares the compiler
    /// cannot drop or fold (its result picks the corner at the end): wave 1 reads before the write
    /// lands unless the barrier makes it wait. (A first form, multiplies by one constant, folded
    /// to one multiply: it passed on the card with no group wait, 2026-11-28.)
    Delayed,
}

/// Dependent multiplies in [`Handoff::Delayed`]'s chain.
const DELAY: usize = 4000;

fn handoff(what: Handoff) -> HostShader {
    let write = what != Handoff::Nothing;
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
    if what == Handoff::Zeros {
        w.extend([0x7E06_0280, 0x7E08_0280]); // v_mov_b32 v3, 0; v_mov_b32 v4, 0
    }
    if what == Handoff::Delayed {
        w.push(0x7E14_0301); // v_mov_b32 v10, v1
        for _ in 0..DELAY {
            // (a square, then the lane number mixed in: no compiler folds the chain, as it
            // folds repeated multiplies by one constant into a single multiply)
            w.extend([0xD569_000A, 0x0002_150A]); // v_mul_lo_u32 v10, v10, v10
            w.push(0x3A14_1501); // v_xor_b32 v10, v1, v10
        }
        w.extend([
            0x7E18_02FF, 100.0f32.to_bits(), // v_mov_b32 v12, 100.0
            0x7D84_14FF, 0x1234_5678,        // v_cmp_eq_u32 vcc, 0x12345678, v10
            0x0206_1903,                     // v_cndmask_b32 v3, v3, v12, vcc (never: the corner stays)
        ]);
    }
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
    // (the check can fail: with zeros handed over, wave 1 draws nothing; WARP clears LDS)
    assert_eq!(lit_on_warp(&handoff(Handoff::Zeros)), Ok(0));
    assert_eq!(lit_on_warp(&handoff(Handoff::Nothing)), Ok(0));
    let got = lit_on_warp(&handoff(Handoff::Corners));
    eprintln!("LDS hand-off across wave-index barriers (VICTORY_GROUP_SYNC {}): {got:?} texels, the console's {want}", super::group_sync());
    assert_eq!(got, Ok(want));
}

/// The program of the readfirstlane tests: lane `v1`'s corner (vertices 32..34, the console
/// wave's upper half, the second host wave of 32), x moved by `moved` (v8, as a float).
fn moved_corners(head: &[u32], moved: &[u32]) -> Result<HostShader, ShaderError> {
    let mut w = vec![
        0xD765_0001, 0x0001_00C1, // v_mbcnt_lo_u32_b32 v1, -1, 0
        0xD766_0001, 0x0002_02C1, // v_mbcnt_hi_u32_b32 v1, -1, v1
    ];
    w.extend(head);
    w.extend(corner_code());
    w.extend(moved);
    w.extend([
        0x7E10_0D08, // v_cvt_f32_u32 v8, v8
        0x0606_1103, // v_add_f32 v3, v3, v8
    ]);
    w.extend(tail(32));
    let native = NativeProgram {
        stage: HwStage::Ms,
        wave64: true,
        vgprs: 12,
        layout: vec![],
        used: vec![],
        io: StageIo::Ms(MeshIo { outputs: vec![], clip_cntl: 0, threads: 64, max_vertices: 64, max_primitives: 64, topology: 2, lds_bytes: 0 }),
        code: w.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let osg1 = container::signature(&[element("SV_Position", 3, 0xF)], false);
    let bytes = crate::dxbc::build(&[(FourCC::OSG1, &osg1)]);
    lower(&native, &Container::parse(&bytes).unwrap())
}

/// `v_readfirstlane` of the lane number: 0 on the console (lane 0 is first), the host wave's
/// own first lane (32) in the upper half. No exact form without a group exchange, so the
/// engine refuses it (lane G, 2026-11-28: none of the 8,291 distinct mesh programs of the
/// native cache has such a read, `mesh_readfirstlane_by_uniformity`).
#[test]
fn readfirstlane_of_a_lane_varying_value_in_a_mesh_program_is_refused() {
    let r = moved_corners(&[], &[0x7E02_0501, 0x7E10_0201]); // v_readfirstlane_b32 s1, v1; v_mov_b32 v8, s1
    let e = r.err().map(|e| e.to_string()).unwrap_or_default();
    assert!(e.contains("first-lane read in a mesh program"), "{e}");
}

/// A waterfall over the lane number, as the console compiler writes one over a descriptor: each
/// lane takes the round whose first lane holds its own value, so v8 ends as the lane's own
/// number and v8 - v1 moves nothing. Drawn on WARP, the triangle is the plain one.
#[test]
fn a_mesh_programs_waterfall_reads_the_lanes_own_value_on_warp() {
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let (ms, off) = waterfall_programs();
    let want = expected();
    let got = lit_on_warp(&ms);
    eprintln!("a mesh program's waterfall over the lane number: {got:?} texels, the console's {want}");
    assert_eq!(got, Ok(want));
    // (the check can fail: v8 = v1 + 1 moves the triangle off)
    assert_ne!(lit_on_warp(&off), Ok(want));
}

/// The waterfall of [`a_mesh_programs_waterfall_reads_the_lanes_own_value_on_warp`] and its
/// off-by-one control.
fn waterfall_programs() -> (HostShader, HostShader) {
    let mut head = vec![
        0xBE86_047E, // s_mov_b64 s[6:7], exec
        0x7E12_0309, // LOOP: v_mov_b32 v9, v9 (the read is not its block's first instruction)
        0x7E02_0501, // v_readfirstlane_b32 s1, v1
        0x7D84_0201, // v_cmp_eq_u32 vcc, s1, v1
        0xBE84_246A, // s_and_saveexec_b64 s[4:5], vcc
        0x7E10_0201, // v_mov_b32 v8, s1
        0x89FE_047E, // s_xor_b64 exec, exec, s[4:5]
        0xBF89_0000, // s_cbranch_execnz LOOP
    ];
    let back = head.len() - 1;
    head[back] |= (1i32 - back as i32 - 1) as u16 as u32;
    head.push(0xBEFE_0406); // s_mov_b64 exec, s[6:7]
    let ms = moved_corners(&head, &[0x4C10_0308]).expect("the waterfall translates"); // v_sub_nc_u32 v8, v8, v1
    let off = moved_corners(&head, &[0x4C10_0308, 0x4A10_1081]).expect("translates"); // + v_add_nc_u32 v8, 1, v8
    (ms, off)
}

/// CARD (`VICTORY_CARD=1`, for the orchestrator to schedule): the two mesh risks on the card's
/// 32-lane waves, where a console wave64 is two host waves. (1) The LDS hand-off across
/// `s_barrier`s in the arms of a branch on the wave index: WARP cannot tell whether such
/// barriers hold (it draws the same with no group wait at all); the card hangs (no result in
/// 60 s), draws wrong, or draws the console's triangle. Run it with `VICTORY_GROUP_SYNC` 2 (the
/// default), then 1 and 0 to see which the card needs.
#[test]
fn card_lds_handed_across_barriers_in_wave_index_arms() {
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let want = match lit_on(&corners(0), false) {
        Err(e) if e.starts_with("skipped") => return eprintln!("{e}"),
        r => r.expect("the plain triangle draws on the card"),
    };
    // (LDS as the group found it: not cleared on a card, so only reported)
    let left = lit_on(&handoff(Handoff::Nothing), false);
    let zeros = lit_on(&handoff(Handoff::Zeros), false);
    let got = lit_on(&handoff(Handoff::Corners), false);
    eprintln!("CARD: nothing handed over: {left:?} texels; zeros handed over: {zeros:?}");
    assert_eq!(zeros, Ok(0));
    eprintln!("CARD: LDS hand-off across wave-index barriers (VICTORY_GROUP_SYNC {}): {got:?} texels, the console's {want}", super::group_sync());
    assert_eq!(got, Ok(want));
}

/// CARD (`VICTORY_CARD=1`): (2) a mesh program's waterfall over the lane number on the card's
/// 32-lane waves: each lane must end with its own number (the plain triangle), and the
/// off-by-one control must miss it.
#[test]
fn card_a_mesh_programs_waterfall_reads_the_lanes_own_value() {
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let want = match lit_on(&corners(0), false) {
        Err(e) if e.starts_with("skipped") => return eprintln!("{e}"),
        r => r.expect("the plain triangle draws on the card"),
    };
    let (ms, off) = waterfall_programs();
    let got = lit_on(&ms, false);
    eprintln!("CARD: a mesh program's waterfall over the lane number: {got:?} texels, the console's {want}");
    assert_eq!(got, Ok(want));
    assert_ne!(lit_on(&off, false), Ok(want));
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

/// (lane G) A primitive naming a vertex past the vertices the program writes (64 lanes, 64
/// vertices) is culled, its indices (0, 0, 0): the index buffer never names a vertex past the output
/// count, whatever the program's data. (61, 62, 63) stays, (62, 63, 64) is culled; the compute
/// twin stores what the mesh program emits. On WARP.
#[test]
fn a_primitive_naming_a_vertex_past_the_outputs_is_culled() {
    use super::host::{Dispatch, Root};
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let host = Host::new(true).unwrap();
    // (the twin's fourth dword: 1 for a culled primitive)
    for (first, want) in [(61u32, [61u32, 62, 63, 0]), (62, [0, 0, 0, 1])] {
        let mut w = vec![0xD765_0001, 0x0001_00C1, 0xD766_0001, 0x0002_02C1];
        w.extend(corner_code());
        w.extend(tail(first));
        let twin = with_mesh_twin(|| mesh(&w, 64, 0));
        let (root, pso) = host.compute_pipeline(&twin).unwrap();
        let prims = 16 + 64 * 16;
        let out = host
            .dispatch(&root, &pso, &Dispatch { roots: vec![(0, Root::Constants(vec![0])), (1, Root::Uav((prims + 64 * 16) / 4))], views: &[], samplers: &[], groups: [1, 1, 1] })
            .unwrap();
        for i in 0..64u32 {
            let p = (prims + 16 * i) as usize / 4;
            assert_eq!(&out[0][p..p + 4], &want, "first {first}: primitive {i}");
        }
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

/// (lane G) Blocks of `p` that every thread of the group passes once: on every path from the
/// entry to an end (taking it out cuts the entry from every end) and in no cycle. A group
/// barrier there is met by every thread, once.
pub(super) fn group_once_blocks(p: &ir::Program) -> Vec<bool> {
    let n = p.blocks.len();
    let succ = |b: usize| -> Vec<usize> {
        match p.blocks[b].exit {
            ir::Exit::Jump(t) => vec![t],
            ir::Exit::Branch { taken, not_taken } => vec![taken, not_taken],
            _ => vec![],
        }
    };
    let ends = |b: usize| matches!(p.blocks[b].exit, ir::Exit::End);
    // reaches an end from the entry avoiding `cut`
    let reaches_end = |cut: Option<usize>| {
        let mut seen = vec![false; n];
        let mut stack = vec![0usize];
        while let Some(b) = stack.pop() {
            if Some(b) == cut || seen[b] {
                continue;
            }
            seen[b] = true;
            if ends(b) {
                return true;
            }
            stack.extend(succ(b));
        }
        false
    };
    let in_cycle = |b: usize| {
        let mut seen = vec![false; n];
        let mut stack = succ(b);
        while let Some(x) = stack.pop() {
            if x == b {
                return true;
            }
            if seen[x] {
                continue;
            }
            seen[x] = true;
            stack.extend(succ(x));
        }
        false
    };
    if p.blocks.iter().any(|b| !matches!(b.exit, ir::Exit::Jump(_) | ir::Exit::Branch { .. } | ir::Exit::End)) {
        return vec![false; n];
    }
    (0..n).map(|b| !reaches_end(Some(b)) && !in_cycle(b)).collect()
}

/// `VICTORY_MESH_CENSUS=1`: every `v_readfirstlane_b32` of every mesh program (by digest), by the
/// engine's own analysis: a waterfall loop's read (the lane's own, exact); a value every lane of
/// the console wave holds alike (`lane_uniform` in its mesh form); or one that differs between
/// lanes, at a block the whole group passes once (`group_once_blocks`: a group exchange can go
/// there) or elsewhere. Scene programs (`scratch\port\scene-programs.tsv`) counted apart.
#[test]
fn mesh_readfirstlane_by_uniformity() {
    if std::env::var_os("VICTORY_MESH_CENSUS").is_none() {
        return;
    }
    let dir = ::host::paths::cache_dir().join("shader");
    let mut lh_of = std::collections::HashMap::new();
    for l in std::fs::read_to_string(dir.join("index.tsv")).unwrap().lines().skip(1) {
        let f: Vec<&str> = l.split('\t').collect();
        lh_of.insert(f[0].to_string(), f[6].to_string());
    }
    let scene_rows: Vec<String> = std::fs::read_to_string(dir.join("../../../scratch/port/scene-programs.tsv"))
        .unwrap_or_default()
        .lines()
        .skip(1)
        .filter(|l| l.split('\t').nth(2) == Some("mesh"))
        .filter_map(|l| l.split('\t').nth(1).map(String::from))
        .collect();
    let scene: std::collections::HashSet<String> = scene_rows.iter().filter_map(|k| lh_of.get(k)).cloned().collect();
    eprintln!(
        "scene mesh rows {}, distinct keys {}, found in the native index {}",
        scene_rows.len(),
        scene_rows.iter().collect::<std::collections::HashSet<_>>().len(),
        scene.len()
    );
    #[derive(Default, Debug)]
    struct Count {
        programs: usize,
        sites: [usize; 6],
        with_varying: usize,
        with_varying_elsewhere: usize,
        failed: usize,
    }
    let (mut all, mut sc) = (Count::default(), Count::default());
    let mut eg: Vec<String> = Vec::new();
    let mut digests = std::collections::HashSet::new();
    let mut by_name: std::collections::BTreeMap<String, (usize, usize, usize)> = Default::default();
    for l in std::fs::read_to_string(dir.join("containers.tsv")).unwrap().lines().skip(1) {
        let f: Vec<&str> = l.split('\t').collect();
        if !f[2].starts_with("ms") {
            continue;
        }
        let Ok(bytes) = std::fs::read(dir.join("containers").join(format!("{}.dxbc", f[4]))) else { continue };
        if !digests.insert(crate::meshfit::key(&bytes)) {
            continue;
        }
        let in_scene = scene.contains(f[4]);
        let r = (|| {
            let c = Container::parse(&bytes).ok()?;
            let n = crate::native_programs(c.part(FourCC::DXIL)?.data).ok()?.into_iter().find(|p| p.stage == HwStage::Ms)?;
            let p = ir::build(&n.patched_code(), n.wave64, n.vgprs).ok()?;
            let st = structure::structure(&p).ok()?;
            let res = resource::track(&p, &n.layout, n.stage, Some(&st)).ok()?;
            let lanes = super::lower::all_lane_blocks(&st).unwrap_or_else(|| vec![false; p.blocks.len()]);
            let once = group_once_blocks(&p);
            let alike = super::lower::lane_uniform(&p, &st, &lanes, None, true);
            let mut sites = [0usize; 6];
            for (b, blk) in p.blocks.iter().enumerate() {
                for (ii, i) in blk.insts.iter().enumerate().filter(|(_, i)| i.name() == "v_readfirstlane_b32") {
                    let src = i.reads.iter().find(|r| matches!(r.0, ir::Reg::V(_))).map(|r| r.1);
                    let k = if i.writes.first().is_some_and(|w| res.waterfall.reads.contains(&w.1)) {
                        0
                    } else if src.is_none_or(|s| alike.contains(&s)) {
                        1
                    } else if super::lower::first_lane_own(&p, &st, b, ii) {
                        2
                    } else if super::lower::first_lane_descriptor(&p, b, ii) {
                        3
                    } else if once[b] {
                        4
                    } else {
                        5
                    };
                    sites[k] += 1;
                }
            }
            Some(sites)
        })();
        for (count, on) in [(&mut all, true), (&mut sc, in_scene)] {
            if !on {
                continue;
            }
            count.programs += 1;
            match r {
                Some(s) => {
                    for k in 0..6 {
                        count.sites[k] += s[k];
                    }
                    count.with_varying += usize::from(s[4] + s[5] > 0);
                    count.with_varying_elsewhere += usize::from(s[5] > 0);
                }
                None => count.failed += 1,
            }
        }
        if let Some(s) = r.filter(|s| s[4] + s[5] > 0) {
            let base = f[3].split('_').filter(|w| !(w.len() == 8 && w.chars().all(|c| c.is_ascii_hexdigit()))).collect::<Vec<_>>().join("_");
            let e = by_name.entry(base).or_insert((0, 0, 0));
            e.0 += 1;
            e.1 += s[4] + s[5];
            e.2 += usize::from(in_scene);
        }
        if r.is_some_and(|s| s[4] + s[5] > 0) && eg.len() < 12 {
            eg.push(format!("{} {} {:?}", f[4], f[3], r.unwrap()));
        }
    }
    eprintln!("sites [waterfall, alike, the lane's own exact (waterfall or tested), a descriptor (one per wave by contract), varying where the whole group passes once, varying elsewhere]");
    eprintln!("all mesh: {all:?}\nscene mesh: {sc:?}\nexamples: {eg:#?}");
    let mut v: Vec<_> = by_name.into_iter().collect();
    v.sort_by_key(|x| std::cmp::Reverse(x.1.1));
    for (n, (progs, sites, scene)) in v.iter().take(40) {
        eprintln!("{sites:6} sites {progs:4} programs ({scene} scene) {n}");
    }
}

/// `VICTORY_MESH_RFL=<layout hash>`: that mesh program's lane-varying first-lane reads, each with
/// the chain of instructions that wrote its source (three deep).
#[test]
fn mesh_readfirstlane_sources() {
    let Some(h) = std::env::var_os("VICTORY_MESH_RFL") else { return };
    let dir = ::host::paths::cache_dir().join("shader");
    let c = std::fs::read(dir.join("containers").join(format!("{}.dxbc", h.to_string_lossy()))).unwrap();
    let c = Container::parse(&c).unwrap();
    let n = crate::native_programs(c.part(FourCC::DXIL).unwrap().data).unwrap().into_iter().find(|p| p.stage == HwStage::Ms).unwrap();
    let p = ir::build(&n.patched_code(), n.wave64, n.vgprs).unwrap();
    let st = structure::structure(&p).unwrap();
    let lanes = super::lower::all_lane_blocks(&st).unwrap_or_else(|| vec![false; p.blocks.len()]);
    let alike = super::lower::lane_uniform(&p, &st, &lanes, None, true);
    if std::env::var_os("VICTORY_MESH_FIRST_DEBUG").is_some() {
        let bytes = std::fs::read(dir.join("containers").join(format!("{}.dxbc", h.to_string_lossy()))).unwrap();
        eprintln!("translate: {:?}; own set {:?}", crate::emit::translate(&bytes).err().map(|e| e.to_string()), super::lower::mesh_first_lane_own(&p, &st));
    }
    let insts: Vec<&ir::Inst> = p.blocks.iter().flat_map(|b| b.insts.iter()).collect();
    let def = |v: ir::Value| insts.iter().find(|j| j.writes.iter().any(|w| w.1 == v)).copied();
    fn show(i: &ir::Inst) -> String {
        format!("{:#x} {} {:?}", i.machine.offset, i.name(), i.reads.iter().filter(|r| !matches!(r.0, ir::Reg::S(126 | 127))).map(|r| format!("{:?}={}", r.0, r.1.0)).collect::<Vec<_>>())
    }
    // VICTORY_MESH_RFL_VAL=<id,id,..>: where each value comes from, four deep
    for id in std::env::var("VICTORY_MESH_RFL_VAL").unwrap_or_default().split(',').filter_map(|x| x.parse::<u32>().ok()) {
        let mut frontier = vec![(ir::Value(id), 0usize)];
        while let Some((v, d)) = frontier.pop() {
            if d > 4 {
                continue;
            }
            let pad = "  ".repeat(d);
            if let Some(j) = def(v) {
                let bb = p.blocks.iter().position(|bb| bb.insts.iter().any(|x| std::ptr::eq(x, j))).unwrap();
                eprintln!("{pad}v{} = b{bb} {}", v.0, show(j));
                frontier.extend(j.reads.iter().filter(|r| !matches!(r.0, ir::Reg::S(126 | 127))).map(|r| (r.1, d + 1)));
            } else if let Some((bb, blk, ph)) = p.blocks.iter().enumerate().find_map(|(bb, blk)| blk.phis.iter().find(|ph| ph.value == v).map(|ph| (bb, blk, ph))) {
                eprintln!("{pad}v{} = phi b{bb} {:?} {:?}", v.0, ph.reg, ph.args.iter().zip(&blk.preds).map(|(a, q)| format!("b{q}:{}", a.0)).collect::<Vec<_>>());
                frontier.extend(ph.args.iter().map(|a| (*a, d + 1)));
            } else {
                eprintln!("{pad}v{} = input", v.0);
            }
        }
    }
    if let Some(r) = std::env::var("VICTORY_MESH_RFL_AT").ok().and_then(|r| { let (a, b) = r.split_once('-')?; Some((usize::from_str_radix(a, 16).ok()?, usize::from_str_radix(b, 16).ok()?)) }) {
        for (bn, blk) in p.blocks.iter().enumerate() {
            for i in blk.insts.iter().filter(|i| (r.0..=r.1).contains(&i.machine.offset)) {
                eprintln!("b{bn} all-lanes {} {} -> {:?} guard {:?}", lanes[bn], show(i), i.writes.iter().map(|w| w.0).collect::<Vec<_>>(), st.guards[bn][blk.insts.iter().position(|j| std::ptr::eq(j, i)).unwrap()].is_some());
            }
        }
    }
    for i in insts.iter().filter(|i| i.name() == "v_readfirstlane_b32") {
        let Some(src) = i.reads.iter().find(|r| matches!(r.0, ir::Reg::V(_))).map(|r| r.1) else { continue };
        if alike.contains(&src) {
            continue;
        }
        let once = group_once_blocks(&p);
        let bn = p.blocks.iter().position(|bb| bb.insts.iter().any(|j| std::ptr::eq(j, *i))).unwrap();
        let ii = p.blocks[bn].insts.iter().position(|j| std::ptr::eq(j, *i)).unwrap();
        if super::lower::first_lane_own(&p, &st, bn, ii) || std::env::var_os("VICTORY_MESH_RFL_ALL").is_none() && super::lower::first_lane_descriptor(&p, bn, ii) {
            continue;
        }
        eprintln!(
            "site {} block {bn} of {} once {} all-lanes {} exits {:?}",
            show(i),
            p.blocks.len(),
            once[bn],
            lanes[bn],
            p.blocks.iter().map(|b| format!("{:?}", b.exit)).collect::<Vec<_>>()
        );
        let mut frontier = vec![src];
        for depth in 0..3 {
            let mut next = vec![];
            for v in frontier {
                match def(v) {
                    Some(d) => {
                        eprintln!("  {}{} (alike: {})", "  ".repeat(depth), show(d), alike.contains(&v));
                        if d.name() == "v_cndmask_b32" {
                            let m = d.reads.iter().find(|r| matches!(r.0, ir::Reg::S(c) if c < 106)).and_then(|r| st.masks.get(&r.1).copied());
                            let e = d.read(ir::Reg::S(126)).and_then(|v| st.masks.get(&v).copied());
                            let blk = p.blocks.iter().position(|bb| bb.insts.iter().any(|j| std::ptr::eq(j, d))).unwrap();
                            eprintln!("  {}   mask {:?} exec {:?} reach {:?}", "  ".repeat(depth), m.map(|m| st.bools.support(m)), e.map(|e| st.bools.support(e)), st.bools.support(st.reach[blk]));
                        }
                        next.extend(d.reads.iter().filter(|r| matches!(r.0, ir::Reg::V(_))).map(|r| r.1));
                    }
                    None => {
                        let phi = p.blocks.iter().enumerate().find_map(|(bb, blk)| blk.phis.iter().find(|ph| ph.value == v).map(|ph| (bb, blk, ph)));
                        match phi {
                            Some((bb, blk, ph)) => {
                                eprintln!("  {}phi {v:?} at b{bb} {:?} (alike: {})", "  ".repeat(depth), ph.reg, alike.contains(&v));
                                for (a, q) in ph.args.iter().zip(&blk.preds) {
                                    eprintln!("  {}  from b{q}: {} (alike: {})", "  ".repeat(depth), def(*a).map_or(format!("{a:?} input or phi"), show), alike.contains(a));
                                }
                                next.extend(ph.args.iter().copied());
                            }
                            None => eprintln!("  {}an input {v:?}", "  ".repeat(depth)),
                        }
                    }
                }
            }
            frontier = next;
        }
    }
}

/// `VICTORY_MESH_COST_BY=1`: DXIL instructions the engine makes (before dead ones are dropped)
/// per console instruction name, over every distinct mesh program of the native cache (by
/// digest), on 8 threads; `VICTORY_MESH_SET=<file of 32-hex digests>` limits it to those.
#[test]
fn mesh_dxil_by_console_instruction() {
    if std::env::var_os("VICTORY_MESH_COST_BY").is_none() {
        return;
    }
    let set: Option<std::collections::HashSet<String>> = std::env::var("VICTORY_MESH_SET")
        .ok()
        .and_then(|f| std::fs::read_to_string(f).ok())
        .map(|s| s.split_whitespace().filter(|w| w.len() == 32).map(String::from).collect());
    let dir = ::host::paths::cache_dir().join("shader");
    let mut seen = std::collections::HashSet::new();
    let mut files = vec![];
    for l in std::fs::read_to_string(dir.join("containers.tsv")).unwrap().lines().skip(1) {
        let f: Vec<&str> = l.split('\t').collect();
        if !f[2].starts_with("ms") {
            continue;
        }
        let Ok(bytes) = std::fs::read(dir.join("containers").join(format!("{}.dxbc", f[4]))) else { continue };
        let k = crate::meshfit::key(&bytes);
        if set.as_ref().is_some_and(|s| !s.contains(&k)) || !seen.insert(k) {
            continue;
        }
        files.push(bytes);
    }
    let next = std::sync::atomic::AtomicUsize::new(0);
    let total: std::sync::Mutex<std::collections::BTreeMap<String, (usize, usize)>> = Default::default();
    let ok = std::sync::atomic::AtomicUsize::new(0);
    std::thread::scope(|s| {
        for _ in 0..8 {
            s.spawn(|| {
                super::lower::COST.with_borrow_mut(|c| *c = Some(Default::default()));
                loop {
                    let k = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let Some(b) = files.get(k) else { break };
                    if crate::emit::translate(b).is_ok() {
                        ok.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    }
                }
                let mine = super::lower::COST.with_borrow_mut(|c| c.take()).unwrap_or_default();
                let mut t = total.lock().unwrap();
                for (k, (n, m)) in mine {
                    let e = t.entry(k).or_default();
                    e.0 += n;
                    e.1 += m;
                }
            });
        }
    });
    let mut t = total.into_inner().unwrap();
    let after = t.remove("(after clean-up)").unwrap_or_default();
    eprintln!("after clean-up: {} DXIL in {} programs", after.1, after.0);
    let (n_all, m_all): (usize, usize) = t.values().fold((0, 0), |a, x| (a.0 + x.0, a.1 + x.1));
    eprintln!("programs {} (translated {}); console instructions {n_all}; DXIL made {m_all} ({:.2} per console instruction)", files.len(), ok.into_inner(), m_all as f64 / n_all.max(1) as f64);
    let mut v: Vec<_> = t.into_iter().collect();
    v.sort_by_key(|x| std::cmp::Reverse(x.1.1));
    for (k, (n, m)) in v.iter().take(45) {
        eprintln!("{m:9} {:5.1}%  {n:8} x {:6.2}  {k}", 100.0 * *m as f64 / m_all.max(1) as f64, *m as f64 / (*n).max(1) as f64);
    }
}

/// The delayed hand-off on WARP: the triangle is the plain one (WARP cannot show the wait; the
/// card test below is the one that can fail).
#[test]
fn a_delayed_lds_hand_off_draws_the_plain_triangle_on_warp() {
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let want = expected();
    let got = lit_on_warp(&handoff(Handoff::Delayed));
    eprintln!("delayed LDS hand-off (VICTORY_GROUP_SYNC {}): {got:?} texels, the console's {want}", super::group_sync());
    assert_eq!(got, Ok(want));
}

/// CARD (`VICTORY_CARD=1`, for the orchestrator to schedule): the delayed hand-off on the card.
/// With `VICTORY_GROUP_SYNC` 2 (the default) wave 1 waits at the barrier and draws the plain
/// triangle; with 0 (no group wait) it reads before wave 0's write lands and must not. Run it at
/// 2, 1 and 0: 2 passing and 0 failing shows the barriers in the wave-index arms hold.
#[test]
fn card_a_delayed_lds_hand_off_waits_at_the_barrier() {
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let want = match lit_on(&corners(0), false) {
        Err(e) if e.starts_with("skipped") => return eprintln!("{e}"),
        r => r.expect("the plain triangle draws on the card"),
    };
    let got = lit_on(&handoff(Handoff::Delayed), false);
    eprintln!("CARD: delayed LDS hand-off (VICTORY_GROUP_SYNC {}): {got:?} texels, the console's {want}", super::group_sync());
    assert_eq!(got, Ok(want));
}

/// `VICTORY_MESH_BARRIERS=1`: the barriers (dx.op.barrier and their modes) in the delayed
/// hand-off's DXIL at this run's `VICTORY_GROUP_SYNC`, with the instruction before each.
#[test]
fn delayed_hand_off_barriers() {
    if std::env::var_os("VICTORY_MESH_BARRIERS").is_none() {
        return;
    }
    let ms = handoff(Handoff::Delayed);
    let dis = ::shader::dxc::Dxc::new().unwrap().disassemble(&ms.dxil).unwrap();
    let lines: Vec<&str> = dis.lines().collect();
    let muls = lines.iter().filter(|l| l.contains(" mul i32 ")).count();
    let xors = lines.iter().filter(|l| l.contains(" xor i32 ")).count();
    eprintln!("GROUP_SYNC {}: {muls} i32 multiplies, {xors} xors", super::group_sync());
    for (k, l) in lines.iter().enumerate().filter(|(_, l)| l.contains("@dx.op.barrier(i32 80")) {
        eprintln!("  {}\n    <- {}", l.trim(), lines[k.saturating_sub(1)].trim());
    }
}
