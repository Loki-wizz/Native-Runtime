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
/// runs it, the triangle is the plain one.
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
