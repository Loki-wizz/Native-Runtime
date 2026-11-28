use super::*;
use crate::isa::{self, Enc};

fn op(e: Enc, n: &str) -> u32 {
    (0..1024u16).find(|&k| isa::name(e, k) == Some(n)).unwrap_or_else(|| panic!("{n}")) as u32
}
fn sop1(n: &str, d: u32, s0: u32) -> u32 {
    0xbe80_0000 | d << 16 | op(Enc::Sop1, n) << 8 | s0
}
fn sop2(n: &str, d: u32, s0: u32, s1: u32) -> u32 {
    0x8000_0000 | op(Enc::Sop2, n) << 23 | d << 16 | s1 << 8 | s0
}
fn sopc(n: &str, s0: u32, s1: u32) -> u32 {
    0xbf00_0000 | op(Enc::Sopc, n) << 16 | s1 << 8 | s0
}
fn sopp(n: &str, imm: i16) -> u32 {
    0xbf80_0000 | op(Enc::Sopp, n) << 16 | imm as u16 as u32
}
fn vop1(n: &str, d: u32, s0: u32) -> u32 {
    0x7e00_0000 | d << 17 | op(Enc::Vop1, n) << 9 | s0
}
fn vop2(n: &str, d: u32, s0: u32, v1: u32) -> u32 {
    op(Enc::Vop2, n) << 25 | d << 17 | v1 << 9 | s0
}
fn vopc(n: &str, s0: u32, v1: u32) -> u32 {
    0x7c00_0000 | op(Enc::Vopc, n) << 17 | v1 << 9 | s0
}
fn vop3(n: &str, d: u32, s: [u32; 3]) -> [u32; 2] {
    [0xd400_0000 | op(Enc::Vop3, n) << 16 | d, s[2] << 18 | s[1] << 9 | s[0]]
}
const V: u32 = 256;

fn exec_prog(words: &[u32], w: Wave) -> Done {
    let mut words = words.to_vec();
    words.push(isa::S_CODE_END);
    let bytes: Vec<u8> = words.iter().flat_map(|x| x.to_le_bytes()).collect();
    let code = isa::decode(&bytes).unwrap();
    run(&code, w, &Memory::default(), 10_000).unwrap()
}

#[test]
fn a_divergent_if_masks_lanes_and_restores_exec() {
    // v1 = lane id (set by the test). Lanes below 8 take the if.
    //   v_cmp_gt_u32 vcc, 8, v1 ; s_and_saveexec_b64 s[0:1], vcc ; s_cbranch_execz skip
    //   v_mov_b32 v2, 5 ; skip: s_mov_b64 exec, s[0:1] ; v_add_nc_u32 v3, 1, v2 ; s_endpgm
    let p = [
        vopc("v_cmp_gt_u32", 128 + 8, 1),
        sop1("s_and_saveexec_b64", 0, VCC),
        sopp("s_cbranch_execz", 1),
        vop1("v_mov_b32", 2, 128 + 5),
        sop1("s_mov_b64", EXEC, 0),
        vop2("v_add_nc_u32", 3, 128 + 1, 2),
        sopp("s_endpgm", 0),
    ];
    let mut w = Wave::new(64);
    for l in 0..64 {
        w.v[1][l] = l as u32;
    }
    let d = exec_prog(&p, w);
    assert_eq!(d.wave.exec(), u64::MAX);
    assert_eq!(d.wave.mask(0), u64::MAX, "the saved exec");
    for l in 0..64 {
        assert_eq!((d.wave.v[2][l], d.wave.v[3][l]), if l < 8 { (5, 6) } else { (0, 1) }, "lane {l}");
    }
    // In a 32-lane wave the same program runs with the 32-bit saveexec.
    let mut p32 = p;
    p32[1] = sop1("s_and_saveexec_b32", 0, VCC);
    p32[4] = sop1("s_mov_b32", EXEC, 0);
    let mut w = Wave::new(32);
    for l in 0..32 {
        w.v[1][l] = l as u32;
    }
    let d = exec_prog(&p32, w);
    assert_eq!((d.wave.exec(), d.wave.v[2][7], d.wave.v[2][8]), (0xffff_ffff, 5, 0));
}

#[test]
fn a_scalar_loop_runs_until_scc_clears() {
    // s2 = 0 ; loop: s_add_u32 s2, s2, 3 ; s_cmp_lt_u32 s2, 10 ; s_cbranch_scc1 loop ; s_endpgm
    let p = [sop1("s_mov_b32", 2, 128), sop2("s_add_u32", 2, 2, 128 + 3), sopc("s_cmp_lt_u32", 2, 128 + 10), sopp("s_cbranch_scc1", -3), sopp("s_endpgm", 0)];
    let d = exec_prog(&p, Wave::new(64));
    assert_eq!(d.wave.s[2], 12);
    assert_eq!(d.steps, 1 + 4 * 3 + 1);
}

#[test]
fn mad_rounds_twice_fma_once_and_denormals_flush() {
    // v4 = 1 + 2^-12, v5 = -(1 + 2^-11): a*b = 1 + 2^-11 + 2^-24 rounds to 1 + 2^-11.
    let (a, c) = (0x3f80_0800u32, 0xbf80_1000u32);
    let mut p = vec![vop1("v_mov_b32", 4, 255), a, vop1("v_mov_b32", 5, 255), c];
    p.extend(vop3("v_mad_f32", 6, [V + 4, V + 4, V + 5]));
    p.extend(vop3("v_fma_f32", 7, [V + 4, V + 4, V + 5]));
    p.extend([vop1("v_mov_b32", 8, 128 + 1), vop2("v_add_f32", 9, 128, 8), sopp("s_endpgm", 0)]);
    let d = exec_prog(&p, Wave::new(32));
    assert_eq!(d.wave.v[6][0], 0, "mad: product rounded, then the sum");
    assert_eq!(d.wave.v[7][0], 0x3380_0000, "fma: 2^-24");
    assert_eq!((d.wave.v[8][0], d.wave.v[9][0]), (1, 0), "a move keeps a denormal, an add flushes it");
}

#[test]
fn a_compressed_export_reads_f16_pairs() {
    // v1 = 1.0, v2 = 0.5 ; v3 = pkrtz(v1, v2) ; exp mrt0 compr en 0x3 v3, v3 ; s_endpgm
    let p = [vop1("v_mov_b32", 1, 242), vop1("v_mov_b32", 2, 240), vop2("v_cvt_pkrtz_f16_f32", 3, V + 1, 2), 0xf800_0403, 0x0000_0303, sopp("s_endpgm", 0)];
    let d = exec_prog(&p, Wave::new(64));
    let e = &d.exports[0];
    assert_eq!((e.target, e.compr, e.data[5][0]), (0, true, 0x3800_3c00));
    assert_eq!((e.component(5, 0), e.component(5, 1), e.component(5, 2)), (Some(0x3f80_0000), Some(0x3f00_0000), None));
}

#[test]
fn f16_conversions_round_toward_zero_and_are_exact_back() {
    assert_eq!(f32_to_f16_rtz(65519.0f32.to_bits()), 0x7bff);
    assert_eq!(f32_to_f16_rtz(1e9f32.to_bits()), 0x7bff);
    assert_eq!(f32_to_f16_rtz(f32::INFINITY.to_bits()), 0x7c00);
    assert_eq!(f32_to_f16_rtz((2f32.powi(-24) * 3.5).to_bits()), 3, "subnormal, truncated");
    assert_eq!(f32_to_f16_rtz((-2f32.powi(-14)).to_bits()), 0x8400);
    for h in [0u32, 1, 0x3ff, 0x400, 0x3c00, 0x7bff, 0x8001, 0xfbff] {
        assert_eq!(f32_to_f16_rtz(f16_to_f32(h)), h, "{h:#x}");
    }
}

#[test]
fn guide_cases_min_zeros_fract_med3_nan_and_a_full_scalar_field() {
    // v1 = +0, v2 = -0 (bfrev of 1), v3 = -2^-30, v4 = NaN ; s3 = 0x00200000 (offset 0, width 32)
    let mut p = vec![vop1("v_mov_b32", 1, 128), vop1("v_bfrev_b32", 2, 129), vop1("v_mov_b32", 3, 255), 0xb080_0000, vop1("v_mov_b32", 4, 255), 0x7fc0_0000];
    p.extend([vop2("v_min_f32", 5, V + 1, 2), vop2("v_min_f32", 6, V + 2, 1), vop2("v_max_f32", 7, V + 1, 2)]);
    p.push(vop1("v_fract_f32", 8, V + 3));
    p.extend(vop3("v_med3_f32", 9, [V + 4, V + 1, 128 + 5]));
    p.extend([sop1("s_mov_b32", 3, 255), 0x0020_0000, sop1("s_mov_b32", 4, 255), 0xdead_beef, sop2("s_bfe_u32", 5, 4, 3), sopp("s_endpgm", 0)]);
    let d = exec_prog(&p, Wave::new(32));
    assert_eq!((d.wave.v[5][0], d.wave.v[6][0], d.wave.v[7][0]), (0x8000_0000, 0x8000_0000, 0), "min keeps -0, max keeps +0");
    assert_eq!(d.wave.v[8][0], 0x3f80_0000, "fract(-2^-30) = -2^-30 + 1, rounded to 1.0");
    assert_eq!(d.wave.v[9][0], 0, "med3 with a NaN is min3: min(+0, 5)");
    assert_eq!(d.wave.s[5], 0xdead_beef, "a scalar field of width 32 keeps every bit");
}

#[test]
fn scalar_loads_read_through_a_pointer_and_a_buffer_descriptor() {
    // s[0:1] = 0x1_0000_0100 (a table); s_load_dwordx4 s[4:7], s[0:1], 0x10 reads a V# from it;
    // s_buffer_load_dwordx2 s[8:9], s[4:7], 0x8 reads constants through it, with SOFFSET = s10.
    let smem = |n: &str, d: u32, base: u32, off: u32, soff: u32| [0xf400_0000 | op(Enc::Smem, n) << 18 | d << 6 | base / 2, soff << 25 | off];
    let mut p = vec![];
    p.extend(smem("s_load_dwordx4", 4, 0, 0x10, 125));
    p.extend(smem("s_buffer_load_dwordx2", 8, 4, 0x8, 10));
    p.push(sopp("s_endpgm", 0));
    let mut w = Wave::new(32);
    (w.s[0], w.s[1], w.s[10]) = (0x100, 1, 4);
    let mut mem = Memory::default();
    let vsharp = [0x2000u32, 0x0000_0002, 0x40, 0];
    let mut table = vec![0u8; 0x10];
    table.extend(vsharp.iter().flat_map(|x| x.to_le_bytes()));
    mem.map(0x1_0000_0100, table);
    mem.map(0x2_0000_2000, (0..16u32).flat_map(|x| (0xc000 + x).to_le_bytes()).collect());
    let mut words = p.clone();
    words.push(isa::S_CODE_END);
    let code = isa::decode(&words.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
    let d = run(&code, w.clone(), &mem, 100).unwrap();
    assert_eq!(&d.wave.s[4..8], &vsharp);
    assert_eq!((d.wave.s[8], d.wave.s[9]), (0xc003, 0xc004), "base 0x2_0000_2000 + 0x8 + 4");
    // Past num_records (0x40 bytes) is refused, not read as zero.
    w.s[10] = 0x3c;
    assert!(run(&code, w, &mem, 100).err().unwrap().contains("past num_records"));
}

#[test]
fn buffer_loads_fetch_typed_vertices_and_range_check() {
    let mubuf = |n: &str, vdata: u32, vaddr: u32, srsrc: u32, soff: u32, idxen: u32, offen: u32, off: u32| [0xe000_0000 | op(Enc::Mubuf, n) << 18 | idxen << 13 | offen << 12 | off, soff << 24 | (srsrc / 4) << 16 | vdata << 8 | vaddr];
    let mtbuf = |n: &str, dfmt: u32, vdata: u32, vaddr: u32, srsrc: u32| {
        let o = op(Enc::Mtbuf, n);
        [0xe800_0000 | dfmt << 19 | (o & 7) << 16 | 1 << 13, 128 << 24 | (o >> 3) << 21 | (srsrc / 4) << 16 | vdata << 8 | vaddr]
    };
    let mut p = vec![];
    // Vertex fetch: index v0, stride 4, 8_8_8_8_UNORM (56) from the instruction.
    p.extend(mtbuf("tbuffer_load_format_xyzw", 56, 1, 0, 4));
    // The same buffer through the V#'s own format (22, 32_FLOAT) and dst_sel (X, 1, 0, 0).
    p.extend(mubuf("buffer_load_format_xy", 5, 0, 8, 128, 1, 0, 0));
    // An untyped dword at offset v8 (offen) + 4 through a raw V# (stride 0, 12 bytes, OOB 3).
    p.extend(mubuf("buffer_load_dword", 7, 8, 12, 128, 0, 1, 4));
    p.push(sopp("s_endpgm", 0));
    let mut w = Wave::new(32);
    for l in 0..32 {
        w.v[0][l] = l as u32;
        w.v[8][l] = 4 * l as u32;
    }
    // s[4:7]: base 0x3000, stride 4, 3 records, OOB_SELECT 0. s[8:11]: the same with format
    // 22 and dst_sel x = R (4), y = 1.
    w.s[4..8].copy_from_slice(&[0x3000, 4 << 16, 3, 0]);
    w.s[8..12].copy_from_slice(&[0x3000, 4 << 16, 3, 4 | 1 << 3 | 22 << 12]);
    w.s[12..16].copy_from_slice(&[0x3000, 0, 12, 3 << 28]);
    let mut mem = Memory::default();
    mem.map(0x3000, vec![0, 0x80, 0xff, 0x33, 1, 2, 3, 4, 0, 0, 0x80, 0x3f, 9, 9, 9, 9]);
    let mut words = p.clone();
    words.push(isa::S_CODE_END);
    let code = isa::decode(&words.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
    let d = run(&code, w, &mem, 100).unwrap();
    let v = |r: usize, l: usize| d.wave.v[r][l];
    assert_eq!([v(1, 0), v(2, 0), v(3, 0), v(4, 0)], [0, (128.0f32 / 255.0).to_bits(), 1.0f32.to_bits(), (51.0f32 / 255.0).to_bits()]);
    assert_eq!([v(1, 3), v(2, 3), v(3, 3), v(4, 3)], [0; 4], "index 3 of 3 records is out of range");
    assert_eq!((v(5, 2), v(6, 2)), (1.0f32.to_bits(), 1.0f32.to_bits()), "R as 32_FLOAT, then the constant 1");
    assert_eq!((v(5, 5), v(6, 5)), (0, 1.0f32.to_bits()), "out of range: 0, but dst_sel 1 still gives 1");
    assert_eq!((v(7, 0), v(7, 1), v(7, 2)), (0x0403_0201, 0x3f80_0000, 0), "raw: dwords at 4 and 8; 12 + 4 > 12 bytes is out");
}

#[test]
fn interpolation_reads_parameters_and_interpolates() {
    // m0 = 0 ; v_interp_mov_f32 v1, p0, attr1.z ; v_interp_p1_f32 v2, v0, attr0.x ;
    // v_interp_p2_f32 v2, v3, attr0.x ; s_endpgm  (v0 = I, v3 = J)
    let vintrp = |o: u32, vdst: u32, attr: u32, chan: u32, vsrc: u32| 0xc800_0000 | vdst << 18 | o << 16 | attr << 10 | chan << 8 | vsrc;
    let p = [sop1("s_mov_b32", M0, 128), vintrp(2, 1, 1, 2, 2), vintrp(0, 2, 0, 0, 0), vintrp(1, 2, 0, 0, 3), sopp("s_endpgm", 0)];
    let mut mem = Memory::default();
    let b = |x: f32| x.to_bits();
    mem.params = vec![[[b(1.0), b(2.0), b(4.0)], [0; 3], [0; 3], [0; 3]], [[0; 3], [0; 3], [b(7.5), b(0.5), b(0.25)], [0; 3]]];
    let mut w = Wave::new(32);
    (w.v[0][0], w.v[3][0]) = (b(0.25), b(0.5));
    let mut words = p.to_vec();
    words.push(isa::S_CODE_END);
    let code = isa::decode(&words.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
    let d = run(&code, w.clone(), &mem, 100).unwrap();
    assert_eq!(d.wave.v[1][0], b(7.5), "mov p0");
    assert_eq!(d.wave.v[2][0], b(1.0 + 2.0 * 0.25 + 4.0 * 0.5), "P0 + P10 I + P20 J");
    w.s[M0 as usize] = 1 << 16;
    let mut q = p;
    q[0] = vop1("v_mov_b32", 9, 128);
    let code = isa::decode(&q.iter().chain([&isa::S_CODE_END]).flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
    assert!(run(&code, w, &mem, 100).err().unwrap().contains("new_prim_mask"));
}

#[test]
fn whole_quad_mode_fills_each_touched_quad() {
    // exec = 0x0000_0000_8000_0012 -> s_wqm_b64 exec, exec -> 0x0000_0000_f000_00ff
    let p = [sop1("s_wqm_b64", EXEC, EXEC), sopp("s_endpgm", 0)];
    let mut w = Wave::new(64);
    w.set_mask(EXEC, 0x8000_0012);
    let d = exec_prog(&p, w);
    assert_eq!((d.wave.exec(), d.wave.scc), (0xf000_00ff, true));
}

#[test]
fn point_sampling_reads_texels_through_t_and_s_descriptors() {
    let mimg = |n: &str, dmask: u32, vdata: u32, vaddr: u32| {
        let o = op(Enc::Mimg, n);
        [0xf000_0000 | (o & 0x7f) << 18 | o >> 7 | 1 << 15 | dmask << 8 | 1 << 3, 12 / 4 << 21 | 8 / 4 << 16 | vdata << 8 | vaddr]
    };
    let mut p = vec![];
    p.extend(mimg("image_sample_lz", 0b1010, 10, 0)); // G, A of texel (u, v) = (v0, v1)
    p.extend(mimg("image_sample_c_lz", 0b0001, 12, 2)); // ref v2, (u, v) = (v3, v4)
    p.push(sopp("s_endpgm", 0));
    let mut w = Wave::new(32);
    // T#: base 0x8000, format 56 (8_8_8_8_UNORM), 4 x 2 texels, dst_sel RGBA, linear, 2D.
    let (wm1, hm1) = (3u32, 1u32);
    w.s[8..12].copy_from_slice(&[0x80, 56 << 20 | (wm1 & 3) << 30, wm1 >> 2 | hm1 << 14 | 1 << 31, 4 | 5 << 3 | 6 << 6 | 7 << 9 | 9 << 28]);
    // S#: x wraps (0), y clamps to the last texel (2), compare LESS (1), point filters.
    w.s[12..16].copy_from_slice(&[2 << 3 | 1 << 12, 0, 0, 0]);
    let mut mem = Memory::default();
    mem.map(0x8000, (0..8u32).flat_map(|t| [t as u8 * 16, t as u8 * 16 + 1, 0, 0xff - t as u8]).collect());
    let b = |x: f32| x.to_bits();
    // lane 0: texel (1, 0); lane 1: u = 1.125 wraps to x 0, v = 7.0 clamps to row 1.
    (w.v[0][0], w.v[1][0], w.v[0][1], w.v[1][1]) = (b(0.375), b(0.25), b(1.125), b(7.0));
    // PCF: red of texel (2, 1) = 6 * 16 / 255; lane 0 ref below it, lane 1 above it.
    for l in 0..2 {
        (w.v[3][l], w.v[4][l]) = (b(0.625), b(0.75));
    }
    (w.v[2][0], w.v[2][1]) = (b(0.3), b(0.4));
    let mut words = p.clone();
    words.push(isa::S_CODE_END);
    let code = isa::decode(&words.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
    let d = run(&code, w, &mem, 100).unwrap();
    let u = |x: u32| (x as f32 / 255.0).to_bits();
    assert_eq!((d.wave.v[10][0], d.wave.v[11][0]), (u(17), u(254)), "texel 1: G = 17, A = 254");
    assert_eq!((d.wave.v[10][1], d.wave.v[11][1]), (u(4 * 16 + 1), u(255 - 4)), "x wraps to 0, y clamps to 1: texel 4");
    assert_eq!((d.wave.v[12][0], d.wave.v[12][1]), (b(1.0), b(0.0)), "0.3 < 96/255 passes, 0.4 does not");
}

#[test]
fn bilinear_sampling_weights_four_texels_and_marks_the_result_filtered() {
    let o = op(Enc::Mimg, "image_sample_lz");
    let mut p = vec![0xf000_0000 | (o & 0x7f) << 18 | o >> 7 | 1 << 15 | 0b0001 << 8 | 1 << 3, 12 / 4 << 21 | 8 / 4 << 16 | 10 << 8];
    p.push(sopp("s_endpgm", 0));
    p.push(isa::S_CODE_END);
    let mut w = Wave::new(32);
    // T# as in the point test (4 x 2, 8_8_8_8_UNORM); S#: clamp both axes, mag and min bilinear.
    let (wm1, hm1) = (3u32, 1u32);
    w.s[8..12].copy_from_slice(&[0x80, 56 << 20 | (wm1 & 3) << 30, wm1 >> 2 | hm1 << 14 | 1 << 31, 4 | 5 << 3 | 6 << 6 | 7 << 9 | 9 << 28]);
    w.s[12..16].copy_from_slice(&[2 | 2 << 3, 0, 1 << 20 | 1 << 22, 0]);
    let mut mem = Memory::default();
    mem.map(0x8000, (0..8u32).flat_map(|t| [t as u8 * 16, 0, 0, 0xff]).collect());
    // (0.5, 0.5): x = 1.5, y = 0.5, so texels (1, 0), (2, 0), (1, 1), (2, 1) a quarter each.
    (w.v[0][0], w.v[1][0]) = (0.5f32.to_bits(), 0.5f32.to_bits());
    let code = isa::decode(&p.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
    let d = run(&code, w, &mem, 100).unwrap();
    let r = f32::from_bits(d.wave.v[10][0]);
    assert!((r - 56.0 / 255.0).abs() < 1e-6, "(16 + 32 + 80 + 96) / 4 / 255, got {r}");
    assert_eq!(d.wave.filtered[10] & 1, 1, "a filtered sample is marked");
    assert_eq!(d.wave.approx[10] & 1, 0);
}

/// REF_TALLY=<program key>: which instructions of a program the reference refuses, run one at a
/// time on an empty wave (memory refusals mean the instruction itself is executed).
#[test]
fn tally_refusals_of_a_program() {
    let Ok(key) = std::env::var("REF_TALLY") else { return };
    let p = crate::store::Program::from_bytes(&std::fs::read(crate::programs_dir().join(format!("{key}.prog"))).unwrap()).unwrap();
    let code = isa::decode(&p.code).unwrap();
    let end = isa::decode(&[sopp("s_endpgm", 0), isa::S_CODE_END].iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
    let mut refused = std::collections::BTreeMap::<String, usize>::new();
    for i in &code {
        if i.enc == Enc::Sopp {
            continue;
        }
        let mut one = i.clone();
        one.off = 0;
        let mut e = end[0].clone();
        e.off = one.len();
        if let Err(why) = run(&[one, e], Wave::new(64), &Memory::default(), 4) {
            if !why.contains("unmapped") && !why.contains("no parameters") {
                *refused.entry(why.split(" at ").next().unwrap().to_string() + " | " + why.rsplit(": ").next().unwrap()).or_default() += 1;
            }
        }
    }
    for (k, n) in &refused {
        eprintln!("{n:5}  {k}");
    }
}

#[test]
fn lane_reads_and_writes_bit_counts_and_wide_shifts() {
    // v1 = lane id. s2 = 5 ; v_readlane_b32 s3, v1, s2 ; v_writelane_b32 v4, s2, 7 ;
    // v_mbcnt_lo_u32_b32 v5, -1, 0 ; s_bcnt1_i32_b32 s6, 0xcccccccc ; s_cmpk_gt_u32 s6, 15 ;
    // v_lshlrev_b64 v[8:9], 36, v[1:2] (v2 = 0) ; s_pack_lh_b32_b16 s7, s2, 0xabcd1234
    let mut p = vec![sop1("s_mov_b32", 2, 128 + 5)];
    p.extend(vop3("v_readlane_b32", 3, [V + 1, 2, 0]));
    p.extend(vop3("v_writelane_b32", 4, [2, 128 + 7, 0]));
    p.extend(vop3("v_mbcnt_lo_u32_b32", 5, [193, 128, 0]));
    p.extend([sop1("s_bcnt1_i32_b32", 6, 255), 0xcccc_cccc, 0xb000_0000 | op(Enc::Sopk, "s_cmpk_gt_u32") << 23 | 6 << 16 | 15]);
    p.extend(vop3("v_lshlrev_b64", 8, [128 + 36, V + 1, 0]));
    p.extend([sop2("s_pack_lh_b32_b16", 7, 2, 255), 0xabcd_1234, sopp("s_endpgm", 0)]);
    let mut w = Wave::new(32);
    for l in 0..32 {
        w.v[1][l] = l as u32;
    }
    w.set_mask(EXEC, 0xffff_fff0);
    let d = exec_prog(&p, w);
    assert_eq!(d.wave.s[3], 5, "readlane ignores exec");
    assert_eq!((d.wave.v[4][7], d.wave.v[4][8]), (5, 0), "writelane writes lane 7 only");
    assert_eq!((d.wave.v[5][4], d.wave.v[5][20]), (4, 20), "mbcnt of all ones: the lane's position");
    assert_eq!((d.wave.s[6], d.wave.scc), (16, true));
    assert_eq!((d.wave.v[8][6], d.wave.v[9][6]), (0, 6 << 4), "6 << 36");
    assert_eq!(d.wave.s[7], 0xabcd_0005);
}

#[test]
fn global_loads_through_a_vgpr_pair_or_an_sgpr_base() {
    let glob = |n: &str, vdst: u32, addr: u32, saddr: u32, off: i32| [0xdc00_0000 | op(Enc::Global, n) << 18 | 2 << 14 | (off as u32 & 0xfff), vdst << 24 | saddr << 16 | addr];
    let mut p = vec![];
    p.extend(glob("global_load_dwordx2", 4, 0, 125, -8)); // v[0:1] = address
    p.extend(glob("global_load_sbyte", 6, 2, 10, 3)); // s[10:11] + v2 + 3
    p.push(sopp("s_endpgm", 0));
    let mut w = Wave::new(32);
    (w.v[0][0], w.v[1][0], w.v[2][0], w.s[10], w.s[11]) = (0x108, 1, 8, 0x100, 1);
    w.set_mask(EXEC, 1);
    let mut mem = Memory::default();
    mem.map(0x1_0000_0100, vec![1, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0x80]);
    let mut words = p.clone();
    words.push(isa::S_CODE_END);
    let code = isa::decode(&words.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
    let d = run(&code, w, &mem, 100).unwrap();
    assert_eq!((d.wave.v[4][0], d.wave.v[5][0]), (1, 2), "0x1_0000_0108 - 8");
    assert_eq!(d.wave.v[6][0], 0xffff_ff80, "byte 0x80 at 0x1_0000_010b, sign-extended");
}

#[test]
fn sdwa_selects_sub_dword_sources_and_destinations() {
    // v_mul_i32_i24 v3, sext(v1[31:16]), v2 ; v_mov_b32 v4 byte 1 <- v1 byte 0, preserving the rest
    let sdwa = |dst_sel: u32, dst_u: u32, src0: u32, s0_sel: u32, s0_sext: u32, s1_sel: u32| src0 | dst_sel << 8 | dst_u << 11 | s0_sel << 16 | s0_sext << 19 | s1_sel << 24;
    let p = [vop2("v_mul_i32_i24", 3, 249, 2), sdwa(6, 0, 1, 5, 1, 6), vop1("v_mov_b32", 4, 249), sdwa(1, 2, 1, 0, 0, 6), sopp("s_endpgm", 0)];
    let mut w = Wave::new(32);
    (w.v[1][0], w.v[2][0], w.v[4][0]) = (0xfffe_00ab, 7, 0x1122_3344);
    w.set_mask(EXEC, 1);
    let d = exec_prog(&p, w);
    assert_eq!(d.wave.v[3][0], (-14i32) as u32, "sext(0xfffe) * 7");
    assert_eq!(d.wave.v[4][0], 0x1122_ab44, "byte 1 written, the rest preserved");
}

#[test]
fn transcendentals_mark_their_results_approximate() {
    // v1 = 4.0 ; v2 = rsq(v1) ; v3 = v2 + 1 ; v4 = 1 + 1 ; exp mrt0 v3, v4, v3, v4
    let p = [vop1("v_mov_b32", 1, 246), vop1("v_rsq_f32", 2, V + 1), vop2("v_add_f32", 3, 242, 2), vop2("v_add_f32", 4, 242, 0), 0xf800_080f, 0x0403_0403, sopp("s_endpgm", 0)];
    let mut w = Wave::new(32);
    w.v[0][0] = 1.0f32.to_bits();
    w.set_mask(EXEC, 1);
    let d = exec_prog(&p, w);
    assert_eq!(d.wave.v[2][0], 0.5f32.to_bits());
    let e = &d.exports[0];
    assert_eq!([e.approximate(0, 0), e.approximate(0, 1)], [true, false], "rsq taints v2 and v3, not v4");
}

#[test]
fn dpp_moves_data_between_lanes_of_a_row() {
    // v1 = lane id. v2 = quad_perm [3,2,1,0] of v1 ; v3 = row_shr:1 of v1 (lane 0 of each row
    // keeps v3 = 99, BC = 0) ; v4 = row_mirror, only rows 0 (row mask 0b0001).
    let dpp = |ctrl: u32, bc: u32, row: u32| 1 | ctrl << 8 | bc << 19 | 0xf << 24 | row << 28;
    let p = [vop1("v_mov_b32", 2, 250), dpp(0x1b, 0, 0xf), vop1("v_mov_b32", 3, 250), dpp(0x111, 0, 0xf), vop1("v_mov_b32", 4, 250), dpp(0x140, 0, 1), sopp("s_endpgm", 0)];
    let mut w = Wave::new(32);
    for l in 0..32 {
        (w.v[1][l], w.v[3][l], w.v[4][l]) = (l as u32, 99, 99);
    }
    let d = exec_prog(&p, w);
    assert_eq!(&d.wave.v[2][..8], &[3, 2, 1, 0, 7, 6, 5, 4]);
    assert_eq!((d.wave.v[3][0], d.wave.v[3][1], d.wave.v[3][16], d.wave.v[3][17]), (99, 0, 99, 16));
    assert_eq!((d.wave.v[4][0], d.wave.v[4][15], d.wave.v[4][16]), (15, 0, 99), "row 1 masked");
}

#[test]
fn a_walk_region_is_answered_by_the_scene() {
    use crate::walks::{Hit, Mask, Region};
    // The region spans an undecodable stand-in (DS op 90) and is skipped whole:
    //   0x0 v_mov_b32 v7, 0x7 (a marker before) ; 0x4 [region: the DS word, 8 bytes] ;
    //   0xc v_add_nc_u32 v9, 1, v7 (after) ; s_endpgm
    let ds90 = [0xd800_0000 | 90 << 17, 0];
    let p = [vop1("v_mov_b32", 7, 128 + 7), ds90[0], ds90[1], vop2("v_add_nc_u32", 9, 129, 7), sopp("s_endpgm", 0)];
    let scene = scene::Scene {
        instances: vec![scene::Instance { transform: [1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., 5.], id: 3, mask: 0x01, flags: 0, geometries: vec![vec![[[-1., -1., 0.], [-1., 2., 0.], [2., -1., 0.]]]] }],
    };
    let region = Region { mask: Mask::Known(0xff), hit: Hit::Closest, origin: [V, V + 1, V + 2], dir: [V + 3, V + 4, V + 5], tmin: None, tmax: V + 6, flags: None, hit_out: Some(V + 7), instance: Some(V + 8), geometry: None, primitive: None, bary: None };
    let mut w = Wave::new(32);
    let b = |x: f32| x.to_bits();
    for l in 0..2 {
        // lane 0 hits at t = 5 (z = 5 plane), lane 1 misses (x = 3).
        (w.v[0][l], w.v[1][l], w.v[2][l], w.v[3][l], w.v[4][l], w.v[5][l], w.v[6][l]) = (b(l as f32 * 3.0), 0, 0, 0, 0, b(1.0), b(100.0));
    }
    w.set_mask(EXEC, 3);
    let mut words = p.to_vec();
    words.push(isa::S_CODE_END);
    let code = isa::decode(&words.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
    let r = [WalkRegion { entry: 4, exit: 0xc, region: &region, scene: &scene }];
    let d = run_regions(&code, w, &Memory::default(), &r, 100).unwrap();
    assert_eq!((d.wave.v[7][0], d.wave.v[6][0], d.wave.v[9][0]), (1, b(5.0), 2), "hit: t = 5, then the code after");
    assert_eq!((d.wave.v[7][1], d.wave.v[6][1], d.wave.v[9][1]), (0, b(100.0), 1), "miss: extent kept");
}

fn vop3p(n: &str, d: u32, s: [u32; 3], opsel: u32, opsel_hi: u32, neg: u32, neg_hi: u32) -> [u32; 2] {
    [0xcc00_0000 | op(Enc::Vop3p, n) << 16 | (opsel_hi >> 2 & 1) << 14 | opsel << 11 | neg_hi << 8 | d, neg << 29 | (opsel_hi & 3) << 27 | s[2] << 18 | s[1] << 9 | s[0]]
}

#[test]
fn fma_mix_takes_f16_halves_and_f32_sources_and_rounds_once() {
    // v1 = f16 pair (lo -1.5, hi 2.0), v2 = 3.0, v3 = 0.25, v10 = 65520.0, v11 = 65519.0.
    let p = [
        vop3p("v_fma_mixlo_f16", 4, [V + 1, V + 2, V + 3], 0b001, 0b001, 0b100, 0), // 2 * 3 - 0.25
        vop3p("v_fma_mixhi_f16", 5, [V + 1, V + 2, V + 3], 0b000, 0b001, 0, 0b001), // |-1.5| * 3 + 0.25
        vop3p("v_fma_mixlo_f16", 12, [V + 10, 242, 128], 0, 0, 0, 0), // rounds to infinity
        vop3p("v_fma_mixlo_f16", 13, [V + 11, 242, 128], 0, 0, 0, 0), // rounds to 65504
        vop3p("v_fma_mix_f32", 14, [V + 1, V + 1, V + 2], 0b011, 0b011, 0, 0), // 2 * 2 + 3
        [sopp("s_endpgm", 0), sopp("s_nop", 0)],
    ]
    .concat();
    let mut w = Wave::new(64);
    w.v[1][0] = 0x4000_be00;
    (w.v[2][0], w.v[3][0], w.v[10][0], w.v[11][0]) = (3f32.to_bits(), 0.25f32.to_bits(), 65520f32.to_bits(), 65519f32.to_bits());
    (w.v[4][0], w.v[5][0], w.v[12][0], w.v[13][0]) = (0xabcd_0000, 0x0000_1234, 0, 0);
    let d = exec_prog(&p, w);
    assert_eq!(d.wave.v[4][0], 0xabcd_45c0);
    assert_eq!(d.wave.v[5][0], 0x44c0_1234);
    assert_eq!(d.wave.v[12][0], 0x7c00);
    assert_eq!(d.wave.v[13][0], 0x7bff);
    assert_eq!(d.wave.v[14][0], 7f32.to_bits());
}

#[test]
fn fma_mix_reads_float_inline_constants_as_halves() {
    // v4.lo = 1/(2*PI) as a half (0x3118) * 2.0 + 0: the half constant, not the single one.
    let p = [vop3p("v_fma_mixlo_f16", 4, [248, 244, 128], 0, 0b001, 0, 0), [sopp("s_endpgm", 0), sopp("s_nop", 0)]].concat();
    let d = exec_prog(&p, Wave::new(64));
    assert_eq!(d.wave.v[4][0], 0x3518);
}
