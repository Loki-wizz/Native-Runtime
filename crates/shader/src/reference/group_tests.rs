//! The group runner against the guide's meanings, on hand-made programs. Every encoding is
//! checked against the decoder's name first, so a wrong field fails here, not in a result.
//! Encodings (guide chapter 13): VOP2 [30:25] op, [24:17] vdst, [16:9] vsrc1, [8:0] src0; SOP1
//! 0xbe80_0000 | sdst << 16 | op << 8 | ssrc0; SOPP 0xbf80_0000 | op << 16 | simm16; DS word 0
//! 0b110110 << 26 | op << 18 | offset1 << 8 | offset0, word 1 addr | data0 << 8 | data1 << 16 |
//! vdst << 24; MUBUF word 0 0b111000 << 26 | op << 18 | glc << 14 | offen << 12 | offset, word 1
//! vaddr | vdata << 8 | (srsrc / 4) << 16 | soffset << 24; GLOBAL word 0 0b110111 << 26 | op << 18
//! | glc << 16 | 2 << 14 | offset, word 1 addr | data << 8 | saddr << 16 | vdst << 24.

use super::*;
use crate::isa::decode;

const END: u32 = 0xbf81_0000;
const BARRIER: u32 = 0xbf8a_0000;

fn vop2(op: u32, vdst: u32, vsrc1: u32, src0: u32) -> u32 {
    op << 25 | vdst << 17 | vsrc1 << 9 | src0
}
fn ds(op: u32, off: u32, addr: u32, data0: u32, data1: u32, vdst: u32) -> [u32; 2] {
    [0b110110 << 26 | op << 18 | off, addr | data0 << 8 | data1 << 16 | vdst << 24]
}

/// Decodes `words`, checking each instruction's name in order.
fn program(words: &[u32], names: &[&str]) -> Vec<Inst> {
    let mut w = words.to_vec();
    w.push(0xbf9f_0000);
    let code = decode(&w.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
    let got: Vec<&str> = code.iter().map(|i| i.name().unwrap()).collect();
    assert_eq!(got, names, "the encodings name what the test means");
    code
}

/// 64 threads in two wave32 waves: each writes its id to LDS at 4 x id, all meet at the
/// barrier, each reads the dword of thread 63 - id (the other wave's half for every lane).
#[test]
fn a_barrier_lets_each_wave_read_the_others_lds() {
    let w = [
        vop2(26, 1, 256, 130),        // v_lshlrev_b32 v1, 2, v0
        vop2(38, 3, 257, 255), 252,   // v_sub_nc_u32 v3, 252, v1 (literal)
    ];
    let mut words = w.to_vec();
    words.extend(ds(13, 0, 1, 0, 0, 0)); // ds_write_b32 v1, v0
    words.push(BARRIER);
    words.extend(ds(54, 0, 3, 0, 0, 2)); // ds_read_b32 v2, v3
    words.push(END);
    let code = program(&words, &["v_lshlrev_b32", "v_sub_nc_u32", "ds_write_b32", "s_barrier", "ds_read_b32", "s_endpgm"]);
    let waves = compute_waves(0, 32, [64, 1, 1], [0; 3], &[]).unwrap();
    let mut waves = waves;
    for w in &mut waves {
        w.s[M0 as usize] = u32::MAX;
    }
    let g = run_group(&code, waves, 256, Memory::default(), 1000).unwrap();
    assert_eq!(g.barriers, 1);
    for (k, d) in g.waves.iter().enumerate() {
        for lane in 0..32 {
            assert_eq!(d.wave.v[2][lane], 63 - (k * 32 + lane) as u32, "wave {k} lane {lane}");
        }
    }
    // Without the barrier wave 0 would read zeros where wave 1 had not yet written.
    let mut no_barrier = words.clone();
    no_barrier.retain(|&x| x != BARRIER);
    let code = program(&no_barrier, &["v_lshlrev_b32", "v_sub_nc_u32", "ds_write_b32", "ds_read_b32", "s_endpgm"]);
    let mut waves = compute_waves(0, 32, [64, 1, 1], [0; 3], &[]).unwrap();
    for w in &mut waves {
        w.s[M0 as usize] = u32::MAX;
    }
    let g = run_group(&code, waves, 256, Memory::default(), 1000).unwrap();
    assert_eq!(g.waves[0].wave.v[2][0], 0, "wave 0 ran ahead of wave 1's writes");
}

/// LDS atomics return the old value in lane order; an address past the allocation reads 0 and
/// drops its write; M0 limits as the allocation does (3.6.1).
#[test]
fn lds_atomics_and_the_range_limit() {
    let mut words = vec![vop2(26, 1, 256, 130)]; // v_lshlrev_b32 v1, 2, v0
    words.extend(ds(32, 0, 5, 6, 0, 2)); // ds_add_rtn_u32 v2, v5, v6 (v5 = 0: one address)
    words.extend(ds(13, 64, 1, 0, 0, 0)); // ds_write_b32 v1, v0 offset:64
    words.extend(ds(54, 64, 1, 0, 0, 3)); // ds_read_b32 v3, v1 offset:64
    words.push(END);
    let code = program(&words, &["v_lshlrev_b32", "ds_add_rtn_u32", "ds_write_b32", "ds_read_b32", "s_endpgm"]);
    let mut w = compute_waves(0, 32, [32, 1, 1], [0; 3], &[]).unwrap().remove(0);
    w.s[M0 as usize] = u32::MAX;
    for lane in 0..32 {
        w.v[6][lane] = 1;
    }
    // 128 bytes of LDS: lanes 0-15 write at 64 + 4 x lane inside it, lanes 16-31 past it.
    let g = run_group(&code, vec![w], 128, Memory::default(), 100).unwrap();
    let d = &g.waves[0].wave;
    for lane in 0..32 {
        assert_eq!(d.v[2][lane], lane as u32, "the old value, lanes in order");
        assert_eq!(d.v[3][lane], if lane < 16 { lane as u32 } else { 0 }, "lane {lane}");
    }
    assert_eq!(u32::from_le_bytes(g.lds[0..4].try_into().unwrap()), 32);
}

/// A buffer store through a V# in s0..s3 and a global atomic with GLC land in memory, the
/// atomic returning the old values in lane order.
#[test]
fn buffer_stores_and_global_atomics_write_memory() {
    let base = 0x10_0000u64;
    // buffer_store_dword v0, v1, s[0:3], 0 offen ; global_atomic_add v2, v[3:4], v5, off glc
    let words = [
        0b111000 << 26 | 28 << 18 | 1 << 12, 1 | 0 << 8 | 0 << 16 | 128 << 24,
        0b110111 << 26 | 50 << 18 | 1 << 16 | 2 << 14, 3 | 5 << 8 | 0x7f << 16 | 2 << 24,
        END,
    ];
    let code = program(&words, &["buffer_store_dword", "global_atomic_add", "s_endpgm"]);
    // Raw V#: base, stride 0, num_records 4096, dst_sel XYZW, format 32_FLOAT, OOB_SELECT 3.
    let vs = [base as u32, (base >> 32) as u32, 4096, 4 | 5 << 3 | 6 << 6 | 7 << 9 | 22 << 12 | 3 << 28];
    let mut w = compute_waves(4 << 1, 32, [32, 1, 1], [0; 3], &vs).unwrap().remove(0);
    let counter = 0x20_0000u64;
    for lane in 0..32 {
        w.v[0][lane] = 1000 + lane as u32;
        w.v[1][lane] = 4 * lane as u32;
        w.v[3][lane] = counter as u32;
        w.v[4][lane] = (counter >> 32) as u32;
        w.v[5][lane] = 1;
    }
    let mut mem = Memory::default();
    mem.map(base, vec![0; 4096]);
    mem.map(counter, vec![0; 4]);
    let g = run_group(&code, vec![w], 0, mem, 100).unwrap();
    for lane in 0..32u64 {
        assert_eq!(g.mem.dword(base + 4 * lane).unwrap(), 1000 + lane as u32);
    }
    assert_eq!(g.mem.dword(counter).unwrap(), 32, "every lane added 1");
    assert!((0..32).all(|l| g.waves[0].wave.v[2][l] == l as u32), "the old values, lanes in order");
}

/// The launch state: user registers, then the group ids and the thread-group word that RSRC2
/// enables; thread ids split over X, Y, Z; the last wave's exec holds only its threads.
#[test]
fn the_compute_launch_state() {
    // USER_SGPR 2, TGID_X, TGID_Z, TG_SIZE, TIDIG_COMP_CNT 2.
    let rsrc2 = 2 << 1 | 1 << 7 | 1 << 9 | 1 << 10 | 2 << 11;
    let ws = compute_waves(rsrc2, 32, [8, 4, 3], [5, 6, 7], &[11, 22]).unwrap();
    assert_eq!(ws.len(), 3, "96 threads in 32-lane waves");
    let w1 = &ws[1];
    assert_eq!(&w1.s[..5], &[11, 22, 5, 7, 1 << 20 | 3]);
    assert_eq!(ws[0].s[4] >> 31, 1, "first wave");
    // Thread 32 + 9 = 41: x 1, y 1, z 1.
    assert_eq!((w1.v[0][9], w1.v[1][9], w1.v[2][9]), (1, 1, 1));
    let ws = compute_waves(0, 64, [100, 1, 1], [0; 3], &[]).unwrap();
    assert_eq!(ws[1].exec(), (1u64 << 36) - 1, "threads 64..99");
    assert!(compute_waves(1 << 1, 32, [32, 1, 1], [0; 3], &[1, 2]).is_err(), "more user registers than the program takes");
}

/// GS alloc (message 9): M0[9:0] vertices and M0[22:12] primitives are captured per wave.
#[test]
fn gs_alloc_is_captured() {
    // s_mov_b32 m0, 0x5003 (literal) ; s_sendmsg 9 ; s_endpgm
    let words = [0xbe80_0000 | 124 << 16 | 3 << 8 | 255, 5 << 12 | 3, 0xbf80_0000 | 16 << 16 | 9, END];
    let code = program(&words, &["s_mov_b32", "s_sendmsg", "s_endpgm"]);
    let g = run_group(&code, vec![Wave::new(32)], 0, Memory::default(), 10).unwrap();
    assert_eq!(g.gs_alloc, [(0, 3, 5)]);
}

/// A D16 store-format into a 32-bit float format: two halves per VGPR, LSBs first, each
/// widened to its float (8.1.4).
#[test]
fn a_d16_store_format_widens_its_halves() {
    let base = 0x10_0000u64;
    // buffer_store_format_d16_xy v1, v0, s[0:3], 0 offen
    let words = [0b111000 << 26 | 133 << 18 | 1 << 12, 0 | 1 << 8 | 0 << 16 | 128 << 24, END];
    let code = program(&words, &["buffer_store_format_d16_xy", "s_endpgm"]);
    // Format 64 (32_32_FLOAT).
    let vs = [base as u32, (base >> 32) as u32, 4096, 4 | 5 << 3 | 6 << 6 | 7 << 9 | 64 << 12 | 3 << 28];
    let mut w = compute_waves(4 << 1, 32, [32, 1, 1], [0; 3], &vs).unwrap().remove(0);
    for lane in 0..32 {
        w.v[0][lane] = 8 * lane as u32;
        w.v[1][lane] = 0x3c00 | 0xc000 << 16; // 1.0, -2.0
    }
    let mut mem = Memory::default();
    mem.map(base, vec![0; 4096]);
    let g = run_group(&code, vec![w], 0, mem, 10).unwrap();
    for lane in 0..32u64 {
        assert_eq!(f32::from_bits(g.mem.dword(base + 8 * lane).unwrap()), 1.0);
        assert_eq!(f32::from_bits(g.mem.dword(base + 8 * lane + 4).unwrap()), -2.0);
    }
}

/// A store-format into a one-component format (22, 32_FLOAT) writes X only (table 31, 8.1.4):
/// buffer_store_format_xyzw at stride 4 leaves the next element alone.
#[test]
fn a_store_format_writes_only_the_formats_components() {
    let base = 0x10_0000u64;
    // buffer_store_format_xyzw v[1:4], v0, s[0:3], 0 offen
    let words = [0b111000 << 26 | 7 << 18 | 1 << 12, 0 | 1 << 8 | 0 << 16 | 128 << 24, END];
    let code = program(&words, &["buffer_store_format_xyzw", "s_endpgm"]);
    let vs = [base as u32, (base >> 32) as u32, 4096, 4 | 5 << 3 | 6 << 6 | 7 << 9 | 22 << 12 | 3 << 28];
    let mut w = compute_waves(4 << 1, 32, [32, 1, 1], [0; 3], &vs).unwrap().remove(0);
    w.set_mask(EXEC, 1);
    (w.v[0][0], w.v[1][0], w.v[2][0], w.v[3][0], w.v[4][0]) = (0, 1, 2, 3, 4);
    let mut mem = Memory::default();
    mem.map(base, vec![0; 4096]);
    let g = run_group(&code, vec![w], 0, mem, 10).unwrap();
    assert_eq!((g.mem.dword(base).unwrap(), g.mem.dword(base + 4).unwrap()), (1, 0));
}

/// image_store, 3D with D16 data into a 16_16 float surface: each half copied to its texel's
/// component at z * height * width + y * width + x; a store past the last slice is dropped.
#[test]
fn a_d16_store_into_a_3d_surface_and_one_past_it() {
    // image_store v[4], v[0:2], s[0:7] dmask:0x3 dim:3D d16 (256-bit T#: R128 0)
    let words = [0xf000_0000 | 8 << 18 | 0x3 << 8 | 2 << 3, 1 << 31 | 0 << 16 | 4 << 8 | 0, END];
    let code = program(&words, &["image_store", "s_endpgm"]);
    let base = 0x8000u64;
    // T#: format 29 (16_16_FLOAT), 2 x 2 x 2, dst_sel RGBA, linear, type 10 (3D), DEPTH - 1 = 1.
    let t = [(base >> 8) as u32, 29 << 20 | 1 << 30, 1 << 14 | 1 << 31, 4 | 5 << 3 | 6 << 6 | 7 << 9 | 10 << 28, 1, 0, 0, 0];
    let mut w = Wave::new(32);
    w.s[..8].copy_from_slice(&t);
    for (lane, (x, y, z, d)) in [(1, 1, 1, 0x4000_3c00u32), (0, 0, 2, 0x1234_5678), (0, 0, 0, 0xc000_3800)].into_iter().enumerate() {
        (w.v[0][lane], w.v[1][lane], w.v[2][lane], w.v[4][lane]) = (x, y, z, d);
    }
    w.set_mask(EXEC, 0b111);
    let mut mem = Memory::default();
    mem.map(base, vec![0; 32]);
    let g = run_group(&code, vec![w], 0, mem, 10).unwrap();
    assert_eq!(g.mem.dword(base + 28).unwrap(), 0x4000_3c00, "texel (1, 1, 1): 1.0, 2.0");
    assert_eq!(g.mem.dword(base).unwrap(), 0xc000_3800, "texel (0, 0, 0): 0.5, -2.0");
    assert!((1..7).all(|k| g.mem.dword(base + 4 * k).unwrap() == 0), "the store at z = 2 was dropped");
}

/// image_store with an NSA address (8.2.2): x in VADDR, y in the VGPR the next dword names.
#[test]
fn an_nsa_image_store_takes_its_addresses_from_the_named_vgprs() {
    // image_store v4, [v0, v7], s[0:3] dmask:0x1 dim:2D r128 (NSA: one extra dword)
    let words = [0xf000_0000 | 8 << 18 | 1 << 15 | 0x1 << 8 | 1 << 3 | 1 << 1, 0 << 16 | 4 << 8 | 0, 7, END];
    let code = program(&words, &["image_store", "s_endpgm"]);
    let base = 0x8000u64;
    // T#: format 20 (32_UINT), 4 x 2, linear, 2D.
    let t = [(base >> 8) as u32, 20 << 20 | 3 << 30, 0 | 1 << 14 | 1 << 31, 4 | 5 << 3 | 6 << 6 | 7 << 9 | 9 << 28];
    let mut w = Wave::new(32);
    w.s[..4].copy_from_slice(&t);
    (w.v[0][0], w.v[7][0], w.v[1][0], w.v[4][0]) = (2, 1, 0, 77);
    w.set_mask(EXEC, 1);
    let mut mem = Memory::default();
    mem.map(base, vec![0; 32]);
    let g = run_group(&code, vec![w], 0, mem, 10).unwrap();
    assert_eq!(g.mem.dword(base + 4 * (4 + 2)).unwrap(), 77, "texel (2, 1), y from v7 not v1");
}

/// The mesh launch: two 64-lane waves of a 128-thread group, s3's TGsize and wave index, user
/// data from the layout's registers, v5 the group's first thread.
#[test]
fn the_mesh_launch_state() {
    let user: Vec<u32> = (0..20).map(|r| 100 + r).collect();
    let ws = mesh_waves(64, 128, 3, &user).unwrap();
    assert_eq!(ws.len(), 2);
    assert_eq!((ws[1].s[3] >> 28, ws[1].s[3] >> 24 & 15, ws[0].s[3] >> 24 & 15), (2, 1, 0));
    assert_eq!((ws[0].s[2], ws[0].s[16], ws[1].v[5][63]), (0, 116, 384));
    assert_eq!(ws[0].exec(), u64::MAX);
}

/// An image store's components outside DMASK are written 0 (8.2.1 table 41).
#[test]
fn an_image_store_writes_zero_to_the_components_dmask_leaves_out() {
    // image_store v4, v[0:1], s[0:3] dmask:0x1 dim:2D r128
    let words = [0xf000_0000 | 8 << 18 | 1 << 15 | 0x1 << 8 | 1 << 3, 0 << 16 | 4 << 8 | 0, END];
    let code = program(&words, &["image_store", "s_endpgm"]);
    let base = 0x8000u64;
    // T#: format 77 (32_32_32_32_FLOAT), 1 x 1.
    let t = [(base >> 8) as u32, 77 << 20, 1 << 31, 4 | 5 << 3 | 6 << 6 | 7 << 9 | 9 << 28];
    let mut w = Wave::new(32);
    w.s[..4].copy_from_slice(&t);
    w.v[4][0] = 0x3f80_0000;
    w.set_mask(EXEC, 1);
    let mut mem = Memory::default();
    mem.map(base, vec![0xee; 16]);
    let g = run_group(&code, vec![w], 0, mem, 10).unwrap();
    assert_eq!((0..4).map(|k| g.mem.dword(base + 4 * k).unwrap()).collect::<Vec<_>>(), [0x3f80_0000, 0, 0, 0]);
}

/// mesh_outputs: counts from the GS alloc, vertices and primitives by group thread (wave 1's
/// lane 0 is thread 64), EN-masked parameters, the index fields and cull bit of the word.
#[test]
fn mesh_outputs_take_counts_from_the_gs_alloc_and_outputs_by_group_thread() {
    let export = |target, en, exec: u64, f: &dyn Fn(usize) -> [u32; 4]| Export { target, en, compr: false, exec, data: (0..64).map(f).collect(), approx: vec![[false; 4]; 64], filtered: vec![[false; 4]; 64] };
    let wave = |exports| Done { wave: Wave::new(64), exports, steps: 0 };
    let w0 = wave(vec![
        export(12, 0xf, u64::MAX, &|l| [l as u32, 1, 2, 3]),
        export(32, 0x3, u64::MAX, &|l| [10 + l as u32, 20, 30, 40]),
        export(20, 0x1, 1, &|_| [1 | 2 << 10 | 3 << 20 | 1 << 31, 0, 0, 0]),
    ]);
    let w1 = wave(vec![export(12, 0xf, 1, &|l| [100 + l as u32, 0, 0, 0]), export(32, 0x3, 1, &|_| [7, 8, 9, 9])]);
    let g = GroupDone { waves: vec![w0, w1], mem: Memory::default(), lds: vec![], gs_alloc: vec![(0, 65, 1)], barriers: 0 };
    let o = mesh_outputs(&g).unwrap();
    assert_eq!((o.verts, o.prims), (65, 1));
    assert_eq!((o.pos[3], o.pos[64]), ([3, 1, 2, 3], [100, 0, 0, 0]));
    assert_eq!((o.params[&0][5], o.params[&0][64]), ([15, 20, 0, 0], [7, 8, 0, 0]));
    assert_eq!(o.tris[0], ([1, 2, 3], true));
    // Vertex 64 without a position: refused.
    let g = GroupDone { waves: vec![wave(vec![export(12, 0xf, u64::MAX, &|_| [0; 4]), export(20, 1, 1, &|_| [0; 4])])], mem: Memory::default(), lds: vec![], gs_alloc: vec![(0, 65, 1)], barriers: 0 };
    assert!(mesh_outputs(&g).unwrap_err().contains("vertex 64"));
}
