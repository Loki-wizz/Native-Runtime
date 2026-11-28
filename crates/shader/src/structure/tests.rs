//! Small programs assembled by hand from the RDNA 2 microcode formats (no game code).

use super::check::check;
use super::tree::{Node, Test};
use crate::isa::{decode, Inst, S_CODE_END};

fn code(words: &[u32]) -> Vec<Inst> {
    let b: Vec<u8> = words.iter().chain([S_CODE_END, S_CODE_END].iter()).flat_map(|w| w.to_le_bytes()).collect();
    decode(&b).unwrap()
}

fn tests(nodes: &[Node], out: &mut Vec<Test>) {
    for n in nodes {
        match n {
            Node::If { test, then, els } => {
                out.push(*test);
                tests(then, out);
                tests(els, out);
            }
            Node::Block(b) | Node::Loop(b) => tests(b, out),
            _ => {}
        }
    }
}

fn has_loop(nodes: &[Node]) -> bool {
    nodes.iter().any(|n| match n {
        Node::Loop(_) => true,
        Node::Block(b) => has_loop(b),
        Node::If { then, els, .. } => has_loop(then) || has_loop(els),
        _ => false,
    })
}

const V_CMP_GT_F32_VCC_V0_V1: u32 = 0x7c08_0300;
const V_MOV_V2_1: u32 = 0x7e04_0281;
const V_MOV_V2_2: u32 = 0x7e04_0282;
const S_ENDPGM: u32 = 0xbf81_0000;

/// if (v0 > v1) v2 = 1; else v2 = 2; through save, else-flip and restore of exec.
#[test]
fn an_exec_if_else_becomes_a_lane_if() {
    let c = code(&[
        V_CMP_GT_F32_VCC_V0_V1,
        0xbe80_246a, // s_and_saveexec_b64 s[0:1], vcc
        0xbf88_0001, // s_cbranch_execz else
        V_MOV_V2_1,
        0x8afe_7e00, // else: s_andn2_b64 exec, s[0:1], exec
        0xbf88_0001, // s_cbranch_execz end
        V_MOV_V2_2,
        0xbefe_0400, // end: s_mov_b64 exec, s[0:1]
        S_ENDPGM,
    ]);
    let (t, n) = check(&c, true, 8).unwrap();
    let t = t.body;
    assert!(n > 0);
    let mut ts = Vec::new();
    tests(&t, &mut ts);
    assert!(!ts.is_empty() && ts.iter().all(|t| matches!(t, Test::Lane(_))), "{t:#?}");
}

/// do { v0++ } while (v0 < v1), each lane leaving on its own.
#[test]
fn an_exec_loop_becomes_a_loop_with_lane_breaks() {
    let c = code(&[
        0xbe82_047e, // s_mov_b64 s[2:3], exec
        0x4a00_0081, // loop: v_add_nc_u32 v0, 1, v0
        0x7d82_0300, // v_cmp_lt_u32 vcc, v0, v1
        0x87fe_6a7e, // s_and_b64 exec, exec, vcc
        0xbf89_fffc, // s_cbranch_execnz loop
        0xbefe_0402, // s_mov_b64 exec, s[2:3]
        S_ENDPGM,
    ]);
    let t = check(&c, true, 8).unwrap().0.body;
    assert!(has_loop(&t), "{t:#?}");
    let mut ts = Vec::new();
    tests(&t, &mut ts);
    assert!(ts.iter().all(|t| matches!(t, Test::Lane(_))), "{t:#?}");
}

/// A skip when no lane's vcc is set leaves exec alone: lanes with vcc 0 still run the code
/// when another lane's is 1, so only the wave can answer.
#[test]
fn a_vccz_skip_needs_the_wave() {
    let c = code(&[
        V_CMP_GT_F32_VCC_V0_V1,
        0xbf86_0001, // s_cbranch_vccz end
        V_MOV_V2_1,
        S_ENDPGM, // end
    ]);
    let t = check(&c, true, 8).unwrap().0.body;
    let mut ts = Vec::new();
    tests(&t, &mut ts);
    assert!(matches!(ts[..], [Test::Wave(_)]), "{t:#?}");
}

/// Two uniform branches into the middle of each other's loop: refused by name.
#[test]
fn irreducible_flow_is_refused() {
    let c = code(&[
        0xbf06_0100, // s_cmp_eq_u32 s0, s1
        0xbf85_0004, // s_cbranch_scc1 b
        V_MOV_V2_1,  // a:
        0xbf06_0302, // s_cmp_eq_u32 s2, s3
        0xbf85_0001, // s_cbranch_scc1 b
        S_ENDPGM,
        V_MOV_V2_2,  // b:
        0xbf06_0504, // s_cmp_eq_u32 s4, s5
        0xbf85_fff9, // s_cbranch_scc1 a
        S_ENDPGM,
    ]);
    let e = check(&c, true, 4).unwrap_err();
    assert!(e.contains("irreducible"), "{e}");
}

/// The loop as a region: its exit, the thread active at both ends, and the registers.
#[test]
fn a_loop_region_has_one_exit_and_its_registers() {
    let c = code(&[
        0xbe82_047e, // s_mov_b64 s[2:3], exec
        0x4a00_0081, // 0x4 loop: v_add_nc_u32 v0, 1, v0
        0x7d82_0300, // v_cmp_lt_u32 vcc, v0, v1
        0x87fe_6a7e, // s_and_b64 exec, exec, vcc
        0xbf89_fffc, // s_cbranch_execnz loop
        0xbefe_0402, // 0x14: s_mov_b64 exec, s[2:3]
        0x7e04_0300, // v_mov_b32 v2, v0
        S_ENDPGM,
    ]);
    let st = check(&c, true, 8).unwrap().0;
    // The save, the loop and the restore: the thread is active on both sides.
    let r = super::region::region(&st, &c, 0x0, 0x14).unwrap();
    assert_eq!(r.exit_off, 0x18);
    assert!(r.live_in.contains(&(256 + 1)) && r.live_in.contains(&256), "{r:?}");
    assert_eq!(r.live_out, vec![256], "v0 is read after: {r:?}");
    // The loop with the save as its set-up: the save's s[2:3] is the region's, read after.
    let r = super::region::region_with(&st, &c, 0x4, 0x14, &[0x0]).unwrap();
    assert_eq!(r.exit_off, 0x18);
    assert!(r.live_in.contains(&256) && !r.live_in.contains(&2), "{r:?}");
    // The loop alone ends with only the lanes still looping on: refused.
    assert!(super::region::region(&st, &c, 0x4, 0x10).is_err());
}

/// A quad read (a quad_perm move) inside a per-pixel if sees quads cut by the if: the check
/// names it in `quad_split`; the same read before the if, with every pixel there, is not named.
#[test]
fn a_quad_read_under_a_lane_if_is_named_split_and_one_outside_is_not() {
    const V_MOV_V2_V0_QUAD_REVERSE: [u32; 2] = [0x7e04_02fa, 0xff00_1b00]; // v_mov_b32 v2, v0 quad_perm:[3,2,1,0]
    let c = code(&[
        V_MOV_V2_V0_QUAD_REVERSE[0],
        V_MOV_V2_V0_QUAD_REVERSE[1],
        V_CMP_GT_F32_VCC_V0_V1,
        0xbe80_246a, // s_and_saveexec_b64 s[0:1], vcc
        0xbf88_0002, // s_cbranch_execz end
        V_MOV_V2_V0_QUAD_REVERSE[0],
        V_MOV_V2_V0_QUAD_REVERSE[1],
        0xbefe_0400, // end: s_mov_b64 exec, s[0:1]
        S_ENDPGM,
    ]);
    assert!(super::check::quad_read(&c[0]) && super::check::quad_read(&c[4]));
    let (t, n) = check(&c, true, 8).unwrap();
    assert!(n > 0);
    assert_eq!(t.quad_split.iter().copied().collect::<Vec<_>>(), vec![4], "{:#?}", t.body);
}
