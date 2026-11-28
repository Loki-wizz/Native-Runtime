//! The NGG stage's skeleton as a Direct3D 12 mesh shader (lane B). The lifter (lane D) walks the
//! program and calls in at each GS-alloc message and each export with HLSL expressions already
//! evaluated; this module keeps what the thread exported and writes the mesh outputs once, in an
//! epilogue every thread of the group reaches.
//!
//! Why an epilogue: a mesh shader's SetMeshOutputCounts and its output writes are made in
//! group-uniform control flow, while on the console only the wave that sends the GS-alloc
//! message names the counts, and each export runs under its own lane condition. So:
//! - `alloc`: the sending wave stores M0 in group-shared memory (every lane the same value);
//! - `export`: the thread keeps its position, parameters and primitive word in locals;
//! - `epilogue`: barrier, SetMeshOutputCounts(M0[9:0], M0[22:12]) (guide 12.5.1), then each thread
//!   writes its own vertex and primitive.
//!
//! Inferred, to be checked against lane F's reference executor (marked where used):
//! - a thread's vertex and primitive are output vertex and primitive number SV_GroupIndex;
//! - the primitive word is three 9-bit vertex indices at bits 0, 10 and 20 (edge flags in 9, 19,
//!   29 are not used by triangles), and bit 31 culls the primitive (SV_CullPrimitive).
//!
//! The lifter must end the body by falling through to the epilogue (an early s_endpgm cannot
//! return), so the barrier and SetMeshOutputCounts are reached by the whole group.

use std::collections::BTreeSet;
use std::fmt::Write;

pub struct State {
    pub threads: u32,
    pub max_vertices: u32,
    pub max_primitives: u32,
    pos: bool,
    params: BTreeSet<u32>,
    prim: bool,
    allocs: u32,
}

impl State {
    /// From the container's PSV0: group size, output limits, topology (2 = triangles).
    pub fn new(threads: u32, max_vertices: u32, max_primitives: u32, topology: u32) -> Result<State, String> {
        if topology != 2 {
            return Err(format!("mesh output topology {topology} (only triangles written)"));
        }
        if threads == 0 || threads > 128 || max_vertices > 256 || max_primitives > 256 {
            return Err(format!("mesh shader limits: {threads} threads, {max_vertices} vertices, {max_primitives} primitives (Direct3D 12: 128, 256, 256)"));
        }
        Ok(State { threads, max_vertices, max_primitives, pos: false, params: BTreeSet::new(), prim: false, allocs: 0 })
    }
}

/// A mesh program's PSV0 (public DXIL container format, PSVRuntimeInfo0..1): after the u32 info
/// size, the mesh info holds MaxOutputVertices (u16 at +12) and MaxOutputPrimitives (u16 at
/// +14); info version 1 holds MeshOutputTopology (u8 at +27). Returns [vertices, primitives,
/// topology] when the info is the mesh stage's (ShaderStage u8 at +24 is 13).
pub fn psv_mesh(d: &[u8]) -> Option<[u32; 3]> {
    let info = u32::from_le_bytes(d.get(0..4)?.try_into().ok()?) as usize;
    let i = d.get(4..4 + info.max(28))?;
    (info >= 28 && i[24] == 13).then(|| [u16::from_le_bytes([i[12], i[13]]) as u32, u16::from_le_bytes([i[14], i[15]]) as u32, i[27] as u32])
}

/// s_sendmsg GS alloc req: `m0` is the HLSL expression of M0 (uint).
pub fn alloc(st: &mut State, m0: &str) -> Result<String, String> {
    st.allocs += 1;
    Ok(format!("    ngg_m0 = {m0}; // GS alloc req: M0[9:0] vertices, M0[22:12] primitives (guide 12.5.1)\n"))
}

/// An export: `srcs` are the HLSL expressions (uint) of VSRC0..3.
pub fn export(st: &mut State, target: u32, en: u32, compr: bool, _done: bool, srcs: [String; 4]) -> Result<String, String> {
    if compr {
        return Err(format!("compressed export to target {target} in a mesh program"));
    }
    let v4 = || {
        let c: Vec<String> = (0..4).map(|k| if en >> k & 1 == 1 { format!("asfloat({})", srcs[k]) } else { "0.0f".into() }).collect();
        format!("float4({})", c.join(", "))
    };
    let mut out = String::new();
    match target {
        12 => {
            st.pos = true;
            writeln!(out, "    ngg_v.pos = {}; ngg_vert = true;", v4()).unwrap();
        }
        13..=16 => return Err(format!("position export {target} (clip or cull distances, point size)")),
        20 => {
            if en & 1 == 0 {
                return Err(format!("primitive export with enable {en:#x}"));
            }
            st.prim = true;
            writeln!(out, "    ngg_prim = {}; ngg_tri = true;", srcs[0]).unwrap();
        }
        32..=63 => {
            let n = target - 32;
            st.params.insert(n);
            let v = v4();
            writeln!(out, "    ngg_v.p{n} = {v}; ngg_v.pf{n} = ngg_v.p{n}; ngg_vert = true;").unwrap();
        }
        _ => return Err(format!("export target {target} in a mesh program")),
    }
    Ok(out)
}

/// Declarations before the entry: the output structs and the group-shared counts.
pub fn header(st: &State) -> String {
    let mut h = String::from("struct NggVertex {\n    float4 pos : SV_Position;\n");
    // The same order as a vertex program's outputs (lane D): ATTR N and ATTRFLAT N for every N up
    // to the highest exported, so pixel programs link the same way.
    if let Some(&last) = st.params.last() {
        for n in 0..=last {
            writeln!(h, "    float4 p{n} : ATTR{n};\n    nointerpolation float4 pf{n} : ATTRFLAT{n};").unwrap();
        }
    }
    h += "};\nstruct NggPrimitive {\n    bool cull : SV_CullPrimitive;\n};\ngroupshared uint ngg_m0;\n";
    h += "[outputtopology(\"triangle\")]\n";
    h
}

/// The entry's parameters for the mesh outputs (after lane D's thread-id inputs).
pub fn params(st: &State) -> String {
    format!(
        "out vertices NggVertex ngg_verts[{}], out indices uint3 ngg_tris[{}], out primitives NggPrimitive ngg_prims[{}]",
        st.max_vertices, st.max_primitives, st.max_primitives
    )
}

/// The first lines of the entry's body, in uniform flow: zero counts unless a wave sends some.
pub fn prologue(_st: &State, gi: &str) -> String {
    format!(
        "    if ({gi} == 0u) ngg_m0 = 0u;\n    GroupMemoryBarrierWithGroupSync();\n    NggVertex ngg_v = (NggVertex)0;\n    uint ngg_prim = 0u;\n    bool ngg_vert = false, ngg_tri = false;\n"
    )
}

/// The last lines of the entry's body, reached by the whole group; `gi` is SV_GroupIndex.
pub fn epilogue(st: &State, gi: &str) -> Result<String, String> {
    if st.allocs == 0 {
        return Err("a mesh program with no GS alloc request".into());
    }
    if !st.pos {
        return Err("a mesh program with no position export".into());
    }
    let mut e = String::new();
    writeln!(e, "    GroupMemoryBarrierWithGroupSync();").unwrap();
    writeln!(e, "    uint ngg_nv = min(ngg_m0 & 0x3ffu, {}u), ngg_np = min((ngg_m0 >> 12) & 0x7ffu, {}u);", st.max_vertices, st.max_primitives).unwrap();
    writeln!(e, "    SetMeshOutputCounts(ngg_nv, ngg_np);").unwrap();
    // Inferred: the thread's vertex and primitive numbers are its index in the group.
    writeln!(e, "    if (ngg_vert && {gi} < ngg_nv) ngg_verts[{gi}] = ngg_v;").unwrap();
    if st.prim {
        writeln!(e, "    if (ngg_tri && {gi} < ngg_np) {{").unwrap();
        // Inferred: three 9-bit indices at bits 0, 10, 20; bit 31 culls.
        writeln!(e, "        ngg_tris[{gi}] = uint3(ngg_prim & 0x3ffu, (ngg_prim >> 10) & 0x3ffu, (ngg_prim >> 20) & 0x3ffu);").unwrap();
        writeln!(e, "        ngg_prims[{gi}].cull = (ngg_prim >> 31) != 0u;").unwrap();
        writeln!(e, "    }}").unwrap();
    }
    Ok(e)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The pieces put together as the lifter would, for a toy program: thread 0 sends the counts
    /// (3 vertices, 2 primitives); threads 0..2 export a position and a parameter; threads 0..1
    /// export a primitive, thread 1's culled. DXC compiles and validates it as a mesh shader.
    #[test]
    fn the_skeleton_makes_a_valid_mesh_shader() {
        let mut st = State::new(128, 128, 128, 2).unwrap();
        let mut body = String::new();
        body += "    if (gi < 64u) {\n";
        body += &alloc(&mut st, "(3u | (2u << 12))").unwrap();
        body += "    }\n    if (gi < 3u) {\n";
        body += &export(&mut st, 12, 0xf, false, true, ["asuint(float(gi))".into(), "0u".into(), "0u".into(), "asuint(1.0f)".into()]).unwrap();
        body += &export(&mut st, 33, 0x1, false, false, ["gi".into(), "0u".into(), "0u".into(), "0u".into()]).unwrap();
        body += "    }\n    if (gi < 2u) {\n";
        body += &export(&mut st, 20, 0x1, false, true, ["(0u | (1u << 10) | (2u << 20) | (gi == 1u ? 0x80000000u : 0u))".into(), "0u".into(), "0u".into(), "0u".into()]).unwrap();
        body += "    }\n";
        assert!(export(&mut st, 14, 0xf, false, false, Default::default()).is_err(), "clip distances refused by name");
        let hlsl = format!(
            "{}[numthreads(128, 1, 1)]\nvoid main(uint gi : SV_GroupIndex, {}) {{\n{}{}{}}}\n",
            header(&st),
            params(&st),
            prologue(&st, "gi"),
            body,
            epilogue(&st, "gi").unwrap()
        );
        let dxc = crate::dxc::Dxc::new().expect("DXC (VICTORY_DXC)");
        if let Err(e) = dxc.compile(&hlsl, "ms_6_6", &[]) {
            panic!("{e}\n{hlsl}");
        }
        assert!(hlsl.contains("ATTR1") && hlsl.contains("ATTRFLAT0"), "parameters up to the highest, as a vertex program's");
    }
}

#[cfg(test)]
mod psv_tests {
    /// PSV0 runtime info as the public container format lays it out for a mesh program.
    #[test]
    fn mesh_limits_from_psv0() {
        let mut d = vec![0u8; 4 + 52];
        d[0..4].copy_from_slice(&52u32.to_le_bytes());
        d[4 + 12..4 + 14].copy_from_slice(&64u16.to_le_bytes());
        d[4 + 14..4 + 16].copy_from_slice(&126u16.to_le_bytes());
        d[4 + 24] = 13;
        d[4 + 27] = 2;
        assert_eq!(super::psv_mesh(&d), Some([64, 126, 2]));
        d[4 + 24] = 5; // compute
        assert_eq!(super::psv_mesh(&d), None);
    }
}
