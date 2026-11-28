//! The emitter: one walk region as HLSL text that runs a hardware `RayQuery` in its place.
//!
//! Terms (lane D's hook): registers are `uint v{n}` / `uint s{n}` (vcc as s106/s107), the region
//! has one entry and one exit with equal lane activity, and the text writes exactly the
//! registers the region names as outputs. The structure is the HLSL name `WALK_TLAS`, which the
//! hook declares (`DECLS` is the default declaration).

use super::{Hit, Mask, Reg, V};

/// The default declaration of the structure the emitted text traces against.
pub const DECLS: &str = "RaytracingAccelerationStructure WALK_TLAS : register(t0, space9);\n";

/// What the walk holds at entry and what it leaves at exit, by register. Origin, direction,
/// tmin and tmax hold f32 bit patterns.
#[derive(Clone, Debug)]
pub struct Region {
    pub mask: Mask,
    pub hit: Hit,
    pub origin: [Reg; 3],
    pub dir: [Reg; 3],
    /// None: the walk starts at 0.
    pub tmin: Option<Reg>,
    /// The extent: the walk's maximum at entry; at exit, the accepted distance when a hit was
    /// committed, unchanged on a miss.
    pub tmax: Reg,
    /// The D3D12 ray flags the walk tests at run time, when it holds them in a register.
    pub flags: Option<Reg>,
    /// Outputs; each written on every path (0 on a miss), except `tmax`.
    pub hit_out: Option<Reg>,
    pub instance: Option<Reg>,
    pub geometry: Option<Reg>,
    pub primitive: Option<Reg>,
    pub bary: Option<[Reg; 2]>,
    /// The candidate rule of the walks that keep a "far" distance: a non-opaque candidate that
    /// faces the ray is never committed, and the nearest such distance (f32 bits) goes to this
    /// register, unchanged when there is none; a non-opaque candidate facing away is committed.
    /// Like the console's walk, the distance is the nearest among the candidates met before the
    /// committed distance shrank past them (visit order), exact when it is nearer than the hit.
    pub far: Option<Reg>,
}

/// A register's HLSL name under the hook's terms.
pub fn name(r: Reg) -> String {
    if r >= V { format!("v{}", r - V) } else { format!("s{r}") }
}

/// The region's text. `accept`: an HLSL boolean expression, with the query in scope as
/// `walk_q`, deciding whether a non-opaque candidate is committed (the game's accept code);
/// None commits every candidate.
pub fn emit(r: &Region, accept: Option<&str>) -> String {
    let n = |x: Reg| name(x);
    let f3 = |a: &[Reg; 3]| format!("asfloat(uint3({}, {}, {}))", n(a[0]), n(a[1]), n(a[2]));
    let mask = match r.mask {
        Mask::Known(m) => format!("{m}u"),
        Mask::Computed(x) => format!("({} >> 24)", n(x)),
    };
    let mut flags = r.flags.map_or("0u".to_string(), n);
    if r.hit == Hit::First {
        flags = format!("({flags} | RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH)");
    }
    let mut s = String::from("{\n");
    s += &format!("    RayDesc walk_ray;\n    walk_ray.Origin = {};\n    walk_ray.Direction = {};\n", f3(&r.origin), f3(&r.dir));
    s += &format!("    walk_ray.TMin = {};\n    walk_ray.TMax = asfloat({});\n", r.tmin.map_or("0.0".to_string(), |t| format!("asfloat({})", n(t))), n(r.tmax));
    s += &format!("    RayQuery<RAY_FLAG_NONE> walk_q;\n    walk_q.TraceRayInline(WALK_TLAS, {flags}, {mask}, walk_ray);\n");
    let commit = format!("if ({}) walk_q.CommitNonOpaqueTriangleHit();", accept.unwrap_or("true"));
    let step = match r.far {
        Some(f) => format!("if (walk_q.CandidateTriangleFrontFace()) {0} = asuint(min(asfloat({0}), walk_q.CandidateTriangleRayT()));\n        else {commit}", n(f)),
        None => commit,
    };
    s += &format!("    while (walk_q.Proceed()) {{\n        {step}\n    }}\n");
    s += "    bool walk_hit = walk_q.CommittedStatus() == COMMITTED_TRIANGLE_HIT;\n";
    s += &format!("    if (walk_hit) {} = asuint(walk_q.CommittedRayT());\n", n(r.tmax));
    let mut out = |reg: Option<Reg>, v: &str| {
        if let Some(x) = reg {
            s += &format!("    {} = walk_hit ? {v} : 0u;\n", n(x));
        }
    };
    out(r.hit_out, "1u");
    out(r.instance, "walk_q.CommittedInstanceIndex()");
    out(r.geometry, "walk_q.CommittedGeometryIndex()");
    out(r.primitive, "walk_q.CommittedPrimitiveIndex()");
    if let Some([a, b]) = r.bary {
        out(Some(a), "asuint(walk_q.CommittedTriangleBarycentrics().x)");
        out(Some(b), "asuint(walk_q.CommittedTriangleBarycentrics().y)");
    }
    s + "}\n"
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_follow_the_hook_and_first_hit_ends_the_search() {
        assert_eq!((name(V + 12), name(3), name(106)), ("v12".into(), "s3".into(), "s106".into()));
        let r = Region {
            mask: Mask::Computed(3),
            hit: Hit::First,
            origin: [V, V + 1, V + 2],
            dir: [V + 3, V + 4, V + 5],
            tmin: None,
            tmax: V + 6,
            flags: Some(5),
            hit_out: Some(V + 7),
            instance: None,
            geometry: None,
            primitive: None,
            bary: None,
            far: None,
        };
        let t = emit(&r, None);
        assert!(t.contains("TraceRayInline(WALK_TLAS, (s5 | RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH), (s3 >> 24), walk_ray)"), "{t}");
        assert!(t.contains("v7 = walk_hit ? 1u : 0u;") && !t.contains("v8"), "{t}");
        let t = emit(&Region { far: Some(V + 8), ..r }, None);
        assert!(t.contains("if (walk_q.CandidateTriangleFrontFace()) v8 = asuint(min(asfloat(v8), walk_q.CandidateTriangleRayT()));\n        else if (true) walk_q.CommitNonOpaqueTriangleHit();"), "{t}");
    }
}
