//! The processor ray answer for walk regions (lane F). A walk region is never executed as
//! console code: at its entry the reference hands each active lane's ray to `Scene::trace` and
//! writes the region's outputs, then continues after the region (plan 8: the converted walk is
//! graded against a processor ray reference over the same scene, not against console nodes).
//!
//! The scene is abstract: instances of triangle meshes with a D3D12 instance description's
//! fields (transform, id, mask, flags). Ray flags and the instance mask follow D3D12's inline
//! ray query, which is what the emitted region calls.

/// D3D12 ray flags the trace honours; others are refused by the caller.
pub const ACCEPT_FIRST_HIT: u32 = 0x4;
pub const CULL_BACK: u32 = 0x10;
pub const CULL_FRONT: u32 = 0x20;

#[derive(Clone, Debug)]
pub struct Instance {
    /// Object to world, row-major 3x4 (D3D12_RAYTRACING_INSTANCE_DESC::Transform).
    pub transform: [f32; 12],
    pub id: u32,
    pub mask: u8,
    /// D3D12 instance flags: 0x1 cull disable, 0x2 front counter-clockwise.
    pub flags: u8,
    /// Geometries, each a list of triangles in object space.
    pub geometries: Vec<Vec<[[f32; 3]; 3]>>,
}

#[derive(Clone, Debug, Default)]
pub struct Scene {
    pub instances: Vec<Instance>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Hit {
    pub t: f32,
    pub instance: u32,
    pub geometry: u32,
    pub primitive: u32,
    pub bary: [f32; 2],
}

fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

impl Scene {
    /// The committed hit of one ray: the closest accepted one, or with ACCEPT_FIRST_HIT any.
    /// Every triangle is opaque (the game's accept code for non-opaque candidates is not part
    /// of this answer). Distances along the world-space ray, parameter t of origin + t * dir.
    pub fn trace(&self, origin: [f32; 3], dir: [f32; 3], tmin: f32, tmax: f32, mask: u8, flags: u32) -> Option<Hit> {
        let mut best: Option<Hit> = None;
        let (o, d) = (origin.map(|x| x as f64), dir.map(|x| x as f64));
        for (ii, inst) in self.instances.iter().enumerate() {
            if inst.mask & mask == 0 {
                continue;
            }
            let m = inst.transform.map(|x| x as f64);
            let to_world = |p: [f32; 3]| {
                let p = p.map(|x| x as f64);
                [0, 1, 2].map(|r| m[4 * r] * p[0] + m[4 * r + 1] * p[1] + m[4 * r + 2] * p[2] + m[4 * r + 3])
            };
            for (gi, g) in inst.geometries.iter().enumerate() {
                for (pi, tri) in g.iter().enumerate() {
                    let p = tri.map(to_world);
                    let (e1, e2) = (sub(p[1], p[0]), sub(p[2], p[0]));
                    let h = cross(d, e2);
                    let a = dot(e1, h);
                    if a == 0.0 {
                        continue;
                    }
                    let s = sub(o, p[0]);
                    let (u, q) = (dot(s, h) / a, cross(s, e1));
                    let v = dot(d, q) / a;
                    let t = dot(e2, q) / a;
                    if u < 0.0 || v < 0.0 || u + v > 1.0 || t < tmin as f64 || t > tmax as f64 {
                        continue;
                    }
                    // Facing: D3D12 front faces are clockwise as seen from the ray's origin
                    // (counter-clockwise with instance flag 0x2); a > 0 here is counter-clockwise.
                    let ccw = a > 0.0;
                    let front = ccw == (inst.flags & 2 != 0);
                    if inst.flags & 1 == 0 && (flags & CULL_BACK != 0 && !front || flags & CULL_FRONT != 0 && front) {
                        continue;
                    }
                    if best.is_none_or(|b| t < b.t as f64) {
                        best = Some(Hit { t: t as f32, instance: ii as u32, geometry: gi as u32, primitive: pi as u32, bary: [u as f32, v as f32] });
                        if flags & ACCEPT_FIRST_HIT != 0 {
                            return best;
                        }
                    }
                }
            }
        }
        best
    }
}
