//! Lane F: a walk region as one hardware ray query (to run behind `VICTORY_RAY_QUERY=1` once
//! the hook lines in the tree walk land; 0 keeps the plain lift). The ray, its mask and the hit form come from `walks::sites`; what the code after the
//! walk reads (the hit flag, the far distance) comes from the site's plan in the sites folder,
//! `shader.walk-plans.txt`, one line per site (game facts stay out of the tree):
//!
//! `<program key> <loop first>-<region last> [hit=<reg>] [far=<reg>]` (hex offsets; registers
//! as `v12` or `s3`).

use crate::isa::Inst;
use crate::walks::{self, Reg};

const V: u32 = 256;

/// One site's plan line.
#[derive(Debug, PartialEq)]
pub(super) struct Plan {
    pub key: String,
    pub first: u32,
    pub last: u32,
    pub hit: Option<Reg>,
    pub far: Option<Reg>,
}

fn reg(s: &str) -> Option<Reg> {
    match s.split_at(1) {
        ("v", n) => n.parse::<u32>().ok().map(|n| V + n),
        ("s", n) => n.parse().ok(),
        _ => None,
    }
}

pub(super) fn parse(text: &str) -> Result<Vec<Plan>, String> {
    let hex = |x: &str| u32::from_str_radix(x.trim_start_matches("0x"), 16).map_err(|e| format!("{x}: {e}"));
    text.lines()
        .map(|l| l.split('#').next().unwrap().trim())
        .filter(|l| !l.is_empty())
        .map(|l| {
            let mut w = l.split_whitespace();
            let (key, range) = (w.next().unwrap(), w.next().ok_or(format!("no range: {l}"))?);
            let (a, b) = range.split_once('-').ok_or(format!("range {range}"))?;
            let mut p = Plan { key: key.to_string(), first: hex(a)?, last: hex(b)?, hit: None, far: None };
            for f in w {
                let (k, r) = f.split_once('=').ok_or(format!("field {f}"))?;
                let r = Some(reg(r).ok_or(format!("register {r}"))?);
                match k {
                    "hit" => p.hit = r,
                    "far" => p.far = r,
                    _ => return Err(format!("field {k}")),
                }
            }
            Ok(p)
        })
        .collect()
}

/// The plans in the sites folder (none when the file is absent; a bad line is an error).
pub(super) fn plans() -> Result<Vec<Plan>, String> {
    match std::fs::read_to_string(host::paths::sites_dir().join("shader.walk-plans.txt")) {
        Ok(t) => parse(&t),
        Err(_) => Ok(Vec::new()),
    }
}

/// The region's text for a site whose walk loop starts at `plan.first`, in the hook's terms
/// (`uint v{n}` / `s{n}`, the structure as `WALK_TLAS`).
pub(super) fn site_text(code: &[Inst], plan: &Plan) -> Result<String, String> {
    // The region starts at the site's outermost walk loop (where its ray is read).
    let s = walks::sites(code).into_iter().find(|s| s.ray.map(|r| r.entry) == Some(plan.first) || s.inner.0 == plan.first).ok_or(format!("no walk site with its loop at {:#x}", plan.first))?;
    let ray = s.ray.ok_or("the site's ray is not named")?;
    let mask = s.mask.ok_or("the site's mask is not known")?;
    let r = walks::Region { mask, hit: s.hit, origin: ray.origin, dir: ray.dir, tmin: None, tmax: ray.extent, flags: None, hit_out: plan.hit, instance: None, geometry: None, primitive: None, bary: None, far: plan.far };
    Ok(walks::emit(&r, None))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plan_lines_parse() {
        let p = parse("# c\nabc 3708-3e1c hit=v18 far=v33  # a note\n").unwrap();
        assert_eq!(p, vec![Plan { key: "abc".into(), first: 0x3708, last: 0x3e1c, hit: Some(V + 18), far: Some(V + 33) }]);
        assert!(parse("abc 1-2 x=v1").is_err() && parse("abc 1-2 hit=q1").is_err());
    }

    /// Every planned site's text compiles in a compute program with PC DXC.
    #[test]
    fn planned_sites_compile() {
        let plans = plans().unwrap();
        if plans.is_empty() {
            eprintln!("no walk plans in the sites folder");
            return;
        }
        let dxc = crate::dxc::Dxc::new().unwrap();
        for p in &plans {
            let prog = crate::store::Program::from_bytes(&std::fs::read(crate::programs_dir().join(format!("{}.prog", p.key))).unwrap()).unwrap();
            let code = crate::isa::decode(&prog.code).unwrap();
            let text = site_text(&code, p).unwrap();
            // Every register the text names, declared as the lift declares them.
            let mut names: Vec<String> = text.split(|c: char| !c.is_ascii_alphanumeric() && c != '_').filter(|w| w.len() > 1 && (w.starts_with('v') || w.starts_with('s')) && w[1..].chars().all(|c| c.is_ascii_digit())).map(String::from).collect();
            names.sort();
            names.dedup();
            let hlsl = format!("{}RWByteAddressBuffer o : register(u0);\n[numthreads(32, 1, 1)]\nvoid main(uint3 id : SV_DispatchThreadID) {{\n    uint {};\n{text}    o.Store(id.x * 4, {});\n}}\n", walks::DECLS, names.iter().map(|n| format!("{n} = o.Load(0)")).collect::<Vec<_>>().join(", "), names.join(" ^ "));
            dxc.compile(&hlsl, "cs_6_6", &[]).unwrap_or_else(|e| panic!("{} at {:#x}: {e}\n{hlsl}", p.key, p.first));
            eprintln!("walk site {} at {:#x}: ray query text compiles ({} registers)", p.key, p.first, names.len());
        }
    }
}
