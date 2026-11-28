//! Lane H: compute idioms from known source. Each `*.hlsl` in the work folder (outside the tree:
//! KIT_WORK, default the kit's work folder) is compiled to console code by the platform's own
//! shader compiler (KIT_DXC), the program is rebuilt from the compiler's listing (code words, the
//! compute resource word, wave size, thread-group size, root layout rows), lifted, and the lift's
//! outcome printed beside the source's name. Nothing of the kit or its output enters the tree:
//! the sources and listings stay in the work folder. Run with `--ignored --nocapture`.

use shader::layout;
use shader::lift::{lift_with, Env};
use shader::rootsig::{Param, Range, RootSig};
use shader::store::Program;
use std::path::{Path, PathBuf};

const CODE_END: u32 = 0xbf9f_0000;

fn work() -> PathBuf {
    std::env::var("KIT_WORK").map(PathBuf::from).unwrap_or_else(|_| PathBuf::from(r"C:\Claude\tools\gdkx\2026.10\work\laneh"))
}

fn dxc() -> PathBuf {
    std::env::var("KIT_DXC").map(PathBuf::from).unwrap_or_else(|_| PathBuf::from(r"C:\Claude\tools\gdkx\2026.10\gxdk\Microsoft GDK\261000\GXDK\bin\Scarlett\dxc.exe"))
}

/// One `name: value` field of the listing's tables (the first after `from`).
fn field(lst: &str, name: &str) -> Option<u32> {
    lst.lines().find_map(|l| l.trim_start_matches([';', ' ']).strip_prefix(&format!("{name}:")).and_then(|v| v.split_whitespace().next()?.parse().ok()))
}

/// The root layout rows: (root type, allocated user register, user register count, slot,
/// register, table dword offset).
fn rows(lst: &str) -> Vec<(String, u32, u32, u32, u32, u32)> {
    let mut out = vec![];
    for part in lst.split("rootsig_layout[").skip(1) {
        let body = &part[..part.find('}').unwrap_or(part.len())];
        let f = |n: &str| field(body, n).unwrap_or(0);
        let ty = body.lines().find_map(|l| l.trim_start_matches([';', ' ']).strip_prefix("root_type:").map(|v| v.trim().to_string())).unwrap_or_default();
        out.push((ty, f("allocated_offset"), f("num_user_regs"), f("orig_rootsig_slot_id"), f("resource_base_register"), f("table_offset_dwords")));
    }
    out
}

/// The used-resource rows: (type UAV/SRV/CBV/SAMPLER, slot, table dword offset, descriptor dwords).
fn used(lst: &str) -> Vec<(String, u32, u32, u32)> {
    lst.split("used_resource[").skip(1).map(|p| {
        let body = &p[..p.find('}').unwrap_or(p.len())];
        let ty = body.lines().find_map(|l| l.trim_start_matches([';', ' ']).strip_prefix("resource_type:").map(|v| v.trim().to_string())).unwrap_or_default();
        let f = |n: &str| field(body, n).unwrap_or(0);
        (ty, f("orig_rootsig_slot_id"), f("table_offset_dwords"), f("descriptor_reg_count"))
    }).collect()
}

/// The program, its layout blob and its root signature, from a listing.
fn program(lst: &str) -> Result<(Program, Env), String> {
    let mut words = vec![];
    for l in lst.lines() {
        let Some((_, hex)) = l.split_once("// ") else { continue };
        let Some((off, ws)) = hex.split_once(": ") else { continue };
        if off.len() != 12 || !off.chars().all(|c| c.is_ascii_hexdigit()) {
            continue;
        }
        words.extend(ws.split_whitespace().filter_map(|w| u32::from_str_radix(w, 16).ok()));
    }
    let rsrc2 = field(lst, "reg_compute_pgm_rsrc2").ok_or("no compute resource word")?;
    let w32 = field(lst, "enable_wave32").ok_or("no wave size")? == 1;
    let nt = [field(lst, "num_thread_x").unwrap_or(1), field(lst, "num_thread_y").unwrap_or(1), field(lst, "num_thread_z").unwrap_or(1)];
    let mut blob = vec![0u8; 28];
    blob[16..20].copy_from_slice(&((w32 as u32) << 20).to_le_bytes());
    blob[20..24].copy_from_slice(&(1u32 << 21).to_le_bytes());
    blob[24..28].copy_from_slice(&rsrc2.to_le_bytes());
    words.push(CODE_END);
    // Root signature by slot, and the layout records the lifter reads (layout.rs): 0x41 kind
    // 0x002 for root constants (w3 register, w5 byte 2 parameter index), kinds 0x300/0x303 for a
    // descriptor in a user table (w2 dword, w3 register, w5 dwords | type << 8 | table << 16,
    // the table being its user register less the compute base).
    let rs = rows(lst);
    let kinds = used(lst);
    let mut params: Vec<(u32, Param)> = vec![];
    let mut recs: Vec<[u32; 8]> = vec![];
    let base = layout::table_base(7).unwrap();
    for (ty, at, n, slot, reg, toff) in &rs {
        match ty.as_str() {
            "DX12_ROOT_CONSTANT" => {
                params.push((*slot, Param::Constants { reg: *reg, num: *n }));
                recs.push([0x41, 0x002, 0, *reg, 0, slot << 16, 0, 0]);
            }
            "DX12_DESCRIPTOR_TABLE_RANGE" => {
                let u = kinds.iter().find(|x| x.1 == *slot && x.2 == *toff);
                let k = u.map(|x| x.0.as_str()).unwrap_or("");
                let dw = u.map_or(4, |x| x.3);
                let (range, kind) = match k {
                    "UAV" => (Range::Uav, 0x303),
                    "SRV" => (Range::Srv, 0x300),
                    "CBV" => (Range::Cbv, 0x302),
                    _ => (Range::Sampler, 0),
                };
                // Ranges of one table share its slot: one parameter, ranges in order.
                match params.iter_mut().find(|p| p.0 == *slot) {
                    Some((_, Param::Table { ranges, .. })) => ranges.push((range, *reg)),
                    _ => params.push((*slot, Param::Table { space: 0, ranges: vec![(range, *reg)] })),
                }
                if kind != 0 {
                    recs.push([0x41, kind, *toff, *reg, 0, dw | 1 << 8 | (at - base) << 16, 0, 0]);
                }
            }
            t => return Err(format!("root layout row {t} not modelled")),
        }
    }
    params.sort_by_key(|p| p.0);
    let mut lay = vec![0u8; 20];
    lay[0..4].copy_from_slice(&0x403u32.to_le_bytes());
    lay.extend_from_slice(&[0x40, 0, recs.len() as u8, 0]);
    for r in &recs {
        lay.extend(r.iter().flat_map(|x| x.to_le_bytes()));
    }
    let env = Env { rootsig: Some(RootSig { flags: 0, params: params.into_iter().map(|p| p.1).collect(), samplers: vec![] }), numthreads: Some(nt), ..Default::default() };
    Ok((Program { stage: 7, code: words.iter().flat_map(|x| x.to_le_bytes()).collect(), layout: lay, extra: vec![blob] }, env))
}

fn compile(src: &Path) -> Result<String, String> {
    let lst = src.with_extension("lst");
    if !lst.exists() || std::fs::metadata(&lst).and_then(|m| m.modified()).ok() < std::fs::metadata(src).and_then(|m| m.modified()).ok() {
        let o = std::process::Command::new(dxc()).args(["-T", "cs_6_6", "-E", "main"]).arg(src).arg("-Fo").arg(src.with_extension("bin")).arg("-Fc").arg(&lst).output().map_err(|e| e.to_string())?;
        if !o.status.success() {
            return Err(String::from_utf8_lossy(&o.stderr).lines().next().unwrap_or("").to_string());
        }
    }
    std::fs::read_to_string(&lst).map_err(|e| e.to_string())
}

#[test]
#[ignore]
fn kit_compiled_compute_idioms_lift() {
    let mut srcs: Vec<PathBuf> = std::fs::read_dir(work()).unwrap().filter_map(|e| e.ok().map(|e| e.path())).filter(|p| p.extension().is_some_and(|x| x == "hlsl") && !p.to_string_lossy().ends_with(".lifted.hlsl")).collect();
    srcs.sort();
    let d = shader::dxc::Dxc::new().unwrap();
    for s in srcs {
        let name = s.file_stem().unwrap().to_string_lossy().to_string();
        let r = compile(&s).and_then(|lst| program(&lst)).and_then(|(p, env)| lift_with(&name, &p, &env).map_err(|e| e.to_string()));
        match r {
            Ok(l) => {
                std::fs::write(s.with_extension("lifted.txt"), &l.hlsl).unwrap();
                let v = d.compile(&l.hlsl, l.profile, shader::lift::DXC_ARGS);
                println!("{name}\tlifted\t{}", v.map(|_| "compiles".to_string()).unwrap_or_else(|e| format!("DXC: {}", e.lines().next().unwrap_or(""))));
            }
            Err(e) => println!("{name}\trefused\t{e}"),
        }
    }
}
