//! Pipelines (device slot 86, X-160) and the converted programs they need (lane D's cache).
//!
//! The game builds a Direct3D 12 pipeline stream at fixed offsets; its root signature is one of
//! our objects and each stage is the console's program container. gfx swaps in the real root
//! signature and each stage's converted program, and makes the pipeline.
//!
//! A stage whose program is not converted yet is a named stop. Diag builds have one other path
//! (the orchestrator's decision, 2026-11-27): with `VICTORY_MISSING_PROGRAMS=skip` the pipeline is
//! a game object with no real pipeline behind it, valid for every other call, and the draws and
//! dispatches made with it are skipped, counted per frame and in total. Each missing program is
//! written once, in order of first use with its use counts, to `<run>.missing-programs.tsv`:
//! lane D's work list in the order the game needs programs.
//!
//! What a skipped draw still does: everything around it runs for real (state, binds, barriers,
//! clears, copies, queries begun and ended, presents); the draw itself reads nothing and writes
//! nothing. (Indirect draws are not written yet: they stop by name.)

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::Mutex;
use windows::core::Interface;
use windows::Win32::Graphics::Direct3D12::*;

/// The stream's stage fields (X-160): offset of each subobject, its name.
const STAGES: [(usize, &str); 5] = [(0x10, "VS"), (0x28, "PS"), (0x40, "DS"), (0x58, "HS"), (0x70, "GS")];

pub(crate) static PIPELINES: host::Counter = host::Counter::new("gfx: pipelines made (slot 86)");
pub(crate) static MISSING_PIPELINES: host::Counter = host::Counter::new("gfx: pipelines with a program missing (made with no real pipeline: skip mode)");
pub(crate) static REFUSED_PIPELINES: host::Counter = host::Counter::new("gfx: pipelines Direct3D 12 refused with converted programs (made with no real pipeline: skip mode)");
pub(crate) static SKIPPED_DRAWS: host::Counter = host::Counter::new("gfx: draws skipped (program missing)");
pub(crate) static SKIPPED_DISPATCHES: host::Counter = host::Counter::new("gfx: dispatches skipped (program missing)");

/// Diag builds only: a missing program skips instead of stopping.
pub(crate) fn skip_missing() -> bool {
    cfg!(debug_assertions) && std::env::var("VICTORY_MISSING_PROGRAMS").is_ok_and(|v| v == "skip")
}

/// The converted program for a stage's container (lane D's cache, keyed by the container's HASH).
fn converted(container: &[u8]) -> Option<std::sync::Arc<[u8]>> {
    shader::cache::dxil_for(container)
}

/// A missing program, as the work list writes it.
struct Missing {
    stage: &'static str,
    digest: [u8; 16],
    bytes: usize,
    /// Lane D's key, or why there is none ("variants:N" until D-04, "-" not in the store).
    key: String,
    /// The container's HASH chunk (lane D's store layout hash), hex.
    hash: String,
    first_pipeline: u64,
    pipelines: u64,
    draws: u64,
    /// Pipelines Direct3D 12 refused with this program converted (a linkage or binding fault in
    /// the conversion, not a missing one).
    refused: u64,
    /// The last refusal's reason (the debug layer's error text, or the HRESULT).
    reason: String,
}
static MISSING: Mutex<Vec<Missing>> = Mutex::new(Vec::new());

/// A container's digest (the 16 bytes after its magic): the work list's name for it.
fn digest(c: &[u8]) -> [u8; 16] {
    let mut d = [0; 16];
    if c.len() >= 20 {
        d.copy_from_slice(&c[4..20]);
    }
    d
}

fn hex(d: &[u8]) -> String {
    d.iter().map(|b| format!("{b:02x}")).collect()
}

/// Write the work list: `<run>.missing-programs.tsv`, in order of first use.
fn write_list(m: &[Missing]) {
    let Some(run) = std::env::var_os("VICTORY_RUN") else { return };
    let mut text = String::from("order\tstage\tcontainer_digest\tcontainer_bytes\tfirst_pipeline\tpipelines\tdraws_skipped\tcache_key\tcontainer_hash\trefused\trefusal\n");
    for (i, x) in m.iter().enumerate() {
        text += &format!("{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\n", i + 1, x.stage, hex(&x.digest), x.bytes, x.first_pipeline, x.pipelines, x.draws, x.key, x.hash, x.refused, x.reason.replace(['\t', '\n'], " "));
    }
    let mut p = host::paths::logs_dir().join(&run);
    p.as_mut_os_string().push(".missing-programs.tsv");
    if let Err(e) = std::fs::write(&p, text) {
        host::log!("gfx: {}: {e}", p.display());
    }
}

/// The game pipeline's own state: the work list rows of its missing programs.
pub(crate) struct Lacks(pub Vec<usize>);

/// Slot 86's work: the real pipeline, or (skip mode) the rows of the programs it lacks.
pub(crate) fn make(dev: &ID3D12Device, stream: &[u8], real_root: *mut std::ffi::c_void) -> Result<ID3D12PipelineState, Lacks> {
    let n = PIPELINES.hit();
    let mut s = stream.to_vec();
    let word = |s: &[u8], o: usize| u64::from_le_bytes(s[o..o + 8].try_into().unwrap());
    s[8..16].copy_from_slice(&(real_root as u64).to_le_bytes());
    let mut keep = Vec::new();
    let mut lacks = Vec::new();
    let mut all = Vec::new();
    for (off, stage) in STAGES {
        let (p, len) = (word(&s, off + 8) as usize, word(&s, off + 16) as usize);
        if p == 0 || len == 0 {
            continue;
        }
        let c = unsafe { std::slice::from_raw_parts(p as *const u8, len) };
        all.push((stage, digest(c), len, c));
        match converted(c) {
            Some(dxil) => {
                s[off + 8..off + 16].copy_from_slice(&(dxil.as_ptr() as u64).to_le_bytes());
                s[off + 16..off + 24].copy_from_slice(&(dxil.len() as u64).to_le_bytes());
                keep.push(dxil);
            }
            None => lacks.push((stage, digest(c), len, c)),
        }
    }
    if !lacks.is_empty() {
        if !skip_missing() {
            for (stage, d, len, _) in &lacks {
                host::log!("gfx: pipeline {n}: {stage} program not converted (container {}, {len} bytes)", hex(d));
            }
            host::stop!("gfx: a pipeline whose program is not converted yet (diag: VICTORY_MISSING_PROGRAMS=skip)");
        }
        MISSING_PIPELINES.hit();
        host::meter::count("gfx: pipelines with a program missing", 1, false);
        return Err(record(n, &lacks, None));
    }
    let desc = D3D12_PIPELINE_STATE_STREAM_DESC { SizeInBytes: s.len(), pPipelineStateSubobjectStream: s.as_mut_ptr() as *mut _ };
    let dev2: ID3D12Device2 = dev.cast().unwrap_or_else(|_| host::stop!("gfx: the device has no pipeline streams (ID3D12Device2)"));
    match crate::errors_expected(|| unsafe { dev2.CreatePipelineState::<ID3D12PipelineState>(&desc) }) {
        Ok(p) => Ok(p),
        Err(e) => {
            host::log!("gfx: pipeline {n} failed: {e}");
            let why = match crate::last_debug_error() {
                t if t.is_empty() => e.to_string(),
                t => t,
            };
            if !skip_missing() {
                host::stop!("gfx: a pipeline Direct3D 12 refused");
            }
            // Skip mode: as a pipeline lacking its programs, each of them listed as refused.
            REFUSED_PIPELINES.hit();
            host::meter::count("gfx: pipelines refused with converted programs", 1, false);
            Err(record(n, &all, Some(why)))
        }
    }
}

/// Add a pipeline's programs to the work list (as missing, or as converted but refused); their rows.
fn record(n: u64, progs: &[(&'static str, [u8; 16], usize, &[u8])], refused: Option<String>) -> Lacks {
    let mut m = MISSING.lock().unwrap();
    let mut rows = Vec::new();
    for &(stage, d, len, c) in progs {
        let i = match m.iter().position(|x| x.digest == d && x.stage == stage) {
            Some(i) => i,
            None => {
                let key = match shader::cache::keys_for(c).as_slice() {
                    [k] => k.clone(),
                    [] => "-".into(),
                    ks => format!("variants:{}", ks.len()),
                };
                let hash = shader::container::hash(c).map_or("-".into(), |h| hex(&h));
                m.push(Missing { stage, digest: d, bytes: len, key, hash, first_pipeline: n, pipelines: 0, draws: 0, refused: 0, reason: String::new() });
                m.len() - 1
            }
        };
        m[i].pipelines += 1;
        if let Some(why) = &refused {
            m[i].refused += 1;
            m[i].reason = why.clone();
        }
        rows.push(i);
    }
    // Rewritten at each such pipeline (counts exact if the run stops), and at presents.
    write_list(&m);
    Lacks(rows)
}

/// A compute pipeline (slot 62's standard description): the real one, or (skip mode) its lack.
pub(crate) fn make_compute(dev: &ID3D12Device, cs: &[u8], real_root: Option<ID3D12RootSignature>) -> Result<ID3D12PipelineState, Lacks> {
    let n = PIPELINES.hit();
    let entry = [("CS", digest(cs), cs.len(), cs)];
    let Some(dxil) = converted(cs) else {
        if !skip_missing() {
            host::log!("gfx: compute pipeline {n}: CS program not converted (container {}, {} bytes)", hex(&digest(cs)), cs.len());
            host::stop!("gfx: a pipeline whose program is not converted yet (diag: VICTORY_MISSING_PROGRAMS=skip)");
        }
        MISSING_PIPELINES.hit();
        host::meter::count("gfx: pipelines with a program missing", 1, false);
        return Err(record(n, &entry, None));
    };
    let d = D3D12_COMPUTE_PIPELINE_STATE_DESC {
        pRootSignature: std::mem::ManuallyDrop::new(real_root),
        CS: D3D12_SHADER_BYTECODE { pShaderBytecode: dxil.as_ptr() as *const _, BytecodeLength: dxil.len() },
        ..Default::default()
    };
    let r = crate::errors_expected(|| unsafe { dev.CreateComputePipelineState::<ID3D12PipelineState>(&d) });
    let _ = std::mem::ManuallyDrop::into_inner(d.pRootSignature);
    match r {
        Ok(p) => Ok(p),
        Err(e) => {
            host::log!("gfx: compute pipeline {n} failed: {e}");
            if !skip_missing() {
                host::stop!("gfx: a pipeline Direct3D 12 refused");
            }
            let why = match crate::last_debug_error() {
                t if t.is_empty() => e.to_string(),
                t => t,
            };
            REFUSED_PIPELINES.hit();
            host::meter::count("gfx: pipelines refused with converted programs", 1, false);
            Err(record(n, &entry, Some(why)))
        }
    }
}

static FRAME_DRAWS: AtomicU64 = AtomicU64::new(0);
static FRAME_DISPATCHES: AtomicU64 = AtomicU64::new(0);

/// A draw or dispatch skipped with a pipeline that lacks programs.
pub(crate) fn skipped(lacks: &Lacks, dispatch: bool) {
    // Lane A's meter: work the console did that this frame did not (left out), per second and in
    // the scorecard's completeness row.
    if dispatch {
        SKIPPED_DISPATCHES.hit();
        FRAME_DISPATCHES.fetch_add(1, Relaxed);
        host::meter::count("gfx: dispatches skipped (program missing)", 1, true);
    } else {
        SKIPPED_DRAWS.hit();
        FRAME_DRAWS.fetch_add(1, Relaxed);
        host::meter::count("gfx: draws skipped (program missing)", 1, true);
    }
    let mut m = MISSING.lock().unwrap();
    for &i in &lacks.0 {
        m[i].draws += 1;
    }
}

/// At each present: the frame's skips, a line a second while any happen, the work list's counts.
pub(crate) fn frame_done() {
    static LAST: Mutex<Option<std::time::Instant>> = Mutex::new(None);
    let (d, c) = (FRAME_DRAWS.swap(0, Relaxed), FRAME_DISPATCHES.swap(0, Relaxed));
    if d + c == 0 && MISSING_PIPELINES.get() == 0 {
        return;
    }
    let mut last = LAST.lock().unwrap();
    if last.is_some_and(|t| t.elapsed().as_secs_f64() < 1.0) {
        return;
    }
    *last = Some(std::time::Instant::now());
    let m = MISSING.lock().unwrap();
    host::log!(
        "gfx: this frame {d} draws and {c} dispatches skipped (program missing); in all {} draws, {} dispatches, {} pipelines, {} programs missing",
        SKIPPED_DRAWS.get(), SKIPPED_DISPATCHES.get(), MISSING_PIPELINES.get(), m.len()
    );
    write_list(&m);
}

#[cfg(test)]
/// The work list as (stage, pipelines, draws skipped), for the tests.
pub(crate) fn missing_rows() -> Vec<(&'static str, u64, u64)> {
    MISSING.lock().unwrap().iter().map(|m| (m.stage, m.pipelines, m.draws)).collect()
}
