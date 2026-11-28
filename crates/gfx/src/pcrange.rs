//! Values from a fixed set (enums) that the game hands gfx and gfx passes on to Direct3D 12.
//! Each is checked here before it reaches the PC driver. A value the PC lacks is a named
//! translation or a named stop, never passed raw: a raw rect-list topology hung the card.
//!
//! The console-only values are the kit header's enums set against the Windows SDK's. The only
//! one seen in the game so far is the rect list: list slot 20's topology 17, and the
//! pipeline topology type 0x13 in four of 53,152 pipelines. Flag words are masked where they
//! are made (resource flags in `pc_desc1`); console sampler address modes are checked in
//! `console_sampler`.

use windows::Win32::Graphics::Direct3D::*;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;

/// The console's rect list: three corners per rect, the hardware makes the fourth.
pub(crate) const RECTLIST: i32 = 17;
/// The console's pipeline topology type for rect lists.
const TYPE_RECT: u32 = 0x13;

static RECTLISTS: host::Counter = host::Counter::new("gfx: rect lists drawn as triangle lists (one triangle of each rect; emulation pending)");
static RECT_PIPELINES: host::Counter = host::Counter::new("gfx: rect-list pipelines made as triangle pipelines (emulation pending)");
static FEEDBACK_FORMATS: host::Counter = host::Counter::new("gfx: the console's sampler-feedback format numbers translated to the PC's");
static NO_SYNC_QUERIES: host::Counter = host::Counter::new("gfx: the console's no-sync query heaps made as the plain kind");

/// List slot 20's topology.
pub(crate) fn topology(t: D3D_PRIMITIVE_TOPOLOGY) -> D3D_PRIMITIVE_TOPOLOGY {
    match t.0 {
        0..=5 | 10..=13 | 33..=64 => t,
        RECTLIST => {
            RECTLISTS.hit();
            D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST
        }
        v => {
            host::log!("gfx: primitive topology {v} (6 triangle fan, 18 line loop, 19 quad list, 20 quad strip)");
            host::stop!("gfx: a primitive topology the PC lacks (console-only or unknown)");
        }
    }
}

/// A DXGI format number as the PC's: its own, or the console's sampler-feedback numbers (187,
/// 188) moved to the PC's (189, 190). None for the console's own formats (116..120) and
/// unknown numbers.
fn format_number(v: u32) -> Option<u32> {
    match v {
        0..=115 | 130..=132 | 189..=191 => Some(v),
        187 | 188 => {
            FEEDBACK_FORMATS.hit();
            Some(v + 2)
        }
        _ => None,
    }
}

/// A DXGI format on its way to the PC: translated, or a named stop.
pub(crate) fn format(f: DXGI_FORMAT, at: &str) -> DXGI_FORMAT {
    match format_number(f.0 as u32) {
        Some(v) => DXGI_FORMAT(v as i32),
        None => {
            host::log!("gfx: format {} in {at} (116..120 are the console's own)", f.0);
            host::stop!("gfx: a format the PC lacks (console-only or unknown)");
        }
    }
}

/// A query heap type: the console's no-sync kinds (9, 10, 11) are made as their plain kinds.
pub(crate) fn query_heap_type(t: D3D12_QUERY_HEAP_TYPE) -> D3D12_QUERY_HEAP_TYPE {
    match t.0 {
        0..=7 => t,
        9 | 10 | 11 => {
            NO_SYNC_QUERIES.hit();
            [D3D12_QUERY_HEAP_TYPE_OCCLUSION, D3D12_QUERY_HEAP_TYPE_TIMESTAMP, D3D12_QUERY_HEAP_TYPE_COPY_QUEUE_TIMESTAMP][t.0 as usize - 9]
        }
        v => {
            host::log!("gfx: query heap type {v}");
            host::stop!("gfx: a query heap type the PC lacks (console-only or unknown)");
        }
    }
}

/// A comparison function from a console description (samplers): 1..8.
pub(crate) fn comparison(c: u32) -> D3D12_COMPARISON_FUNC {
    if !(1..=8).contains(&c) {
        host::log!("gfx: comparison function {c}");
        host::stop!("gfx: a comparison function the PC lacks");
    }
    D3D12_COMPARISON_FUNC(c as i32)
}

/// The pipeline stream (X-160 offsets), checked and translated in place before Direct3D 12 sees
/// it. Ok(true) for a rect-list pipeline (made as a triangle one). Err names the first field
/// outside the PC's set.
pub(crate) fn stream(s: &mut [u8], layout_formats: &[u32]) -> Result<bool, String> {
    if s.len() < 0x2b0 {
        return Err(format!("a pipeline stream of {} bytes (0x2b0 expected)", s.len()));
    }
    let u = |s: &[u8], o: usize| u32::from_le_bytes(s[o..o + 4].try_into().unwrap());
    let bad = |what: &str, v: u32| Err(format!("pipeline {what} {v} is not one of the PC's"));
    for i in 0..8 {
        let b = 0x94 + 40 * i;
        if u(s, b) != 0 {
            for (o, what) in [(8, "blend source"), (12, "blend destination"), (20, "blend alpha source"), (24, "blend alpha destination")] {
                if !(1..=19).contains(&u(s, b + o)) {
                    return bad(what, u(s, b + o));
                }
            }
            for o in [16, 28] {
                if !(1..=5).contains(&u(s, b + o)) {
                    return bad("blend op", u(s, b + o));
                }
            }
        }
        if u(s, b + 4) != 0 && u(s, b + 32) > 15 {
            return bad("logic op", u(s, b + 32));
        }
    }
    let r = 0x1e4;
    if !(2..=3).contains(&u(s, r)) {
        return bad("fill mode", u(s, r));
    }
    if !(1..=3).contains(&u(s, r + 4)) {
        return bad("cull mode", u(s, r + 4));
    }
    if u(s, r + 40) > 1 {
        return bad("conservative raster mode", u(s, r + 40));
    }
    let d = 0x214;
    if u(s, d) != 0 && !(1..=8).contains(&u(s, d + 8)) {
        return bad("depth function", u(s, d + 8));
    }
    if u(s, d + 12) != 0 {
        for side in [20, 36] {
            for o in [0, 4, 8] {
                if !(1..=8).contains(&u(s, d + side + o)) {
                    return bad("stencil op (9..16 are the console's own)", u(s, d + side + o));
                }
            }
            if !(1..=8).contains(&u(s, d + side + 12)) {
                return bad("stencil function", u(s, d + side + 12));
            }
        }
    }
    let rect = match u(s, 0x27c) {
        1..=4 => false,
        TYPE_RECT => {
            RECT_PIPELINES.hit();
            s[0x27c..0x280].copy_from_slice(&(D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE.0 as u32).to_le_bytes());
            true
        }
        v => return bad("topology type (0x20 is the console's quad)", v),
    };
    let n = u(s, 0x2a4).min(8) as usize;
    for f in (0..n).map(|i| 0x284 + 4 * i).chain([0x2ac]) {
        let v = u(s, f);
        let Some(pc) = format_number(v) else { return bad("target format", v) };
        s[f..f + 4].copy_from_slice(&pc.to_le_bytes());
    }
    if let Some(&v) = layout_formats.iter().find(|&&v| format_number(v).is_none_or(|pc| pc != v)) {
        return bad("vertex format", v);
    }
    Ok(rect)
}

#[cfg(test)]
mod tests {
    /// A stream as the game fills it (X-160): solid fill, no culling, one target.
    fn plain() -> Vec<u8> {
        let mut s = vec![0u8; 0x2b0];
        let mut put = |o: usize, v: u32| s[o..o + 4].copy_from_slice(&v.to_le_bytes());
        put(0x1e4, 3);
        put(0x1e8, 1);
        put(0x27c, 3);
        put(0x2a4, 1);
        put(0x284, 28);
        s
    }

    #[test]
    fn stream_values() {
        let w = |s: &[u8], o: usize| u32::from_le_bytes(s[o..o + 4].try_into().unwrap());
        assert_eq!(super::stream(&mut plain(), &[]), Ok(false));
        // The console's rect type: made as a triangle pipeline.
        let mut s = plain();
        s[0x27c..0x280].copy_from_slice(&0x13u32.to_le_bytes());
        assert_eq!(super::stream(&mut s, &[]), Ok(true));
        assert_eq!(w(&s, 0x27c), 3);
        // The console's sampler-feedback number for a target: moved to the PC's.
        let mut s = plain();
        s[0x284..0x288].copy_from_slice(&187u32.to_le_bytes());
        assert_eq!(super::stream(&mut s, &[]), Ok(false));
        assert_eq!(w(&s, 0x284), 189);
        // A console-only stencil op, a console-only format, an unknown topology type: refused.
        let mut s = plain();
        s[0x214 + 12..0x214 + 16].copy_from_slice(&1u32.to_le_bytes());
        for side in [20, 36] {
            for o in [0, 4, 8, 12] {
                s[0x214 + side + o..0x214 + side + o + 4].copy_from_slice(&1u32.to_le_bytes());
            }
        }
        assert_eq!(super::stream(&mut s.clone(), &[]), Ok(false));
        s[0x214 + 28..0x214 + 32].copy_from_slice(&9u32.to_le_bytes());
        assert!(super::stream(&mut s, &[]).is_err());
        assert!(super::stream(&mut plain(), &[116]).is_err());
        let mut s = plain();
        s[0x27c..0x280].copy_from_slice(&0x20u32.to_le_bytes());
        assert!(super::stream(&mut s, &[]).is_err());
    }
}
