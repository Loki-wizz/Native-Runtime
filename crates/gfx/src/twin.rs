//! The depth twin. The console lets shaders write some depth textures (the game makes them with
//! the unordered flag and moves them into the unordered or target layout); a PC depth texture
//! takes neither (error 599). Such a texture gets a colour twin of the same bytes that shaders
//! write: unordered-access views on the depth texture are made on the twin, and at the game's
//! barriers the bytes go across. Into the unordered or target layout: depth -> twin, after the
//! barrier. Out of them: twin -> depth, before it. While the game holds it there, the depth
//! texture rests in the common layout and the twin is the live one; the twin rests in the
//! unordered layout except around its copies.

use std::collections::HashMap;
use std::sync::Mutex;
use windows::core::Interface;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

/// Real depth texture -> its twin.
static TWINS: Mutex<Option<HashMap<usize, ID3D12Resource>>> = Mutex::new(None);

pub(crate) static MADE: host::Counter = host::Counter::new("gfx: depth textures the console lets shaders write, given a colour twin the shaders write");
/// ponytail: the twin takes no target views (none seen, lane H); a target view on a twinned
/// depth texture is counted, and its writes do not reach the twin.
pub(crate) static TARGETS: host::Counter = host::Counter::new("gfx: render-target views on a depth texture with a twin (made on the depth texture as before: target writes do not reach the twin)");
pub(crate) static VIEWS: host::Counter = host::Counter::new("gfx: unordered-access views on a depth texture, made on its colour twin");
static ENTERED: host::Counter = host::Counter::new("gfx: depth-twin copies depth -> twin (a barrier into the unordered or target layout)");
static LEFT: host::Counter = host::Counter::new("gfx: depth-twin copies twin -> depth (a barrier out of the unordered or target layout)");
static INSIDE: host::Counter = host::Counter::new("gfx: barriers between the unordered and target layouts on a depth texture with a twin (made on the twin)");

/// The twin's format: the depth format's one-plane colour family (none for formats with stencil).
fn family(f: DXGI_FORMAT) -> Option<DXGI_FORMAT> {
    match f {
        DXGI_FORMAT_R16_TYPELESS | DXGI_FORMAT_D16_UNORM => Some(DXGI_FORMAT_R16_TYPELESS),
        DXGI_FORMAT_R32_TYPELESS | DXGI_FORMAT_D32_FLOAT => Some(DXGI_FORMAT_R32_TYPELESS),
        _ => None,
    }
}

/// A view format twin `t` takes for a game view format: a depth, typeless or absent one is the
/// colour reading of the twin's family (as the depth texture's shader views read it).
pub(crate) fn view_format(f: DXGI_FORMAT, t: &ID3D12Resource) -> DXGI_FORMAT {
    match f {
        DXGI_FORMAT_R16_TYPELESS | DXGI_FORMAT_D16_UNORM => DXGI_FORMAT_R16_UNORM,
        DXGI_FORMAT_R32_TYPELESS | DXGI_FORMAT_D32_FLOAT => DXGI_FORMAT_R32_FLOAT,
        DXGI_FORMAT_UNKNOWN if unsafe { t.GetDesc() }.Format == DXGI_FORMAT_R32_TYPELESS => DXGI_FORMAT_R32_FLOAT,
        DXGI_FORMAT_UNKNOWN => DXGI_FORMAT_R16_UNORM,
        f => f,
    }
}

/// Whether a texture of the game's flags and this PC description gets a twin.
pub(crate) fn wanted(game_flags: i32, d: &D3D12_RESOURCE_DESC1) -> bool {
    d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D
        && d.SampleDesc.Count == 1
        && game_flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 != 0
        && d.Flags.0 & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL.0 != 0
        && family(d.Format).is_some()
}

/// The twin of a depth texture of description `d`: on the card, in the unordered layout.
pub(crate) fn make(dev: &ID3D12Device10, d: &D3D12_RESOURCE_DESC1) -> Option<ID3D12Resource> {
    let td = D3D12_RESOURCE_DESC1 { Format: family(d.Format)?, Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN, Alignment: 0, ..*d };
    let p = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
    let mut r = std::ptr::null_mut();
    let hr = unsafe { (Interface::vtable(dev).CreateCommittedResource3)(dev.as_raw(), &p, D3D12_HEAP_FLAG_NONE, &td, D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS, std::ptr::null(), std::ptr::null_mut(), 0, std::ptr::null(), &ID3D12Resource::IID, &mut r) };
    if hr.is_err() {
        host::log!("gfx: a depth twin {}x{}x{} format {} failed {hr:?}", td.Width, td.Height, td.DepthOrArraySize, td.Format.0);
        return None;
    }
    MADE.hit();
    let r = unsafe { ID3D12Resource::from_raw(r) };
    mem::ledger::resource("gfx: depth twins", &r);
    Some(r)
}

pub(crate) fn add(depth: usize, twin: ID3D12Resource) {
    TWINS.lock().unwrap().get_or_insert_with(HashMap::new).insert(depth, twin);
}

pub(crate) fn of(depth: usize) -> Option<ID3D12Resource> {
    TWINS.lock().unwrap().as_ref()?.get(&depth).cloned()
}

/// At the depth texture's release: the twin, to be held until the card is past.
pub(crate) fn remove(depth: usize) -> Option<ID3D12Resource> {
    TWINS.lock().unwrap().as_mut()?.remove(&depth)
}

/// What a game barrier entry on a depth texture with a twin needs around the game's batch.
#[derive(Debug, PartialEq)]
pub(crate) enum Op {
    /// After the batch: depth -> twin.
    Enter,
    /// Before the batch: twin -> depth.
    Leave,
}

const IN: [u32; 2] = [D3D12_BARRIER_LAYOUT_RENDER_TARGET.0 as u32, D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS.0 as u32];

fn set(w: &mut u64, side: u32, v: i32) {
    *w = *w & !(0xffff_ffffu64 << side) | (v as u32 as u64) << side;
}

/// The game's texture barrier entry `e` (words as Direct3D 12 lays them; layouts `before` and
/// `after` already the PC's numbers) on a depth texture with twin `twin`: rewritten in place.
/// Between the unordered and target layouts it is the twin's; into them the depth texture goes to
/// the common layout as a copy source, out of them it leaves the common layout as a copy dest.
pub(crate) fn rewrite(e: &mut [u64], twin: &ID3D12Resource, before: &mut u32, after: &mut u32) -> Option<Op> {
    let (b, a) = (IN.contains(before), IN.contains(after));
    let common = D3D12_BARRIER_LAYOUT_COMMON.0 as u32;
    if b || a {
        // The discard flag names layouts the twin now takes.
        e[7] = 0;
    }
    match (b, a) {
        (true, true) => {
            INSIDE.hit();
            e[3] = twin.as_raw() as u64;
            for side in [0, 32] {
                set(&mut e[0], side, D3D12_BARRIER_SYNC_ALL.0);
                set(&mut e[1], side, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0);
            }
            (*before, *after) = (IN[1], IN[1]);
            None
        }
        (false, true) => {
            set(&mut e[0], 32, D3D12_BARRIER_SYNC_COPY.0);
            set(&mut e[1], 32, D3D12_BARRIER_ACCESS_COPY_SOURCE.0);
            *after = common;
            // From undefined there are no bytes to carry.
            (*before != D3D12_BARRIER_LAYOUT_UNDEFINED.0 as u32).then_some(Op::Enter)
        }
        (true, false) => {
            set(&mut e[0], 0, D3D12_BARRIER_SYNC_COPY.0);
            set(&mut e[1], 0, D3D12_BARRIER_ACCESS_COPY_DEST.0);
            *before = common;
            Some(Op::Leave)
        }
        (false, false) => None,
    }
}

fn word(lo: i32, hi: i32) -> u64 {
    lo as u32 as u64 | (hi as u32 as u64) << 32
}

fn entry(r: &ID3D12Resource, sync: (D3D12_BARRIER_SYNC, D3D12_BARRIER_SYNC), access: (D3D12_BARRIER_ACCESS, D3D12_BARRIER_ACCESS), layout: (D3D12_BARRIER_LAYOUT, D3D12_BARRIER_LAYOUT), sub: [u64; 3]) -> [u64; 8] {
    [word(sync.0.0, sync.1.0), word(access.0.0, access.1.0), word(layout.0.0, layout.1.0), r.as_raw() as u64, sub[0], sub[1], sub[2], 0]
}

fn barrier(l: &ID3D12GraphicsCommandList7, es: &[[u64; 8]]) {
    let g = [1u64 | (es.len() as u64) << 32, es.as_ptr() as u64];
    unsafe { (Interface::vtable(l).Barrier)(l.as_raw(), 1, g.as_ptr() as *const D3D12_BARRIER_GROUP) }
}

/// The subresources a barrier range names (words 4..6), whole as CopyResource.
fn copy(l: &ID3D12GraphicsCommandList7, dst: &ID3D12Resource, src: &ID3D12Resource, sub: [u64; 3]) {
    let (first, mips_n) = (sub[0] as u32, (sub[0] >> 32) as u32);
    if mips_n == 0 && first == u32::MAX {
        return unsafe { l.CopyResource(dst, src) };
    }
    let d = unsafe { dst.GetDesc() };
    let mips = d.MipLevels as u32;
    let idx: Vec<u32> = if mips_n == 0 {
        vec![first]
    } else {
        // (A slice count of 0 in a ranged barrier taken as one.)
        let (fs, ns) = (sub[1] as u32, ((sub[1] >> 32) as u32).max(1));
        (fs..fs + ns).flat_map(|s| (first..first + mips_n).map(move |m| m + s * mips)).collect()
    };
    let loc = |r: &ID3D12Resource, i: u32| D3D12_TEXTURE_COPY_LOCATION {
        // Not owned: the location borrows the resource for the call.
        pResource: unsafe { std::mem::transmute_copy(r) },
        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: i },
    };
    for i in idx {
        unsafe { l.CopyTextureRegion(&loc(dst, i), 0, 0, 0, &loc(src, i), None) };
    }
}

use D3D12_BARRIER_ACCESS_COPY_DEST as CD;
use D3D12_BARRIER_ACCESS_COPY_SOURCE as CS;
use D3D12_BARRIER_ACCESS_UNORDERED_ACCESS as UA;
use D3D12_BARRIER_LAYOUT_COMMON as LC;
use D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS as LU;
use D3D12_BARRIER_SYNC_ALL as ALL;
use D3D12_BARRIER_SYNC_COPY as COPY;

/// After a batch with a barrier into the unordered or target layout: depth -> twin.
pub(crate) fn enter(l: &ID3D12GraphicsCommandList7, depth: &ID3D12Resource, twin: &ID3D12Resource, sub: [u64; 3]) {
    ENTERED.hit();
    barrier(l, &[entry(twin, (ALL, COPY), (UA, CD), (LU, LC), sub)]);
    copy(l, twin, depth, sub);
    barrier(l, &[entry(twin, (COPY, ALL), (CD, UA), (LC, LU), sub)]);
}

/// Before a batch with a barrier out of the unordered or target layout: twin -> depth.
pub(crate) fn leave(l: &ID3D12GraphicsCommandList7, depth: &ID3D12Resource, twin: &ID3D12Resource, sub: [u64; 3]) {
    LEFT.hit();
    barrier(l, &[entry(twin, (ALL, COPY), (UA, CS), (LU, LC), sub), entry(depth, (COPY, COPY), (CS, CD), (LC, LC), sub)]);
    copy(l, depth, twin, sub);
    barrier(l, &[entry(twin, (COPY, ALL), (CS, UA), (LC, LU), sub)]);
}
