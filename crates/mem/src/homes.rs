//! Where the card reads a game GPU address: the Direct3D 12 buffer and offset holding its bytes.
//!
//! A game GPU address is the processor address of the same bytes. Each region's home is found at
//! the first lookup and kept:
//! - homes registered by a higher crate (`set_home`: e.g. `stream`'s card copy at arrival, or a
//!   `gfx` resource made over the placeholder area) come first;
//! - the write-only pool: its GPU upload heaps;
//! - the slow form, every bind counted (`home_for`): a commit's PC memory opened as a heap
//!   (`OpenExistingHeapFromAddress`), or a placeholder page's section opened as a heap
//!   (`OpenExistingHeapFromFileMapping`), each with one buffer over it (a section's home runs
//!   only as far as the view, `contiguous`). By kind: the coherent pools are read-back memory
//!   (the card writes, the processor reads); anything else here is a gap, named by its count.

use std::collections::{BTreeMap, HashMap};
use std::sync::Mutex;
use windows::core::Interface;
use windows::Win32::Graphics::Direct3D12::*;

use crate::Home;

/// The home of a game GPU address.
#[derive(Clone, Debug)]
pub struct GpuHome {
    /// A buffer over the home.
    pub resource: ID3D12Resource,
    /// The byte offset of the address in `resource`.
    pub offset: u64,
    /// The real GPU address the card reads it at (`resource`'s address + `offset`); 0 for a texture.
    pub gpu: u64,
    /// Bytes from the address that stay contiguous in this home.
    pub contiguous: u64,
}

struct Res(ID3D12Resource);
unsafe impl Send for Res {}

#[derive(Default)]
struct Homes {
    /// Registered by higher crates: va -> (len, buffer, offset in it).
    set: BTreeMap<usize, (usize, Res, u64)>,
    /// Commits opened as heaps for the card (slow form), by region base.
    regions: HashMap<usize, Res>,
    /// Sections opened as heaps, by section id.
    sections: HashMap<usize, Res>,
}

static HOMES: Mutex<Option<Homes>> = Mutex::new(None);
static NO_HOME: host::Counter = host::Counter::new("mem: GPU addresses with no home");
static NO_DEVICE: host::Counter = host::Counter::new("mem: GPU homes asked before the device");
static OPENED: host::Counter = host::Counter::new("mem: PC memory opened as a Direct3D 12 heap for the card (slow form)");
static SLOW_BINDS: host::Counter = host::Counter::new("mem: card bound PC memory (slow form), every bind");

/// How the card uses a bind, for the slow-form count (`home_for`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Access {
    /// Shader reads, vertex and index buffers, copy sources.
    Read,
    /// Unordered access, copy destinations, render targets.
    Write,
    /// The caller did not say (`home`).
    Unknown,
}

/// Binds the card made into PC memory, by region class and access (read, write, unknown).
static SLOW: [[std::sync::atomic::AtomicU64; 3]; 32] = [const { [const { std::sync::atomic::AtomicU64::new(0) }; 3] }; 32];

fn slow_bind(what: &'static str, a: Access) {
    SLOW_BINDS.hit();
    let k = crate::class_index(what);
    SLOW[k.min(31)][a as usize].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// The slow-form binds so far, by class: "class reads r, writes w, unknown u; ..." (empty: none).
pub fn slow_line() -> String {
    let mut out = Vec::new();
    for (k, c) in SLOW.iter().enumerate() {
        let n: Vec<u64> = c.iter().map(|x| x.load(std::sync::atomic::Ordering::Relaxed)).collect();
        if n.iter().any(|&x| x > 0) {
            out.push(format!("{} reads {}, writes {}, unknown {}", crate::class_name(k), n[0], n[1], n[2]));
        }
    }
    out.join("; ")
}
static OPEN_FAILED: host::Counter = host::Counter::new("mem: PC memory refused as a Direct3D 12 heap");

/// Register `[va, va+len)` as living in `resource` from `offset`. Replaces anything registered there.
pub fn set_home(va: usize, len: usize, resource: &ID3D12Resource, offset: u64) {
    let mut g = HOMES.lock().unwrap();
    let h = g.get_or_insert_with(Default::default);
    h.set.retain(|&b, (l, ..)| b + *l <= va || b >= va + len);
    h.set.insert(va, (len, Res(resource.clone()), offset));
}

/// Forget registered homes starting inside `[va, va+len)` (an unmap, a release).
pub fn clear_home(va: usize, len: usize) {
    if let Some(h) = HOMES.lock().unwrap().as_mut() {
        h.set.retain(|&b, _| b < va || b >= va + len);
    }
}

/// Forget the registered home that starts exactly at `va`.
pub(crate) fn clear_home_at(va: usize) {
    if let Some(h) = HOMES.lock().unwrap().as_mut() {
        h.set.remove(&va);
    }
}

/// The home of game GPU address `game`, or `None` (counted).
pub fn home(game: u64) -> Option<GpuHome> {
    home_for(game, Access::Unknown)
}

/// The home of game GPU address `game` for a bind of the given access. A home in PC memory is the
/// slow form: every such bind is counted by class and access (`slow_line`), so a run proves zero.
pub fn home_for(game: u64, access: Access) -> Option<GpuHome> {
    let va = game as usize;
    let found = find(va, access);
    if found.is_none() {
        NO_HOME.hit();
    }
    found
}

/// The real GPU address the card reads game GPU address `game` at (the shape `rt` asks for).
pub fn gpu_address(game: u64) -> Option<u64> {
    home(game).map(|h| h.gpu)
}

fn at(r: &ID3D12Resource, offset: u64, contiguous: u64) -> GpuHome {
    // A texture registered as a home has no GPU address (asking makes the debug layer warn).
    let buffer = unsafe { r.GetDesc() }.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER;
    let gpu = if buffer { (unsafe { r.GetGPUVirtualAddress() }) + offset } else { 0 };
    GpuHome { resource: r.clone(), offset, gpu, contiguous }
}

fn find(va: usize, access: Access) -> Option<GpuHome> {
    {
        let g = HOMES.lock().unwrap();
        if let Some((&b, (len, r, off))) = g.as_ref().and_then(|h| h.set.range(..=va).next_back()) {
            if va < b + len {
                return Some(at(&r.0, off + (va - b) as u64, (b + len - va) as u64));
            }
        }
    }
    for (b, _, r) in crate::write_only_heaps() {
        let len = unsafe { r.GetDesc().Width } as usize;
        if va >= b && va < b + len {
            return Some(at(&r, (va - b) as u64, (b + len - va) as u64));
        }
    }
    let region = crate::region_at(va)?;
    let Some(dev) = crate::card::device() else {
        NO_DEVICE.hit();
        return None;
    };
    slow_bind(region.what, access);
    match region.home {
        Home::Plain | Home::WriteOnlyPool => {
            let r = opened(|h| &mut h.regions, region.base, || unsafe { dev.OpenExistingHeapFromAddress::<ID3D12Heap>(region.base as _) }, region.size as u64, &dev)?;
            Some(at(&r, (va - region.base) as u64, (region.base + region.size - va) as u64))
        }
        Home::Placeholder | Home::Part => {
            let (sec, off, left) = crate::state().pages.view_at(va)?;
            let (handle, pages) = {
                let s = crate::state();
                (s.pages.section_handle(sec)?, s.pages.section_pages(sec)?)
            };
            let r = opened(|h| &mut h.sections, sec, || unsafe { dev.OpenExistingHeapFromFileMapping::<ID3D12Heap>(handle) }, pages * crate::PAGE as u64, &dev)?;
            Some(at(&r, off, left as u64))
        }
    }
}

/// Homes made over `[va, va+len)`: registered ones overlapping it, and sections opened for the
/// card that show there. A move onto the card checks this is 0 (they would go stale).
pub(crate) fn homes_over(va: usize, len: usize) -> usize {
    let (set, opened): (usize, Vec<usize>) = {
        let g = HOMES.lock().unwrap();
        let Some(h) = g.as_ref() else { return 0 };
        (h.set.iter().filter(|(&b, (l, ..))| b < va + len && b + l > va).count(), h.sections.keys().copied().collect())
    };
    let s = crate::state();
    let secs = s.pages.views_in(va, va + len).iter().filter(|(v, _)| s.pages.view_at(*v).is_some_and(|(sec, ..)| opened.contains(&sec))).count();
    set + secs
}

/// The buffer over an opened heap, opening it at the first ask.
fn opened(
    map: fn(&mut Homes) -> &mut HashMap<usize, Res>,
    key: usize,
    open: impl FnOnce() -> windows::core::Result<ID3D12Heap>,
    size: u64,
    dev: &ID3D12Device3,
) -> Option<ID3D12Resource> {
    let mut g = HOMES.lock().unwrap();
    let h = g.get_or_insert_with(Default::default);
    if let Some(r) = map(h).get(&key) {
        return Some(r.0.clone());
    }
    let made = open().and_then(|heap| buffer_over(dev, &heap, size));
    match made {
        Ok(r) => {
            OPENED.hit();
            map(h).insert(key, Res(r.clone()));
            Some(r)
        }
        Err(e) => {
            if OPEN_FAILED.hit() <= 16 {
                host::log!("mem: {} MiB of PC memory refused as a Direct3D 12 heap: {e}", size >> 20);
            }
            None
        }
    }
}

fn buffer_over(dev: &ID3D12Device3, heap: &ID3D12Heap, size: u64) -> windows::core::Result<ID3D12Resource> {
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: size,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        // A heap opened over PC memory is a cross-adapter heap; the card also writes some of it.
        Flags: D3D12_RESOURCE_FLAG_ALLOW_CROSS_ADAPTER | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..Default::default()
    };
    let mut r: Option<ID3D12Resource> = None;
    unsafe { dev.cast::<ID3D12Device>()?.CreatePlacedResource(heap, 0, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut r)? };
    Ok(r.unwrap())
}
