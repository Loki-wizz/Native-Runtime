//! Resources the game makes over the write-only placeholder area (PLAN section 5, second
//! bullet). Each gets its home at its making, from its own creation flags:
//! - a render target, depth target or shader-written resource goes to an ordinary card heap,
//!   which `gfx` makes (`ResourceHome::Card`; it registers it with `mem::set_home`);
//! - anything else is written by the processor. The area moves onto the card in pieces: the
//!   first processor-written resource in a piece moves the whole piece onto one GPU upload heap
//!   mapped at the game's own address, the pages' bytes carried over, and every later resource
//!   in the piece is a sub-range of it (`ResourceHome::Upload`). The orchestrator's decision
//!   (2026-11-27): small resources do not stay in PC memory read over the bus, and a heap lands
//!   at a chosen address from 32 MiB (card probe `card_small_heaps`: 24 MiB and less are cut
//!   from memory the driver already holds; 32, 48, 64 and 256 MiB land in their hole).
//!
//! **Theory** (gate 5): pages do not move under a live resource or a moved piece. Counted: page
//! maps and unmaps under a live resource; page maps into a moved piece (a stub: the page cannot
//! show there); pieces moved and bytes carried.

use std::collections::BTreeMap;
use std::sync::Mutex;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::System::Memory::*;

use crate::pages::PAGE;
use crate::MapEvent;

/// The pieces the placeholder area moves onto the card in, from the start of its region.
pub(crate) const PIECE: usize = 32 << 20;

#[derive(Clone, Debug)]
pub enum ResourceHome {
    /// Make it in an ordinary card heap and register it with `mem::set_home`.
    Card,
    /// It lives in this GPU upload heap from `offset` (textures may be placed in it), seen
    /// whole by `buffer`; the game's address shows the same bytes.
    Upload { heap: ID3D12Heap, buffer: ID3D12Resource, offset: u64 },
    /// Not in the placeholder area (or the card could not take it): its home is `mem::home`.
    InPlace,
}

/// A piece of a split resource (`resource_spans`): `len` bytes from `offset` in the game's resource.
#[derive(Clone, Debug)]
pub struct Span {
    pub offset: u64,
    pub len: u64,
    /// `InPlace` (PC memory, `mem::home`; chunks of the tables and constants: `mem::ring_home`)
    /// or `Card` (shader-written only: gfx makes a default-heap resource and registers it).
    pub home: ResourceHome,
}

/// The graphics heap's write-combined part on a card-only heap: right only if the processor
/// never touches it (exe: X-366..X-373 infer so; `watch` checks it). Off: coherent PC memory.
const PARTS_ON_CARD: bool = false;

static SPLIT: host::Counter = host::Counter::new("mem: game resources split over several parts");

/// One game resource laid over several parts of ours with different homes (the graphics heap's
/// device resource over its tables-and-constants, write-combined and cached parts), for `gfx`
/// when `resource_made` answers `InPlace`: one resource per span behind the one game object,
/// views and binds resolved by offset. Every part stays PC memory, read and written by both
/// sides as on the console (the tables and constants' chunks reach the card through the ring).
/// The cached part is processor-written every frame (exe: X-366..X-373), so it stays processor-
/// visible; the write-combined part may be card-only, which one watched run settles
/// (`PARTS_ON_CARD`, `VICTORY_MEM_WATCH`, request B-04). `None` when the range lies in one part (or is not all ours).
/// Spans are in address order and cover the range.
pub fn resource_spans(va: u64, len: u64) -> Option<Vec<Span>> {
    let (va, len) = (va as usize, len as usize);
    // One home already covers it (the graphics heap laid out by address): nothing to split.
    if crate::state().pages.view_at(va).is_some_and(|(_, _, left)| left >= len) {
        return None;
    }
    let mut parts: Vec<crate::Region> = crate::regions().into_iter().filter(|r| r.home == crate::Home::Part && r.base < va + len && r.base + r.size > va).collect();
    if parts.len() < 2 {
        return None;
    }
    parts.sort_by_key(|r| r.base);
    let mut at = va;
    let mut spans = Vec::new();
    for r in &parts {
        if r.base > at {
            return None; // a gap no part of ours covers
        }
        let end = (r.base + r.size).min(va + len);
        let on_card = PARTS_ON_CARD && r.what == "graphics heap part (write-combined)";
        let home = if on_card { ResourceHome::Card } else { ResourceHome::InPlace };
        spans.push(Span { offset: (at - va) as u64, len: (end - at) as u64, home });
        at = end;
    }
    if at < va + len {
        return None;
    }
    SPLIT.hit();
    host::log!(
        "mem: a resource of {} KiB at {va:#x} split over {} parts: {}",
        len >> 10,
        spans.len(),
        spans.iter().map(|s| format!("+{:#x} {} KiB {}", s.offset, s.len >> 10, if matches!(s.home, ResourceHome::Card) { "card" } else { "in place" })).collect::<Vec<_>>().join(", ")
    );
    Some(spans)
}

struct Piece {
    len: usize,
    heap: ID3D12Heap,
    buffer: ID3D12Resource,
}
unsafe impl Send for Piece {}

/// Live resources: base -> (length, a target with a card resource of gfx's).
static LIVE: Mutex<BTreeMap<usize, (usize, bool)>> = Mutex::new(BTreeMap::new());
/// Pieces moved onto the card: base -> piece. They stay for the game's run.
static PIECES: Mutex<BTreeMap<usize, Piece>> = Mutex::new(BTreeMap::new());

/// Bytes of the placeholder area now on GPU upload heaps.
pub(crate) fn piece_bytes() -> usize {
    PIECES.lock().unwrap().values().map(|p| p.len).sum()
}

/// The pieces' processor addresses and lengths (each is mapped at the game's own address).
pub(crate) fn piece_ranges() -> Vec<(usize, usize)> {
    PIECES.lock().unwrap().iter().map(|(&lo, p)| (lo, p.len)).collect()
}

static MADE: host::Counter = host::Counter::new("mem: placeholder-area resources made");
static TO_CARD: host::Counter = host::Counter::new("mem: placeholder-area resources homed in a card heap (targets, shader-written)");
static IN_PIECE: host::Counter = host::Counter::new("mem: placeholder-area resources homed in a piece on the card");
static PIECES_MOVED: host::Counter = host::Counter::new("mem: placeholder-area pieces moved onto GPU upload heaps");
pub(crate) static BYTES_CARRIED: host::Counter = host::Counter::new("mem: placeholder-area bytes carried onto the card");
static UPLOAD_FAILED: host::Counter = host::Counter::new("mem: placeholder-area pieces the card could not take (resources stay in place)");
static STRADDLES: host::Counter = host::Counter::new("mem: placeholder-area resources reaching past a moved piece (stay in place)");
static SHARED: host::Counter = host::Counter::new("mem: placeholder-area resources sharing addresses with a live one");
static MAPS_UNDER: host::Counter = host::Counter::new("mem: page maps and unmaps under a live placeholder-area resource (theory: 0)");

fn piece_home(p: &Piece, base: usize, va: usize) -> ResourceHome {
    ResourceHome::Upload { heap: p.heap.clone(), buffer: p.buffer.clone(), offset: (va - base) as u64 }
}

/// The game made a resource of `len` bytes at `va` with `flags`.
pub fn resource_made(va: u64, len: u64, flags: D3D12_RESOURCE_FLAGS) -> ResourceHome {
    let (va, len) = (va as usize, (len as usize).div_ceil(PAGE) * PAGE);
    let r = match crate::region_at(va) {
        Some(r) if r.what == "write-only placeholder area" && va + len <= r.base + r.size => r,
        _ => {
            // Whole inside a range already on the card (the graphics heap's one buffer): its home.
            let pieces = PIECES.lock().unwrap();
            return match pieces.range(..=va).next_back().filter(|(&b, p)| va + len <= b + p.len) {
                Some((&b, p)) => {
                    IN_PIECE.hit();
                    piece_home(p, b, va)
                }
                None => ResourceHome::InPlace,
            };
        }
    };
    MADE.hit();
    let targets = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    let target = flags.0 & targets.0 != 0;
    {
        let mut live = LIVE.lock().unwrap();
        if let Some((&b, &(l, _))) = live.range(..va + len).next_back().filter(|(&b, &(l, _))| b + l > va) {
            if SHARED.hit() <= 16 {
                host::log!("mem: a resource of {} KiB at {va:#x} shares addresses with the live one at {b:#x} ({} KiB)", len >> 10, l >> 10);
            }
        }
        live.insert(va, (len, target));
    }
    if target {
        TO_CARD.hit();
        return ResourceHome::Card;
    }
    // In a piece already on the card?
    {
        let pieces = PIECES.lock().unwrap();
        if let Some((&b, p)) = pieces.range(..=va).next_back().filter(|(&b, p)| va < b + p.len) {
            if va + len <= b + p.len {
                IN_PIECE.hit();
                return piece_home(p, b, va);
            }
        }
        if pieces.range(va..va + len).next().is_some() || pieces.range(..va).next_back().is_some_and(|(&b, p)| b + p.len > va) {
            STRADDLES.hit();
            host::stub!("mem: a placeholder-area resource reaches past a moved piece (stays in place)");
            return ResourceHome::InPlace;
        }
    }
    // Move the pieces it touches, as one heap.
    let lo = r.base + (va - r.base) / PIECE * PIECE;
    let hi = (r.base + (va + len - r.base).div_ceil(PIECE) * PIECE).min(r.base + r.size);
    match to_upload(lo, hi - lo) {
        Ok((heap, buffer)) => {
            PIECES_MOVED.hit();
            IN_PIECE.hit();
            crate::set_home(lo, hi - lo, &buffer, 0);
            let p = Piece { len: hi - lo, heap, buffer };
            let home = piece_home(&p, lo, va);
            PIECES.lock().unwrap().insert(lo, p);
            home
        }
        Err(why) => {
            if UPLOAD_FAILED.hit() <= 16 {
                host::log!("mem: placeholder-area piece of {} MiB at {lo:#x} stays in place: {why}", (hi - lo) >> 20);
            }
            ResourceHome::InPlace
        }
    }
}

/// The game dropped the resource made at `va`. A moved piece stays on the card (the driver
/// frees a heap's memory only some time after its last reference goes, and the game re-makes
/// its resources at the same addresses), so only the resource's own record goes; for a target,
/// gfx's registered home goes too (release gfx's resource first).
pub fn resource_released(va: u64) {
    let va = va as usize;
    let gone = LIVE.lock().unwrap().remove(&va);
    if let Some((_, true)) = gone {
        crate::homes::clear_home_at(va);
    }
}

/// Whether `[va, va+len)` touches a piece on the card (a map there cannot show the game's page).
pub(crate) fn on_card(va: usize, len: usize) -> bool {
    let pieces = PIECES.lock().unwrap();
    pieces.range(..va + len).next_back().is_some_and(|(&b, p)| b + p.len > va)
}

/// Count every map or unmap that lands under a live resource.
pub(crate) fn count(ev: &[MapEvent]) {
    let live = LIVE.lock().unwrap();
    if live.is_empty() {
        return;
    }
    for e in ev {
        let (MapEvent::Mapped { va, len, .. } | MapEvent::Unmapped { va, len }) = *e;
        if live.range(..va + len).next_back().is_some_and(|(&b, &(l, _))| b + l > va) {
            MAPS_UNDER.hit();
        }
    }
}

/// Release every placeholder piece in `[va, va+len)` (the game's unmapped pages leave the range
/// cut into pieces), cutting the pieces that reach outside it first.
fn free_range(va: usize, len: usize) {
    let end = va + len;
    let mut at = va;
    while at < end {
        let mut m = MEMORY_BASIC_INFORMATION::default();
        if unsafe { VirtualQuery(Some(at as _), &mut m, size_of::<MEMORY_BASIC_INFORMATION>()) } == 0 {
            break;
        }
        let (piece, piece_end) = (m.AllocationBase as usize, at + m.RegionSize);
        if piece < at {
            crate::pages::split(at, piece_end - at);
        }
        if piece_end > end {
            crate::pages::split(at, end - at);
        }
        crate::card::release(at);
        at = piece_end.min(end);
    }
}

/// Move `[va, va+len)` of a placeholder onto a GPU upload heap mapped at `va`, its bytes carried.
/// Once the graphics heap's last three parts are all mapped, the one buffer the game reads them
/// through (exe: X-416) moves onto one GPU upload heap at the game's own address, bytes carried,
/// as a placeholder piece does: the processor's writes land in card memory and the card reads it
/// there, with no copy per frame. This is the default (the owner's word: card memory, not PC
/// memory); `VICTORY_MEM_GRAPHICS_HEAP_ON_CARD=0` is the fallback that leaves it in PC memory.
/// The card takes a heap at a chosen address below 4 GiB (`card_low_heap`). Once; a refusal is
/// counted and stays in place.
pub(crate) fn graphics_heap_mapped() {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    static DONE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if DONE.load(std::sync::atomic::Ordering::Acquire) || !*ON.get_or_init(|| std::env::var("VICTORY_MEM_GRAPHICS_HEAP_ON_CARD").as_deref() != Ok("0")) {
        return;
    }
    if crate::card::device0().is_none() {
        return; // before the device: `attach_device` calls this again
    }
    let regions = crate::regions();
    let part = |what: &str| regions.iter().find(|r| r.what == what).cloned();
    let (Some(t), Some(c)) = (part("graphics heap part (tables and constants)"), part("graphics heap part (cached)")) else { return };
    let (lo, hi) = (t.base, c.base + c.size);
    if crate::state().pages.mapped_bytes_in(lo, hi - lo) != hi - lo || DONE.swap(true, std::sync::atomic::Ordering::AcqRel) {
        return;
    }
    let t0 = std::time::Instant::now();
    match to_upload(lo, hi - lo) {
        Ok((heap, buffer)) => {
            crate::set_home(lo, hi - lo, &buffer, 0);
            PIECES.lock().unwrap().insert(lo, Piece { len: hi - lo, heap, buffer });
            GRAPHICS_HEAP_ON_CARD.hit();
            host::log!("mem: the graphics heap's {} MiB at {lo:#x} moved onto a GPU upload heap at the game's address in {:.0} ms", (hi - lo) >> 20, t0.elapsed().as_secs_f64() * 1e3);
        }
        Err(why) => {
            GRAPHICS_HEAP_REFUSED.hit();
            host::log!("mem: the graphics heap's {} MiB at {lo:#x} stays in place: {why}", (hi - lo) >> 20)
        }
    }
}

static GRAPHICS_HEAP_REFUSED: host::Counter = host::Counter::new("mem: the graphics heap's one buffer REFUSED by the card, left in PC memory (slow form)");
static GRAPHICS_HEAP_ON_CARD: host::Counter = host::Counter::new("mem: the graphics heap's one buffer moved onto a GPU upload heap");

fn to_upload(va: usize, len: usize) -> Result<(ID3D12Heap, ID3D12Resource), String> {
    let dev = crate::card::device0().ok_or("no device yet")?;
    let ty = crate::card::upload_heap_type(&dev);
    if ty != D3D12_HEAP_TYPE_GPU_UPLOAD {
        return Err("no GPU upload heaps on this adapter".into());
    }
    // The pages under it now: (address, section, offset), and their bytes.
    crate::watch::moving(va, len);
    let mut ev = Vec::new();
    let carried: Vec<(usize, usize, u64, Vec<u8>)> = {
        let mut s = crate::state();
        let c = (0..len / PAGE)
            .filter_map(|i| {
                let at = va + i * PAGE;
                let (sec, off) = s.pages.page_at(at)?;
                Some((at, sec, off, unsafe { std::slice::from_raw_parts(at as *const u8, PAGE) }.to_vec()))
            })
            .collect();
        s.pages.unmap(va, len, &mut ev);
        c
    };
    crate::fire(ev);
    // The range out of the placeholder, then free, then the only hole of its size.
    free_range(va, len);
    let fenced = crate::card::fence(len, va, len);
    let made = crate::card::make_heap(&dev, ty, len, D3D12_HEAP_FLAG_NONE);
    for f in fenced {
        crate::card::release(f);
    }
    match made {
        Ok((heap, res, p, _)) if p == va => {
            for (at, .., b) in &carried {
                unsafe { std::ptr::copy_nonoverlapping(b.as_ptr(), *at as *mut u8, PAGE) };
            }
            if !carried.is_empty() {
                BYTES_CARRIED.add((carried.len() * PAGE) as u64);
            }
            crate::watch::moved(va, len);
            Ok((heap, res))
        }
        other => {
            let why = match other {
                Ok((.., p, _)) => format!("the heap mapped at {p:#x}"),
                Err(e) => e.to_string(),
            };
            // Back to a placeholder with the same pages.
            let back = unsafe { VirtualAlloc2(None, Some(va as _), len, MEM_RESERVE | MEM_RESERVE_PLACEHOLDER, PAGE_NOACCESS.0, None) as usize };
            if back != va {
                host::log!("mem: the placeholder at {va:#x} could not be taken back: {why}");
                host::stop!("mem: a placeholder-area range lost its address");
            }
            let mut ev = Vec::new();
            {
                let mut s = crate::state();
                for &(at, sec, off, _) in &carried {
                    s.pages.map_run(at, PAGE, sec, off, &mut ev);
                }
            }
            crate::fire(ev);
            Err(why)
        }
    }
}

#[cfg(test)]
mod probe {
    //! Fences the address space, so it runs alone: `cargo test -p mem --lib resources::probe -- --ignored --test-threads=1 --nocapture`.
    use super::*;
    use crate::{MAPS_UNDER_CARD, PAGE};
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
    use windows::Win32::Graphics::Dxgi::*;

    /// The graphics heap's one buffer onto a GPU upload heap at the game's address (switch on):
    /// a small graphics heap below 4 GiB, its parts mapped out of order, markers carried.
    #[test]
    #[ignore]
    fn warp_graphics_heap_on_card() {
        unsafe { std::env::set_var("VICTORY_MEM_GRAPHICS_HEAP_ON_CARD", "1") };
        let dev: ID3D12Device = unsafe {
            let f: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).unwrap();
            let mut d: Option<ID3D12Device> = None;
            D3D12CreateDevice(&f.EnumWarpAdapter::<IDXGIAdapter>().unwrap(), D3D_FEATURE_LEVEL_11_0, &mut d).unwrap();
            d.unwrap()
        };
        crate::attach_device(&dev);
        const M: usize = 1 << 20;
        let gh = crate::virtual_alloc(0, 48 * M, 0x42000, 0x7, 0x1);
        assert!(gh != 0 && gh + 48 * M <= 1 << 32);
        for (at, len) in [(0, 8 * M), (8 * M, 8 * M), (16 * M, 16 * M)] {
            assert!(crate::pages::split(gh + at, len));
        }
        let parts = [(0, 8 * M, 0x1004), (8 * M, 8 * M, 0x8404), (16 * M, 16 * M, 0x2404), (32 * M, 16 * M, 0x2004)];
        for &(at, len, p) in &parts {
            assert_eq!(crate::virtual_alloc(gh + at, len, 0x20406000, 0x27, p), gh + at);
        }
        let mut n = (48 * M / PAGE) as u64;
        let mut pg = vec![0u64; n as usize];
        assert_eq!(unsafe { crate::allocate_physical_pages(0x280, &mut n, pg.as_mut_ptr()) }, 1);
        // The game's order: cached, write-combined, the first part, then the tables last.
        let mut used = 0;
        for i in [3, 2, 0, 1] {
            let (at, len, _) = parts[i];
            let k = len / PAGE;
            if i == 1 {
                unsafe { *((gh + 32 * M + 8) as *mut u64) = 0xcafe }; // written before the move
            }
            assert!(crate::map_pages(gh + at, &pg[used..used + k]));
            used += k;
        }
        let h = crate::home((gh + 8 * M) as u64).expect("a home");
        assert_eq!(h.contiguous, 40 * M as u64, "one buffer over the last three parts");
        assert_eq!(unsafe { h.resource.GetDesc() }.Width, 40 * M as u64);
        assert_eq!(GRAPHICS_HEAP_ON_CARD.get(), 1, "moved");
        assert_eq!(unsafe { *((gh + 32 * M + 8) as *const u64) }, 0xcafe, "bytes carried");
        assert_eq!(crate::home((gh + 32 * M + 8) as u64).map(|x| x.offset), Some(24 * M as u64 + 8));
        assert!(crate::home(gh as u64).is_some_and(|x| x.contiguous == 8 * M as u64), "the first part stays in place");
    }

    #[test]
    #[ignore]
    fn warp_resources() {
        let dev: ID3D12Device = unsafe {
            let f: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).unwrap();
            let mut d: Option<ID3D12Device> = None;
            D3D12CreateDevice(&f.EnumWarpAdapter::<IDXGIAdapter>().unwrap(), D3D_FEATURE_LEVEL_11_0, &mut d).unwrap();
            d.unwrap()
        };
        crate::attach_device(&dev);
        // 32 MiB: smaller heaps are cut from memory the driver already holds (`card_small_heaps`, WARP alike).
        const BIG: usize = 32 << 20;
        let ph = crate::virtual_alloc(0, 4 * BIG, 0x20402000, 0x23, 0x2404);
        let mut n = 8u64;
        let mut p = vec![0u64; 8];
        assert_eq!(unsafe { crate::allocate_physical_pages(0x280, &mut n, p.as_mut_ptr()) }, 1);
        assert!(crate::map_pages(ph, &p));
        unsafe { *((ph + PAGE + 24) as *mut u64) = 0xcafe };

        // A small processor-written resource moves its whole piece onto the card, bytes carried.
        assert_eq!(PIECE, BIG);
        let (moved, carried) = (PIECES_MOVED.get(), BYTES_CARRIED.get());
        let t = std::time::Instant::now();
        let ResourceHome::Upload { heap, buffer, offset } = resource_made((ph + PAGE) as u64, 2 * PAGE as u64, D3D12_RESOURCE_FLAG_NONE) else { panic!("not moved") };
        println!("piece moved onto the card in {:.0} ms", t.elapsed().as_secs_f64() * 1e3);
        assert_eq!(offset, PAGE as u64);
        assert_eq!(unsafe { heap.GetDesc() }.SizeInBytes, BIG as u64);
        assert_eq!((PIECES_MOVED.get(), BYTES_CARRIED.get()), (moved + 1, carried + 8 * PAGE as u64));
        assert_eq!(unsafe { *((ph + PAGE + 24) as *const u64) }, 0xcafe);
        assert_eq!(crate::home(ph as u64).map(|h| h.gpu), Some(unsafe { buffer.GetGPUVirtualAddress() }));
        assert_eq!(crate::page_at(ph), None, "the game's pages are gone from the piece");
        // A later resource in the piece is a sub-range of it: no new heap.
        assert!(matches!(resource_made((ph + 5 * PAGE) as u64, 100, D3D12_RESOURCE_FLAG_NONE), ResourceHome::Upload { offset: 0x50000, .. }));
        assert_eq!(PIECES_MOVED.get(), moved + 1);
        drop((heap, buffer));
        // A map into it cannot show the page: counted.
        let before = MAPS_UNDER_CARD.get();
        assert!(crate::map_pages(ph, &p[..1]));
        assert_eq!(MAPS_UNDER_CARD.get(), before + 1);

        // A render target: an ordinary card heap (gfx's); a map under it is counted.
        assert!(matches!(resource_made((ph + 2 * BIG) as u64, PAGE as u64, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET), ResourceHome::Card));
        let before = MAPS_UNDER.get();
        assert!(crate::map_pages(ph + 2 * BIG, &p[2..3]));
        assert_eq!(MAPS_UNDER.get(), before + 1, "the map under the target");

        // Dropped: the range stays on the card, and the resource made there again gets it back.
        resource_released((ph + PAGE) as u64);
        assert!(on_card(ph, PAGE));
        assert!(matches!(resource_made((ph + PAGE) as u64, 2 * PAGE as u64, D3D12_RESOURCE_FLAG_NONE), ResourceHome::Upload { offset: 0x10000, .. }));
        assert_eq!(unsafe { *((ph + PAGE + 24) as *const u64) }, 0xcafe);
        // A dropped target leaves no trace.
        resource_released((ph + 2 * BIG) as u64);
        assert!(!on_card(ph + 2 * BIG, PAGE));
        assert!(matches!(resource_made(0x1234_0000, PAGE as u64, D3D12_RESOURCE_FLAG_NONE), ResourceHome::InPlace));
    }
}
