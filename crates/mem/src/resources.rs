//! Resources the game makes over the write-only placeholder area (PLAN section 5, second
//! bullet). Each gets its home at its making, from its own creation flags:
//! - a render target, depth target or shader-written resource goes to an ordinary card heap,
//!   which `gfx` makes (`ResourceHome::Card`; it registers it with `mem::set_home`);
//! - anything else is written by the processor: its range moves onto a GPU upload heap at the
//!   game's own address, so the game's stores land in card memory; the bytes its pages held are
//!   carried over (`ResourceHome::Upload`).
//!
//! A heap lands at the game's address only when the driver gives it a mapping of its own: on
//! WARP that is 64 MiB and up; smaller heaps are cut from memory the driver already holds, and
//! those resources stay in place, counted (`card_small_heaps` gives the card's line).
//!
//! **Theory** (gate 5): pages do not move under a live resource. Every page map or unmap that
//! lands under one is counted; a map into a range now on the card cannot show the page and is a
//! counted stub.

use std::collections::BTreeMap;
use std::sync::Mutex;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::System::Memory::*;

use crate::pages::PAGE;
use crate::MapEvent;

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

struct Live {
    len: usize,
    /// False once the game dropped it: an upload range stays on the card for the next resource there.
    alive: bool,
    /// The upload heap behind it, when it was moved onto the card.
    upload: Option<(ID3D12Heap, ID3D12Resource)>,
}
unsafe impl Send for Live {}

static LIVE: Mutex<BTreeMap<usize, Live>> = Mutex::new(BTreeMap::new());

static MADE: host::Counter = host::Counter::new("mem: placeholder-area resources made");
static TO_CARD: host::Counter = host::Counter::new("mem: placeholder-area resources homed in a card heap (targets, shader-written)");
static TO_UPLOAD: host::Counter = host::Counter::new("mem: placeholder-area resources moved onto GPU upload heaps");
static UPLOAD_FAILED: host::Counter = host::Counter::new("mem: placeholder-area resources the card could not take (stay in place)");
static DROPPED_ON_CARD: host::Counter = host::Counter::new("mem: placeholder-area resources dropped, their range kept on the card");
static SHARED: host::Counter = host::Counter::new("mem: placeholder-area resources sharing addresses with a live one");
static MAPS_UNDER: host::Counter = host::Counter::new("mem: page maps and unmaps under a live placeholder-area resource (theory: 0)");

/// The game made a resource of `len` bytes at `va` with `flags`.
pub fn resource_made(va: u64, len: u64, flags: D3D12_RESOURCE_FLAGS) -> ResourceHome {
    let (va, len) = (va as usize, (len as usize).div_ceil(PAGE) * PAGE);
    match crate::region_at(va) {
        Some(r) if r.what == "write-only placeholder area" && va + len <= r.base + r.size => {}
        _ => return ResourceHome::InPlace,
    }
    MADE.hit();
    {
        let mut live = LIVE.lock().unwrap();
        if let Some((&b, l)) = live.range_mut(..va + len).next_back().filter(|(&b, l)| b + l.len > va) {
            let inside = va >= b && va + len <= b + l.len;
            if !l.alive && inside {
                l.alive = true;
                let (heap, res) = l.upload.clone().unwrap();
                return ResourceHome::Upload { heap, buffer: res, offset: (va - b) as u64 };
            }
            if SHARED.hit() <= 16 {
                host::log!("mem: a resource of {} KiB at {va:#x} shares addresses with the live one at {b:#x} ({} KiB)", len >> 10, l.len >> 10);
            }
            return match &l.upload {
                Some((heap, res)) if inside => ResourceHome::Upload { heap: heap.clone(), buffer: res.clone(), offset: (va - b) as u64 },
                Some(_) => ResourceHome::InPlace,
                None => ResourceHome::Card,
            };
        }
    }
    let targets = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    if flags.0 & targets.0 != 0 {
        TO_CARD.hit();
        LIVE.lock().unwrap().insert(va, Live { len, alive: true, upload: None });
        return ResourceHome::Card;
    }
    match to_upload(va, len) {
        Ok((heap, res)) => {
            TO_UPLOAD.hit();
            crate::set_home(va, len, &res, 0);
            LIVE.lock().unwrap().insert(va, Live { len, alive: true, upload: Some((heap.clone(), res.clone())) });
            ResourceHome::Upload { heap, buffer: res, offset: 0 }
        }
        Err(why) => {
            if UPLOAD_FAILED.hit() <= 16 {
                host::log!("mem: placeholder-area resource of {} KiB at {va:#x} stays in place: {why}", len >> 10);
            }
            LIVE.lock().unwrap().insert(va, Live { len, alive: true, upload: None });
            ResourceHome::InPlace
        }
    }
}

/// The game dropped the resource made at `va`. A range moved onto the card stays there: the
/// driver frees a heap's memory only some time after its last reference goes, so the address
/// cannot be given back at once. The next resource made inside it (the game re-makes its
/// resources at the same addresses at a settings change) gets the same home.
// ponytail: a dropped upload range keeps its card memory until a resource is made there again;
// give it back from a later pass if a count shows dropped ranges piling up.
pub fn resource_released(va: u64) {
    let va = va as usize;
    let mut live = LIVE.lock().unwrap();
    let Some(l) = live.get_mut(&va) else { return };
    if l.upload.is_some() {
        l.alive = false;
        DROPPED_ON_CARD.hit();
    } else {
        let len = l.len;
        live.remove(&va);
        drop(live);
        crate::clear_home(va, len);
    }
}

/// Whether `[va, va+len)` is on the card now (a map there cannot show the game's page).
pub(crate) fn on_card(va: usize, len: usize) -> bool {
    let live = LIVE.lock().unwrap();
    live.range(..va + len).rev().take_while(|(&b, l)| b + l.len > va).any(|(_, l)| l.upload.is_some())
}

/// Count every map or unmap that lands under a live resource.
pub(crate) fn count(ev: &[MapEvent]) {
    let live = LIVE.lock().unwrap();
    if live.is_empty() {
        return;
    }
    for e in ev {
        let (MapEvent::Mapped { va, len, .. } | MapEvent::Unmapped { va, len }) = *e;
        if live.range(..va + len).next_back().is_some_and(|(&b, l)| b + l.len > va && l.alive) {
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
fn to_upload(va: usize, len: usize) -> Result<(ID3D12Heap, ID3D12Resource), String> {
    let dev = crate::card::device0().ok_or("no device yet")?;
    let ty = crate::card::upload_heap_type(&dev);
    if ty != D3D12_HEAP_TYPE_GPU_UPLOAD {
        return Err("no GPU upload heaps on this adapter".into());
    }
    // The pages under it now: (address, section, offset), and their bytes.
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
        // 64 MiB: on WARP smaller heaps are cut from memory the driver already holds (`warp_small_heaps`).
        const BIG: usize = 64 << 20;
        let ph = crate::virtual_alloc(0, 4 * BIG, 0x20402000, 0x23, 0x2404);
        let mut n = 8u64;
        let mut p = vec![0u64; 8];
        assert_eq!(unsafe { crate::allocate_physical_pages(0x280, &mut n, p.as_mut_ptr()) }, 1);
        assert!(crate::map_pages(ph, &p));
        unsafe { *((ph + PAGE + 24) as *mut u64) = 0xcafe };

        // Processor-written: onto a GPU upload heap at the same address, bytes carried.
        let t = std::time::Instant::now();
        let ResourceHome::Upload { heap, buffer, offset } = resource_made(ph as u64, BIG as u64, D3D12_RESOURCE_FLAG_NONE) else { panic!("not moved") };
        println!("moved onto the card in {:.0} ms", t.elapsed().as_secs_f64() * 1e3);
        assert_eq!(offset, 0);
        assert!(unsafe { heap.GetDesc() }.SizeInBytes >= BIG as u64);
        assert_eq!(unsafe { *((ph + PAGE + 24) as *const u64) }, 0xcafe);
        assert_eq!(crate::home(ph as u64).map(|h| h.gpu), Some(unsafe { buffer.GetGPUVirtualAddress() }));
        assert_eq!(crate::page_at(ph), None, "the game's pages are gone from the range");
        // A second resource inside it shares its home.
        assert!(matches!(resource_made((ph + PAGE) as u64, 100, D3D12_RESOURCE_FLAG_NONE), ResourceHome::Upload { offset: 0x10000, .. }));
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
        resource_released(ph as u64);
        assert!(on_card(ph, PAGE));
        assert!(matches!(resource_made(ph as u64, BIG as u64, D3D12_RESOURCE_FLAG_NONE), ResourceHome::Upload { offset: 0, .. }));
        assert_eq!(unsafe { *((ph + PAGE + 24) as *const u64) }, 0xcafe);
        // A dropped target leaves no trace.
        resource_released((ph + 2 * BIG) as u64);
        assert!(!on_card(ph + 2 * BIG, PAGE));
        assert!(matches!(resource_made(0x1234_0000, PAGE as u64, D3D12_RESOURCE_FLAG_NONE), ResourceHome::InPlace));
    }
}
