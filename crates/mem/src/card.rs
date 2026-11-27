//! The write-only pool's home (PLAN section 5, first bullet).
//!
//! The game takes its pool at boot and keeps whatever address it is given. That boot runs from
//! the first C++ static initializer, long before the game creates its device (exe: X-77), and
//! calls D3D12ConfigureVirtualMemoryX just before the pools (X-74). So unless `gfx` makes the real
//! device at that call, a stand-in must hold the address first. So the address is chosen
//! at the call, at the top of the window [4 GiB, 2^37) on the 2 MiB line, and PC memory stands
//! there until `gfx` hands down the device. Then the pool moves onto processor-writable card
//! heaps (GPU upload heaps) mapped end to end at that same address: every other free range large
//! enough to take a heap is reserved for the moment of the mapping (the fence), so the driver's
//! only choice is ours. Bytes the game wrote meanwhile are carried over once. If the card cannot
//! give that (no GPU upload heaps, or a mapping elsewhere), the pool stays in PC memory, counted
//! and logged.

use std::sync::Mutex;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::System::Memory::*;
use windows::Win32::System::SystemInformation::{GetSystemInfo, SYSTEM_INFO};

/// The window the pool lives in: below 2^37 two card heaps map end to end (PROBES, "Pool as two heaps").
pub const WINDOW: (usize, usize) = (1 << 32, 1 << 37);
const LINE: usize = 2 << 20;
/// One processor-writable card allocation stays card memory up to about 2,150 MB on this card
/// (PROBES C, size sweep): a real limit of the card, so the pool is split into heaps of at most 2 GiB.
const MAX_HEAP: usize = 2 << 30;

static ON_CARD: host::Counter = host::Counter::new("mem: write-only pool moved onto GPU upload heaps (card memory)");
static ON_UPLOAD: host::Counter = host::Counter::new("mem: write-only pool moved onto upload heaps in PC memory (no GPU upload heaps)");
static STAYS_PC: host::Counter = host::Counter::new("mem: write-only pool stays in PC memory (card heaps not placed)");
static CARRIED: host::Counter = host::Counter::new("mem: write-only pool 64 KiB blocks carried over to the card");

struct Dev(ID3D12Device);
unsafe impl Send for Dev {}

struct Heaps(Vec<(usize, ID3D12Heap, ID3D12Resource)>);
unsafe impl Send for Heaps {}

struct Pool {
    base: usize,
    size: usize,
    heaps: Heaps,
    card: bool,
}

static DEVICE: Mutex<Option<Dev>> = Mutex::new(None);
static POOL: Mutex<Option<Pool>> = Mutex::new(None);

/// The game's write-only pool request: an address at the top of the window. With the device
/// already handed down the pool goes straight onto the card; else PC memory stands there for now.
pub(crate) fn write_only_pool(size: usize) -> usize {
    let size = size.div_ceil(LINE) * LINE;
    let mut pool = POOL.lock().unwrap();
    if pool.is_some() {
        host::stop!("mem: a second write-only pool");
    }
    let mut req = MEM_ADDRESS_REQUIREMENTS { LowestStartingAddress: WINDOW.0 as _, HighestEndingAddress: (WINDOW.1 - 1) as _, Alignment: LINE };
    let mut p = [crate::address_requirements(&mut req)];
    let dev = DEVICE.lock().unwrap().as_ref().map(|d| d.0.clone());
    // Only the address is needed when the card takes the pool at once: no stand-in, nothing to carry.
    let ty = if dev.is_some() { MEM_RESERVE } else { MEM_RESERVE | MEM_COMMIT };
    let base = unsafe { VirtualAlloc2(None, None, size, ty | VIRTUAL_ALLOCATION_TYPE(0x100000), PAGE_READWRITE.0, Some(&mut p)) as usize };
    if base == 0 {
        return 0;
    }
    *pool = Some(Pool { base, size, heaps: Heaps(Vec::new()), card: false });
    if let Some(d) = dev {
        place(&d, pool.as_mut().unwrap(), true);
    }
    base
}

/// `gfx` calls this once with the real device, at its D3D12ConfigureVirtualMemoryX answer, before
/// any XMem call (exe: X-74, X-77); the write-only pool then goes onto the card at its own call.
/// Called after the pool, it moves the pool onto the card now.
///
/// Hazard: between freeing the stand-in and the driver's mapping, another thread's allocation of
/// a heap's size or more fails (the fence), and one that lands in the freed range makes the
/// placement fail (then the pool stays in PC memory). Best called before the game starts its
/// worker threads.
pub fn attach_device(dev: &ID3D12Device) {
    *DEVICE.lock().unwrap() = Some(Dev(dev.clone()));
    if let Some(p) = POOL.lock().unwrap().as_mut() {
        if p.heaps.0.is_empty() {
            place(dev, p, false);
        }
    }
}

/// The device `gfx` handed down, for opening PC memory as heaps.
pub(crate) fn device() -> Option<ID3D12Device3> {
    use windows::core::Interface;
    DEVICE.lock().unwrap().as_ref().and_then(|d| d.0.cast().ok())
}

/// The card heaps behind the write-only pool: (address, heap, the buffer over the whole heap).
pub fn write_only_heaps() -> Vec<(usize, ID3D12Heap, ID3D12Resource)> {
    POOL.lock().unwrap().as_ref().map(|p| p.heaps.0.clone()).unwrap_or_default()
}

pub(crate) fn pool_line() -> String {
    match POOL.lock().unwrap().as_ref() {
        None => "not made".into(),
        Some(p) if p.heaps.0.is_empty() => format!("{} MiB at {:#x}, PC memory", p.size >> 20, p.base),
        Some(p) => format!("{} MiB at {:#x}, {} {} heaps", p.size >> 20, p.base, p.heaps.0.len(), if p.card { "GPU upload" } else { "upload (PC memory)" }),
    }
}

/// The pool's parts: at most `MAX_HEAP` each, on the 2 MiB line, end to end.
fn parts(size: usize) -> Vec<(usize, usize)> {
    let n = size.div_ceil(MAX_HEAP);
    let each = (size / n).div_ceil(LINE) * LINE;
    (0..n).map(|i| (i * each, if i + 1 == n { size - i * each } else { each })).collect()
}

fn reserve_at(va: usize, len: usize) -> bool {
    unsafe { VirtualAlloc2(None, Some(va as _), len, MEM_RESERVE, PAGE_NOACCESS.0, None) as usize == va }
}

fn release(va: usize) {
    unsafe {
        let _ = VirtualFree(va as _, 0, MEM_RELEASE);
    }
}

/// Reserve every free range of at least `min` bytes, except `[keep, keep+keep_len)`.
fn fence(min: usize, keep: usize, keep_len: usize) -> Vec<usize> {
    let mut si = SYSTEM_INFO::default();
    unsafe { GetSystemInfo(&mut si) };
    let (mut va, top) = (si.lpMinimumApplicationAddress as usize, si.lpMaximumApplicationAddress as usize);
    let mut held = Vec::new();
    while va < top {
        let mut mbi = MEMORY_BASIC_INFORMATION::default();
        if unsafe { VirtualQuery(Some(va as _), &mut mbi, size_of::<MEMORY_BASIC_INFORMATION>()) } == 0 {
            break;
        }
        let (b, e) = (mbi.BaseAddress as usize, mbi.BaseAddress as usize + mbi.RegionSize);
        if mbi.State == MEM_FREE {
            // Free ranges start on the 64 KiB line already; cut out the one we keep.
            for (lo, hi) in [(b, e.min(keep)), (b.max(keep + keep_len), e)] {
                // A reservation starts on the 64 KiB line; a free range may not.
                let (lo, hi) = (lo.next_multiple_of(crate::PAGE), hi & !(crate::PAGE - 1));
                if hi > lo && hi - lo >= min {
                    if reserve_at(lo, hi - lo) {
                        held.push(lo);
                    } else {
                        host::log!("mem: fence: {} MiB free at {lo:#x} not reserved: {:?}", (hi - lo) >> 20, unsafe { windows::Win32::Foundation::GetLastError() });
                    }
                }
            }
        }
        va = e;
    }
    held
}

fn upload_heap_type(dev: &ID3D12Device) -> D3D12_HEAP_TYPE {
    let mut o = D3D12_FEATURE_DATA_D3D12_OPTIONS16::default();
    let ok = unsafe { dev.CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS16, &mut o as *mut _ as _, size_of_val(&o) as u32) }.is_ok();
    if ok && o.GPUUploadHeapSupported.as_bool() { D3D12_HEAP_TYPE_GPU_UPLOAD } else { D3D12_HEAP_TYPE_UPLOAD }
}

/// One heap of `len` bytes, a buffer over all of it, mapped: (heap, buffer, processor address).
fn make_heap(dev: &ID3D12Device, ty: D3D12_HEAP_TYPE, len: usize) -> windows::core::Result<(ID3D12Heap, ID3D12Resource, usize)> {
    let desc = D3D12_HEAP_DESC {
        SizeInBytes: len as u64,
        Properties: D3D12_HEAP_PROPERTIES { Type: ty, ..Default::default() },
        Alignment: 0,
        Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
    };
    let gpu_upload = ty == D3D12_HEAP_TYPE_GPU_UPLOAD;
    let buf = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: len as u64,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        // The card reads and writes the pool (native-memory.md); an upload heap in PC memory allows reads only.
        Flags: if gpu_upload { D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS } else { D3D12_RESOURCE_FLAG_NONE },
        ..Default::default()
    };
    let state = if gpu_upload { D3D12_RESOURCE_STATE_COMMON } else { D3D12_RESOURCE_STATE_GENERIC_READ };
    unsafe {
        let mut heap: Option<ID3D12Heap> = None;
        dev.CreateHeap(&desc, &mut heap)?;
        let heap = heap.unwrap();
        let mut res: Option<ID3D12Resource> = None;
        dev.CreatePlacedResource(&heap, 0, &buf, state, None, &mut res)?;
        let res = res.unwrap();
        let mut p = std::ptr::null_mut();
        res.Map(0, Some(&D3D12_RANGE { Begin: 0, End: 0 }), Some(&mut p))?;
        Ok((heap, res, p as usize))
    }
}

/// `fresh`: the range is only reserved (nothing written yet, nothing to carry over).
fn place(dev: &ID3D12Device, pool: &mut Pool, fresh: bool) {
    let (base, size) = (pool.base, pool.size);
    let ty = upload_heap_type(dev);
    if ty != D3D12_HEAP_TYPE_GPU_UPLOAD {
        host::log!("mem: write-only pool: this adapter has no GPU upload heaps; upload heaps in PC memory");
    }
    // What the game wrote before the device came, carried over once.
    let blocks: Vec<(usize, Vec<u8>)> = (0..if fresh { 0 } else { size / crate::PAGE })
        .filter_map(|i| {
            let b = unsafe { std::slice::from_raw_parts((base + i * crate::PAGE) as *const u8, crate::PAGE) };
            b.iter().any(|&x| x != 0).then(|| (i * crate::PAGE, b.to_vec()))
        })
        .collect();
    let parts = parts(size);
    let min = parts.iter().map(|p| p.1).min().unwrap();
    release(base);
    for &(off, len) in &parts[1..] {
        reserve_at(base + off, len);
    }
    let fenced = fence(min, base, parts[0].1);
    let mut heaps = Vec::new();
    let mut why = None;
    for (i, &(off, len)) in parts.iter().enumerate() {
        if i > 0 {
            release(base + off);
        }
        match make_heap(dev, ty, len) {
            Ok((h, r, p)) if p == base + off => heaps.push((p, h, r)),
            Ok((_, _, p)) => {
                why = Some(format!("heap {i} mapped at {p:#x}, not {:#x}", base + off));
                break;
            }
            Err(e) => {
                why = Some(format!("heap {i}: {e}"));
                break;
            }
        }
    }
    for f in fenced {
        release(f);
    }
    if let Some(why) = why {
        // Back to PC memory at the same address. Everything not yet a heap is free or held.
        drop(heaps);
        for &(off, _) in &parts[1..] {
            release(base + off);
        }
        let back = unsafe { VirtualAlloc2(None, Some(base as _), size, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE.0, None) as usize };
        if back != base {
            host::log!("mem: write-only pool: {why}; and its PC memory at {base:#x} could not be taken back");
            host::stop!("mem: write-only pool lost its address");
        }
        for (off, b) in &blocks {
            unsafe { std::ptr::copy_nonoverlapping(b.as_ptr(), (base + off) as *mut u8, b.len()) };
        }
        STAYS_PC.hit();
        host::log!("mem: write-only pool: {why}; stays in PC memory at {base:#x}");
        return;
    }
    for (off, b) in &blocks {
        unsafe { std::ptr::copy_nonoverlapping(b.as_ptr(), (base + off) as *mut u8, b.len()) };
    }
    if !blocks.is_empty() {
        CARRIED.add(blocks.len() as u64);
    }
    if ty == D3D12_HEAP_TYPE_GPU_UPLOAD { ON_CARD.hit() } else { ON_UPLOAD.hit() };
    host::log!(
        "mem: write-only pool {} MiB at {base:#x}: {} {} heaps end to end, {} blocks carried over",
        size >> 20,
        heaps.len(),
        if ty == D3D12_HEAP_TYPE_GPU_UPLOAD { "GPU upload" } else { "upload" },
        blocks.len()
    );
    pool.heaps = Heaps(heaps);
    pool.card = ty == D3D12_HEAP_TYPE_GPU_UPLOAD;
}

#[cfg(test)]
pub(crate) mod probe {
    //! The card part, run as a probe: `cargo test -p mem --lib card::probe -- --ignored --test-threads=1 --nocapture`.
    //! `warp` runs on the software renderer (lane B runs it); `card` opens the real adapter (the orchestrator runs it).
    use super::*;
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
    use windows::Win32::Graphics::Dxgi::*;

    fn device(warp: bool) -> ID3D12Device {
        unsafe {
            let f: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).unwrap();
            let a: IDXGIAdapter = if warp { f.EnumWarpAdapter().unwrap() } else { f.EnumAdapters(0).unwrap() };
            let mut d: Option<ID3D12Device> = None;
            D3D12CreateDevice(&a, D3D_FEATURE_LEVEL_11_0, &mut d).unwrap();
            d.unwrap()
        }
    }

    /// `device_first`: the order lane C uses (the device at D3D12ConfigureVirtualMemoryX, then the
    /// pool); else the pool first and the move later, with the game's bytes carried over.
    fn run(warp: bool, device_first: bool) {
        let size = 2200 << 20;
        if device_first {
            attach_device(&device(warp));
        }
        let base = write_only_pool(size);
        assert!(base >= WINDOW.0 && base + size <= WINDOW.1 && base % LINE == 0, "pool at {base:#x}");
        unsafe {
            *(base as *mut u64) = 0x5151;
            *((base + size - 8) as *mut u64) = 0x7777;
        }
        if !device_first {
            attach_device(&device(warp));
        }
        println!("{}", pool_line());
        let h = write_only_heaps();
        assert!(!h.is_empty(), "the pool stayed in PC memory: {}", pool_line());
        assert_eq!(h[0].0, base);
        for w in h.windows(2) {
            let len = unsafe { w[0].2.GetDesc().Width } as usize;
            assert_eq!(w[0].0 + len, w[1].0, "heaps not end to end");
        }
        unsafe {
            assert_eq!(*(base as *const u64), 0x5151);
            assert_eq!(*((base + size - 8) as *const u64), 0x7777);
        }
        // Placement is proven by the address; card memory only by the processor's read rate
        // (PROBES C: about 25-45 MB/s from card memory, over 100 from PC memory).
        for (va, _, r) in &h {
            let len = unsafe { r.GetDesc().Width } as usize;
            for at in [*va, *va + len - (64 << 20)] {
                let t = std::time::Instant::now();
                let s: u64 = unsafe { std::slice::from_raw_parts(at as *const u64, (64 << 20) / 8) }.iter().fold(0, |a, &x| a ^ x);
                println!("read 64 MB at {at:#x}: {:.0} MB/s ({s:x})", 64.0 / t.elapsed().as_secs_f64());
            }
        }
        assert_eq!(crate::home(base as u64).map(|g| g.offset), Some(0), "the pool's home");
        if !warp {
            assert!(POOL.lock().unwrap().as_ref().unwrap().card, "not GPU upload heaps: {}", pool_line());
        }
    }

    #[test]
    #[ignore]
    fn warp() {
        run(true, true)
    }

    #[test]
    #[ignore]
    fn warp_device_late() {
        run(true, false)
    }

    #[test]
    #[ignore]
    fn card() {
        run(false, true)
    }
}
