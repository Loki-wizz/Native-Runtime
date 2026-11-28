//! Title memory by address (lane H's contract, scratch\port\TITLE-MEMORY.md): engine programs
//! that read and write the title's memory at raw 40-bit addresses (the console's ray walks and
//! structure builders) find it through a directory of 64 KiB pages (root SRV t254 in space 1):
//! entry p names a view (raw unordered access over the home of the page, at view-heap index
//! BASE + n under the slot remap) and the page's byte offset in it. View 0 is a null view. A page
//! no entry names is noted by the program in the faults buffer (root UAV u253): gfx reads it at
//! the next frame's first such bind and names the page from `mem`'s homes, for the frames after.
//! In the native port nothing is copied: the views are of the homes themselves.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

/// The directory's entries (each 64 KiB of the title's 128 GiB of addresses).
const PAGES: usize = 1 << 21;
/// The game slot index of view 0 (the null view): past the game's own 1,245,184 slots, inside the
/// slot table's 2^21 remap entries.
pub(crate) const BASE: u32 = (1 << 21) - 65536;
/// Views at most (each a home buffer, or a 4 GiB window of one).
const VIEWS: u32 = 65535;
/// Dwords of the faults buffer (RT_DWORDS of the `.bind`'s `memory` line; the larger wins).
const FAULT_DWORDS: usize = 16384;

struct Dir {
    _dir: ID3D12Resource,
    dir_ptr: usize,
    dir_va: u64,
    _faults: ID3D12Resource,
    faults_ptr: usize,
    faults_va: u64,
    /// (home resource, 4 GiB window) -> view number.
    views: Mutex<HashMap<(usize, u64), u32>>,
    /// Home resources held while a view names them.
    held: Mutex<Vec<ID3D12Resource>>,
    count: AtomicU32,
}
unsafe impl Send for Dir {}
unsafe impl Sync for Dir {}

static DIR: OnceLock<Option<Dir>> = OnceLock::new();

static PAGED: host::Counter = host::Counter::new("gfx: title-memory pages named in the directory (from the programs' faults)");
static NO_HOME: host::Counter = host::Counter::new("gfx: title-memory pages a program asked for with no buffer home holding all 64 KiB (left out: it reads zeros)");
static NOT_WRITABLE: host::Counter = host::Counter::new("gfx: title-memory pages whose home takes no unordered access (left out: it reads zeros)");
static SINK: host::Counter = host::Counter::new("gfx: title-memory fault sink words found set (a page the directory lacked, its number lost)");
static FAULT_FRAMES: host::Counter = host::Counter::new("gfx: frames whose title-memory faults named pages (the programs read zeros there that frame)");
static UNSERVED_LINES: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// A buffer in a heap the processor maps and the card reads and writes (system memory).
fn buffer(dev: &ID3D12Device, bytes: u64, uav: bool) -> Option<(ID3D12Resource, usize, u64)> {
    let props = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_CUSTOM, CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK, MemoryPoolPreference: D3D12_MEMORY_POOL_L0, ..Default::default() };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER, Width: bytes, Height: 1, DepthOrArraySize: 1, MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: if uav { D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS } else { D3D12_RESOURCE_FLAG_NONE },
        ..Default::default()
    };
    let mut r: Option<ID3D12Resource> = None;
    unsafe { dev.CreateCommittedResource(&props, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut r) }.ok()?;
    let r = r?;
    mem::ledger::resource("gfx: the memory directory", &r);
    let mut p = std::ptr::null_mut();
    unsafe { r.Map(0, Some(&D3D12_RANGE { Begin: 0, End: 0 }), Some(&mut p)) }.ok()?;
    unsafe { std::ptr::write_bytes(p as *mut u8, 0, bytes as usize) };
    let va = unsafe { r.GetGPUVirtualAddress() };
    Some((r, p as usize, va))
}

fn dir() -> Option<&'static Dir> {
    DIR.get_or_init(|| {
        let dev = crate::device()?;
        let (d, dir_ptr, dir_va) = buffer(&dev, PAGES as u64 * 8, false)?;
        let (f, faults_ptr, faults_va) = buffer(&dev, FAULT_DWORDS as u64 * 4, true)?;
        // View 0: reads zeros, drops writes.
        let null = crate::views::get()?.own_uav(&dev, None)?;
        crate::engine::slot_mapped(BASE as usize, null);
        host::log!("gfx: the title-memory directory: {} MiB, null view at game slot {BASE} (host slot {null})", (PAGES * 8) >> 20);
        Some(Dir { _dir: d, dir_ptr, dir_va, _faults: f, faults_ptr, faults_va, views: Mutex::new(HashMap::new()), held: Mutex::new(Vec::new()), count: AtomicU32::new(0) })
    })
    .as_ref()
}

/// (lane F) The game slots of rt's structure views, the 65,536 below the directory's: native ray
/// tracing's registry (root SRV t249) names them and the slot remap gives each its host slot.
const STRUCTURE_BASE: u32 = BASE - 65536;

/// A ray-tracing structure view of card address `va` (rt's top-level structures, for the engine
/// programs' ray queries): its game slot. Never released.
// ponytail: one view per structure address for the run; rt asks again only when a structure
// moves, so 65,536 is far past a run's count (named stop if not).
pub fn structure_view(va: u64) -> Option<u32> {
    static N: AtomicU32 = AtomicU32::new(0);
    let n = N.fetch_add(1, Relaxed);
    if n >= 65536 {
        return host::stop!("gfx: more than 65,536 ray-tracing structure views (none made)", None);
    }
    let d = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_UNKNOWN,
        ViewDimension: D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 { RaytracingAccelerationStructure: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_SRV { Location: va } },
    };
    let host = crate::views::own_view(None, &d)?;
    crate::engine::slot_mapped((STRUCTURE_BASE + n) as usize, host);
    Some(STRUCTURE_BASE + n)
}

/// (lane F) rt's registry of structures by title address, the root SRV t249 of the engine
/// programs that trace (0: none yet).
static RT_TABLE: AtomicU64 = AtomicU64::new(0);

/// rt's registry, its current version's card address.
pub fn set_rt_table(va: u64) {
    RT_TABLE.store(va, Relaxed);
}

pub(crate) fn rt_table() -> u64 {
    RT_TABLE.load(Relaxed)
}

/// At a bind of a program reading title memory: (directory address, faults address, view
/// count), the faults since the last frame turned into pages first.
pub(crate) fn bind() -> Option<(u64, u64, u32)> {
    let d = dir()?;
    static LAST: AtomicU64 = AtomicU64::new(u64::MAX);
    let now = host::meter::presents();
    if LAST.swap(now, Relaxed) != now {
        read_faults(d);
    }
    Some((d.dir_va, d.faults_va, d.count.load(Relaxed)))
}

/// The pages the programs found missing: named from mem's homes, the words cleared. Lane H's
/// notes (xlate `memory_use`): slot p in 1..4095 holds the page at dword p, (program tag << 2 |
/// what) at p + 4096 (what: 1 a ray structure node, 2 data at a computed address, 3 a spilled
/// program's root view) and the instruction's byte offset at p + 8192. Plain stores: the last
/// writer of a slot wins, so the page is taken from the slot, not from its index.
// ponytail: read while the card may still write (hints: a page seen late is named a frame later).
fn read_faults(d: &Dir) {
    let f = unsafe { std::slice::from_raw_parts_mut(d.faults_ptr as *mut u32, 12288) };
    if f[0] != 0 {
        SINK.hit();
        f[0] = 0;
    }
    let mut any = false;
    for p in 1..4096 {
        let (page, note, site) = (f[p], f[p + 4096], f[p + 8192]);
        if page == 0 {
            continue;
        }
        any = true;
        if let Err(why) = page_in(d, page as u64) {
            if UNSERVED_LINES.fetch_add(1, Relaxed) < 16 {
                host::log!("gfx: title-memory page {page:#x} ({why}) asked by pipeline {} ({}) at byte {site:#x} of its program", note >> 2, ["?", "a ray structure node", "data at a computed address", "a spilled program's root view"][(note & 3) as usize]);
            }
        }
    }
    f[1..].fill(0);
    if any {
        FAULT_FRAMES.hit();
    }
}

/// A page named in the directory, or why not.
fn page_in(d: &Dir, page: u64) -> Result<(), &'static str> {
    if page as usize >= PAGES - 1 {
        return Err("past the directory");
    }
    let Some(h) = mem::home_covering(page << 16, 1 << 16, mem::Access::Write) else {
        NO_HOME.hit();
        return Err("no buffer home holds all of it");
    };
    let rd = unsafe { h.resource.GetDesc() };
    if rd.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER || rd.Flags.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 == 0 {
        NOT_WRITABLE.hit();
        return Err("its home takes no unordered access");
    }
    // A view holds at most 4 GiB: one per 4 GiB window of its home, the page's bytes inside it.
    let window = h.offset >> 32;
    if (h.offset & 0xffff_ffff) + (1 << 16) > 1 << 32 {
        NO_HOME.hit();
        return Err("across a 4 GiB window of its home");
    }
    let key = (windows::core::Interface::as_raw(&h.resource) as usize, window);
    let n = {
        let mut v = d.views.lock().unwrap();
        match v.get(&key) {
            Some(&n) => n,
            None => {
                let n = d.count.load(Relaxed) + 1;
                if n > VIEWS {
                    return Err("past the directory's views");
                }
                let (Some(dev), Some(views)) = (crate::device(), crate::views::get()) else { return Err("no device") };
                let first = window << 32;
                let bytes = (rd.Width - first).min(1 << 32);
                let Some(hs) = views.own_uav(&dev, Some((&h.resource, first / 4, (bytes / 4) as u32))) else { return Err("its view could not be made") };
                crate::engine::slot_mapped((BASE + n) as usize, hs);
                d.held.lock().unwrap().push(h.resource.clone());
                v.insert(key, n);
                d.count.store(n, Relaxed);
                n
            }
        }
    };
    let e = unsafe { (d.dir_ptr as *mut [u32; 2]).add(page as usize) };
    unsafe { *e = [n, (h.offset & 0xffff_ffff) as u32] };
    PAGED.hit();
    Ok(())
}

#[cfg(test)]
mod tests {
    /// The directory and the faults buffer: processor-mapped, the faults one with unordered
    /// access (the card writes it, the processor reads it), on WARP.
    #[test]
    fn the_directory_buffers_are_made_on_warp() {
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
        use windows::Win32::Graphics::Dxgi::*;
        let dev: ID3D12Device = unsafe {
            let f: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).unwrap();
            let a: IDXGIAdapter = f.EnumWarpAdapter().unwrap();
            let mut d: Option<ID3D12Device> = None;
            D3D12CreateDevice(&a, D3D_FEATURE_LEVEL_11_0, &mut d).unwrap();
            d.unwrap()
        };
        use super::*;
        let (_d, p, va) = buffer(&dev, PAGES as u64 * 8, false).expect("the directory");
        assert!(p != 0 && va != 0);
        let (_f, p, va) = buffer(&dev, FAULT_DWORDS as u64 * 4, true).expect("the faults buffer, with unordered access");
        assert!(p != 0 && va != 0);
    }
}
