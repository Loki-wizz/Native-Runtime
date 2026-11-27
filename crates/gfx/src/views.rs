//! The game's view table and the game-slot to host-slot remap (PLAN section 6).
//!
//! exe: X-230..X-241
//! The game's shader-visible view heap is its own memory (p1 | p2 | p3, the last part a ring of
//! table chunks), with 1,245,184 slots of 32-byte console records; the driver allows 1,000,000.
//! Beside it sits one real shader-visible heap of host slots. A ring slot maps by its offset into
//! a host ring of the same size at the top of the host heap, so a table bound from the ring is a
//! contiguous host range. Any other slot gets a host slot at its first write and keeps it (the
//! game never frees persistent slots, X-237).
//!
//! A shader-visible heap cannot be read by the processor, not even by a descriptor copy, so every
//! host slot also lives in a CPU-only mirror heap: views are written and copied there, and each
//! written slot is then copied into the shader-visible heap.

use std::sync::atomic::{AtomicU32, Ordering::*};
use std::sync::OnceLock;

use windows::Win32::Graphics::Direct3D12::*;

/// The console's descriptor record (X-241): game slots are this far apart.
pub(crate) const RECORD: usize = 32;
/// The driver's limit on a shader-visible view heap.
const HOST_SLOTS: u32 = 1_000_000;

pub(crate) struct Views {
    pub(crate) base: usize,
    slots: usize,
    pub(crate) host: ID3D12DescriptorHeap,
    host_cpu: usize,
    /// Kept alive: the handles above point into it.
    _mirror: ID3D12DescriptorHeap,
    mirror_cpu: usize,
    host_gpu: u64,
    incr: usize,
    /// Game slot -> host slot + 1 (0: none yet).
    map: Box<[AtomicU32]>,
    next: AtomicU32,
    /// The ring's game slots [lo, hi), once known.
    ring: OnceLock<(usize, usize)>,
}

static VIEWS: OnceLock<Views> = OnceLock::new();
static PERSISTENT: host::Counter = host::Counter::new("gfx: game view slots given a host slot");

pub(crate) fn get() -> Option<&'static Views> {
    VIEWS.get()
}

/// Make the host heap for the game's view table at `base` with `slots` game slots.
pub(crate) fn make(dev: &ID3D12Device, base: usize, slots: usize) -> windows::core::Result<&'static Views> {
    let d = D3D12_DESCRIPTOR_HEAP_DESC { Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, NumDescriptors: HOST_SLOTS, Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, NodeMask: 0 };
    let host: ID3D12DescriptorHeap = unsafe { dev.CreateDescriptorHeap(&d) }?;
    let mirror: ID3D12DescriptorHeap = unsafe { dev.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC { Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE, ..d }) }?;
    let v = Views {
        base,
        slots,
        host_cpu: unsafe { host.GetCPUDescriptorHandleForHeapStart() }.ptr,
        host_gpu: unsafe { host.GetGPUDescriptorHandleForHeapStart() }.ptr,
        mirror_cpu: unsafe { mirror.GetCPUDescriptorHandleForHeapStart() }.ptr,
        _mirror: mirror,
        incr: unsafe { dev.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) } as usize,
        host,
        map: (0..slots).map(|_| AtomicU32::new(0)).collect(),
        next: AtomicU32::new(0),
        ring: OnceLock::new(),
    };
    if VIEWS.set(v).is_err() {
        host::stop!("gfx: a second placed view heap");
    }
    host::log!("gfx: the game's view table at {base:#x}, {slots} slots, beside a host heap of {HOST_SLOTS}");
    Ok(VIEWS.get().unwrap())
}

/// The ring part of the game's view table: `bytes` from game address `lo`. Its slots map by offset
/// into the top of the host heap.
pub fn set_view_ring(lo: usize, bytes: usize) {
    let Some(v) = get() else { host::stop!("gfx: the view ring named before the view table exists") };
    let (a, b) = ((lo - v.base) / RECORD, (lo - v.base + bytes) / RECORD);
    if b > v.slots || (b - a) as u32 > HOST_SLOTS || v.next.load(Relaxed) > HOST_SLOTS - (b - a) as u32 {
        host::log!("gfx: view ring slots [{a}, {b}) of {}; {} persistent host slots taken", v.slots, v.next.load(Relaxed));
        host::stop!("gfx: the view ring does not fit the host heap");
    }
    if v.ring.set((a, b)).is_err() {
        host::stop!("gfx: the view ring named twice");
    }
    host::log!("gfx: view ring = game slots [{a}, {b}) -> host slots [{}, {HOST_SLOTS})", HOST_SLOTS - (b - a) as u32);
}

impl Views {
    fn slot_of(&self, game: usize) -> Option<usize> {
        (game >= self.base && game < self.base + self.slots * RECORD).then(|| (game - self.base) / RECORD)
    }
    fn in_ring(&self, s: usize) -> Option<u32> {
        self.ring.get().filter(|(a, b)| (*a..*b).contains(&s)).map(|(a, b)| HOST_SLOTS - (b - a) as u32 + (s - a) as u32)
    }
    /// The host slot of a game slot, given at its first use.
    fn host_slot(&self, s: usize) -> u32 {
        if let Some(h) = self.in_ring(s) {
            return h;
        }
        let m = self.map[s].load(Acquire);
        if m != 0 {
            return m - 1;
        }
        let n = self.next.fetch_add(1, Relaxed);
        let cap = HOST_SLOTS - self.ring.get().map_or(0, |(a, b)| (b - a) as u32);
        if n >= cap {
            host::stop!("gfx: more live game views than the driver's 1,000,000 host slots hold");
        }
        match self.map[s].compare_exchange(0, n + 1, AcqRel, Acquire) {
            Ok(_) => {
                PERSISTENT.hit();
                n
            }
            Err(other) => other - 1,
        }
    }
    /// The mirror (CPU-only) handle for a game CPU address in the table: where views are written.
    pub(crate) fn host_cpu(&self, game: usize) -> Option<D3D12_CPU_DESCRIPTOR_HANDLE> {
        self.slot_of(game).map(|s| D3D12_CPU_DESCRIPTOR_HANDLE { ptr: self.mirror_cpu + self.host_slot(s) as usize * self.incr })
    }
    /// After a write into the mirror at a game address: show it to the card.
    pub(crate) fn publish(&self, dev: &ID3D12Device, game: usize) {
        if let Some(s) = self.slot_of(game) {
            let h = self.host_slot(s) as usize * self.incr;
            let (to, from) = (D3D12_CPU_DESCRIPTOR_HANDLE { ptr: self.host_cpu + h }, D3D12_CPU_DESCRIPTOR_HANDLE { ptr: self.mirror_cpu + h });
            unsafe { dev.CopyDescriptorsSimple(1, to, from, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) };
        }
    }
    /// The host GPU handle for a table bound at a game GPU handle (the game's GPU handles equal
    /// its CPU addresses here: slot 10 answers the same start as slot 9). Tables are ring slots
    /// (X-240); a table anywhere else would not be contiguous on the host.
    pub(crate) fn host_table(&self, game: u64) -> Option<D3D12_GPU_DESCRIPTOR_HANDLE> {
        let s = self.slot_of(game as usize)?;
        match self.in_ring(s) {
            Some(h) => Some(D3D12_GPU_DESCRIPTOR_HANDLE { ptr: self.host_gpu + h as u64 * self.incr as u64 }),
            None => {
                host::log!("gfx: a descriptor table bound at game slot {s}, outside the view ring");
                host::stop!("gfx: a descriptor table outside the view ring (no contiguous host range)");
            }
        }
    }
}

/// The host slot behind a game slot, for the converted shaders' remap (lane D).
pub fn host_slot_of(game_slot: usize) -> Option<u32> {
    let v = get()?;
    (game_slot < v.slots).then(|| v.host_slot(game_slot))
}

/// One 32-byte descriptor copy the game makes inline (its six copy sites, patched by `host` to
/// call this): game CPU address `dst` takes the view at game CPU address `src`.
///
/// # Safety
/// Both are addresses inside the game's view table.
pub unsafe extern "system" fn copy_descriptor(dst: usize, src: usize) {
    let (Some(v), Some(dev)) = (get(), crate::device()) else { host::stop!("gfx: a descriptor copy before the view table exists") };
    let (Some(d), Some(s)) = (v.host_cpu(dst), v.host_cpu(src)) else {
        host::log!("gfx: descriptor copy {src:#x} -> {dst:#x} outside the view table");
        host::stop!("gfx: a descriptor copy outside the view table");
    };
    unsafe { dev.CopyDescriptorsSimple(1, d, s, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) };
    v.publish(&dev, dst);
}

static RECORDS: host::Counter = host::Counter::new("gfx: inlined descriptor copies (the game's six sites)");

// exe: X-241
/// The patch at each of the game's six inlined copies: `VMOVUPS ymm0,[src]; VMOVUPS [off+base],ymm0`
/// becomes this call with the site's registers. It makes the same 32-byte copy in game memory (the
/// game reads its records back), then the copy between the host slots behind them.
///
/// # Safety
/// Called by the patched sites only, with the registers they name.
pub(crate) unsafe extern "system" fn copy_record(src: usize, off: usize, base: usize, _: usize) {
    let dst = base + off;
    RECORDS.hit();
    unsafe { std::ptr::copy_nonoverlapping(src as *const u8, dst as *mut u8, RECORD) };
    unsafe { copy_descriptor(dst, src) };
}
