//! rt: the ray-tracing builder's 7 functions answered with hardware ray tracing.
//!
//! The builder DLL the game ships is never loaded. Its 7 imported names (C++ members of
//! `XboxBvhBuilder`; on x64 a member takes `this` as its first argument) are answered here.
//! The game's objects (its device, its lists) are `gfx`'s, and its GPU addresses are `mem`'s
//! homes; the answers resolve them there and call the core in `at`, which takes the real objects.

use std::ffi::c_void;
use std::sync::atomic::{AtomicPtr, Ordering};
use std::sync::Mutex;

use windows::core::HRESULT;
use windows::Win32::Graphics::Direct3D12::*;

pub mod builder;
pub use builder::{images, BatchedDesc2, Builder, GeometryEntry, Home, INSTANCE_ENTRY};

static CURRENT: AtomicPtr<Mutex<Builder>> = AtomicPtr::new(std::ptr::null_mut());
static KNOBS: host::Counter = host::Counter::new("rt: build option with no Direct3D 12 counterpart (64-bit Morton codes)");
static SHORT_HOME: host::Counter = host::Counter::new("rt: home shorter than the range a build reads");

/// `bytes` bytes at game GPU address `game`, where the card reads them (`mem`'s home). A build
/// is a bind: stream is told of the range first (through gfx, as for a view), so bytes that
/// arrived in the streaming pool get their card copy before the home is looked up. A home that
/// is still shorter than the range leaves that geometry empty, and is named in the log, never
/// silently.
pub fn mem_home(game: u64, bytes: u64) -> Option<u64> {
    gfx::tell_buffer_use(game, bytes);
    let h = mem::home(game)?;
    if h.contiguous < bytes {
        SHORT_HOME.hit();
        if SHORT_HOME.get() <= 16 {
            host::log!("rt: the home at {game:#x} holds {:#x} of the {bytes:#x} bytes a build reads: that geometry is left empty", h.contiguous);
        }
        return None;
    }
    Some(h.gpu)
}

static DEST_NOT_WRITABLE: host::Counter = host::Counter::new("rt: image destinations whose home is no buffer the card writes (unordered access, not a structure-only buffer) holding the whole image");

/// The card address of `bytes` bytes at game destination `game` that a pass of ours writes (an
/// image, `builder::images`): `mem`'s home holding them all as one buffer with unordered access.
pub fn dest_home(game: u64, bytes: u64) -> Option<u64> {
    let h = mem::home_covering(game, bytes, mem::Access::Write)?;
    let f = unsafe { h.resource.GetDesc() }.Flags.0;
    let ok = h.is_buffer() && h.contiguous >= bytes && f & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 != 0 && f & D3D12_RESOURCE_FLAG_RAYTRACING_ACCELERATION_STRUCTURE.0 == 0;
    if !ok {
        DEST_NOT_WRITABLE.hit();
    }
    ok.then_some(h.gpu)
}

fn with<R>(f: impl FnOnce(&mut Builder) -> R) -> R {
    let b = CURRENT.load(Ordering::Acquire);
    if b.is_null() {
        host::stop!("rt: builder used before it was made");
    }
    f(&mut unsafe { &*b }.lock().unwrap())
}

/// Our structure's GPU address for a game destination address.
pub fn structure(game: u64) -> Option<u64> {
    with(|b| b.structure(game))
}
/// A top-level structure's per-instance table.
pub fn instance_table(game: u64) -> Option<u64> {
    with(|b| b.instance_table(game))
}
/// The per-geometry table.
pub fn geometry_table() -> u64 {
    with(|b| b.geometry_table())
}

unsafe fn list(p: *mut c_void) -> ID3D12GraphicsCommandList4 {
    match gfx::real_list4(p) {
        Some(l) => l,
        None => host::stop!("rt: a list that is not one of gfx's"),
    }
}

// The 7 answers. `this` is the game's storage for the builder object (0x18 bytes, which the game
// never reads itself): we keep one pointer there and zero the rest.

unsafe extern "system" fn ctor(this: *mut c_void, device: *mut c_void, _no_validation: bool) -> *mut c_void {
    match gfx::real_device5(device) {
        Some(d) => at::make(this, d),
        None => host::stop!("rt: the builder's device is not gfx's"),
    }
    this
}

unsafe extern "system" fn dtor(this: *mut c_void) {
    let words = this as *mut *mut Mutex<Builder>;
    let b = words.read();
    words.write(std::ptr::null_mut());
    if !b.is_null() {
        let _ = CURRENT.compare_exchange(b, std::ptr::null_mut(), Ordering::AcqRel, Ordering::Acquire);
        drop(Box::from_raw(b));
    }
}

unsafe fn this_builder<'a>(this: *mut c_void) -> std::sync::MutexGuard<'a, Builder> {
    let b = (this as *const *const Mutex<Builder>).read();
    if b.is_null() {
        host::stop!("rt: builder used before it was made");
    }
    (*b).lock().unwrap()
}

unsafe extern "system" fn build_batched(this: *mut c_void, game_list: *mut c_void, count: u32, descs: *const BatchedDesc2) {
    if count == 0 || descs.is_null() {
        return;
    }
    if at::build(this, &list(game_list), std::slice::from_raw_parts(descs, count as usize), &mem_home) {
        gfx::restore_compute(game_list);
    }
    release(this);
}

/// Buffers no longer ours go to gfx, which releases them once the card is past the lists so far.
unsafe fn release(this: *mut c_void) {
    gfx::release_after_recorded(this_builder(this).drain_retired());
}

unsafe extern "system" fn prebuild(this: *mut c_void, inputs: *const D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS, _stream: *const c_void, out: *mut D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO) {
    if out.is_null() {
        host::stop!("rt: prebuild sizes asked for with nowhere to put them");
    }
    let zero = Default::default();
    let i = if inputs.is_null() { &zero } else { &*inputs };
    *out = this_builder(this).prebuild(i);
}

unsafe extern "system" fn copy(this: *mut c_void, game_list: *mut c_void, dest: u64, src: u64, mode: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE) {
    if at::copy(this, &list(game_list), dest, src, mode) {
        gfx::restore_compute(game_list);
    }
    release(this);
}

unsafe extern "system" fn rehydrate(this: *mut c_void, game_list: *mut c_void, count: u32, descs: *const D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC, blobs: *const u64) -> HRESULT {
    if count == 0 || descs.is_null() {
        return HRESULT(0);
    }
    let (hr, changed) = at::rehydrate(this, &list(game_list), std::slice::from_raw_parts(descs, count as usize), blobs, &mem_home);
    if changed {
        gfx::restore_compute(game_list);
    }
    release(this);
    hr
}

/// The answers' core, on real objects: what the exports call once gfx has resolved the game's
/// device or list. Public so the proofs can drive it on the software renderer.
pub mod at {
    use super::*;

    /// The constructor: one pointer to our builder in the game's object, the rest zeroed.
    pub unsafe fn make(this: *mut c_void, dev: ID3D12Device5) {
        let b = Box::into_raw(Box::new(Mutex::new(Builder::new(dev))));
        let words = this as *mut *mut c_void;
        words.write(b as *mut c_void);
        words.add(1).write(std::ptr::null_mut());
        words.add(2).write(std::ptr::null_mut());
        CURRENT.store(b, Ordering::Release);
        host::log!("rt: builder made");
    }
    /// One batched build call; true when the list's compute state must be put back.
    pub unsafe fn build(this: *mut c_void, list: &ID3D12GraphicsCommandList4, descs: &[BatchedDesc2], home: Home) -> bool {
        this_builder(this).build_batched(list, descs, home)
    }
    /// One copy; true when the list's compute state must be put back.
    pub unsafe fn copy(this: *mut c_void, list: &ID3D12GraphicsCommandList4, dest: u64, src: u64, mode: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE) -> bool {
        this_builder(this).copy(list, dest, src, mode)
    }
    /// One rehydrate call: its result, and whether the list's compute state must be put back.
    pub unsafe fn rehydrate(this: *mut c_void, list: &ID3D12GraphicsCommandList4, descs: &[D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC], blobs: *const u64, home: Home) -> (HRESULT, bool) {
        this_builder(this).rehydrate(list, descs, blobs, home)
    }
}

unsafe extern "system" fn morton64(_this: *mut c_void, _on: bool) {
    KNOBS.hit();
}

const DLL: &str = "XboxBvhBuilder.dll";

macro_rules! export {
    ($name:literal, $f:expr) => {
        host::Export { dll: DLL, name: $name, addr: $f as *const c_void }
    };
}

static EXPORTS: [host::Export; 7] = [
    export!("??0XboxBvhBuilder@@QEAA@PEAUID3D12Device11@@_N@Z", ctor as unsafe extern "system" fn(_, _, _) -> _),
    export!("??1XboxBvhBuilder@@QEAA@XZ", dtor as unsafe extern "system" fn(_)),
    export!("?BuildRaytracingAccelerationStructureBatched2X@XboxBvhBuilder@@QEAAXPEAUID3D12GraphicsCommandList6@@IPEBUD3D12XBOX_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_BATCHED_DESC2@@@Z", build_batched as unsafe extern "system" fn(_, _, _, _)),
    export!("?GetRaytracingAccelerationStructurePrebuildInfo@XboxBvhBuilder@@QEAAXPEBUD3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS@@PEBUD3D12XBOX_XDXR_STREAM_DESC@@PEAUD3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO@@@Z", prebuild as unsafe extern "system" fn(_, _, _, _)),
    export!("?CopyRaytracingAccelerationStructure@XboxBvhBuilder@@QEAAXPEAUID3D12GraphicsCommandList4@@_K1W4D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE@@@Z", copy as unsafe extern "system" fn(_, _, _, _, _)),
    export!("?RehydrateRaytracingAccelerationStructureBatched2X@XboxBvhBuilder@@QEAAJPEAUID3D12GraphicsCommandList8@@IPEBUD3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC@@PEB_K@Z", rehydrate as unsafe extern "system" fn(_, _, _, _, _) -> _),
    export!("?Set64BitMortonCodes@XboxBvhBuilder@@QEAAX_N@Z", morton64 as unsafe extern "system" fn(_, _)),
];

/// The console-only imports this crate answers, for the binder in `host`.
// exe: X-101, X-80 (the seven names, thiscall), X-81 (object of 0x18 bytes), X-84 (prebuild).
pub fn exports() -> host::Exports {
    &EXPORTS
}

#[cfg(test)]
mod tests {
    #[test]
    fn the_console_layout_is_0x50_bytes() {
        assert_eq!(std::mem::size_of::<super::BatchedDesc2>(), 0x50);
        assert_eq!(std::mem::size_of::<windows::Win32::Graphics::Direct3D12::D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC>(), 0x30);
        assert_eq!(std::mem::size_of::<windows::Win32::Graphics::Direct3D12::D3D12_RAYTRACING_GEOMETRY_DESC>(), 0x38);
        assert_eq!(std::mem::size_of::<super::GeometryEntry>(), 48);
    }
}
