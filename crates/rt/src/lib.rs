//! rt: the ray-tracing builder's 7 functions answered with hardware ray tracing.
//!
//! The builder DLL the game ships is never loaded. Its 7 imported names (C++ members of
//! `XboxBvhBuilder`; on x64 a member takes `this` as its first argument) are answered here.
//! The game's objects (its device, its lists) are `gfx`'s, and its addresses are `mem`'s homes:
//! until those are on `main`, `attach` takes a `Provider` that resolves them.

use std::ffi::c_void;
use std::sync::atomic::{AtomicPtr, Ordering};
use std::sync::{Mutex, OnceLock};

use windows::core::HRESULT;
use windows::Win32::Graphics::Direct3D12::*;

pub mod builder;
pub use builder::{BatchedDesc2, Builder, GeometryEntry, INSTANCE_ENTRY};

/// What `rt` needs from the lanes below it, handed down as values.
pub struct Provider {
    /// The real device behind the game's device object.
    pub device: fn(*mut c_void) -> Option<ID3D12Device5>,
    /// The real list behind the game's list object.
    pub list: fn(*mut c_void) -> Option<ID3D12GraphicsCommandList4>,
    /// The home of `bytes` bytes at a game GPU address: the real GPU address the card reads
    /// them at. This call is the bind: bytes that arrived there may be sent to the card now.
    pub home: fn(u64, u64) -> Option<u64>,
    /// Called after `rt` set its own compute root signature and pipeline on the game's list,
    /// so the list's owner can put the game's back.
    pub restore_compute: fn(*mut c_void),
}

static PROVIDER: OnceLock<Provider> = OnceLock::new();
static CURRENT: AtomicPtr<Mutex<Builder>> = AtomicPtr::new(std::ptr::null_mut());
static KNOBS: host::Counter = host::Counter::new("rt: console builder knob (64-bit Morton codes) with no PC meaning");

/// Hand `rt` its provider. The first one stays.
pub fn attach(p: Provider) -> bool {
    PROVIDER.set(p).is_ok()
}

fn provider() -> &'static Provider {
    match PROVIDER.get() {
        Some(p) => p,
        None => host::stop!("rt: no provider attached (gfx and mem not wired)"),
    }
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
/// Buffers to release once the card is past every list recorded so far.
pub fn drain_retired() -> Vec<ID3D12Resource> {
    with(|b| b.drain_retired())
}

unsafe fn list(p: *mut c_void) -> ID3D12GraphicsCommandList4 {
    match (provider().list)(p) {
        Some(l) => l,
        None => host::stop!("rt: a list the provider does not know"),
    }
}

// The 7 answers. `this` is the game's storage for the builder object; the console builder writes
// its first 0x18 bytes and nothing else, so we keep one pointer there and zero the rest.

unsafe extern "system" fn ctor(this: *mut c_void, device: *mut c_void, _no_validation: bool) -> *mut c_void {
    let dev = match (provider().device)(device) {
        Some(d) => d,
        None => host::stop!("rt: the builder's device is not one the provider knows"),
    };
    let b = Box::into_raw(Box::new(Mutex::new(Builder::new(dev))));
    let words = this as *mut *mut c_void;
    words.write(b as *mut c_void);
    words.add(1).write(std::ptr::null_mut());
    words.add(2).write(std::ptr::null_mut());
    CURRENT.store(b, Ordering::Release);
    host::log!("rt: builder made");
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
    let l = list(game_list);
    let home = provider().home;
    let patched = this_builder(this).build_batched(&l, std::slice::from_raw_parts(descs, count as usize), &home);
    if patched {
        (provider().restore_compute)(game_list);
    }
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
    let l = list(game_list);
    this_builder(this).copy(&l, dest, src, mode);
}

unsafe extern "system" fn rehydrate(this: *mut c_void, game_list: *mut c_void, count: u32, descs: *const D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC, blobs: *const u64) -> HRESULT {
    if count == 0 || descs.is_null() {
        return HRESULT(0);
    }
    let l = list(game_list);
    let home = provider().home;
    this_builder(this).rehydrate(&l, std::slice::from_raw_parts(descs, count as usize), blobs, &home)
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
