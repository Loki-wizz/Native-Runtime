//! Nothing of ours ends a run: with no builder (one never made, or a device that refused it),
//! the game's calls are answered as for no structures, each counted under its WENT ON name.
//! (Strict, `VICTORY_STRICT=1`, still stops; not set here.)

use std::ffi::c_void;
use windows::core::HRESULT;
use windows::Win32::Graphics::Direct3D12::*;

fn export(prefix: &str) -> *const c_void {
    rt::exports().iter().find(|e| e.name.starts_with(prefix)).unwrap_or_else(|| panic!("no export {prefix}")).addr
}

fn count(name: &str) -> u64 {
    host::counters().iter().find(|(n, _)| *n == name).map_or(0, |c| c.1)
}

#[test]
fn without_a_builder_the_calls_go_on() {
    assert!(!host::strict());
    let mut this = [0u64; 3];
    let t = this.as_mut_ptr() as *mut c_void;
    type Prebuild = unsafe extern "system" fn(*mut c_void, *const D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS, *const c_void, *mut D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO);
    type Rehydrate = unsafe extern "system" fn(*mut c_void, *mut c_void, u32, *const D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC, *const u64) -> HRESULT;
    let prebuild: Prebuild = unsafe { std::mem::transmute(export("?GetRaytracingAccelerationStructurePrebuildInfo")) };
    let rehydrate: Rehydrate = unsafe { std::mem::transmute(export("?RehydrateRaytracingAccelerationStructureBatched2X")) };
    let inputs = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS::default();
    let mut out = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
    unsafe { prebuild(t, &inputs, std::ptr::null(), &mut out) };
    assert!(out.ResultDataMaxSizeInBytes >= 256 && out.ScratchDataSizeInBytes >= 256, "valid sizes with no builder: {out:?}");
    assert_eq!(count("WENT ON rt: builder used before it was made"), 1);
    // Nowhere to put the sizes: answered by doing nothing.
    unsafe { prebuild(t, &inputs, std::ptr::null(), std::ptr::null_mut()) };
    assert_eq!(count("WENT ON rt: prebuild sizes asked for with nowhere to put them"), 1);
    // A list that is not gfx's: skipped, S_OK (the game goes on only on S_OK).
    let d = [D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC::default()];
    let blob = [0u64];
    let hr = unsafe { rehydrate(t, std::ptr::null_mut(), 1, d.as_ptr(), blob.as_ptr()) };
    assert_eq!(hr, HRESULT(0));
    assert_eq!(count("WENT ON rt: a list that is not one of gfx's"), 1);
    // The tables the converted walks would ask for: none, not a stop.
    assert_eq!((rt::structure(0x1000), rt::geometry_table()), (None, 0));
}
