//! The card contract (diag and test builds; `VICTORY_CONTRACTS=0` off): at device creation, what
//! the card grants against what gfx and the translated programs assume. One line per assumption
//! the card does not meet ("gfx: card contract: <what> needs <x>, the card gives <y>"), counted;
//! one line with everything it was asked. Never a stop (gfx's own stops at their uses remain).

use std::ffi::c_void;
use windows::Win32::Graphics::Direct3D::*;
use windows::Win32::Graphics::Direct3D12::*;

static UNMET: host::Counter = host::Counter::new("gfx: card contract: assumptions the card does not meet (named in the log)");

fn ask<T: Default>(dev: &ID3D12Device, f: D3D12_FEATURE, mut t: T) -> Option<T> {
    unsafe { dev.CheckFeatureSupport(f, &mut t as *mut T as *mut c_void, std::mem::size_of::<T>() as u32) }.ok().map(|_| t)
}

/// One assumption: met or named.
fn need(what: &str, needs: impl std::fmt::Display, gives: impl std::fmt::Display, met: bool) {
    if !met {
        UNMET.hit();
        host::log!("gfx: card contract: {what} needs {needs}, the card gives {gives}");
    }
}

pub(crate) fn check(dev: &ID3D12Device) {
    if !crate::engine::contract::on() {
        return;
    }
    let o = ask(dev, D3D12_FEATURE_D3D12_OPTIONS, D3D12_FEATURE_DATA_D3D12_OPTIONS::default()).unwrap_or_default();
    let o1 = ask(dev, D3D12_FEATURE_D3D12_OPTIONS1, D3D12_FEATURE_DATA_D3D12_OPTIONS1::default()).unwrap_or_default();
    let o5 = ask(dev, D3D12_FEATURE_D3D12_OPTIONS5, D3D12_FEATURE_DATA_D3D12_OPTIONS5::default()).unwrap_or_default();
    let o7 = ask(dev, D3D12_FEATURE_D3D12_OPTIONS7, D3D12_FEATURE_DATA_D3D12_OPTIONS7::default()).unwrap_or_default();
    let o12 = ask(dev, D3D12_FEATURE_D3D12_OPTIONS12, D3D12_FEATURE_DATA_D3D12_OPTIONS12::default()).unwrap_or_default();
    let o16 = ask(dev, D3D12_FEATURE_D3D12_OPTIONS16, D3D12_FEATURE_DATA_D3D12_OPTIONS16::default());
    let o19 = ask(dev, D3D12_FEATURE_D3D12_OPTIONS19, D3D12_FEATURE_DATA_D3D12_OPTIONS19::default());
    let sm = ask(dev, D3D12_FEATURE_SHADER_MODEL, D3D12_FEATURE_DATA_SHADER_MODEL { HighestShaderModel: D3D_SHADER_MODEL_6_8 })
        .or_else(|| ask(dev, D3D12_FEATURE_SHADER_MODEL, D3D12_FEATURE_DATA_SHADER_MODEL { HighestShaderModel: D3D_SHADER_MODEL_6_6 }))
        .map_or(0, |s| s.HighestShaderModel.0);
    let rs = ask(dev, D3D12_FEATURE_ROOT_SIGNATURE, D3D12_FEATURE_DATA_ROOT_SIGNATURE { HighestVersion: D3D_ROOT_SIGNATURE_VERSION_1_1 }).map_or(0, |r| r.HighestVersion.0);

    // The translated programs: shader model 6.6 (heap-indexed views and samplers, engine.rs's
    // profiles) on resource binding tier 3 with root signature 1.1.
    need("shader model (the translated programs' profile)", "6.6 (0x66)", format!("{sm:#x}"), sm >= D3D_SHADER_MODEL_6_6.0);
    need("resource binding tier (heap-indexed views)", 3, o.ResourceBindingTier.0, o.ResourceBindingTier.0 >= 3);
    need("root signature version", "1.1 (2)", rs, rs >= D3D_ROOT_SIGNATURE_VERSION_1_1.0);
    // The game's layouts and gfx's barriers.
    need("enhanced barriers", true, o12.EnhancedBarriersSupported.as_bool(), o12.EnhancedBarriersSupported.as_bool());
    // Lane G's mesh programs: tier 1's limits (256 vertices, 256 primitives, 32 KiB of outputs,
    // 128 threads a group) are what meshfit sizes to.
    need("mesh shader tier (lane G's 256/256/32 KiB/128-thread groups)", 1, o7.MeshShaderTier.0, o7.MeshShaderTier.0 >= D3D12_MESH_SHADER_TIER_1.0);
    // Native ray tracing (rt): inline ray queries are tier 1.1.
    need("ray tracing tier (inline queries)", "1.1 (11)", o5.RaytracingTier.0, o5.RaytracingTier.0 >= D3D12_RAYTRACING_TIER_1_1.0);
    // Lane H's wave forms: console wave64 programs run as 32- or 64-lane host waves.
    need("wave operations", true, o1.WaveOps.as_bool(), o1.WaveOps.as_bool());
    need("host wave width (lane H's wave32/wave64 forms)", "32 or 64", format!("{}..{}", o1.WaveLaneCountMin, o1.WaveLaneCountMax), o1.WaveLaneCountMin >= 32 && o1.WaveLaneCountMax <= 64 || [32, 64].contains(&o1.WaveLaneCountMin));
    // Typed unordered loads of formats past R32 (the console loads any typed UAV).
    need("typed UAV loads of additional formats", true, o.TypedUAVLoadAdditionalFormats.as_bool(), o.TypedUAVLoadAdditionalFormats.as_bool());
    // gfx's view heap: views.rs sizes it from OPTIONS19 (or a probe) and assumes 1,000,000 at
    // least (the game's ring folds onto what there is; the fold's line names the game's need).
    let views = o19.map_or(0, |o| o.MaxViewDescriptorHeapSize);
    need("shader-visible view heap", "1,000,000 slots", views, views == 0 || views >= 1_000_000);
    host::log!(
        "gfx: card contract: asked: shader model {sm:#x}, binding tier {}, tiled tier {}, root signature {rs}, enhanced barriers {}, mesh tier {}, ray tracing tier {}, waves {} ({}..{} lanes, {} in all), int64 ops {}, typed UAV loads {}, GPU upload heaps {}, view heap {views}, sampler heap {}",
        o.ResourceBindingTier.0,
        o.TiledResourcesTier.0,
        o12.EnhancedBarriersSupported.as_bool(),
        o7.MeshShaderTier.0,
        o5.RaytracingTier.0,
        o1.WaveOps.as_bool(),
        o1.WaveLaneCountMin,
        o1.WaveLaneCountMax,
        o1.TotalLaneCount,
        o1.Int64ShaderOps.as_bool(),
        o.TypedUAVLoadAdditionalFormats.as_bool(),
        o16.map_or("not said".to_string(), |o| o.GPUUploadHeapSupported.as_bool().to_string()),
        o19.map_or("not said".to_string(), |o| o.MaxSamplerDescriptorHeapSize.to_string()),
    );
}

/// The game's view table against the host heap (views.rs): its slots fit, or the ring folds.
pub(crate) fn view_table(game_slots: usize, host: u32) {
    if crate::engine::contract::on() {
        need("the game's view table", format!("{game_slots} host slots to map one to one"), format!("{host} (the ring folds onto whole chunks)"), game_slots <= host as usize);
    }
}
