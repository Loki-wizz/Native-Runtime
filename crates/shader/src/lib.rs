//! shader: the converter from console GPU machine code to HLSL and DXC, and its disk cache.

pub mod cache;
pub mod link;
pub mod rectgs;
pub mod census;
pub mod container;
pub mod fssm;
pub mod dxc;
pub mod isa;
pub mod isa_ops;
pub mod layout;
pub mod lift;
pub mod mask;
pub mod overrides;
pub mod show;
/// The combined vertex-and-primitive stage (lane B; lane D does not edit this folder).
pub mod ngg;
pub mod pack;
pub mod psin;
pub mod rootsig;
pub mod sig;
pub mod sin;
pub mod store;
pub mod structure;
/// Lane F's walks (ray tracing); lane D does not edit this folder.
pub mod walks;
/// Lane F's reference executor (console programs on the processor); lane D does not edit this folder.
pub mod reference;

/// The console-only imports this crate answers, for the binder in `host`.
pub fn exports() -> host::Exports {
    &[]
}

/// Where extracted program containers go: `cache_dir()\shader\programs\<key>.prog`.
pub fn programs_dir() -> std::path::PathBuf {
    host::paths::cache_dir().join("shader").join("programs")
}
