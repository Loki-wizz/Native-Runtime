//! shader: the converter from console GPU machine code to HLSL and DXC, and its disk cache.

/// The console-only imports this crate answers, for the binder in `host`.
pub fn exports() -> host::Exports {
    &[]
}
