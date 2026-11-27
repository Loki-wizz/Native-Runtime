//! sys: answers for the console-only system functions: system services, lifecycle, input, audio, the processor and affinity answers.

/// The console-only imports this crate answers, for the binder in `host`.
pub fn exports() -> host::Exports {
    &[]
}
