//! gfx: the graphics objects: device, lists, queues, fences, heaps, descriptors, pipelines, present.

/// The console-only imports this crate answers, for the binder in `host`.
pub fn exports() -> host::Exports {
    &[]
}
