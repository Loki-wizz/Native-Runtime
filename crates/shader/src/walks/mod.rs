//! Ray walks recognised in the console programs and emitted as hardware ray queries (lane F).
//!
//! What a walk is on the console: a loop in a compute program around `image_bvh_intersect_ray`
//! (or its 64-bit form), which tests a ray against one node of the console's structure and
//! returns either up to four child node pointers or a triangle candidate (distance, barycentric
//! numerators). The loop keeps its own stack, moves the ray into an instance's space at an
//! instance node (after the instance-mask test), runs the game's accept code (its alpha test)
//! on triangle candidates, and keeps the best hit. After the loop the program reads the hit's
//! instance record and triangle node.
//!
//! What replaces it (plan 8), per walk site:
//! - the recogniser finds the loop from the intersect instruction outwards: the node fetch, the
//!   stack, the instance step with its mask test, the candidate test and the accept code, and
//!   the loop's live-outs. It names the site's mask form (literal, register, other) and whether
//!   the loop ends at its first accepted hit (plan 16A, first-hit rays);
//! - the emitter writes one `RayQuery<flags>` with `TraceRayInline(structure, flags, mask, ray)`
//!   from the walk's own origin, direction, extent and mask; a `Proceed()` loop that runs the
//!   game's accept code on non-opaque triangle candidates only; and the live-outs from the
//!   committed hit (distance, instance index, geometry index, primitive index, barycentrics)
//!   plus `rt`'s two tables: per instance (the game's 64-byte instance description, then the
//!   geometry base of its structure and a found mark) and per geometry (the game's vertex and
//!   index addresses, formats, counts, flags, transform), indexed by the instance's geometry
//!   base plus the committed geometry index;
//! - a site whose mask is not known passes every candidate to the accept code (correct,
//!   slower); a site not recognised keeps a software box and triangle walk, counted.
//!
//! Grading: each converted program against the same program with every candidate non-opaque,
//! and small scenes on the software renderer against a processor reference; agreement above
//! 99.9 % per program.
//!
//! Waits on `crate::isa::decode` for the 64 walk programs (list: `scratch\port\lane-f-walks.tsv`).
