//! The console's combined vertex-and-primitive stage ("NGG", slot 2 of a graphics record): one
//! 64-lane program that computes vertices and exports primitives (lane B, a separable part of
//! lane D's crate; lane D owns the emitters and the lifter's body).
//!
//! From AMD's RDNA 2 instruction-set guide: export target 20 is primitive data and 12-16 are
//! positions (11.1, EXP encoding); the primitive shader exports position and primitive data and
//! must first request output space with the ALLOC_REQ message (11.3); that message is s_sendmsg
//! type 9, "GS alloc req", with M0[9:0] the number of vertices and M0[22:12] the number of
//! primitives (12.5.1). The guide does not give the primitive data word's layout or the stage's
//! launch registers: those are read from the programs and marked inferred.

pub mod census;
pub mod emit;
pub mod group;
mod corpus;
mod glift;
