//! Graph-IR -> Schleifen-IR.
//!
//! `lower` = `decompose` (Composite aufloesen) -> `fuse` (wer einen Puffer bekommt) -> je Puffer ein
//! Kernel nach einem festen `Schedule`. Alles reine Funktionen.

mod cost;
mod decompose;
mod fuse;
mod kernel;
mod program;
mod region;
mod schedule;

pub use cost::estimate;
pub use program::{LowerError, Options, lower};
pub use schedule::Schedule;
