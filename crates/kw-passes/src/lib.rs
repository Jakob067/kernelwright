//! Graph-IR -> Schleifen-IR.
//!
//! `lower` = `layout` (Faltungen auf NHWC) -> `decompose` (Composite aufloesen) -> `fuse` (wer einen
//! Puffer bekommt) -> je Puffer ein Kernel nach einem festen `Schedule` -> `plan` (wo die Puffer
//! liegen). Alles reine Funktionen.

mod cost;
mod decompose;
mod fuse;
mod kernel;
mod layout;
mod memory;
mod program;
mod region;
mod schedule;

pub use cost::estimate;
pub use program::{LowerError, Options, lower, lower_fixed};
pub use schedule::Schedule;
