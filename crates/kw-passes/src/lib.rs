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
mod problem;
mod program;
mod region;
mod schedule;

pub use cost::{Estimate, estimate};
pub use problem::{Problem, ProblemError};
pub use program::{LowerError, MAX_THREADS, Options, lower, lower_fixed, lower_planned};
pub use schedule::Schedule;
