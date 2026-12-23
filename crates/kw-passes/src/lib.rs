//! Graph-IR -> Schleifen-IR.
//!
//! `lower` = `decompose` (Composite aufloesen) -> je Puffer ein Kernel nach einem festen `Schedule`.
//! Alles reine Funktionen.

mod cost;
mod decompose;
mod kernel;
mod program;
mod region;
mod schedule;

pub use program::{LowerError, Options, lower};
pub use schedule::Schedule;
