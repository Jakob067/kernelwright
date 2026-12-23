//! Graph-IR -> Schleifen-IR.
//!
//! `lower` = `decompose` (Composite aufloesen) -> ein naiver, sequenzieller Kernel je Rechenknoten
//! -> `parallelize` (feste Abbildung auf Gruppen und Threads). Alles reine Funktionen.

mod decompose;
mod kernel;
mod program;
mod schedule;

pub use program::{LowerError, Options, lower};
pub use schedule::parallelize;
