//! Schleifen-IR -> Kernel-Quelltext. Reine Textausgabe, laeuft ohne GPU.

mod msl;

pub use msl::{CodegenError, msl, prelude};
