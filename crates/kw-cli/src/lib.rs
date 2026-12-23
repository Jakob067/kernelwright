//! Differenztests: Zufallsgraphen, PyTorch als Orakel, automatisches Verkleinern.

pub mod case;
pub mod check;
pub mod edges;
pub mod fuzz;
pub mod generate;
#[cfg(target_os = "macos")]
mod gpu;
pub mod mutate;
pub mod oracle;
pub mod rng;
pub mod shrink;
pub mod subject;
