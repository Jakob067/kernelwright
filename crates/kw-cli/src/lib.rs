//! Differenztests: Zufallsgraphen, PyTorch als Orakel, automatisches Verkleinern.

pub mod case;
pub mod check;
pub mod edges;
pub mod fuzz;
pub mod generate;
#[cfg(target_os = "macos")]
mod gpu;
#[cfg(target_os = "macos")]
pub mod guided;
pub mod learn;
pub mod model;
pub mod mutate;
pub mod oracle;
#[cfg(target_os = "macos")]
pub mod profile;
pub mod rng;
pub mod shrink;
pub mod subject;
#[cfg(target_os = "macos")]
pub mod tune;
