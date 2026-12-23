//! Referenz-Interpreter der Graph-IR: langsam, simpel, ohne Optimierungen. Er teilt keinen Code
//! mit dem Codegen. `eval` rechnet, `bounds` leitet daraus Toleranzen ab (DECISIONS.md, D8).
//! `run_program` fuehrt die Schleifen-IR sequenziell aus, das ist ihre Semantik; damit lassen sich
//! Absenkung und Passes ohne GPU pruefen.

mod bounds;
mod dot;
mod eval;
mod index;
mod loops;
mod tensor;

pub use bounds::{Bound, Platform, bounds};
pub use eval::{InterpError, eval, eval_outputs};
pub use loops::{MemoryError, run_program};
pub use tensor::{Tensor, TensorError};
