//! Referenz-Interpreter der Graph-IR: langsam, simpel, ohne Optimierungen. Er teilt keinen Code
//! mit dem Codegen. `eval` rechnet, `bounds` leitet daraus Toleranzen ab (DECISIONS.md, D8).

mod bounds;
mod eval;
mod index;
mod tensor;

pub use bounds::{Bound, Platform, bounds};
pub use eval::{InterpError, eval, eval_outputs};
pub use tensor::{Tensor, TensorError};
