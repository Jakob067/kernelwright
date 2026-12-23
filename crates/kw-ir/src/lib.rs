//! Graph-IR (was berechnet wird) und Schleifen-IR (`loops`, wie es berechnet wird).
//! Vertraege: `docs/design/00-ir.md`.

mod extract;
mod float;
mod graph;
pub mod loops;
mod lower;
mod op;
mod text;
mod types;
mod verify;

pub use extract::extract;
pub use float::{FloatFormat, int_to_f64_odd};
pub use graph::{Graph, IrError, Node};
pub use lower::lower_composite;
pub use op::{BinaryOp, CmpOp, Composite, NodeId, Op, ReduceOp, UnaryOp, ViewOp};
pub use text::{ParseError, format_scalar, parse, parse_scalar};
pub use types::{DType, Scalar, Shape, Ty};
pub use verify::{VerifyError, verify};
