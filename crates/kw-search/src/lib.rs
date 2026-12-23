//! Suche nach dem schnellsten Plan je Kernel. Entwurf: `docs/design/03-suche.md`.

mod beam;
mod bench;
mod measure;
mod space;

pub use beam::{Candidate, Limits, SearchError, Variant, search};
pub use bench::{Bench, Outcome, index_limit, tune, values};
pub use measure::{Stopwatch, median};
pub use space::{Step, kernel, random, replay, steps};
