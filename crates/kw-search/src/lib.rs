//! Suche nach dem schnellsten Plan je Kernel. Entwurf: `docs/design/03-suche.md`.

mod beam;
mod measure;
mod space;

pub use beam::{Candidate, Found, Limits, SearchError, search};
pub use measure::{Stopwatch, median};
pub use space::{Step, kernel, random, replay, steps};
