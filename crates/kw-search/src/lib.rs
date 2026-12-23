//! Suche nach dem schnellsten Plan je Kernel. Entwurf: `docs/design/03-suche.md`.

mod beam;
mod bench;
mod db;
mod measure;
mod space;

pub use beam::{Candidate, Limits, SearchError, Variant, search};
pub use bench::{Bench, Duel, FINALISTS, ROUGH, confirm, duel, index_limit, ratio, tune, values};
pub use db::{Db, Record, parse_steps, steps_text};
pub use measure::{Stopwatch, median, median_interval, quantile};
pub use space::{Step, kernel, random, replay, steps};
