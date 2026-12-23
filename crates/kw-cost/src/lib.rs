//! Gelerntes Kostenmodell: sagt voraus, wie viel schneller ein Plan ist als das feste Regelwerk.
//! Entwurf: `docs/design/04-kostenmodell.md`.

mod boost;
mod data;
mod features;
mod model;
mod trace;

pub use boost::{Forest, Growth};
pub use data::{Group, Lens, family, hero};
pub use features::{FEATURES, KINDS, Kind};
pub use model::{Example, GROWTH, Model};
