use crate::boost::{Forest, Growth};
use crate::data::Group;
use crate::features::{FEATURES, Kind};

/// Gemessener Plan einer Aufgabe.
#[derive(Clone, PartialEq, Debug)]
pub struct Example {
    /// Siehe `Lens::look`.
    pub x: Vec<f64>,
    /// ln(Zeit / Zeit des Regelwerks)
    pub y: f64,
}

/// Von Hand gesetzt, bevor es Ergebnisse gab.
pub const GROWTH: Growth = Growth {
    trees: 200,
    depth: 5,
    rate: 0.1,
    leaf: 20.0,
    shrink: 5.0,
};

#[derive(Clone, PartialEq, Debug)]
pub struct Model {
    forest: Forest,
    /// Je Wert von `Lens::look`: sieht das Modell ihn?
    shown: Vec<bool>,
}

impl Model {
    /// Lernt nur aus Merkmalen der Arten `kinds`. Jede Aufgabe zaehlt gleich viel, egal wie viele ihrer
    /// Plaene gemessen sind.
    pub fn train(groups: &[&Group], growth: Growth, kinds: &[Kind]) -> Self {
        let both = FEATURES.iter().chain(&FEATURES);
        let shown: Vec<bool> = both.map(|(_, k)| kinds.contains(k)).collect();
        let (mut x, mut y, mut weight) = (Vec::new(), Vec::new(), Vec::new());
        for g in groups {
            for e in &g.examples {
                x.push(mask(&e.x, &shown));
                y.push(e.y);
                weight.push(100.0 / g.examples.len() as f64);
            }
        }
        Self {
            forest: Forest::grow(&x, &y, &weight, growth),
            shown,
        }
    }

    /// Geschaetztes ln(Zeit / Zeit des Regelwerks).
    pub fn predict(&self, x: &[f64]) -> f64 {
        self.forest.predict(&mask(x, &self.shown))
    }
}

fn mask(x: &[f64], shown: &[bool]) -> Vec<f64> {
    let kept = x.iter().zip(shown).filter(|(_, s)| **s);
    kept.map(|(v, _)| *v).collect()
}
