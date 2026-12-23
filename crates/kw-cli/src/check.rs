use crate::case::Case;
use crate::mutate::Mutant;
use kw_interp::{Bound, InterpError, Platform, Tensor, bounds, eval};
use kw_ir::{Scalar, format_scalar};
use std::fmt;

/// Relative Intervallbreite, ab der ein Vergleich kaum noch etwas aussagt; wird nur berichtet.
const WIDE: f64 = 0.01;

#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub struct Stats {
    pub elements: u64,
    pub exact: u64,
    pub ranged: u64,
    /// Teilmenge von `ranged` mit relativer Breite ueber 1 %.
    pub wide: u64,
    pub undecidable: u64,
    /// Teilmenge von `exact` mit NaN-Referenz.
    pub nan: u64,
}

impl Stats {
    pub fn add(&mut self, o: Self) {
        self.elements += o.elements;
        self.exact += o.exact;
        self.ranged += o.ranged;
        self.wide += o.wide;
        self.undecidable += o.undecidable;
        self.nan += o.nan;
    }
}

#[derive(Clone, PartialEq, Debug)]
pub struct Mismatch {
    pub output: usize,
    pub element: usize,
    pub want: Scalar,
    pub got: Scalar,
    pub bound: Bound,
}

impl fmt::Display for Mismatch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Ausgabe {} Element {}: Interpreter {}, Gegenseite {}, zulaessig {:?}",
            self.output,
            self.element,
            format_scalar(self.want),
            format_scalar(self.got),
            self.bound
        )
    }
}

/// Referenzwerte und Schranken der Ausgaben.
pub struct Reference {
    pub outputs: Vec<(Tensor, Vec<Bound>)>,
}

impl Reference {
    /// Mit `mutant` rechnet der Interpreter absichtlich falsch; die Schranken gehoeren weiterhin
    /// zum unveraenderten Graphen, sonst erklaerte der Mutant sich selbst fuer unentscheidbar.
    pub fn new(case: &Case, p: Platform, mutant: Option<&Mutant>) -> Result<Self, InterpError> {
        let g = &case.graph;
        let values = match mutant {
            None => eval(g, &case.inputs)?,
            Some(m) => m.eval(g, &case.inputs)?,
        };
        let b = bounds(g, &values, p)?;
        let outputs = g
            .outputs()
            .iter()
            .map(|o| (values[o.index()].clone(), b[o.index()].clone()))
            .collect();
        Ok(Self { outputs })
    }

    /// Vergleicht alle Elemente; liefert die erste Abweichung.
    pub fn compare(&self, got: &[Tensor]) -> Result<(Stats, Option<Mismatch>), String> {
        if got.len() != self.outputs.len() {
            return Err(format!(
                "{} Ausgaben statt {}",
                got.len(),
                self.outputs.len()
            ));
        }
        let mut stats = Stats::default();
        let mut first = None;
        for (output, ((want, bounds), got)) in self.outputs.iter().zip(got).enumerate() {
            if want.ty() != got.ty() {
                return Err(format!(
                    "Ausgabe {output}: {} statt {}",
                    got.ty(),
                    want.ty()
                ));
            }
            let pairs = want.data().iter().zip(got.data()).zip(bounds);
            for (element, ((&want, &got), &bound)) in pairs.enumerate() {
                stats.elements += 1;
                match bound {
                    Bound::Exact => {
                        stats.exact += 1;
                        stats.nan += u64::from(want.is_nan());
                    }
                    Bound::Range(lo, hi) => {
                        stats.ranged += 1;
                        let size = want.as_float().unwrap_or(0.0).abs();
                        stats.wide += u64::from(hi - lo > WIDE * size && hi - lo > 1e-30);
                    }
                    Bound::Unknown => stats.undecidable += 1,
                }
                if first.is_none() && !bound.admits(want, got) {
                    first = Some(Mismatch {
                        output,
                        element,
                        want,
                        got,
                        bound,
                    });
                }
            }
        }
        Ok((stats, first))
    }
}
