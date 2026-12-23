//! Beam Search ueber `Step`, bewertet durch Messung oder eine andere Rangfolge.

use crate::space::{Step, replay, steps};
use kw_ir::loops::Program;
use kw_passes::{LowerError, Problem};
use std::collections::HashSet;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Limits {
    /// So viele Plaene leben je Runde weiter.
    pub width: usize,
    /// Laengste Schrittfolge.
    pub depth: usize,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            width: 4,
            depth: 16,
        }
    }
}

/// Ein Plan und das Programm aus genau diesem Kernel (`Problem::alone`).
#[derive(Clone, PartialEq, Debug)]
pub struct Variant {
    pub steps: Vec<Step>,
    pub program: Program,
}

impl Variant {
    pub fn new(p: &Problem, steps: Vec<Step>) -> Result<Self, LowerError> {
        let program = p.alone(&replay(&steps))?;
        Ok(Self { steps, program })
    }
}

/// Eine Variante mit ihrer Bewertung in Sekunden.
#[derive(Clone, PartialEq, Debug)]
pub struct Candidate {
    pub variant: Variant,
    pub seconds: f64,
}

#[derive(Clone, PartialEq, Debug)]
pub enum SearchError<E> {
    Lower(LowerError),
    Score(E),
}

/// Sucht schnelle Plaene fuer `p`. `score` bewertet mehrere Varianten auf einmal und antwortet in
/// deren Reihenfolge mit Sekunden.
///
/// Endet, wenn eine Runde den besten Plan nicht mehr verbessert, oder nach `limits.depth` Schritten.
/// Liefert alles, was bewertet wurde, aufsteigend nach Zeit; bei Gleichstand der kuerzere Weg zuerst.
pub fn search<E>(
    p: &Problem,
    limits: Limits,
    mut score: impl FnMut(&[Variant]) -> Result<Vec<f64>, E>,
) -> Result<Vec<Candidate>, SearchError<E>> {
    let mut seen = HashSet::new();
    let mut fresh = |v: &Variant| {
        let launch = &v.program.launches[0];
        seen.insert((v.program.kernels[0].clone(), launch.args.clone()))
    };
    let mut rate = |new: Vec<Variant>| {
        let times = score(&new).map_err(SearchError::Score)?;
        let rated = new.into_iter().zip(times);
        let mut out: Vec<_> = rated
            .map(|(variant, seconds)| Candidate { variant, seconds })
            .collect();
        out.sort_by(|a, b| a.seconds.total_cmp(&b.seconds));
        Ok(out)
    };
    let start = Variant::new(p, Vec::new()).map_err(SearchError::Lower)?;
    fresh(&start);
    let mut beam = rate(vec![start])?;
    let mut all = beam.clone();
    for _ in 0..limits.depth {
        let mut new = Vec::new();
        for Candidate { variant, .. } in &beam {
            let plan = replay(&variant.steps);
            for step in steps(p, &plan, &variant.program.kernels[0]) {
                let path = [variant.steps.as_slice(), &[step]].concat();
                match Variant::new(p, path) {
                    // Sonst ein Schritt ohne Wirkung oder auf einem zweiten Weg erreicht.
                    Ok(v) if fresh(&v) => new.push(v),
                    Ok(_) => {}
                    Err(LowerError::TooManyThreads(_) | LowerError::TooSlow(_)) => {}
                    Err(e) => return Err(SearchError::Lower(e)),
                }
            }
        }
        if new.is_empty() {
            break;
        }
        let best = all[0].seconds;
        beam = rate(new)?;
        all.extend(beam.iter().cloned());
        all.sort_by(|a, b| a.seconds.total_cmp(&b.seconds));
        beam.truncate(limits.width);
        if all[0].seconds >= best {
            break;
        }
    }
    Ok(all)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::convert::Infallible;

    const PRODUCT: &str = "\
%0 = input 0 : f32[128, 64]
%1 = input 1 : f32[64, 96]
%2 = matmul %0, %1 : f32[128, 96]
return %2";

    /// Kuenstliche, aber je Kernel feste Zeit.
    fn time(v: &Variant) -> f64 {
        let text = v.program.kernels[0].to_string();
        let hash = text
            .bytes()
            .fold(7u32, |h, b| h.wrapping_mul(31) ^ u32::from(b));
        1.0 + f64::from(hash % 1000)
    }

    #[test]
    fn rates_every_kernel_once_and_replays_what_it_found() {
        let p = Problem::parse(PRODUCT).unwrap();
        let (mut best, mut count) = (f64::INFINITY, 0);
        let found = search(&p, Limits::default(), |vs: &[Variant]| {
            count += vs.len();
            let t: Vec<_> = vs.iter().map(time).collect();
            best = t.iter().copied().fold(best, f64::min);
            Ok::<_, Infallible>(t)
        })
        .unwrap();
        assert_eq!((found[0].seconds, found.len()), (best, count));
        assert!(found.is_sorted_by(|a, b| a.seconds <= b.seconds));
        assert!(
            found[0].variant.steps.len() > 1,
            "{:?}",
            found[0].variant.steps
        );
        let kernels: HashSet<_> = found
            .iter()
            .map(|c| &c.variant.program.kernels[0])
            .collect();
        assert_eq!(kernels.len(), count);
        for c in &found {
            let again = Variant::new(&p, c.variant.steps.clone()).unwrap();
            assert_eq!(again, c.variant);
        }
    }

    #[test]
    fn the_fixed_rules_win_ties() {
        let p = Problem::parse(PRODUCT).unwrap();
        let same = |vs: &[Variant]| Ok::<_, Infallible>(vec![1.0; vs.len()]);
        let found = search(&p, Limits::default(), same).unwrap();
        assert!(found[0].variant.steps.is_empty());
    }
}
