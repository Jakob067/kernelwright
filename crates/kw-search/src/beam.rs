//! Beam Search ueber `Step`, bewertet durch Messung oder eine andere Rangfolge.

use crate::space::{Step, kernel, replay, steps};
use kw_ir::loops::Kernel;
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
        Self { width: 4, depth: 6 }
    }
}

/// Ein Plan mit seinem Kernel und der Bewertung in Sekunden.
#[derive(Clone, PartialEq, Debug)]
pub struct Candidate {
    pub steps: Vec<Step>,
    pub kernel: Kernel,
    pub seconds: f64,
}

#[derive(Clone, PartialEq, Debug)]
pub struct Found {
    /// Aufsteigend nach Zeit; `[0]` ist der beste Plan.
    pub beam: Vec<Candidate>,
    /// Bewertung des festen Regelwerks.
    pub fixed: f64,
    /// Verschiedene Kernel, die bewertet wurden.
    pub tried: usize,
}

#[derive(Clone, PartialEq, Debug)]
pub enum SearchError<E> {
    Lower(LowerError),
    Score(E),
}

/// Sucht den schnellsten Plan fuer `p`. `score` bewertet mehrere Kernel derselben Aufgabe auf einmal
/// und antwortet in deren Reihenfolge mit Sekunden; `None` heisst nicht ausfuehrbar.
///
/// Endet, wenn eine Runde den besten Plan nicht mehr verbessert, oder nach `limits.depth` Schritten.
pub fn search<E>(
    p: &Problem,
    limits: Limits,
    mut score: impl FnMut(&[Kernel]) -> Result<Vec<Option<f64>>, E>,
) -> Result<Found, SearchError<E>> {
    let start = kernel(p, &replay([])).map_err(SearchError::Lower)?;
    let first = score(std::slice::from_ref(&start)).map_err(SearchError::Score)?;
    let fixed = first.first().copied().flatten().unwrap_or(f64::INFINITY);
    let mut seen = HashSet::from([start.clone()]);
    let mut all = vec![Candidate {
        steps: Vec::new(),
        kernel: start,
        seconds: fixed,
    }];
    let mut beam = all.clone();
    for _ in 0..limits.depth {
        let mut new = Vec::new();
        for c in &beam {
            for step in steps(p, &replay(&c.steps), &c.kernel) {
                let path = [c.steps.as_slice(), &[step]].concat();
                match kernel(p, &replay(&path)) {
                    Ok(k) if seen.insert(k.clone()) => new.push((path, k)),
                    // Schritt ohne Wirkung oder auf einem zweiten Weg erreicht.
                    Ok(_) => {}
                    Err(LowerError::TooManyThreads(_) | LowerError::TooSlow(_)) => {}
                    Err(e) => return Err(SearchError::Lower(e)),
                }
            }
        }
        if new.is_empty() {
            break;
        }
        let kernels: Vec<Kernel> = new.iter().map(|(_, k)| k.clone()).collect();
        let times = score(&kernels).map_err(SearchError::Score)?;
        let best = all[0].seconds;
        let scored = new
            .into_iter()
            .zip(times)
            .filter_map(|((steps, kernel), t)| {
                Some(Candidate {
                    steps,
                    kernel,
                    seconds: t?,
                })
            });
        let mut next: Vec<Candidate> = scored.collect();
        next.sort_by(|a, b| a.seconds.total_cmp(&b.seconds));
        next.truncate(limits.width);
        all.extend(next.iter().cloned());
        all.sort_by(|a, b| a.seconds.total_cmp(&b.seconds));
        beam = next;
        if all[0].seconds >= best {
            break;
        }
    }
    all.truncate(limits.width.max(1));
    Ok(Found {
        beam: all,
        fixed,
        tried: seen.len(),
    })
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
    fn time(k: &Kernel) -> f64 {
        let hash = k
            .to_string()
            .bytes()
            .fold(7u32, |h, b| h.wrapping_mul(31) ^ u32::from(b));
        1.0 + f64::from(hash % 1000)
    }

    #[test]
    fn finds_the_best_of_what_it_tried_and_replays_it() {
        let p = Problem::parse(PRODUCT).unwrap();
        let mut best = f64::INFINITY;
        let mut count = 0;
        let found = search(&p, Limits::default(), |ks: &[Kernel]| {
            count += ks.len();
            let t: Vec<_> = ks.iter().map(|k| Some(time(k))).collect();
            best = t.iter().flatten().copied().fold(best, f64::min);
            Ok::<_, Infallible>(t)
        })
        .unwrap();
        assert_eq!(found.beam[0].seconds, best);
        assert_eq!(
            found.tried, count,
            "jeder Kernel wird genau einmal bewertet"
        );
        assert!(found.beam.is_sorted_by(|a, b| a.seconds <= b.seconds));
        for c in &found.beam {
            assert_eq!(kernel(&p, &replay(&c.steps)).unwrap(), c.kernel);
        }
    }

    #[test]
    fn the_fixed_rules_win_ties_and_unrunnable_plans_never_win() {
        let p = Problem::parse(PRODUCT).unwrap();
        let same = |ks: &[Kernel]| Ok::<_, Infallible>(vec![Some(1.0); ks.len()]);
        let found = search(&p, Limits::default(), same).unwrap();
        assert_eq!((found.beam[0].steps.len(), found.beam[0].seconds), (0, 1.0));

        let mut first = true;
        let broken = |ks: &[Kernel]| {
            let t = if std::mem::take(&mut first) {
                Some(1.0)
            } else {
                None
            };
            Ok::<_, Infallible>(vec![t; ks.len()])
        };
        let found = search(&p, Limits::default(), broken).unwrap();
        assert_eq!(found.beam.len(), 1);
    }
}
