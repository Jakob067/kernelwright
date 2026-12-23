//! Zeitmessung. Alle Proben gehen ohne Pause hintereinander an die GPU: faellt sie dazwischen in den
//! Leerlauf, schwankt ihr Takt, und zwei Messungen desselben Kernels liegen um Prozente auseinander
//! statt um ein Promille (D47).

use kw_runtime::{Backend, Call, RuntimeError};
use std::time::Duration;

/// So lange laeuft die GPU, bevor eine Probe zaehlt.
const WARMUP: Duration = Duration::from_millis(2);
/// Kuerzere Starts als das gibt es nicht; schuetzt vor einer Division durch 0.
const SHORTEST: f64 = 1e-7;

#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Stopwatch {
    /// Dauer einer Probe. Ein kurzer Kernel laeuft darin mehrmals hintereinander.
    pub sample: Duration,
    /// Proben je Kandidat.
    pub rounds: usize,
}

impl Default for Stopwatch {
    fn default() -> Self {
        Self {
            sample: Duration::from_millis(1),
            rounds: 9,
        }
    }
}

impl Stopwatch {
    /// Sekunden je Lauf, je Kandidat eine Zeile. Ein Kandidat ist eine Folge von Starts, meist nur
    /// einer. Die Kandidaten wechseln sich ab und tauschen in jeder Runde die Plaetze. Vorbedingung: entweder schreiben alle in denselben Puffer, oder jeder Start
    /// haengt vom vorherigen ab; sonst duerfen sich Proben auf der GPU ueberlappen.
    pub fn time<B: Backend>(
        &self,
        device: &B,
        candidates: &[Vec<Call<B>>],
    ) -> Result<Vec<Vec<f64>>, RuntimeError> {
        let Some(first) = candidates.first() else {
            return Ok(Vec::new());
        };
        // Der erste Start laedt Code und Seitentabellen, erst der Rest sagt etwas ueber die Dauer.
        let once: Vec<Vec<Call<B>>> = candidates
            .iter()
            .flat_map(|c| [c.clone(), repeat(c, 4)])
            .collect();
        let rough = device.run_each(&once)?;
        let seconds: Vec<f64> = rough
            .chunks(2)
            .map(|t| (t[1].as_secs_f64() / 4.0).max(SHORTEST))
            .collect();
        let repeats: Vec<usize> = seconds
            .iter()
            .map(|s| (self.sample.as_secs_f64() / s).ceil().clamp(1.0, 5000.0) as usize)
            .collect();

        let warmup = (WARMUP.as_secs_f64() / seconds[0])
            .ceil()
            .clamp(1.0, 5000.0) as usize;
        let mut batches = vec![repeat(first, warmup)];
        let mut order = Vec::new();
        for round in 0..self.rounds {
            for i in 0..candidates.len() {
                let i = (i + round) % candidates.len();
                order.push(i);
                batches.push(repeat(&candidates[i], repeats[i]));
            }
        }
        let times = device.run_each(&batches)?;
        let mut out = vec![Vec::with_capacity(self.rounds); candidates.len()];
        for (i, t) in order.into_iter().zip(times.into_iter().skip(1)) {
            out[i].push(t.as_secs_f64() / repeats[i] as f64);
        }
        Ok(out)
    }
}

fn repeat<'a, B: Backend>(run: &[Call<'a, B>], times: usize) -> Vec<Call<'a, B>> {
    (0..times).flat_map(|_| run.iter().cloned()).collect()
}

/// 0 fuer eine leere Liste.
pub fn median(samples: &[f64]) -> f64 {
    let mut s = samples.to_vec();
    s.sort_by(f64::total_cmp);
    let n = s.len();
    match n {
        0 => 0.0,
        n if n % 2 == 1 => s[n / 2],
        n => (s[n / 2 - 1] + s[n / 2]) / 2.0,
    }
}

/// Verteilungsfreies 95-%-Intervall fuer den Median: die Messwerte auf den Raengen
/// n/2 -+ 1,96 * Wurzel(n)/2 (Binomialverteilung, Normalnaeherung).
pub fn median_interval(samples: &[f64]) -> (f64, f64) {
    let mut s = samples.to_vec();
    s.sort_by(f64::total_cmp);
    let Some(last) = s.len().checked_sub(1) else {
        return (0.0, 0.0);
    };
    let (middle, spread) = (s.len() as f64 / 2.0, 0.98 * (s.len() as f64).sqrt());
    let low = (middle - spread).floor().max(0.0) as usize;
    let high = (middle + spread).ceil() as usize;
    (s[low.min(last)], s[high.min(last)])
}

/// Anteil `q` der Werte liegt darunter; 0 fuer eine leere Liste.
pub fn quantile(samples: &[f64], q: f64) -> f64 {
    let mut s = samples.to_vec();
    s.sort_by(f64::total_cmp);
    let at = q * s.len().saturating_sub(1) as f64;
    s.get(at.round() as usize).copied().unwrap_or(0.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn order_statistics() {
        let s: Vec<f64> = (0..100).rev().map(f64::from).collect();
        assert_eq!(median(&s), 49.5);
        // 50 -+ 9,8
        assert_eq!(median_interval(&s), (40.0, 60.0));
        assert_eq!(quantile(&s, 0.25), 25.0);
        assert_eq!(median_interval(&[3.0]), (3.0, 3.0));
        assert_eq!((median(&[]), median_interval(&[])), (0.0, (0.0, 0.0)));
    }
}
