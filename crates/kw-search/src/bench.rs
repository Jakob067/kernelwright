//! Messplatz fuer einen herausgeloesten Kernel: alle Varianten rechnen auf denselben Puffern.

use crate::beam::{Limits, SearchError, Variant, search};
use crate::measure::{Stopwatch, median};
use kw_ir::loops::Kernel;
use kw_ir::{DType, FloatFormat, Graph, Op, Scalar, Ty};
use kw_passes::Problem;
use kw_runtime::{Backend, Call, Executable, RuntimeError};
use std::time::Duration;

/// Zum Aussortieren reicht das.
const ROUGH: Stopwatch = Stopwatch {
    sample: Duration::from_micros(200),
    rounds: 5,
};
/// So viele Varianten treten nach der Suche noch einmal genauer gegeneinander an.
const FINALISTS: usize = 8;
/// Threads zum Kompilieren.
const COMPILERS: usize = 6;

/// Feste Pseudozufallswerte: Gleitkomma in [-1, 1), Ganzzahlen in [0, `below`).
pub fn values(ty: &Ty, below: u64) -> Vec<u8> {
    let mut x = 1u64;
    let mut next = || {
        x = x.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        x >> 40
    };
    let mut out = Vec::with_capacity(ty.shape.numel() as usize * ty.dtype.size_bytes());
    for _ in 0..ty.shape.numel() {
        let r = next();
        let x = r as f64 / f64::from(1 << 23) - 1.0;
        let value = match ty.dtype {
            DType::Bool => Scalar::Bool(r & 1 == 1),
            DType::I32 => Scalar::I32((r % below) as i32),
            DType::I64 => Scalar::I64((r % below) as i64),
            DType::F32 => Scalar::f32(x as f32),
            DType::F16 => Scalar::F16(FloatFormat::F16.narrow(x) as u16),
            DType::BF16 => Scalar::BF16(FloatFormat::BF16.narrow(x) as u16),
        };
        value.write_le(&mut out);
    }
    out
}

/// Obergrenze fuer Ganzzahlen, mit der jeder `Gather` in `g` gueltige Indizes bekommt.
pub fn index_limit(g: &Graph) -> u64 {
    let axis = |op: &Op| match op {
        Op::Gather { data, axis, .. } => g.dims(*data).get(usize::from(*axis)).copied(),
        _ => None,
    };
    let limits = g.nodes().iter().filter_map(|n| axis(&n.op));
    limits.min().unwrap_or(1000).clamp(1, 1000)
}

pub struct Bench<'a, B: Backend> {
    device: &'a B,
    inputs: Vec<B::Buffer>,
    output: [B::Buffer; 1],
}

impl<'a, B: Backend + Sync> Bench<'a, B> {
    pub fn new(device: &'a B, p: &Problem) -> Result<Self, RuntimeError> {
        let g = &p.graph;
        let filled = |t: &Ty| {
            let data = values(t, index_limit(g));
            let mut b = device.alloc(data.len())?;
            device.upload(&mut b, &data)?;
            Ok::<_, RuntimeError>(b)
        };
        let inputs = g.input_types().into_iter().map(filled);
        Ok(Self {
            device,
            inputs: inputs.collect::<Result<_, _>>()?,
            output: [filled(g.ty(g.outputs()[0]))?],
        })
    }

    /// Sekunden je Start, je Variante eine Zeile.
    pub fn time(
        &self,
        variants: &[Variant],
        watch: Stopwatch,
    ) -> Result<Vec<Vec<f64>>, RuntimeError> {
        let kernels: Vec<Kernel> = variants
            .iter()
            .map(|v| v.program.kernels[0].clone())
            .collect();
        let share = kernels.len().div_ceil(COMPILERS).max(1);
        std::thread::scope(|s| {
            let parts = kernels.chunks(share);
            let jobs: Vec<_> = parts
                .map(|k| s.spawn(|| self.device.compile(k).map(|_| ())))
                .collect();
            for j in jobs {
                j.join().unwrap_or_else(|p| std::panic::resume_unwind(p))?;
            }
            Ok::<_, RuntimeError>(())
        })?;
        let ready = variants
            .iter()
            .map(|v| Executable::new(self.device, v.program.clone()));
        let ready: Vec<_> = ready.collect::<Result<_, _>>()?;
        let mut calls: Vec<Call<B>> = Vec::new();
        for e in &ready {
            calls.extend(e.calls(&self.inputs, &self.output, true)?);
        }
        watch.time(self.device, &calls)
    }
}

/// Ergebnis einer Suche an der GPU, Zeiten in Sekunden.
#[derive(Clone, PartialEq, Debug)]
pub struct Outcome {
    /// Bester Plan; leer, wenn das feste Regelwerk nicht zu schlagen war.
    pub best: Variant,
    /// Alle groben Messungen, aufsteigend.
    pub tried: Vec<(Vec<crate::Step>, f64)>,
    /// Unabhaengige Nachmessung: Regelwerk, Fund und noch einmal das Regelwerk.
    pub fixed: Vec<f64>,
    pub found: Vec<f64>,
    pub again: Vec<f64>,
}

impl Outcome {
    /// Beschleunigung gegen das Regelwerk; 1, wenn der Fund das Regelwerk ist.
    pub fn speedup(&self) -> f64 {
        if self.best.steps.is_empty() {
            return 1.0;
        }
        median(&self.fixed) / median(&self.found)
    }

    /// Dasselbe Verhaeltnis zwischen zwei Messungen desselben Kernels.
    pub fn noise(&self) -> f64 {
        median(&self.fixed) / median(&self.again)
    }
}

/// Sucht mit groben Messungen, laesst die besten genauer gegeneinander antreten und misst den
/// Gewinner danach neu: seine Zeit aus der Auswahl ist geschoent.
pub fn tune<B: Backend + Sync>(
    device: &B,
    p: &Problem,
    limits: Limits,
) -> Result<Outcome, SearchError<RuntimeError>> {
    let bench = Bench::new(device, p).map_err(SearchError::Score)?;
    let medians = |t: Vec<Vec<f64>>| t.iter().map(|t| median(t)).collect::<Vec<_>>();
    let time = |v: &[Variant], w| bench.time(v, w);
    let all = search(p, limits, |v| time(v, ROUGH).map(medians))?;
    let start = Variant::new(p, Vec::new()).map_err(SearchError::Lower)?;
    let mut finalists = vec![start.clone()];
    let others = all.iter().filter(|c| !c.variant.steps.is_empty());
    finalists.extend(others.take(FINALISTS).map(|c| c.variant.clone()));
    let times = time(&finalists, Stopwatch::default()).map_err(SearchError::Score)?;
    let times = medians(times);
    let best = (0..finalists.len()).min_by(|&a, &b| times[a].total_cmp(&times[b]));
    let best = finalists.swap_remove(best.unwrap_or(0));
    let three = [start.clone(), best.clone(), start];
    let last = time(&three, Stopwatch::default()).map_err(SearchError::Score)?;
    let mut last = last.into_iter();
    let mut next = || last.next().unwrap_or_default();
    Ok(Outcome {
        fixed: next(),
        found: next(),
        again: next(),
        best,
        tried: all
            .into_iter()
            .map(|c| (c.variant.steps, c.seconds))
            .collect(),
    })
}
