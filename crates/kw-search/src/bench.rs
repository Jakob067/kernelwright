//! Messplatz fuer einen herausgeloesten Kernel: alle Varianten rechnen auf denselben Puffern.

use crate::beam::{Limits, SearchError, Variant, search};
use crate::db::Record;
use crate::measure::{Stopwatch, median};
use crate::space::Step;
use kw_ir::loops::Kernel;
use kw_ir::{DType, FloatFormat, Graph, Op, Scalar, Ty};
use kw_passes::Problem;
use kw_runtime::{Backend, Call, Executable, RuntimeError};
use std::time::Duration;

/// Zum Aussortieren reicht das.
pub const ROUGH: Stopwatch = Stopwatch {
    sample: Duration::from_micros(200),
    rounds: 5,
};
/// So viele Varianten treten nach der Suche noch einmal genauer gegeneinander an.
pub const FINALISTS: usize = 8;
/// Threads zum Kompilieren.
const COMPILERS: usize = 6;

/// Feste Pseudozufallswerte: Gleitkomma in [-0,25, 1), Ganzzahlen in [0, `below`). Meist positiv, damit
/// nicht jede zweite Wurzel einer Varianz NaN ist und der Vergleich etwas aussagt.
pub fn values(ty: &Ty, below: u64) -> Vec<u8> {
    let mut x = 1u64;
    let mut next = || {
        x = x.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        x >> 40
    };
    let mut out = Vec::with_capacity(ty.shape.numel() as usize * ty.dtype.size_bytes());
    for _ in 0..ty.shape.numel() {
        let r = next();
        let x = 1.25 * r as f64 / f64::from(1 << 24) - 0.25;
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
        let calls = ready
            .iter()
            .map(|e| e.calls(&self.inputs, &self.output, true));
        let calls: Vec<Vec<Call<B>>> = calls.collect::<Result<_, _>>()?;
        watch.time(self.device, &calls)
    }
}

/// Median der Verhaeltnisse je Runde.
pub fn ratio(times: &[f64], to: &[f64]) -> f64 {
    let each: Vec<f64> = times.iter().zip(to).map(|(t, to)| t / to).collect();
    median(&each)
}

/// Regelwerk gegen einen Plan, in Sekunden.
#[derive(Clone, PartialEq, Debug)]
pub struct Duel {
    pub fixed: Vec<f64>,
    pub found: Vec<f64>,
    /// Noch einmal das Regelwerk; sein Abstand zu `fixed` ist das Rauschen.
    pub again: Vec<f64>,
}

impl Duel {
    pub fn new(three: Vec<Vec<f64>>) -> Self {
        let mut three = three.into_iter();
        let mut next = || three.next().unwrap_or_default();
        Self {
            fixed: next(),
            found: next(),
            again: next(),
        }
    }

    pub fn speedup(&self) -> f64 {
        ratio(&self.fixed, &self.found)
    }

    pub fn noise(&self) -> f64 {
        ratio(&self.fixed, &self.again)
    }
}

/// Misst `steps` und das Regelwerk unabhaengig von jeder Suche.
pub fn duel<B: Backend + Sync>(
    device: &B,
    p: &Problem,
    steps: &[Step],
) -> Result<Duel, SearchError<RuntimeError>> {
    let variant = |steps: &[Step]| Variant::new(p, steps.to_vec()).map_err(SearchError::Lower);
    let three = [variant(&[])?, variant(steps)?, variant(&[])?];
    let bench = Bench::new(device, p).map_err(SearchError::Score)?;
    let times = bench.time(&three, Stopwatch::default());
    Ok(Duel::new(times.map_err(SearchError::Score)?))
}

/// Laesst Plaene gegeneinander und gegen das Regelwerk antreten. Misst `plans.len() + 1` Varianten;
/// der schnellste ist der Fund, leer ist das Regelwerk.
pub fn confirm<B: Backend + Sync>(
    bench: &Bench<B>,
    p: &Problem,
    plans: Vec<Variant>,
    watch: Stopwatch,
) -> Result<Record, SearchError<RuntimeError>> {
    let mut all = vec![Variant::new(p, Vec::new()).map_err(SearchError::Lower)?];
    all.extend(plans);
    let times = bench.time(&all, watch);
    let times = times.map_err(SearchError::Score)?;
    let base = median(&times[0]);
    let seconds = times.iter().map(|t| ratio(t, &times[0]) * base);
    let mut tried: Vec<_> = all.into_iter().map(|v| v.steps).zip(seconds).collect();
    // Stabil: bei Gleichstand gewinnt das Regelwerk.
    tried.sort_by(|a, b| a.1.total_cmp(&b.1));
    Ok(Record {
        problem: p.clone(),
        best: tried[0].0.clone(),
        tried,
    })
}

/// Sucht mit groben Messungen und laesst die besten danach genauer gegeneinander antreten. Die Zeit
/// des Gewinners ist durch diese Auswahl geschoent; was er wirklich bringt, sagt erst `duel`.
pub fn tune<B: Backend + Sync>(
    device: &B,
    p: &Problem,
    limits: Limits,
) -> Result<Record, SearchError<RuntimeError>> {
    let bench = Bench::new(device, p).map_err(SearchError::Score)?;
    let fixed = Variant::new(p, Vec::new()).map_err(SearchError::Lower)?;
    // Zwischen zwei Messungen wird kompiliert, und danach kann die GPU doppelt so schnell takten.
    // Vergleichbar ist nur das Verhaeltnis zum Regelwerk aus derselben Runde.
    let mut base = Vec::new();
    let all = search(p, limits, |v| {
        let with_fixed = [std::slice::from_ref(&fixed), v].concat();
        let times = bench.time(&with_fixed, ROUGH)?;
        base.extend_from_slice(&times[0]);
        Ok(times[1..].iter().map(|t| ratio(t, &times[0])).collect())
    })?;
    let base = median(&base);
    let others = all.iter().filter(|c| !c.variant.steps.is_empty());
    let finalists = others.take(FINALISTS).map(|c| c.variant.clone());
    let best = confirm(&bench, p, finalists.collect(), Stopwatch::default())?.best;
    let tried = all.into_iter().map(|c| (c.variant.steps, c.seconds * base));
    Ok(Record {
        problem: p.clone(),
        best,
        tried: tried.collect(),
    })
}
