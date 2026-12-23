use crate::case::Case;
use crate::check::{Mismatch, Reference, Stats};
use crate::generate::generate;
use crate::mutate::Mutant;
use crate::shrink::shrink;
use crate::subject::{Against, RunError, Subject};
use kw_interp::{Bound, Platform, bounds, eval};
use kw_ir::{NodeId, parse, verify};
use std::collections::BTreeMap;
use std::ops::Range;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

#[derive(Clone)]
pub struct Config {
    pub seeds: Range<u64>,
    pub jobs: usize,
    pub against: Against,
    /// Nach so vielen Fehlschlaegen abbrechen.
    pub max_failures: usize,
}

#[derive(Clone, PartialEq, Debug)]
pub enum Verdict {
    Pass(Stats),
    Mismatch(Mismatch),
    /// Gegenseite oder Interpreter lehnt einen Graphen ab, den der Verifier annimmt.
    Rejected(String),
}

pub struct Failure {
    pub seed: u64,
    pub verdict: Verdict,
    pub case: Case,
    pub shrunk: Case,
}

#[derive(Default)]
pub struct Report {
    pub graphs: u64,
    pub nodes: u64,
    pub stats: Stats,
    /// Ursache -> unentscheidbare Elemente.
    pub undecidable_ops: BTreeMap<String, u64>,
    pub failures: Vec<Failure>,
}

/// Vergleicht einen Fall mit der Gegenseite, optional mit verfaelschter Interpreter-Semantik.
pub fn judge(
    case: &Case,
    subject: &mut dyn Subject,
    mutant: Option<&Mutant>,
) -> Result<Verdict, RunError> {
    let reference = match Reference::new(case, subject.platform(), mutant) {
        Ok(r) => r,
        Err(e) => return Ok(Verdict::Rejected(format!("Interpreter: {e}"))),
    };
    let got = match subject.run(case) {
        Ok(got) => got,
        Err(RunError::Rejected(m)) => return Ok(Verdict::Rejected(m)),
        Err(e) => return Err(e),
    };
    Ok(match reference.compare(&got) {
        Ok((stats, None)) => Verdict::Pass(stats),
        Ok((_, Some(m))) => Verdict::Mismatch(m),
        Err(e) => Verdict::Rejected(e),
    })
}

/// Zaehlt je Operation die Elemente, die dort aus entscheidbaren Operanden unentscheidbar werden.
fn undecidable_origins(case: &Case, p: Platform) -> Result<BTreeMap<String, u64>, String> {
    let values = eval(&case.graph, &case.inputs).map_err(|e| e.to_string())?;
    let all = bounds(&case.graph, &values, p).map_err(|e| e.to_string())?;
    let unknown = |id: NodeId| {
        let b = &all[id.index()];
        b.iter().filter(|b| **b == Bound::Unknown).count() as u64
    };
    let mut out = BTreeMap::new();
    for (id, n) in case.graph.ids().zip(case.graph.nodes()) {
        if unknown(id) > 0 && n.op.operands().iter().all(|&o| unknown(o) == 0) {
            let name = n.op.to_string();
            let name = name.split(' ').next().unwrap_or_default();
            *out.entry(format!("{name} {}", n.ty.dtype)).or_default() += unknown(id);
        }
    }
    Ok(out)
}

/// Gleiche Art von Fehlschlag; verhindert, dass der Shrinker zu einem anderen Fehler abrutscht.
fn same_kind(a: &Verdict, b: &Verdict) -> bool {
    std::mem::discriminant(a) == std::mem::discriminant(b)
}

pub fn run(cfg: &Config, mutant: Option<&Mutant>) -> Result<Report, String> {
    let next = AtomicU64::new(cfg.seeds.start);
    let report = Mutex::new(Report::default());
    let worker = || -> Result<(), String> {
        let mut subject = cfg.against.spawn().map_err(|e| e.to_string())?;
        loop {
            let seed = next.fetch_add(1, Ordering::Relaxed);
            if seed >= cfg.seeds.end {
                return Ok(());
            }
            let case = generate(seed)?;
            verify(&case.graph).map_err(|e| format!("Seed {seed}: {e}"))?;
            match parse(&case.graph.to_string()) {
                Ok(g) if g == case.graph => {}
                other => return Err(format!("Seed {seed}: Round-Trip verletzt: {other:?}")),
            }
            let verdict =
                judge(&case, subject.as_mut(), mutant).map_err(|e| format!("Seed {seed}: {e}"))?;
            let failure = match verdict {
                Verdict::Pass(stats) => {
                    let mut r = report.lock().map_err(|e| e.to_string())?;
                    r.stats.add(stats);
                    if stats.undecidable > 0 && mutant.is_none() {
                        for (op, n) in undecidable_origins(&case, subject.platform())? {
                            *r.undecidable_ops.entry(op).or_default() += n;
                        }
                    }
                    r.graphs += 1;
                    r.nodes += case.graph.nodes().len() as u64;
                    continue;
                }
                verdict => {
                    let mut broken = None;
                    let shrunk = shrink(case.clone(), &mut |c| match judge(
                        c,
                        subject.as_mut(),
                        mutant,
                    ) {
                        Ok(v) => same_kind(&v, &verdict),
                        Err(e) => {
                            broken = Some(e);
                            false
                        }
                    });
                    if let Some(e) = broken {
                        return Err(format!("Seed {seed}, beim Verkleinern: {e}"));
                    }
                    Failure {
                        seed,
                        verdict,
                        case,
                        shrunk,
                    }
                }
            };
            let mut r = report.lock().map_err(|e| e.to_string())?;
            r.graphs += 1;
            r.nodes += failure.case.graph.nodes().len() as u64;
            r.failures.push(failure);
            if r.failures.len() >= cfg.max_failures {
                next.store(cfg.seeds.end, Ordering::Relaxed);
            }
        }
    };
    std::thread::scope(|s| {
        let handles: Vec<_> = (0..cfg.jobs).map(|_| s.spawn(worker)).collect();
        for h in handles {
            h.join()
                .map_err(|_| "Arbeits-Thread abgestuerzt".to_owned())??;
        }
        Ok::<(), String>(())
    })?;
    let mut r = report.into_inner().map_err(|e| e.to_string())?;
    r.failures.sort_by_key(|f| f.seed);
    Ok(r)
}
