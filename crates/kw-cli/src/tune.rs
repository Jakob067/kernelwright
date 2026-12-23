//! Suche ueber die Kernel echter Modelle.

use crate::model::Model;
use kw_passes::Problem;
use kw_runtime::Metal;
use kw_search::{Limits, Outcome, tune};
use std::fmt::Write;

/// Eine Zeile je Kernel: Regelwerk, Fund, Beschleunigung, Rauschen, Zahl der Messungen, Schritte.
fn row(o: &Outcome) -> String {
    let us = |t: &[f64]| kw_search::median(t) * 1e6;
    let steps: Vec<String> = o.best.steps.iter().map(|s| s.to_string()).collect();
    let mut out = String::new();
    write!(
        out,
        "{:>9.2} {:>9.2} {:>7.3} {:>7.3} {:>5}  {}",
        us(&o.fixed),
        us(&o.found),
        o.speedup(),
        o.noise(),
        o.tried.len(),
        steps.join("; ")
    )
    .ok();
    out
}

/// Sucht fuer jeden Kernel der Modelle einen Plan.
pub fn search(files: &[String], limits: Limits) -> Result<(), String> {
    let device = Metal::new().map_err(|e| e.to_string())?;
    let mut seen: Vec<Problem> = Vec::new();
    println!("Regelwerk/us  Fund/us  Gewinn  Rausch  Vers.  Schritte");
    for file in files {
        let model = Model::read(file)?;
        println!("# {file}");
        for (p, _) in model.problems()? {
            if seen.contains(&p) {
                continue;
            }
            let o = tune(&device, &p, limits).map_err(|e| format!("{e:?}\n{p}"))?;
            println!("{}", row(&o));
            seen.push(p);
        }
    }
    Ok(())
}
