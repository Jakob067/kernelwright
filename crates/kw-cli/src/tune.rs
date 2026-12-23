//! Suche ueber die Kernel echter Modelle und unabhaengige Pruefung der Funde (Gate D).

use crate::case::Case;
use crate::check::{Reference, Stats};
use crate::gpu::execute;
use crate::guided::Guide;
use crate::model::Model;
use kw_interp::{Platform, Tensor};
use kw_ir::Ty;
use kw_ir::loops::Program;
use kw_passes::{Options, Problem, lower_planned};
use kw_runtime::{Backend, Executable, Metal};
use kw_search::{
    Db, Duel, Limits, Record, Stopwatch, duel, index_limit, median, median_interval, quantile,
    replay, steps_text, tune, values,
};
use std::collections::HashSet;
use std::path::Path;
use std::process::Command;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

/// So viele Differenztests gleichzeitig; ein grosser braucht rund 1 GB.
const CHECKERS: usize = 5;

/// Geraet und System; Messungen von anderen gelten hier nicht.
pub(crate) fn platform(device: &Metal) -> Result<String, String> {
    let out = Command::new("sw_vers").arg("-productVersion").output();
    let out = out.map_err(|e| format!("sw_vers: {e}"))?;
    let version = String::from_utf8_lossy(&out.stdout).trim().to_owned();
    Ok(format!("{}, macOS {version}", device.name()))
}

pub(crate) fn load(db: &Path, platform: &str) -> Result<Db, String> {
    let name = db.display();
    if !db.exists() {
        return Ok(Db::new(platform.to_owned()));
    }
    let text = std::fs::read_to_string(db).map_err(|e| format!("{name}: {e}"))?;
    let found = Db::parse(&text).map_err(|e| format!("{name}: {e}"))?;
    if found.device != platform {
        let other = &found.device;
        return Err(format!("{name} stammt von {other}, hier ist {platform}"));
    }
    Ok(found)
}

/// Schreibt daneben und benennt um: ein Abbruch laesst die alte Datei heil.
fn save(db: &Db, to: &Path) -> Result<(), String> {
    let part = to.with_extension("part");
    let done = std::fs::write(&part, db.to_string()).and_then(|()| std::fs::rename(&part, to));
    done.map_err(|e| format!("{}: {e}", to.display()))
}

/// Wie `search` zu seinen Plaenen kommt.
pub enum Method<'a> {
    /// Jeden Plan messen.
    Measure,
    /// Aus dieser Datenbank lernen und nur die besten Vorschlaege messen.
    Learn(&'a Path),
}

/// Sucht fuer jeden Kernel der Modelle einen Plan, sofern die Datenbank noch keinen kennt.
pub fn search(files: &[String], path: &Path, method: Method) -> Result<(), String> {
    let device = Metal::new().map_err(|e| e.to_string())?;
    let platform = platform(&device)?;
    let mut db = load(path, &platform)?;
    let models = files.iter().map(|f| Model::read(f)?.problems());
    let models: Vec<Vec<(Problem, usize)>> = models.collect::<Result<_, _>>()?;
    let guide = match method {
        Method::Measure => None,
        Method::Learn(from) => {
            let start = Instant::now();
            let known = load(from, &platform)?;
            let targets = models.iter().flatten().map(|(p, _)| p);
            let guide = Guide::new(&known, targets)?;
            let seconds = start.elapsed().as_secs_f64();
            println!("aus {} Kerneln gelernt in {seconds:.1} s", guide.kernels);
            Some(guide)
        }
    };
    for (file, problems) in files.iter().zip(models) {
        println!("# {file}");
        let start = Instant::now();
        let (mut kernels, mut plans) = (0, 0);
        for (p, _) in problems {
            if db.get(&p).is_some() {
                continue;
            }
            let r = match &guide {
                None => {
                    let r = tune(&device, &p, Limits::default());
                    r.map_err(|e| format!("{e:?}\n{p}"))?
                }
                Some(g) => g.tune(&device, &p)?,
            };
            let of = |steps: &[_]| {
                let mut tried = r.tried.iter();
                tried.find(|(s, _)| s == steps).map_or(0.0, |t| t.1)
            };
            println!(
                "{:>9.2} -> {:>8.2} us, {:>3} Plaene: {}",
                of(&[]) * 1e6,
                of(&r.best) * 1e6,
                r.tried.len(),
                steps_text(&r.best)
            );
            (kernels, plans) = (kernels + 1, plans + r.tried.len());
            db.insert(r);
        }
        save(&db, path)?;
        let seconds = start.elapsed().as_secs_f64();
        println!("{kernels} Kernel, {plans} Plaene gemessen, {seconds:.1} s");
    }
    println!("{} Aufgaben in {}", db.records().len(), path.display());
    Ok(())
}

/// Rechnet den Fund auf der GPU und vergleicht mit dem Interpreter.
fn differs(device: &Metal, r: &Record) -> Result<Stats, String> {
    let p = &r.problem;
    let below = index_limit(&p.graph);
    let input = |t: &Ty| {
        let t = Tensor::from_bytes(t.clone(), &values(t, below));
        t.map_err(|e| e.to_string())
    };
    let inputs = p.graph.input_types().into_iter().map(input);
    let case = Case {
        graph: p.graph.clone(),
        inputs: inputs.collect::<Result<_, _>>()?,
    };
    let program = p.lower(&replay(&r.best)).map_err(|e| e.to_string())?;
    let got = execute(device, program, &case.inputs).map_err(|e| e.to_string())?;
    let want = Reference::new(&case, Platform::Metal, None).map_err(|e| e.to_string())?;
    match want.compare(&got)? {
        (stats, None) => Ok(stats),
        (_, Some(m)) => Err(m.to_string()),
    }
}

/// Prueft alle Funde gleichzeitig; liefert die Summe der Vergleiche und die Fehler.
pub(crate) fn check(records: &[&Record]) -> Result<(Stats, Vec<String>), String> {
    let next = AtomicUsize::new(0);
    let out = Mutex::new((Stats::default(), Vec::new()));
    let worker = || {
        let device = Metal::new().map_err(|e| e.to_string())?;
        while let Some(r) = records.get(next.fetch_add(1, Ordering::Relaxed)) {
            let found = differs(&device, r);
            let mut out = out.lock().map_err(|e| e.to_string())?;
            match found {
                Ok(s) => out.0.add(s),
                Err(e) => out
                    .1
                    .push(format!("{}: {e}\n{}", steps_text(&r.best), r.problem)),
            }
        }
        Ok::<_, String>(())
    };
    std::thread::scope(|s| {
        let jobs: Vec<_> = (0..CHECKERS).map(|_| s.spawn(worker)).collect();
        jobs.into_iter()
            .try_for_each(|j| j.join().map_err(|_| "Pruefer abgebrochen")?)
    })?;
    out.into_inner().map_err(|e| e.to_string())
}

/// Ganzer Lauf eines Modells mit dem Regelwerk und mit den Funden.
pub(crate) fn whole(device: &Metal, m: &Model, db: &Db) -> Result<Duel, String> {
    let options = Options::default();
    let lower = |found: bool| -> Result<Program, String> {
        let mut plan = |p: &Problem| match db.get(p) {
            Some(r) if found => replay(&r.best),
            _ => options.schedule(),
        };
        let planned = lower_planned(&m.graph, &m.fixed, options, &mut plan);
        planned.map(|(p, _)| p).map_err(|e| e.to_string())
    };
    let new = |p| Executable::new(device, p).map_err(|e| e.to_string());
    let three = [new(lower(false)?)?, new(lower(true)?)?, new(lower(false)?)?];
    let filled = |t: &Ty| {
        let data = values(t, index_limit(&m.graph));
        let mut b = device.alloc(data.len()).map_err(|e| e.to_string())?;
        device.upload(&mut b, &data).map_err(|e| e.to_string())?;
        Ok::<_, String>(b)
    };
    let p = three[0].program();
    let inputs: Vec<_> = p.inputs.iter().map(filled).collect::<Result<_, _>>()?;
    let outputs: Vec<_> = p.outputs.iter().map(filled).collect::<Result<_, _>>()?;
    let mut runs = Vec::new();
    for e in &three {
        let calls = |prepare| e.calls(&inputs, &outputs, prepare);
        let once = calls(true).map_err(|e| e.to_string())?;
        device.run(&once).map_err(|e| e.to_string())?;
        runs.push(calls(false).map_err(|e| e.to_string())?);
    }
    let times = Stopwatch::default().time(device, &runs);
    Ok(Duel::new(times.map_err(|e| e.to_string())?))
}

/// Gate D: spielt die gefundenen Plaene in einem neuen Prozess ab, misst sie gegen das Regelwerk und
/// prueft ihre Ergebnisse.
pub fn plans(files: &[String], path: &Path) -> Result<bool, String> {
    let device = Metal::new().map_err(|e| e.to_string())?;
    let db = load(path, &platform(&device)?)?;
    let mut seen = HashSet::new();
    let mut records = Vec::new();
    let (mut gains, mut noise) = (Vec::new(), Vec::new());
    println!("Zeiten in us. Rauschen: Regelwerk gegen sich selbst.");
    println!("Regelwerk    Fund Gewinn Rauschen  Schritte");
    for file in files {
        println!("# {file}");
        for (p, starts) in Model::read(file)?.problems()? {
            if !seen.insert(p.to_string()) {
                continue;
            }
            let missing = || format!("ein Kernel aus {file} fehlt in {}", path.display());
            let r = db.get(&p).ok_or_else(missing)?;
            let d = duel(&device, &p, &r.best).map_err(|e| format!("{e:?}\n{p}"))?;
            // Ohne Schritte ist es derselbe Kernel; ein Unterschied waere nur Rauschen.
            let gain = if r.best.is_empty() { 1.0 } else { d.speedup() };
            println!(
                "{:>9.2} {:>7.2} {gain:>6.3} {:>8.3}  {}{}",
                median(&d.fixed) * 1e6,
                median(&d.found) * 1e6,
                d.noise(),
                if starts > 1 {
                    format!("{starts}x ")
                } else {
                    String::new()
                },
                steps_text(&r.best)
            );
            gains.push(gain);
            noise.push(d.noise());
            records.push(r);
        }
    }
    println!("\nGanze Modelle, GPU-Zeit je Lauf");
    for file in files {
        let d = whole(&device, &Model::read(file)?, &db)?;
        println!(
            "{:>9.1} {:>7.1} {:>6.3} {:>8.3}  {file}",
            median(&d.fixed) * 1e6,
            median(&d.found) * 1e6,
            d.speedup(),
            d.noise()
        );
    }
    let (stats, failures) = check(&records)?;
    for f in &failures {
        println!("\nABWEICHUNG {f}");
    }
    let n = gains.len();
    let q = |x| quantile(&gains, x);
    let (low, high) = median_interval(&gains);
    // Rauschen wirkt in beide Richtungen; als Faktor >= 1.
    let spread: Vec<f64> = noise.iter().map(|x| x.max(1.0 / x)).collect();
    let limit = quantile(&spread, 0.95);
    let count = |f: &dyn Fn(f64) -> bool| gains.iter().filter(|&&g| f(g)).count();
    println!("\n{n} Kernel, Beschleunigung gegen das feste Regelwerk:");
    println!(
        "Median {:.3} (95 %: {low:.3} bis {high:.3}), Quartile {:.3} und {:.3}, min {:.3}, max {:.3}",
        median(&gains),
        q(0.25),
        q(0.75),
        q(0.0),
        q(1.0)
    );
    println!(
        "Rauschen: Median {:.4}, 95 % unter {limit:.4}; schneller {}, langsamer {}, kein Unterschied {}",
        median(&spread),
        count(&|g| g > limit),
        count(&|g| g < 1.0 / limit),
        count(&|g| g <= limit && g >= 1.0 / limit)
    );
    println!(
        "Differenztest: {} von {n} bestanden, {} Elemente, {} mit Schranke, {} unentscheidbar, {} NaN",
        n - failures.len(),
        stats.elements,
        stats.ranged,
        stats.undecidable,
        stats.nan
    );
    let ok = n >= 50 && low > limit && failures.is_empty();
    println!(
        "{}",
        if ok {
            "GATE D ERFUELLT"
        } else {
            "GATE D NICHT ERFUELLT"
        }
    );
    Ok(ok)
}

/// Je Kernel eines Modells: Starts, Mikrosekunden mit Regelwerk und mit dem Plan der Datenbank, Schritte
/// und Aufgabe, getrennt durch Tabulatoren, die Zeilen der Aufgabe durch `|`. Fuer Auswertungen.
pub fn kernels(file: &str, path: &Path) -> Result<(), String> {
    let device = Metal::new().map_err(|e| e.to_string())?;
    let db = load(path, &platform(&device)?)?;
    for (p, starts) in Model::read(file)?.problems()? {
        let r = db.get(&p).ok_or("ein Kernel fehlt in der Datenbank")?;
        let d = duel(&device, &p, &r.best).map_err(|e| format!("{e:?}\n{p}"))?;
        println!(
            "{starts}\t{:.3}\t{:.3}\t{}\t{}",
            median(&d.fixed) * 1e6,
            median(&d.found) * 1e6,
            steps_text(&r.best),
            p.to_string().trim_end().replace('\n', "|")
        );
    }
    Ok(())
}
