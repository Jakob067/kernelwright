//! Suche mit dem gelernten Kostenmodell gegen die messende Suche (Gate E). Jeder Kernel bekommt ein
//! Modell, das weder seine Familie noch eines seiner Netze kennt.

use crate::learn::{Family, Sample, held_out, parallel, samples};
use crate::model;
use crate::tune::{check, load, platform, whole};
use kw_cost::{GROWTH, Group, KINDS, Kind, Lens, Model};
use kw_passes::{Problem, estimate};
use kw_runtime::Metal;
use kw_search::{
    Bench, Db, FINALISTS, Limits, ROUGH, Record, Step, Stopwatch, Variant, confirm, median,
    median_interval, quantile, random, ratio, search, steps_text,
};
use std::collections::HashSet;
use std::convert::Infallible;
use std::path::Path;
use std::sync::Arc;

/// So viele Plaene misst jedes Verfahren je Kernel, dazu das Regelwerk.
const BUDGET: usize = 4;
/// Versuche, verschiedene zufaellige Plaene zu ziehen.
const DRAWS: u64 = 200;

/// Durchsucht den Suchraum ohne GPU und liefert die am besten bewerteten Plaene.
fn propose(p: &Problem, mut score: impl FnMut(&Variant) -> f64) -> Result<Vec<Variant>, String> {
    let rate = |vs: &[Variant]| Ok::<_, Infallible>(vs.iter().map(&mut score).collect());
    let all = search(p, Limits::default(), rate).map_err(|e| format!("{e:?}\n{p}"))?;
    let new = all.into_iter().map(|c| c.variant);
    Ok(new.filter(|v| !v.steps.is_empty()).take(BUDGET).collect())
}

/// Kostenmodell fuer neue Aufgaben.
pub struct Guide {
    model: Model,
    /// So viele Aufgaben hat es gesehen.
    pub kernels: usize,
}

impl Guide {
    /// Lernt aus allen Aufgaben von `db`, die nicht unter den Zielen sind.
    pub fn new<'a>(db: &Db, targets: impl Iterator<Item = &'a Problem>) -> Result<Self, String> {
        let targets: HashSet<String> = targets.map(ToString::to_string).collect();
        let foreign = |r: &&Record| !targets.contains(&r.problem.to_string());
        let records: Vec<&Record> = db.records().iter().filter(foreign).collect();
        let groups = parallel(records.len(), |i| Group::new(records[i]))?;
        let groups: Vec<Group> = groups
            .into_iter()
            .collect::<Result<_, _>>()
            .map_err(|e| e.to_string())?;
        let every = KINDS.map(|k| k.0);
        Ok(Self {
            model: Model::train(&groups.iter().collect::<Vec<_>>(), GROWTH, &every),
            kernels: records.len(),
        })
    }

    /// Misst nur, was das Modell fuer das Beste haelt.
    pub fn tune(&self, device: &Metal, p: &Problem) -> Result<Record, String> {
        let lens = Lens::new(p).map_err(|e| e.to_string())?;
        let plans = propose(p, |v| self.model.predict(&lens.look(v)))?;
        let bench = Bench::new(device, p).map_err(|e| e.to_string())?;
        confirm(&bench, p, plans, ROUGH).map_err(|e| format!("{e:?}\n{p}"))
    }
}

/// Verschiedene zufaellige Kernel aus demselben Suchraum, keiner davon das Regelwerk.
fn draw(p: &Problem) -> Result<Vec<Variant>, String> {
    let new = |steps| Variant::new(p, steps).map_err(|e| format!("{e}\n{p}"));
    let mut seen = HashSet::from([new(Vec::new())?.program.kernels[0].clone()]);
    let mut out = Vec::new();
    for seed in 1..=DRAWS {
        if out.len() == BUDGET {
            break;
        }
        let v = new(random(p, seed).map_err(|e| format!("{e}\n{p}"))?)?;
        if seen.insert(v.program.kernels[0].clone()) {
            out.push(v);
        }
    }
    Ok(out)
}

const SYSTEMS: [&str; 5] = [
    "messende Suche (D)",
    "Kostenmodell (E)",
    "E, Familien nur grob",
    "Zufall",
    "Schaetzung aus kw-passes",
];

/// Vorschlaege von Kostenmodell, Kostenmodell ohne jede aehnliche Aufgabe, Zufall und Schaetzung.
fn proposals(s: &Sample, m: &Model, strict: &Model) -> Result<[Vec<Variant>; 4], String> {
    let p = &s.record.problem;
    let lens = Lens::new(p).map_err(|e| e.to_string())?;
    Ok([
        propose(p, |v| m.predict(&lens.look(v)))?,
        propose(p, |v| strict.predict(&lens.look(v)))?,
        draw(p)?,
        propose(p, |v| estimate(&v.program.kernels[0]))?,
    ])
}

/// Zeit gegen das Regelwerk je Verfahren, dahinter das Regelwerk gegen sich selbst.
fn compare(device: &Metal, p: &Problem, plans: &[Vec<Step>]) -> Result<Vec<f64>, String> {
    let none = Vec::new();
    let all = std::iter::once(&none).chain(plans).chain([&none]);
    let new = |s: &Vec<Step>| Variant::new(p, s.clone()).map_err(|e| e.to_string());
    let all: Vec<Variant> = all.map(new).collect::<Result<_, _>>()?;
    let bench = Bench::new(device, p).map_err(|e| e.to_string())?;
    let times = bench.time(&all, Stopwatch::default());
    let times = times.map_err(|e| e.to_string())?;
    Ok(times[1..].iter().map(|t| ratio(t, &times[0])).collect())
}

pub fn gate(files: &[String], path: &Path) -> Result<bool, String> {
    let device = Metal::new().map_err(|e| e.to_string())?;
    let db = load(path, &platform(&device)?)?;
    let samples = samples(files, &db)?;
    let every: Vec<Kind> = KINDS.iter().map(|k| k.0).collect();
    let models: Vec<Arc<Model>> = held_out(&samples, Family::Operations, &every)?;
    let strict: Vec<Arc<Model>> = held_out(&samples, Family::Hero, &every)?;
    let proposed = parallel(samples.len(), |i| {
        proposals(&samples[i], &models[i], &strict[i])
    })?;

    println!("Zeit gegen das feste Regelwerk; je Verfahren {BUDGET} Plaene gemessen");
    println!("     D      E E grob Zufall Schaetzung Rauschen  Schritte von E");
    let mut ratios: Vec<Vec<f64>> = Vec::new();
    let mut found = Vec::new();
    let (mut by_search, mut by_model) = ([0, 0], [0, 0]);
    for (s, plans) in samples.iter().zip(proposed) {
        let p = &s.record.problem;
        let bench = Bench::new(&device, p).map_err(|e| e.to_string())?;
        let mut best = vec![s.record.best.clone()];
        let plans = plans?;
        let measured = plans[0].len() + 1;
        for v in plans {
            let r = confirm(&bench, p, v, ROUGH).map_err(|e| format!("{e:?}\n{p}"))?;
            best.push(r.best);
        }
        // Varianten und Proben; die messende Suche misst grob, dann die Endrunde genau.
        let tried = s.record.tried.len();
        let finals = FINALISTS.min(tried - 1) + 1;
        by_search[0] += tried + finals;
        by_search[1] += tried * ROUGH.rounds + finals * Stopwatch::default().rounds;
        by_model[0] += measured;
        by_model[1] += measured * ROUGH.rounds;
        let r = compare(&device, p, &best)?;
        println!(
            "{:>6.3} {:>6.3} {:>6.3} {:>6.3} {:>10.3} {:>8.3}  {}",
            r[0],
            r[1],
            r[2],
            r[3],
            r[4],
            r[5],
            steps_text(&best[1])
        );
        ratios.push(r);
        found.push(Record {
            problem: p.clone(),
            best: best.swap_remove(1),
            tried: Vec::new(),
        });
    }

    let n = samples.len();
    let of = |f: &dyn Fn(&[f64]) -> f64| ratios.iter().map(|r| f(r)).collect::<Vec<_>>();
    println!("\n{n} Kernel, keiner davon dem jeweiligen Modell in Familie oder Netz bekannt");
    println!(
        "{:<26} {:>9} | {:>24} {:>6} {:>6} {:>11}",
        "", "schneller", "langsamer als D: Median", "75 %", "90 %", "bis 5 %"
    );
    let row = |name: &str, own: &dyn Fn(&[f64]) -> f64| {
        let slower = of(&|r| own(r) / r[0]);
        let (low, high) = median_interval(&slower);
        println!(
            "{name:<26} {:>9.3} | {:>8.3} ({low:.3} bis {high:.3}) {:>6.3} {:>6.3} {:>5} von {n}",
            median(&of(&|r| 1.0 / own(r))),
            median(&slower),
            quantile(&slower, 0.75),
            quantile(&slower, 0.9),
            slower.iter().filter(|&&x| x <= 1.05).count()
        );
        high
    };
    row("festes Regelwerk", &|_| 1.0);
    let highs: Vec<f64> = (0..SYSTEMS.len())
        .map(|i| row(SYSTEMS[i], &|r| r[i]))
        .collect();
    let fewer = [0, 1].map(|i| f64::from(by_search[i] as u32) / f64::from(by_model[i] as u32));
    println!(
        "Gemessene Varianten {} gegen {} ({:.1}x weniger), Proben {} gegen {} ({:.1}x weniger)",
        by_search[0], by_model[0], fewer[0], by_search[1], by_model[1], fewer[1]
    );

    println!("\nGanze Modelle, GPU-Zeit je Lauf, Gewinn mit D und mit E");
    let mut guided = Db::new(db.device.clone());
    found.iter().for_each(|r| guided.insert(r.clone()));
    for file in files {
        let m = model::Model::read(file)?;
        let gain = |db| whole(&device, &m, db).map(|d| d.speedup());
        println!("{:>6.3} {:>6.3}  {file}", gain(&db)?, gain(&guided)?);
    }

    let (stats, failures) = check(&found.iter().collect::<Vec<_>>())?;
    for f in &failures {
        println!("\nABWEICHUNG {f}");
    }
    println!(
        "\nDifferenztest: {} von {n} bestanden, {} Elemente, {} unentscheidbar",
        n - failures.len(),
        stats.elements,
        stats.undecidable
    );
    let ok = highs[1] <= 1.05 && fewer.iter().all(|&x| x >= 10.0) && failures.is_empty();
    println!("GATE E {}ERFUELLT", if ok { "" } else { "NICHT " });
    Ok(ok)
}
