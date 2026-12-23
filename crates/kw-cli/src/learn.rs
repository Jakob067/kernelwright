//! Lerndaten, Kreuzvalidierung und Ablation des Kostenmodells auf der Messdatenbank, ohne GPU.

use crate::model;
use kw_cost::{Example, GROWTH, Group, KINDS, Kind, Model, family, hero};
use kw_search::{Db, Record, median, quantile};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Threads zum Lernen.
const JOBS: usize = 10;

/// Rechnet `f` fuer 0..n auf mehreren Threads; Ergebnisse in der Reihenfolge der Nummern.
pub fn parallel<T: Send>(n: usize, f: impl Fn(usize) -> T + Sync) -> Result<Vec<T>, String> {
    let next = AtomicUsize::new(0);
    let worker = || {
        let mut out = Vec::new();
        loop {
            let i = next.fetch_add(1, Ordering::Relaxed);
            if i >= n {
                return out;
            }
            out.push((i, f(i)));
        }
    };
    let mut all = std::thread::scope(|s| {
        let jobs: Vec<_> = (0..JOBS.min(n)).map(|_| s.spawn(worker)).collect();
        let mut all = Vec::with_capacity(n);
        for j in jobs {
            all.extend(j.join().map_err(|_| "Rechenthread abgebrochen")?);
        }
        Ok::<_, String>(all)
    })?;
    all.sort_by_key(|(i, _)| *i);
    Ok(all.into_iter().map(|(_, t)| t).collect())
}

/// Was beim Lernen zusammengehoert und deshalb nie auf beiden Seiten der Teilung stehen darf.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Family {
    /// Menge der Rechenoperationen.
    Operations,
    /// Nur die praegende Operation; viel strenger.
    Hero,
}

/// Eine Aufgabe der Datenbank samt Lerndaten.
pub struct Sample<'a> {
    pub record: &'a Record,
    pub group: Group,
    /// Alle Modelle, in denen die Aufgabe vorkommt.
    pub models: BTreeSet<usize>,
    family: String,
    hero: &'static str,
}

impl Sample<'_> {
    /// Darf ein Modell, das `self` bewertet, aus `other` gelernt haben?
    fn independent(&self, other: &Self, by: Family) -> bool {
        self.models.is_disjoint(&other.models) && self.family(by) != other.family(by)
    }

    pub fn family(&self, by: Family) -> &str {
        match by {
            Family::Operations => &self.family,
            Family::Hero => self.hero,
        }
    }
}

/// Aufgaben der Modelle `files` in der Reihenfolge der Datenbank.
pub fn samples<'a>(files: &[String], db: &'a Db) -> Result<Vec<Sample<'a>>, String> {
    let mut models: BTreeMap<String, BTreeSet<usize>> = BTreeMap::new();
    for (i, file) in files.iter().enumerate() {
        for (p, _) in model::Model::read(file)?.problems()? {
            if db.get(&p).is_none() {
                return Err(format!("ein Kernel aus {file} fehlt in der Datenbank"));
            }
            models.entry(p.to_string()).or_default().insert(i);
        }
    }
    let used = |r: &'a Record| Some((r, models.remove(&r.problem.to_string())?));
    let known: Vec<_> = db.records().iter().filter_map(used).collect();
    let sample = |i: usize| {
        let (record, models) = &known[i];
        Ok(Sample {
            record,
            group: Group::new(record).map_err(|e| e.to_string())?,
            models: models.clone(),
            family: family(&record.problem),
            hero: hero(&record.problem),
        })
    };
    parallel(known.len(), sample)?.into_iter().collect()
}

/// Ein Modell je Aufgabe, gelernt ohne jede Aufgabe derselben Familie und ohne jede Aufgabe, die in
/// einem ihrer Netze vorkommt. Aufgaben mit denselben Verboten teilen sich ein Modell.
pub fn held_out(samples: &[Sample], by: Family, kinds: &[Kind]) -> Result<Vec<Arc<Model>>, String> {
    let key = |s: &Sample| (s.models.clone(), s.family(by).to_owned());
    let mut folds: BTreeMap<_, Vec<usize>> = BTreeMap::new();
    for (i, s) in samples.iter().enumerate() {
        folds.entry(key(s)).or_default().push(i);
    }
    let folds: Vec<Vec<usize>> = folds.into_values().collect();
    let train = |i: usize| {
        let test = &samples[folds[i][0]];
        let known = samples.iter().filter(|s| test.independent(s, by));
        let groups: Vec<&Group> = known.map(|s| &s.group).collect();
        Arc::new(Model::train(&groups, GROWTH, kinds))
    };
    let trained = parallel(folds.len(), train)?;
    let mut out = vec![None; samples.len()];
    for (members, m) in folds.iter().zip(trained) {
        for &i in members {
            out[i] = Some(m.clone());
        }
    }
    out.into_iter()
        .map(|m| m.ok_or_else(|| "Aufgabe ohne Modell".to_owned()))
        .collect()
}

/// Wie viel langsamer als der beste gemessene Plan ist der beste aus den ersten `k` der Rangfolge?
/// Unter gleich bewerteten zaehlt der schlechteste zuerst: die Beispiele stehen nach gemessener Zeit
/// sortiert in der Datenbank, und jede andere Regel wuerde davon etwas verraten.
fn regret(examples: &[Example], score: &[f64], k: usize) -> f64 {
    let mut order: Vec<usize> = (0..examples.len()).collect();
    let y = |i: usize| examples[i].y;
    order.sort_by(|&a, &b| score[a].total_cmp(&score[b]).then(y(b).total_cmp(&y(a))));
    let least = |it: &mut dyn Iterator<Item = f64>| it.fold(f64::INFINITY, f64::min);
    let found = least(&mut order.iter().take(k).map(|&i| examples[i].y));
    (found - least(&mut examples.iter().map(|e| e.y))).exp()
}

/// Erwartungswert davon fuer `k` zufaellige Plaene ohne Zuruecklegen.
fn chance(examples: &[Example], k: usize) -> f64 {
    let mut y: Vec<f64> = examples.iter().map(|e| e.y).collect();
    y.sort_by(f64::total_cmp);
    let n = y.len();
    // Wahrscheinlichkeit, dass keiner der ersten i dabei ist.
    let (mut none, mut sum) = (1.0, 0.0);
    for (i, v) in y.iter().enumerate() {
        let left = n - i;
        let miss = 1.0 - (k as f64 / left as f64).min(1.0);
        sum += none * (1.0 - miss) * (v - y[0]).exp();
        none *= miss;
    }
    sum
}

const BUDGETS: [usize; 3] = [1, 2, 4];

fn row(name: &str, all: &[Vec<f64>]) {
    print!("{name:<34}");
    for r in all {
        print!(" {:>7.3} {:>6.3}", median(r), quantile(r, 0.9));
    }
    println!();
}

/// Kreuzvalidierung und Ablation auf den Plaenen, die `kw search` gemessen hat.
pub fn offline(files: &[String], path: &Path) -> Result<(), String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let db = Db::parse(&text)?;
    let samples = samples(files, &db)?;
    let plans: usize = samples.iter().map(|s| s.group.examples.len()).sum();
    println!("{} Kernel, {plans} gemessene Plaene", samples.len());
    println!("Bester Plan unter den ersten k gegen den besten gemessenen, Median und 90 %");
    println!("{:<34} {:>14} {:>14} {:>14}", "", "k = 1", "k = 2", "k = 4");
    let score = |f: &dyn Fn(&Sample, usize) -> f64| -> Vec<Vec<f64>> {
        let of = |k: usize| samples.iter().map(|s| f(s, k)).collect();
        BUDGETS.into_iter().map(of).collect()
    };
    row("Zufall", &score(&|s, k| chance(&s.group.examples, k)));
    let estimate = |s: &Sample, k: usize| {
        let x: Vec<f64> = s.group.examples.iter().map(|e| e.x[0]).collect();
        regret(&s.group.examples, &x, k)
    };
    row("Schaetzung aus kw-passes", &score(&estimate));
    let every: Vec<Kind> = KINDS.iter().map(|k| k.0).collect();
    let learned = |name: &str, by: Family, kinds: &[Kind]| -> Result<(), String> {
        let models = held_out(&samples, by, kinds)?;
        let of = |k: usize| {
            let one = |(s, m): (&Sample, &Arc<Model>)| {
                let e = &s.group.examples;
                let guess: Vec<f64> = e.iter().map(|e| m.predict(&e.x)).collect();
                regret(e, &guess, k)
            };
            samples.iter().zip(&models).map(one).collect()
        };
        row(name, &BUDGETS.into_iter().map(of).collect::<Vec<_>>());
        Ok(())
    };
    learned("gelernt", Family::Operations, &every)?;
    learned("gelernt, grobe Familien", Family::Hero, &every)?;
    for (kind, name) in KINDS {
        let rest: Vec<Kind> = every.iter().copied().filter(|k| *k != kind).collect();
        learned(&format!("ohne {name}"), Family::Operations, &rest)?;
    }
    for (kind, name) in KINDS {
        learned(&format!("nur {name}"), Family::Operations, &[kind])?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use kw_passes::Problem;

    fn examples(y: &[f64]) -> Vec<Example> {
        let one = |y: &f64| Example {
            x: Vec::new(),
            y: y.ln(),
        };
        y.iter().map(one).collect()
    }

    #[test]
    fn regret_counts_only_the_first_plans() {
        let e = examples(&[2.0, 1.0, 4.0]);
        let near = |a: f64, b: f64| assert!((a - b).abs() < 1e-12, "{a} statt {b}");
        near(regret(&e, &[0.0, 1.0, 2.0], 1), 2.0);
        near(regret(&e, &[0.0, 1.0, 2.0], 2), 1.0);
        near(regret(&e, &[5.0, 5.0, 5.0], 1), 4.0);
        near(chance(&e, 1), 7.0 / 3.0);
        // Von drei Paaren enthalten zwei den besten.
        near(chance(&e, 2), 4.0 / 3.0);
        near(chance(&e, 3), 1.0);
        near(chance(&e, 9), 1.0);
    }

    /// Alles, was das Modell nicht sehen darf, ist auffaellig langsam: Ein Leck verschoebe die
    /// Vorhersage.
    #[test]
    fn models_never_see_the_family_or_the_network_they_judge() {
        let problem = Problem::parse("%0 = input 0 : f32[4]\n%1 = exp %0 : f32[4]\nreturn %1");
        let record = Record {
            problem: problem.unwrap(),
            best: Vec::new(),
            tried: Vec::new(),
        };
        let x = vec![0.0; 2 * kw_cost::FEATURES.len()];
        let sample = |family: &str, models: &[usize], y| Sample {
            record: &record,
            group: Group {
                examples: vec![Example { x: x.clone(), y }],
            },
            models: models.iter().copied().collect(),
            family: family.to_owned(),
            hero: "elementweise",
        };
        let all = [
            sample("f", &[1, 2], 5.0),
            sample("g", &[1], 5.0),
            sample("g", &[2, 3], 5.0),
            sample("f", &[3], 5.0),
            sample("g", &[3], -1.0),
        ];
        let every: Vec<Kind> = KINDS.iter().map(|k| k.0).collect();
        let models = held_out(&all, Family::Operations, &every).unwrap();
        assert!((models[0].predict(&x) + 1.0).abs() < 0.01);
        // Alle in derselben groben Familie: nichts zu lernen.
        let strict = held_out(&all, Family::Hero, &every).unwrap();
        assert_eq!(strict[0].predict(&x), 0.0);
    }

    #[test]
    fn parallel_keeps_the_order() {
        let squares: Vec<usize> = (0..100).map(|i| i * i).collect();
        assert_eq!(parallel(100, |i| i * i), Ok(squares));
    }
}
