//! Messdatenbank: je Aufgabe der gefundene Plan und alle groben Messungen, als Text.
//!
//! ```text
//! # Apple M5 Pro, macOS 26.7.3
//!
//! aufgabe
//! %0 = input 0 : f32[8, 4]
//! ...
//! return %3
//! fund threads 512; ausrollen 4
//! 2.125e-6
//! 1.875e-6 threads 512
//! ```

use crate::space::Step;
use kw_passes::Problem;
use std::collections::HashMap;
use std::fmt;

/// Was eine Suche ueber eine Aufgabe herausgefunden hat.
#[derive(Clone, PartialEq, Debug)]
pub struct Record {
    pub problem: Problem,
    /// Leer: das feste Regelwerk.
    pub best: Vec<Step>,
    /// Gemessene Plaene und Sekunden je Start.
    pub tried: Vec<(Vec<Step>, f64)>,
}

/// Messungen gelten nur fuer das Geraet und System, auf dem sie entstanden sind.
#[derive(Clone, PartialEq, Default, Debug)]
pub struct Db {
    pub device: String,
    records: Vec<Record>,
    /// Text der Aufgabe -> Platz in `records`.
    index: HashMap<String, usize>,
}

const PROBLEM: &str = "aufgabe";
const FOUND: &str = "fund";

pub fn steps_text(steps: &[Step]) -> String {
    let all: Vec<String> = steps.iter().map(ToString::to_string).collect();
    all.join("; ")
}

pub fn parse_steps(text: &str) -> Result<Vec<Step>, String> {
    let each = text.split(';').map(str::trim).filter(|s| !s.is_empty());
    each.map(str::parse).collect()
}

impl Db {
    pub fn new(device: String) -> Self {
        Self {
            device,
            ..Self::default()
        }
    }

    pub fn records(&self) -> &[Record] {
        &self.records
    }

    pub fn get(&self, p: &Problem) -> Option<&Record> {
        self.index.get(&p.to_string()).map(|&i| &self.records[i])
    }

    /// Ersetzt, was zu derselben Aufgabe schon da ist.
    pub fn insert(&mut self, r: Record) {
        match self.index.get(&r.problem.to_string()) {
            Some(&i) => self.records[i] = r,
            None => {
                self.index.insert(r.problem.to_string(), self.records.len());
                self.records.push(r);
            }
        }
    }

    pub fn parse(text: &str) -> Result<Self, String> {
        let start = format!("\n{PROBLEM}\n");
        let mut blocks = text.split(&start);
        let head = blocks.next().unwrap_or_default().trim();
        let device = head.strip_prefix("# ").ok_or("Zeile '# GERAET' fehlt")?;
        let mut db = Self::new(device.to_owned());
        for block in blocks {
            db.insert(record(block).map_err(|e| format!("{e} in\n{block}"))?);
        }
        Ok(db)
    }
}

fn record(block: &str) -> Result<Record, String> {
    let found = format!("\n{FOUND}");
    let (problem, rest) = block.split_once(&found).ok_or("Zeile 'fund' fehlt")?;
    let mut lines = rest.lines();
    let best = parse_steps(lines.next().unwrap_or_default())?;
    let tried = lines.filter(|l| !l.is_empty()).map(|l| {
        let (time, steps) = l.split_once(' ').unwrap_or((l, ""));
        let time: f64 = time.parse().map_err(|_| format!("Zeit '{time}'"))?;
        Ok::<_, String>((parse_steps(steps)?, time))
    });
    Ok(Record {
        problem: Problem::parse(problem).map_err(|e| e.to_string())?,
        best,
        tried: tried.collect::<Result<_, _>>()?,
    })
}

impl fmt::Display for Db {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "# {}", self.device)?;
        for r in &self.records {
            let problem = r.problem.to_string();
            writeln!(f, "\n{PROBLEM}\n{}", problem.trim_end())?;
            writeln!(
                f,
                "{}",
                format!("{FOUND} {}", steps_text(&r.best)).trim_end()
            )?;
            for (steps, seconds) in &r.tried {
                let line = format!("{seconds:.4e} {}", steps_text(steps));
                writeln!(f, "{}", line.trim_end())?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TEXT: &str = "\
# Apple M5 Pro, macOS 26.7.3

aufgabe
%0 = input 0 : f32[8, 4]
%1 = exp %0 : f32[8, 4]
return %1
fund threads 512; ausrollen 4
1.8750e-6 threads 512; ausrollen 4
2.1250e-6

aufgabe
# Rand steht schon
%0 = input 0 : f32[8, 4]
%1 = pad lo=[1, 0] hi=[0, 0] value=0.0 %0 : f32[9, 4]
return %1
fund
2.0000e-6
";

    #[test]
    fn round_trips_and_replaces_known_problems() {
        let mut db = Db::parse(TEXT).unwrap();
        assert_eq!(db.to_string(), TEXT);
        assert_eq!(db.records().len(), 2);
        let mut r = db.records()[0].clone();
        assert_eq!(db.get(&r.problem), Some(&r));
        r.best.clear();
        db.insert(r.clone());
        assert_eq!((db.records().len(), db.get(&r.problem)), (2, Some(&r)));
    }

    #[test]
    fn broken_files_are_errors() {
        for (from, to) in [
            ("# Apple", "Apple"),
            ("fund threads 512", "fund threads x"),
            ("2.1250e-6", "schnell"),
            ("\nfund\n", "\n"),
            ("exp %0", "exp %7"),
        ] {
            assert!(TEXT.contains(from), "{from}");
            assert!(Db::parse(&TEXT.replacen(from, to, 1)).is_err(), "{to}");
        }
    }
}
