//! Lerndaten aus der Messdatenbank und die Einteilung in Kernel-Familien.

use crate::features::{FEATURES, features};
use crate::model::Example;
use kw_ir::{Composite, Op, ViewOp};
use kw_passes::{LowerError, Problem};
use kw_search::{Record, Variant};
use std::collections::BTreeSet;

/// Alle Messungen einer Aufgabe.
#[derive(Clone, PartialEq, Debug)]
pub struct Group {
    /// In der Reihenfolge von `Record::tried`.
    pub examples: Vec<Example>,
}

/// Beschreibt Varianten einer Aufgabe im Vergleich zum Regelwerk.
#[derive(Clone, PartialEq, Debug)]
pub struct Lens {
    fixed: [f64; FEATURES.len()],
}

impl Lens {
    pub fn new(p: &Problem) -> Result<Self, LowerError> {
        let fixed = Variant::new(p, Vec::new())?;
        Ok(Self {
            fixed: features(&fixed.program.kernels[0]),
        })
    }

    /// Merkmale der Variante, dahinter ihr Abstand zu denen des Regelwerks. Der Abstand uebertraegt
    /// sich auf fremde Aufgaben, die Merkmale selbst sagen, um was fuer eine es geht.
    pub fn look(&self, v: &Variant) -> Vec<f64> {
        let x = features(&v.program.kernels[0]);
        let apart = x.iter().zip(&self.fixed).map(|(a, b)| a - b);
        x.iter().copied().chain(apart).collect()
    }
}

impl Group {
    pub fn new(r: &Record) -> Result<Self, LowerError> {
        let lens = Lens::new(&r.problem)?;
        let fixed = r.tried.iter().find(|(s, _)| s.is_empty());
        // `tune` misst das Regelwerk in jeder Runde; ohne es gibt es nichts zu vergleichen.
        let Some((_, base)) = fixed else {
            return Ok(Self {
                examples: Vec::new(),
            });
        };
        let one = |(steps, seconds): &(Vec<_>, f64)| {
            let v = Variant::new(&r.problem, steps.clone())?;
            Ok(Example {
                x: lens.look(&v),
                y: (seconds / base).ln(),
            })
        };
        Ok(Self {
            examples: r.tried.iter().map(one).collect::<Result<_, LowerError>>()?,
        })
    }
}

/// Name einer Rechenoperation; Eingaben, Konstanten und Umindizierungen rechnen nicht.
fn name(op: &Op) -> Option<&'static str> {
    Some(match op {
        Op::Input(_) | Op::Const(_) => return None,
        Op::View(ViewOp::Window { .. }, _) => "window",
        Op::View(..) => return None,
        Op::Unary(o, _) => o.name(),
        Op::Binary(o, ..) => o.name(),
        Op::Compare(o, ..) => o.name(),
        Op::Select { .. } => "select",
        Op::Cast(..) => "cast",
        Op::Reduce { op, .. } => op.name(),
        Op::Gather { .. } => "gather",
        Op::Composite(Composite::MatMul { .. }) => "matmul",
        Op::Composite(Composite::Conv2d { groups: 1, .. }) => "conv2d",
        Op::Composite(Composite::Conv2d { .. }) => "depthwise",
    })
}

/// Familie einer Aufgabe: die Menge ihrer Rechenoperationen, ohne Shapes, Attribute und Verdrahtung.
pub fn family(p: &Problem) -> String {
    let names: BTreeSet<&str> = p.graph.nodes().iter().filter_map(|n| name(&n.op)).collect();
    names.into_iter().collect::<Vec<_>>().join(" ")
}

/// Grobe Familie: die Operation, die das Laufzeitverhalten praegt.
pub fn hero(p: &Problem) -> &'static str {
    let names: BTreeSet<&str> = p.graph.nodes().iter().filter_map(|n| name(&n.op)).collect();
    let has = |any: &[&str]| any.iter().any(|n| names.contains(n));
    if has(&["depthwise"]) {
        "Depthwise-Faltung"
    } else if has(&["conv2d", "matmul"]) {
        "Faltung und Matmul"
    } else if has(&["reduce.sum", "reduce.max"]) {
        "Reduktion"
    } else {
        "elementweise"
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use kw_search::parse_steps;

    fn problem(shape: &str, op: &str) -> Problem {
        let text = format!("%0 = input 0 : f32[{shape}]\n%1 = {op} %0 : f32[{shape}]\nreturn %1");
        Problem::parse(&text).unwrap()
    }

    #[test]
    fn families_ignore_shapes_but_not_operations() {
        let of = |shape, op| family(&problem(shape, op));
        assert_eq!(of("8, 4", "exp"), of("64", "exp"));
        assert_ne!(of("64", "exp"), of("64", "log"));
        assert_eq!(hero(&problem("64", "exp")), "elementweise");
    }

    #[test]
    fn examples_are_relative_to_the_fixed_rules() {
        let steps = |t| parse_steps(t).unwrap();
        let g = Group::new(&Record {
            problem: problem("4096", "exp"),
            best: Vec::new(),
            tried: vec![(steps("threads 512"), 1e-6), (steps(""), 2e-6)],
        })
        .unwrap();
        assert_eq!(g.examples[0].y, 0.5f64.ln());
        let (own, apart) = g.examples[1].x.split_at(FEATURES.len());
        assert!(own.iter().any(|v| *v != 0.0));
        assert!(apart.iter().all(|v| *v == 0.0));
        assert!(g.examples[0].x[FEATURES.len()..].iter().any(|v| *v != 0.0));
    }
}
