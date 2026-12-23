//! Ein Kernel, herausgeloest aus seinem Modell: Aufgabe fuer Suche, Messung und Differenztest.

use crate::cost::estimate;
use crate::decompose::decompose;
use crate::layout::Laid;
use crate::program::{Fusion, LowerError, Options, lower_laid};
use crate::schedule::Schedule;
use kw_ir::loops::Program;
use kw_ir::{Graph, Op, ParseError, parse, verify};
use std::collections::HashSet;
use std::fmt;

/// Teilgraph, den ein einziger Kernel rechnet. Eingaben sind die Puffer, die er liest. Zwei Kernel mit
/// gleicher Aufgabe sind derselbe Kernel, egal aus welchem Modell; damit ist sie auch der Schluessel
/// fuer Messungen und gefundene Plaene.
#[derive(Clone, PartialEq, Debug)]
pub struct Problem {
    pub graph: Graph,
    /// Die Ausgabe ist ein Pad mit schon gefuelltem Rand; der Kernel schreibt nur das Innere.
    pub margin: bool,
}

const MARGIN: &str = "# Rand steht schon";

impl fmt::Display for Problem {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.margin {
            writeln!(f, "{MARGIN}")?;
        }
        write!(f, "{}", self.graph)
    }
}

#[derive(Clone, PartialEq, Debug)]
pub enum ProblemError {
    Parse(ParseError),
    Invalid(String),
}

impl fmt::Display for ProblemError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Parse(e) => write!(f, "{e}"),
            Self::Invalid(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for ProblemError {}

impl Problem {
    pub fn parse(text: &str) -> Result<Self, ProblemError> {
        let rest = text.strip_prefix(MARGIN);
        let graph = parse(rest.unwrap_or(text).trim_start()).map_err(ProblemError::Parse)?;
        verify(&graph).map_err(|e| ProblemError::Invalid(e.to_string()))?;
        if graph.outputs().len() != 1 {
            let e = format!("{} Ausgaben statt einer", graph.outputs().len());
            return Err(ProblemError::Invalid(e));
        }
        Ok(Self {
            graph,
            margin: rest.is_some(),
        })
    }

    /// Programm, dessen erster Start der Kernel mit dem Plan `s` ist. Mit `margin` folgt ein zweiter,
    /// der den Puffer samt Rand in die Ausgabe kopiert.
    pub fn lower(&self, s: &Schedule) -> Result<Program, LowerError> {
        let output = self.graph.outputs().iter().copied();
        let laid = Laid {
            graph: self.graph.clone(),
            stored: output.filter(|_| self.margin).collect::<HashSet<_>>(),
        };
        let options = Options {
            fuse: true,
            ..Options::NONE
        };
        lower_laid(&laid, &[], options, Fusion::All, &mut |_| s.clone())
    }

    /// Achsenlaengen, ueber die der Kernel laeuft. Bei Matmul und Conv ohne weitere Rechnung danach sind
    /// das die Achsen der Zerlegung.
    pub fn domain(&self) -> Vec<u64> {
        let Some(&out) = self.graph.outputs().first() else {
            return Vec::new();
        };
        if let (true, Op::View(_, x)) = (self.margin, &self.graph.node(out).op) {
            return self.graph.dims(*x).to_vec();
        }
        match decompose(&self.graph, &HashSet::new()) {
            Ok(d) => d.graph.dims(d.result[out.index()]).to_vec(),
            Err(_) => Vec::new(),
        }
    }

    /// Geschaetzte Laufzeit des Kernels mit dem Plan `s`, in Sekunden.
    pub fn estimate(&self, s: &Schedule) -> Result<f64, LowerError> {
        let p = self.lower(s)?;
        Ok(p.launches
            .first()
            .map_or(0.0, |l| estimate(&p.kernels[l.kernel])))
    }
}
