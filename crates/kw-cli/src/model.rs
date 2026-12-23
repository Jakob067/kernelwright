//! Graphen echter Modelle (`bench/graphs/`) und ihre Kernel.

use kw_ir::{Graph, parse, verify};
use kw_passes::{Options, Problem, lower_planned};

/// Graph eines Modells mit den Eingaben, die zwischen zwei Laeufen gleich bleiben. Sie stehen in der
/// ersten Zeile der Datei: `# fest 0,2,3`.
pub struct Model {
    pub graph: Graph,
    pub fixed: Vec<usize>,
}

impl Model {
    pub fn read(file: &str) -> Result<Self, String> {
        let text = std::fs::read_to_string(file).map_err(|e| format!("{file}: {e}"))?;
        let lines = text.lines().filter(|l| !l.starts_with("data "));
        let graph = parse(&lines.collect::<Vec<_>>().join("\n"));
        let graph = graph.map_err(|e| format!("{file}: {e}"))?;
        verify(&graph).map_err(|e| format!("{file}: {e}"))?;
        let list = text.lines().next().and_then(|l| l.strip_prefix("# fest "));
        let number = |s: &str| s.parse().map_err(|_| format!("{file}: Eingabe '{s}'"));
        let numbers = list.into_iter().flat_map(|l| l.split(','));
        let fixed = numbers.filter(|s| !s.is_empty()).map(number);
        Ok(Self {
            fixed: fixed.collect::<Result<_, _>>()?,
            graph,
        })
    }

    /// Verschiedene Kernel, die bei jedem Lauf starten, in Reihenfolge ihres ersten Starts, mit der
    /// Zahl ihrer Starts. Was nur einmal die Gewichte vorbereitet, zaehlt nicht.
    pub fn problems(&self) -> Result<Vec<(Problem, usize)>, String> {
        let options = Options::default();
        let mut planner = |_: &Problem| options.schedule();
        let planned = lower_planned(&self.graph, &self.fixed, options, &mut planner);
        let (program, all) = planned.map_err(|e| e.to_string())?;
        let mut out: Vec<(Problem, usize)> = Vec::new();
        for p in all.into_iter().skip(program.prepared) {
            match out.iter_mut().find(|(q, _)| *q == p) {
                Some((_, n)) => *n += 1,
                None => out.push((p, 1)),
            }
        }
        Ok(out)
    }
}
