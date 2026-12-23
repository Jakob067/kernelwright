use kw_ir::{Graph, IrError, NodeId, Op, lower_composite};
use std::collections::HashSet;

/// Graph ohne Composite.
pub struct Decomposed {
    pub graph: Graph,
    /// Knoten, die nie in einen Puffer geschrieben, sondern am Verwendungsort berechnet werden:
    /// das Innere von Matmul/Conv. Als Puffer waere es so gross wie die Zahl der Multiplikationen.
    pub inline: HashSet<NodeId>,
}

/// Vorbedingung: `g` ist verifiziert. Nachbedingung: kein Composite, gleiche Ein- und Ausgabetypen.
pub fn decompose(g: &Graph) -> Result<Decomposed, IrError> {
    let mut graph = Graph::new();
    let mut inline = HashSet::new();
    let mut map: Vec<NodeId> = Vec::with_capacity(g.nodes().len());
    for n in g.nodes() {
        let op = n.op.map_operands(|o| map[o.index()]);
        map.push(match op {
            Op::Input(_) => graph.input(n.ty.clone())?,
            Op::Composite(c) => {
                let first = graph.nodes().len();
                let out = lower_composite(&mut graph, &c)?;
                let mut result = out;
                while let Op::View(_, x) = graph.node(result).op {
                    result = x;
                }
                inline.extend(graph.ids().take(result.index()).skip(first));
                out
            }
            op => graph.add(op)?,
        });
    }
    graph.set_outputs(g.outputs().iter().map(|o| map[o.index()]).collect())?;
    Ok(Decomposed { graph, inline })
}
