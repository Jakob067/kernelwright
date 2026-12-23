use kw_ir::{Graph, IrError, NodeId, Op, lower_composite};
use std::collections::{HashMap, HashSet};

/// Achsen eines Matrixprodukts im Operanden seines Summenknotens. Alle anderen nicht reduzierten
/// Achsen sind Stapelachsen.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Contraction {
    pub rows: usize,
    pub cols: usize,
}

/// Graph ohne Composite.
pub struct Decomposed {
    pub graph: Graph,
    /// Knoten, die nie in einen Puffer geschrieben, sondern am Verwendungsort berechnet werden:
    /// das Innere von Matmul/Conv. Als Puffer waere es so gross wie die Zahl der Multiplikationen.
    pub inline: HashSet<NodeId>,
    /// Summenknoten der Matmul und Conv.
    pub contractions: HashMap<NodeId, Contraction>,
    /// `stored` mit den neuen Nummern.
    pub stored: HashSet<NodeId>,
    /// Je neuem Knoten der alte, aus dem er entstanden ist.
    pub origin: Vec<NodeId>,
    /// Je altem Knoten der neue, der dessen Elemente rechnet; bei Composite vor dem letzten Reshape.
    pub result: Vec<NodeId>,
}

/// Vorbedingung: `g` ist verifiziert, `stored` sind Views darin. Nachbedingung: kein Composite, gleiche
/// Ein- und Ausgabetypen.
pub fn decompose(g: &Graph, stored: &HashSet<NodeId>) -> Result<Decomposed, IrError> {
    let mut graph = Graph::new();
    let mut inline = HashSet::new();
    let mut contractions = HashMap::new();
    let mut map: Vec<NodeId> = Vec::with_capacity(g.nodes().len());
    let (mut origin, mut results, mut named) = (Vec::new(), Vec::new(), HashSet::new());
    for (id, n) in g.ids().zip(g.nodes()) {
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
                let sum = match graph.node(result).op {
                    Op::Cast(_, x) => x,
                    _ => result,
                };
                contractions.insert(sum, axes(&c, graph.dims(sum).len()));
                results.push(result);
                out
            }
            op => graph.add(op)?,
        });
        origin.resize(graph.nodes().len(), id);
        // Gleiche Knoten teilt der Graph: ein Knoten von `g` kann schon im Inneren eines Composite
        // stehen. Dann gehoert er sich selbst.
        if let Some(new) = map.last().filter(|&&new| named.insert(new)) {
            origin[new.index()] = id;
        }
        if results.len() < map.len() {
            results.extend(map.last());
        }
    }
    graph.set_outputs(g.outputs().iter().map(|o| map[o.index()]).collect())?;
    Ok(Decomposed {
        graph,
        inline,
        contractions,
        stored: stored.iter().map(|s| map[s.index()]).collect(),
        origin,
        result: results,
    })
}

/// Lage der Achsen, wie `lower_composite` sie anlegt.
fn axes(c: &kw_ir::Composite, kept: usize) -> Contraction {
    match c {
        // [..batch, m, n, k]
        kw_ir::Composite::MatMul { .. } => Contraction {
            rows: kept - 2,
            cols: kept - 1,
        },
        // [n, g, o, h, v, i, kh, kv]
        kw_ir::Composite::Conv2d { .. } => Contraction { rows: 4, cols: 2 },
    }
}
