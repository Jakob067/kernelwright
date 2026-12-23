use crate::graph::{Graph, IrError};
use crate::op::{NodeId, Op};
use std::collections::{HashMap, HashSet};

/// Teilgraph, der `outputs` berechnet. Knoten mit `cut` und Eingaben von `g` werden Eingaben; welche
/// das sind, steht in ihrer neuen Reihenfolge im zweiten Ergebnis. Eine Ausgabe wird immer berechnet,
/// ausser sie ist selbst eine Eingabe von `g`. Die Reihenfolge der Knoten bleibt.
pub fn extract(
    g: &Graph,
    outputs: &[NodeId],
    cut: impl Fn(NodeId) -> bool,
) -> Result<(Graph, Vec<NodeId>), IrError> {
    let is_input =
        |n: NodeId| matches!(g.node(n).op, Op::Input(_)) || (!outputs.contains(&n) && cut(n));
    let mut needed = HashSet::new();
    let mut open = outputs.to_vec();
    while let Some(n) = open.pop() {
        if needed.insert(n) && !is_input(n) {
            open.extend(g.node(n).op.operands());
        }
    }
    let mut out = Graph::new();
    let mut inputs = Vec::new();
    let mut map: HashMap<NodeId, NodeId> = HashMap::new();
    for n in g.ids().filter(|n| needed.contains(n)) {
        let new = if is_input(n) {
            inputs.push(n);
            out.input(g.ty(n).clone())?
        } else {
            out.add(g.node(n).op.map_operands(|o| map[&o]))?
        };
        map.insert(n, new);
    }
    out.set_outputs(outputs.iter().map(|o| map[o]).collect())?;
    Ok((out, inputs))
}

#[cfg(test)]
mod tests {
    use super::extract;
    use crate::op::NodeId;
    use crate::parse;

    #[test]
    fn keeps_only_what_the_outputs_need() {
        let g = parse(
            "%0 = input 0 : f32[4]\n%1 = input 1 : f32[4]\n%2 = exp %0 : f32[4]\n\
             %3 = add %2, %1 : f32[4]\n%4 = neg %3 : f32[4]\n%5 = mul %4, %2 : f32[4]\nreturn %5",
        )
        .unwrap();
        let (part, inputs) = extract(&g, &[NodeId(5)], |n| n == NodeId(3)).unwrap();
        let want = "%0 = input 0 : f32[4]\n%1 = exp %0 : f32[4]\n%2 = input 1 : f32[4]\n\
                    %3 = neg %2 : f32[4]\n%4 = mul %3, %1 : f32[4]\nreturn %4";
        assert_eq!(part, parse(want).unwrap());
        assert_eq!(inputs, [NodeId(0), NodeId(3)]);
        // Eine Ausgabe wird berechnet, auch wenn sie an einem Schnitt liegt.
        let (part, inputs) = extract(&g, &[NodeId(3)], |n| n == NodeId(3)).unwrap();
        assert_eq!((part.nodes().len(), inputs.len()), (4, 2));
    }
}
