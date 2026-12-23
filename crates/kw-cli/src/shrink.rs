//! Verkleinert einen fehlschlagenden Fall. Jeder Kandidat ist ein gueltiger Graph; behalten wird
//! er nur, wenn `fails` weiterhin zutrifft und er nach `size` echt kleiner ist (terminiert).

use crate::case::Case;
use kw_interp::{Tensor, eval};
use kw_ir::{Graph, IrError, NodeId, Op, Scalar, Shape, Ty, ViewOp};

pub fn shrink(case: Case, fails: &mut dyn FnMut(&Case) -> bool) -> Case {
    let mut best = case;
    'again: loop {
        for c in candidates(&best) {
            if size(&c) < size(&best) && fails(&c) {
                best = c;
                continue 'again;
            }
        }
        return best;
    }
}

/// Lexikografisch: echte Operationen, Knoten, Ausgaben, Elemente, "unruhige" Werte.
fn size(c: &Case) -> (usize, usize, usize, u64, usize) {
    let nodes = c.graph.nodes();
    let ops = nodes
        .iter()
        .filter(|n| !matches!(n.op, Op::Input(_) | Op::Const(_)))
        .count();
    let elements = nodes.iter().map(|n| n.ty.shape.numel()).sum();
    let noisy = c
        .inputs
        .iter()
        .flat_map(Tensor::data)
        .filter(|&&s| s != zero(s) && s != one(s))
        .count();
    (ops, nodes.len(), c.graph.outputs().len(), elements, noisy)
}

fn candidates(c: &Case) -> impl Iterator<Item = Case> + use<> {
    let c = c.clone();
    let values = eval(&c.graph, &c.inputs).unwrap_or_default();
    let outputs = c.graph.outputs().to_vec();
    let n = c.graph.nodes().len() as u32;

    let single: Vec<Case> = outputs
        .iter()
        .filter(|_| outputs.len() > 1)
        .filter_map(|&o| rebuild(&c, &[o], |_| None))
        .collect();
    // Ausgabe durch einen Vorgaenger ersetzen, dann Knoten durch ihre berechneten Werte.
    let c2 = c.clone();
    let earlier = outputs.clone().into_iter().flat_map(move |o| {
        let ops = c2.graph.node(o).op.operands();
        ops.into_iter()
            .filter_map(|p| rebuild(&c2, &[p], |_| None))
            .collect::<Vec<_>>()
    });
    let (c3, out3) = (c.clone(), outputs.clone());
    let cut = (0..n).map(NodeId).rev().filter_map(move |id| {
        let op = &c3.graph.node(id).op;
        let keep = matches!(op, Op::Input(_)) || out3.contains(&id);
        let value = values.get(id.index()).filter(|_| !keep)?;
        rebuild(&c3, &out3, |i| {
            (i == id).then(|| Replace::Value(value.clone()))
        })
    });
    let (c4, out4) = (c.clone(), outputs);
    let bypass = (0..n).map(NodeId).rev().flat_map(move |id| {
        let node = c4.graph.node(id);
        node.op
            .operands()
            .into_iter()
            .filter(|&o| c4.graph.ty(o) == &node.ty)
            .filter_map(|o| rebuild(&c4, &out4, |i| (i == id).then_some(Replace::Node(o))))
            .collect::<Vec<_>>()
    });
    single
        .into_iter()
        .chain(earlier)
        .chain(cut)
        .chain(bypass)
        .chain(smaller_dims(c.clone()))
        .chain(simpler_values(c))
}

enum Replace {
    Value(Tensor),
    Node(NodeId),
}

/// Kopiert, was von `outputs` erreichbar ist, und ersetzt dabei Knoten.
fn rebuild(
    c: &Case,
    outputs: &[NodeId],
    replace: impl Fn(NodeId) -> Option<Replace>,
) -> Option<Case> {
    let g = &c.graph;
    let mut live = vec![false; g.nodes().len()];
    for o in outputs {
        live[o.index()] = true;
    }
    for id in g.ids().collect::<Vec<_>>().into_iter().rev() {
        if live[id.index()] {
            match replace(id) {
                Some(Replace::Value(_)) => {}
                Some(Replace::Node(n)) => live[n.index()] = true,
                None => {
                    for o in g.node(id).op.operands() {
                        live[o.index()] = true;
                    }
                }
            }
        }
    }
    let mut out = Graph::new();
    let mut inputs = Vec::new();
    let mut map = vec![NodeId(0); g.nodes().len()];
    for id in g.ids().filter(|i| live[i.index()]) {
        let tensor = match (replace(id), &g.node(id).op) {
            (Some(Replace::Node(n)), _) => {
                map[id.index()] = map[n.index()];
                continue;
            }
            (Some(Replace::Value(t)), _) => t,
            (None, Op::Input(i)) => c.inputs[*i as usize].clone(),
            (None, op) => {
                map[id.index()] = out.add(op.map_operands(|o| map[o.index()])).ok()?;
                continue;
            }
        };
        map[id.index()] = out.input(tensor.ty().clone()).ok()?;
        inputs.push(tensor);
    }
    out.set_outputs(outputs.iter().map(|o| map[o.index()]).collect())
        .ok()?;
    Some(Case { graph: out, inputs })
}

/// Kuerzt alle Achsen einer Groesse gemeinsam: elementweise Operanden bleiben so passend.
/// Kandidaten, die eine Typregel verletzen, fallen weg.
fn smaller_dims(c: Case) -> impl Iterator<Item = Case> {
    let mut sizes: Vec<u64> = c
        .graph
        .nodes()
        .iter()
        .flat_map(|n| n.ty.shape.dims().to_vec())
        .filter(|&d| d > 1)
        .collect();
    sizes.sort_unstable();
    sizes.dedup();
    sizes.into_iter().rev().flat_map(move |d| {
        let half = d / 2;
        [(0, half), (d - half, half), (0, d - 1), (1, d - 1)]
            .into_iter()
            .filter_map(|(start, len)| crop(&c, d, start, len).ok().flatten())
            .collect::<Vec<_>>()
    })
}

fn crop(c: &Case, dim: u64, start: u64, len: u64) -> Result<Option<Case>, IrError> {
    let cropped = |s: &Shape| -> Vec<u64> {
        let f = |&d: &u64| if d == dim { len } else { d };
        s.dims().iter().map(f).collect()
    };
    let mut out = Graph::new();
    let mut inputs = Vec::new();
    let mut map: Vec<NodeId> = Vec::new();
    for n in c.graph.nodes() {
        let id = match &n.op {
            Op::Input(i) => {
                let Some(t) = crop_tensor(&c.inputs[*i as usize], dim, start, len) else {
                    return Ok(None);
                };
                let id = out.input(t.ty().clone())?;
                inputs.push(t);
                id
            }
            op => {
                let op = match op.map_operands(|o| map[o.index()]) {
                    Op::View(ViewOp::Reshape(s), x) => {
                        Op::View(ViewOp::Reshape(Shape::new(cropped(&s))), x)
                    }
                    Op::View(ViewOp::Expand(s), x) => {
                        Op::View(ViewOp::Expand(Shape::new(cropped(&s))), x)
                    }
                    op => op,
                };
                out.add(op)?
            }
        };
        map.push(id);
    }
    out.set_outputs(c.graph.outputs().iter().map(|o| map[o.index()]).collect())?;
    Ok(Some(Case { graph: out, inputs }))
}

/// Schneidet mit dem Interpreter selbst zu.
fn crop_tensor(t: &Tensor, dim: u64, start: u64, len: u64) -> Option<Tensor> {
    let dims = t.dims();
    let pick = |hit: u64, miss: &dyn Fn(u64) -> u64| {
        dims.iter()
            .map(|&d| if d == dim { hit } else { miss(d) })
            .collect::<Box<[u64]>>()
    };
    let mut g = Graph::new();
    let x = g.input(t.ty().clone()).ok()?;
    let v = ViewOp::Slice {
        start: pick(start, &|_| 0),
        len: pick(len, &|d| d),
        step: pick(1, &|_| 1),
    };
    let y = g.add(Op::View(v, x)).ok()?;
    g.set_outputs(vec![y]).ok()?;
    kw_interp::eval_outputs(&g, std::slice::from_ref(t))
        .ok()?
        .pop()
}

fn zero(s: Scalar) -> Scalar {
    match s {
        Scalar::Bool(_) => Scalar::Bool(false),
        Scalar::I32(_) => Scalar::I32(0),
        Scalar::I64(_) => Scalar::I64(0),
        Scalar::F16(_) => Scalar::F16(0),
        Scalar::BF16(_) => Scalar::BF16(0),
        Scalar::F32(_) => Scalar::F32(0),
    }
}

fn one(s: Scalar) -> Scalar {
    match s {
        Scalar::Bool(_) => Scalar::Bool(true),
        Scalar::I32(_) => Scalar::I32(1),
        Scalar::I64(_) => Scalar::I64(1),
        _ => Scalar::from_f64(s.dtype(), 1.0).unwrap_or(s),
    }
}

/// Setzt einzelne Werte auf 1 oder 0. Nur fuer kleine Faelle, sonst zu viele Anfragen.
fn simpler_values(c: Case) -> impl Iterator<Item = Case> {
    let total: usize = c.inputs.iter().map(|t| t.data().len()).sum();
    let limit = if total <= 64 { usize::MAX } else { 0 };
    let slots: Vec<(usize, usize)> = c
        .inputs
        .iter()
        .enumerate()
        .flat_map(|(i, t)| (0..t.data().len()).map(move |j| (i, j)))
        .take(limit)
        .collect();
    slots.into_iter().flat_map(move |(i, j)| {
        let old = c.inputs[i].data()[j];
        [one(old), zero(old)]
            .into_iter()
            .filter_map(|v| {
                let mut data = c.inputs[i].data().to_vec();
                data[j] = v;
                let mut out = c.clone();
                let ty: Ty = c.inputs[i].ty().clone();
                out.inputs[i] = Tensor::new(ty, data).ok()?;
                Some(out)
            })
            .collect::<Vec<_>>()
    })
}
