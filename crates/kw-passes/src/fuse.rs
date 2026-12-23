//! Fusion: welche Knoten keinen eigenen Puffer bekommen, sondern in den Kerneln ihrer Leser gerechnet
//! werden.
//!
//! Von den Ausgaben her wird jeder Knoten einmal probeweise in alle Kernel gezogen, die ihn laden.
//! Das bleibt, wenn die geschaetzte Zeit dieser Kernel und seines eigenen zusammen nicht steigt. Die
//! Grenzen der Fusion (Doppelarbeit, zu wenig parallele Zeilen, zweites Matrixprodukt, zu viele
//! Puffer) stecken damit alle in einer Regel.

use crate::cost::estimate;
use crate::program::LowerError;
use crate::region::{Region, Root};
use crate::schedule::Schedule;
use kw_ir::{NodeId, Op};
use std::collections::{BTreeSet, HashMap};

/// So viele Puffer bindet Metal hoechstens an einen Kernel.
const MAX_BUFFERS: usize = 31;

/// Ueber so viele Laeufe verteilt sich eine Vorbereitung.
const RUNS: f64 = 1000.0;

/// Vorbedingung: `outputs` sind die Kernel, die Ausgaben schreiben, jeder mit mindestens einem
/// Element. Nachbedingung: nur `region.inline` waechst; Knoten aus `outputs` ohne `copy` behalten
/// ihren Puffer.
pub fn fuse(region: &mut Region, outputs: &[Root], s: &Schedule) -> Result<(), LowerError> {
    let mut readers: HashMap<NodeId, Vec<NodeId>> = HashMap::new();
    for (id, n) in region.graph.ids().zip(region.graph.nodes()) {
        for o in n.op.operands() {
            readers.entry(o).or_default().push(id);
        }
    }
    // Kernel, die nach heutigem Stand laufen, mit geschaetzter Zeit.
    let mut kernels: HashMap<Root, f64> = HashMap::new();
    for &r in outputs {
        kernels.insert(r, cost(region, r, outputs, s)?);
    }
    let nodes: Vec<NodeId> = region.graph.ids().collect();
    for &node in nodes.iter().rev() {
        let own = Root { node, copy: false };
        let is_input = matches!(region.graph.node(node).op, Op::Input(_));
        if is_input || !region.is_buffer(node) || kernels.contains_key(&own) {
            continue;
        }
        let users = loading(region, node, &readers, &kernels);
        if users.is_empty() || region.graph.ty(node).shape.numel() == 0 {
            continue;
        }
        let alone = cost(region, own, outputs, s)?;
        let before: f64 = users.iter().map(|u| kernels[u]).sum::<f64>() + alone;
        region.inline.insert(node);
        let fused: Vec<(Root, f64)> = users
            .iter()
            .map(|&u| Ok((u, cost(region, u, outputs, s)?)))
            .collect::<Result<_, LowerError>>()?;
        if fused.iter().map(|(_, c)| c).sum::<f64>() <= before {
            kernels.extend(fused);
        } else {
            region.inline.remove(&node);
            kernels.insert(own, alone);
        }
    }
    Ok(())
}

fn cost(region: &Region, root: Root, outputs: &[Root], s: &Schedule) -> Result<f64, LowerError> {
    let k = region.kernel(root, s)?.kernel;
    let fits = k.mems.len() <= MAX_BUFFERS;
    // Was nur einmal laeuft, verteilt sich auf viele Laeufe. Nie 0: sonst waere dort jede noch so
    // teure Doppelarbeit umsonst. Ausgaben schreibt jeder Lauf neu.
    let once = !root.copy && region.fixed.contains(&root.node) && !outputs.contains(&root);
    Ok(match (fits, once) {
        (false, _) => f64::INFINITY,
        (true, true) => estimate(&k) / RUNS,
        (true, false) => estimate(&k),
    })
}

/// Kernel, die den Puffer von `n` laden, auch hinter Views und schon fusionierten Knoten.
fn loading(
    region: &Region,
    n: NodeId,
    readers: &HashMap<NodeId, Vec<NodeId>>,
    kernels: &HashMap<Root, f64>,
) -> BTreeSet<Root> {
    let mut users = BTreeSet::new();
    let mut seen = BTreeSet::from([n]);
    let mut open = vec![n];
    while let Some(m) = open.pop() {
        let copy = Root {
            node: m,
            copy: true,
        };
        if kernels.contains_key(&copy) {
            users.insert(copy);
        }
        for &node in readers.get(&m).into_iter().flatten() {
            if region.is_buffer(node) {
                let r = Root { node, copy: false };
                users.extend(kernels.contains_key(&r).then_some(r));
            } else if seen.insert(node) {
                open.push(node);
            }
        }
    }
    users
}
