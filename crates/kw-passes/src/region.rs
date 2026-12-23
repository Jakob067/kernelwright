//! Ein Kernel als Teil des Graphen: was er schreibt, was er laedt, was er selbst berechnet.

use crate::cost::estimate;
use crate::decompose::Contraction;
use crate::kernel::Builder;
use crate::program::LowerError;
use crate::schedule::Schedule;
use kw_ir::loops::{Ix, Kernel, Ranges};
use kw_ir::{Graph, NodeId, Op, ViewOp};
use std::collections::{BTreeSet, HashMap, HashSet};

/// Was ein Kernel schreibt. `copy`: der Wert steht schon in einem Puffer oder braucht keinen (View,
/// Konstante) und wird in eine Ausgabe kopiert; sonst wird der Knoten hier berechnet.
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Debug)]
pub struct Root {
    pub node: NodeId,
    pub copy: bool,
}

/// Kernel und die Quellknoten seiner lesbaren Parameter; der letzte Parameter ist die Ausgabe.
#[derive(Clone)]
pub struct Lowered {
    pub kernel: Kernel,
    pub sources: Vec<NodeId>,
}

pub struct Region<'a> {
    pub graph: &'a Graph,
    /// Berechnete Knoten ohne eigenen Puffer.
    pub inline: HashSet<NodeId>,
    /// Views mit eigenem Puffer. Ein Pad schreibt nur sein Inneres, der Rand steht schon da.
    pub stored_views: HashSet<NodeId>,
    pub contractions: &'a HashMap<NodeId, Contraction>,
    /// Knoten, die nur von festen Eingaben abhaengen: ihre Kernel laufen einmal statt bei jedem Lauf.
    pub fixed: HashSet<NodeId>,
}

impl Region<'_> {
    /// Liegt der Knoten in einem Puffer, wenn ihn ein anderer Kernel liest?
    pub fn is_buffer(&self, n: NodeId) -> bool {
        match self.graph.node(n).op {
            Op::Input(_) => true,
            Op::Const(_) => false,
            Op::View(..) => self.stored_views.contains(&n) && !self.inline.contains(&n),
            _ => !self.inline.contains(&n),
        }
    }

    /// Schritt je Achse im Puffer des Knotens.
    pub fn strides(&self, n: NodeId) -> Vec<i64> {
        strides(self.graph.dims(n))
    }

    /// Knoten, ueber dessen Elemente der Kernel laeuft: der gepaddete Tensor statt des Pads.
    pub fn domain(&self, root: Root) -> NodeId {
        match self.graph.node(root.node).op {
            Op::View(ViewOp::Pad { .. }, x) if !root.copy => x,
            _ => root.node,
        }
    }

    /// Schreibt `root` in einen eigenen Puffer. Vorbedingung: `root` hat mindestens ein Element.
    pub fn kernel(&self, root: Root, s: &Schedule) -> Result<Lowered, LowerError> {
        let mut tiled = None;
        if s.tiles
            && let [c] = self.contractions_in(root)[..]
        {
            tiled = Builder::new(self).tiled(root, c, s)?;
        }
        if s.tile.is_some()
            && let Some(t) = tiled
        {
            return Ok(t);
        }
        // Der sequenzielle Kernel zeigt, wovon die Reduktionen abhaengen und was sie laden.
        let naive = Builder::new(self).sequential(root)?;
        let loops = if s.parallel {
            Builder::new(self).parallel(root, &naive, s)?
        } else {
            naive.lowered
        };
        // Kacheln rechnen immer volle Breite; bei einem Kanal je Gruppe sind Schleifen schneller.
        let faster = |t: &Lowered| estimate(&t.kernel) <= estimate(&loops.kernel);
        Ok(tiled.filter(faster).unwrap_or(loops))
    }

    /// Kontraktionen, die der Kernel selbst rechnet.
    fn contractions_in(&self, root: Root) -> Vec<NodeId> {
        let mut found = BTreeSet::new();
        let mut seen = HashSet::new();
        let mut open = vec![root.node];
        while let Some(n) = open.pop() {
            let own = n == root.node && !root.copy;
            if !seen.insert(n) || (!own && self.is_buffer(n)) {
                continue;
            }
            if self.contractions.contains_key(&n) {
                found.insert(n);
            }
            open.extend(self.graph.node(n).op.operands());
        }
        found.into_iter().collect()
    }

    /// Index in der Domaene von `root`, an dem das Element `at` von `from` landet. `None`, wenn der
    /// Weg dorthin Elemente weglaesst, vervielfacht oder zusammenfasst.
    pub fn forward(&self, root: Root, from: NodeId, at: &[Ix], r: &impl Ranges) -> Option<Vec<Ix>> {
        let mut known = HashMap::from([(from, Some(at.to_vec()))]);
        self.forward_to(self.domain(root), root, r, &mut known)
    }

    fn forward_to(
        &self,
        n: NodeId,
        root: Root,
        r: &impl Ranges,
        known: &mut HashMap<NodeId, Option<Vec<Ix>>>,
    ) -> Option<Vec<Ix>> {
        if let Some(at) = known.get(&n) {
            return at.clone();
        }
        if self.is_buffer(n) && (n != root.node || root.copy) {
            return None;
        }
        let op = &self.graph.node(n).op;
        let at = match op {
            Op::Unary(..) | Op::Binary(..) | Op::Compare(..) | Op::Select { .. } | Op::Cast(..) => {
                let mut operands = op.operands().into_iter();
                operands.find_map(|o| self.forward_to(o, root, r, known))
            }
            Op::View(v, x) => self.forward_to(*x, root, r, known).and_then(|at| {
                let from = self.graph.dims(*x);
                match v {
                    ViewOp::Reshape(to) => {
                        let flat = flat(&at, from, r);
                        Some(unravel(&flat, to.dims(), r))
                    }
                    ViewOp::Permute(p) => {
                        Some(p.iter().map(|&a| at[usize::from(a)].clone()).collect())
                    }
                    ViewOp::Expand(to) if to.dims() == from => Some(at),
                    _ => None,
                }
            }),
            _ => None,
        };
        known.insert(n, at.clone());
        at
    }
}

pub fn shift(at: &[Ix], by: &[u64], r: &impl Ranges) -> Vec<Ix> {
    let each = |(a, &lo): (&Ix, &u64)| Ix::sum([(a, 1)], lo as i64, r);
    at.iter().zip(by).map(each).collect()
}

/// Zeilenweise Nummer des Elements `at`.
pub fn flat(at: &[Ix], dims: &[u64], r: &impl Ranges) -> Ix {
    Ix::sum(at.iter().zip(strides(dims)), 0, r)
}

fn strides(dims: &[u64]) -> Vec<i64> {
    let mut s = vec![1; dims.len()];
    for i in (1..dims.len()).rev() {
        s[i - 1] = s[i] * dims[i] as i64;
    }
    s
}

/// Umkehrung von `flat`.
pub fn unravel(flat: &Ix, dims: &[u64], r: &impl Ranges) -> Vec<Ix> {
    let outer = dims.iter().position(|&d| d > 1);
    let mut step: i64 = dims.iter().map(|&d| d as i64).product();
    let each = |(i, &d): (usize, &u64)| {
        step /= (d as i64).max(1);
        match d {
            1 => Ix::constant(0),
            // Die aeusserste Achse braucht kein Modulo, der Index liegt in der Shape.
            _ if Some(i) == outer => flat.div(step, r),
            _ => flat.div(step, r).rem(d as i64, r),
        }
    };
    dims.iter().enumerate().map(each).collect()
}
