//! Speicherlage fuer Faltungen und Matrixprodukte, als Umbau des Graphen.
//!
//! `matmul2d` braucht je Operand eine Achse ohne Luecken. Liegt die Eingabe einer Faltung als NHWC und
//! das Gewicht als OHWI, sind Fensterspalte und Kanal zusammen eine solche Achse. Der Rand der Faltung
//! steht fest im Puffer, sonst muesste jeder Zugriff ihn abfragen.
//!
//! Umsortierte Operanden eines Matmul duerfen in einen eigenen Puffer. Ob sich das lohnt, entscheidet
//! die Fusion: Liegen beide Achsen auch durch die Views hindurch gleichmaessig, bleibt es beim Lesen
//! an Ort und Stelle; sonst schreibt meist schon der Kernel davor in der neuen Reihenfolge.

use kw_ir::{Composite, Graph, IrError, NodeId, Op, Scalar, Shape, ViewOp};
use std::collections::{HashMap, HashSet};

pub struct Laid {
    pub graph: Graph,
    /// Views, die einen eigenen Puffer bekommen.
    pub stored: HashSet<NodeId>,
}

const NHWC: [u8; 4] = [0, 2, 3, 1];
const NCHW: [u8; 4] = [0, 3, 1, 2];

/// Rand je raeumlicher Achse.
#[derive(Clone, Copy, PartialEq, Eq, Default, Debug)]
struct Margin {
    lo: [u64; 2],
    hi: [u64; 2],
}

impl Margin {
    const NONE: Self = Self {
        lo: [0; 2],
        hi: [0; 2],
    };

    fn union(self, o: Self) -> Self {
        let max = |a: [u64; 2], b: [u64; 2]| [a[0].max(b[0]), a[1].max(b[1])];
        Self {
            lo: max(self.lo, o.lo),
            hi: max(self.hi, o.hi),
        }
    }
}

/// Tensor hinter dem Nullrand einer Faltungseingabe, sonst die Eingabe selbst.
fn unpadded(g: &Graph, x: NodeId) -> (NodeId, Margin) {
    if let Op::View(ViewOp::Pad { lo, hi, value }, y) = &g.node(x).op
        && [&lo[..2], &hi[..2]] == [[0, 0]; 2]
        && Scalar::from_f64(value.dtype(), 0.0) == Some(*value)
    {
        let (lo, hi) = ([lo[2], lo[3]], [hi[2], hi[3]]);
        return (*y, Margin { lo, hi });
    }
    (x, Margin::NONE)
}

/// Vorbedingung: `g` ist verifiziert. Nachbedingung: gleiche Ein- und Ausgabetypen, gleiche Werte.
/// Jeder Knoten vor einer Faltung liegt einmal als NHWC mit dem groessten verlangten Rand; alle
/// uebrigen Leser sehen ihn durch eine View.
pub fn layout(g: &Graph) -> Result<Laid, IrError> {
    let mut wanted: HashMap<NodeId, Margin> = HashMap::new();
    for (id, n) in g.ids().zip(g.nodes()) {
        if let Op::Composite(Composite::Conv2d { x, .. }) = n.op
            && g.ty(id).shape.numel() > 0
        {
            let (y, margin) = unpadded(g, x);
            let m = wanted.entry(y).or_default();
            *m = m.union(margin);
        }
    }
    let mut b = Build {
        out: Graph::new(),
        stored: HashSet::new(),
        inputs: HashMap::new(),
        weights: HashMap::new(),
    };
    let mut map: Vec<NodeId> = Vec::with_capacity(g.nodes().len());
    for (id, n) in g.ids().zip(g.nodes()) {
        let op = n.op.map_operands(|o| map[o.index()]);
        let mut new = match op {
            Op::Input(_) => b.out.input(n.ty.clone())?,
            Op::Composite(Composite::Conv2d { .. }) if n.ty.shape.numel() > 0 => {
                b.convolution(g, id, &op)?
            }
            Op::Composite(Composite::MatMul { a, b: other }) => {
                for x in [a, other] {
                    if reordered(&b.out, x) {
                        b.stored.insert(x);
                    }
                }
                b.out.add(op)?
            }
            op => b.out.add(op)?,
        };
        if let Some(&m) = wanted.get(&id) {
            new = b.store(id, new, m)?;
        }
        map.push(new);
    }
    let outputs = g.outputs().iter().map(|o| map[o.index()]).collect();
    b.out.set_outputs(outputs)?;
    Ok(Laid {
        graph: b.out,
        stored: b.stored,
    })
}

/// Steht vor `x` ein Permute, und braucht `x` als Puffer nicht mehr Platz als seine Quelle?
fn reordered(g: &Graph, mut x: NodeId) -> bool {
    let mut permuted = false;
    while let Op::View(v, from) = &g.node(x).op {
        match v {
            ViewOp::Permute(_) => permuted = true,
            ViewOp::Reshape(_) | ViewOp::Slice { .. } => {}
            _ => return false,
        }
        x = *from;
    }
    permuted
}

struct Build {
    out: Graph,
    stored: HashSet<NodeId>,
    /// Gespeicherte Faltungseingaben, nach Knoten des alten Graphen.
    inputs: HashMap<NodeId, (NodeId, Margin)>,
    /// Gepackte Gewichte, nach Knoten des neuen Graphen.
    weights: HashMap<NodeId, NodeId>,
}

impl Build {
    fn view(&mut self, v: ViewOp, x: NodeId) -> Result<NodeId, IrError> {
        self.out.add(Op::View(v, x))
    }

    fn reshape(&mut self, x: NodeId, dims: &[u64]) -> Result<NodeId, IrError> {
        self.view(ViewOp::Reshape(Shape::new(dims.to_vec())), x)
    }

    /// Speichert `x` als NHWC mit Rand `m`; liefert die Sicht ohne Rand als NCHW.
    fn store(&mut self, old: NodeId, x: NodeId, m: Margin) -> Result<NodeId, IrError> {
        let mut p = self.view(ViewOp::Permute(NHWC.into()), x)?;
        if m != Margin::NONE {
            let dtype = self.out.ty(x).dtype;
            let zero = Scalar::from_f64(dtype, 0.0);
            let zero = zero.ok_or(IrError::DTypeNotAllowed {
                op: "conv2d",
                dtype,
            })?;
            let pad = ViewOp::Pad {
                lo: [0, m.lo[0], m.lo[1], 0].into(),
                hi: [0, m.hi[0], m.hi[1], 0].into(),
                value: zero,
            };
            p = self.view(pad, p)?;
        }
        self.stored.insert(p);
        self.inputs.insert(old, (p, m));
        let inner = self.trimmed(p, m, Margin::NONE)?;
        self.view(ViewOp::Permute(NCHW.into()), inner)
    }

    /// Schneidet vom gespeicherten Rand `has` alles ausser `keep` ab.
    fn trimmed(&mut self, p: NodeId, has: Margin, keep: Margin) -> Result<NodeId, IrError> {
        if has == keep {
            return Ok(p);
        }
        let cut = |i: usize| [has.lo[i] - keep.lo[i], has.hi[i] - keep.hi[i]];
        let (rows, cols) = (cut(0), cut(1));
        let d = self.out.dims(p).to_vec();
        let slice = ViewOp::Slice {
            start: [0, rows[0], cols[0], 0].into(),
            len: [
                d[0],
                d[1] - rows[0] - rows[1],
                d[2] - cols[0] - cols[1],
                d[3],
            ]
            .into(),
            step: [1; 4].into(),
        };
        self.view(slice, p)
    }

    fn convolution(&mut self, g: &Graph, id: NodeId, op: &Op) -> Result<NodeId, IrError> {
        let (
            Op::Composite(Composite::Conv2d { x: old, .. }),
            Op::Composite(Composite::Conv2d {
                w,
                stride,
                dilation,
                groups,
                ..
            }),
        ) = (&g.node(id).op, op)
        else {
            return self.out.add(op.clone());
        };
        let (y, margin) = unpadded(g, *old);
        let (p, has) = self.inputs[&y];
        let x = self.trimmed(p, has, margin)?;
        let [o, i, kh, kv] = self.out.dims(*w)[..] else {
            return self.out.add(op.clone());
        };
        if [kh, kv, *groups] == [1; 3] && *stride == [1, 1] && has == Margin::NONE {
            // Alle Bildpunkte bilden eine Zeilenachse ohne Luecken.
            let out = g.dims(id);
            let a = self.reshape(x, &[out[0] * out[2] * out[3], i])?;
            let b = self.reshape(*w, &[o, i])?;
            let b = self.view(ViewOp::Permute([1, 0].into()), b)?;
            let y = self.out.add(Op::Composite(Composite::MatMul { a, b }))?;
            let y = self.reshape(y, &[out[0], out[2], out[3], o])?;
            return self.view(ViewOp::Permute(NCHW.into()), y);
        }
        let x = self.view(ViewOp::Permute(NCHW.into()), x)?;
        // Je Gruppe ein Kanal: das Fenster haengt schon zusammen.
        let w = if i > 1 && kh * kv > 1 {
            let packed = match self.weights.get(w) {
                Some(&p) => p,
                None => {
                    let p = self.view(ViewOp::Permute(NHWC.into()), *w)?;
                    self.stored.insert(p);
                    self.weights.insert(*w, p);
                    p
                }
            };
            self.view(ViewOp::Permute(NCHW.into()), packed)?
        } else {
            *w
        };
        self.out.add(Op::Composite(Composite::Conv2d {
            x,
            w,
            stride: *stride,
            dilation: *dilation,
            groups: *groups,
        }))
    }
}
