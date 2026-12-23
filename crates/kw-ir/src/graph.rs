use crate::op::{BinaryOp, CmpOp, Composite, NodeId, Op, ReduceOp, UnaryOp, ViewOp};
use crate::types::{DType, Shape, Ty};
use std::collections::HashMap;
use std::fmt;

/// Verletzte Typregel einer einzelnen Operation.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum IrError {
    UnknownOperand(NodeId),
    InputNeedsType,
    DTypeNotAllowed { op: &'static str, dtype: DType },
    DTypeMismatch { a: DType, b: DType },
    ShapeMismatch { a: Shape, b: Shape },
    RankMismatch { expected: usize, got: usize },
    RankTooSmall { min: usize, got: usize },
    RankTooLarge(usize),
    AxisOutOfRange { axis: u8, rank: usize },
    AxesNotAscending(Box<[u8]>),
    NoAxes,
    MaxOverEmptyAxis { axis: u8 },
    ReshapeChangesCount { from: Shape, to: Shape },
    NotAPermutation(Box<[u8]>),
    ExpandNonUnit { axis: usize, from: u64, to: u64 },
    PadValueDType { value: DType, x: DType },
    SliceOutOfRange { axis: usize },
    ZeroStep(&'static str),
    WindowTooLarge { axis: usize, needs: u64, has: u64 },
    Channels(&'static str),
    ShapeTooLarge(Shape),
}

impl fmt::Display for IrError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownOperand(n) => write!(f, "Operand %{} ist (noch) nicht definiert", n.0),
            Self::InputNeedsType => write!(f, "Eingaben entstehen nur ueber Graph::input"),
            Self::DTypeNotAllowed { op, dtype } => write!(f, "{op} ist auf {dtype} nicht erlaubt"),
            Self::DTypeMismatch { a, b } => write!(f, "Datentypen {a} und {b} passen nicht"),
            Self::ShapeMismatch { a, b } => write!(f, "Shapes {a} und {b} passen nicht"),
            Self::RankMismatch { expected, got } => write!(f, "Rang {got} statt {expected}"),
            Self::RankTooSmall { min, got } => write!(f, "Rang {got}, mindestens {min} noetig"),
            Self::RankTooLarge(r) => write!(f, "Rang {r} ist groesser als 255"),
            Self::AxisOutOfRange { axis, rank } => write!(f, "Achse {axis} bei Rang {rank}"),
            Self::AxesNotAscending(a) => write!(f, "Achsen {a:?} nicht streng aufsteigend"),
            Self::NoAxes => write!(f, "Reduktion ohne Achsen"),
            Self::MaxOverEmptyAxis { axis } => write!(f, "max ueber leere Achse {axis}"),
            Self::ReshapeChangesCount { from, to } => {
                write!(f, "reshape {from} -> {to} aendert die Elementzahl")
            }
            Self::NotAPermutation(p) => write!(f, "{p:?} ist keine Permutation der Achsen"),
            Self::ExpandNonUnit { axis, from, to } => {
                write!(f, "expand aendert Achse {axis} von {from} auf {to}")
            }
            Self::PadValueDType { value, x } => write!(f, "Fuellwert {value} fuer Tensor {x}"),
            Self::SliceOutOfRange { axis } => write!(f, "slice verlaesst Achse {axis}"),
            Self::ZeroStep(what) => write!(f, "{what} darf nicht 0 sein"),
            Self::WindowTooLarge { axis, needs, has } => {
                write!(
                    f,
                    "Fenster braucht {needs} Elemente, Achse {axis} hat {has}"
                )
            }
            Self::Channels(m) => write!(f, "conv2d: {m}"),
            Self::ShapeTooLarge(s) => write!(f, "Elementzahl von {s} passt nicht in i64"),
        }
    }
}

impl std::error::Error for IrError {}

#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Node {
    pub op: Op,
    pub ty: Ty,
}

/// SSA-Arena. `add` und `input` erhalten alle Invarianten; `from_raw_parts` nicht, dafuer gibt es
/// `verify`. Operanden haben kleinere IDs, damit ist der Graph azyklisch und topologisch sortiert.
#[derive(Clone, Default, Debug)]
pub struct Graph {
    nodes: Vec<Node>,
    outputs: Vec<NodeId>,
    interned: HashMap<Node, NodeId>,
}

impl std::hash::Hash for Node {
    fn hash<H: std::hash::Hasher>(&self, h: &mut H) {
        self.op.hash(h);
        self.ty.hash(h);
    }
}

/// Zwei Graphen sind gleich, wenn Knotenfolge und Ausgaben gleich sind.
impl PartialEq for Graph {
    fn eq(&self, o: &Self) -> bool {
        self.nodes == o.nodes && self.outputs == o.outputs
    }
}

impl Graph {
    pub fn new() -> Self {
        Self::default()
    }

    /// Ungeprueft; Aufrufer muss `verify` benutzen, bevor der Graph weiterverwendet wird.
    pub fn from_raw_parts(nodes: Vec<Node>, outputs: Vec<NodeId>) -> Self {
        let mut interned = HashMap::new();
        for (i, n) in nodes.iter().enumerate() {
            interned.entry(n.clone()).or_insert(NodeId(i as u32));
        }
        Self {
            nodes,
            outputs,
            interned,
        }
    }

    pub fn nodes(&self) -> &[Node] {
        &self.nodes
    }

    pub fn ids(&self) -> impl Iterator<Item = NodeId> + use<> {
        (0..self.nodes.len() as u32).map(NodeId)
    }

    pub fn node(&self, id: NodeId) -> &Node {
        &self.nodes[id.index()]
    }

    pub fn ty(&self, id: NodeId) -> &Ty {
        &self.node(id).ty
    }

    pub fn dims(&self, id: NodeId) -> &[u64] {
        self.ty(id).shape.dims()
    }

    pub fn outputs(&self) -> &[NodeId] {
        &self.outputs
    }

    pub fn set_outputs(&mut self, outputs: Vec<NodeId>) -> Result<(), IrError> {
        if let Some(&bad) = outputs.iter().find(|o| o.index() >= self.nodes.len()) {
            return Err(IrError::UnknownOperand(bad));
        }
        self.outputs = outputs;
        Ok(())
    }

    /// Typen der Eingaben in Nummernreihenfolge.
    pub fn input_types(&self) -> Vec<&Ty> {
        let mut v: Vec<_> = self
            .nodes
            .iter()
            .filter_map(|n| match n.op {
                Op::Input(i) => Some((i, &n.ty)),
                _ => None,
            })
            .collect();
        v.sort_by_key(|(i, _)| *i);
        v.into_iter().map(|(_, t)| t).collect()
    }

    /// Haengt die naechste Eingabe an.
    pub fn input(&mut self, ty: Ty) -> Result<NodeId, IrError> {
        check_shape(&ty.shape)?;
        let i = self.input_types().len() as u32;
        Ok(self.intern(Node {
            op: Op::Input(i),
            ty,
        }))
    }

    pub fn add(&mut self, op: Op) -> Result<NodeId, IrError> {
        let ty = self.infer(&op)?;
        Ok(self.intern(Node { op, ty }))
    }

    fn intern(&mut self, n: Node) -> NodeId {
        if let Some(&id) = self.interned.get(&n) {
            return id;
        }
        let id = NodeId(self.nodes.len() as u32);
        self.interned.insert(n.clone(), id);
        self.nodes.push(n);
        id
    }

    /// Ergebnistyp von `op` in diesem Graphen; `Input` traegt seinen Typ selbst.
    pub fn infer(&self, op: &Op) -> Result<Ty, IrError> {
        for o in op.operands() {
            if o.index() >= self.nodes.len() {
                return Err(IrError::UnknownOperand(o));
            }
        }
        let ty = self.infer_known(op)?;
        check_shape(&ty.shape)?;
        Ok(ty)
    }

    fn infer_known(&self, op: &Op) -> Result<Ty, IrError> {
        let same = |a: NodeId, b: NodeId| -> Result<&Ty, IrError> {
            let (a, b) = (self.ty(a), self.ty(b));
            same_dtype(a.dtype, b.dtype)?;
            same_shape(&a.shape, &b.shape)?;
            Ok(a)
        };
        Ok(match op {
            Op::Input(_) => return Err(IrError::InputNeedsType),
            Op::Const(s) => Ty::new(s.dtype(), []),
            Op::Unary(u, x) => {
                let t = self.ty(*x);
                check_unary(*u, t.dtype)?;
                t.clone()
            }
            Op::Binary(b, x, y) => {
                let t = same(*x, *y)?;
                check_binary(*b, t.dtype)?;
                t.clone()
            }
            Op::Compare(c, x, y) => {
                let t = same(*x, *y)?;
                check_compare(*c, t.dtype)?;
                Ty {
                    dtype: DType::Bool,
                    shape: t.shape.clone(),
                }
            }
            Op::Select { cond, t, f } => {
                let c = self.ty(*cond);
                allow(c.dtype == DType::Bool, "select (Bedingung)", c.dtype)?;
                let r = same(*t, *f)?;
                same_shape(&c.shape, &r.shape)?;
                r.clone()
            }
            Op::Cast(d, x) => Ty {
                dtype: *d,
                shape: self.ty(*x).shape.clone(),
            },
            Op::Reduce { op, axes, x } => {
                let t = self.ty(*x);
                check_reduce(*op, t.dtype)?;
                infer_reduce(*op, axes, t)?
            }
            Op::View(v, x) => infer_view(v, self.ty(*x))?,
            Op::Gather { data, axis, index } => {
                let (d, i) = (self.ty(*data), self.ty(*index));
                allow(i.dtype.is_int(), "gather (Index)", i.dtype)?;
                let a = check_axis(*axis, d.shape.rank())?;
                let (pre, post) = d.shape.dims().split_at(a);
                Ty::new(d.dtype, [pre, i.shape.dims(), &post[1..]].concat())
            }
            Op::Composite(Composite::MatMul { a, b }) => {
                let (a, b) = (self.ty(*a), self.ty(*b));
                same_dtype(a.dtype, b.dtype)?;
                allow(a.dtype.is_float(), "matmul", a.dtype)?;
                infer_matmul(a, b)?
            }
            Op::Composite(Composite::Conv2d {
                x,
                w,
                stride,
                dilation,
                groups,
            }) => {
                let (x, w) = (self.ty(*x), self.ty(*w));
                same_dtype(x.dtype, w.dtype)?;
                allow(x.dtype.is_float(), "conv2d", x.dtype)?;
                infer_conv2d(x, w, *stride, *dilation, *groups)?
            }
        })
    }
}

pub(crate) fn check_shape(s: &Shape) -> Result<(), IrError> {
    if s.rank() > usize::from(u8::MAX) {
        return Err(IrError::RankTooLarge(s.rank()));
    }
    s.checked_numel()
        .map(|_| ())
        .ok_or_else(|| IrError::ShapeTooLarge(s.clone()))
}

// Datentypregeln der Skalaroperationen; Graph- und Schleifen-IR benutzen dieselben.

pub(crate) fn check_unary(u: UnaryOp, d: DType) -> Result<(), IrError> {
    let ok = match u {
        UnaryOp::Not => d == DType::Bool,
        UnaryOp::Neg | UnaryOp::Abs => d != DType::Bool,
        _ => d.is_float(),
    };
    allow(ok, u.name(), d)
}

pub(crate) fn check_binary(b: BinaryOp, d: DType) -> Result<(), IrError> {
    let ok = match b {
        BinaryOp::And | BinaryOp::Or => d == DType::Bool,
        BinaryOp::Add | BinaryOp::Sub | BinaryOp::Mul | BinaryOp::Max => d != DType::Bool,
        BinaryOp::Div | BinaryOp::Rem | BinaryOp::Pow => d.is_float(),
    };
    allow(ok, b.name(), d)
}

pub(crate) fn check_compare(c: CmpOp, d: DType) -> Result<(), IrError> {
    let ok = matches!(c, CmpOp::Eq | CmpOp::Ne) || d != DType::Bool;
    allow(ok, c.name(), d)
}

pub(crate) fn check_reduce(op: ReduceOp, d: DType) -> Result<(), IrError> {
    allow(d != DType::Bool, op.name(), d)
}

fn allow(ok: bool, op: &'static str, dtype: DType) -> Result<(), IrError> {
    ok.then_some(())
        .ok_or(IrError::DTypeNotAllowed { op, dtype })
}

fn same_dtype(a: DType, b: DType) -> Result<(), IrError> {
    (a == b)
        .then_some(())
        .ok_or(IrError::DTypeMismatch { a, b })
}

fn same_shape(a: &Shape, b: &Shape) -> Result<(), IrError> {
    (a == b)
        .then_some(())
        .ok_or_else(|| IrError::ShapeMismatch {
            a: a.clone(),
            b: b.clone(),
        })
}

fn check_axis(axis: u8, rank: usize) -> Result<usize, IrError> {
    let a = usize::from(axis);
    (a < rank)
        .then_some(a)
        .ok_or(IrError::AxisOutOfRange { axis, rank })
}

fn check_rank(expected: usize, got: usize) -> Result<(), IrError> {
    (expected == got)
        .then_some(())
        .ok_or(IrError::RankMismatch { expected, got })
}

fn infer_reduce(op: ReduceOp, axes: &[u8], t: &Ty) -> Result<Ty, IrError> {
    if axes.is_empty() {
        return Err(IrError::NoAxes);
    }
    if !axes.is_sorted_by(|a, b| a < b) {
        return Err(IrError::AxesNotAscending(axes.into()));
    }
    let mut dims = t.shape.dims().to_vec();
    for &axis in axes.iter().rev() {
        let a = check_axis(axis, t.shape.rank())?;
        if op == ReduceOp::Max && dims[a] == 0 {
            return Err(IrError::MaxOverEmptyAxis { axis });
        }
        dims.remove(a);
    }
    Ok(Ty::new(t.dtype, dims))
}

/// Anzahl der Fensterpositionen auf einer Achse mit `n` Elementen.
fn window_count(axis: usize, n: u64, size: u64, stride: u64, dil: u64) -> Result<u64, IrError> {
    for (v, what) in [(size, "size"), (stride, "stride"), (dil, "dilation")] {
        if v == 0 {
            return Err(IrError::ZeroStep(what));
        }
    }
    let needs = (size - 1).saturating_mul(dil).saturating_add(1);
    if needs > n {
        return Err(IrError::WindowTooLarge {
            axis,
            needs,
            has: n,
        });
    }
    Ok((n - needs) / stride + 1)
}

fn infer_view(v: &ViewOp, t: &Ty) -> Result<Ty, IrError> {
    let d = t.shape.dims();
    let dims: Vec<u64> = match v {
        ViewOp::Reshape(s) => {
            check_shape(s)?;
            if s.numel() != t.shape.numel() {
                return Err(IrError::ReshapeChangesCount {
                    from: t.shape.clone(),
                    to: s.clone(),
                });
            }
            s.dims().to_vec()
        }
        ViewOp::Permute(p) => {
            let mut sorted = p.to_vec();
            sorted.sort_unstable();
            if sorted.len() != d.len() || sorted.iter().enumerate().any(|(i, &a)| i != a.into()) {
                return Err(IrError::NotAPermutation(p.clone()));
            }
            p.iter().map(|&a| d[usize::from(a)]).collect()
        }
        ViewOp::Expand(s) => {
            check_rank(d.len(), s.rank())?;
            for (axis, (&from, &to)) in d.iter().zip(s.dims()).enumerate() {
                if from != to && from != 1 {
                    return Err(IrError::ExpandNonUnit { axis, from, to });
                }
            }
            s.dims().to_vec()
        }
        ViewOp::Pad { lo, hi, value } => {
            check_rank(d.len(), lo.len())?;
            check_rank(d.len(), hi.len())?;
            if value.dtype() != t.dtype {
                return Err(IrError::PadValueDType {
                    value: value.dtype(),
                    x: t.dtype,
                });
            }
            (0..d.len())
                .map(|i| lo[i].checked_add(d[i])?.checked_add(hi[i]))
                .collect::<Option<_>>()
                .ok_or_else(|| IrError::ShapeTooLarge(t.shape.clone()))?
        }
        ViewOp::Slice { start, len, step } => {
            for l in [start.len(), len.len(), step.len()] {
                check_rank(d.len(), l)?;
            }
            for axis in 0..d.len() {
                if step[axis] == 0 {
                    return Err(IrError::ZeroStep("step"));
                }
                // Ein leerer Ausschnitt darf direkt hinter dem Ende beginnen.
                let end = match len[axis] {
                    0 => Some(start[axis]),
                    l => (l - 1)
                        .checked_mul(step[axis])
                        .and_then(|x| x.checked_add(start[axis]))
                        .and_then(|x| x.checked_add(1)),
                };
                if end.is_none_or(|e| e > d[axis]) {
                    return Err(IrError::SliceOutOfRange { axis });
                }
            }
            len.to_vec()
        }
        ViewOp::Window {
            axis,
            size,
            stride,
            dilation,
        } => {
            let a = check_axis(*axis, d.len())?;
            let o = window_count(a, d[a], *size, *stride, *dilation)?;
            [&d[..a], &[o, *size], &d[a + 1..]].concat()
        }
    };
    Ok(Ty::new(t.dtype, dims))
}

fn infer_matmul(a: &Ty, b: &Ty) -> Result<Ty, IrError> {
    let (da, db) = (a.shape.dims(), b.shape.dims());
    for d in [da, db] {
        if d.len() < 2 {
            return Err(IrError::RankTooSmall {
                min: 2,
                got: d.len(),
            });
        }
    }
    check_rank(da.len(), db.len())?;
    let r = da.len();
    if da[..r - 2] != db[..r - 2] || da[r - 1] != db[r - 2] {
        return Err(IrError::ShapeMismatch {
            a: a.shape.clone(),
            b: b.shape.clone(),
        });
    }
    Ok(Ty::new(a.dtype, [&da[..r - 1], &[db[r - 1]]].concat()))
}

fn infer_conv2d(
    x: &Ty,
    w: &Ty,
    stride: [u64; 2],
    dilation: [u64; 2],
    groups: u64,
) -> Result<Ty, IrError> {
    let (dx, dw) = (x.shape.dims(), w.shape.dims());
    check_rank(4, dx.len())?;
    check_rank(4, dw.len())?;
    if groups == 0 {
        return Err(IrError::ZeroStep("groups"));
    }
    if dw[1].checked_mul(groups) != Some(dx[1]) {
        return Err(IrError::Channels("Eingabekanaele != groups * I"));
    }
    if !dw[0].is_multiple_of(groups) {
        return Err(IrError::Channels(
            "Ausgabekanaele nicht durch groups teilbar",
        ));
    }
    let h = window_count(2, dx[2], dw[2], stride[0], dilation[0])?;
    let v = window_count(3, dx[3], dw[3], stride[1], dilation[1])?;
    Ok(Ty::new(x.dtype, [dx[0], dw[0], h, v]))
}
