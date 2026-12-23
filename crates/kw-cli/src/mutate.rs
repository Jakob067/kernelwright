//! Absichtlich falsche Interpreter-Semantik. Beweist, dass der Differenztest Fehler dieser Art
//! ueberhaupt sieht: jeder Mutant muss gefunden werden.

use kw_interp::{InterpError, Tensor, eval};
use kw_ir::{
    BinaryOp, CmpOp, DType, Graph, IrError, NodeId, Op, ReduceOp, Scalar, Shape, UnaryOp, ViewOp,
};

type Rewrite = fn(&mut Graph, &Op) -> Result<Option<NodeId>, IrError>;

pub struct Mutant {
    pub name: &'static str,
    rewrite: Rewrite,
}

impl Mutant {
    /// Knotenwerte von `g`, gerechnet mit der falschen Semantik.
    pub fn eval(&self, g: &Graph, inputs: &[Tensor]) -> Result<Vec<Tensor>, InterpError> {
        let (wrong, map) = self.apply(g)?;
        let values = eval(&wrong, inputs)?;
        Ok(map.iter().map(|id| values[id.index()].clone()).collect())
    }

    /// Baut `g` neu und ersetzt dabei die betroffenen Operationen. Typen bleiben gleich.
    fn apply(&self, g: &Graph) -> Result<(Graph, Vec<NodeId>), IrError> {
        let mut out = Graph::new();
        let mut map: Vec<NodeId> = Vec::new();
        for n in g.nodes() {
            let op = n.op.map_operands(|o| map[o.index()]);
            let id = match op {
                Op::Input(_) => out.input(n.ty.clone())?,
                op => match (self.rewrite)(&mut out, &op)? {
                    Some(id) => id,
                    None => out.add(op)?,
                },
            };
            map.push(id);
        }
        out.set_outputs(g.outputs().iter().map(|o| map[o.index()]).collect())?;
        Ok((out, map))
    }
}

/// Skalare Konstante in der Shape von `like`.
fn splat(g: &mut Graph, x: f64, like: NodeId) -> Result<NodeId, IrError> {
    let ty = g.ty(like).clone();
    let c = Scalar::from_f64(ty.dtype, x).unwrap_or(Scalar::Bool(false));
    let c = g.add(Op::Const(c))?;
    let ones = Shape::new(vec![1; ty.shape.rank()]);
    let c = g.add(Op::View(ViewOp::Reshape(ones), c))?;
    g.add(Op::View(ViewOp::Expand(ty.shape), c))
}

fn is_float(g: &Graph, x: NodeId) -> bool {
    g.ty(x).dtype.is_float()
}

macro_rules! mutants {
    ($($name:literal: |$g:ident| $pat:pat $(if $guard:expr)? => $body:expr),* $(,)?) => {
        pub const MUTANTS: &[Mutant] = &[$(Mutant {
            name: $name,
            rewrite: |$g, op| match op.clone() {
                $pat $(if $guard)? => Ok(Some($body)),
                _ => Ok(None),
            },
        }),*];
    };
}

mutants! {
    "max verliert NaN des ersten Operanden": |g| Op::Binary(BinaryOp::Max, a, b) if is_float(g, a) => {
        let cond = g.add(Op::Compare(CmpOp::Lt, b, a))?;
        g.add(Op::Select { cond, t: a, f: b })?
    },
    "add um 4 ULP daneben (f32)": |g| Op::Binary(BinaryOp::Add, a, b) if g.ty(a).dtype == DType::F32 => {
        let s = g.add(Op::Binary(BinaryOp::Add, a, b))?;
        let k = splat(g, 1.0 + 4.0 * f64::from(f32::EPSILON), s)?;
        g.add(Op::Binary(BinaryOp::Mul, s, k))?
    },
    "exp nur in f16-Genauigkeit": |g| Op::Unary(UnaryOp::Exp, x) if g.ty(x).dtype == DType::F32 => {
        let y = g.add(Op::Unary(UnaryOp::Exp, x))?;
        let y = g.add(Op::Cast(DType::F16, y))?;
        g.add(Op::Cast(DType::F32, y))?
    },
    "neg als 0 - x (Vorzeichen der Null)": |g| Op::Unary(UnaryOp::Neg, x) if is_float(g, x) => {
        let z = splat(g, 0.0, x)?;
        g.add(Op::Binary(BinaryOp::Sub, z, x))?
    },
    "le als lt": |g| Op::Compare(CmpOp::Le, a, b) => g.add(Op::Compare(CmpOp::Lt, a, b))?,
    "rem mit Vorzeichen des Divisors": |g| Op::Binary(BinaryOp::Rem, a, b) => {
        let r = g.add(Op::Binary(BinaryOp::Rem, a, b))?;
        let s = g.add(Op::Binary(BinaryOp::Add, r, b))?;
        g.add(Op::Binary(BinaryOp::Rem, s, b))?
    },
    "float -> int rundet ab statt abzuschneiden": |g| Op::Cast(d, x) if d.is_int() && is_float(g, x) => {
        let f = g.add(Op::Unary(UnaryOp::Floor, x))?;
        g.add(Op::Cast(d, f))?
    },
    "bf16-Cast ueber f16": |g| Op::Cast(DType::BF16, x) if g.ty(x).dtype == DType::F32 => {
        let y = g.add(Op::Cast(DType::F16, x))?;
        g.add(Op::Cast(DType::BF16, y))?
    },
    "sum laesst das letzte Element weg": |g| Op::Reduce { op: ReduceOp::Sum, axes, x }
        if g.dims(x)[usize::from(axes[0])] > 1 => {
        let mut len: Box<[u64]> = g.dims(x).into();
        len[usize::from(axes[0])] -= 1;
        let (start, step) = (vec![0; len.len()].into(), vec![1; len.len()].into());
        let x = g.add(Op::View(ViewOp::Slice { start, len, step }, x))?;
        g.add(Op::Reduce { op: ReduceOp::Sum, axes, x })?
    },
    "permute invertiert": |g| Op::View(ViewOp::Permute(p), x) if {
        let d = g.dims(x);
        let mut inv = vec![0u8; p.len()];
        p.iter().enumerate().for_each(|(i, &a)| inv[usize::from(a)] = i as u8);
        p.iter().zip(&inv).all(|(&a, &b)| d[usize::from(a)] == d[usize::from(b)])
    } => {
        let mut inv = vec![0u8; p.len()];
        p.iter().enumerate().for_each(|(i, &a)| inv[usize::from(a)] = i as u8);
        g.add(Op::View(ViewOp::Permute(inv.into()), x))?
    },
    "pad vertauscht lo und hi": |g| Op::View(ViewOp::Pad { lo, hi, value }, x) =>
        g.add(Op::View(ViewOp::Pad { lo: hi, hi: lo, value }, x))?,
    "slice beginnt eins zu frueh": |g| Op::View(ViewOp::Slice { start, len, step }, x) => {
        let start = start.iter().map(|s| s.saturating_sub(1)).collect();
        g.add(Op::View(ViewOp::Slice { start, len, step }, x))?
    },
    "window ignoriert dilation": |g| Op::View(ViewOp::Window { axis, size, stride, dilation }, x)
        if dilation > 1 => {
        let w = ViewOp::Window { axis, size, stride, dilation: 1 };
        let y = g.add(Op::View(w, x))?;
        // Ohne dilation passen mehr Fenster; ueberzaehlige abschneiden.
        let want = ViewOp::Window { axis, size, stride, dilation };
        let len: Box<[u64]> = g.infer(&Op::View(want, x))?.shape.dims().into();
        let (start, step) = (vec![0; len.len()].into(), vec![1; len.len()].into());
        g.add(Op::View(ViewOp::Slice { start, len, step }, y))?
    },
    "i32-Summe ueber f32": |g| Op::Reduce { op: ReduceOp::Sum, axes, x } if g.ty(x).dtype == DType::I32 => {
        let x = g.add(Op::Cast(DType::F32, x))?;
        let y = g.add(Op::Reduce { op: ReduceOp::Sum, axes, x })?;
        g.add(Op::Cast(DType::I32, y))?
    },
}
