use crate::dot::Dot;
use crate::index::{gather_sources, reduce_groups, view_sources};
use crate::loops::MemoryError;
use crate::tensor::{Tensor, TensorError};
use kw_ir::loops::{Acc, ProgramError};
use kw_ir::{
    BinaryOp, CmpOp, Composite, DType, FloatFormat, Graph, IrError, NodeId, Op, ReduceOp, Scalar,
    Ty, UnaryOp, VerifyError, ViewOp, int_to_f64_odd, verify,
};
use std::fmt;

#[derive(Clone, PartialEq, Eq, Debug)]
pub enum InterpError {
    Invalid(VerifyError),
    Ir(IrError),
    Tensor(TensorError),
    InputCount {
        expected: usize,
        got: usize,
    },
    InputType {
        input: usize,
        expected: Ty,
        got: Ty,
    },
    IndexOutOfRange {
        index: i64,
        bound: u64,
    },
    /// Schleifen-IR: Verletzung, die der Verifier haette ablehnen muessen.
    Program(ProgramError),
    Memory(MemoryError),
    /// Operation auf einem Datentyp, den der Verifier haette ablehnen muessen.
    DType {
        op: &'static str,
        dtype: DType,
    },
}

impl fmt::Display for InterpError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid(e) => write!(f, "ungueltiger Graph: {e}"),
            Self::Ir(e) => write!(f, "Zerlegung: {e}"),
            Self::Tensor(e) => write!(f, "{e}"),
            Self::InputCount { expected, got } => write!(f, "{got} statt {expected} Eingaben"),
            Self::InputType {
                input,
                expected,
                got,
            } => write!(f, "Eingabe {input}: {got} statt {expected}"),
            Self::IndexOutOfRange { index, bound } => {
                write!(f, "Index {index} nicht in 0..{bound}")
            }
            Self::Program(e) => write!(f, "ungueltiges Programm: {e}"),
            Self::Memory(e) => write!(f, "{e}"),
            Self::DType { op, dtype } => write!(f, "{op} auf {dtype}"),
        }
    }
}

impl std::error::Error for InterpError {}

impl From<TensorError> for InterpError {
    fn from(e: TensorError) -> Self {
        Self::Tensor(e)
    }
}
impl From<IrError> for InterpError {
    fn from(e: IrError) -> Self {
        Self::Ir(e)
    }
}
impl From<ProgramError> for InterpError {
    fn from(e: ProgramError) -> Self {
        Self::Program(e)
    }
}
impl From<VerifyError> for InterpError {
    fn from(e: VerifyError) -> Self {
        Self::Invalid(e)
    }
}

pub(crate) type Res<T> = Result<T, InterpError>;

/// Werte aller Knoten in Arena-Reihenfolge.
pub fn eval(g: &Graph, inputs: &[Tensor]) -> Res<Vec<Tensor>> {
    verify(g)?;
    let types = g.input_types();
    if types.len() != inputs.len() {
        return Err(InterpError::InputCount {
            expected: types.len(),
            got: inputs.len(),
        });
    }
    for (input, (want, have)) in types.into_iter().zip(inputs).enumerate() {
        if want != have.ty() {
            return Err(InterpError::InputType {
                input,
                expected: want.clone(),
                got: have.ty().clone(),
            });
        }
    }
    let mut values: Vec<Tensor> = Vec::with_capacity(g.nodes().len());
    for n in g.nodes() {
        let data = eval_op(&n.op, &n.ty, &values, inputs)?;
        values.push(Tensor::new(n.ty.clone(), data)?);
    }
    Ok(values)
}

pub fn eval_outputs(g: &Graph, inputs: &[Tensor]) -> Res<Vec<Tensor>> {
    let values = eval(g, inputs)?;
    Ok(g.outputs()
        .iter()
        .map(|o| values[o.index()].clone())
        .collect())
}

fn eval_op(op: &Op, ty: &Ty, values: &[Tensor], inputs: &[Tensor]) -> Res<Vec<Scalar>> {
    let val = |id: NodeId| values[id.index()].data();
    let dims = |id: NodeId| values[id.index()].dims();
    match op {
        Op::Input(i) => Ok(inputs[*i as usize].data().to_vec()),
        Op::Const(s) => Ok(vec![*s]),
        Op::Unary(o, x) => val(*x).iter().map(|&a| unary(*o, a)).collect(),
        Op::Binary(o, x, y) => val(*x)
            .iter()
            .zip(val(*y))
            .map(|(&a, &b)| binary(*o, a, b))
            .collect(),
        Op::Compare(o, x, y) => val(*x)
            .iter()
            .zip(val(*y))
            .map(|(&a, &b)| compare(*o, a, b).map(Scalar::Bool))
            .collect(),
        Op::Select { cond, t, f } => Ok(val(*cond)
            .iter()
            .zip(val(*t).iter().zip(val(*f)))
            .map(|(&c, (&t, &f))| if c == Scalar::Bool(true) { t } else { f })
            .collect()),
        Op::Cast(d, x) => val(*x).iter().map(|&a| cast(*d, a)).collect(),
        Op::Reduce { op, axes, x } => {
            let v = val(*x);
            reduce_groups(axes, dims(*x), ty.shape.dims())
                .into_iter()
                .map(|g| reduce(*op, ty.dtype, g.into_iter().map(|i| v[i])))
                .collect()
        }
        Op::View(o, x) => {
            let v = val(*x);
            let fill = match o {
                ViewOp::Pad { value, .. } => Some(*value),
                _ => None,
            };
            Ok(view_sources(o, dims(*x), ty.shape.dims())
                .into_iter()
                .filter_map(|s| s.map(|i| v[i]).or(fill))
                .collect())
        }
        Op::Gather { data, axis, index } => {
            let a = usize::from(*axis);
            let bound = dims(*data)[a];
            gather_sources(a, dims(*data), dims(*index), ty.shape.dims())
                .into_iter()
                .map(|(which, source)| {
                    let k = val(*index)[which];
                    let index = k.as_int().ok_or(InterpError::DType {
                        op: "gather (Index)",
                        dtype: k.dtype(),
                    })?;
                    match u64::try_from(index) {
                        Ok(k) if k < bound => Ok(val(*data)[source(k)]),
                        _ => Err(InterpError::IndexOutOfRange { index, bound }),
                    }
                })
                .collect()
        }
        Op::Composite(c) => {
            let (dot, [a, b]) = factors(op, c, values)?;
            let sum = if dot.widen { DType::F32 } else { ty.dtype };
            dot.each(|_, pairs| {
                let mut failed = None;
                let products = pairs.map_while(|(i, j)| {
                    let v = binary(BinaryOp::Mul, a[i], b[j]);
                    v.map_err(|e| failed = Some(e)).ok()
                });
                let v = reduce(ReduceOp::Sum, sum, products)?;
                failed.map_or_else(|| cast(ty.dtype, v), Err)
            })
        }
    }
}

/// Zerlegung eines Composite und seine beiden Faktoren in dem Datentyp, in dem multipliziert wird.
pub(crate) fn factors(op: &Op, c: &Composite, values: &[Tensor]) -> Res<(Dot, [Vec<Scalar>; 2])> {
    let args: Vec<Tensor> = op
        .operands()
        .iter()
        .map(|o| values[o.index()].clone())
        .collect();
    let dot = Dot::new(c, [args[0].ty(), args[1].ty()])?;
    let wide = |t: &Tensor| -> Res<Vec<Scalar>> {
        let data = t.data().iter();
        data.map(|&s| {
            if dot.widen {
                cast(DType::F32, s)
            } else {
                Ok(s)
            }
        })
        .collect()
    };
    let out = eval_outputs(&dot.factors, &args)?;
    let both = [wide(&out[0])?, wide(&out[1])?];
    Ok((dot, both))
}

/// Rechnet eine Gleitkommafunktion in f64 und rundet einmal. Fuer +, -, *, / und sqrt ist das
/// korrekt gerundet: f64 hat mehr als 2p+2 Mantissenbits fuer jedes unterstuetzte Format.
fn float(op: &'static str, dtype: DType, x: f64) -> Res<Scalar> {
    Scalar::from_f64(dtype, x).ok_or(InterpError::DType { op, dtype })
}

/// f64-Definition der reinen Gleitkommaoperationen; auch `bounds` wertet sie an Intervallenden aus.
pub(crate) fn unary_f64(o: UnaryOp, x: f64) -> f64 {
    match o {
        UnaryOp::Neg => -x,
        UnaryOp::Abs => x.abs(),
        UnaryOp::Exp => x.exp(),
        UnaryOp::Log => x.ln(),
        UnaryOp::Sin => x.sin(),
        UnaryOp::Cos => x.cos(),
        UnaryOp::Tanh => x.tanh(),
        UnaryOp::Sqrt => x.sqrt(),
        UnaryOp::Recip => 1.0 / x,
        UnaryOp::Floor => x.floor(),
        UnaryOp::Not => f64::NAN,
    }
}

pub(crate) fn binary_f64(o: BinaryOp, a: f64, b: f64) -> f64 {
    match o {
        BinaryOp::Add => a + b,
        BinaryOp::Sub => a - b,
        BinaryOp::Mul => a * b,
        BinaryOp::Div => a / b,
        BinaryOp::Rem => a % b,
        BinaryOp::Pow => a.powf(b),
        #[allow(clippy::eq_op)] // D7: NaN propagiert, bei Gleichheit gewinnt a
        BinaryOp::Max => {
            if a >= b || a != a {
                a
            } else {
                b
            }
        }
        BinaryOp::And | BinaryOp::Or => f64::NAN,
    }
}

pub(crate) fn unary(o: UnaryOp, a: Scalar) -> Res<Scalar> {
    match (o, a) {
        (UnaryOp::Not, Scalar::Bool(x)) => Ok(Scalar::Bool(!x)),
        (UnaryOp::Neg, Scalar::I32(x)) => Ok(Scalar::I32(x.wrapping_neg())),
        (UnaryOp::Neg, Scalar::I64(x)) => Ok(Scalar::I64(x.wrapping_neg())),
        (UnaryOp::Abs, Scalar::I32(x)) => Ok(Scalar::I32(x.wrapping_abs())),
        (UnaryOp::Abs, Scalar::I64(x)) => Ok(Scalar::I64(x.wrapping_abs())),
        _ => match a.as_float() {
            Some(x) if o != UnaryOp::Not => float(o.name(), a.dtype(), unary_f64(o, x)),
            _ => Err(InterpError::DType {
                op: o.name(),
                dtype: a.dtype(),
            }),
        },
    }
}

pub(crate) fn binary(o: BinaryOp, a: Scalar, b: Scalar) -> Res<Scalar> {
    macro_rules! int {
        ($x:expr, $y:expr, $v:path) => {
            match o {
                BinaryOp::Add => Some($v($x.wrapping_add($y))),
                BinaryOp::Sub => Some($v($x.wrapping_sub($y))),
                BinaryOp::Mul => Some($v($x.wrapping_mul($y))),
                BinaryOp::Max => Some($v($x.max($y))),
                _ => None,
            }
        };
    }
    let r = match (a, b) {
        (Scalar::Bool(x), Scalar::Bool(y)) => match o {
            BinaryOp::And => Some(Scalar::Bool(x && y)),
            BinaryOp::Or => Some(Scalar::Bool(x || y)),
            _ => None,
        },
        (Scalar::I32(x), Scalar::I32(y)) => int!(x, y, Scalar::I32),
        (Scalar::I64(x), Scalar::I64(y)) => int!(x, y, Scalar::I64),
        _ => match (a.as_float(), b.as_float()) {
            (Some(x), Some(y)) if !matches!(o, BinaryOp::And | BinaryOp::Or) => {
                Some(float(o.name(), a.dtype(), binary_f64(o, x, y))?)
            }
            _ => None,
        },
    };
    r.ok_or(InterpError::DType {
        op: o.name(),
        dtype: a.dtype(),
    })
}

pub(crate) fn compare(o: CmpOp, a: Scalar, b: Scalar) -> Res<bool> {
    fn on<T: PartialOrd>(o: CmpOp, a: T, b: T) -> bool {
        match o {
            CmpOp::Eq => a == b,
            CmpOp::Ne => a != b,
            CmpOp::Lt => a < b,
            CmpOp::Le => a <= b,
        }
    }
    if let (Some(x), Some(y)) = (a.as_float(), b.as_float()) {
        return Ok(on(o, x, y));
    }
    if let (Some(x), Some(y)) = (a.as_int(), b.as_int()) {
        return Ok(on(o, x, y));
    }
    match (a, b) {
        (Scalar::Bool(x), Scalar::Bool(y)) => Ok(on(o, x, y)),
        _ => Err(InterpError::DType {
            op: o.name(),
            dtype: a.dtype(),
        }),
    }
}

/// Float -> Integer schneidet ab; ausserhalb des Zielbereichs und fuer NaN ist das Ergebnis nicht
/// spezifiziert (hier: saettigend, NaN -> 0). `bounds` meldet solche Elemente als unentscheidbar.
pub(crate) fn cast(d: DType, a: Scalar) -> Res<Scalar> {
    enum Num {
        Int(i64),
        Float(f64),
    }
    let x = match a {
        Scalar::Bool(x) => Num::Int(x.into()),
        Scalar::I32(x) => Num::Int(x.into()),
        Scalar::I64(x) => Num::Int(x),
        Scalar::F16(b) => Num::Float(FloatFormat::F16.widen(b.into())),
        Scalar::BF16(b) => Num::Float(FloatFormat::BF16.widen(b.into())),
        Scalar::F32(b) => Num::Float(f32::from_bits(b).into()),
    };
    match (d, x) {
        (DType::Bool, Num::Int(x)) => Ok(Scalar::Bool(x != 0)),
        (DType::Bool, Num::Float(x)) => Ok(Scalar::Bool(x != 0.0)),
        (DType::I32, Num::Int(x)) => Ok(Scalar::I32(x as i32)),
        (DType::I32, Num::Float(x)) => Ok(Scalar::I32(x as i32)),
        (DType::I64, Num::Int(x)) => Ok(Scalar::I64(x)),
        (DType::I64, Num::Float(x)) => Ok(Scalar::I64(x as i64)),
        (DType::F16 | DType::BF16 | DType::F32, Num::Int(x)) => float("cast", d, int_to_f64_odd(x)),
        (DType::F16 | DType::BF16 | DType::F32, Num::Float(x)) => float("cast", d, x),
    }
}

pub(crate) fn reduce(op: ReduceOp, d: DType, xs: impl Iterator<Item = Scalar>) -> Res<Scalar> {
    if d.is_float() && op == ReduceOp::Sum {
        // Summe in f64, einmal gerundet. Start bei +0.0: sum([]) = sum([-0.0]) = +0.0.
        return float(
            op.name(),
            d,
            xs.filter_map(Scalar::as_float).fold(0.0, |s, x| s + x),
        );
    }
    let mut acc = Acc { op, dtype: d }.neutral().ok_or(InterpError::DType {
        op: op.name(),
        dtype: d,
    })?;
    for x in xs {
        acc = binary(folding(op), acc, x)?;
    }
    Ok(acc)
}

/// Verknuepfung, mit der eine Reduktion das naechste Element aufnimmt.
pub(crate) fn folding(op: ReduceOp) -> BinaryOp {
    match op {
        ReduceOp::Sum => BinaryOp::Add,
        ReduceOp::Max => BinaryOp::Max,
    }
}
