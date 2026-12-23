//! Laufende Fehleranalyse (D8): Menge der Werte, die eine korrekte zweite Implementierung je
//! Element liefern darf. Intervalle statt Ableitungen, weil sie auch an Knicken und Polen stimmen.

use crate::eval::{InterpError, binary_f64, lowered, unary_f64};
use crate::index::{gather_sources, reduce_groups, view_sources};
use crate::tensor::Tensor;
use kw_ir::{BinaryOp, CmpOp, DType, FloatFormat, Graph, NodeId, Op, ReduceOp, Scalar, UnaryOp};

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Bound {
    /// Bitgleich mit dem Interpreter; jedes NaN zaehlt als gleich.
    Exact,
    /// Endlicher Wert in [lo, hi]; das gilt auch fuer den Referenzwert selbst. Das Vorzeichen
    /// einer Null ist frei.
    Range(f64, f64),
    /// Eine Entscheidung (Vergleich, floor, Ueberlauf, Pol) kippt innerhalb der Schranke.
    /// Jeder Wert ist zulaessig; solche Elemente werden gezaehlt und sind gedeckelt.
    Unknown,
}

use Bound::{Exact, Range, Unknown};

/// Lokaler Fehler einer Operation, Tabelle D8.
#[derive(Clone, Copy)]
enum Local {
    /// Hoechstens 1 ULP neben dem exakten Ergebnis: +, -, *, /, sqrt, recip, cast.
    Arith,
    /// Hoechstens 2 darstellbare Werte neben dem gerundeten Ergebnis: exp, log, sin, cos, tanh,
    /// pow. So zaehlt auch die erschoepfende Messung in bench/probes/ulp_exhaustive.py.
    Transcendental,
}
use Local::{Arith, Transcendental};

impl Bound {
    /// Ist `got` neben dem Referenzwert `want` zulaessig?
    pub fn admits(self, want: Scalar, got: Scalar) -> bool {
        match self {
            Exact => want == got || (want.is_nan() && got.is_nan()),
            Range(lo, hi) => [want, got]
                .iter()
                .all(|s| s.as_float().is_some_and(|x| lo <= x && x <= hi)),
            Unknown => true,
        }
    }
}

type Res<T> = Result<T, InterpError>;

/// Schranken aller Knoten. `values` stammt aus `eval` auf demselben Graphen; Eingaben sind exakt.
pub fn bounds(g: &Graph, values: &[Tensor]) -> Res<Vec<Vec<Bound>>> {
    let exact: Vec<Vec<Bound>> = g
        .input_types()
        .iter()
        .map(|t| vec![Exact; t.shape.numel() as usize])
        .collect();
    bounds_from(g, values, &exact, false)
}

/// `contracted`: der Graph ist die Zerlegung eines Composite. Dort darf eine Implementierung
/// mul + add zu FMA zusammenziehen oder breiter akkumulieren, das Produkt wird dann nie gerundet.
/// Ueberlaeuft es nur durch diese Rundung, haengt das Ergebnis von der Implementierung ab.
fn bounds_from(
    g: &Graph,
    values: &[Tensor],
    inputs: &[Vec<Bound>],
    contracted: bool,
) -> Res<Vec<Vec<Bound>>> {
    let infinite = |s: Scalar| s.as_float().is_some_and(f64::is_infinite);
    let mut all: Vec<Vec<Bound>> = Vec::with_capacity(g.nodes().len());
    for (id, n) in g.ids().zip(g.nodes()) {
        let mut b = node_bounds(id, &n.op, values, &all, inputs)?;
        // Startwert der Summe ist dort ebenfalls frei: lauter -0.0 ergeben je nach BLAS +0.0 oder -0.0.
        if contracted && matches!(n.op, Op::Reduce { .. }) {
            for (b, v) in b.iter_mut().zip(values[id.index()].data()) {
                if *b == Exact && v.as_float() == Some(0.0) {
                    *b = Range(0.0, 0.0);
                }
            }
        }
        if let (true, Op::Binary(BinaryOp::Mul, x, y)) = (contracted, &n.op) {
            let of = |n: NodeId| values[n.index()].data();
            for (i, b) in b.iter_mut().enumerate() {
                if infinite(of(id)[i]) && !infinite(of(*x)[i]) && !infinite(of(*y)[i]) {
                    *b = Unknown;
                }
            }
        }
        all.push(b);
    }
    Ok(all)
}

fn node_bounds(
    id: NodeId,
    op: &Op,
    values: &[Tensor],
    all: &[Vec<Bound>],
    inputs: &[Vec<Bound>],
) -> Res<Vec<Bound>> {
    let out = &values[id.index()];
    // (Referenzwert, Schranke) je Element eines Operanden
    let arg = |x: NodeId| {
        let (v, b) = (values[x.index()].data(), &all[x.index()]);
        move |i: usize| (v[i], b[i])
    };
    let dims = |x: NodeId| values[x.index()].dims();
    let each = |f: &dyn Fn(usize, Scalar) -> Bound| -> Vec<Bound> {
        out.data()
            .iter()
            .enumerate()
            .map(|(i, &v)| f(i, v))
            .collect()
    };
    Ok(match op {
        Op::Input(i) => inputs[*i as usize].clone(),
        Op::Const(_) => vec![Exact],
        Op::Unary(o, x) => {
            let x = arg(*x);
            each(&|i, v| unary(*o, x(i), v))
        }
        Op::Binary(o, x, y) => {
            let same = x == y;
            let (x, y) = (arg(*x), arg(*y));
            each(&|i, v| {
                let b = if same { binary_same(*o, x(i)) } else { None };
                b.unwrap_or_else(|| binary(*o, x(i), y(i), v))
            })
        }
        Op::Compare(o, x, y) => {
            let same = x == y;
            let (x, y) = (arg(*x), arg(*y));
            each(&|i, _| match x(i).1 {
                Range(..) if same => Exact, // endlich, also gleich sich selbst
                _ => compare(*o, x(i), y(i)),
            })
        }
        Op::Select { cond, t, f } => {
            let (c, t, f) = (arg(*cond), arg(*t), arg(*f));
            each(&|i, _| match (c(i), t(i), f(i)) {
                ((Scalar::Bool(true), Exact), (_, b), _) => b,
                ((_, Exact), _, (_, b)) => b,
                (_, (a, Exact), (b, Exact)) if a == b => Exact,
                _ => Unknown,
            })
        }
        Op::Cast(d, x) => {
            let x = arg(*x);
            each(&|i, v| cast(*d, x(i), v))
        }
        Op::Reduce { op, axes, x } => {
            let from = arg(*x);
            reduce_groups(axes, dims(*x), out.dims())
                .iter()
                .zip(out.data())
                .map(|(g, &v)| {
                    let xs: Vec<_> = g.iter().map(|&i| from(i)).collect();
                    reduce(*op, &xs, v)
                })
                .collect()
        }
        Op::View(o, x) => {
            let b = &all[x.index()];
            view_sources(o, dims(*x), out.dims())
                .into_iter()
                .map(|s| s.map_or(Exact, |i| b[i]))
                .collect()
        }
        Op::Gather { data, axis, index } => {
            let (data_at, index_at) = (arg(*data), arg(*index));
            gather_sources((*axis).into(), dims(*data), dims(*index), out.dims())
                .into_iter()
                .map(|(which, source)| match index_at(which) {
                    // `eval` hat jeden Index bereits gegen den Bereich geprueft.
                    (Scalar::I32(k), Exact) => data_at(source(k as u64)).1,
                    (Scalar::I64(k), Exact) => data_at(source(k as u64)).1,
                    _ => Unknown,
                })
                .collect()
        }
        Op::Composite(c) => {
            let (g, args) = lowered(c, values)?;
            let arg_bounds: Vec<_> = op
                .operands()
                .iter()
                .map(|o| all[o.index()].clone())
                .collect();
            let inner = crate::eval(&g, &args)?;
            let b = bounds_from(&g, &inner, &arg_bounds, true)?;
            g.outputs()
                .iter()
                .flat_map(|o| b[o.index()].clone())
                .collect()
        }
    })
}

type Arg = (Scalar, Bound);

/// Intervall einer Gleitkommazahl; exakte Werte sind Punkte (auch inf und NaN).
fn interval((v, b): Arg) -> Option<(f64, f64)> {
    match b {
        Exact => v.as_float().map(|x| (x, x)),
        Range(lo, hi) => Some((lo, hi)),
        Unknown => None,
    }
}

fn is_exact_nan((v, b): Arg) -> bool {
    b == Exact && v.is_nan()
}

/// Weitet das Intervall der exakten Ergebnisse um den lokalen Rundungsfehler. Kennt den Wert des
/// Interpreters absichtlich nicht: rechnet der falsch, muss `admits` das melden koennen.
fn rounded(f: FloatFormat, ends: &[f64], local: Local) -> Bound {
    if ends.iter().all(|x| x.is_nan()) {
        return Exact;
    }
    if ends.iter().any(|x| x.is_nan()) {
        return Unknown;
    }
    let limit = f.overflow_threshold();
    let widen = |x: f64, dir: i64| match local {
        _ if x.is_infinite() => x,
        Arith => x + dir as f64 * f.ulp(x),
        // Jenseits des Formats gibt es keine Nachbarn; 2 ULP plus die Rundung selbst.
        Transcendental if x.abs() >= limit => x + dir as f64 * 2.5 * f.ulp(x),
        Transcendental => f.round_and_step(x, 2 * dir),
    };
    let lo = widen(ends.iter().copied().fold(f64::INFINITY, f64::min), -1);
    let hi = widen(ends.iter().copied().fold(f64::NEG_INFINITY, f64::max), 1);
    if lo >= limit || hi <= -limit {
        return Exact;
    }
    if lo > -limit && hi < limit {
        Range(lo, hi)
    } else {
        Unknown
    }
}

fn unary(o: UnaryOp, x: Arg, v: Scalar) -> Bound {
    let Some(f) = v.dtype().float_format() else {
        return x.1;
    };
    let Some((lo, hi)) = interval(x) else {
        return Unknown;
    };
    if is_exact_nan(x) {
        return Exact;
    }
    let exact = x.1 == Exact;
    let spans_zero = lo <= 0.0 && hi >= 0.0;
    let ends = [unary_f64(o, lo), unary_f64(o, hi)];
    match o {
        UnaryOp::Neg | UnaryOp::Abs | UnaryOp::Floor if exact => Exact,
        UnaryOp::Neg => Range(-hi, -lo),
        UnaryOp::Abs if spans_zero => Range(0.0, hi.max(-lo)),
        UnaryOp::Abs => Range(ends[0].min(ends[1]), ends[0].max(ends[1])),
        UnaryOp::Floor if ends[0] == ends[1] => Range(ends[0], ends[1]),
        UnaryOp::Floor => Unknown,
        UnaryOp::Recip if spans_zero && !exact => Unknown,
        UnaryOp::Recip | UnaryOp::Sqrt => rounded(f, &ends, Arith),
        UnaryOp::Exp | UnaryOp::Log | UnaryOp::Tanh => rounded(f, &ends, Transcendental),
        UnaryOp::Sin | UnaryOp::Cos => {
            // Lipschitz-Konstante 1
            let mid = x.0.as_float().unwrap_or(f64::NAN);
            let (y, d) = (unary_f64(o, mid), (hi - mid).max(mid - lo));
            let ends = if exact {
                [y, y]
            } else {
                [(y - d).max(-1.0), (y + d).min(1.0)]
            };
            rounded(f, &ends, Transcendental)
        }
        UnaryOp::Not => Unknown,
    }
}

fn binary(o: BinaryOp, a: Arg, b: Arg, v: Scalar) -> Bound {
    let Some(f) = v.dtype().float_format() else {
        return logical_or_int(o, a, b);
    };
    if o != BinaryOp::Pow && (is_exact_nan(a) || is_exact_nan(b)) {
        return Exact;
    }
    let (Some((al, ah)), Some((bl, bh))) = (interval(a), interval(b)) else {
        return Unknown;
    };
    let exact = a.1 == Exact && b.1 == Exact;
    let corners = [(al, bl), (al, bh), (ah, bl), (ah, bh)].map(|(x, y)| binary_f64(o, x, y));
    let b_spans_zero = bl <= 0.0 && bh >= 0.0;
    match o {
        BinaryOp::Add | BinaryOp::Sub | BinaryOp::Mul => {
            if exact && exactly_representable(o, al, bl, v) {
                return Exact;
            }
            rounded(f, &corners, Arith)
        }
        BinaryOp::Div if b_spans_zero && !exact => Unknown,
        BinaryOp::Div => rounded(f, &corners, Arith),
        BinaryOp::Max => max_bound(a, b),
        BinaryOp::Rem if exact => Exact,
        BinaryOp::Rem => {
            if b_spans_zero || ![al, ah, bl, bh].iter().all(|x| x.is_finite()) {
                return Unknown;
            }
            // Bei gleichem Quotienten q ist a - q*b bilinear, die Extreme liegen an den Ecken.
            let q = |x: f64, y: f64| ((x - x % y) / y).round();
            let q0 = q(al, bl);
            if [(al, bh), (ah, bl), (ah, bh)]
                .iter()
                .any(|&(x, y)| q(x, y) != q0)
            {
                return Unknown;
            }
            rounded(f, &corners, Arith)
        }
        BinaryOp::Pow => {
            // Monoton in beiden Argumenten auf x > 0, fuer y > 0 auch auf x >= 0. Sonst nur fuer
            // feste ganze Exponenten.
            let k = Transcendental;
            if exact || al > 0.0 || (al >= 0.0 && bl > 0.0) {
                return rounded(f, &corners, k);
            }
            if b.1 != Exact || !bl.is_finite() || bl.fract() != 0.0 {
                return Unknown;
            }
            if ah < 0.0 || bl == 0.0 {
                rounded(f, &corners, k)
            } else if bl > 0.0 {
                rounded(f, &[corners[0], corners[3], 0.0], k)
            } else {
                Unknown
            }
        }
        BinaryOp::And | BinaryOp::Or => Unknown,
    }
}

/// Beide Operanden sind derselbe Knoten, also auch auf der Gegenseite derselbe (endliche) Wert.
/// `None`: die allgemeine Regel gilt.
fn binary_same(o: BinaryOp, x: Arg) -> Option<Bound> {
    let Range(lo, hi) = x.1 else { return None };
    let nonzero = lo > 0.0 || hi < 0.0;
    match o {
        BinaryOp::Sub => Some(Exact),                            // +0.0
        BinaryOp::Div | BinaryOp::Rem if nonzero => Some(Exact), // 1.0 bzw. 0.0 mit Vorzeichen von x
        BinaryOp::Max => Some(x.1),
        _ => None,
    }
}

/// Trifft das Ergebnis ohne Rundung: dann liefert jede IEEE-Implementierung genau diesen Wert.
fn exactly_representable(o: BinaryOp, a: f64, b: f64, v: Scalar) -> bool {
    let r = binary_f64(o, a, b);
    let lossless = match o {
        BinaryOp::Mul => true, // 2 * 24 Mantissenbits passen in f64
        _ => {
            // TwoSum (Knuth): exakter Rundungsfehler der f64-Summe
            let b = if o == BinaryOp::Sub { -b } else { b };
            let t = r - a;
            (a - (r - t)) + (b - t) == 0.0
        }
    };
    lossless && v.as_float() == Some(r)
}

fn max_bound(a: Arg, b: Arg) -> Bound {
    let (Some((al, ah)), Some((bl, bh))) = (interval(a), interval(b)) else {
        return Unknown;
    };
    if al > bh {
        return a.1;
    }
    if bl > ah {
        return b.1;
    }
    if a.1 == Exact && b.1 == Exact {
        return Exact;
    }
    Range(al.max(bl), ah.max(bh))
}

fn logical_or_int(o: BinaryOp, a: Arg, b: Arg) -> Bound {
    let decides = |x: Arg, value| x == (Scalar::Bool(value), Exact);
    match o {
        BinaryOp::And if decides(a, false) || decides(b, false) => Exact,
        BinaryOp::Or if decides(a, true) || decides(b, true) => Exact,
        _ if a.1 == Exact && b.1 == Exact => Exact,
        _ => Unknown,
    }
}

fn compare(o: CmpOp, a: Arg, b: Arg) -> Bound {
    if (a.1 == Exact && b.1 == Exact) || is_exact_nan(a) || is_exact_nan(b) {
        return Exact;
    }
    let (Some((al, ah)), Some((bl, bh))) = (interval(a), interval(b)) else {
        return Unknown;
    };
    let certain = match o {
        CmpOp::Lt => ah < bl || al >= bh,
        CmpOp::Le => ah <= bl || al > bh,
        CmpOp::Eq | CmpOp::Ne => ah < bl || al > bh || (al == ah && bl == bh && al == bl),
    };
    if certain { Exact } else { Unknown }
}

fn cast(d: DType, x: Arg, v: Scalar) -> Bound {
    let (from, b) = (x.0.dtype(), x.1);
    if from == d {
        return b;
    }
    if !from.is_float() {
        let (Exact, Some(f)) = (b, d.float_format()) else {
            return b;
        };
        let Some(i) = x.0.as_int() else {
            return Exact; // Bool -> 0.0 oder 1.0
        };
        let y = kw_ir::int_to_f64_odd(i);
        // `y as i128` ist exakt; ein gerundetes y ist ungerade und damit nie gleich v.
        return if v.as_float() == Some(y) {
            Exact
        } else {
            rounded(f, &[y], Arith)
        };
    }
    let Some((lo, hi)) = interval(x) else {
        return Unknown;
    };
    match d {
        DType::Bool if b == Exact || lo > 0.0 || hi < 0.0 || (lo == 0.0 && hi == 0.0) => Exact,
        DType::Bool => Unknown,
        DType::I32 | DType::I64 => {
            let limit = if d == DType::I32 {
                2f64.powi(31)
            } else {
                2f64.powi(63)
            };
            let (l, h) = (lo.trunc(), hi.trunc());
            if l == h && l >= -limit && l < limit {
                Exact
            } else {
                Unknown
            }
        }
        DType::F16 | DType::BF16 | DType::F32 => {
            let Some(f) = d.float_format() else {
                return Unknown;
            };
            if d == DType::F32 || is_exact_nan(x) {
                return b; // f32 stellt jeden f16/bf16-Wert dar
            }
            if b == Exact && v.as_float() == x.0.as_float() {
                return Exact;
            }
            rounded(f, &[lo, hi], Arith)
        }
    }
}

fn reduce(op: ReduceOp, xs: &[Arg], v: Scalar) -> Bound {
    let Some(f) = v.dtype().float_format() else {
        return if xs.iter().all(|x| x.1 == Exact) {
            Exact
        } else {
            Unknown
        };
    };
    if xs.iter().any(|&x| is_exact_nan(x)) {
        return Exact;
    }
    let Some(iv) = xs.iter().map(|&x| interval(x)).collect::<Option<Vec<_>>>() else {
        return Unknown;
    };
    match op {
        ReduceOp::Sum => {
            let n = xs.len() as f64;
            let finite = iv.iter().filter(|(l, _)| l.is_finite());
            let abs: f64 = finite.map(|(l, h)| l.abs().max(h.abs())).sum();
            if abs == 0.0 || (xs.len() == 1 && xs[0].1 == Exact) {
                return Exact;
            }
            // Zwischensummen duerfen in keiner Reihenfolge ueberlaufen.
            if abs >= f.overflow_threshold() && xs.len() > 1 {
                return Unknown;
            }
            let e = (n - 1.0).min(4.0 * n.sqrt()) * f.unit_roundoff() * abs;
            let lo = iv.iter().map(|x| x.0).sum::<f64>() - e;
            let hi = iv.iter().map(|x| x.1).sum::<f64>() + e;
            rounded(f, &[lo, hi], Arith)
        }
        ReduceOp::Max => {
            let lo = iv.iter().map(|x| x.0).fold(f64::NEG_INFINITY, f64::max);
            let hi = iv.iter().map(|x| x.1).fold(f64::NEG_INFINITY, f64::max);
            let zero = |s: Scalar| s.as_float() == Some(0.0);
            // Vorzeichen der Null haengt von der Reihenfolge ab (D7).
            let sign_free = xs.iter().any(|&(x, b)| zero(x) && (b != Exact || x != v));
            if lo == hi && !(zero(v) && sign_free) {
                Exact
            } else {
                Range(lo, hi)
            }
        }
    }
}
