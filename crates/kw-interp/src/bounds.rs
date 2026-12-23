//! Laufende Fehleranalyse (D8): Menge der Werte, die eine korrekte zweite Implementierung je
//! Element liefern darf. Intervalle statt Ableitungen, weil sie auch an Knicken und Polen stimmen.
//! Welche Fehler die Gegenseite machen darf, steht in `Platform`.

use crate::eval::{self, Res, binary_f64, factors, unary_f64};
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

/// Wer gegen den Interpreter antritt.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Platform {
    /// torch auf der CPU; Schranken aus bench/probes/ulp_exhaustive.py.
    TorchCpu,
    /// Metal Shading Language 4.1, Kapitel 8, mit math_mode(safe) und precise-Funktionen (D21).
    /// Subnormale duerfen vor und nach jeder Rechenoperation 0 werden (8.1, 8.5).
    Metal,
}

/// Lokaler Fehler einer Operation, Tabelle D8.
#[derive(Clone, Copy)]
enum Local {
    /// Hoechstens 1 ULP neben dem exakten Ergebnis: +, -, *, /, sqrt, recip, cast.
    Arith,
    /// Hoechstens so viele darstellbare Werte neben dem gerundeten Ergebnis.
    Steps(i64),
    /// Hoechstens so viele ULP neben dem exakten Ergebnis, ULP wie in Metal 8.4 definiert.
    Ulps(f64),
}
use Local::Arith;

impl Platform {
    /// exp, log, sin, cos, tanh, pow.
    fn transcendental(self, name: &str, f: FloatFormat) -> Local {
        match self {
            Self::TorchCpu => Local::Steps(2),
            // half: Tabelle 8.3. pow auf half und alles auf bfloat rechnet der Codegen in f32 und
            // rundet einmal, das sind hoechstens 0,5 + 16/2^13 ULP.
            Self::Metal if f != FloatFormat::F32 => Local::Ulps(1.0),
            Self::Metal => Local::Ulps(match name {
                "pow" => 16.0,
                "tanh" => 5.0,
                _ => 4.0,
            }),
        }
    }

    /// Kann der Wert in einem Format mit kleinster normaler Zahl `min` subnormal sein?
    fn may_flush(self, x: Arg, min: f64) -> bool {
        self == Self::Metal
            && interval(x).is_some_and(|(lo, hi)| lo < min && hi > -min && (lo, hi) != (0.0, 0.0))
    }

    /// Wert, wie ihn eine Rechenoperation sieht oder liefert: subnormal oder 0, Vorzeichen frei.
    fn flushed_below(self, x: Arg, min: f64) -> Arg {
        match interval(x) {
            Some((lo, hi)) if self.may_flush(x, min) => (x.0, Range(lo.min(0.0), hi.max(0.0))),
            _ => x,
        }
    }

    fn flushed(self, x: Arg) -> Arg {
        match x.0.dtype().float_format() {
            Some(f) => self.flushed_below(x, f.min_normal()),
            None => x,
        }
    }

    /// max waehlt per Vergleich. Liegen dort subnormale Operanden, sind sie untereinander und von
    /// 0 nicht unterscheidbar, das Ergebnis ist dann irgendeiner von ihnen.
    fn max_result(self, any_subnormal: bool, v: Scalar, b: Bound) -> Bound {
        let Some(z) = v.dtype().float_format().map(FloatFormat::min_normal) else {
            return b;
        };
        match interval((v, b)) {
            Some((lo, hi)) if any_subnormal && lo < z && hi > -z => Range(lo.min(-z), hi.max(z)),
            _ => b,
        }
    }
}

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

/// Schranken aller Knoten. `values` stammt aus `eval` auf demselben Graphen; Eingaben sind exakt.
pub fn bounds(g: &Graph, values: &[Tensor], p: Platform) -> Res<Vec<Vec<Bound>>> {
    let exact: Vec<Vec<Bound>> = g
        .input_types()
        .iter()
        .map(|t| vec![Exact; t.shape.numel() as usize])
        .collect();
    bounds_from(p, g, values, &exact)
}

/// Schranken der ausgeschriebenen Zerlegung eines Composite, als Gegenprobe zu `dot`.
#[cfg(test)]
pub(crate) fn contracted(g: &Graph, values: &[Tensor], p: Platform) -> Res<Vec<Vec<Bound>>> {
    let mut all: Vec<Vec<Bound>> = Vec::new();
    let types = g.input_types();
    let exact = |t: &&kw_ir::Ty| vec![Exact; t.shape.numel() as usize];
    let inputs: Vec<Vec<Bound>> = types.iter().map(exact).collect();
    for (id, n) in g.ids().zip(g.nodes()) {
        let mut b = node_bounds(p, id, &n.op, values, &all, &inputs)?;
        let of = |n: NodeId| values[n.index()].data();
        for (i, b) in b.iter_mut().enumerate() {
            match n.op {
                Op::Reduce { .. } => *b = contracted_sum(of(id)[i], *b),
                Op::Binary(BinaryOp::Mul, x, y) => {
                    *b = contracted_product(of(x)[i], of(y)[i], of(id)[i], *b);
                }
                _ => {}
            }
        }
        all.push(b);
    }
    Ok(all)
}

/// In einem Composite darf eine Implementierung mul + add zu FMA zusammenziehen oder breiter
/// akkumulieren, das Produkt wird dann nie gerundet. Ueberlaeuft es nur durch diese Rundung, haengt
/// das Ergebnis von der Implementierung ab.
fn contracted_product(x: Scalar, y: Scalar, v: Scalar, b: Bound) -> Bound {
    let infinite = |s: Scalar| s.as_float().is_some_and(f64::is_infinite);
    if infinite(v) && !infinite(x) && !infinite(y) {
        return Unknown;
    }
    b
}

/// Auch der Startwert der Summe ist dort frei: lauter -0.0 ergeben je nach BLAS +0.0 oder -0.0.
fn contracted_sum(v: Scalar, b: Bound) -> Bound {
    if b == Exact && v.as_float() == Some(0.0) {
        return Range(0.0, 0.0);
    }
    b
}

/// Schranke von `x * y` mit dem Referenzwert `v`.
fn product(p: Platform, x: Arg, y: Arg, v: Scalar) -> Bound {
    let b = binary(p, BinaryOp::Mul, p.flushed(x), p.flushed(y), v);
    p.flushed((v, b)).1
}

fn bounds_from(
    p: Platform,
    g: &Graph,
    values: &[Tensor],
    inputs: &[Vec<Bound>],
) -> Res<Vec<Vec<Bound>>> {
    let mut all: Vec<Vec<Bound>> = Vec::with_capacity(g.nodes().len());
    for (id, n) in g.ids().zip(g.nodes()) {
        let b = node_bounds(p, id, &n.op, values, &all, inputs)?;
        all.push(b);
    }
    Ok(all)
}

fn node_bounds(
    p: Platform,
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
    // Operand einer Rechenoperation; View, Select und Gather bewegen nur Bits.
    let num = |x: NodeId| {
        let x = arg(x);
        move |i: usize| p.flushed(x(i))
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
            let x = num(*x);
            each(&|i, v| p.flushed((v, unary(p, *o, x(i), v))).1)
        }
        Op::Binary(o, x, y) => {
            let same = x == y;
            if *o == BinaryOp::Max {
                let (x, y) = (arg(*x), arg(*y));
                let min = out
                    .ty()
                    .dtype
                    .float_format()
                    .map_or(0.0, |f| f.min_normal());
                return Ok(each(&|i, v| {
                    let any = p.may_flush(x(i), min) || p.may_flush(y(i), min);
                    let b = if same {
                        x(i).1
                    } else {
                        binary(p, *o, x(i), y(i), v)
                    };
                    p.max_result(any && !same, v, b)
                }));
            }
            let (x, y) = (num(*x), num(*y));
            each(&|i, v| {
                let b = if same { binary_same(*o, x(i)) } else { None };
                let b = b.unwrap_or_else(|| binary(p, *o, x(i), y(i), v));
                p.flushed((v, b)).1
            })
        }
        Op::Compare(o, x, y) => {
            let same = x == y;
            let (x, y) = (num(*x), num(*y));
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
            each(&|i, v| cast(p, *d, x(i), v))
        }
        Op::Reduce { op, axes, x } => {
            let from = arg(*x);
            reduce_groups(axes, dims(*x), out.dims())
                .iter()
                .zip(out.data())
                .map(|(g, &v)| {
                    let xs: Vec<_> = g.iter().map(|&i| from(i)).collect();
                    reduce(p, *op, &xs, v)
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
            let of = op.operands();
            let args = [&values[of[0].index()], &values[of[1].index()]].map(Clone::clone);
            let (dot, wide) = factors(op, c, values)?;
            let narrow = eval::eval(&dot.factors, &args)?;
            let known: Vec<_> = of.iter().map(|o| all[o.index()].clone()).collect();
            let known = bounds_from(p, &dot.factors, &narrow, &known)?;
            let factor = |which: usize| -> Vec<Arg> {
                let n = dot.factors.outputs()[which].index();
                let each = known[n].iter().zip(narrow[n].data()).zip(&wide[which]);
                each.map(|((&b, &v), &w)| (w, cast(p, w.dtype(), (v, b), w)))
                    .collect()
            };
            let (a, b) = (factor(0), factor(1));
            dot.each(|i, pairs| {
                let mut products = Vec::new();
                for (i, j) in pairs {
                    let v = eval::binary(BinaryOp::Mul, a[i].0, b[j].0)?;
                    let bound = product(p, a[i], b[j], v);
                    products.push((v, contracted_product(a[i].0, b[j].0, v, bound)));
                }
                let v = out.data()[i];
                let sum = if dot.widen { DType::F32 } else { v.dtype() };
                let sum = eval::reduce(ReduceOp::Sum, sum, products.iter().map(|x| x.0))?;
                let bound = contracted_sum(sum, reduce(p, ReduceOp::Sum, &products, sum));
                Ok(cast(p, v.dtype(), (sum, bound), v))
            })?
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
        // Jenseits des Formats gibt es keine Nachbarn; n ULP plus die Rundung selbst.
        Local::Steps(n) if x.abs() >= limit => x + dir as f64 * (n as f64 + 0.5) * f.ulp(x),
        Local::Steps(n) => f.round_and_step(x, n * dir),
        // Metal 8.4: auf einer darstellbaren Zahl zaehlt der Abstand zum naeheren Nachbarn.
        Local::Ulps(n) => x + dir as f64 * n * f.ulp(x.abs().next_down()),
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

fn unary(p: Platform, o: UnaryOp, x: Arg, v: Scalar) -> Bound {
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
        UnaryOp::Exp | UnaryOp::Log | UnaryOp::Tanh => {
            rounded(f, &ends, p.transcendental(o.name(), f))
        }
        UnaryOp::Sin | UnaryOp::Cos => {
            // Lipschitz-Konstante 1
            let mid = x.0.as_float().unwrap_or(f64::NAN);
            let (y, d) = (unary_f64(o, mid), (hi - mid).max(mid - lo));
            let ends = if exact {
                [y, y]
            } else {
                [(y - d).max(-1.0), (y + d).min(1.0)]
            };
            rounded(f, &ends, p.transcendental(o.name(), f))
        }
        UnaryOp::Not => Unknown,
    }
}

fn binary(p: Platform, o: BinaryOp, a: Arg, b: Arg, v: Scalar) -> Bound {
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
            let k = p.transcendental(o.name(), f);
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

fn cast(p: Platform, d: DType, x: Arg, v: Scalar) -> Bound {
    let from = x.0.dtype();
    if from == d {
        return x.1;
    }
    // Metal 8.6: half und bfloat -> float ist verlustfrei. Sonst wird aus f32 umgewandelt.
    let x = if d == DType::F32 {
        x
    } else {
        p.flushed_below(x, FloatFormat::F32.min_normal())
    };
    let b = x.1;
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
            let r = if b == Exact && v.as_float() == x.0.as_float() {
                Exact
            } else {
                rounded(f, &[lo, hi], Arith)
            };
            // Metal 8.6: beim Umwandeln nach half bleiben Subnormale erhalten.
            if d == DType::F16 {
                r
            } else {
                p.flushed((v, r)).1
            }
        }
    }
}

fn reduce(p: Platform, op: ReduceOp, xs: &[Arg], v: Scalar) -> Bound {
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
    // Summen akkumulieren in f32, auch fuer f16 und bf16, und runden dann einmal.
    let acc = FloatFormat::F32;
    let min = acc.min_normal();
    match op {
        ReduceOp::Sum if p == Platform::Metal => {
            let xs: Vec<_> = xs.iter().map(|&x| p.flushed_below(x, min)).collect();
            // Jede Zwischensumme darf auf 0 fallen, auch wenn sie erst durch Ausloeschung subnormal
            // wird. Bei Summen normaler Groesse verschwindet der Zuschlag in der f64-Rundung.
            let slack = xs.len() as f64 * min;
            let b = match reduce(Platform::TorchCpu, op, &xs, v) {
                Range(lo, hi) => Range(lo - slack, hi + slack),
                b => b,
            };
            let to_half = f == FloatFormat::F16;
            if to_half { b } else { p.flushed((v, b)).1 }
        }
        ReduceOp::Sum => {
            let n = xs.len() as f64;
            let finite = iv.iter().filter(|(l, _)| l.is_finite());
            let abs: f64 = finite.map(|(l, h)| l.abs().max(h.abs())).sum();
            if abs == 0.0 || (xs.len() == 1 && xs[0].1 == Exact) {
                return Exact;
            }
            // Zwischensummen duerfen in keiner Reihenfolge ueberlaufen.
            if abs >= acc.overflow_threshold() && xs.len() > 1 {
                return Unknown;
            }
            let e = (n - 1.0).min(4.0 * n.sqrt()) * acc.unit_roundoff() * abs;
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
            let b = if lo == hi && !(zero(v) && sign_free) {
                Exact
            } else {
                Range(lo, hi)
            };
            p.max_result(xs.iter().any(|&x| p.may_flush(x, f.min_normal())), v, b)
        }
    }
}
