//! Randwerte, die Zufallsgraphen selten treffen: jede Operation auf allen Bitmustern der
//! 16-Bit-Typen und auf Gittern aus Sonderwerten.

use crate::case::Case;
use kw_interp::Tensor;
use kw_ir::{
    BinaryOp, CmpOp, DType, Graph, IrError, NodeId, Op, ReduceOp, Scalar, Shape, Ty, UnaryOp,
    ViewOp,
};

pub struct Edge {
    pub name: String,
    pub case: Case,
}

/// Alle Werte der kleinen Typen, sonst alle Exponenten mit auffaelligen Mantissen.
fn every(d: DType) -> Vec<Scalar> {
    match d {
        DType::Bool => vec![Scalar::Bool(false), Scalar::Bool(true)],
        DType::F16 => (0..=u16::MAX).map(Scalar::F16).collect(),
        DType::BF16 => (0..=u16::MAX).map(Scalar::BF16).collect(),
        DType::F32 => (0..1 << 9)
            .flat_map(|sign_exp: u32| {
                [0, 1, 0x20_0000, 0x40_0000, 0x55_5555, 0x7f_fffe, 0x7f_ffff]
                    .map(|m| Scalar::F32(sign_exp << 23 | m))
            })
            .collect(),
        DType::I32 => every(DType::I64)
            .into_iter()
            .filter_map(Scalar::as_int)
            .map(|x| Scalar::I32(x as i32))
            .collect(),
        DType::I64 => (0..64)
            .flat_map(|k| {
                let p = 1i64 << k;
                [p, p.wrapping_neg(), p.wrapping_sub(1), p.wrapping_neg() | 1].map(Scalar::I64)
            })
            .collect(),
    }
}

/// Wenige Werte fuer Paare: Grenzen des Formats, kleine Zahlen und ihre Nachbarn.
fn grid(d: DType) -> Vec<Scalar> {
    let Some(f) = d.float_format() else {
        return every(d);
    };
    let small = f.min_normal();
    let top = f.overflow_threshold();
    let ulp = 2.0 * f.unit_roundoff();
    let positive = [
        0.0,
        small * ulp,
        small * (1.0 - ulp),
        small,
        small * 2.5,
        small.sqrt(),
        0.1,
        1.0 / 3.0,
        0.5,
        1.0 - ulp / 2.0,
        1.0,
        1.0 + ulp,
        1.5,
        2.0,
        2.5,
        3.0,
        std::f64::consts::PI,
        7.0,
        10.0,
        15.0,
        100.0,
        1.0 / ulp,
        1.0 / ulp + 1.0,
        3.0 / ulp,
        top.sqrt(),
        top * (1.0 - ulp),
        f64::INFINITY,
        f64::NAN,
    ];
    let signed = positive.iter().flat_map(|&x| [x, -x]);
    signed.filter_map(|x| Scalar::from_f64(d, x)).collect()
}

fn edge(
    name: String,
    inputs: Vec<(DType, Vec<Scalar>)>,
    build: impl Fn(&mut Graph, &[NodeId]) -> Result<NodeId, IrError>,
) -> Result<Option<Edge>, String> {
    edge_with(name, inputs, |g, x| Ok(vec![build(g, x)?]))
}

/// `None`, wenn die Operation den Datentyp nicht erlaubt.
fn edge_with(
    name: String,
    inputs: Vec<(DType, Vec<Scalar>)>,
    build: impl Fn(&mut Graph, &[NodeId]) -> Result<Vec<NodeId>, IrError>,
) -> Result<Option<Edge>, String> {
    let mut graph = Graph::new();
    let mut nodes = Vec::new();
    let mut tensors = Vec::new();
    for (d, data) in inputs {
        let ty = Ty::new(d, [data.len() as u64]);
        nodes.push(graph.input(ty.clone()).map_err(|e| e.to_string())?);
        tensors.push(Tensor::new(ty, data).map_err(|e| e.to_string())?);
    }
    match build(&mut graph, &nodes) {
        Err(IrError::DTypeNotAllowed { .. }) => return Ok(None),
        Err(e) => return Err(format!("{name}: {e}")),
        Ok(out) => graph.set_outputs(out).map_err(|e| e.to_string())?,
    }
    let case = Case {
        graph,
        inputs: tensors,
    };
    Ok(Some(Edge { name, case }))
}

/// Konstanten sind eine eigene Klasse: der GPU-Compiler sieht ihren Wert und formt damit um.
fn constants(d: DType) -> Vec<Scalar> {
    match d {
        DType::Bool => every(d),
        DType::I32 => [0, -1, 7].map(Scalar::I32).to_vec(),
        DType::I64 => [0, -1, 7].map(Scalar::I64).to_vec(),
        DType::F16 | DType::BF16 | DType::F32 => {
            let values = [3.0, 0.119_567_87, 1.549_804_7, 0.5, -2.0, 0.0];
            let values = values.iter();
            values.filter_map(|&x| Scalar::from_f64(d, x)).collect()
        }
    }
}

/// `op` auf allen Werten von `d` und je einer Konstanten, die einmal rechts und einmal links steht.
fn with_constants(
    name: &str,
    d: DType,
    op: impl Fn(NodeId, NodeId) -> Op,
) -> Result<Option<Edge>, String> {
    let all = every(d);
    let n = all.len() as u64;
    edge_with(format!("{name} {d}, Konstante"), vec![(d, all)], |g, x| {
        let mut out = Vec::new();
        for c in constants(d) {
            let c = g.add(Op::Const(c))?;
            let c = g.add(Op::View(ViewOp::Reshape(Shape::new([1])), c))?;
            let c = g.add(Op::View(ViewOp::Expand(Shape::new([n])), c))?;
            out.push(g.add(op(x[0], c))?);
            out.push(g.add(op(c, x[0]))?);
        }
        Ok(out)
    })
}

/// `o` in f32 auf Werten aus `d`, einmal mit f32-Ergebnis und einmal zurueck nach `d`: alle Werte
/// gegen Konstanten und gegen sich selbst in anderer Reihenfolge.
fn sandwich(o: BinaryOp, d: DType) -> Result<Option<Edge>, String> {
    let all = every(d);
    let n = all.len();
    let other = (0..n).map(|i| all[i * 40_503 % n]).collect();
    let inputs = vec![(d, all), (d, other)];
    edge_with(format!("{} f32 zwischen {d}", o.name()), inputs, |g, x| {
        let a = g.add(Op::Cast(DType::F32, x[0]))?;
        let b = g.add(Op::Cast(DType::F32, x[1]))?;
        let mut pairs = vec![(a, b)];
        let mut fixed = constants(DType::F32);
        fixed.extend([1.0, -1.0].map(Scalar::f32));
        for c in fixed {
            let c = g.add(Op::Const(c))?;
            let c = g.add(Op::View(ViewOp::Reshape(Shape::new([1])), c))?;
            let c = g.add(Op::View(ViewOp::Expand(Shape::new([n as u64])), c))?;
            pairs.extend([(a, c), (c, a)]);
        }
        let mut out = Vec::new();
        for (a, b) in pairs {
            let y = g.add(Op::Binary(o, a, b))?;
            out.extend([y, g.add(Op::Cast(d, y))?]);
        }
        Ok(out)
    })
}

pub fn edges() -> Result<Vec<Edge>, String> {
    let mut out = Vec::new();
    for d in DType::ALL {
        let all = every(d);
        let n = all.len() as u64;
        let one = vec![(d, all.clone())];
        for &o in UnaryOp::ALL {
            let name = format!("{} {d}", o.name());
            out.push(edge(name, one.clone(), |g, x| g.add(Op::Unary(o, x[0]))));
        }
        // Fusion bringt Umwandlung und Rechnung in einen Ausdruck, und der GPU-Compiler fasst sie
        // zusammen: aus half(sqrt(float(x))) wird eine Rechnung in half.
        for &o in UnaryOp::ALL {
            let name = format!("{} f32 zwischen {d}", o.name());
            out.push(edge_with(name, one.clone(), |g, x| {
                let wide = g.add(Op::Cast(DType::F32, x[0]))?;
                let y = g.add(Op::Unary(o, wide))?;
                Ok(vec![y, g.add(Op::Cast(d, y))?])
            }));
        }
        for &o in BinaryOp::ALL {
            out.push(sandwich(o, d));
        }
        for to in DType::ALL {
            let name = format!("cast {d} -> {to}");
            out.push(edge(name, one.clone(), |g, x| g.add(Op::Cast(to, x[0]))));
        }
        // Bitbewegungen: hier darf nichts gerundet, geloescht oder kanonisiert werden.
        out.push(edge(format!("Kopie {d}"), one.clone(), |_, x| Ok(x[0])));
        out.push(edge(format!("permute {d}"), one.clone(), |g, x| {
            let split = Shape::new([n / 2, 2]);
            let y = g.add(Op::View(ViewOp::Reshape(split), x[0]))?;
            g.add(Op::View(ViewOp::Permute([1, 0].into()), y))
        }));
        let value = all[all.len() / 3];
        out.push(edge(format!("pad {d}"), one.clone(), |g, x| {
            let (lo, hi) = ([1].into(), [2].into());
            g.add(Op::View(ViewOp::Pad { lo, hi, value }, x[0]))
        }));
        let reversed = (0..n as i64).rev().map(Scalar::I64).collect();
        let gather = vec![(d, all.clone()), (DType::I64, reversed)];
        out.push(edge(format!("gather {d}"), gather, |g, x| {
            let (data, axis, index) = (x[0], 0, x[1]);
            g.add(Op::Gather { data, axis, index })
        }));
        let cond = (0..n).map(|i| Scalar::Bool(i % 3 == 0)).collect();
        let mirrored = all.iter().rev().copied().collect();
        let select = vec![(DType::Bool, cond), (d, all.clone()), (d, mirrored)];
        out.push(edge(format!("select {d}"), select, |g, x| {
            let (cond, t, f) = (x[0], x[1], x[2]);
            g.add(Op::Select { cond, t, f })
        }));

        // Alle Paare aus dem Gitter.
        let values = grid(d);
        let n = values.len();
        let pick = |f: fn(usize, usize) -> usize| (0..n * n).map(|i| values[f(i, n)]).collect();
        let pairs = vec![(d, pick(|i, n| i / n)), (d, pick(|i, n| i % n))];
        for &o in BinaryOp::ALL {
            let name = format!("{} {d}", o.name());
            let two = pairs.clone();
            out.push(edge(name, two, |g, x| g.add(Op::Binary(o, x[0], x[1]))));
            out.push(with_constants(o.name(), d, |a, b| Op::Binary(o, a, b)));
        }
        for &o in CmpOp::ALL {
            let name = format!("{} {d}", o.name());
            let two = pairs.clone();
            out.push(edge(name, two, |g, x| g.add(Op::Compare(o, x[0], x[1]))));
            out.push(with_constants(o.name(), d, |a, b| Op::Compare(o, a, b)));
        }
        let mixed = pairs[0].1.iter().zip(&pairs[1].1);
        let mixed: Vec<Scalar> = mixed.flat_map(|(&a, &b)| [a, b]).collect();
        for &op in ReduceOp::ALL {
            let two = vec![(d, mixed.clone())];
            out.push(edge(format!("{} {d}", op.name()), two, |g, x| {
                let split = Shape::new([(n * n) as u64, 2]);
                let x = g.add(Op::View(ViewOp::Reshape(split), x[0]))?;
                let axes = [1].into();
                g.add(Op::Reduce { op, axes, x })
            }));
        }
    }
    out.into_iter().filter_map(Result::transpose).collect()
}
