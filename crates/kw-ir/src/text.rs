//! Textform der Graph-IR. `parse(g.to_string()) == g` fuer jeden Graphen, auch fuer ungueltige:
//! der Parser prueft nur Syntax, die Regeln prueft `verify`.
//!
//! ```text
//! %0 = input 0 : f32[4, 8]
//! %1 = reduce.max axes=[1] %0 : f32[4]
//! return %1
//! ```

use crate::graph::{Graph, Node};
use crate::op::{BinaryOp, CmpOp, Composite, NodeId, Op, ReduceOp, UnaryOp, ViewOp};
use crate::types::{DType, Scalar, Shape, Ty};
use std::fmt;

/// Kuerzeste Dezimalform, die beim Einlesen dieselben Bits ergibt; NaN als Bitmuster.
pub fn format_scalar(s: Scalar) -> String {
    match s {
        Scalar::Bool(b) => b.to_string(),
        Scalar::I32(x) => x.to_string(),
        Scalar::I64(x) => x.to_string(),
        Scalar::F16(b) | Scalar::BF16(b) if s.is_nan() => format!("bits({b:#x})"),
        Scalar::F32(b) if s.is_nan() => format!("bits({b:#x})"),
        // Jeder f16/bf16-Wert ist exakt als f32 darstellbar.
        _ => format!("{:?}", s.as_float().map_or(f32::NAN, |x| x as f32)),
    }
}

pub fn parse_scalar(dtype: DType, s: &str) -> Option<Scalar> {
    if let Some(hex) = s.strip_prefix("bits(0x").and_then(|r| r.strip_suffix(')')) {
        let b = u32::from_str_radix(hex, 16).ok()?;
        return match dtype {
            DType::F16 => b.try_into().ok().map(Scalar::F16),
            DType::BF16 => b.try_into().ok().map(Scalar::BF16),
            DType::F32 => Some(Scalar::F32(b)),
            _ => None,
        };
    }
    match dtype {
        DType::Bool => s.parse().ok().map(Scalar::Bool),
        DType::I32 => s.parse().ok().map(Scalar::I32),
        DType::I64 => s.parse().ok().map(Scalar::I64),
        DType::F16 | DType::BF16 | DType::F32 => {
            let x: f32 = s.parse().ok()?;
            Scalar::from_f64(dtype, x.into())
        }
    }
}

impl fmt::Display for Op {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Input(i) => return write!(f, "input {i}"),
            Self::Const(s) => return write!(f, "const {}", format_scalar(*s)),
            Self::Unary(o, _) => f.write_str(o.name())?,
            Self::Binary(o, ..) => f.write_str(o.name())?,
            Self::Compare(o, ..) => f.write_str(o.name())?,
            Self::Select { .. } => f.write_str("select")?,
            Self::Cast(..) => f.write_str("cast")?,
            Self::Reduce { op, axes, .. } => write!(f, "{} axes={axes:?}", op.name())?,
            Self::View(v, _) => match v {
                ViewOp::Reshape(_) => f.write_str("reshape")?,
                ViewOp::Permute(p) => write!(f, "permute perm={p:?}")?,
                ViewOp::Expand(_) => f.write_str("expand")?,
                ViewOp::Pad { lo, hi, value } => {
                    write!(f, "pad lo={lo:?} hi={hi:?} value={}", format_scalar(*value))?;
                }
                ViewOp::Slice { start, len, step } => {
                    write!(f, "slice start={start:?} len={len:?} step={step:?}")?;
                }
                ViewOp::Window {
                    axis,
                    size,
                    stride,
                    dilation,
                } => write!(
                    f,
                    "window axis={axis} size={size} stride={stride} dilation={dilation}"
                )?,
            },
            Self::Gather { axis, .. } => write!(f, "gather axis={axis}")?,
            Self::Composite(Composite::MatMul { .. }) => f.write_str("matmul")?,
            Self::Composite(Composite::Conv2d {
                stride,
                dilation,
                groups,
                ..
            }) => write!(
                f,
                "conv2d stride={stride:?} dilation={dilation:?} groups={groups}"
            )?,
        }
        for (i, o) in self.operands().iter().enumerate() {
            write!(f, "{}%{}", if i == 0 { " " } else { ", " }, o.0)?;
        }
        Ok(())
    }
}

impl fmt::Display for Graph {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for (id, n) in self.ids().zip(self.nodes()) {
            writeln!(f, "%{} = {} : {}", id.0, n.op, n.ty)?;
        }
        f.write_str("return")?;
        for (i, o) in self.outputs().iter().enumerate() {
            write!(f, "{}%{}", if i == 0 { " " } else { ", " }, o.0)?;
        }
        writeln!(f)
    }
}

#[derive(Clone, PartialEq, Eq, Debug)]
pub struct ParseError {
    pub line: usize,
    pub message: String,
}

impl fmt::Display for ParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Zeile {}: {}", self.line, self.message)
    }
}

impl std::error::Error for ParseError {}

/// Liest genau die Form, die `Display` schreibt. Leerzeilen und `#`-Kommentare sind erlaubt.
pub fn parse(text: &str) -> Result<Graph, ParseError> {
    let mut nodes = Vec::new();
    let mut outputs = None;
    let mut last = 0;
    for (i, raw) in text.lines().enumerate() {
        last = i + 1;
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let at = |message| ParseError {
            line: i + 1,
            message,
        };
        if outputs.is_some() {
            return Err(at("Text nach return".into()));
        }
        if let Some(rest) = line.strip_prefix("return") {
            outputs = Some(parse_operands(rest.trim()).map_err(at)?);
        } else {
            nodes.push(parse_node(line, nodes.len()).map_err(at)?);
        }
    }
    let outputs = outputs.ok_or(ParseError {
        line: last,
        message: "return fehlt".into(),
    })?;
    Ok(Graph::from_raw_parts(nodes, outputs))
}

type Res<T> = Result<T, String>;

fn parse_node(line: &str, index: usize) -> Res<Node> {
    let (lhs, rest) = line.split_once(" = ").ok_or("' = ' fehlt")?;
    if parse_id(lhs)?.index() != index {
        return Err(format!("{lhs} statt %{index}"));
    }
    let (body, ty) = rest.rsplit_once(" : ").ok_or("' : Typ' fehlt")?;
    let ty = parse_ty(ty)?;
    let op = parse_op(body, &ty)?;
    Ok(Node { op, ty })
}

fn parse_id(s: &str) -> Res<NodeId> {
    s.trim()
        .strip_prefix('%')
        .and_then(|d| d.parse().ok())
        .map(NodeId)
        .ok_or_else(|| format!("Knoten-ID erwartet, nicht '{s}'"))
}

fn parse_operands(s: &str) -> Res<Vec<NodeId>> {
    if s.is_empty() {
        return Ok(Vec::new());
    }
    s.split(',').map(parse_id).collect()
}

fn parse_list<T: std::str::FromStr>(s: &str) -> Res<Vec<T>> {
    let inner = s
        .strip_prefix('[')
        .and_then(|r| r.strip_suffix(']'))
        .ok_or_else(|| format!("Liste erwartet, nicht '{s}'"))?;
    if inner.trim().is_empty() {
        return Ok(Vec::new());
    }
    inner
        .split(',')
        .map(|x| {
            x.trim()
                .parse()
                .map_err(|_| format!("Zahl erwartet: '{x}'"))
        })
        .collect()
}

fn parse_ty(s: &str) -> Res<Ty> {
    let at = s.find('[').ok_or_else(|| format!("Typ erwartet: '{s}'"))?;
    let (d, shape) = s.split_at(at);
    let dtype = DType::from_name(d).ok_or_else(|| format!("Datentyp '{d}' unbekannt"))?;
    Ok(Ty::new(dtype, parse_list(shape)?))
}

/// Attribute `name=wert` in fester Reihenfolge; Listen enthalten ", " und werden als Ganzes gelesen.
struct Attrs<'a>(&'a str);

impl<'a> Attrs<'a> {
    fn raw(&mut self, name: &str) -> Res<&'a str> {
        let rest = self
            .0
            .trim_start()
            .strip_prefix(name)
            .and_then(|r| r.strip_prefix('='))
            .ok_or_else(|| format!("Attribut '{name}' fehlt"))?;
        let end = if rest.starts_with('[') {
            rest.find(']').map(|e| e + 1)
        } else {
            rest.find(' ')
        };
        let (value, rest) = rest.split_at(end.unwrap_or(rest.len()));
        self.0 = rest;
        Ok(value)
    }

    fn list<T: std::str::FromStr>(&mut self, name: &str) -> Res<Vec<T>> {
        parse_list(self.raw(name)?)
    }

    fn num<T: std::str::FromStr>(&mut self, name: &str) -> Res<T> {
        let v = self.raw(name)?;
        v.parse()
            .map_err(|_| format!("{name}: '{v}' ist ungueltig"))
    }

    fn pair(&mut self, name: &str) -> Res<[u64; 2]> {
        self.list(name)?
            .try_into()
            .map_err(|_| format!("{name}: zwei Werte erwartet"))
    }

    fn operands<const N: usize>(self) -> Res<[NodeId; N]> {
        parse_operands(self.0.trim())?
            .try_into()
            .map_err(|v: Vec<_>| format!("{N} Operanden erwartet, {} gefunden", v.len()))
    }
}

fn parse_op(s: &str, ty: &Ty) -> Res<Op> {
    let (name, rest) = s.split_once(' ').unwrap_or((s, ""));
    let mut a = Attrs(rest);
    let shape = || Shape::new(ty.shape.dims());

    if let Some(o) = UnaryOp::from_name(name) {
        let [x] = a.operands()?;
        return Ok(Op::Unary(o, x));
    }
    if let Some(o) = BinaryOp::from_name(name) {
        let [x, y] = a.operands()?;
        return Ok(Op::Binary(o, x, y));
    }
    if let Some(o) = CmpOp::from_name(name) {
        let [x, y] = a.operands()?;
        return Ok(Op::Compare(o, x, y));
    }
    if let Some(op) = ReduceOp::from_name(name) {
        let axes = a.list("axes")?.into();
        let [x] = a.operands()?;
        return Ok(Op::Reduce { op, axes, x });
    }
    let view = |v, a: Attrs<'_>| {
        let [x] = a.operands()?;
        Ok(Op::View(v, x))
    };
    match name {
        "input" => rest
            .parse()
            .map(Op::Input)
            .map_err(|_| format!("Eingabenummer erwartet, nicht '{rest}'")),
        "const" => parse_scalar(ty.dtype, rest)
            .map(Op::Const)
            .ok_or_else(|| format!("'{rest}' ist kein {}", ty.dtype)),
        "select" => {
            let [cond, t, f] = a.operands()?;
            Ok(Op::Select { cond, t, f })
        }
        "cast" => {
            let [x] = a.operands()?;
            Ok(Op::Cast(ty.dtype, x))
        }
        "reshape" => view(ViewOp::Reshape(shape()), a),
        "expand" => view(ViewOp::Expand(shape()), a),
        "permute" => {
            let p = a.list("perm")?.into();
            view(ViewOp::Permute(p), a)
        }
        "pad" => {
            let (lo, hi) = (a.list("lo")?.into(), a.list("hi")?.into());
            let v = a.raw("value")?;
            let value =
                parse_scalar(ty.dtype, v).ok_or_else(|| format!("'{v}' ist kein {}", ty.dtype))?;
            view(ViewOp::Pad { lo, hi, value }, a)
        }
        "slice" => {
            let v = ViewOp::Slice {
                start: a.list("start")?.into(),
                len: a.list("len")?.into(),
                step: a.list("step")?.into(),
            };
            view(v, a)
        }
        "window" => {
            let v = ViewOp::Window {
                axis: a.num("axis")?,
                size: a.num("size")?,
                stride: a.num("stride")?,
                dilation: a.num("dilation")?,
            };
            view(v, a)
        }
        "gather" => {
            let axis = a.num("axis")?;
            let [data, index] = a.operands()?;
            Ok(Op::Gather { data, axis, index })
        }
        "matmul" => {
            let [a, b] = a.operands()?;
            Ok(Op::Composite(Composite::MatMul { a, b }))
        }
        "conv2d" => {
            let (stride, dilation) = (a.pair("stride")?, a.pair("dilation")?);
            let groups = a.num("groups")?;
            let [x, w] = a.operands()?;
            Ok(Op::Composite(Composite::Conv2d {
                x,
                w,
                stride,
                dilation,
                groups,
            }))
        }
        _ => Err(format!("Operation '{name}' unbekannt")),
    }
}
