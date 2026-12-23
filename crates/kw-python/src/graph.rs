use kw_ir::{
    BinaryOp, CmpOp, Composite, DType, NodeId, Op, ReduceOp, Scalar, Shape, Ty, UnaryOp, ViewOp,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

/// Graph-IR im Aufbau. Knoten sind Nummern, Datentypen und Operationen heissen wie in der Textform.
/// Typen und Formen leitet die IR her; ein Verstoss ist ein `ValueError`.
#[pyclass(subclass)]
#[derive(Default)]
pub struct Graph(pub kw_ir::Graph);

fn error(e: impl std::fmt::Display) -> PyErr {
    PyValueError::new_err(e.to_string())
}

fn dtype(name: &str) -> PyResult<DType> {
    DType::from_name(name).ok_or_else(|| error(format!("Datentyp '{name}' unbekannt")))
}

fn scalar(d: DType, value: &Bound<'_, PyAny>) -> PyResult<Scalar> {
    Ok(match d {
        DType::Bool => Scalar::Bool(value.extract()?),
        DType::I32 => Scalar::I32(value.extract()?),
        DType::I64 => Scalar::I64(value.extract()?),
        DType::F16 | DType::BF16 | DType::F32 => {
            Scalar::from_f64(d, value.extract()?).ok_or_else(|| error("keine Gleitkommazahl"))?
        }
    })
}

impl Graph {
    fn add(&mut self, op: Op) -> PyResult<u32> {
        self.0.add(op).map(|id| id.0).map_err(error)
    }

    fn view(&mut self, x: u32, v: ViewOp) -> PyResult<u32> {
        self.add(Op::View(v, NodeId(x)))
    }

    fn node(&self, x: u32) -> PyResult<&Ty> {
        let known = (x as usize) < self.0.nodes().len();
        let known = known.then(|| self.0.ty(NodeId(x)));
        known.ok_or_else(|| error(format!("Knoten %{x} unbekannt")))
    }
}

#[pymethods]
impl Graph {
    #[new]
    fn new() -> Self {
        Self::default()
    }

    fn input(&mut self, dtype_name: &str, shape: Vec<u64>) -> PyResult<u32> {
        let ty = Ty::new(dtype(dtype_name)?, shape);
        self.0.input(ty).map(|id| id.0).map_err(error)
    }

    fn constant(&mut self, dtype_name: &str, value: &Bound<'_, PyAny>) -> PyResult<u32> {
        self.add(Op::Const(scalar(dtype(dtype_name)?, value)?))
    }

    /// Unaere, binaere, Vergleichs- und Auswahloperation nach Name.
    fn elementwise(&mut self, name: &str, x: Vec<u32>) -> PyResult<u32> {
        let op = match *x.as_slice() {
            [a] => UnaryOp::from_name(name).map(|o| Op::Unary(o, NodeId(a))),
            [a, b] => {
                let (a, b) = (NodeId(a), NodeId(b));
                let compare = || CmpOp::from_name(name).map(|o| Op::Compare(o, a, b));
                let binary = BinaryOp::from_name(name).map(|o| Op::Binary(o, a, b));
                binary.or_else(compare)
            }
            [c, t, f] if name == "select" => Some(Op::Select {
                cond: NodeId(c),
                t: NodeId(t),
                f: NodeId(f),
            }),
            _ => None,
        };
        self.add(op.ok_or_else(|| error(format!("{name} mit {} Operanden", x.len())))?)
    }

    fn cast(&mut self, x: u32, dtype_name: &str) -> PyResult<u32> {
        self.add(Op::Cast(dtype(dtype_name)?, NodeId(x)))
    }

    fn reduce(&mut self, name: &str, x: u32, axes: Vec<u8>) -> PyResult<u32> {
        let op = ReduceOp::from_name(name).ok_or_else(|| error(format!("{name} unbekannt")))?;
        let axes = axes.into();
        self.add(Op::Reduce {
            op,
            axes,
            x: NodeId(x),
        })
    }

    fn reshape(&mut self, x: u32, shape: Vec<u64>) -> PyResult<u32> {
        self.view(x, ViewOp::Reshape(Shape::new(shape)))
    }

    fn expand(&mut self, x: u32, shape: Vec<u64>) -> PyResult<u32> {
        self.view(x, ViewOp::Expand(Shape::new(shape)))
    }

    fn permute(&mut self, x: u32, perm: Vec<u8>) -> PyResult<u32> {
        self.view(x, ViewOp::Permute(perm.into()))
    }

    fn slice(&mut self, x: u32, start: Vec<u64>, len: Vec<u64>, step: Vec<u64>) -> PyResult<u32> {
        let (start, len, step) = (start.into(), len.into(), step.into());
        self.view(x, ViewOp::Slice { start, len, step })
    }

    fn pad(
        &mut self,
        x: u32,
        lo: Vec<u64>,
        hi: Vec<u64>,
        value: &Bound<'_, PyAny>,
    ) -> PyResult<u32> {
        let value = scalar(self.node(x)?.dtype, value)?;
        let (lo, hi) = (lo.into(), hi.into());
        self.view(x, ViewOp::Pad { lo, hi, value })
    }

    /// Achse N -> [Fenster, size].
    fn window(&mut self, x: u32, axis: u8, size: u64, stride: u64, dilation: u64) -> PyResult<u32> {
        let window = ViewOp::Window {
            axis,
            size,
            stride,
            dilation,
        };
        self.view(x, window)
    }

    fn gather(&mut self, data: u32, axis: u8, index: u32) -> PyResult<u32> {
        let (data, index) = (NodeId(data), NodeId(index));
        self.add(Op::Gather { data, axis, index })
    }

    fn matmul(&mut self, a: u32, b: u32) -> PyResult<u32> {
        let (a, b) = (NodeId(a), NodeId(b));
        self.add(Op::Composite(Composite::MatMul { a, b }))
    }

    /// NCHW x OIHW ohne Rand.
    fn conv2d(
        &mut self,
        x: u32,
        w: u32,
        stride: [u64; 2],
        dilation: [u64; 2],
        groups: u64,
    ) -> PyResult<u32> {
        self.add(Op::Composite(Composite::Conv2d {
            x: NodeId(x),
            w: NodeId(w),
            stride,
            dilation,
            groups,
        }))
    }

    fn set_outputs(&mut self, outputs: Vec<u32>) -> PyResult<()> {
        let outputs = outputs.into_iter().map(NodeId).collect();
        self.0.set_outputs(outputs).map_err(error)
    }

    fn dtype(&self, x: u32) -> PyResult<&'static str> {
        Ok(self.node(x)?.dtype.name())
    }

    fn shape(&self, x: u32) -> PyResult<Vec<u64>> {
        Ok(self.node(x)?.shape.dims().to_vec())
    }

    fn __str__(&self) -> String {
        self.0.to_string()
    }
}
