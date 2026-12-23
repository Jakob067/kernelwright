//! Zufallsgraphen. Gleicher Seed, gleicher Graph und gleiche Eingaben.

use crate::case::Case;
use crate::rng::Rng;
use kw_interp::{Bound, Platform, Tensor, TensorError, bounds, eval};
use kw_ir::{
    BinaryOp, CmpOp, Composite, DType, FloatFormat, Graph, IrError, NodeId, Op, ReduceOp, Scalar,
    Shape, Ty, UnaryOp, ViewOp,
};

const MAX_ELEMENTS: u64 = 2048;
/// Elemente im Mul-Knoten der Zerlegung von Matmul/Conv.
const MAX_PRODUCTS: u64 = 20_000;
/// Jeder so vielte Seed enthaelt eine Reduktion ueber 2^17 bis 2^20 Elemente.
const LARGE_EVERY: u64 = 250;
const LARGE: u64 = 1 << 15;

struct Gen {
    rng: Rng,
    graph: Graph,
    inputs: Vec<Tensor>,
    /// Dieser Graph bekommt NaN, inf, -0.0, Subnormale und Extremwerte in die Eingaben.
    special: bool,
}

pub fn generate(seed: u64) -> Result<Case, String> {
    let mut rng = Rng::new(seed);
    let special = rng.chance(30);
    let mut g = Gen {
        rng,
        graph: Graph::new(),
        inputs: Vec::new(),
        special,
    };
    g.build(seed % LARGE_EVERY == LARGE_EVERY - 1)
        .map_err(|e| format!("Generator, Seed {seed}: {e}"))?;
    Ok(Case {
        graph: g.graph,
        inputs: g.inputs,
    })
}

/// Jeder dieser Fehler ist ein Fehler des Generators und bricht den Lauf ab.
#[derive(Debug)]
enum GenError {
    Ir(IrError),
    Tensor(TensorError),
}

impl std::fmt::Display for GenError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Ir(e) => write!(f, "{e}"),
            Self::Tensor(e) => write!(f, "{e}"),
        }
    }
}

impl From<IrError> for GenError {
    fn from(e: IrError) -> Self {
        Self::Ir(e)
    }
}

impl From<TensorError> for GenError {
    fn from(e: TensorError) -> Self {
        Self::Tensor(e)
    }
}

type Res<T> = Result<T, GenError>;

impl Gen {
    fn build(&mut self, large: bool) -> Res<()> {
        if large {
            self.large_reduction()?;
        } else {
            let dtype = self.dtype();
            let shape = self.shape();
            self.input(Ty::new(dtype, shape))?;
        }
        let target = self.graph.nodes().len() + self.rng.range(1, 14) as usize;
        let mut attempts = 0;
        while self.graph.nodes().len() < target && attempts < 200 {
            attempts += 1;
            self.step()?;
        }
        let mut used = vec![false; self.graph.nodes().len()];
        for n in self.graph.nodes() {
            for o in n.op.operands() {
                used[o.index()] = true;
            }
        }
        let sinks = self.graph.ids().filter(|i| !used[i.index()]).collect();
        self.graph.set_outputs(sinks)?;
        Ok(())
    }

    fn large_reduction(&mut self) -> Res<()> {
        let n = 1 << self.rng.range(17, 20);
        let dims = match self.rng.below(3) {
            0 => vec![n],
            1 => vec![2, n / 2],
            _ => vec![n / 4, 4],
        };
        let mut axis = u8::from(dims[0] == 2);
        let rank = dims.len();
        let dtype = [DType::F32, DType::F32, DType::BF16, DType::I32][self.rng.below(4) as usize];
        let mut x = self.input(Ty::new(dtype, dims))?;
        if rank == 2 && self.rng.chance(50) {
            let swap = ViewOp::Permute([1, 0].into());
            x = self.graph.add(Op::View(swap, x))?;
            axis = 1 - axis;
        }
        let op = [ReduceOp::Sum, ReduceOp::Sum, ReduceOp::Max][self.rng.below(3) as usize];
        let axes = [axis].into();
        self.graph.add(Op::Reduce { op, axes, x })?;
        Ok(())
    }

    fn dtype(&mut self) -> DType {
        use DType::{BF16, Bool, F16, F32, I32, I64};
        [
            F32, F32, F32, F32, F32, F16, F16, BF16, BF16, I32, I64, Bool,
        ][self.rng.below(12) as usize]
    }

    fn dim(&mut self) -> u64 {
        if self.rng.chance(3) {
            return 0;
        }
        [1, 1, 2, 2, 3, 3, 4, 5, 7, 8][self.rng.below(10) as usize]
    }

    fn shape(&mut self) -> Vec<u64> {
        let rank = [0, 1, 1, 2, 2, 2, 3, 3, 4][self.rng.below(9) as usize];
        (0..rank).map(|_| self.dim()).collect()
    }

    fn input(&mut self, ty: Ty) -> Res<NodeId> {
        let mode = self.rng.below(4);
        let data = (0..ty.shape.numel())
            .map(|_| self.value(ty.dtype, mode))
            .collect();
        self.input_with(ty, data)
    }

    fn input_with(&mut self, ty: Ty, data: Vec<Scalar>) -> Res<NodeId> {
        let id = self.graph.input(ty.clone())?;
        self.inputs.push(Tensor::new(ty, data)?);
        Ok(id)
    }

    fn value(&mut self, d: DType, mode: u64) -> Scalar {
        let r = &mut self.rng;
        match d {
            DType::Bool => return Scalar::Bool(r.chance(50)),
            DType::I32 | DType::I64 => {
                let x = if self.special && r.chance(10) {
                    [
                        i64::MAX,
                        i64::MIN,
                        1 << 31,
                        (1 << 24) + 1,
                        -(1 << 53) - 1,
                        0,
                    ][r.below(6) as usize]
                } else {
                    r.below(21) as i64 - 10
                };
                return if d == DType::I32 {
                    Scalar::I32(x as i32)
                } else {
                    Scalar::I64(x)
                };
            }
            DType::F16 | DType::BF16 | DType::F32 => {}
        }
        if self.special && r.chance(8) {
            return special(d, r.below(10), r.bits());
        }
        let sign = if r.chance(50) { -1.0 } else { 1.0 };
        let x = match mode {
            // Kleine ganze Zahlen erzwingen Gleichstaende in Vergleich und max.
            0 => r.below(9) as f64 - 4.0,
            1 => sign * r.unit() * 4.0,
            2 => 0.1 + r.unit() * 3.0,
            _ => sign * (r.unit() * 24.0 - 12.0).exp2(),
        };
        Scalar::from_f64(d, x).unwrap_or(Scalar::Bool(false))
    }

    /// Knoten, mit denen weitergerechnet wird. Riesige Tensoren sind nur fuer grosse Reduktionen da:
    /// elementweise Ketten darauf pruefen nichts Neues, wuerden aber jede Elementstatistik bestimmen.
    fn pool(&self) -> Vec<NodeId> {
        let small = |i: &NodeId| self.graph.ty(*i).shape.numel() < LARGE;
        self.graph.ids().filter(small).collect()
    }

    fn any(&mut self) -> NodeId {
        // Juengere Knoten bevorzugen, damit tiefe Graphen entstehen.
        let pool = self.pool();
        let recent = pool.len().saturating_sub(3);
        let from = if self.rng.chance(60) { recent } else { 0 };
        // Nie leer: der erste Knoten bzw. das Ergebnis der grossen Reduktion ist immer klein.
        self.rng.pick(&pool[from..]).copied().unwrap_or(NodeId(0))
    }

    fn any_where(&mut self, f: impl Fn(&Ty) -> bool) -> Option<NodeId> {
        let first = self.any();
        if f(self.graph.ty(first)) {
            return Some(first);
        }
        let all: Vec<NodeId> = self.graph.ids().filter(|&i| f(self.graph.ty(i))).collect();
        self.rng.pick(&all).copied()
    }

    fn float(&mut self) -> Option<NodeId> {
        self.any_where(|t| t.dtype.is_float())
    }

    fn number(&mut self) -> Option<NodeId> {
        self.any_where(|t| t.dtype != DType::Bool)
    }

    /// Ein Knoten genau dieses Typs: vorhanden, expandierte Konstante oder neue Eingabe.
    fn of_type(&mut self, ty: &Ty) -> Res<NodeId> {
        if self.rng.chance(55)
            && let Some(x) = self.any_where(|t| t == ty)
        {
            return Ok(x);
        }
        if self.rng.chance(40) {
            let mode = self.rng.below(4);
            let c = self.value(ty.dtype, mode);
            let c = self.graph.add(Op::Const(c))?;
            let ones = Shape::new(vec![1; ty.shape.rank()]);
            let c = self.graph.add(Op::View(ViewOp::Reshape(ones), c))?;
            let v = ViewOp::Expand(ty.shape.clone());
            return Ok(self.graph.add(Op::View(v, c))?);
        }
        self.input(ty.clone())
    }

    /// Haengt hoechstens eine zufaellige Operation (samt noetiger Hilfsknoten) an.
    fn step(&mut self) -> Res<()> {
        match self.rng.below(100) {
            0..18 => self.unary(),
            18..42 => self.binary(),
            42..49 => self.compare(),
            49..55 => self.select(),
            55..62 => self.cast(),
            62..72 => self.reduce(),
            72..90 => self.view(),
            90..94 => self.gather(),
            94..97 => self.matmul(),
            _ => self.conv2d(),
        }
    }

    fn unary(&mut self) -> Res<()> {
        let Some(&op) = self.rng.pick(UnaryOp::ALL) else {
            return Ok(());
        };
        let x = match op {
            UnaryOp::Not => self.any_where(|t| t.dtype == DType::Bool),
            UnaryOp::Neg | UnaryOp::Abs => self.number(),
            _ => self.float(),
        };
        let Some(mut x) = x else { return Ok(()) };
        // Sonst bestuenden tiefe Graphen fast nur aus NaN.
        if matches!(op, UnaryOp::Log | UnaryOp::Sqrt) && self.rng.chance(75) {
            x = self.graph.add(Op::Unary(UnaryOp::Abs, x))?;
        }
        self.graph.add(Op::Unary(op, x))?;
        Ok(())
    }

    fn binary(&mut self) -> Res<()> {
        let Some(&op) = self.rng.pick(BinaryOp::ALL) else {
            return Ok(());
        };
        let x = match op {
            BinaryOp::And | BinaryOp::Or => self.any_where(|t| t.dtype == DType::Bool),
            BinaryOp::Div | BinaryOp::Rem | BinaryOp::Pow => self.float(),
            _ => self.number(),
        };
        let Some(mut x) = x else { return Ok(()) };
        if op == BinaryOp::Pow && self.rng.chance(75) {
            x = self.graph.add(Op::Unary(UnaryOp::Abs, x))?;
        }
        let ty = self.graph.ty(x).clone();
        let y = self.of_type(&ty)?;
        let (x, y) = if self.rng.chance(50) { (x, y) } else { (y, x) };
        self.graph.add(Op::Binary(op, x, y))?;
        Ok(())
    }

    fn compare(&mut self) -> Res<()> {
        let Some(&op) = self.rng.pick(CmpOp::ALL) else {
            return Ok(());
        };
        let x = if matches!(op, CmpOp::Eq | CmpOp::Ne) {
            Some(self.any())
        } else {
            self.number()
        };
        let Some(x) = x else { return Ok(()) };
        let ty = self.graph.ty(x).clone();
        let y = self.of_type(&ty)?;
        self.graph.add(Op::Compare(op, x, y))?;
        Ok(())
    }

    fn select(&mut self) -> Res<()> {
        let t = self.any();
        let ty = self.graph.ty(t).clone();
        let f = self.of_type(&ty)?;
        let cond = self.of_type(&Ty {
            dtype: DType::Bool,
            shape: ty.shape,
        })?;
        self.graph.add(Op::Select { cond, t, f })?;
        Ok(())
    }

    fn cast(&mut self) -> Res<()> {
        let x = self.any();
        let to = self.dtype();
        // Ausserhalb des Zielbereichs ist float -> int nicht spezifiziert, torch-CPU liefert dort
        // plattformabhaengige Werte. Solche Graphen testen nichts.
        if to.is_int() && self.graph.ty(x).dtype.is_float() {
            let op = Op::Cast(to, x);
            let mut probe = self.graph.clone();
            let id = probe.add(op)?;
            probe.set_outputs(vec![id])?;
            let defined = eval(&probe, &self.inputs)
                .and_then(|v| bounds(&probe, &v, Platform::TorchCpu))
                .is_ok_and(|b| b[id.index()].iter().all(|b| *b != Bound::Unknown));
            if !defined {
                return Ok(());
            }
        }
        self.graph.add(Op::Cast(to, x))?;
        Ok(())
    }

    fn reduce(&mut self) -> Res<()> {
        let Some(&op) = self.rng.pick(ReduceOp::ALL) else {
            return Ok(());
        };
        let Some(x) = self.any_where(|t| t.dtype != DType::Bool && t.shape.rank() > 0) else {
            return Ok(());
        };
        let dims = self.graph.dims(x).to_vec();
        let mut axes: Vec<u8> = (0..dims.len() as u8)
            .filter(|_| self.rng.chance(50))
            .collect();
        if axes.is_empty() {
            axes.push(self.rng.below(dims.len() as u64) as u8);
        }
        if op == ReduceOp::Max {
            axes.retain(|&a| dims[usize::from(a)] > 0);
            if axes.is_empty() {
                return Ok(());
            }
        }
        let axes = axes.into();
        self.graph.add(Op::Reduce { op, axes, x })?;
        Ok(())
    }

    fn view(&mut self) -> Res<()> {
        let x = self.any();
        let ty = self.graph.ty(x).clone();
        let dims = ty.shape.dims().to_vec();
        let rank = dims.len();
        let v = match self.rng.below(6) {
            0 => ViewOp::Reshape(Shape::new(self.refactor(&dims))),
            1 => {
                let mut p: Vec<u8> = (0..rank as u8).collect();
                for i in (1..rank).rev() {
                    p.swap(i, self.rng.below(i as u64 + 1) as usize);
                }
                ViewOp::Permute(p.into())
            }
            2 => {
                let to: Vec<u64> = dims
                    .iter()
                    .map(|&d| if d == 1 { self.dim() } else { d })
                    .collect();
                ViewOp::Expand(Shape::new(to))
            }
            3 => ViewOp::Pad {
                lo: (0..rank).map(|_| self.rng.below(3)).collect(),
                hi: (0..rank).map(|_| self.rng.below(3)).collect(),
                value: self.value(ty.dtype, 0),
            },
            4 => {
                let (mut start, mut len, mut step) = (vec![], vec![], vec![]);
                for &d in &dims {
                    let a = self.rng.range(0, d);
                    let s = self.rng.range(1, 3);
                    let max = (d - a).div_ceil(s);
                    start.push(a);
                    step.push(s);
                    len.push(if max > 0 && self.rng.chance(95) {
                        self.rng.range(1, max)
                    } else {
                        0
                    });
                }
                ViewOp::Slice {
                    start: start.into(),
                    len: len.into(),
                    step: step.into(),
                }
            }
            _ => {
                let Some(axis) = (0..rank).find(|&a| dims[a] > 0 && self.rng.chance(60)) else {
                    return Ok(());
                };
                let dilation = self.rng.range(1, 2);
                ViewOp::Window {
                    axis: axis as u8,
                    size: self.rng.range(1, (dims[axis] - 1) / dilation + 1),
                    stride: self.rng.range(1, 3),
                    dilation,
                }
            }
        };
        let op = Op::View(v, x);
        if self.graph.infer(&op)?.shape.numel() <= MAX_ELEMENTS.max(ty.shape.numel()) {
            self.graph.add(op)?;
        }
        Ok(())
    }

    /// Andere Shape mit gleicher Elementzahl: Achsen verschmelzen, teilen, Einsen einstreuen.
    fn refactor(&mut self, dims: &[u64]) -> Vec<u64> {
        let mut out: Vec<u64> = Vec::new();
        for &d in dims {
            match out.last_mut() {
                Some(l) if self.rng.chance(40) => *l *= d,
                _ => out.push(d),
            }
            let l = out.len() - 1;
            if let Some(f) = [2, 3, 5]
                .into_iter()
                .find(|f| out[l] > *f && out[l].is_multiple_of(*f))
                && self.rng.chance(30)
            {
                out[l] /= f;
                out.push(f);
            }
            if self.rng.chance(15) {
                out.push(1);
            }
        }
        out
    }

    fn gather(&mut self) -> Res<()> {
        let Some(data) = self.any_where(|t| t.shape.dims().iter().any(|&d| d > 0)) else {
            return Ok(());
        };
        let dims = self.graph.dims(data).to_vec();
        let Some(axis) = (0..dims.len()).find(|&a| dims[a] > 0) else {
            return Ok(());
        };
        let dtype = if self.rng.chance(50) {
            DType::I32
        } else {
            DType::I64
        };
        let shape: Vec<u64> = (0..self.rng.below(3)).map(|_| self.dim()).collect();
        let ty = Ty::new(dtype, shape);
        let values = (0..ty.shape.numel())
            .map(|_| match (dtype, self.rng.below(dims[axis])) {
                (DType::I32, k) => Scalar::I32(k as i32),
                (_, k) => Scalar::I64(k as i64),
            })
            .collect();
        let rest: u64 = dims.iter().product::<u64>() / dims[axis];
        if rest * ty.shape.numel() > MAX_ELEMENTS {
            return Ok(());
        }
        let index = self.input_with(ty, values)?;
        let axis = axis as u8;
        self.graph.add(Op::Gather { data, axis, index })?;
        Ok(())
    }

    fn matmul(&mut self) -> Res<()> {
        let Some(a) = self.any_where(|t| t.dtype.is_float() && t.shape.rank() >= 2) else {
            return Ok(());
        };
        let ty = self.graph.ty(a).clone();
        let mut dims = ty.shape.dims().to_vec();
        let r = dims.len();
        let n = self.dim();
        if ty.shape.numel().saturating_mul(n) > MAX_PRODUCTS {
            return Ok(());
        }
        dims[r - 2] = dims[r - 1];
        dims[r - 1] = n;
        let b = self.of_type(&Ty::new(ty.dtype, dims))?;
        self.graph.add(Op::Composite(Composite::MatMul { a, b }))?;
        Ok(())
    }

    fn conv2d(&mut self) -> Res<()> {
        let ok = |t: &Ty| {
            t.dtype.is_float() && t.shape.rank() == 4 && t.shape.dims().iter().all(|&d| d > 0)
        };
        let x = if self.rng.chance(50) {
            self.any_where(ok)
        } else {
            None
        };
        let x = match x {
            Some(x) => x,
            None => {
                let dtype =
                    [DType::F32, DType::F32, DType::F16, DType::BF16][self.rng.below(4) as usize];
                let dims = [
                    self.rng.range(1, 2),
                    self.rng.range(1, 4),
                    self.rng.range(1, 8),
                    self.rng.range(1, 8),
                ];
                self.input(Ty::new(dtype, dims))?
            }
        };
        // Oft mit Rand, oft mehrere Faltungen mit verschiedenem Rand auf demselben Tensor.
        let uses = if self.rng.chance(30) { 2 } else { 1 };
        for _ in 0..uses {
            let x = if self.rng.chance(60) {
                self.margin(x)?
            } else {
                x
            };
            self.convolve(x)?;
        }
        Ok(())
    }

    /// Rand um die raeumlichen Achsen, meist Nullen.
    fn margin(&mut self, x: NodeId) -> Res<NodeId> {
        let dtype = self.graph.ty(x).dtype;
        let value = match Scalar::from_f64(dtype, 0.0) {
            Some(zero) if self.rng.chance(80) => zero,
            _ => self.value(dtype, 0),
        };
        let mut side = || [0, 0, self.rng.below(3), self.rng.below(3)].into();
        let (lo, hi) = (side(), side());
        Ok(self.graph.add(Op::View(ViewOp::Pad { lo, hi, value }, x))?)
    }

    fn convolve(&mut self, x: NodeId) -> Res<()> {
        let ty = self.graph.ty(x).clone();
        let d = ty.shape.dims();
        let groups = if self.rng.chance(40) { d[1] } else { 1 };
        let dilation = [self.rng.range(1, 2), self.rng.range(1, 2)];
        let stride = [self.rng.range(1, 2), self.rng.range(1, 2)];
        let kh = self.rng.range(1, ((d[2] - 1) / dilation[0] + 1).min(3));
        let kv = self.rng.range(1, ((d[3] - 1) / dilation[1] + 1).min(3));
        let o = groups * self.rng.range(1, 2);
        let w = Ty::new(ty.dtype, [o, d[1] / groups, kh, kv]);
        if d[0] * d[2] * d[3] * w.shape.numel() > MAX_PRODUCTS {
            return Ok(());
        }
        let w = self.of_type(&w)?;
        self.graph.add(Op::Composite(Composite::Conv2d {
            x,
            w,
            stride,
            dilation,
            groups,
        }))?;
        Ok(())
    }
}

fn special(d: DType, which: u64, noise: u64) -> Scalar {
    let f = d.float_format().unwrap_or(FloatFormat::F32);
    let max = f.overflow_threshold() * (1.0 - 2.0 * f.unit_roundoff());
    let tiny = f.ulp(0.0);
    let x = match which {
        0 | 1 => f64::NAN,
        2 => f64::INFINITY,
        3 => f64::NEG_INFINITY,
        4 | 5 => -0.0,
        6 => 0.0,
        7 => max,
        8 => -max,
        _ => tiny * (1 + noise % 1000) as f64,
    };
    Scalar::from_f64(d, x).unwrap_or(Scalar::Bool(false))
}

#[cfg(test)]
mod tests {
    use super::*;
    use kw_ir::{parse, verify};
    use std::collections::HashSet;

    #[test]
    fn deterministic_valid_and_round_trips() {
        for seed in 0..1000 {
            let c = generate(seed).unwrap();
            assert_eq!(c, generate(seed).unwrap());
            verify(&c.graph).unwrap();
            assert_eq!(parse(&c.graph.to_string()).unwrap(), c.graph);
            assert_eq!(Case::from_text(&c.to_text()).unwrap(), c);
            eval(&c.graph, &c.inputs).unwrap();
        }
    }

    /// Ohne diese Abdeckung waere das Gate A eine leere Aussage.
    #[test]
    fn reaches_every_operation_dtype_and_edge_shape() {
        let (mut ops, mut dtypes) = (HashSet::new(), HashSet::new());
        let (mut empty, mut unit, mut scalar, mut large) = (0, 0, 0, 0);
        for seed in 0..2000 {
            let g = generate(seed).unwrap().graph;
            for n in g.nodes() {
                ops.insert(n.op.to_string().split(' ').next().unwrap().to_owned());
                dtypes.insert(n.ty.dtype);
                empty += u64::from(n.ty.shape.numel() == 0);
                unit += u64::from(n.ty.shape.dims().contains(&1));
                scalar += u64::from(n.ty.shape.rank() == 0);
                large += u64::from(n.ty.shape.numel() >= 1 << 17);
            }
        }
        assert_eq!(dtypes.len(), DType::ALL.len());
        // input const select cast 6 Views gather matmul conv2d
        let named = UnaryOp::ALL.len() + BinaryOp::ALL.len() + CmpOp::ALL.len();
        assert_eq!(ops.len(), named + ReduceOp::ALL.len() + 13, "{ops:?}");
        assert!(empty > 50 && unit > 500 && scalar > 100 && large >= 8);
    }

    /// `layout` haengt an Raendern und an mehreren Faltungen auf demselben Tensor. Vor dieser
    /// Pruefung lagen nur 3 von 544 Faltungen hinter einem Rand.
    #[test]
    fn reaches_convolutions_with_shared_margins() {
        let (mut padded, mut shared) = (0, 0);
        for seed in 0..2000 {
            let g = generate(seed).unwrap().graph;
            let mut sources = HashSet::new();
            for n in g.nodes() {
                let Op::Composite(Composite::Conv2d { x, .. }) = n.op else {
                    continue;
                };
                let source = match &g.node(x).op {
                    Op::View(ViewOp::Pad { .. }, y) => {
                        padded += 1;
                        *y
                    }
                    _ => x,
                };
                shared += u64::from(!sources.insert(source));
            }
        }
        assert!(padded > 100 && shared > 50, "{padded} {shared}");
    }
}
