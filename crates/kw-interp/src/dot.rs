//! Matmul und Conv ohne Zwischenspeicher. Die Zerlegung enthaelt jedes Produkt als Element; bei
//! Kerneln echter Modelle waeren das Gigabytes. Alles bis zu den Operanden der Multiplikation rechnet
//! die Zerlegung selbst, nur Multiplizieren und Summieren laufen hier je Ausgabeelement.

use crate::eval::Res;
use crate::index::unravel;
use kw_ir::{BinaryOp, Composite, DType, Graph, IrError, NodeId, Op, Ty, ViewOp};
use kw_ir::{extract, lower_composite};
use std::num::NonZero;

pub(crate) struct Dot {
    /// Eingaben: die Operanden des Composite. Ausgaben: beide Faktoren, noch nicht wiederholt.
    pub factors: Graph,
    /// Faktoren in f32, falls sie schmal sind.
    pub widen: bool,
    /// Schritt je Achse des Produkts in den Faktoren; 0, wo wiederholt wird.
    strides: [Vec<usize>; 2],
    full: Vec<u64>,
    axes: Vec<usize>,
}

fn unexpected() -> IrError {
    IrError::DTypeNotAllowed {
        op: "Zerlegung ohne Summe von Produkten",
        dtype: DType::F32,
    }
}

impl Dot {
    pub fn new(c: &Composite, [a, b]: [&Ty; 2]) -> Res<Self> {
        let mut g = Graph::new();
        let inputs = [g.input(a.clone())?, g.input(b.clone())?];
        let c = with_operands(c, inputs);
        lower_composite(&mut g, &c)?;
        let sum = g.nodes().iter().find_map(|n| match &n.op {
            Op::Reduce { axes, x, .. } => Some((axes, *x)),
            _ => None,
        });
        let Some((axes, product)) = sum else {
            return Err(unexpected().into());
        };
        let Op::Binary(BinaryOp::Mul, x, y) = g.node(product).op else {
            return Err(unexpected().into());
        };
        let mut widen = false;
        let mut factor = |mut n: NodeId| {
            if let Op::Cast(DType::F32, x) = g.node(n).op {
                (widen, n) = (true, x);
            }
            match g.node(n).op {
                Op::View(ViewOp::Expand(_), x) => Ok(x),
                _ => Err(unexpected()),
            }
        };
        let factors = [factor(x)?, factor(y)?];
        let strides = factors.map(|f| {
            let dims = g.dims(f);
            let mut step = 1;
            let mut strides = vec![0; dims.len()];
            for (s, &d) in strides.iter_mut().zip(dims).rev() {
                *s = if d == 1 { 0 } else { step };
                step *= d as usize;
            }
            strides
        });
        Ok(Self {
            widen,
            strides,
            full: g.dims(product).to_vec(),
            axes: axes.iter().map(|&a| usize::from(a)).collect(),
            factors: extract(&g, &factors, |_| false)?.0,
        })
    }

    /// Ruft `f` je Ausgabeelement mit den Stellen aller Faktorpaare auf, in der Reihenfolge der
    /// Zerlegung. Viel Arbeit verteilt sich auf mehrere Kerne.
    pub fn each<T: Send>(
        &self,
        f: impl Fn(usize, &mut dyn Iterator<Item = (usize, usize)>) -> Res<T> + Sync,
    ) -> Res<Vec<T>> {
        let (kept, summed): (Vec<usize>, Vec<usize>) =
            (0..self.full.len()).partition(|a| !self.axes.contains(a));
        let dims = |axes: &[usize]| axes.iter().map(|&a| self.full[a]).collect::<Vec<u64>>();
        let (kept_dims, summed_dims) = (dims(&kept), dims(&summed));
        let place = |axes: &[usize], dims: &[u64], i: usize| {
            let at = unravel(i, dims);
            let of = |s: &[usize]| axes.iter().zip(&at).map(|(&a, &x)| s[a] * x as usize).sum();
            (of(&self.strides[0]), of(&self.strides[1]))
        };
        let count = |dims: &[u64]| dims.iter().product::<u64>() as usize;
        let terms: Vec<(usize, usize)> = (0..count(&summed_dims))
            .map(|i| place(&summed, &summed_dims, i))
            .collect();
        let one = |i: usize| {
            let (a, b) = place(&kept, &kept_dims, i);
            f(i, &mut terms.iter().map(|&(x, y)| (a + x, b + y)))
        };
        let n = count(&kept_dims);
        if n * terms.len() < 1 << 22 {
            return (0..n).map(one).collect();
        }
        // Ein paar Kerne bleiben fuer den Rest des Rechners frei.
        let threads = std::thread::available_parallelism().map_or(1, NonZero::get);
        let share = n.div_ceil((threads * 2 / 3).max(1));
        std::thread::scope(|s| {
            let one = &one;
            let starts = (0..n).step_by(share);
            let work = |from: usize| {
                s.spawn(move || {
                    (from..n.min(from + share))
                        .map(one)
                        .collect::<Res<Vec<T>>>()
                })
            };
            let running: Vec<_> = starts.map(work).collect();
            let mut out = Vec::with_capacity(n);
            for t in running {
                match t.join() {
                    Ok(r) => out.extend(r?),
                    Err(p) => std::panic::resume_unwind(p),
                }
            }
            Ok(out)
        })
    }
}

/// Auch bei `x @ x` zwei verschiedene Eingaben.
fn with_operands(c: &Composite, [a, b]: [NodeId; 2]) -> Composite {
    match *c {
        Composite::MatMul { .. } => Composite::MatMul { a, b },
        Composite::Conv2d {
            stride,
            dilation,
            groups,
            ..
        } => Composite::Conv2d {
            x: a,
            w: b,
            stride,
            dilation,
            groups,
        },
    }
}

#[cfg(test)]
mod tests {
    use crate::bounds::{bounds, contracted};
    use crate::eval::eval;
    use crate::{Platform, Tensor};
    use kw_ir::{Graph, Op, Scalar, Ty, lower_composite, parse};

    fn values(ty: &Ty, seed: u64) -> Tensor {
        let mut x = seed;
        let mut next = || {
            x = x.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            // Auch Nullen, Ueberlauf, inf und NaN.
            match x >> 58 {
                0 => 0.0,
                1 => -0.0,
                2 => f64::INFINITY,
                3 => f64::NAN,
                4 => 1e25,
                _ => (x >> 40) as f64 / f64::from(1 << 23) - 1.0,
            }
        };
        let n = ty.shape.numel();
        let data = (0..n).map(|_| Scalar::from_f64(ty.dtype, next()).unwrap());
        Tensor::new(ty.clone(), data.collect()).unwrap()
    }

    /// Stroemen und die ausgeschriebene Zerlegung liefern dieselben Werte und Schranken.
    #[test]
    fn streaming_equals_the_written_out_product() {
        for (op, ty, a, b, out) in [
            ("matmul", "f32", "2, 5, 7", "2, 7, 3", "2, 5, 3"),
            ("matmul", "f16", "9, 4", "4, 11", "9, 11"),
            ("matmul", "f32", "3, 0", "0, 2", "3, 2"),
            (
                "conv2d stride=[1, 2] dilation=[2, 1] groups=1",
                "f32",
                "2, 3, 6, 5",
                "7, 3, 3, 2",
                "2, 7, 2, 2",
            ),
            (
                "conv2d stride=[1, 1] dilation=[1, 1] groups=6",
                "bf16",
                "1, 6, 5, 5",
                "6, 1, 3, 3",
                "1, 6, 3, 3",
            ),
            (
                "conv2d stride=[2, 1] dilation=[1, 1] groups=3",
                "f16",
                "2, 6, 4, 4",
                "9, 2, 2, 2",
                "2, 9, 2, 3",
            ),
        ] {
            let text = format!(
                "%0 = input 0 : {ty}[{a}]\n%1 = input 1 : {ty}[{b}]\n%2 = {op} %0, %1 : {ty}[{out}]\nreturn %2"
            );
            let g = parse(&text).unwrap();
            let Op::Composite(c) = &g.nodes()[2].op else {
                panic!("{text}")
            };
            let mut written = Graph::new();
            for t in g.input_types() {
                written.input(t.clone()).unwrap();
            }
            let y = lower_composite(&mut written, c).unwrap();
            written.set_outputs(vec![y]).unwrap();
            for seed in 1..20 {
                let types = g.input_types();
                let inputs: Vec<Tensor> = types
                    .iter()
                    .zip(1..)
                    .map(|(t, i)| values(t, seed * 7 + i))
                    .collect();
                let (got, want) = (eval(&g, &inputs).unwrap(), eval(&written, &inputs).unwrap());
                // Tensor vergleicht Bitmuster.
                assert_eq!(got[2].data(), want[y.index()].data(), "{text}");
                for p in [Platform::TorchCpu, Platform::Metal] {
                    let got = bounds(&g, &got, p).unwrap();
                    let want = contracted(&written, &want, p).unwrap();
                    assert_eq!(got[2], want[y.index()], "{text}");
                }
            }
        }
    }
}
