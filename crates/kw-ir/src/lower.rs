use crate::graph::{Graph, IrError};
use crate::op::{BinaryOp, Composite, NodeId, Op, ReduceOp, ViewOp};
use crate::types::{DType, Shape};

/// Definition von `Composite` ueber Grundoperationen. Vorbedingung: `c` ist in `g` typkorrekt.
/// Nachbedingung: der Ergebnisknoten hat denselben Typ wie der Composite-Knoten.
pub fn lower_composite(g: &mut Graph, c: &Composite) -> Result<NodeId, IrError> {
    g.infer(&Op::Composite(c.clone()))?;
    match *c {
        Composite::MatMul { a, b } => matmul(g, a, b),
        Composite::Conv2d {
            x,
            w,
            stride,
            dilation,
            groups,
        } => conv2d(g, x, w, stride, dilation, groups),
    }
}

fn reshape(g: &mut Graph, x: NodeId, dims: Vec<u64>) -> Result<NodeId, IrError> {
    g.add(Op::View(ViewOp::Reshape(Shape::new(dims)), x))
}

fn expand(g: &mut Graph, x: NodeId, dims: Vec<u64>) -> Result<NodeId, IrError> {
    g.add(Op::View(ViewOp::Expand(Shape::new(dims)), x))
}

/// f16 und bf16 rechnen in f32 und runden einmal, wie jede BLAS. In f32 sind ihre Produkte exakt.
fn mul_sum(g: &mut Graph, a: NodeId, b: NodeId, axes: Box<[u8]>) -> Result<NodeId, IrError> {
    let dtype = g.ty(a).dtype;
    let op = ReduceOp::Sum;
    if !matches!(dtype, DType::F16 | DType::BF16) {
        let x = g.add(Op::Binary(BinaryOp::Mul, a, b))?;
        return g.add(Op::Reduce { op, axes, x });
    }
    let (a, b) = (
        g.add(Op::Cast(DType::F32, a))?,
        g.add(Op::Cast(DType::F32, b))?,
    );
    let x = g.add(Op::Binary(BinaryOp::Mul, a, b))?;
    let sum = g.add(Op::Reduce { op, axes, x })?;
    g.add(Op::Cast(dtype, sum))
}

fn matmul(g: &mut Graph, a: NodeId, b: NodeId) -> Result<NodeId, IrError> {
    let (da, db) = (g.dims(a).to_vec(), g.dims(b).to_vec());
    let r = da.len();
    let batch = &da[..r - 2];
    let (m, k, n) = (da[r - 2], da[r - 1], db[r - 1]);
    let full = [batch, &[m, n, k]].concat();

    let a = reshape(g, a, [batch, &[m, 1, k]].concat())?;
    let a = expand(g, a, full.clone())?;

    let mut perm: Vec<u8> = (0..r as u8).collect();
    perm.swap(r - 2, r - 1);
    let b = g.add(Op::View(ViewOp::Permute(perm.into()), b))?;
    let b = reshape(g, b, [batch, &[1, n, k]].concat())?;
    let b = expand(g, b, full)?;
    mul_sum(g, a, b, [r as u8].into())
}

fn conv2d(
    g: &mut Graph,
    x: NodeId,
    w: NodeId,
    stride: [u64; 2],
    dilation: [u64; 2],
    groups: u64,
) -> Result<NodeId, IrError> {
    let (dx, dw) = (g.dims(x).to_vec(), g.dims(w).to_vec());
    let (n, h, v) = (dx[0], dx[2], dx[3]);
    let (o, i, kh, kv) = (dw[0], dw[1], dw[2], dw[3]);
    let og = o / groups;

    let window = |axis, size, d: usize| ViewOp::Window {
        axis,
        size,
        stride: stride[d],
        dilation: dilation[d],
    };
    let x = reshape(g, x, vec![n, groups, i, h, v])?;
    let x = g.add(Op::View(window(3, kh, 0), x))?;
    let x = g.add(Op::View(window(5, kv, 1), x))?;
    // [N, G, I, OH, KH, OV, KV] -> [N, G, OH, OV, I, KH, KV]
    let x = g.add(Op::View(ViewOp::Permute([0, 1, 3, 5, 2, 4, 6].into()), x))?;
    let (oh, ov) = (g.dims(x)[2], g.dims(x)[3]);
    let x = reshape(g, x, vec![n, groups, 1, oh, ov, i, kh, kv])?;
    let w = reshape(g, w, vec![1, groups, og, 1, 1, i, kh, kv])?;
    let full = vec![n, groups, og, oh, ov, i, kh, kv];
    let x = expand(g, x, full.clone())?;
    let w = expand(g, w, full)?;
    let y = mul_sum(g, x, w, [5, 6, 7].into())?;
    reshape(g, y, vec![n, o, oh, ov])
}
