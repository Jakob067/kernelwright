//! Naiver Kernel fuer einen Knoten: eine sequenzielle Schleife je Ausgabeachse, Views werden zu
//! Indexarithmetik.

use crate::program::LowerError;
use kw_ir::loops::{Acc, AccId, Exec, Ix, Kernel, Mem, MemId, Stmt, Val, ValId, VarId};
use kw_ir::{BinaryOp, DType, Graph, NodeId, Op, ReduceOp, Scalar, ViewOp};
use std::collections::{HashMap, HashSet};

type Res<T> = Result<T, LowerError>;

/// Kernel und die Quellknoten seiner lesbaren Parameter; der letzte Parameter ist die Ausgabe.
pub struct Lowered {
    pub kernel: Kernel,
    pub sources: Vec<NodeId>,
}

pub struct Region<'a> {
    pub graph: &'a Graph,
    pub inline: &'a HashSet<NodeId>,
}

impl Region<'_> {
    /// Liegt der Knoten in einem Puffer, wenn ihn ein anderer Kernel liest?
    pub fn is_buffer(&self, n: NodeId) -> bool {
        match self.graph.node(n).op {
            Op::Input(_) => true,
            Op::Const(_) | Op::View(..) => false,
            _ => !self.inline.contains(&n),
        }
    }

    /// Schreibt `root` in einen eigenen Puffer. `copy`: der Wert steht schon in einem Puffer oder
    /// braucht keinen (View, Konstante); sonst wird `root` hier berechnet.
    /// Vorbedingung: `root` hat mindestens ein Element.
    pub fn kernel(&self, root: NodeId, copy: bool) -> Res<Lowered> {
        let mut b = Builder {
            r: self,
            k: Kernel::default(),
            sources: Vec::new(),
            frames: Vec::new(),
        };
        let ty = self.graph.ty(root);
        let mut loops = Vec::new();
        let mut at = Vec::new();
        for &d in ty.shape.dims() {
            at.push(if d == 1 {
                Ix::constant(0)
            } else {
                loops.push(b.var(int(d)?));
                Ix::var(loops[loops.len() - 1])
            });
        }
        let mut body = b.scoped(|b| {
            let val = if copy {
                b.emit(root, &at)?
            } else {
                b.compute(root, &at)?
            };
            let to = b.flat(&at, ty.shape.dims())?;
            let mem = b.mem(ty.dtype, ty.shape.numel(), true)?;
            b.push(Stmt::Store { mem, at: to, val });
            Ok(())
        })?;
        for var in loops.into_iter().rev() {
            body = vec![Stmt::Loop {
                var,
                exec: Exec::Seq,
                carries: Vec::new(),
                body,
            }];
        }
        b.k.body = body;
        Ok(Lowered {
            kernel: b.k,
            sources: b.sources,
        })
    }
}

/// Laengere Reduktionen werden in Bloecke geteilt. Jede Zwischensumme rundet; bei Bloecken nahe
/// Wurzel(n) sind es je Element hoechstens 3*Wurzel(n) Rundungen statt n - 1, D8 erlaubt
/// 4*Wurzel(n). Eine durchlaufende f32-Summe kann die Schranke ab n = 18 verletzen.
pub(crate) fn block_size(n: i64) -> Option<i64> {
    (n > 16).then(|| 1 << n.ilog2().div_ceil(2))
}

fn neutral(a: Acc) -> Res<Scalar> {
    a.neutral().ok_or(LowerError::NoNeutral(a))
}

fn int(x: u64) -> Res<i64> {
    i64::try_from(x).map_err(|_| LowerError::TooLarge(x))
}

fn strides(dims: &[u64]) -> Vec<i64> {
    let mut s = vec![1; dims.len()];
    for i in (1..dims.len()).rev() {
        s[i - 1] = s[i] * dims[i] as i64;
    }
    s
}

/// Offener Rumpf mit den dort schon berechneten Werten.
#[derive(Default)]
struct Frame {
    body: Vec<Stmt>,
    values: HashMap<Val, ValId>,
}

struct Builder<'a> {
    r: &'a Region<'a>,
    k: Kernel,
    sources: Vec<NodeId>,
    frames: Vec<Frame>,
}

impl Builder<'_> {
    fn push(&mut self, s: Stmt) {
        if let Some(f) = self.frames.last_mut() {
            f.body.push(s);
        }
    }

    fn scoped(&mut self, f: impl FnOnce(&mut Self) -> Res<()>) -> Res<Vec<Stmt>> {
        self.frames.push(Frame::default());
        let r = f(self);
        let frame = self.frames.pop().unwrap_or_default();
        r.map(|()| frame.body)
    }

    fn var(&mut self, extent: i64) -> VarId {
        self.k.vars.push(extent);
        VarId(self.k.vars.len() as u32 - 1)
    }

    fn mem(&mut self, dtype: DType, len: u64, writable: bool) -> Res<MemId> {
        self.k.mems.push(Mem {
            dtype,
            len: int(len)?,
            writable,
        });
        Ok(MemId(self.k.mems.len() as u32 - 1))
    }

    /// Definiert einen Wert; gleiche Werte im selben oder einem aeusseren Rumpf werden geteilt.
    fn def(&mut self, v: Val) -> Res<ValId> {
        if let Some(&id) = self.frames.iter().find_map(|f| f.values.get(&v)) {
            return Ok(id);
        }
        let dtype = self.dtype(&v);
        let id = ValId(self.k.vals.len() as u32);
        self.k.vals.push((v.clone(), dtype));
        self.push(Stmt::Def(id));
        if let Some(f) = self.frames.last_mut() {
            f.values.insert(v, id);
        }
        Ok(id)
    }

    /// Nur die Ableitung; ob die Operanden erlaubt sind, prueft der Verifier.
    fn dtype(&self, v: &Val) -> DType {
        let of = |x: &ValId| self.k.vals[x.index()].1;
        match v {
            Val::Const(s) => s.dtype(),
            Val::Load { mem, .. } => self.k.mems[mem.index()].dtype,
            Val::Inside { .. } | Val::Compare(..) => DType::Bool,
            Val::Unary(_, a) | Val::Binary(_, a, _) | Val::Select(_, a, _) => of(a),
            Val::Cast(d, _) => *d,
            Val::Acc(a) => self.k.accs[a.index()].dtype,
        }
    }

    fn flat(&self, at: &[Ix], dims: &[u64]) -> Res<Ix> {
        Ok(Ix::sum(at.iter().zip(strides(dims)), 0, &self.k))
    }

    fn load(&mut self, n: NodeId, at: &[Ix]) -> Res<ValId> {
        let ty = self.r.graph.ty(n);
        let at = self.flat(at, ty.shape.dims())?;
        let mem = match self.sources.iter().position(|&s| s == n) {
            Some(i) => MemId(i as u32),
            None => {
                self.sources.push(n);
                self.mem(ty.dtype, ty.shape.numel(), false)?
            }
        };
        self.def(Val::Load { mem, at })
    }

    /// Element `at` des Knotens: geladen, wenn er in einem Puffer liegt, sonst hier berechnet.
    fn emit(&mut self, n: NodeId, at: &[Ix]) -> Res<ValId> {
        if self.r.is_buffer(n) {
            self.load(n, at)
        } else {
            self.compute(n, at)
        }
    }

    fn compute(&mut self, n: NodeId, at: &[Ix]) -> Res<ValId> {
        let v = match &self.r.graph.node(n).op {
            Op::Input(_) => return Err(LowerError::ComputedInput(n)),
            Op::Const(s) => Val::Const(*s),
            Op::Unary(o, x) => Val::Unary(*o, self.emit(*x, at)?),
            Op::Binary(o, x, y) => Val::Binary(*o, self.emit(*x, at)?, self.emit(*y, at)?),
            Op::Compare(o, x, y) => Val::Compare(*o, self.emit(*x, at)?, self.emit(*y, at)?),
            Op::Select { cond, t, f } => Val::Select(
                self.emit(*cond, at)?,
                self.emit(*t, at)?,
                self.emit(*f, at)?,
            ),
            Op::Cast(d, x) => Val::Cast(*d, self.emit(*x, at)?),
            Op::View(v, x) => return self.view(v, *x, at),
            Op::Gather { data, axis, index } => {
                let (a, dims) = (usize::from(*axis), self.r.graph.dims(*data));
                let end = a + self.r.graph.dims(*index).len();
                if dims[a] == 0 {
                    return Err(LowerError::GatherFromEmpty(n));
                }
                // Ein Index ausserhalb ist unzulaessig (der Interpreter meldet ihn); hier bleibt
                // der Zugriff trotzdem im Puffer.
                let i = self.emit(*index, &at[a..end])?;
                let i = Ix::data(i).limit(int(dims[a])?, &self.k);
                return self.emit(*data, &[&at[..a], &[i], &at[end..]].concat());
            }
            Op::Reduce { op, axes, x } => return self.reduce(*op, axes, *x, at),
            Op::Composite(_) => return Err(LowerError::Composite(n)),
        };
        self.def(v)
    }

    fn view(&mut self, v: &ViewOp, x: NodeId, at: &[Ix]) -> Res<ValId> {
        let from = self.r.graph.dims(x);
        let shifted = |s: &Self, a: &Ix, c: u64, off: i64| -> Res<Ix> {
            Ok(Ix::sum([(a, int(c)?)], off, &s.k))
        };
        let src: Vec<Ix> = match v {
            ViewOp::Reshape(to) => {
                let flat = self.flat(at, to.dims())?;
                let outer = from.iter().position(|&d| d > 1);
                let unravel = |(i, (&d, s)): (usize, (&u64, i64))| match d {
                    1 => Ix::constant(0),
                    // Die aeusserste Achse braucht kein Modulo, der Index liegt in der Shape.
                    _ if Some(i) == outer => flat.div(s, &self.k),
                    _ => flat.div(s, &self.k).rem(d as i64, &self.k),
                };
                from.iter()
                    .zip(strides(from))
                    .enumerate()
                    .map(unravel)
                    .collect()
            }
            ViewOp::Permute(p) => {
                let mut src = vec![Ix::constant(0); from.len()];
                for (&axis, a) in p.iter().zip(at) {
                    src[usize::from(axis)] = a.clone();
                }
                src
            }
            ViewOp::Expand(_) => from
                .iter()
                .zip(at)
                .map(|(&d, a)| if d == 1 { Ix::constant(0) } else { a.clone() })
                .collect(),
            ViewOp::Slice { start, step, .. } => at
                .iter()
                .zip(start.iter().zip(step))
                .map(|(a, (&start, &step))| shifted(self, a, step, int(start)?))
                .collect::<Res<_>>()?,
            ViewOp::Window {
                axis,
                stride,
                dilation,
                ..
            } => {
                let a = usize::from(*axis);
                let parts = [(&at[a], int(*stride)?), (&at[a + 1], int(*dilation)?)];
                let i = Ix::sum(parts, 0, &self.k);
                [&at[..a], &[i], &at[a + 2..]].concat()
            }
            ViewOp::Pad { lo, value, .. } => {
                let shifts = at.iter().zip(lo);
                let src: Vec<Ix> = shifts
                    .map(|(a, &lo)| shifted(self, a, 1, -int(lo)?))
                    .collect::<Res<_>>()?;
                return self.padded(x, src, *value);
            }
        };
        self.emit(x, &src)
    }

    /// `src` darf ausserhalb von `x` liegen, dort gilt der Fuellwert. Geladen wird immer, aber mit
    /// begrenztem Index; das spart Verzweigungen und haelt jeden Zugriff beweisbar im Puffer.
    fn padded(&mut self, x: NodeId, mut src: Vec<Ix>, value: Scalar) -> Res<ValId> {
        let dims = self.r.graph.dims(x);
        let mut inside: Option<ValId> = None;
        for (ix, &d) in src.iter_mut().zip(dims) {
            let (range, d) = (ix.range(&self.k), int(d)?);
            if range.within(d) {
                continue;
            }
            if d == 0 || range.max < 0 || range.min >= d.into() {
                return self.def(Val::Const(value));
            }
            let here = self.def(Val::Inside {
                ix: ix.clone(),
                bound: d,
            })?;
            inside = Some(match inside {
                Some(c) => self.def(Val::Binary(BinaryOp::And, c, here))?,
                None => here,
            });
            *ix = ix.limit(d, &self.k);
        }
        let v = self.emit(x, &src)?;
        let Some(c) = inside else { return Ok(v) };
        let fill = self.def(Val::Const(value))?;
        self.def(Val::Select(c, v, fill))
    }

    fn reduce(&mut self, op: ReduceOp, axes: &[u8], x: NodeId, at: &[Ix]) -> Res<ValId> {
        let ty = self.r.graph.ty(x);
        let dtype = ty.dtype;
        // Summen von f16/bf16 laufen in f32 und werden einmal gerundet.
        let wide = if op == ReduceOp::Sum && dtype.is_float() {
            DType::F32
        } else {
            dtype
        };
        let acc = Acc { op, dtype: wide };
        let mut kept = at.iter();
        let mut full = Vec::new();
        let mut over = Vec::new();
        for (axis, &d) in ty.shape.dims().iter().enumerate() {
            let reduced = axes.iter().any(|&a| usize::from(a) == axis);
            if reduced && d != 1 {
                over.push((axis, int(d)?));
            }
            let kept = if reduced { None } else { kept.next() };
            full.push(kept.cloned().unwrap_or_default());
        }
        let v = if over.iter().any(|&(_, n)| n == 0) {
            self.def(Val::Const(neutral(acc)?))?
        } else {
            let v = self.fold(acc, &over, x, &full)?;
            if over.is_empty() && op == ReduceOp::Sum && dtype.is_float() {
                // 0 + x ist nicht x: aus -0.0 wird +0.0.
                let zero = self.def(Val::Const(neutral(acc)?))?;
                self.def(Val::Binary(BinaryOp::Add, v, zero))?
            } else {
                v
            }
        };
        self.cast(dtype, v)
    }

    fn cast(&mut self, d: DType, v: ValId) -> Res<ValId> {
        if self.k.vals[v.index()].1 == d {
            return Ok(v);
        }
        self.def(Val::Cast(d, v))
    }

    /// Reduziert `x` ueber die Achsen `over`, je Schleife mit eigenem Akkumulator.
    fn fold(&mut self, acc: Acc, over: &[(usize, i64)], x: NodeId, at: &[Ix]) -> Res<ValId> {
        let Some((&(axis, n), rest)) = over.split_first() else {
            let v = self.emit(x, at)?;
            return self.cast(acc.dtype, v);
        };
        let with = |i: VarId| {
            let mut at = at.to_vec();
            at[axis] = Ix::var(i);
            at
        };
        let Some(size) = block_size(n) else {
            return self.accumulate(acc, n, |b, to, i| {
                let val = b.fold(acc, rest, x, &with(i))?;
                b.push(Stmt::Accumulate { acc: to, val });
                Ok(())
            });
        };
        let blocks = (n + size - 1) / size;
        self.accumulate(acc, blocks, |b, total, outer| {
            let val = b.accumulate(acc, size, |b, part, inner| {
                let i = b.var(n);
                let ix = Ix::sum([(&Ix::var(outer), size), (&Ix::var(inner), 1)], 0, &b.k);
                let body = b.scoped(|b| {
                    let val = b.fold(acc, rest, x, &with(i))?;
                    b.push(Stmt::Accumulate { acc: part, val });
                    Ok(())
                })?;
                b.push(Stmt::Let { var: i, ix, body });
                Ok(())
            })?;
            b.push(Stmt::Accumulate { acc: total, val });
            Ok(())
        })
    }

    /// Schleife ueber 0..n mit neuem Akkumulator; liefert dessen Endwert.
    fn accumulate(
        &mut self,
        acc: Acc,
        n: i64,
        body: impl FnOnce(&mut Self, AccId, VarId) -> Res<()>,
    ) -> Res<ValId> {
        self.k.accs.push(acc);
        let to = AccId(self.k.accs.len() as u32 - 1);
        let var = self.var(n);
        let body = self.scoped(|b| body(b, to, var))?;
        self.push(Stmt::Loop {
            var,
            exec: Exec::Seq,
            carries: vec![to],
            body,
        });
        self.def(Val::Acc(to))
    }
}
