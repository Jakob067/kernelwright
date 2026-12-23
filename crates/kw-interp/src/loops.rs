use crate::eval::{InterpError, binary, cast, compare, folding, unary};
use crate::tensor::Tensor;
use kw_ir::Scalar;
use kw_ir::loops::{
    Ix, Kernel, MemId, Program, Slot, Stmt, Tile, Val, ValId, VarId, verify_program,
};
use std::fmt;

/// Speicherfehler eines laufenden Kernels. Der Verifier beweist, dass die ersten beiden nicht
/// vorkommen; hier werden sie unabhaengig davon geprueft. Vollstaendigkeit beweist er nicht.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum MemoryError {
    OutOfBounds { mem: u32, at: i64 },
    WrittenTwice { mem: u32, at: i64 },
    NeverWritten { buffer: usize, at: usize },
}

impl fmt::Display for MemoryError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::OutOfBounds { mem, at } => write!(f, "m{mem}[{at}] ausserhalb des Puffers"),
            Self::WrittenTwice { mem, at } => write!(f, "m{mem}[{at}] zweimal geschrieben"),
            Self::NeverWritten { buffer, at } => {
                write!(f, "Puffer {buffer}, Element {at} nie geschrieben")
            }
        }
    }
}

type Res<T> = Result<T, InterpError>;

/// Fuehrt ein Programm in der Reihenfolge seiner Starts aus, jede Schleife sequenziell. Gibt es
/// vorbereitende Starts, folgt ein zweiter Lauf ohne sie, und dessen Ausgaben zaehlen.
pub fn run_program(p: &Program, inputs: &[Tensor]) -> Res<Vec<Tensor>> {
    verify_program(p)?;
    if p.inputs.len() != inputs.len() {
        return Err(InterpError::InputCount {
            expected: p.inputs.len(),
            got: inputs.len(),
        });
    }
    let mut buffers: Vec<Vec<Option<Scalar>>> = Vec::with_capacity(p.buffers.len());
    for b in &p.buffers {
        buffers.push(match b.slot {
            Slot::Input(input) if inputs[input].ty() != &p.inputs[input] => {
                return Err(InterpError::InputType {
                    input,
                    expected: p.inputs[input].clone(),
                    got: inputs[input].ty().clone(),
                });
            }
            Slot::Input(i) => inputs[i].data().iter().map(|&s| Some(s)).collect(),
            Slot::Output(_) | Slot::Temp { .. } => vec![None; b.len as usize],
        });
    }
    let again = if p.prepared > 0 {
        &p.launches[p.prepared..]
    } else {
        &[]
    };
    for l in p.launches.iter().chain(again) {
        let k = &p.kernels[l.kernel];
        for (m, &b) in k.mems.iter().zip(&l.args).filter(|(m, _)| m.writable) {
            buffers[b] = vec![None; m.len as usize];
        }
        // Schreibbare Puffer sind disjunkt von allen gelesenen, das prueft der Verifier.
        let mems = l.args.iter().map(|&b| std::mem::take(&mut buffers[b]));
        let mut m = Machine {
            k,
            mems: mems.collect(),
            vars: vec![0; k.vars.len()],
            vals: vec![Scalar::Bool(false); k.vals.len()],
            accs: vec![None; k.accs.len()],
            read: vec![Scalar::Bool(false); k.accs.len()],
        };
        m.body(&k.body)?;
        for (mut mem, &b) in m.mems.into_iter().zip(&l.args) {
            if let Some(fill) = p.buffers[b].fill {
                mem.iter_mut().for_each(|x| *x = x.or(Some(fill)));
            }
            if let Some(at) = mem.iter().position(Option::is_none) {
                return Err(InterpError::Memory(MemoryError::NeverWritten {
                    buffer: b,
                    at,
                }));
            }
            buffers[b] = mem;
            overwrite(p, b, &mut buffers);
        }
    }
    let output = |(i, ty): (usize, &kw_ir::Ty)| {
        let b = p.buffers.iter().position(|b| b.slot == Slot::Output(i));
        let data = b.map(|b| buffers[b].iter().flatten().copied().collect());
        Ok(Tensor::new(ty.clone(), data.unwrap_or_default())?)
    };
    p.outputs.iter().enumerate().map(output).collect()
}

/// Loescht alles, was im Speicherplan auf demselben Platz lag wie der eben geschriebene Puffer `b`.
fn overwrite(p: &Program, b: usize, buffers: &mut [Vec<Option<Scalar>>]) {
    let Slot::Temp { offset: from } = p.buffers[b].slot else {
        return;
    };
    let to = from + p.buffers[b].bytes();
    for (a, other) in p.buffers.iter().enumerate().filter(|(a, _)| *a != b) {
        let Slot::Temp { offset } = other.slot else {
            continue;
        };
        let size = other.dtype.size_bytes() as u64;
        for (i, x) in buffers[a].iter_mut().enumerate() {
            let at = offset + i as u64 * size;
            if at < to && from < at + size {
                *x = None;
            }
        }
    }
}

struct Machine<'a> {
    k: &'a Kernel,
    mems: Vec<Vec<Option<Scalar>>>,
    vars: Vec<i64>,
    vals: Vec<Scalar>,
    /// `Some`, solange die aeusserste tragende Schleife laeuft.
    accs: Vec<Option<Scalar>>,
    /// Endwerte geschlossener Akkumulatoren.
    read: Vec<Scalar>,
}

impl Machine<'_> {
    fn ix(&self, e: &Ix) -> i64 {
        let data = |v: ValId| self.vals[v.index()].as_int().unwrap_or(i64::MIN);
        e.eval(&|v| self.vars[v.index()], &data)
    }

    fn body(&mut self, body: &[Stmt]) -> Res<()> {
        body.iter().try_for_each(|s| self.stmt(s))
    }

    fn stmt(&mut self, s: &Stmt) -> Res<()> {
        match s {
            Stmt::Loop {
                var, carries, body, ..
            } => {
                let mut opened = Vec::new();
                for a in carries {
                    let slot = &mut self.accs[a.index()];
                    if slot.is_none() {
                        let acc = self.k.accs[a.index()];
                        *slot = Some(acc.neutral().ok_or(InterpError::DType {
                            op: acc.op.name(),
                            dtype: acc.dtype,
                        })?);
                        opened.push(a.index());
                    }
                }
                for i in 0..self.k.vars[var.index()] {
                    self.vars[var.index()] = i;
                    self.body(body)?;
                }
                for a in opened {
                    if let Some(v) = self.accs[a].take() {
                        self.read[a] = v;
                    }
                }
            }
            Stmt::Let { var, ix, body } => {
                let i = self.ix(ix);
                if (0..self.k.vars[var.index()]).contains(&i) {
                    self.vars[var.index()] = i;
                    self.body(body)?;
                }
            }
            Stmt::Def(v) => self.vals[v.index()] = self.value(&self.k.vals[v.index()].0)?,
            Stmt::Store { mem, at, val } => {
                let (at, mem) = (self.ix(at), mem.0);
                let slot = usize::try_from(at)
                    .ok()
                    .and_then(|i| self.mems[mem as usize].get_mut(i))
                    .ok_or(InterpError::Memory(MemoryError::OutOfBounds { mem, at }))?;
                if slot.replace(self.vals[val.index()]).is_some() {
                    return Err(InterpError::Memory(MemoryError::WrittenTwice { mem, at }));
                }
            }
            Stmt::Accumulate { acc, val } => {
                let a = acc.index();
                let op = folding(self.k.accs[a].op);
                if let Some(x) = self.accs[a] {
                    self.accs[a] = Some(binary(op, x, self.vals[val.index()])?);
                }
            }
            Stmt::Tile(t) => self.tile(t)?,
        }
        Ok(())
    }

    /// Jede Reihenfolge der Summe ist erlaubt (D15); diese hier rundet einmal am Ende.
    fn tile(&mut self, t: &Tile) -> Res<()> {
        let extent = |v: VarId| self.k.vars[v.index()];
        let (rows, cols) = (extent(t.rows.step), extent(t.cols.step));
        for (i, j) in (0..rows).flat_map(|i| (0..cols).map(move |j| (i, j))) {
            let mut inside = true;
            for (x, step) in [(&t.rows, i), (&t.cols, j)] {
                let at = self.ix(&x.at) + step;
                inside &= (0..self.k.vars[x.var.index()]).contains(&at);
                self.vars[x.step.index()] = step;
                self.vars[x.var.index()] = at;
            }
            if !inside {
                continue;
            }
            let sum = self.products(t, &t.over)?;
            self.read[t.acc.index()] = Scalar::f32(sum as f32);
            self.body(&t.body)?;
        }
        Ok(())
    }

    fn products(&mut self, t: &Tile, over: &[VarId]) -> Res<f64> {
        let (&var, rest) = over.split_first().unwrap_or((&t.inner, &[]));
        let last = over.is_empty();
        let mut sum = 0.0;
        for i in 0..self.k.vars[var.index()] {
            self.vars[var.index()] = i;
            sum += if last {
                self.number(t.a.0, &t.a.1)? * self.number(t.b.0, &t.b.1)?
            } else {
                self.products(t, rest)?
            };
        }
        Ok(sum)
    }

    fn number(&self, mem: MemId, at: &Ix) -> Res<f64> {
        let x = self.load(mem, at)?;
        x.as_float().ok_or(InterpError::DType {
            op: "tile",
            dtype: x.dtype(),
        })
    }

    fn load(&self, mem: MemId, at: &Ix) -> Res<Scalar> {
        let (at, mem) = (self.ix(at), mem.0);
        let slot = usize::try_from(at)
            .ok()
            .and_then(|i| self.mems[mem as usize].get(i));
        slot.copied()
            .flatten()
            .ok_or(InterpError::Memory(MemoryError::OutOfBounds { mem, at }))
    }

    fn value(&self, v: &Val) -> Res<Scalar> {
        let of = |v: &ValId| self.vals[v.index()];
        match v {
            Val::Const(s) => Ok(*s),
            Val::Load { mem, at } => self.load(*mem, at),
            Val::Inside { ix, bound } => Ok(Scalar::Bool((0..*bound).contains(&self.ix(ix)))),
            Val::Unary(o, a) => unary(*o, of(a)),
            Val::Binary(o, a, b) => binary(*o, of(a), of(b)),
            Val::Compare(o, a, b) => compare(*o, of(a), of(b)).map(Scalar::Bool),
            Val::Select(c, a, b) => {
                let yes = of(c) == Scalar::Bool(true);
                Ok(of(if yes { a } else { b }))
            }
            Val::Cast(d, a) => cast(*d, of(a)),
            Val::Acc(a) => Ok(self.read[a.index()]),
        }
    }
}
