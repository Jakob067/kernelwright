//! Schleifen-IR: wie ein Kernel rechnet.
//!
//! Semantik ist die sequenzielle Ausfuehrung des Baums, unabhaengig von `Exec`. `Exec` bildet nur
//! auf die Hardware ab; gueltig ist eine Abbildung, wenn sie diese Semantik erhaelt.

mod index;
mod program;
mod text;
mod verify;

pub use index::{Atom, Interval, Ix, Ranges, atom_range};
pub use program::{Buffer, Launch, Program, ProgramError, Slot, verify_program};
pub use text::parse_kernel;
pub use verify::{KernelError, verify_kernel};

use crate::op::{BinaryOp, CmpOp, ReduceOp, UnaryOp};
use crate::types::{DType, Scalar};

macro_rules! ids {
    ($($(#[$m:meta])* $n:ident),* $(,)?) => { $(
        $(#[$m])*
        #[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Debug)]
        pub struct $n(pub u32);
        impl $n {
            pub fn index(self) -> usize {
                self.0 as usize
            }
        }
    )* };
}
ids!(
    /// Schleifen- oder abgeleitete Variable.
    VarId,
    ValId,
    /// Reduktions-Akkumulator.
    AccId,
    /// Pufferparameter; die Nummer ist die Bindungsstelle.
    MemId,
);

/// Wo eine Schleife laeuft. Achse 0..3.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Exec {
    /// Eine Iteration je Threadgruppe.
    Group(u8),
    /// Eine Iteration je Thread der Gruppe.
    Thread(u8),
    /// Eine Iteration je SIMD-Gruppe der Threadgruppe, statt `Thread`. Alle Spuren fuehren den Rumpf
    /// gemeinsam aus und berechnen ausserhalb von `Lane` dieselben Werte.
    Simd,
    /// Eine Iteration je Spur der SIMD-Gruppe, hoechstens `LANES`. Darf mehrfach nacheinander und
    /// innerhalb sequenzieller Schleifen stehen.
    Lane,
    Seq,
    /// Wie `Seq`, aber der Rumpf steht je Iteration einmal im Quelltext.
    Unroll,
}

/// Spuren je SIMD-Gruppe auf jeder Apple-GPU; die Runtime prueft es je Pipeline.
pub const LANES: i64 = 32;

/// Zeilenweise linearisierter Puffer.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Mem {
    pub dtype: DType,
    pub len: i64,
    pub writable: bool,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Acc {
    pub op: ReduceOp,
    pub dtype: DType,
}

impl Acc {
    /// Startwert: +0 bzw. der kleinste Wert. `None` auf Datentypen, die der Verifier ablehnt.
    pub fn neutral(self) -> Option<Scalar> {
        let x = match self.op {
            ReduceOp::Sum => 0.0,
            ReduceOp::Max => f64::NEG_INFINITY,
        };
        match (self.op, self.dtype) {
            (ReduceOp::Sum, DType::I32) => Some(Scalar::I32(0)),
            (ReduceOp::Sum, DType::I64) => Some(Scalar::I64(0)),
            (ReduceOp::Max, DType::I32) => Some(Scalar::I32(i32::MIN)),
            (ReduceOp::Max, DType::I64) => Some(Scalar::I64(i64::MIN)),
            (_, d) => Scalar::from_f64(d, x),
        }
    }
}

/// SSA-Wert. Durch `Stmt::Def` an eine Stelle gebunden, Loads sind damit gegen Stores geordnet.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub enum Val {
    Const(Scalar),
    Load {
        mem: MemId,
        at: Ix,
    },
    /// 0 <= ix < bound
    Inside {
        ix: Ix,
        bound: i64,
    },
    Unary(UnaryOp, ValId),
    Binary(BinaryOp, ValId, ValId),
    Compare(CmpOp, ValId, ValId),
    Select(ValId, ValId, ValId),
    Cast(DType, ValId),
    /// Erst lesbar, nachdem die aeusserste tragende Schleife geschlossen ist.
    Acc(AccId),
}

impl Val {
    pub fn operands(&self) -> Vec<ValId> {
        match self {
            Self::Const(_) | Self::Load { .. } | Self::Inside { .. } | Self::Acc(_) => vec![],
            Self::Unary(_, a) | Self::Cast(_, a) => vec![*a],
            Self::Binary(_, a, b) | Self::Compare(_, a, b) => vec![*a, *b],
            Self::Select(c, t, f) => vec![*c, *t, *f],
        }
    }

    pub fn index(&self) -> Option<&Ix> {
        match self {
            Self::Load { at: ix, .. } | Self::Inside { ix, .. } => Some(ix),
            _ => None,
        }
    }
}

#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub enum Stmt {
    /// `carries`: Akkumulatoren, die ueber diese Schleife reduzieren. Die aeusserste tragende
    /// Schleife setzt beim Eintritt das neutrale Element.
    Loop {
        var: VarId,
        exec: Exec,
        carries: Vec<AccId>,
        body: Vec<Stmt>,
    },
    /// Abgeleitete Variable. `body` laeuft nur fuer 0 <= ix < Bereich von `var`; damit ist auch der
    /// Rest nicht teilbarer Splits ausgedrueckt.
    Let {
        var: VarId,
        ix: Ix,
        body: Vec<Stmt>,
    },
    Def(ValId),
    Store {
        mem: MemId,
        at: Ix,
        val: ValId,
    },
    Accumulate {
        acc: AccId,
        val: ValId,
    },
    Tile(Box<Tile>),
}

/// Achse einer Kachel: `var` = `at` + `step`, der Rumpf laeuft nur fuer Werte im Bereich von `var`.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct TileAxis {
    /// 0..Kachelgroesse
    pub step: VarId,
    pub var: VarId,
    pub at: Ix,
}

/// Ausschnitt eines Matrixprodukts, gemeinsam gerechnet von einer SIMD-Gruppe. Fuer jedes Element
/// (rows, cols): `acc` = Summe von a*b ueber alle `over` und `inner`, danach `body`.
///
/// `a` ist linear in rows.var und inner, `b` in cols.var und inner; einer der beiden Schritte ist 1.
/// Die Summe darf in beliebiger Reihenfolge und mit FMA gebildet werden (D15).
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct Tile {
    pub rows: TileAxis,
    pub cols: TileAxis,
    pub over: Vec<VarId>,
    pub inner: VarId,
    pub acc: AccId,
    pub a: (MemId, Ix),
    pub b: (MemId, Ix),
    pub body: Vec<Stmt>,
}

#[derive(Clone, PartialEq, Eq, Hash, Default, Debug)]
pub struct Kernel {
    pub mems: Vec<Mem>,
    /// Bereich je Variable: Werte 0..n.
    pub vars: Vec<i64>,
    pub accs: Vec<Acc>,
    pub vals: Vec<(Val, DType)>,
    pub body: Vec<Stmt>,
}

impl Ranges for Kernel {
    fn var(&self, v: VarId) -> Interval {
        let n = self.vars.get(v.index()).copied().unwrap_or(1);
        Interval {
            min: 0,
            max: i128::from(n) - 1,
        }
    }

    fn data(&self, v: ValId) -> Interval {
        let (min, max) = match self.vals.get(v.index()) {
            Some((_, DType::I32)) => (i32::MIN.into(), i32::MAX.into()),
            _ => (i64::MIN.into(), i64::MAX.into()),
        };
        Interval { min, max }
    }
}

/// Aufteilung auf Threadgruppen und Threads je Gruppe.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Grid {
    pub groups: [u64; 3],
    pub threads: [u64; 3],
}

impl Kernel {
    /// Verlaesst sich der Kernel darauf, dass eine SIMD-Gruppe `LANES` Spuren hat?
    pub fn uses_simd(&self) -> bool {
        fn walk(body: &[Stmt]) -> bool {
            body.iter().any(|s| match s {
                Stmt::Loop { exec, body, .. } => *exec == Exec::Simd || walk(body),
                Stmt::Let { body, .. } => walk(body),
                _ => false,
            })
        }
        walk(&self.body)
    }

    pub fn grid(&self) -> Grid {
        fn walk(k: &Kernel, body: &[Stmt], g: &mut Grid) {
            for s in body {
                match s {
                    Stmt::Loop {
                        var, exec, body, ..
                    } => {
                        let n = k.vars[var.index()].unsigned_abs();
                        match exec {
                            Exec::Group(a) => g.groups[usize::from(*a)] = n,
                            Exec::Thread(a) => g.threads[usize::from(*a)] = n,
                            // Phasen duerfen verschieden breit sein.
                            Exec::Simd => {
                                g.threads[0] = g.threads[0].max(n * LANES.unsigned_abs());
                            }
                            Exec::Lane | Exec::Seq | Exec::Unroll => {}
                        }
                        walk(k, body, g);
                    }
                    Stmt::Let { body, .. } => walk(k, body, g),
                    _ => {}
                }
            }
        }
        let mut g = Grid {
            groups: [1; 3],
            threads: [1; 3],
        };
        walk(self, &self.body, &mut g);
        g
    }
}
