//! Grobes Maschinenmodell fuer die Fusionsentscheidung. Die Konstanten sind auf dem M5 Pro mit
//! `kw profile` gemessen (docs/design/02-fusion.md); Etappe E ersetzt sie durch ein gelerntes Modell.

use kw_ir::loops::{Atom, Exec, Ix, Kernel, LANES, Stmt, Val, VarId};
use kw_ir::{BinaryOp, DType, UnaryOp};

/// Kosten eines Kernelstarts, in Sekunden.
const LAUNCH: f64 = 1.0e-6;
/// Threads, die gleichzeitig rechnen, und einfache Rechenschritte je Thread und Sekunde.
const THREADS: f64 = 20.0 * 128.0;
const STEPS: f64 = 1.5e9;
/// Bytes je Sekunde, solange alles in den gemeinsamen Cache passt, und aus dem Speicher.
const CACHE: f64 = 24e6;
const CACHE_BANDWIDTH: f64 = 500e9;
const BANDWIDTH: f64 = 270e9;
/// Multiplikationen mit Addition je Sekunde in Kacheln, f32 und schmale Typen.
const TILE_F32: f64 = 3.0e12;
const TILE_HALF: f64 = 8.0e12;

/// Wie oft der ganze Kernel jeden Wert berechnet. Bedingungen aus `Let` zaehlen als erfuellt.
pub fn evaluations(k: &Kernel) -> Vec<f64> {
    let mut out = vec![0.0; k.vals.len()];
    walk(
        k,
        &k.body,
        Times {
            all: 1.0,
            steps: 1.0,
        },
        &mut |s, n| {
            if let Stmt::Def(v) = s {
                out[v.index()] = n.all;
            }
        },
    );
    out
}

/// Haeufigkeit einer Anweisung: `all` zaehlt jede Iteration, `steps` die belegten Thread-Schritte.
/// In einer SIMD-Gruppe rechnen ausserhalb von `Lane` alle Spuren dasselbe, innerhalb jede ihren Teil.
#[derive(Clone, Copy)]
struct Times {
    all: f64,
    steps: f64,
}

fn walk(k: &Kernel, body: &[Stmt], n: Times, f: &mut impl FnMut(&Stmt, Times)) {
    let extent = |v: VarId| k.vars[v.index()] as f64;
    for s in body {
        f(s, n);
        match s {
            Stmt::Loop {
                var, exec, body, ..
            } => {
                let e = extent(*var);
                let steps = match exec {
                    Exec::Simd => e * LANES as f64,
                    Exec::Lane => 1.0,
                    Exec::Group(_) | Exec::Thread(_) | Exec::Seq | Exec::Unroll => e,
                };
                let n = Times {
                    all: n.all * e,
                    steps: n.steps * steps,
                };
                walk(k, body, n, f);
            }
            Stmt::Let { body, .. } => walk(k, body, n, f),
            Stmt::Tile(t) => {
                let e = extent(t.rows.step) * extent(t.cols.step);
                let n = Times {
                    all: n.all * e,
                    steps: n.steps * e / LANES as f64,
                };
                walk(k, &t.body, n, f);
            }
            Stmt::Def(_) | Stmt::Store { .. } | Stmt::Accumulate { .. } => {}
        }
    }
}

/// Geschaetzte Laufzeit in Sekunden.
pub fn estimate(k: &Kernel) -> f64 {
    Estimate::of(k).seconds()
}

/// Woraus sich die Schaetzung zusammensetzt.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Estimate {
    /// Rechenschritte aller Threads, ohne Kacheln.
    pub steps: f64,
    /// Sekunden fuer Rechnen und fuer Speicherzugriffe.
    pub compute: f64,
    pub memory: f64,
}

impl Estimate {
    /// Start + max(Rechnen, Speicher).
    pub fn seconds(&self) -> f64 {
        LAUNCH + self.compute.max(self.memory)
    }

    pub fn of(k: &Kernel) -> Self {
        measure(k)
    }
}

fn measure(k: &Kernel) -> Estimate {
    let mut steps = 0.0;
    let mut tiles = 0.0;
    // Mehrfach gelesene Elemente liegen beim zweiten Mal im Cache.
    let mut loaded = vec![0.0f64; k.mems.len()];
    walk(
        k,
        &k.body,
        Times {
            all: 1.0,
            steps: 1.0,
        },
        &mut |s, n| match s {
            Stmt::Def(v) => {
                let (val, dtype) = &k.vals[v.index()];
                if let Val::Load { mem, .. } = val {
                    loaded[mem.index()] += n.all;
                }
                steps += n.steps * (weight(val, *dtype) + val.index().map_or(0.0, address));
            }
            Stmt::Accumulate { .. } => steps += n.steps,
            Stmt::Store { mem, at, .. } => {
                loaded[mem.index()] += n.all;
                steps += n.steps * (1.0 + address(at));
            }
            Stmt::Tile(t) => {
                let extent = |v: &VarId| k.vars[v.index()] as f64;
                let sums: f64 = t.over.iter().chain([&t.inner]).map(extent).product();
                let mul = n.all * extent(&t.rows.step) * extent(&t.cols.step) * sums;
                let narrow = k.mems[t.a.0.index()].dtype != DType::F32;
                tiles += mul / if narrow { TILE_HALF } else { TILE_F32 };
                loaded[t.a.0.index()] += f64::INFINITY;
                loaded[t.b.0.index()] += f64::INFINITY;
            }
            Stmt::Loop { .. } | Stmt::Let { .. } => {}
        },
    );
    let grid = k.grid();
    let threads: f64 = [grid.groups, grid.threads]
        .iter()
        .flatten()
        .map(|&n| n as f64)
        .product();
    let bytes: f64 = loaded
        .iter()
        .zip(&k.mems)
        .map(|(n, m)| n.min(m.len as f64) * m.dtype.size_bytes() as f64)
        .sum();
    let compute = tiles + steps / (threads.min(THREADS) * STEPS);
    let near = bytes.min(CACHE);
    Estimate {
        steps,
        compute,
        memory: near / CACHE_BANDWIDTH + (bytes - near) / BANDWIDTH,
    }
}

/// Schritte fuer Divisionen und Reste im Index; Additionen gehen im Speicherzugriff auf.
fn address(e: &Ix) -> f64 {
    let mut n = 0.0;
    e.visit(&mut |a| {
        n += match a {
            Atom::Div(_, m) | Atom::Mod(_, m) if m & (m - 1) != 0 => 4.0,
            Atom::Div(..) | Atom::Mod(..) => 1.0,
            Atom::Clamp(..) => 2.0,
            Atom::Var(_) | Atom::Data(_) => 0.0,
        }
    });
    n
}

fn weight(v: &Val, d: DType) -> f64 {
    match v {
        Val::Const(_) | Val::Acc(_) => 0.0,
        Val::Load { .. } => 2.0,
        Val::Inside { .. } | Val::Compare(..) | Val::Select(..) | Val::Cast(..) => 1.0,
        Val::Unary(o, _) if d.is_float() => match o {
            UnaryOp::Neg | UnaryOp::Abs | UnaryOp::Not | UnaryOp::Floor => 1.0,
            UnaryOp::Exp => 6.0,
            UnaryOp::Log | UnaryOp::Recip => 8.0,
            UnaryOp::Sqrt => 11.0,
            UnaryOp::Sin | UnaryOp::Cos => 26.0,
            UnaryOp::Tanh => 33.0,
        },
        Val::Unary(..) => 1.0,
        Val::Binary(o, ..) => match o {
            BinaryOp::Div | BinaryOp::Rem => 16.0,
            BinaryOp::Pow => 145.0,
            _ => 1.0,
        },
    }
}
