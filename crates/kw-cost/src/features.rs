//! Merkmale eines Kernels. Groessen, die ueber Zehnerpotenzen gehen, stehen als Logarithmus da: ihr
//! Unterschied zum Regelwerk ist dann ein Verhaeltnis und haengt nicht an der Groesse der Aufgabe.

use crate::trace::{Blocked, Locality};
use kw_ir::loops::{Atom, Exec, Kernel, LANES, Stmt, Val};
use kw_passes::Estimate;

/// Herkunft eines Merkmals, fuer die Ablation.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Kind {
    /// Handgeschriebenes Maschinenmodell aus `kw-passes`.
    Estimate,
    /// Gruppen, Threads, Kacheln.
    Shape,
    /// Rechenaufwand je Thread.
    Work,
    /// Cachezeilen und was Nachbarn davon teilen.
    Memory,
}

pub const KINDS: [(Kind, &str); 4] = [
    (Kind::Estimate, "Schaetzung"),
    (Kind::Shape, "Aufteilung"),
    (Kind::Work, "Rechenaufwand"),
    (Kind::Memory, "Speicherzugriffe"),
];

/// Rechenkerne der GPU; mehr Gruppen laufen nacheinander.
const CORES: f64 = 20.0;

/// Name und Art aller Merkmale in der Reihenfolge von `features`.
pub const FEATURES: [(&str, Kind); 31] = [
    ("Schaetzung", Kind::Estimate),
    ("Rechenzeit", Kind::Estimate),
    ("Speicherzeit", Kind::Estimate),
    ("Gruppen", Kind::Shape),
    ("Threads je Gruppe", Kind::Shape),
    ("Runden", Kind::Shape),
    ("SIMD-Gruppen", Kind::Shape),
    ("Kacheln", Kind::Shape),
    ("Kachelzeilen", Kind::Shape),
    ("Kachelspalten", Kind::Shape),
    ("Kachelverschnitt", Kind::Shape),
    ("Phasen", Kind::Shape),
    ("Spuren", Kind::Shape),
    ("Schritte je Thread", Kind::Work),
    ("untaetig", Kind::Work),
    ("Iterationen", Kind::Work),
    ("ausgerollt", Kind::Work),
    ("Anweisungen", Kind::Work),
    ("Divisionen im Index", Kind::Work),
    ("Akkumulatoren", Kind::Work),
    ("Produkte je Kachel", Kind::Work),
    ("Zeilen je Laden", Kind::Memory),
    ("Zeilen je Schreiben", Kind::Memory),
    ("neue Zeilen", Kind::Memory),
    ("Nachbar-SIMD", Kind::Memory),
    ("Nachbargruppe", Kind::Memory),
    ("Ladebefehle", Kind::Memory),
    ("Zeilen insgesamt", Kind::Memory),
    ("Zeilen A je Kachel", Kind::Memory),
    ("Zeilen B je Kachel", Kind::Memory),
    ("Zeilen aller Kacheln", Kind::Memory),
];

pub fn features(k: &Kernel) -> [f64; FEATURES.len()] {
    let ln = |x: f64| x.max(1e-12).ln();
    let e = Estimate::of(k);
    let grid = k.grid();
    let groups = grid.groups.iter().product::<u64>() as f64;
    let threads = grid.threads.iter().product::<u64>() as f64;
    let l = Locality::of(k);
    let t = Blocked::of(k);
    let b = t.unwrap_or_default();
    let c = Counts::of(k);
    let simds = (groups * threads / LANES as f64).max(1.0);
    [
        ln(e.seconds()),
        ln(e.compute),
        ln(e.memory),
        ln(groups),
        ln(threads),
        ln((groups / CORES).ceil()),
        ln(simds),
        f64::from(t.is_some()),
        ln(b.rows.max(1.0)),
        ln(b.cols.max(1.0)),
        b.waste,
        c.phases,
        f64::from(c.lanes > 0.0),
        ln(e.steps / (groups * threads)),
        l.idle,
        ln(1.0 + c.iterations),
        ln(1.0 + c.copies),
        ln(1.0 + c.defs),
        ln(1.0 + c.divisions),
        c.accumulators,
        ln((b.rows * b.cols * b.inner).max(1.0)),
        ln(l.spread),
        ln(l.store_spread),
        l.fresh,
        l.apart,
        l.groups_apart,
        ln(1.0 + l.loads),
        ln(1.0 + l.loads * l.spread * l.fresh * l.apart * simds),
        ln(b.lines_a.max(1.0)),
        ln(b.lines_b.max(1.0)),
        ln(1.0 + b.tiles * (b.lines_a + b.lines_b)),
    ]
}

/// Was im Baum steht, hochgerechnet auf einen Thread.
#[derive(Default)]
struct Counts {
    phases: f64,
    lanes: f64,
    iterations: f64,
    copies: f64,
    defs: f64,
    divisions: f64,
    accumulators: f64,
}

impl Counts {
    fn of(k: &Kernel) -> Self {
        let mut c = Self {
            accumulators: k.accs.len() as f64,
            ..Self::default()
        };
        c.walk(k, &k.body, 1.0);
        c
    }

    fn walk(&mut self, k: &Kernel, body: &[Stmt], times: f64) {
        for s in body {
            match s {
                Stmt::Loop {
                    var, exec, body, ..
                } => {
                    let n = k.vars[var.index()] as f64;
                    let mut times = times;
                    match exec {
                        Exec::Simd => self.phases += 1.0,
                        Exec::Lane => self.lanes += 1.0,
                        Exec::Seq => {
                            times *= n;
                            self.iterations += times;
                        }
                        Exec::Unroll => {
                            times *= n;
                            self.copies += n;
                        }
                        Exec::Group(_) | Exec::Thread(_) => {}
                    }
                    self.walk(k, body, times);
                }
                Stmt::Let { body, .. } => self.walk(k, body, times),
                Stmt::Tile(t) => self.walk(k, &t.body, times),
                Stmt::Def(v) => {
                    self.defs += 1.0;
                    if let Val::Load { at, .. } = &k.vals[v.index()].0 {
                        at.visit(&mut |a| {
                            if matches!(a, Atom::Div(..) | Atom::Mod(..)) {
                                self.divisions += times;
                            }
                        });
                    }
                }
                Stmt::Store { .. } | Stmt::Accumulate { .. } => {}
            }
        }
    }
}
