//! Speicherverhalten eines Kernels, abgelesen an wenigen durchgespielten Threads: Welche Cachezeilen
//! fasst eine SIMD-Gruppe je Zugriff an, und wie viele davon teilt sie mit ihren Nachbarn?

use kw_ir::loops::{Exec, Ix, Kernel, LANES, MemId, Stmt, Tile, Val, VarId};
use std::collections::{BTreeMap, BTreeSet};

/// Cachezeile der Apple-GPU in Byte.
const LINE: i64 = 128;
/// So viele Iterationen je sequenzieller Schleife; der Rest zaehlt ueber das Gewicht mit.
const VISITS: i64 = 4;

/// Mittelwerte ueber alle Zugriffe, gewichtet mit ihrer Haeufigkeit.
#[derive(Clone, Copy, PartialEq, Default, Debug)]
pub struct Locality {
    /// Cachezeilen je Ladebefehl einer SIMD-Gruppe, 1 (zusammenhaengend) bis 32.
    pub spread: f64,
    /// Dasselbe beim Schreiben.
    pub store_spread: f64,
    /// Anteil neuer Zeilen unter allen, die eine SIMD-Gruppe nacheinander anfasst.
    pub fresh: f64,
    /// Zeilen zweier benachbarter SIMD-Gruppen zusammen gegen die Summe: 0,5 heisst dieselben.
    pub apart: f64,
    /// Dasselbe fuer zwei benachbarte Threadgruppen.
    pub groups_apart: f64,
    /// Ladebefehle je SIMD-Gruppe, hochgerechnet.
    pub loads: f64,
    /// Threads, die wegen eines Rands oder zu schmaler Schleifen nichts tun.
    pub idle: f64,
}

type Line = (MemId, i64);
/// Weg im Baum samt Iterationen (Streuwert) -> Gewicht und Zeilen aller Spuren. Geordnet, damit
/// Summen in fester Reihenfolge entstehen.
type Accesses = BTreeMap<u64, (f64, BTreeSet<i64>)>;

/// Zugriffe einer SIMD-Gruppe.
#[derive(Default)]
struct Touched {
    loads: Accesses,
    stores: Accesses,
    lines: BTreeSet<Line>,
    active: usize,
}

struct Lane<'a> {
    k: &'a Kernel,
    env: Vec<i64>,
    group: [i64; 3],
    /// Threads je Achse, Achse 0 laeuft am schnellsten.
    threads: [i64; 3],
    /// Nummer in der Threadgruppe.
    thread: i64,
    worked: bool,
    out: &'a mut Touched,
}

impl Lane<'_> {
    fn at(&self, e: &Ix) -> i64 {
        // Geladene Indizes sind hier unbekannt: je Thread eine andere, aber feste Zahl.
        let scatter = (self.thread + 1).wrapping_mul(0x9e37_79b9) & 0xff_ffff;
        e.eval(&|v| self.env[v.index()], &|_| scatter)
    }

    fn body(&mut self, body: &[Stmt], path: u64, weight: f64) {
        for (i, s) in body.iter().enumerate() {
            let path = step(path, i as u64);
            match s {
                Stmt::Loop {
                    var, exec, body, ..
                } => {
                    let n = self.k.vars[var.index()];
                    let own = match exec {
                        Exec::Group(a) => Some(self.group[usize::from(*a)]),
                        Exec::Thread(a) => {
                            let a = usize::from(*a);
                            let below: i64 = self.threads[..a].iter().product();
                            Some(self.thread / below % self.threads[a])
                        }
                        Exec::Simd => Some(self.thread / LANES),
                        Exec::Lane => Some(self.thread % LANES),
                        Exec::Seq | Exec::Unroll => None,
                    };
                    match own {
                        Some(i) if i < n => self.bound(*var, i, body, path, weight),
                        Some(_) => {}
                        None => {
                            let visits = n.min(VISITS);
                            let weight = weight * n as f64 / visits as f64;
                            for i in 0..visits {
                                self.bound(*var, i, body, step(path, i as u64), weight);
                            }
                        }
                    }
                }
                Stmt::Let { var, ix, body } => {
                    let i = self.at(ix);
                    if (0..self.k.vars[var.index()]).contains(&i) {
                        self.bound(*var, i, body, path, weight);
                    }
                }
                Stmt::Def(v) => {
                    if let (Val::Load { mem, at }, _) = &self.k.vals[v.index()] {
                        self.touch(path, weight, *mem, at, false);
                    }
                }
                Stmt::Store { mem, at, .. } => self.touch(path, weight, *mem, at, true),
                Stmt::Accumulate { .. } => {}
                Stmt::Tile(_) => self.worked = true,
            }
        }
    }

    fn bound(&mut self, v: VarId, i: i64, body: &[Stmt], path: u64, weight: f64) {
        self.env[v.index()] = i;
        self.body(body, path, weight);
    }

    fn touch(&mut self, path: u64, weight: f64, mem: MemId, at: &Ix, store: bool) {
        self.worked = true;
        let size = self.k.mems[mem.index()].dtype.size_bytes() as i64;
        let line = (self.at(at) * size).div_euclid(LINE);
        let of = if store {
            &mut self.out.stores
        } else {
            &mut self.out.loads
        };
        let entry = of.entry(path).or_default();
        entry.0 = weight;
        entry.1.insert(line);
        if !store {
            self.out.lines.insert((mem, line));
        }
    }
}

/// FNV-1a ueber ganze Woerter.
fn step(path: u64, i: u64) -> u64 {
    (path ^ (i + 1))
        .wrapping_mul(0x100_0000_01b3)
        .rotate_left(23)
}

/// Spielt die Threads `simd*32 ..` einer SIMD-Gruppe durch.
fn touched(k: &Kernel, group: [i64; 3], simd: i64) -> Touched {
    let mut out = Touched::default();
    let axes = k.grid().threads.map(|n| n as i64);
    let threads: i64 = axes.iter().product();
    let first = simd * LANES;
    for thread in first..threads.min(first + LANES) {
        let mut lane = Lane {
            k,
            env: vec![0; k.vars.len()],
            group,
            threads: axes,
            thread,
            worked: false,
            out: &mut out,
        };
        lane.body(&k.body, 0, 1.0);
        let worked = lane.worked;
        out.active += usize::from(worked);
    }
    out
}

fn spread(of: &Accesses) -> f64 {
    let all: f64 = of.values().map(|(w, _)| w).sum();
    let lines: f64 = of.values().map(|(w, l)| w * l.len() as f64).sum();
    if all > 0.0 { lines / all } else { 1.0 }
}

/// Anteil gemeinsamer Zeilen: 1, wenn `a` und `b` nichts teilen, 0,5 bei denselben.
fn apart(a: &BTreeSet<Line>, b: &BTreeSet<Line>) -> f64 {
    let sum = a.len() + b.len();
    if sum == 0 {
        1.0
    } else {
        a.union(b).count() as f64 / sum as f64
    }
}

impl Locality {
    pub fn of(k: &Kernel) -> Self {
        let grid = k.grid();
        // Eine Gruppe aus der Mitte, damit kein Rand das Bild bestimmt.
        let middle = grid.groups.map(|n| (n / 2) as i64);
        let mine = touched(k, middle, 0);
        let threads = grid.threads.iter().product::<u64>() as i64;
        let simds = (threads + LANES - 1) / LANES;
        let next_simd = (simds > 1).then(|| touched(k, middle, 1));
        let next_group = (0..3).find(|&a| grid.groups[a] > 1).map(|a| {
            let mut at = middle;
            at[a] = if at[a] + 1 < grid.groups[a] as i64 {
                at[a] + 1
            } else {
                at[a] - 1
            };
            touched(k, at, 0)
        });
        let sum: f64 = mine.loads.values().map(|(_, l)| l.len() as f64).sum();
        let other = |t: &Option<Touched>| t.as_ref().map_or(1.0, |t| apart(&mine.lines, &t.lines));
        Self {
            spread: spread(&mine.loads),
            store_spread: spread(&mine.stores),
            fresh: if sum > 0.0 {
                mine.lines.len() as f64 / sum
            } else {
                1.0
            },
            apart: other(&next_simd),
            groups_apart: other(&next_group),
            loads: mine.loads.values().map(|(w, _)| w).sum(),
            idle: 1.0 - mine.active as f64 / threads.min(LANES) as f64,
        }
    }
}

/// Zeilen, die eine Kachel aus ihren beiden Operanden liest, und wie viele Kacheln es gibt.
#[derive(Clone, Copy, PartialEq, Default, Debug)]
pub struct Blocked {
    pub rows: f64,
    pub cols: f64,
    pub inner: f64,
    pub lines_a: f64,
    pub lines_b: f64,
    pub tiles: f64,
    /// Gerechnete gegen gebrauchte Elemente.
    pub waste: f64,
}

impl Blocked {
    pub fn of(k: &Kernel) -> Option<Self> {
        let t = find(&k.body)?;
        let extent = |v: VarId| k.vars[v.index()] as f64;
        let inner = extent(t.inner) * t.over.iter().map(|&v| extent(v)).product::<f64>();
        let (rows, cols) = (extent(t.rows.step), extent(t.cols.step));
        let all = extent(t.inner);
        let lines = |(mem, at): &(MemId, Ix), across: f64| {
            let size = k.mems[mem.index()].dtype.size_bytes() as f64;
            let row = |n: f64| (n * size / LINE as f64).ceil();
            // Einer der beiden Schritte ist 1: entlang `inner` oder quer dazu.
            if at.linear_in(t.inner).is_some_and(|(step, _)| step == 1) {
                across * row(all) * inner / all
            } else {
                inner * row(across)
            }
        };
        let grid = k.grid();
        let tiles = grid.groups.iter().product::<u64>() as f64
            * (grid.threads.iter().product::<u64>() as f64 / LANES as f64);
        let whole = |v: VarId, step: f64| (extent(v) / step).ceil() * step / extent(v);
        Some(Self {
            rows,
            cols,
            inner,
            lines_a: lines(&t.a, rows.min(extent(t.rows.var))),
            lines_b: lines(&t.b, cols.min(extent(t.cols.var))),
            tiles,
            waste: whole(t.rows.var, rows) * whole(t.cols.var, cols),
        })
    }
}

fn find(body: &[Stmt]) -> Option<&Tile> {
    body.iter().find_map(|s| match s {
        Stmt::Tile(t) => Some(t.as_ref()),
        Stmt::Loop { body, .. } | Stmt::Let { body, .. } => find(body),
        _ => None,
    })
}
