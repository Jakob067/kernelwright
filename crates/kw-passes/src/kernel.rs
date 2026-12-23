//! Baut einen Kernel: Views werden zu Indexarithmetik, jeder Wert steht im aeussersten Rumpf, in dem
//! seine Indizes bekannt sind.

use crate::program::LowerError;
use crate::region::{Lowered, Region, Root, flat, shift, unravel};
use crate::schedule::Schedule;
use kw_ir::loops::{
    Acc, AccId, Atom, Exec, Ix, Kernel, LANES, Mem, MemId, Ranges, Stmt, Tile, TileAxis, Val,
    ValId, VarId,
};
use kw_ir::{BinaryOp, DType, NodeId, Op, ReduceOp, Scalar, ViewOp};
use std::collections::{BTreeSet, HashMap};

type Res<T> = Result<T, LowerError>;

/// Laengere Reduktionen werden in Bloecke geteilt. Jede Zwischensumme rundet; bei Bloecken nahe
/// Wurzel(n) sind es je Element hoechstens 3*Wurzel(n) Rundungen statt n - 1, D8 erlaubt
/// 4*Wurzel(n). Eine durchlaufende f32-Summe kann die Schranke ab n = 18 verletzen.
pub(crate) fn block_size(n: i64) -> Option<i64> {
    (n > 16).then(|| 1 << n.ilog2().div_ceil(2))
}

/// So viele Kacheln lasten die GPU aus, etwa 20 je Kern (gemessen auf dem M5 Pro, D44).
const ENOUGH_TILES: i64 = 400;

/// Feste Regel fuer die Kachel eines Produkts m x n, das `batch`-mal vorkommt: die groesste, von der
/// es genug gibt und die hoechstens ein Viertel ueber den Rand hinaus rechnet. Gibt es die nicht,
/// die kleine mit dem wenigsten Rand.
fn default_tile(m: i64, n: i64, batch: i64) -> [i64; 2] {
    let tiles = |[r, c]: [i64; 2]| ((m + r - 1) / r) * ((n + c - 1) / c) * batch;
    let work = |t: [i64; 2]| tiles(t) * t[0] * t[1];
    let good = |&t: &[i64; 2]| tiles(t) >= ENOUGH_TILES && 4 * work(t) <= 5 * m * n * batch;
    let large = [[32, 32], [16, 32]].into_iter().find(good);
    let small = [[16, 16], [8, 16]].into_iter().min_by_key(|&t| work(t));
    large.or(small).unwrap_or([16, 16])
}

fn neutral(a: Acc) -> Res<Scalar> {
    a.neutral().ok_or(LowerError::NoNeutral(a))
}

fn int(x: u64) -> Res<i64> {
    i64::try_from(x).map_err(|_| LowerError::TooLarge(x))
}

/// Offener Rumpf mit den dort schon berechneten Werten.
#[derive(Default)]
struct Frame {
    body: Vec<Stmt>,
    values: HashMap<Val, ValId>,
    nodes: HashMap<(NodeId, Vec<Ix>), ValId>,
    /// Laeuft je Spur verschieden.
    lane: bool,
}

/// Reduzierte Achse eines Knotens.
#[derive(Clone, Copy)]
struct Over {
    axis: usize,
    n: i64,
}

/// Anteil eines Threads an einer Achse: die Elemente `own`, `own + step`, `own + 2*step`, ...
#[derive(Clone)]
struct Share {
    own: Ix,
    step: i64,
}

/// Sequenzieller Kernel und was er ueber die Schleifen verraet.
pub struct Naive {
    pub lowered: Lowered,
    /// Variable je Achse der Domaene, `None` bei Laenge 1.
    axes: Vec<Option<VarId>>,
    /// Je Reduktion die Variablen, von denen ihr Ergebnis abhaengt.
    reductions: Vec<BTreeSet<VarId>>,
}

pub struct Builder<'a> {
    r: &'a Region<'a>,
    k: Kernel,
    sources: Vec<NodeId>,
    frames: Vec<Frame>,
    /// Rumpf, in dem eine Variable bzw. ein Wert gebunden ist.
    var_level: Vec<usize>,
    val_level: Vec<usize>,
    lanes: bool,
    /// Matrixprodukt der umgebenden Kachel: Knoten, Index, Wert.
    product: Option<(NodeId, Vec<Ix>, ValId)>,
    reductions: Vec<BTreeSet<VarId>>,
    unroll: i64,
    /// SIMD-Gruppen je Reduktion ausserhalb jeder Simd-Schleife, sonst 1.
    split: i64,
}

impl<'a> Builder<'a> {
    pub fn new(r: &'a Region<'a>) -> Self {
        Self {
            r,
            k: Kernel::default(),
            sources: Vec::new(),
            frames: Vec::new(),
            var_level: Vec::new(),
            val_level: Vec::new(),
            lanes: false,
            product: None,
            reductions: Vec::new(),
            unroll: 1,
            split: 1,
        }
    }

    // --- Bauplaene

    /// Eine sequenzielle Schleife je Achse, in Speicherreihenfolge der Ausgabe.
    pub fn sequential(mut self, root: Root) -> Res<Naive> {
        let node = self.r.domain(root);
        let dims = self.r.graph.dims(node).to_vec();
        let mut at = vec![Ix::constant(0); dims.len()];
        let mut axes = vec![None; dims.len()];
        let order: Vec<usize> = (0..dims.len()).filter(|&a| dims[a] != 1).collect();
        self.k.body = self.scoped(false, |b| {
            b.nest(&order, &dims, &mut at, &mut axes, &mut |b, at| {
                b.store(root, at)
            })
        })?;
        Ok(Naive {
            axes,
            reductions: std::mem::take(&mut self.reductions),
            lowered: self.finish(),
        })
    }

    /// Verteilt die Achsen, von denen alle Reduktionen abhaengen, auf Gruppen und Threads bzw.
    /// SIMD-Gruppen. Die uebrigen bleiben innere Schleifen, damit jede Reduktion nur einmal laeuft.
    pub fn parallel(mut self, root: Root, naive: &Naive, s: &Schedule) -> Res<Lowered> {
        self.unroll = s.unroll;
        let node = self.r.domain(root);
        let dims = self.r.graph.dims(node).to_vec();
        let order: Vec<usize> = (0..dims.len()).filter(|&a| dims[a] != 1).collect();
        let (outer, inner): (Vec<usize>, Vec<usize>) = order.iter().partition(|&&a| {
            let needed = |r: &BTreeSet<VarId>| naive.axes[a].is_some_and(|v| r.contains(&v));
            naive.reductions.iter().all(needed)
        });
        let outer_vars = outer.iter().filter_map(|&a| naive.axes[a]).collect();
        self.lanes = !naive.reductions.is_empty()
            && s.lanes
                .unwrap_or_else(|| reduces_along_memory(&naive.lowered.kernel, &outer_vars));
        let total: i64 = outer.iter().map(|&a| dims[a] as i64).product();
        if s.split > 1 && !naive.reductions.is_empty() {
            return self.phased(root, &dims, &outer, &inner, s.split);
        }
        if total == 1 && !self.lanes {
            return Ok(naive.lowered.clone());
        }

        let exec = if self.lanes {
            Exec::Simd
        } else {
            Exec::Thread(0)
        };
        let mut at = vec![Ix::constant(0); dims.len()];
        let places = if s.block.is_empty() {
            let units = if self.lanes {
                (s.threads / LANES).max(1)
            } else {
                s.threads
            };
            self.rows(&outer, &dims, units.min(total), &mut at)
        } else {
            self.blocks(&outer, &dims, &s.block, &mut at)
        };
        let mut body = self.scoped(false, |b| {
            let mut axes = vec![None; dims.len()];
            let Some((&last, rest)) = inner.split_last().filter(|_| b.lanes) else {
                let mut store = |b: &mut Self, at: &[Ix]| b.store(root, at);
                return b.nest(&inner, &dims, &mut at, &mut axes, &mut store);
            };
            b.nest(rest, &dims, &mut at, &mut axes, &mut |b, at| {
                b.across_lanes(dims[last] as i64, None, |b, i| {
                    let mut at = at.to_vec();
                    at[last] = i;
                    b.store(root, &at)
                })
            })
        })?;
        for (var, ix) in places.lets.into_iter().rev() {
            body = vec![Stmt::Let { var, ix, body }];
        }
        for (var, exec) in [(places.unit, exec), (places.group, Exec::Group(0))] {
            if let Some(var) = var {
                body = vec![Stmt::Loop {
                    var,
                    exec,
                    carries: Vec::new(),
                    body,
                }];
            }
        }
        self.k.body = body;
        Ok(self.finish())
    }

    /// Je Gruppe ein Element von `outer`. Jede Reduktion darin ist eine Phase, in der `split`
    /// SIMD-Gruppen je einen Teil rechnen; eine letzte verteilt die Elemente von `inner`.
    fn phased(
        mut self,
        root: Root,
        dims: &[u64],
        outer: &[usize],
        inner: &[usize],
        split: i64,
    ) -> Res<Lowered> {
        self.lanes = true;
        self.split = split.min(LANES);
        let outer_dims: Vec<u64> = outer.iter().map(|&a| dims[a]).collect();
        let total: i64 = outer_dims.iter().map(|&d| d as i64).product();
        let group = self.var(total, 0);
        let mut at = vec![Ix::constant(0); dims.len()];
        let index = unravel(&Ix::var(group), &outer_dims, &self.k);
        for (&a, i) in outer.iter().zip(index) {
            at[a] = i;
        }
        let body = self.scoped(false, |b| {
            let Some((&last, rest)) = inner.split_last() else {
                return b.store(root, &at);
            };
            let n = dims[last] as i64;
            let count = b.split.min((n + LANES - 1) / LANES);
            let simd = b.inner_var(count);
            let body = b.scoped(false, |b| {
                let mut axes = vec![None; dims.len()];
                b.nest(rest, dims, &mut at, &mut axes, &mut |b, at| {
                    b.across_lanes(n, Some((simd, count)), |b, i| {
                        let mut at = at.to_vec();
                        at[last] = i;
                        b.store(root, &at)
                    })
                })
            })?;
            b.push(Stmt::Loop {
                var: simd,
                exec: Exec::Simd,
                carries: Vec::new(),
                body,
            });
            Ok(())
        })?;
        self.k.body = vec![Stmt::Loop {
            var: group,
            exec: Exec::Group(0),
            carries: Vec::new(),
            body,
        }];
        Ok(self.finish())
    }

    /// Verteilt die Achsen `outer` zeilenweise: je Gruppe `units` aufeinanderfolgende Elemente.
    fn rows(&mut self, outer: &[usize], dims: &[u64], units: i64, at: &mut [Ix]) -> Places {
        let outer_dims: Vec<u64> = outer.iter().map(|&a| dims[a]).collect();
        let total: i64 = outer_dims.iter().map(|&d| d as i64).product();
        let groups = (total + units - 1) / units;
        let split = (groups > 1).then(|| (self.var(groups, 0), self.var(units, 0)));
        let linear = self.var(total, 0);
        let index = unravel(&Ix::var(linear), &outer_dims, &self.k);
        for (&a, i) in outer.iter().zip(index) {
            at[a] = i;
        }
        let Some((group, unit)) = split else {
            return Places {
                group: None,
                unit: Some(linear),
                lets: Vec::new(),
            };
        };
        let parts = [(&Ix::var(group), units), (&Ix::var(unit), 1)];
        Places {
            group: Some(group),
            unit: Some(unit),
            lets: vec![(linear, Ix::sum(parts, 0, &self.k))],
        }
    }

    /// Verteilt die Achsen `outer` in rechteckigen Bloecken, einer je Gruppe.
    fn blocks(
        &mut self,
        outer: &[usize],
        dims: &[u64],
        block: &[(u8, i64)],
        at: &mut [Ix],
    ) -> Places {
        let block: Vec<(usize, i64)> = block
            .iter()
            .map(|&(a, n)| (usize::from(a), n))
            .filter(|(a, _)| outer.contains(a))
            .map(|(a, n)| (a, n.clamp(1, dims[a] as i64)))
            .collect();
        let size = |a: usize| block.iter().find(|b| b.0 == a).map_or(1, |b| b.1);
        let sizes: Vec<u64> = block.iter().map(|b| b.1 as u64).collect();
        let counts: Vec<u64> = outer
            .iter()
            .map(|&a| dims[a].div_ceil(size(a) as u64))
            .collect();
        let (units, groups): (u64, u64) = (sizes.iter().product(), counts.iter().product());
        let group = (groups > 1).then(|| self.var(groups as i64, 0));
        let unit = self.var(units as i64, 0);
        let start = group.map_or(Ix::constant(0), Ix::var);
        let start = unravel(&start, &counts, &self.k);
        let within = unravel(&Ix::var(unit), &sizes, &self.k);
        let mut lets = Vec::new();
        for ((&a, start), &count) in outer.iter().zip(start).zip(&counts) {
            let own = block.iter().position(|b| b.0 == a);
            let own = own.map_or(Ix::constant(0), |i| within[i].clone());
            let ix = Ix::sum([(&start, size(a)), (&own, 1)], 0, &self.k);
            at[a] = if count > 1 && size(a) > 1 {
                let var = self.var(dims[a] as i64, 0);
                lets.push((var, ix));
                Ix::var(var)
            } else {
                ix
            };
        }
        Places {
            group,
            unit: Some(unit),
            lets,
        }
    }

    /// Rechnet das Matrixprodukt `c` in Kacheln, eine je SIMD-Gruppe, und den Rest des Kernels auf
    /// deren Elementen. `None`, wenn die Speicherlage oder der Weg zur Ausgabe es nicht zulaesst.
    pub fn tiled(mut self, root: Root, c: NodeId, s: &Schedule) -> Res<Option<Lowered>> {
        let axes = self.r.contractions[&c];
        let Op::Reduce {
            axes: reduced, x, ..
        } = &self.r.graph.node(c).op
        else {
            return Ok(None);
        };
        let Op::Binary(BinaryOp::Mul, xa, xb) = self.r.graph.node(*x).op else {
            return Ok(None);
        };
        let full = self.r.graph.dims(*x).to_vec();
        if full.contains(&0) {
            return Ok(None);
        }
        let is_reduced = |a: usize| reduced.contains(&(a as u8));
        let batch: Vec<usize> = (0..full.len())
            .filter(|&a| !is_reduced(a) && a != axes.rows && a != axes.cols)
            .collect();
        let batch_dims: Vec<u64> = batch.iter().map(|&a| full[a]).collect();

        // Umgebung: Gruppen ueber Spalten, Zeilen und Stapel.
        let groups = batch_dims.iter().product::<u64>() as i64;
        let group = self.var(groups, 0);
        let (m, n) = (full[axes.rows] as i64, full[axes.cols] as i64);
        let tile = s.tile.unwrap_or_else(|| default_tile(m, n, groups));
        let (rows, row_tiles) = self.tile_axis(m, tile[0]);
        let (cols, col_tiles) = self.tile_axis(n, tile[1]);
        let extent = |v: VarId| self.k.vars[v.index()];
        let gang = [
            s.gang[0].clamp(1, extent(row_tiles)),
            s.gang[1].clamp(1, extent(col_tiles)),
        ];
        let simd = self.var(gang[0] * gang[1], 0);
        let mut at = vec![Ix::constant(0); full.len()];
        for (&a, i) in batch
            .iter()
            .zip(unravel(&Ix::var(group), &batch_dims, &self.k))
        {
            at[a] = i;
        }
        at[axes.rows] = Ix::var(rows.var);
        at[axes.cols] = Ix::var(cols.var);

        // Waehlt die innere Achse mit vorlaeufigen Variablen und benennt danach um.
        let known = self.k.vars.len();
        let mut sums = Vec::new();
        for a in (0..full.len()).filter(|&a| is_reduced(a) && full[a] != 1) {
            let v = self.var(full[a] as i64, 0);
            at[a] = Ix::var(v);
            sums.push(v);
        }
        let (Some(a), Some(b)) = (self.operand(xa, &at), self.operand(xb, &at)) else {
            return Ok(None);
        };
        let dtypes = [a.0, b.0, c].map(|n| self.r.graph.ty(n).dtype);
        if dtypes[0] != dtypes[1] || !dtypes[0].is_float() || dtypes[2] != DType::F32 {
            return Ok(None);
        }
        let Some(plan) = self.inner_axis(&a.1, rows.var, &b.1, cols.var, &sums) else {
            return Ok(None);
        };
        let extents: Vec<i64> = sums.iter().map(|v| self.k.vars[v.index()]).collect();
        self.k.vars.truncate(known);
        self.var_level.truncate(known);
        let inner = self.var(plan.extent, 0);
        let over: Vec<(VarId, VarId)> = sums
            .iter()
            .zip(extents)
            .filter(|(v, _)| !plan.merged.contains(v))
            .map(|(&v, n)| (v, self.var(n, 0)))
            .collect();
        let finish = |(node, ix): (NodeId, Ix), own: VarId, step: i64, own_step: i64| {
            let ix = ix.map(
                &|v| {
                    let new = over.iter().find(|(old, _)| *old == v);
                    Ix::var(new.map_or(v, |(_, new)| *new))
                },
                &|v| v,
                &self.k,
            );
            // Achsen der Laenge 1 kommen im Index nicht vor, brauchen aber einen Schritt.
            let missing = |v, step| {
                if ix.linear_in(v) == Some((0, ix.clone())) {
                    step
                } else {
                    0
                }
            };
            let (i, o) = (missing(inner, step), missing(own, own_step));
            let ix = Ix::sum(
                [(&ix, 1), (&Ix::var(inner), i), (&Ix::var(own), o)],
                0,
                &self.k,
            );
            (node, ix)
        };
        let a = finish((a.0, plan.a), rows.var, plan.steps.0, 1);
        let b = finish((b.0, plan.b), cols.var, plan.steps.1, 1);
        let a = (self.source(a.0)?, a.1);
        let b = (self.source(b.0)?, b.1);

        // Rumpf je Element.
        let kept = |a: &usize| !is_reduced(*a);
        let unit = |a: usize| {
            if full[a] == 1 {
                Ix::constant(0)
            } else {
                at[a].clone()
            }
        };
        let result: Vec<Ix> = (0..full.len()).filter(kept).map(unit).collect();
        let acc = AccId(0);
        self.k.accs.push(Acc {
            op: ReduceOp::Sum,
            dtype: DType::F32,
        });
        let Some(to) = self.r.forward(root, c, &result, &self.k) else {
            return Ok(None);
        };
        let mut element = Vec::new();
        let before = self.scoped(false, |t| {
            element = t.scoped(true, |t| {
                let val = t.def(Val::Acc(acc))?;
                t.product = Some((c, result, val));
                t.store(root, &to)
            })?;
            Ok(())
        });
        let mut body = match before {
            Err(LowerError::Unfusable) => return Ok(None),
            other => other?,
        };
        body.push(Stmt::Tile(Box::new(Tile {
            rows,
            cols,
            over: over.into_iter().map(|(_, new)| new).collect(),
            inner,
            acc,
            a,
            b,
            body: element,
        })));
        let mut places = [(row_tiles, row_tiles), (col_tiles, col_tiles)];
        if gang != [1, 1] {
            let within = unravel(&Ix::var(simd), &gang.map(|g| g as u64), &self.k);
            for (((_, place), gang), within) in places.iter_mut().zip(gang).zip(within) {
                let var = *place;
                let count = self.k.vars[var.index()];
                *place = self.var((count + gang - 1) / gang, 0);
                let ix = Ix::sum([(&Ix::var(*place), gang), (&within, 1)], 0, &self.k);
                body = vec![Stmt::Let { var, ix, body }];
            }
        }
        let loops = [
            (simd, Exec::Simd),
            (places[1].1, Exec::Group(0)),
            (places[0].1, Exec::Group(1)),
            (group, Exec::Group(2)),
        ];
        for (var, exec) in loops {
            body = vec![Stmt::Loop {
                var,
                exec,
                carries: Vec::new(),
                body,
            }];
        }
        self.k.body = body;
        Ok(Some(self.finish()))
    }

    /// Kachelachse ueber 0..n und die Variable, die ihre Kacheln zaehlt.
    fn tile_axis(&mut self, n: i64, size: i64) -> (TileAxis, VarId) {
        let tiles = self.var((n + size - 1) / size, 0);
        let axis = TileAxis {
            step: self.var(size, 1),
            var: self.var(n, 1),
            at: Ix::sum([(&Ix::var(tiles), size)], 0, &self.k),
        };
        (axis, tiles)
    }

    /// Puffer und Index hinter Views und der Umwandlung schmaler Typen nach f32.
    fn operand(&self, mut n: NodeId, at: &[Ix]) -> Option<(NodeId, Ix)> {
        let mut at = at.to_vec();
        loop {
            if self.r.is_buffer(n) {
                let strides = self.r.strides(n);
                return Some((n, Ix::sum(at.iter().zip(strides), 0, &self.k)));
            }
            match &self.r.graph.node(n).op {
                Op::Cast(DType::F32, x) => n = *x,
                Op::View(v, x) => {
                    at = view_index(v, self.r.graph.dims(*x), &at, &self.k)?;
                    n = *x;
                }
                _ => return None,
            }
        }
    }

    /// Sucht unter den Summenachsen eine, entlang der beide Operanden zu `matmul2d` passen, und
    /// fasst weitere damit zusammen, solange sie in beiden Puffern lueckenlos anschliessen.
    fn inner_axis(&self, a: &Ix, i: VarId, b: &Ix, j: VarId, sums: &[VarId]) -> Option<Inner> {
        let extent = |v: VarId| self.k.vars[v.index()];
        let step = |e: &Ix, v: VarId| e.linear_in(v).map(|(c, _)| c);
        // Ein Operand, der ueber seine eigene Achse wiederholt wird, hat dort keinen Schritt.
        let moves = |e: &Ix, v| extent(v) == 1 || step(e, v).is_some_and(|c| c > 0);
        if !moves(a, i) || !moves(b, j) {
            return None;
        }
        let unit = |e: &Ix, v| extent(v) == 1 || step(e, v) == Some(1);
        let (row_unit, col_unit) = (unit(a, i), unit(b, j));
        let steps: Vec<(VarId, i64, i64)> = sums
            .iter()
            .map(|&v| Some((v, step(a, v)?, step(b, v)?)))
            .collect::<Option<_>>()?;
        if steps.is_empty() {
            return Some(Inner {
                extent: 1,
                merged: Vec::new(),
                steps: (1, 1),
                a: a.clone(),
                b: b.clone(),
            });
        }
        let mut best: Option<Inner> = None;
        for &(first, ca, cb) in &steps {
            let fits = |c: i64, own: bool| c == 1 || (c > 1 && own);
            if !fits(ca, row_unit) || !fits(cb, col_unit) {
                continue;
            }
            let (mut merged, mut n) = (vec![first], extent(first));
            while let Some((v, ..)) = steps
                .iter()
                .find(|(v, x, y)| !merged.contains(v) && *x == ca * n && *y == cb * n)
            {
                merged.push(*v);
                n *= extent(*v);
            }
            if best.as_ref().is_none_or(|b| n > b.extent) {
                let without = |e: &Ix| {
                    let mut e = e.clone();
                    for v in &merged {
                        e = e.linear_in(*v).map_or(e, |(_, rest)| rest);
                    }
                    e
                };
                let (a, b) = (without(a), without(b));
                best = Some(Inner {
                    extent: n,
                    merged,
                    steps: (ca, cb),
                    a,
                    b,
                });
            }
        }
        best
    }

    fn finish(self) -> Lowered {
        Lowered {
            kernel: self.k,
            sources: self.sources,
        }
    }

    // --- Schleifen und Werte

    /// Sequenzielle Schleifen ueber `axes`, aussen zuerst.
    fn nest(
        &mut self,
        axes: &[usize],
        dims: &[u64],
        at: &mut Vec<Ix>,
        vars: &mut Vec<Option<VarId>>,
        body: &mut dyn FnMut(&mut Self, &[Ix]) -> Res<()>,
    ) -> Res<()> {
        let Some((&a, rest)) = axes.split_first() else {
            return body(self, at);
        };
        let var = self.inner_var(int(dims[a])?);
        at[a] = Ix::var(var);
        vars[a] = Some(var);
        let body = self.scoped(false, |b| b.nest(rest, dims, at, vars, body))?;
        self.push(Stmt::Loop {
            var,
            exec: Exec::Seq,
            carries: Vec::new(),
            body,
        });
        Ok(())
    }

    /// Verteilt 0..n auf die Spuren, mit `simds` = (Variable, Anzahl) zugleich auf SIMD-Gruppen.
    fn across_lanes(
        &mut self,
        n: i64,
        simds: Option<(VarId, i64)>,
        f: impl FnOnce(&mut Self, Ix) -> Res<()>,
    ) -> Res<()> {
        let lane = self.inner_var(n.min(LANES));
        let share = self.share(lane, simds);
        let body = self.scoped(true, |b| {
            if n <= share.step {
                return b.element(n, Some(&share), &Ix::constant(0), f);
            }
            let var = b.inner_var((n + share.step - 1) / share.step);
            let body = b.scoped(false, |b| b.element(n, Some(&share), &Ix::var(var), f))?;
            b.push(Stmt::Loop {
                var,
                exec: Exec::Seq,
                carries: Vec::new(),
                body,
            });
            Ok(())
        })?;
        self.push(Stmt::Loop {
            var: lane,
            exec: Exec::Lane,
            carries: Vec::new(),
            body,
        });
        Ok(())
    }

    /// Anteil der Spur `lane`, mit `simds` innerhalb der SIMD-Gruppe dieser Variablen.
    fn share(&self, lane: VarId, simds: Option<(VarId, i64)>) -> Share {
        match simds {
            // Eine Variable mit nur einem Wert stoert den Beweis, dass Stores disjunkt sind.
            None | Some((_, 1)) => Share {
                own: Ix::var(lane),
                step: LANES,
            },
            Some((simd, count)) => Share {
                own: Ix::sum([(&Ix::var(simd), LANES), (&Ix::var(lane), 1)], 0, &self.k),
                step: count * LANES,
            },
        }
    }

    fn push(&mut self, s: Stmt) {
        if let Some(f) = self.frames.last_mut() {
            f.body.push(s);
        }
    }

    fn scoped(&mut self, lane: bool, f: impl FnOnce(&mut Self) -> Res<()>) -> Res<Vec<Stmt>> {
        self.frames.push(Frame {
            lane,
            ..Frame::default()
        });
        let r = f(self);
        let frame = self.frames.pop().unwrap_or_default();
        r.map(|()| frame.body)
    }

    fn var(&mut self, extent: i64, level: usize) -> VarId {
        self.k.vars.push(extent);
        self.var_level.push(level);
        VarId(self.k.vars.len() as u32 - 1)
    }

    /// Variable des naechsten Rumpfs, der geoeffnet wird.
    fn inner_var(&mut self, extent: i64) -> VarId {
        self.var(extent, self.frames.len())
    }

    fn mem(&mut self, dtype: DType, len: u64, writable: bool) -> Res<MemId> {
        self.k.mems.push(Mem {
            dtype,
            len: int(len)?,
            writable,
        });
        Ok(MemId(self.k.mems.len() as u32 - 1))
    }

    /// Aeusserster Rumpf, in dem `e` berechnet werden kann.
    fn level(&self, e: &Ix) -> usize {
        let mut level = 0;
        e.visit(&mut |a| {
            level = level.max(match a {
                Atom::Var(v) => self.var_level[v.index()],
                Atom::Data(v) => self.val_level[v.index()],
                _ => 0,
            });
        });
        level
    }

    /// Definiert einen Wert so weit aussen wie moeglich; gleiche Werte werden geteilt.
    fn def(&mut self, v: Val) -> Res<ValId> {
        let operands = v.operands();
        let operands = operands.iter().map(|o| self.val_level[o.index()]);
        let level = match &v {
            Val::Acc(_) => self.frames.len() - 1,
            v => operands
                .max()
                .max(v.index().map(|e| self.level(e)))
                .unwrap_or(0),
        };
        if let Some(&id) = self.frames[level].values.get(&v) {
            return Ok(id);
        }
        let dtype = self.dtype(&v);
        let id = ValId(self.k.vals.len() as u32);
        self.k.vals.push((v.clone(), dtype));
        self.val_level.push(level);
        let frame = &mut self.frames[level];
        frame.body.push(Stmt::Def(id));
        frame.values.insert(v, id);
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

    // --- Knoten

    /// Berechnet das Element `at` der Domaene und schreibt es nach `root`.
    fn store(&mut self, root: Root, at: &[Ix]) -> Res<()> {
        let node = self.r.domain(root);
        let val = if root.copy || node != root.node {
            self.emit(node, at)?
        } else {
            self.compute(node, at)?
        };
        let ty = self.r.graph.ty(root.node);
        let strides = self.r.strides(root.node);
        let shifted = match &self.r.graph.node(root.node).op {
            Op::View(ViewOp::Pad { lo, .. }, _) if !root.copy => shift(at, lo, &self.k),
            _ => at.to_vec(),
        };
        let to = Ix::sum(shifted.iter().zip(strides), 0, &self.k);
        let mem = self.mem(ty.dtype, ty.shape.numel(), true)?;
        self.push(Stmt::Store { mem, at: to, val });
        Ok(())
    }

    /// Lesbarer Parameter fuer den Puffer von `n`.
    fn source(&mut self, n: NodeId) -> Res<MemId> {
        if let Some(i) = self.sources.iter().position(|&s| s == n) {
            return Ok(MemId(i as u32));
        }
        self.sources.push(n);
        let ty = self.r.graph.ty(n);
        self.mem(ty.dtype, ty.shape.numel(), false)
    }

    fn load(&mut self, n: NodeId, at: &[Ix]) -> Res<ValId> {
        let at = Ix::sum(at.iter().zip(self.r.strides(n)), 0, &self.k);
        let mem = self.source(n)?;
        self.def(Val::Load { mem, at })
    }

    /// Element `at` des Knotens: geladen, wenn er in einem Puffer liegt, sonst hier berechnet.
    fn emit(&mut self, n: NodeId, at: &[Ix]) -> Res<ValId> {
        let key = (n, at.to_vec());
        if let Some(&v) = self.frames.iter().find_map(|f| f.nodes.get(&key)) {
            return Ok(v);
        }
        let v = if self.r.is_buffer(n) {
            self.load(n, at)?
        } else {
            self.compute(n, at)?
        };
        self.frames[self.val_level[v.index()]].nodes.insert(key, v);
        Ok(v)
    }

    fn compute(&mut self, n: NodeId, at: &[Ix]) -> Res<ValId> {
        if let Some((c, here, val)) = &self.product
            && *c == n
        {
            // An anderer Stelle liegt das Element auf einer anderen Kachel.
            return (here == at).then_some(*val).ok_or(LowerError::Unfusable);
        }
        let r = self.r;
        let v = match &r.graph.node(n).op {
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
            Op::View(ViewOp::Pad { lo, value, .. }, x) => return self.padded(*x, at, lo, *value),
            Op::View(v, x) => {
                let from = r.graph.dims(*x);
                let at = view_index(v, from, at, &self.k).ok_or(LowerError::Unfusable)?;
                return self.emit(*x, &at);
            }
            Op::Gather { data, axis, index } => {
                let (a, dims) = (usize::from(*axis), r.graph.dims(*data));
                let end = a + r.graph.dims(*index).len();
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

    /// Ausserhalb von `x` gilt der Fuellwert. Geladen wird immer, aber mit begrenztem Index; das
    /// spart Verzweigungen und haelt jeden Zugriff beweisbar im Puffer.
    fn padded(&mut self, x: NodeId, at: &[Ix], lo: &[u64], value: Scalar) -> Res<ValId> {
        let r = self.r;
        let dims = r.graph.dims(x);
        let mut src = Vec::with_capacity(at.len());
        let mut inside: Option<ValId> = None;
        for ((a, &lo), &d) in at.iter().zip(lo).zip(dims) {
            let ix = Ix::sum([(a, 1)], -int(lo)?, &self.k);
            let (range, d) = (ix.range(&self.k), int(d)?);
            if range.within(d) {
                src.push(ix);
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
            src.push(ix.limit(d, &self.k));
        }
        let v = self.emit(x, &src)?;
        let Some(c) = inside else { return Ok(v) };
        let fill = self.def(Val::Const(value))?;
        self.def(Val::Select(c, v, fill))
    }

    // --- Reduktionen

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
                over.push(Over { axis, n: int(d)? });
            }
            let kept = if reduced { None } else { kept.next() };
            full.push(kept.cloned().unwrap_or_default());
        }
        let v = if over.iter().any(|o| o.n == 0) {
            self.def(Val::Const(neutral(acc)?))?
        } else if over.is_empty() {
            let v = self.emit(x, &full)?;
            let v = self.cast(wide, v)?;
            if op == ReduceOp::Sum && dtype.is_float() {
                // 0 + x ist nicht x: aus -0.0 wird +0.0.
                let zero = self.def(Val::Const(neutral(acc)?))?;
                self.def(Val::Binary(BinaryOp::Add, v, zero))?
            } else {
                v
            }
        } else {
            self.hoisted(acc, over, x, &full)?
        };
        self.cast(dtype, v)
    }

    /// Baut die Schleifen im aeussersten Rumpf, der alle Indizes kennt.
    fn hoisted(&mut self, acc: Acc, over: Vec<Over>, x: NodeId, at: &[Ix]) -> Res<ValId> {
        let level = at.iter().map(|e| self.level(e)).max().unwrap_or(0);
        self.record(at, level);
        let deeper = self.frames.split_off(level + 1);
        let v = if self.split > 1 && self.frames.len() == 1 {
            self.fold_simds(acc, &over, x, at)
        } else if self.lanes && !self.frames.iter().any(|f| f.lane) {
            self.fold_lanes(acc, &over, x, at, None)
        } else {
            self.fold(acc, &over, None, x, at)
        }?;
        self.frames.extend(deeper);
        Ok(v)
    }

    /// Merkt sich, von welchen Schleifen das Ergebnis abhaengt.
    fn record(&mut self, at: &[Ix], level: usize) {
        let mut vars = BTreeSet::new();
        let mut data = false;
        for e in at {
            e.visit(&mut |a| match a {
                Atom::Var(v) => {
                    vars.insert(*v);
                }
                Atom::Data(_) => data = true,
                _ => {}
            });
        }
        if data {
            // Ein geladener Index haengt hoechstens von allem ab, was dort sichtbar ist.
            let visible = (0..self.k.vars.len()).filter(|&v| self.var_level[v] <= level);
            vars.extend(visible.map(|v| VarId(v as u32)));
        }
        self.reductions.push(vars);
    }

    fn cast(&mut self, d: DType, v: ValId) -> Res<ValId> {
        if self.k.vals[v.index()].1 == d {
            return Ok(v);
        }
        self.def(Val::Cast(d, v))
    }

    /// Eine Phase: jede SIMD-Gruppe reduziert ihren Teil der letzten Achse.
    fn fold_simds(&mut self, acc: Acc, over: &[Over], x: NodeId, at: &[Ix]) -> Res<ValId> {
        let n = over.last().map_or(1, |o| o.n);
        let count = self.split.min((n + LANES - 1) / LANES);
        self.accumulate(acc, count, Exec::Simd, |b, to, simd| {
            let val = b.fold_lanes(acc, over, x, at, Some((simd, count)))?;
            b.push(Stmt::Accumulate { acc: to, val });
            Ok(())
        })
    }

    /// Jede Spur reduziert ihren Teil der letzten Achse, danach werden die Spuren vereinigt.
    fn fold_lanes(
        &mut self,
        acc: Acc,
        over: &[Over],
        x: NodeId,
        at: &[Ix],
        simds: Option<(VarId, i64)>,
    ) -> Res<ValId> {
        let Some((last, rest)) = over.split_last() else {
            return self.fold(acc, over, None, x, at);
        };
        self.accumulate(acc, last.n.min(LANES), Exec::Lane, |b, to, lane| {
            let share = b.share(lane, simds);
            if last.n <= share.step {
                return b.element(last.n, Some(&share), &Ix::constant(0), |b, i| {
                    let mut at = at.to_vec();
                    at[last.axis] = i;
                    let val = b.fold(acc, rest, None, x, &at)?;
                    b.push(Stmt::Accumulate { acc: to, val });
                    Ok(())
                });
            }
            let val = b.fold(acc, over, Some(&share), x, at)?;
            b.push(Stmt::Accumulate { acc: to, val });
            Ok(())
        })
    }

    /// Reduziert `x` ueber die Achsen `over`, je Schleife mit eigenem Akkumulator; von der letzten
    /// Achse nur den Anteil `share`.
    fn fold(
        &mut self,
        acc: Acc,
        over: &[Over],
        share: Option<&Share>,
        x: NodeId,
        at: &[Ix],
    ) -> Res<ValId> {
        let Some((&first, rest)) = over.split_first() else {
            let v = self.emit(x, at)?;
            return self.cast(acc.dtype, v);
        };
        let mine = share.filter(|_| rest.is_empty());
        let count = mine.map_or(first.n, |s| (first.n + s.step - 1) / s.step);
        let one = |b: &mut Self, to: AccId, position: &Ix| {
            b.element(first.n, mine, position, |b, i| {
                let mut at = at.to_vec();
                at[first.axis] = i;
                let val = b.fold(acc, rest, share, x, &at)?;
                b.push(Stmt::Accumulate { acc: to, val });
                Ok(())
            })
        };
        let Some(size) = block_size(count) else {
            let copies: i64 = count * rest.iter().map(|o| o.n).product::<i64>();
            let exec = if copies <= self.unroll {
                Exec::Unroll
            } else {
                Exec::Seq
            };
            return self.accumulate(acc, count, exec, |b, to, i| one(b, to, &Ix::var(i)));
        };
        let blocks = (count + size - 1) / size;
        self.accumulate(acc, blocks, Exec::Seq, |b, total, outer| {
            let val = b.accumulate(acc, size, Exec::Seq, |b, part, inner| {
                let ix = Ix::sum([(&Ix::var(outer), size), (&Ix::var(inner), 1)], 0, &b.k);
                one(b, part, &ix)
            })?;
            b.push(Stmt::Accumulate { acc: total, val });
            Ok(())
        })
    }

    /// Bindet das Element an `position` des Anteils an einer Achse 0..n, falls es existiert.
    fn element(
        &mut self,
        n: i64,
        share: Option<&Share>,
        position: &Ix,
        f: impl FnOnce(&mut Self, Ix) -> Res<()>,
    ) -> Res<()> {
        let ix = match share {
            Some(s) => Ix::sum([(position, s.step), (&s.own, 1)], 0, &self.k),
            None => position.clone(),
        };
        if ix.range(&self.k).within(n) {
            return f(self, ix);
        }
        let var = self.inner_var(n);
        let body = self.scoped(false, |b| f(b, Ix::var(var)))?;
        self.push(Stmt::Let { var, ix, body });
        Ok(())
    }

    /// Schleife ueber 0..n mit neuem Akkumulator; liefert dessen Endwert.
    fn accumulate(
        &mut self,
        acc: Acc,
        n: i64,
        exec: Exec,
        body: impl FnOnce(&mut Self, AccId, VarId) -> Res<()>,
    ) -> Res<ValId> {
        self.k.accs.push(acc);
        let to = AccId(self.k.accs.len() as u32 - 1);
        let var = self.inner_var(n);
        let body = self.scoped(exec == Exec::Lane, |b| body(b, to, var))?;
        self.push(Stmt::Loop {
            var,
            exec,
            carries: vec![to],
            body,
        });
        self.def(Val::Acc(to))
    }
}

/// Verteilung der parallelen Achsen: Variable der Gruppe und des Threads bzw. der SIMD-Gruppe, dazu
/// die Achsenvariablen, die daraus folgen.
struct Places {
    group: Option<VarId>,
    unit: Option<VarId>,
    lets: Vec<(VarId, Ix)>,
}

/// Gewaehlte innere Achse eines Matrixprodukts.
struct Inner {
    extent: i64,
    /// Summenachsen, die darin aufgehen; aus `a` und `b` schon entfernt.
    merged: Vec<VarId>,
    /// Schritt in den beiden Operanden.
    steps: (i64, i64),
    a: Ix,
    b: Ix,
}

/// Quellindex einer View, ausser Pad.
pub fn view_index(v: &ViewOp, from: &[u64], at: &[Ix], r: &impl Ranges) -> Option<Vec<Ix>> {
    Some(match v {
        ViewOp::Reshape(to) => unravel(&flat(at, to.dims(), r), from, r),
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
            .map(|(a, (&start, &step))| Ix::sum([(a, step as i64)], start as i64, r))
            .collect(),
        ViewOp::Window {
            axis,
            stride,
            dilation,
            ..
        } => {
            let a = usize::from(*axis);
            let parts = [(&at[a], *stride as i64), (&at[a + 1], *dilation as i64)];
            [&at[..a], &[Ix::sum(parts, 0, r)], &at[a + 2..]].concat()
        }
        ViewOp::Pad { .. } => return None,
    })
}

/// Laufen die Ladezugriffe ueberwiegend entlang einer reduzierten oder inneren Achse durch den
/// Speicher? `outer` sind die uebrigen Variablen.
fn reduces_along_memory(k: &Kernel, outer: &BTreeSet<VarId>) -> bool {
    let counts = crate::cost::evaluations(k);
    let (mut along, mut across) = (0.0, 0.0);
    for ((v, _), n) in k.vals.iter().zip(counts) {
        let Val::Load { at, .. } = v else { continue };
        for (a, c) in at.terms() {
            if let (Atom::Var(v), 1) = (a, c)
                && k.vars[v.index()] > 1
            {
                *if outer.contains(v) {
                    &mut across
                } else {
                    &mut along
                } += n;
            }
        }
    }
    along > across
}
