//! Gradient Boosting mit Regressionsbaeumen fuer quadratischen Fehler (Friedman 2001), Schwellen aus
//! Quantilen. Deterministisch: gleiche Daten ergeben dasselbe Modell.

/// Lernparameter.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Growth {
    pub trees: usize,
    pub depth: usize,
    /// Anteil, mit dem jeder Baum eingeht.
    pub rate: f64,
    /// Kleinstes Gewicht eines Blatts.
    pub leaf: f64,
    /// Zieht Blattwerte zur 0.
    pub shrink: f64,
}

/// So viele Klassen je Merkmal beim Suchen der Schwellen.
const BINS: usize = 64;

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Node {
    Leaf(f64),
    /// `x[feature] <= at` nach `low`, sonst nach `high`.
    Split {
        feature: usize,
        at: f64,
        low: usize,
        high: usize,
    },
}

/// Summe von Baeumen; Wurzel ist Knoten 0.
#[derive(Clone, PartialEq, Default, Debug)]
pub struct Forest {
    pub trees: Vec<Vec<Node>>,
}

impl Forest {
    pub fn predict(&self, x: &[f64]) -> f64 {
        self.trees.iter().map(|t| walk(t, x)).sum()
    }

    /// Lernt `y` aus den Zeilen `x`; `weight` gewichtet sie.
    pub fn grow(x: &[Vec<f64>], y: &[f64], weight: &[f64], g: Growth) -> Self {
        let cuts = cuts(x);
        let codes: Vec<Vec<u8>> = x
            .iter()
            .map(|row| row.iter().zip(&cuts).map(|(v, c)| code(*v, c)).collect())
            .collect();
        let mut rest = y.to_vec();
        let mut forest = Self::default();
        for _ in 0..g.trees {
            let mut tree = Vec::new();
            let rows: Vec<usize> = (0..x.len()).collect();
            let data = Data {
                codes: &codes,
                cuts: &cuts,
                rest: &rest,
                weight,
            };
            let bins = data.bins(&rows);
            data.split(rows, bins, g.depth, g, &mut tree);
            for (r, row) in rest.iter_mut().zip(x) {
                *r -= walk(&tree, row);
            }
            forest.trees.push(tree);
        }
        forest
    }
}

fn walk(tree: &[Node], x: &[f64]) -> f64 {
    let mut at = 0;
    loop {
        match tree[at] {
            Node::Leaf(v) => return v,
            Node::Split {
                feature,
                at: cut,
                low,
                high,
            } => {
                at = if x[feature] <= cut { low } else { high };
            }
        }
    }
}

/// Je Merkmal hoechstens `BINS - 1` Schwellen, jede in der Mitte zwischen zwei vorkommenden Werten.
fn cuts(x: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let features = x.first().map_or(0, Vec::len);
    let one = |f: usize| {
        let mut all: Vec<f64> = x.iter().map(|r| r[f]).collect();
        all.sort_by(f64::total_cmp);
        all.dedup();
        let gaps = all.len().saturating_sub(1);
        let step = gaps.div_ceil(BINS - 1).max(1);
        let ends = (0..gaps).skip(step / 2).step_by(step);
        ends.map(|i| f64::midpoint(all[i], all[i + 1])).collect()
    };
    (0..features).map(one).collect()
}

fn code(v: f64, cuts: &[f64]) -> u8 {
    cuts.partition_point(|&c| c < v) as u8
}

/// (Summe Rest * Gewicht, Summe Gewicht) je Merkmal und Klasse.
type Bins = Vec<[(f64, f64); BINS]>;

struct Data<'a> {
    codes: &'a [Vec<u8>],
    cuts: &'a [Vec<f64>],
    rest: &'a [f64],
    weight: &'a [f64],
}

impl Data<'_> {
    fn bins(&self, rows: &[usize]) -> Bins {
        let mut bins = vec![[(0.0, 0.0); BINS]; self.cuts.len()];
        for &r in rows {
            let (weight, rest) = (self.weight[r], self.rest[r] * self.weight[r]);
            for (b, &c) in bins.iter_mut().zip(&self.codes[r]) {
                let b = &mut b[usize::from(c)];
                b.0 += rest;
                b.1 += weight;
            }
        }
        bins
    }

    /// Haengt den Teilbaum fuer `rows` an und liefert seine Wurzel. `bins` gehoert zu `rows`.
    fn split(
        &self,
        rows: Vec<usize>,
        bins: Bins,
        depth: usize,
        g: Growth,
        tree: &mut Vec<Node>,
    ) -> usize {
        let sum: f64 = rows.iter().map(|&r| self.rest[r] * self.weight[r]).sum();
        let weight: f64 = rows.iter().map(|&r| self.weight[r]).sum();
        let here = tree.len();
        tree.push(Node::Leaf(g.rate * sum / (weight + g.shrink)));
        if depth == 0 {
            return here;
        }
        let score = |s: f64, w: f64| s * s / (w + g.shrink);
        let mut best = (1e-12, 0, 0);
        for (f, (cuts, bins)) in self.cuts.iter().zip(&bins).enumerate() {
            let (mut s, mut w) = (0.0, 0.0);
            for (c, b) in bins.iter().enumerate().take(cuts.len()) {
                s += b.0;
                w += b.1;
                if w < g.leaf || weight - w < g.leaf {
                    continue;
                }
                let gain = score(s, w) + score(sum - s, weight - w) - score(sum, weight);
                if gain > best.0 {
                    best = (gain, f, c);
                }
            }
        }
        let (gain, feature, c) = best;
        if gain <= 1e-12 {
            return here;
        }
        let (low, high): (Vec<usize>, Vec<usize>) = rows
            .into_iter()
            .partition(|&r| usize::from(self.codes[r][feature]) <= c);
        let (of_low, of_high) = if depth == 1 {
            (Bins::new(), Bins::new())
        } else if low.len() < high.len() {
            let small = self.bins(&low);
            let large = minus(bins, &small);
            (small, large)
        } else {
            let small = self.bins(&high);
            (minus(bins, &small), small)
        };
        let low = self.split(low, of_low, depth - 1, g, tree);
        let high = self.split(high, of_high, depth - 1, g, tree);
        let at = self.cuts[feature][c];
        tree[here] = Node::Split {
            feature,
            at,
            low,
            high,
        };
        here
    }
}

/// Was nicht im einen Teil liegt, liegt im anderen: nur der kleinere wird gezaehlt.
fn minus(mut all: Bins, part: &Bins) -> Bins {
    for (a, p) in all.iter_mut().zip(part) {
        for (a, p) in a.iter_mut().zip(p) {
            a.0 -= p.0;
            a.1 -= p.1;
        }
    }
    all
}

#[cfg(test)]
mod tests {
    use super::*;

    const GROWTH: Growth = Growth {
        trees: 60,
        depth: 3,
        rate: 0.3,
        leaf: 1.0,
        shrink: 0.0,
    };

    fn grid() -> Vec<Vec<f64>> {
        let at = |i: i32| vec![f64::from(i % 20), f64::from(i / 20), 7.0];
        (0..400).map(at).collect()
    }

    #[test]
    fn learns_an_interaction_and_ignores_a_constant_feature() {
        let x = grid();
        let y: Vec<f64> = x
            .iter()
            .map(|r| if r[0] > 9.0 && r[1] > 4.0 { 3.0 } else { -1.0 })
            .collect();
        let f = Forest::grow(&x, &y, &vec![1.0; x.len()], GROWTH);
        for (row, y) in x.iter().zip(&y) {
            assert!((f.predict(row) - y).abs() < 1e-3, "{row:?}");
        }
        assert_eq!(f, Forest::grow(&x, &y, &vec![1.0; x.len()], GROWTH));
        assert!((f.predict(&[9.4, 19.0, 0.0]) + 1.0).abs() < 1e-3);
    }

    #[test]
    fn weights_count_and_small_leaves_are_refused() {
        let x = vec![vec![0.0], vec![1.0]];
        let g = Growth {
            trees: 1,
            depth: 1,
            rate: 1.0,
            leaf: 2.0,
            shrink: 0.0,
        };
        let mean = Forest::grow(&x, &[0.0, 4.0], &[1.0, 3.0], g);
        assert_eq!((mean.predict(&[0.0]), mean.predict(&[1.0])), (3.0, 3.0));
        let split = Forest::grow(&x, &[0.0, 4.0], &[2.0, 3.0], g);
        assert_eq!((split.predict(&[0.0]), split.predict(&[1.0])), (0.0, 4.0));
    }

    #[test]
    fn many_values_share_bins() {
        let x: Vec<Vec<f64>> = (0..5000).map(|i| vec![f64::from(i)]).collect();
        let y: Vec<f64> = (0..5000).map(|i| f64::from(u8::from(i >= 2500))).collect();
        let f = Forest::grow(&x, &y, &vec![1.0; 5000], GROWTH);
        assert!(f.predict(&[100.0]).abs() < 0.05);
        assert!((f.predict(&[4900.0]) - 1.0).abs() < 0.05);
    }
}
