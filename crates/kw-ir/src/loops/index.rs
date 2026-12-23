//! Indexausdruecke: Linearkombinationen ganzzahliger Atome in Normalform.
//!
//! Vereinfacht wird nur beim Bauen (`sum`, `div`, `rem`, `limit`), mit Hilfe der Wertebereiche der
//! Variablen. Jede Regel ist eine Identitaet auf ganzen Zahlen; `div` rundet ab.

use super::{ValId, VarId};
use std::collections::BTreeMap;

#[derive(Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Debug)]
pub enum Atom {
    Var(VarId),
    /// floor(e / n), n > 1
    Div(Box<Ix>, i64),
    /// e - n * floor(e / n), n > 1
    Mod(Box<Ix>, i64),
    /// e auf 0..n begrenzt, n > 0
    Clamp(Box<Ix>, i64),
    /// Ganzzahliger Wert des Kernels, etwa ein geladener Gather-Index.
    Data(ValId),
}

/// `offset` + Summe coef * atom. Terme streng aufsteigend nach Atom, kein Koeffizient ist 0.
#[derive(Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Debug, Default)]
pub struct Ix {
    terms: Vec<(Atom, i64)>,
    offset: i64,
}

/// Geschlossenes Intervall. i128, damit die Analyse selbst nicht ueberlaeuft.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Interval {
    pub min: i128,
    pub max: i128,
}

impl Interval {
    /// Liegt vollstaendig in 0..n.
    pub fn within(self, n: i64) -> bool {
        0 <= self.min && self.max < n.into()
    }

    fn floors(self, n: i64) -> (i128, i128) {
        (self.min.div_euclid(n.into()), self.max.div_euclid(n.into()))
    }
}

/// Wertebereiche, die der Kernel festlegt.
pub trait Ranges {
    fn var(&self, v: VarId) -> Interval;
    fn data(&self, v: ValId) -> Interval;
}

fn gcd(a: i64, b: i64) -> i64 {
    if b == 0 { a.abs() } else { gcd(b, a % b) }
}

impl Ix {
    pub fn constant(c: i64) -> Self {
        Self {
            terms: Vec::new(),
            offset: c,
        }
    }

    pub fn var(v: VarId) -> Self {
        Self::atom(Atom::Var(v))
    }

    pub fn data(v: ValId) -> Self {
        Self::atom(Atom::Data(v))
    }

    pub(super) fn atom(a: Atom) -> Self {
        Self {
            terms: vec![(a, 1)],
            offset: 0,
        }
    }

    pub fn terms(&self) -> &[(Atom, i64)] {
        &self.terms
    }

    pub fn offset(&self) -> i64 {
        self.offset
    }

    pub fn as_constant(&self) -> Option<i64> {
        self.terms.is_empty().then_some(self.offset)
    }

    /// self = c*v + Rest. `None`, wenn `v` auch innerhalb von div, mod oder clamp vorkommt.
    pub fn linear_in(&self, v: VarId) -> Option<(i64, Self)> {
        let mut rest = self.clone();
        let mut c = 0;
        rest.terms.retain(|(a, k)| {
            let hit = *a == Atom::Var(v);
            c += if hit { *k } else { 0 };
            !hit
        });
        let mut nested = false;
        rest.visit(&mut |a| nested |= *a == Atom::Var(v));
        (!nested).then_some((c, rest))
    }

    /// Anzahl der Atome einschliesslich verschachtelter.
    fn size(&self) -> usize {
        let nested = |a: &Atom| match a {
            Atom::Div(e, _) | Atom::Mod(e, _) | Atom::Clamp(e, _) => e.size(),
            Atom::Var(_) | Atom::Data(_) => 0,
        };
        self.terms.iter().map(|(a, _)| 1 + nested(a)).sum()
    }

    pub fn range(&self, r: &impl Ranges) -> Interval {
        let mut out = Interval {
            min: self.offset.into(),
            max: self.offset.into(),
        };
        for (a, c) in &self.terms {
            let (x, c) = (atom_range(a, r), i128::from(*c));
            out.min += (x.min * c).min(x.max * c);
            out.max += (x.min * c).max(x.max * c);
        }
        out
    }

    pub fn eval(&self, var: &impl Fn(VarId) -> i64, data: &impl Fn(ValId) -> i64) -> i64 {
        let atom = |a: &Atom| match a {
            Atom::Var(v) => var(*v),
            Atom::Data(v) => data(*v),
            Atom::Div(e, n) => e.eval(var, data).div_euclid(*n),
            Atom::Mod(e, n) => e.eval(var, data).rem_euclid(*n),
            Atom::Clamp(e, n) => e.eval(var, data).clamp(0, n - 1),
        };
        self.offset + self.terms.iter().map(|(a, c)| atom(a) * c).sum::<i64>()
    }

    /// Summe c_i * e_i + offset; fasst nur gleiche Atome zusammen.
    pub(super) fn raw_sum<'a>(
        parts: impl IntoIterator<Item = (&'a Self, i64)>,
        mut offset: i64,
    ) -> Self {
        let mut terms: BTreeMap<Atom, i64> = BTreeMap::new();
        for (e, c) in parts {
            offset += e.offset * c;
            for (a, k) in &e.terms {
                *terms.entry(a.clone()).or_default() += k * c;
            }
        }
        terms.retain(|_, c| *c != 0);
        Self {
            terms: terms.into_iter().collect(),
            offset,
        }
    }

    /// Summe c_i * e_i + offset, vereinfacht.
    pub fn sum<'a>(
        parts: impl IntoIterator<Item = (&'a Self, i64)>,
        offset: i64,
        r: &impl Ranges,
    ) -> Self {
        let mut e = Self::raw_sum(parts, offset);
        while let Some(simpler) = e.recombined(r) {
            e = simpler;
        }
        e
    }

    /// Macht aus c*(x mod n) + c*n*(x div n) wieder c*x: setzt x mod n = x - n*(x div n) ein und
    /// behaelt das Ergebnis nur, wenn sich x div n ganz aufhebt, es kleiner ist und der Wertebereich
    /// nicht waechst. Bliebe ein Teil von x div n stehen, waeren die Stellen von x nicht mehr
    /// getrennt, und spaetere Divisionen liessen sich nicht vereinfachen.
    fn recombined(&self, r: &impl Ranges) -> Option<Self> {
        self.terms.iter().find_map(|(a, c)| {
            let Atom::Mod(x, n) = a else { return None };
            let whole = Self::atom(a.clone());
            let quotient = x.div(*n, r);
            let parts = [
                (self, 1),
                (&whole, -c),
                (&**x, *c),
                (&quotient, c.checked_mul(*n)?.checked_neg()?),
            ];
            let e = Self::raw_sum(parts, 0);
            let left = |(a, _): &(Atom, i64)| {
                matches!(a, Atom::Div(..)) && e.terms.iter().any(|(b, _)| a == b)
            };
            let (new, old) = (e.range(r), self.range(r));
            let tight = old.min <= new.min && new.max <= old.max;
            let gone = !quotient.terms.iter().any(left);
            (tight && gone && e.size() < self.size()).then_some(e)
        })
    }

    /// self = n*q + rest. Der Rest bleibt nichtnegativ, wenn es das Ganze war, weil der Codegen
    /// abschneidend dividiert.
    fn split(&self, n: i64, r: &impl Ranges) -> (Self, Self) {
        let (whole, part): (Vec<_>, Vec<_>) =
            self.terms.iter().cloned().partition(|(_, c)| c % n == 0);
        let q = Self {
            terms: whole.into_iter().map(|(a, c)| (a, c / n)).collect(),
            offset: self.offset.div_euclid(n),
        };
        let rest = Self {
            terms: part,
            offset: self.offset.rem_euclid(n),
        };
        if rest.range(r).min < 0 && self.range(r).min >= 0 {
            return (Self::default(), self.clone());
        }
        (q, rest)
    }

    /// self = g*e + low mit 0 <= low < g fuer das groesste g > 1, das n teilt. Liefert (e, low, g).
    fn grouped(&self, n: i64, r: &impl Ranges) -> Option<(Self, Self, i64)> {
        let mut factors: Vec<i64> = self.terms.iter().map(|(_, c)| gcd(n, *c)).collect();
        factors.sort_unstable_by(|a, b| b.cmp(a));
        let mut g = 0;
        factors.into_iter().find_map(|f| {
            g = gcd(g, f);
            let (high, low): (Vec<_>, Vec<_>) =
                self.terms.iter().cloned().partition(|(_, c)| c % g == 0);
            let low = Self {
                terms: low,
                offset: self.offset.rem_euclid(g),
            };
            let e = Self {
                terms: high.into_iter().map(|(a, c)| (a, c / g)).collect(),
                offset: self.offset.div_euclid(g),
            };
            (g > 1 && low.range(r).within(g)).then_some((e, low, g))
        })
    }

    /// floor(self / n), n > 0.
    pub fn div(&self, n: i64, r: &impl Ranges) -> Self {
        if n == 1 {
            return self.clone();
        }
        let (q, rest) = self.split(n, r);
        Self::raw_sum([(&q, 1), (&rest.div_rest(n, r), 1)], 0)
    }

    fn div_rest(self, n: i64, r: &impl Ranges) -> Self {
        let (lo, hi) = self.range(r).floors(n);
        if let (true, Ok(c)) = (lo == hi, i64::try_from(lo)) {
            return Self::constant(c);
        }
        // floor((g*e + low) / (g*m)) = floor(e / m)
        if let Some((e, _, g)) = self.grouped(n, r) {
            return e.div(n / g, r);
        }
        if let ([(a, 1)], 0) = (self.terms.as_slice(), self.offset) {
            match a {
                Atom::Div(x, m) => {
                    if let Some(nm) = n.checked_mul(*m) {
                        return x.div(nm, r);
                    }
                }
                Atom::Mod(x, m) if m % n == 0 => return x.div(n, r).rem(m / n, r),
                _ => {}
            }
        }
        Self::atom(Atom::Div(Box::new(self), n))
    }

    /// self modulo n, Ergebnis in 0..n, n > 0.
    pub fn rem(&self, n: i64, r: &impl Ranges) -> Self {
        if n == 1 {
            return Self::constant(0);
        }
        let (_, rest) = self.split(n, r);
        let (lo, hi) = rest.range(r).floors(n);
        if let (true, Ok(k)) = (lo == hi, i64::try_from(lo)) {
            return Self::raw_sum([(&rest, 1)], -k * n);
        }
        // (g*e + low) mod (g*m) = g*(e mod m) + low
        if let Some((e, low, g)) = rest.grouped(n, r) {
            return Self::raw_sum([(&e.rem(n / g, r), g), (&low, 1)], 0);
        }
        // c*(x mod m) = c*x (mod n), falls n | c*m
        if let Some(e) = rest.without_inner_mod(n)
            && e.range(r).min >= 0
        {
            return e.rem(n, r);
        }
        Self::atom(Atom::Mod(Box::new(rest), n))
    }

    /// Ersetzt jedes c*(x mod m) mit n | c*m durch c*x. `None`, wenn es keines gibt.
    fn without_inner_mod(&self, n: i64) -> Option<Self> {
        let mut found = false;
        let atoms: Vec<Self> = self
            .terms
            .iter()
            .map(|(a, c)| match a {
                Atom::Mod(x, m) if c.checked_mul(*m).is_some_and(|k| k % n == 0) => {
                    found = true;
                    (**x).clone()
                }
                _ => Self::atom(a.clone()),
            })
            .collect();
        let parts = atoms.iter().zip(self.terms.iter().map(|(_, c)| *c));
        let e = Self::raw_sum(parts, self.offset);
        found.then_some(e)
    }

    /// self auf 0..n begrenzt, n > 0.
    pub fn limit(&self, n: i64, r: &impl Ranges) -> Self {
        let range = self.range(r);
        if range.within(n) {
            self.clone()
        } else if n == 1 || range.max <= 0 {
            Self::constant(0)
        } else if range.min >= i128::from(n) - 1 {
            Self::constant(n - 1)
        } else {
            Self::atom(Atom::Clamp(Box::new(self.clone()), n))
        }
    }

    /// Ersetzt Variablen und Werte und vereinfacht neu.
    pub fn map(
        &self,
        var: &impl Fn(VarId) -> Self,
        data: &impl Fn(ValId) -> ValId,
        r: &impl Ranges,
    ) -> Self {
        let atoms: Vec<Self> = self
            .terms
            .iter()
            .map(|(a, _)| match a {
                Atom::Var(v) => var(*v),
                Atom::Data(v) => Self::data(data(*v)),
                Atom::Div(e, n) => e.map(var, data, r).div(*n, r),
                Atom::Mod(e, n) => e.map(var, data, r).rem(*n, r),
                Atom::Clamp(e, n) => e.map(var, data, r).limit(*n, r),
            })
            .collect();
        let parts = atoms.iter().zip(&self.terms).map(|(e, (_, c))| (e, *c));
        Self::sum(parts, self.offset, r)
    }

    /// Alle Atome, auch verschachtelte.
    pub fn visit(&self, f: &mut impl FnMut(&Atom)) {
        for (a, _) in &self.terms {
            f(a);
            if let Atom::Div(e, _) | Atom::Mod(e, _) | Atom::Clamp(e, _) = a {
                e.visit(f);
            }
        }
    }
}

pub fn atom_range(a: &Atom, r: &impl Ranges) -> Interval {
    match a {
        Atom::Var(v) => r.var(*v),
        Atom::Data(v) => r.data(*v),
        Atom::Div(e, n) => {
            let (min, max) = e.range(r).floors(*n);
            Interval { min, max }
        }
        Atom::Mod(e, n) => {
            let (x, n) = (e.range(r), i128::from(*n));
            if x.min.div_euclid(n) == x.max.div_euclid(n) {
                Interval {
                    min: x.min.rem_euclid(n),
                    max: x.max.rem_euclid(n),
                }
            } else {
                Interval { min: 0, max: n - 1 }
            }
        }
        Atom::Clamp(e, n) => {
            let (x, top) = (e.range(r), i128::from(*n) - 1);
            Interval {
                min: x.min.clamp(0, top),
                max: x.max.clamp(0, top),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Variablen 0..n mit festen Bereichen; Datenwerte liegen in -5..=5.
    struct Vars(Vec<i64>);
    impl Ranges for Vars {
        fn var(&self, v: VarId) -> Interval {
            Interval {
                min: 0,
                max: i128::from(self.0[v.index()]) - 1,
            }
        }
        fn data(&self, _: ValId) -> Interval {
            Interval { min: -5, max: 5 }
        }
    }

    fn v(i: u32) -> Ix {
        Ix::var(VarId(i))
    }

    fn next(s: &mut u64, n: i64) -> i64 {
        *s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((*s >> 33) as i64) % n
    }

    /// Baut denselben Zufallsausdruck vereinfacht (Ix) und unvereinfacht: als Funktion der Belegung
    /// und als Wertebereich, der Schritt fuer Schritt aus denen der Operanden folgt.
    type Plain = Box<dyn Fn(&[i64]) -> i64>;
    fn random(s: &mut u64, vars: &Vars, depth: u32) -> (Ix, Plain, Interval) {
        let n = vars.0.len() as i64;
        if depth == 0 || next(s, 5) == 0 {
            return match next(s, 6) {
                0 => {
                    let c = next(s, 30) - 6;
                    (Ix::constant(c), Box::new(move |_| c), only(c))
                }
                1 => {
                    let d = ValId(0);
                    (Ix::data(d), Box::new(move |x| x[n as usize]), vars.data(d))
                }
                _ => {
                    let i = next(s, n) as usize;
                    let var = VarId(i as u32);
                    (Ix::var(var), Box::new(move |x| x[i]), vars.var(var))
                }
            };
        }
        let (a, fa, ra) = random(s, vars, depth - 1);
        let k = [2, 3, 4, 6, 8, 12][next(s, 6) as usize];
        let top = i128::from(k) - 1;
        match next(s, 6) {
            0 => {
                let (min, max) = ra.floors(k);
                let f = move |x: &[i64]| fa(x).div_euclid(k);
                (a.div(k, vars), Box::new(f), Interval { min, max })
            }
            1 => {
                let f = move |x: &[i64]| fa(x).rem_euclid(k);
                let r = Interval { min: 0, max: top };
                (a.rem(k, vars), Box::new(f), r)
            }
            2 => {
                let f = move |x: &[i64]| fa(x).clamp(0, k - 1);
                let r = Interval {
                    min: ra.min.clamp(0, top),
                    max: ra.max.clamp(0, top),
                };
                (a.limit(k, vars), Box::new(f), r)
            }
            _ => {
                let (b, fb, rb) = random(s, vars, depth - 1);
                let (p, q) = (next(s, 25) - 6, next(s, 25) - 6);
                let e = Ix::sum([(&a, p), (&b, q)], 3, vars);
                let ends = |r: Interval, c: i64| {
                    let (x, y) = (r.min * i128::from(c), r.max * i128::from(c));
                    (x.min(y), x.max(y))
                };
                let (x, y) = (ends(ra, p), ends(rb, q));
                let r = Interval {
                    min: x.0 + y.0 + 3,
                    max: x.1 + y.1 + 3,
                };
                (e, Box::new(move |x| p * fa(x) + q * fb(x) + 3), r)
            }
        }
    }

    fn only(c: i64) -> Interval {
        Interval {
            min: c.into(),
            max: c.into(),
        }
    }

    /// Vereinfachung aendert keinen Wert und macht keinen Bereich weiter; die Bereichsanalyse
    /// umfasst jeden Wert.
    #[test]
    fn simplification_and_ranges_are_sound() {
        let vars = Vars(vec![12, 4, 5, 1]);
        let mut s = 1;
        for case in 0..20_000 {
            let (e, plain, wide) = random(&mut s, &vars, 4);
            let range = e.range(&vars);
            let tight = wide.min <= range.min && range.max <= wide.max;
            assert!(tight, "Fall {case}: {e:?} {range:?} statt {wide:?}");
            for _ in 0..12 {
                let mut x: Vec<i64> = vars.0.iter().map(|&n| next(&mut s, n)).collect();
                x.push(next(&mut s, 11) - 5);
                let got = e.eval(&|v| x[v.index()], &|_| x[4]);
                assert_eq!(got, plain(&x), "Fall {case}: {e:?} bei {x:?}");
                let got = i128::from(got);
                assert!(range.min <= got && got <= range.max, "Fall {case}: {e:?}");
            }
        }
    }

    #[test]
    fn delinearized_indices_collapse() {
        // f in 0..60 als [3, 4, 5] zerlegt und wieder zusammengesetzt ergibt f.
        let r = Vars(vec![60]);
        let f = v(0);
        let at = [f.div(20, &r), f.div(5, &r).rem(4, &r), f.rem(5, &r)];
        let flat = Ix::sum(at.iter().zip([20, 5, 1]), 0, &r);
        assert_eq!(flat, f);
        // [3, 4, 5] -> [12, 5] braucht nur noch die beiden aeusseren Achsen gemeinsam.
        let outer = Ix::sum(at[..2].iter().zip([4, 1]), 0, &r);
        assert_eq!(outer, f.div(5, &r));
    }

    /// Transponierte [2, 2]-Matrix: 2*(f mod 2) + f div 2 laesst sich nicht zu 2*f - 3*(f div 2)
    /// "vereinfachen", dessen Bereich ist -3..=6 statt 0..=3.
    #[test]
    fn partial_recombination_would_lose_the_range() {
        let r = Vars(vec![4]);
        let e = Ix::sum([(&v(0).rem(2, &r), 2), (&v(0).div(2, &r), 1)], 0, &r);
        assert_eq!(e.range(&r), Interval { min: 0, max: 3 });
    }

    /// Regression: 27*(f div 4) + 2*(f mod 4) wurde zu 2*f + 19*(f div 4); danach liess sich die
    /// Division durch 27 nicht mehr aufloesen, und die Faltung lief ohne Kacheln.
    #[test]
    fn digits_stay_apart_unless_the_quotient_vanishes() {
        let r = Vars(vec![8]);
        let (n, h) = (v(0).div(4, &r), v(0).rem(4, &r));
        let e = Ix::sum([(&n, 27), (&h, 2)], 0, &r);
        assert_eq!(e.div(27, &r), n);
        assert_eq!(e.rem(27, &r), Ix::sum([(&h, 2)], 0, &r));
    }

    #[test]
    fn reshape_of_loop_indices_needs_no_division() {
        let r = Vars(vec![3, 4, 5]);
        let flat = Ix::sum([(&v(0), 20), (&v(1), 5), (&v(2), 1)], 0, &r);
        assert_eq!(flat.rem(5, &r), v(2));
        assert_eq!(flat.div(5, &r).rem(4, &r), v(1));
        assert_eq!(flat.div(20, &r), v(0));
        // Die beiden aeusseren Achsen stecken in einer Variablen.
        let r = Vars(vec![12, 5]);
        let flat = Ix::sum([(&v(0), 5), (&v(1), 1)], 0, &r);
        assert_eq!(flat.div(20, &r), v(0).div(4, &r));
        let rest = Ix::sum([(&v(0).rem(4, &r), 5), (&v(1), 1)], 0, &r);
        assert_eq!(flat.rem(20, &r), rest);
        // Verschachtelte Teiler und Reste.
        let r = Vars(vec![1000]);
        assert_eq!(v(0).div(4, &r).div(3, &r), v(0).div(12, &r));
        assert_eq!(v(0).rem(12, &r).rem(4, &r), v(0).rem(4, &r));
    }

    /// 5 - i ist nichtnegativ, 1 - i nicht: der Rest darf nicht herausgezogen werden.
    #[test]
    fn division_keeps_operands_nonnegative() {
        let r = Vars(vec![6]);
        let e = Ix::sum([(&v(0), -1)], 5, &r);
        for q in [e.div(4, &r), e.rem(4, &r)] {
            q.visit(&mut |a| {
                if let Atom::Div(x, _) | Atom::Mod(x, _) = a {
                    assert!(x.range(&r).min >= 0, "{q:?}");
                }
            });
        }
    }
}
