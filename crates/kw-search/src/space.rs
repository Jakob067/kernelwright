//! Suchraum: einzelne Schritte, die den Plan eines Kernels aendern. Ein Fund ist eine Folge von
//! Schritten ab dem festen Regelwerk und laesst sich als Text speichern und wieder anwenden.

use kw_ir::loops::{Kernel, Stmt};
use kw_passes::{LowerError, Problem, Schedule};
use std::fmt;
use std::str::FromStr;

/// Kacheln, die `matmul2d` rechnen kann.
const TILES: [[i64; 2]; 13] = [
    [8, 16],
    [16, 8],
    [16, 16],
    [8, 32],
    [32, 8],
    [16, 32],
    [32, 16],
    [32, 32],
    [16, 64],
    [64, 16],
    [32, 64],
    [64, 32],
    [64, 64],
];
const MAX_THREADS: i64 = kw_passes::MAX_THREADS as i64;
const LANES: i64 = kw_ir::loops::LANES;

#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub enum Step {
    /// Matrixprodukt in Kacheln aus Zeilen x Spalten.
    Tile([i64; 2]),
    /// Matrixprodukt als gewoehnliche Schleifen.
    Loops,
    /// Kacheln je Threadgruppe.
    Gang([i64; 2]),
    /// Threads je Gruppe, zeilenweise verteilt.
    Threads(i64),
    /// Rechteckiger Ausschnitt je Gruppe: (Achse, Laenge), die letzte laeuft am schnellsten.
    Block(Vec<(u8, i64)>),
    /// Reduktionen ueber die Spuren einer SIMD-Gruppe.
    Lanes(bool),
    /// Reduktionen auf so viele SIMD-Gruppen verteilen.
    Split(i64),
    /// So viele Kopien der innersten Reduktionsschleifen ausschreiben.
    Unroll(i64),
}

impl fmt::Display for Step {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Tile([r, c]) => write!(f, "kachel {r}x{c}"),
            Self::Loops => write!(f, "schleifen"),
            Self::Gang([r, c]) => write!(f, "gruppe {r}x{c}"),
            Self::Threads(n) => write!(f, "threads {n}"),
            Self::Block(b) => {
                let each: Vec<_> = b.iter().map(|(a, n)| format!("{a}:{n}")).collect();
                write!(f, "block {}", each.join(","))
            }
            Self::Lanes(on) => write!(f, "spuren {}", if *on { "an" } else { "aus" }),
            Self::Split(n) => write!(f, "teilen {n}"),
            Self::Unroll(n) => write!(f, "ausrollen {n}"),
        }
    }
}

impl FromStr for Step {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, String> {
        let bad = || format!("Schritt '{s}' unbekannt");
        let (name, rest) = s.split_once(' ').unwrap_or((s, ""));
        let number = |s: &str| s.parse::<i64>().ok().filter(|&n| n > 0).ok_or_else(bad);
        let pair = || {
            let (r, c) = rest.split_once('x').ok_or_else(bad)?;
            Ok::<_, String>([number(r)?, number(c)?])
        };
        Ok(match (name, rest) {
            ("kachel", _) => Self::Tile(pair()?),
            ("schleifen", "") => Self::Loops,
            ("gruppe", _) => Self::Gang(pair()?),
            ("threads", n) => Self::Threads(number(n)?),
            ("block", _) => {
                let each = rest.split(',').map(|b| {
                    let (a, n) = b.split_once(':').ok_or_else(bad)?;
                    Ok::<_, String>((a.parse().map_err(|_| bad())?, number(n)?))
                });
                Self::Block(each.collect::<Result<_, _>>()?)
            }
            ("spuren", "an") => Self::Lanes(true),
            ("spuren", "aus") => Self::Lanes(false),
            ("teilen", n) => Self::Split(number(n)?),
            ("ausrollen", n) => Self::Unroll(number(n)?),
            _ => return Err(bad()),
        })
    }
}

impl Step {
    pub fn apply(&self, s: &mut Schedule) {
        match self {
            Self::Tile(t) => (s.tiles, s.tile) = (true, Some(*t)),
            Self::Loops => (s.tiles, s.tile) = (false, None),
            Self::Gang(g) => s.gang = *g,
            Self::Threads(n) => {
                s.threads = *n;
                s.block.clear();
            }
            Self::Block(b) => s.block.clone_from(b),
            Self::Lanes(on) => s.lanes = Some(*on),
            Self::Split(n) => s.split = *n,
            Self::Unroll(n) => s.unroll = *n,
        }
    }
}

/// Plan nach diesen Schritten, vom festen Regelwerk aus.
pub fn replay<'a>(steps: impl IntoIterator<Item = &'a Step>) -> Schedule {
    let mut s = Schedule::default();
    steps.into_iter().for_each(|step| step.apply(&mut s));
    s
}

/// Der Kernel, um den es in der Aufgabe geht.
pub fn kernel(p: &Problem, s: &Schedule) -> Result<Kernel, LowerError> {
    let program = p.lower(s)?;
    Ok(program.kernels[program.launches[0].kernel].clone())
}

fn tile(body: &[Stmt], vars: &[i64]) -> Option<[i64; 2]> {
    body.iter().find_map(|s| match s {
        Stmt::Tile(t) => Some([t.rows.step, t.cols.step].map(|v| vars[v.index()])),
        Stmt::Loop { body, .. } | Stmt::Let { body, .. } => tile(body, vars),
        _ => None,
    })
}

/// Schritte, die von `s` aus moeglich sind; `k` ist der Kernel dazu. Nicht jeder aendert etwas, und
/// `Problem::lower` darf jeden ablehnen.
pub fn steps(p: &Problem, s: &Schedule, k: &Kernel) -> Vec<Step> {
    let mut out = Vec::new();
    let near = |[r, c]: [i64; 2]| [[r * 2, c], [r, c * 2], [r / 2, c], [r, c / 2]];
    if let Some(now) = tile(&k.body, &k.vars) {
        out.extend(TILES.iter().filter(|t| **t != now).map(|&t| Step::Tile(t)));
        let fits = |g: &[i64; 2]| g[0] > 0 && g[1] > 0 && g[0] * g[1] * LANES <= MAX_THREADS;
        out.extend(near(s.gang).into_iter().filter(fits).map(Step::Gang));
        out.push(Step::Loops);
        return out;
    }
    if !s.tiles {
        out.push(Step::Tile([16, 16]));
    }
    if !k.accs.is_empty() {
        let widths = [1, 2, 4, 8, 16, 32].into_iter();
        out.extend(widths.filter(|&n| n != s.split).map(Step::Split));
    }
    let copies = [1, 4, 16, 64];
    out.extend(
        copies
            .into_iter()
            .filter(|&n| n != s.unroll)
            .map(Step::Unroll),
    );
    if s.split > 1 {
        return out;
    }
    for n in [s.threads * 2, s.threads / 2] {
        if s.block.is_empty() && (LANES..=MAX_THREADS).contains(&n) {
            out.push(Step::Threads(n));
        }
    }
    let on = k.uses_simd();
    out.push(Step::Lanes(!on));
    out.extend(blocks(p, s, on).into_iter().map(Step::Block));
    out
}

/// Benachbarte Blockformen. Ohne Block: die Form, die der zeilenweisen Verteilung am naechsten kommt,
/// und ihre Nachbarn.
fn blocks(p: &Problem, s: &Schedule, simd: bool) -> Vec<Vec<(u8, i64)>> {
    let dims: Vec<i64> = p.domain().iter().map(|&d| d as i64).collect();
    let axes: Vec<u8> = (0..dims.len() as u8)
        .filter(|&a| dims[usize::from(a)] > 1)
        .collect();
    if axes.len() < 2 {
        return Vec::new();
    }
    let most = if simd {
        MAX_THREADS / LANES
    } else {
        MAX_THREADS
    };
    let mut out = Vec::new();
    let mut now = s.block.clone();
    if now.is_empty() {
        let mut left = if simd { s.threads / LANES } else { s.threads };
        for &a in axes.iter().rev() {
            let n = dims[usize::from(a)].min(left.max(1));
            left /= n;
            now.insert(0, (a, n));
        }
        out.push(now.clone());
    }
    for i in 0..now.len() {
        let mut grown = now.clone();
        grown[i].1 = (now[i].1 * 2).min(dims[usize::from(now[i].0)]);
        let mut shrunk = now.clone();
        shrunk[i].1 = (now[i].1 / 2).max(1);
        // Gleich viele Threads, andere Form.
        for j in (0..now.len()).filter(|&j| j != i) {
            let mut moved = grown.clone();
            moved[j].1 = (now[j].1 / 2).max(1);
            out.push(moved);
        }
        out.extend([grown, shrunk]);
        if i > 0 {
            let mut swapped = now.clone();
            swapped.swap(i - 1, i);
            out.push(swapped);
        }
    }
    let threads = |b: &Vec<(u8, i64)>| b.iter().map(|x| x.1).product::<i64>();
    out.retain(|b| *b != s.block && (1..=most).contains(&threads(b)));
    out
}

/// Zufaellige, aber je Aufgabe und `seed` feste Schrittfolge aus dem Suchraum. Ein Schritt ueber eine
/// Grenze der GPU hinaus faellt weg; ein ungueltiger Kernel ist ein Fehler der Absenkung.
pub fn random(p: &Problem, seed: u64) -> Result<Vec<Step>, LowerError> {
    let text = p.to_string();
    // FNV-1a und SplitMix64: ueber Laeufe und Plattformen hinweg gleich.
    let start = 0xcbf2_9ce4_8422_2325 ^ seed;
    let mut seed = text.bytes().fold(start, |h, b| {
        (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3)
    });
    let mut next = |n: usize| {
        seed = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = seed;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((z ^ (z >> 31)) % n.max(1) as u64) as usize
    };
    let mut s = Schedule::default();
    let mut path = Vec::new();
    let mut k = kernel(p, &s)?;
    for _ in 0..=next(5) {
        let options = steps(p, &s, &k);
        let Some(step) = options.get(next(options.len())) else {
            break;
        };
        let mut to = s.clone();
        step.apply(&mut to);
        match kernel(p, &to) {
            Ok(new) => {
                path.push(step.clone());
                (s, k) = (to, new);
            }
            Err(LowerError::TooManyThreads(_) | LowerError::TooSlow(_)) => {}
            Err(e) => return Err(e),
        }
    }
    Ok(path)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn steps_round_trip_as_text() {
        for text in [
            "kachel 16x32",
            "schleifen",
            "gruppe 4x1",
            "threads 512",
            "block 2:8,0:16",
            "spuren an",
            "spuren aus",
            "ausrollen 16",
            "teilen 8",
        ] {
            assert_eq!(text.parse::<Step>().unwrap().to_string(), text);
        }
        for text in [
            "",
            "kachel 16",
            "threads 0",
            "block",
            "block 1",
            "spuren",
            "schleifen 3",
        ] {
            assert!(text.parse::<Step>().is_err(), "{text}");
        }
    }

    /// Fund des Fuzzers (Seed 1231): ein Block fuer Threads mit je einer SIMD-Gruppe pro Element.
    #[test]
    fn too_many_threads_are_refused() {
        let text =
            "%0 = input 0 : f32[64, 64, 64]\n%1 = reduce.sum axes=[2] %0 : f32[64, 64]\nreturn %1";
        let p = Problem::parse(text).unwrap();
        let plan = |steps: &[&str]| {
            replay(
                &steps
                    .iter()
                    .map(|s| s.parse().unwrap())
                    .collect::<Vec<Step>>(),
            )
        };
        assert_eq!(
            kernel(&p, &plan(&["block 0:4,1:8", "spuren an"])).err(),
            None
        );
        let e = kernel(&p, &plan(&["block 0:8,1:8", "spuren an"])).unwrap_err();
        assert_eq!(e, LowerError::TooManyThreads(2048));
    }
}
