//! Zuordnung Ausgabeelement -> Eingabeelement. Von `eval` und `bounds` gemeinsam benutzt.

use kw_ir::ViewOp;

pub fn unravel(mut i: usize, dims: &[u64]) -> Vec<u64> {
    let mut at = vec![0; dims.len()];
    for (a, &d) in at.iter_mut().zip(dims).rev() {
        *a = i as u64 % d;
        i /= d as usize;
    }
    at
}

pub fn ravel(at: &[u64], dims: &[u64]) -> usize {
    at.iter()
        .zip(dims)
        .fold(0, |i, (&a, &d)| i * d as usize + a as usize)
}

fn count(dims: &[u64]) -> usize {
    dims.iter().product::<u64>() as usize
}

/// Quellelement je Ausgabeelement; `None` ist der Fuellwert von Pad.
pub fn view_sources(v: &ViewOp, from: &[u64], to: &[u64]) -> Vec<Option<usize>> {
    (0..count(to))
        .map(|i| {
            if matches!(v, ViewOp::Reshape(_)) {
                return Some(i);
            }
            let o = unravel(i, to);
            let src: Vec<u64> = match v {
                ViewOp::Reshape(_) => return Some(i),
                ViewOp::Permute(p) => {
                    let mut s = vec![0; from.len()];
                    for (&axis, &x) in p.iter().zip(&o) {
                        s[usize::from(axis)] = x;
                    }
                    s
                }
                ViewOp::Expand(_) => o
                    .iter()
                    .zip(from)
                    .map(|(&x, &d)| if d == 1 { 0 } else { x })
                    .collect(),
                ViewOp::Pad { lo, .. } => {
                    let s: Option<Vec<u64>> = o
                        .iter()
                        .zip(lo)
                        .zip(from)
                        .map(|((&x, &l), &d)| x.checked_sub(l).filter(|&s| s < d))
                        .collect();
                    s?
                }
                ViewOp::Slice { start, step, .. } => o
                    .iter()
                    .zip(start)
                    .zip(step)
                    .map(|((&x, &a), &st)| a + x * st)
                    .collect(),
                ViewOp::Window {
                    axis,
                    stride,
                    dilation,
                    ..
                } => {
                    let a = usize::from(*axis);
                    let at = o[a] * stride + o[a + 1] * dilation;
                    [&o[..a], &[at], &o[a + 2..]].concat()
                }
            };
            Some(ravel(&src, from))
        })
        .collect()
}

/// Eingabeelemente je Ausgabeelement einer Reduktion, in aufsteigender Reihenfolge.
pub fn reduce_groups(axes: &[u8], from: &[u64], to: &[u64]) -> Vec<Vec<usize>> {
    let mut groups = vec![Vec::new(); count(to)];
    for i in 0..count(from) {
        let at: Vec<u64> = unravel(i, from)
            .into_iter()
            .enumerate()
            .filter(|(a, _)| !axes.iter().any(|&x| usize::from(x) == *a))
            .map(|(_, x)| x)
            .collect();
        groups[ravel(&at, to)].push(i);
    }
    groups
}

/// Je Ausgabeelement: (Element des Index-Tensors, Funktion Indexwert -> Datenelement).
pub fn gather_sources(
    axis: usize,
    data: &[u64],
    index: &[u64],
    to: &[u64],
) -> Vec<(usize, impl Fn(u64) -> usize)> {
    (0..count(to))
        .map(|i| {
            let o = unravel(i, to);
            let end = axis + index.len();
            let which = ravel(&o[axis..end], index);
            let source = move |k: u64| ravel(&[&o[..axis], &[k], &o[end..]].concat(), data);
            (which, source)
        })
        .collect()
}
