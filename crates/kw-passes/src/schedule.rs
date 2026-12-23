use kw_ir::loops::{Exec, Ix, Kernel, Stmt, Val, VarId};

/// Threads je Gruppe.
const THREADS: i64 = 256;

/// Feste Abbildung, bis die Suche (Etappe D) Varianten waehlt: fasst die aeusseren sequenziellen
/// Schleifen zu einer zusammen und verteilt sie auf Gruppen zu je 256 Threads.
///
/// Vorbedingung: verifiziert, keine parallelen Schleifen. Nachbedingung: verifiziert, gleiche
/// Semantik. Ein Kernel ohne aeussere Schleife (Reduktion auf ein Element) bleibt sequenziell.
pub fn parallelize(k: &Kernel) -> Kernel {
    let mut outer: Vec<VarId> = Vec::new();
    let mut body = k.body.as_slice();
    while let [
        Stmt::Loop {
            var,
            exec: Exec::Seq,
            carries,
            body: inner,
        },
    ] = body
        && carries.is_empty()
    {
        outer.push(*var);
        body = inner;
    }
    let extent = |v: &VarId| k.vars[v.index()];
    let n: i64 = outer.iter().map(extent).product();
    if n <= 1 {
        return k.clone();
    }

    let threads = n.min(THREADS);
    let groups = (n + threads - 1) / threads;
    let mut out = Kernel {
        mems: k.mems.clone(),
        accs: k.accs.clone(),
        vals: k.vals.clone(),
        ..Kernel::default()
    };
    let mut var = |extent: i64| {
        out.vars.push(extent);
        VarId(out.vars.len() as u32 - 1)
    };
    let split = (groups > 1).then(|| (var(groups), var(threads)));
    let linear = var(n);

    // Alte Variable -> Ausdruck in den neuen.
    let inner: Vec<Option<VarId>> = (0..k.vars.len())
        .map(|i| {
            let v = VarId(i as u32);
            (!outer.contains(&v)).then(|| var(extent(&v)))
        })
        .collect();
    let mut stride = n;
    let unravel: Vec<(VarId, Ix)> = outer
        .iter()
        .map(|v| {
            stride /= extent(v);
            let i = Ix::var(linear).div(stride, &out).rem(extent(v), &out);
            (*v, i)
        })
        .collect();
    let replace = |v: VarId| match inner[v.index()] {
        Some(new) => Ix::var(new),
        None => unravel
            .iter()
            .find(|(o, _)| *o == v)
            .map_or_else(Ix::default, |(_, i)| i.clone()),
    };
    let ranges = out.clone();
    let ix = |i: &Ix| i.map(&replace, &|v| v, &ranges);

    for (v, _) in &mut out.vals {
        if let Val::Load { at: i, .. } | Val::Inside { ix: i, .. } = v {
            *i = ix(i);
        }
    }
    let rename = |v: VarId| inner[v.index()].unwrap_or(v);
    let mut body = rebuild(body, &ix, &rename);
    let parallel = |var, exec, body| {
        vec![Stmt::Loop {
            var,
            exec,
            carries: Vec::new(),
            body,
        }]
    };
    out.body = match split {
        None => parallel(linear, Exec::Thread(0), body),
        Some((group, thread)) => {
            let parts = [(&Ix::var(group), threads), (&Ix::var(thread), 1)];
            let ix = Ix::sum(parts, 0, &ranges);
            let var = linear;
            body = vec![Stmt::Let { var, ix, body }];
            let body = parallel(thread, Exec::Thread(0), body);
            parallel(group, Exec::Group(0), body)
        }
    };
    out
}

fn rebuild(body: &[Stmt], ix: &impl Fn(&Ix) -> Ix, var: &impl Fn(VarId) -> VarId) -> Vec<Stmt> {
    let each = |s: &Stmt| match s {
        Stmt::Loop {
            var: v,
            exec,
            carries,
            body,
        } => Stmt::Loop {
            var: var(*v),
            exec: *exec,
            carries: carries.clone(),
            body: rebuild(body, ix, var),
        },
        Stmt::Let {
            var: v,
            ix: i,
            body,
        } => Stmt::Let {
            var: var(*v),
            ix: ix(i),
            body: rebuild(body, ix, var),
        },
        Stmt::Store { mem, at, val } => Stmt::Store {
            mem: *mem,
            at: ix(at),
            val: *val,
        },
        s @ (Stmt::Def(_) | Stmt::Accumulate { .. }) => s.clone(),
    };
    body.iter().map(each).collect()
}
