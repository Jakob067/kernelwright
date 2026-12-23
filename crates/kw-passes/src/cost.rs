use kw_ir::loops::{Kernel, Stmt};

/// Wie oft der ganze Kernel jeden Wert berechnet. Bedingungen aus `Let` zaehlen als erfuellt.
pub fn evaluations(k: &Kernel) -> Vec<f64> {
    fn walk(k: &Kernel, body: &[Stmt], n: f64, out: &mut [f64]) {
        for s in body {
            match s {
                Stmt::Loop { var, body, .. } => {
                    walk(k, body, n * k.vars[var.index()] as f64, out);
                }
                Stmt::Let { body, .. } => walk(k, body, n, out),
                Stmt::Def(v) => out[v.index()] = n,
                Stmt::Tile(t) => {
                    let size = |v: kw_ir::loops::VarId| k.vars[v.index()] as f64;
                    walk(k, &t.body, n * size(t.rows.step) * size(t.cols.step), out);
                }
                Stmt::Store { .. } | Stmt::Accumulate { .. } => {}
            }
        }
    }
    let mut out = vec![0.0; k.vals.len()];
    walk(k, &k.body, 1.0, &mut out);
    out
}
