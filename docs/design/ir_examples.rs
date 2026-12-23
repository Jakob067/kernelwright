//! Baut y = relu(a*b + c) und softmax(x) in beiden IRs, druckt sie und wertet die Schleifen-IR
//! sequenziell aus. Belegt, dass die Typen beide Faelle ausdruecken und `Exec` die Semantik nicht aendert.
#![allow(dead_code)]
#[path = "ir_types.rs"]
mod ir;
use ir::*;

fn sh(d: &[u64]) -> Shape {
    Shape(d.into())
}
fn f(x: f32) -> Scalar {
    Scalar::F32(x.to_bits())
}

impl Graph {
    fn add(&mut self, op: Op, s: &[u64]) -> NodeId {
        let ty = Ty {
            dtype: DType::F32,
            shape: sh(s),
        };
        if let Some(&id) = self.interned.get(&(op.clone(), ty.clone())) {
            return id;
        }
        let id = NodeId(self.nodes.len() as u32);
        self.interned.insert((op.clone(), ty.clone()), id);
        self.nodes.push(Node { op, ty });
        id
    }
    fn print(&self) {
        for (i, n) in self.nodes.iter().enumerate() {
            let rhs = match &n.op {
                Op::Input(k) => format!("input {k}"),
                Op::Const(Scalar::F32(b)) => format!("const {:?}", f32::from_bits(*b)),
                Op::Unary(o, a) => format!("{o:?} %{}", a.0).to_lowercase(),
                Op::Binary(o, a, b) => format!("{o:?} %{}, %{}", a.0, b.0).to_lowercase(),
                Op::Reduce { op, axes, x } => format!("reduce.{op:?} axes={axes:?} %{}", x.0).to_lowercase(),
                Op::View(ViewOp::Reshape(_), a) => format!("reshape %{}", a.0),
                Op::View(ViewOp::Expand(_), a) => format!("expand %{}", a.0),
                o => unimplemented!("im Beispiel nicht verwendet: {o:?}"),
            };
            println!("  %{i} = {rhs} : f32{:?}", n.ty.shape.0);
        }
        println!(
            "  return {}",
            self.outputs
                .iter()
                .map(|o| format!("%{}", o.0))
                .collect::<Vec<_>>()
                .join(", ")
        );
    }
}

fn graph_relu() -> Graph {
    let (mut g, s) = (Graph::default(), &[512, 1024][..]);
    let (a, b, c) = (
        g.add(Op::Input(0), s),
        g.add(Op::Input(1), s),
        g.add(Op::Input(2), s),
    );
    let m = g.add(Op::Binary(BinaryOp::Mul, a, b), s);
    let p = g.add(Op::Binary(BinaryOp::Add, m, c), s);
    let z = g.add(Op::Const(f(0.0)), &[]);
    let z = g.add(Op::View(ViewOp::Reshape(sh(&[1, 1])), z), &[1, 1]);
    let z = g.add(Op::View(ViewOp::Expand(sh(s)), z), s);
    let y = g.add(Op::Binary(BinaryOp::Max, p, z), s);
    g.outputs.push(y);
    g
}
fn graph_softmax() -> Graph {
    let (mut g, s) = (Graph::default(), &[64, 1000][..]);
    let x = g.add(Op::Input(0), s);
    let bc = |g: &mut Graph, n| {
        let r = g.add(Op::View(ViewOp::Reshape(sh(&[64, 1])), n), &[64, 1]);
        g.add(Op::View(ViewOp::Expand(sh(&[64, 1000])), r), &[64, 1000])
    };
    let m = g.add(
        Op::Reduce {
            op: ReduceOp::Max,
            axes: [1].into(),
            x,
        },
        &[64],
    );
    let m = bc(&mut g, m);
    let d = g.add(Op::Binary(BinaryOp::Sub, x, m), s);
    let e = g.add(Op::Unary(UnaryOp::Exp, d), s);
    let t = g.add(
        Op::Reduce {
            op: ReduceOp::Sum,
            axes: [1].into(),
            x: e,
        },
        &[64],
    );
    let t = bc(&mut g, t);
    let y = g.add(Op::Binary(BinaryOp::Div, e, t), s);
    g.outputs.push(y);
    g
}

impl Kernel {
    fn mem(&mut self, name: &'static str, space: Space, dims: &[u32]) -> MemId {
        self.mems.push(Mem {
            name,
            dtype: DType::F32,
            space,
            dims: dims.into(),
        });
        MemId(self.mems.len() as u32 - 1)
    }
    fn var(&mut self, name: &'static str, extent: u32, exec: Exec, carries: &[AccId]) -> VarId {
        self.vars.push(LoopVar {
            name,
            extent,
            exec,
            carries: carries.into(),
        });
        VarId(self.vars.len() as u32 - 1)
    }
    fn acc(&mut self, name: &'static str, op: ReduceOp) -> AccId {
        self.accs.push((name, op, DType::F32));
        AccId(self.accs.len() as u32 - 1)
    }
    fn ix(&mut self, ix: Ix) -> IxId {
        let r = |i: IxId| self.ixs[i.0 as usize].1;
        let range = match ix {
            Ix::Const(c) => Range { min: c, max: c },
            Ix::Var(v) => Range {
                min: 0,
                max: self.vars[v.0 as usize].extent as i64 - 1,
            },
            Ix::Add(a, b) => Range {
                min: r(a).min + r(b).min,
                max: r(a).max + r(b).max,
            },
            Ix::Mul(a, c) => {
                let (p, q) = (r(a).min * c, r(a).max * c);
                Range {
                    min: p.min(q),
                    max: p.max(q),
                }
            }
            Ix::Div(a, c) => Range {
                min: r(a).min.div_euclid(c.get() as i64),
                max: r(a).max.div_euclid(c.get() as i64),
            },
            Ix::Mod(_, c) => Range {
                min: 0,
                max: c.get() as i64 - 1,
            },
            Ix::Data { bound, .. } => Range {
                min: 0,
                max: bound as i64 - 1,
            },
        };
        self.ixs.push((ix, range));
        IxId(self.ixs.len() as u32 - 1)
    }
    /// Summe c_i * v_i
    fn lin(&mut self, terms: &[(VarId, i64)]) -> IxId {
        let mut acc = None;
        for &(v, c) in terms {
            let i = self.ix(Ix::Var(v));
            let i = if c == 1 { i } else { self.ix(Ix::Mul(i, c)) };
            acc = Some(match acc {
                None => i,
                Some(a) => self.ix(Ix::Add(a, i)),
            });
        }
        acc.expect("mindestens ein Term")
    }
    fn def(&mut self, out: &mut Vec<Stmt>, v: Val) -> ValId {
        self.vals.push((v, DType::F32));
        let id = ValId(self.vals.len() as u32 - 1);
        out.push(Stmt::Def(id));
        id
    }
    /// Jeder Speicherzugriff liegt laut Bereichsanalyse im Puffer.
    fn check_bounds(&self) {
        let chk = |m: MemId, at: &[IxId]| {
            let d = &self.mems[m.0 as usize].dims;
            assert_eq!(d.len(), at.len());
            for (i, d) in at.iter().zip(d) {
                let r = self.ixs[i.0 as usize].1;
                assert!(r.min >= 0 && r.max < *d as i64, "{} {r:?} >= {d}", self.name);
            }
        };
        fn walk(b: &[Stmt], f: &mut dyn FnMut(MemId, &[IxId])) {
            for s in b {
                match s {
                    Stmt::Loop { body, .. } | Stmt::Guard { body, .. } => walk(body, f),
                    Stmt::Store { mem, at, .. } => f(*mem, at),
                    _ => {}
                }
            }
        }
        walk(&self.body, &mut |m, at| chk(m, at));
        for (v, _) in &self.vals {
            if let Val::Load { mem, at } = v {
                chk(*mem, at)
            }
        }
    }

    // --- Printer
    fn ixs(&self, i: IxId) -> String {
        match self.ixs[i.0 as usize].0 {
            Ix::Const(c) => c.to_string(),
            Ix::Var(v) => self.vars[v.0 as usize].name.into(),
            Ix::Add(a, b) => format!("{} + {}", self.ixs(a), self.ixs(b)),
            Ix::Mul(a, c) => format!("{}*{c}", self.ixs(a)),
            o => unimplemented!("im Beispiel nicht verwendet: {o:?}"),
        }
    }
    fn at(&self, m: MemId, at: &[IxId]) -> String {
        format!(
            "{}[{}]",
            self.mems[m.0 as usize].name,
            at.iter().map(|i| self.ixs(*i)).collect::<Vec<_>>().join(", ")
        )
    }
    fn print(&self) {
        println!(
            "  kernel @{} fp(reassoc_sum={}, contract={}) {{",
            self.name, self.fp.reassoc_sum, self.fp.contract
        );
        for m in &self.mems {
            println!("    mem {} : {:?} f32{:?}", m.name, m.space, m.dims);
        }
        for a in &self.accs {
            println!("    acc {} : {:?} f32", a.0, a.1);
        }
        self.print_body(&self.body, 4);
        println!("  }}");
    }
    fn print_body(&self, b: &[Stmt], n: usize) {
        for s in b {
            print!("{:n$}", "");
            match s {
                Stmt::Loop { var, body } => {
                    let v = &self.vars[var.0 as usize];
                    let c: Vec<_> = v.carries.iter().map(|a| self.accs[a.0 as usize].0).collect();
                    let c = if c.is_empty() {
                        String::new()
                    } else {
                        format!(" carries({})", c.join(", "))
                    };
                    println!("for {} in 0..{} {:?}{c} {{", v.name, v.extent, v.exec);
                    self.print_body(body, n + 2);
                    println!("{:n$}}}", "");
                }
                Stmt::Def(v) => println!(
                    "v{} = {}",
                    v.0,
                    match &self.vals[v.0 as usize].0 {
                        Val::Const(Scalar::F32(b)) => format!("const {:?}", f32::from_bits(*b)),
                        Val::Load { mem, at } => format!("load {}", self.at(*mem, at)),
                        Val::Unary(o, a) => format!("{o:?} v{}", a.0).to_lowercase(),
                        Val::Binary(o, a, b) => format!("{o:?} v{}, v{}", a.0, b.0).to_lowercase(),
                        Val::Acc(a) => format!("acc {}", self.accs[a.0 as usize].0),
                        o => unimplemented!("im Beispiel nicht verwendet: {o:?}"),
                    }
                ),
                Stmt::Store { mem, at, val } => println!("store {}, v{}", self.at(*mem, at), val.0),
                Stmt::Accumulate { acc, val } => {
                    let a = &self.accs[acc.0 as usize];
                    println!("{} <- {:?} v{}", a.0, a.1, val.0)
                }
                Stmt::Guard { .. } => unimplemented!("im Beispiel nicht verwendet"),
            }
        }
    }

    // --- Sequenzielle Auswertung; `Exec` wird absichtlich nie gelesen.
    fn run(&self, bufs: &mut [Vec<f32>]) {
        let mut st = St {
            v: vec![0; self.vars.len()],
            x: vec![0.0; self.vals.len()],
            a: vec![0.0; self.accs.len()],
        };
        self.exec(&self.body, &mut st, bufs);
    }
    fn eval_ix(&self, i: IxId, st: &St) -> i64 {
        match self.ixs[i.0 as usize].0 {
            Ix::Const(c) => c,
            Ix::Var(v) => st.v[v.0 as usize],
            Ix::Add(a, b) => self.eval_ix(a, st) + self.eval_ix(b, st),
            Ix::Mul(a, c) => self.eval_ix(a, st) * c,
            o => unimplemented!("im Beispiel nicht verwendet: {o:?}"),
        }
    }
    fn offset(&self, m: MemId, at: &[IxId], st: &St) -> usize {
        at.iter()
            .zip(&self.mems[m.0 as usize].dims)
            .fold(0, |o, (i, d)| o * *d as usize + self.eval_ix(*i, st) as usize)
    }
    fn exec(&self, b: &[Stmt], st: &mut St, bufs: &mut [Vec<f32>]) {
        for s in b {
            match s {
                Stmt::Loop { var, body } => {
                    let v = &self.vars[var.0 as usize];
                    // Aeusserste tragende Schleife setzt das neutrale Element.
                    for a in &v.carries {
                        if !st.open(self, *a, *var) {
                            st.a[a.0 as usize] = match self.accs[a.0 as usize].1 {
                                ReduceOp::Sum => 0.0,
                                ReduceOp::Max => f32::NEG_INFINITY,
                            }
                        }
                    }
                    for i in 0..v.extent {
                        st.v[var.0 as usize] = i as i64;
                        self.exec(body, st, bufs)
                    }
                }
                Stmt::Def(id) => {
                    st.x[id.0 as usize] = match &self.vals[id.0 as usize].0 {
                        Val::Const(Scalar::F32(b)) => f32::from_bits(*b),
                        Val::Load { mem, at } => bufs[mem.0 as usize][self.offset(*mem, at, st)],
                        Val::Unary(UnaryOp::Exp, a) => st.x[a.0 as usize].exp(),
                        Val::Binary(o, a, b) => bin(*o, st.x[a.0 as usize], st.x[b.0 as usize]),
                        Val::Acc(a) => st.a[a.0 as usize],
                        o => unimplemented!("im Beispiel nicht verwendet: {o:?}"),
                    }
                }
                Stmt::Store { mem, at, val } => {
                    let o = self.offset(*mem, at, st);
                    bufs[mem.0 as usize][o] = st.x[val.0 as usize]
                }
                Stmt::Accumulate { acc, val } => {
                    let o = match self.accs[acc.0 as usize].1 {
                        ReduceOp::Sum => BinaryOp::Add,
                        ReduceOp::Max => BinaryOp::Max,
                    };
                    st.a[acc.0 as usize] = bin(o, st.a[acc.0 as usize], st.x[val.0 as usize])
                }
                Stmt::Guard { .. } => unimplemented!("im Beispiel nicht verwendet"),
            }
        }
    }
}
struct St {
    v: Vec<i64>,
    x: Vec<f32>,
    a: Vec<f32>,
}
impl St {
    /// Wird `a` von einer im Baum weiter aussen liegenden Schleife getragen?
    fn open(&self, k: &Kernel, a: AccId, inner: VarId) -> bool {
        fn go(k: &Kernel, b: &[Stmt], a: AccId, inner: VarId, seen: bool) -> Option<bool> {
            b.iter().find_map(|s| match s {
                Stmt::Loop { var, .. } if *var == inner => Some(seen),
                Stmt::Loop { var, body } => go(
                    k,
                    body,
                    a,
                    inner,
                    seen || k.vars[var.0 as usize].carries.contains(&a),
                ),
                _ => None,
            })
        }
        go(k, &k.body, a, inner, false).unwrap_or(false)
    }
}
fn bin(o: BinaryOp, a: f32, b: f32) -> f32 {
    match o {
        BinaryOp::Add => a + b,
        BinaryOp::Sub => a - b,
        BinaryOp::Mul => a * b,
        BinaryOp::Div => a / b,
        BinaryOp::Max => {
            if a >= b || a.is_nan() {
                a
            } else {
                b
            }
        }
        _ => unimplemented!("im Beispiel nicht verwendet: {o:?}"),
    }
}

const RO: Space = Space::Global { writable: false };
const RW: Space = Space::Global { writable: true };

/// naive: eine sequenzielle Schleife je Achse. scheduled: flachgeklopft, 2048 Gruppen x 256 Threads.
fn kernel_relu(scheduled: bool) -> Kernel {
    let mut k = Kernel {
        name: if scheduled { "relu_sched" } else { "relu_naive" },
        ..Default::default()
    };
    let n = 512 * 1024;
    let m = [
        k.mem("a", RO, &[n]),
        k.mem("b", RO, &[n]),
        k.mem("c", RO, &[n]),
        k.mem("y", RW, &[n]),
    ];
    let (o, i, stride) = if scheduled {
        (
            k.var("g", 2048, Exec::Group(0), &[]),
            k.var("t", 256, Exec::Thread(0), &[]),
            256,
        )
    } else {
        (
            k.var("i", 512, Exec::Seq, &[]),
            k.var("j", 1024, Exec::Seq, &[]),
            1024,
        )
    };
    let at = k.lin(&[(o, stride), (i, 1)]);
    let mut b = vec![];
    let l: Vec<_> = m[..3]
        .iter()
        .map(|&mem| k.def(&mut b, Val::Load { mem, at: vec![at] }))
        .collect();
    let p = k.def(&mut b, Val::Binary(BinaryOp::Mul, l[0], l[1]));
    let s = k.def(&mut b, Val::Binary(BinaryOp::Add, p, l[2]));
    let z = k.def(&mut b, Val::Const(f(0.0)));
    let r = k.def(&mut b, Val::Binary(BinaryOp::Max, s, z));
    b.push(Stmt::Store {
        mem: m[3],
        at: vec![at],
        val: r,
    });
    k.body = vec![Stmt::Loop {
        var: o,
        body: vec![Stmt::Loop { var: i, body: b }],
    }];
    k
}

/// naive: j sequenziell, exp doppelt berechnet. scheduled: j = u*250 + t, exp in Local gehalten.
fn kernel_softmax(scheduled: bool) -> Kernel {
    let mut k = Kernel {
        name: if scheduled {
            "softmax_sched"
        } else {
            "softmax_naive"
        },
        ..Default::default()
    };
    k.fp.reassoc_sum = scheduled;
    let (x, y) = (k.mem("x", RO, &[64000]), k.mem("y", RW, &[64000]));
    let e = scheduled.then(|| k.mem("e", Space::Local, &[250, 4]));
    let (m, s) = (k.acc("m", ReduceOp::Max), k.acc("s", ReduceOp::Sum));
    let g = k.var(
        if scheduled { "g" } else { "i" },
        64,
        if scheduled { Exec::Group(0) } else { Exec::Seq },
        &[],
    );
    let mut outer = vec![];
    for (phase, carries) in [vec![m], vec![s], vec![]].into_iter().enumerate() {
        let vars = if scheduled {
            vec![
                k.var(["t0", "t1", "t2"][phase], 250, Exec::Thread(0), &carries),
                k.var(["u0", "u1", "u2"][phase], 4, Exec::Unroll, &carries),
            ]
        } else {
            vec![k.var(["j0", "j1", "j2"][phase], 1000, Exec::Seq, &carries)]
        };
        let mut b = vec![];
        let terms = if scheduled {
            vec![(g, 1000), (vars[1], 250), (vars[0], 1)]
        } else {
            vec![(g, 1000), (vars[0], 1)]
        };
        let at = k.lin(&terms);
        let loc = scheduled.then(|| vec![k.lin(&[(vars[0], 1)]), k.lin(&[(vars[1], 1)])]);
        let exp = |k: &mut Kernel, b: &mut Vec<Stmt>| {
            let v = k.def(b, Val::Load { mem: x, at: vec![at] });
            let mv = k.def(b, Val::Acc(m));
            let d = k.def(b, Val::Binary(BinaryOp::Sub, v, mv));
            k.def(b, Val::Unary(UnaryOp::Exp, d))
        };
        match phase {
            0 => {
                let v = k.def(&mut b, Val::Load { mem: x, at: vec![at] });
                b.push(Stmt::Accumulate { acc: m, val: v })
            }
            1 => {
                let v = exp(&mut k, &mut b);
                if let (Some(e), Some(l)) = (e, &loc) {
                    b.push(Stmt::Store {
                        mem: e,
                        at: l.clone(),
                        val: v,
                    })
                }
                b.push(Stmt::Accumulate { acc: s, val: v })
            }
            _ => {
                let v = match (e, loc) {
                    (Some(e), Some(l)) => k.def(&mut b, Val::Load { mem: e, at: l }),
                    _ => exp(&mut k, &mut b),
                };
                let sv = k.def(&mut b, Val::Acc(s));
                let q = k.def(&mut b, Val::Binary(BinaryOp::Div, v, sv));
                b.push(Stmt::Store {
                    mem: y,
                    at: vec![at],
                    val: q,
                })
            }
        }
        for v in vars.into_iter().rev() {
            b = vec![Stmt::Loop { var: v, body: b }]
        }
        outer.extend(b);
    }
    k.body = vec![Stmt::Loop { var: g, body: outer }];
    k
}

fn main() {
    let rd = |n: usize, seed: u64| {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((s >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 12.0
            })
            .collect::<Vec<f32>>()
    };
    println!("== relu(a*b+c): Graph-IR");
    graph_relu().print();
    println!("== softmax(x): Graph-IR");
    graph_softmax().print();
    let n = 512 * 1024;
    let mut res = vec![];
    for sched in [false, true] {
        let k = kernel_relu(sched);
        println!("== {}", k.name);
        k.print();
        k.check_bounds();
        let mut b = vec![rd(n, 1), rd(n, 2), rd(n, 3), vec![0.0; n]];
        k.run(&mut b);
        res.push(b);
    }
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    let exact: Vec<f32> = (0..n)
        .map(|i| {
            let r = res[0][0][i] * res[0][1][i] + res[0][2][i];
            if r >= 0.0 { r } else { 0.0 }
        })
        .collect();
    assert_eq!(bits(&res[0][3]), bits(&res[1][3]));
    assert_eq!(bits(&res[0][3]), bits(&exact));
    println!("relu: naive == scheduled == direkt berechnet, bitgleich, {n} Elemente");

    let mut res = vec![];
    for sched in [false, true] {
        let k = kernel_softmax(sched);
        println!("== {}", k.name);
        k.print();
        k.check_bounds();
        let mut b = vec![rd(64000, 7), vec![0.0; 64000], vec![0.0; 1000]];
        k.run(&mut b);
        res.push(b.swap_remove(1));
    }
    let x = rd(64000, 7);
    let mut worst = 0f64;
    for r in 0..64 {
        let row = &x[r * 1000..][..1000];
        let z: f64 = row.iter().map(|v| (*v as f64).exp()).sum();
        for j in 0..1000 {
            let want = (row[j] as f64).exp() / z;
            for o in &res {
                worst = worst.max(((o[r * 1000 + j] as f64 - want) / want).abs())
            }
        }
    }
    println!("softmax: max. rel. Fehler naive/scheduled gegen f64 = {worst:.2e}");
    assert!(worst < 1000.0 * 2f64.powi(-24));
}
