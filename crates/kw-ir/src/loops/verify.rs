use super::{AccId, Atom, Exec, Interval, Ix, Kernel, MemId, Ranges, Stmt, Val, ValId, VarId};
use crate::graph::{IrError, check_binary, check_compare, check_reduce, check_unary};
use crate::types::DType;
use std::collections::HashMap;
use std::fmt;

#[derive(Clone, PartialEq, Eq, Debug)]
pub enum KernelError {
    /// Nummer ausserhalb der Tabelle des Kernels.
    Unknown(&'static str, u32),
    /// Variable ausserhalb ihrer Schleife benutzt.
    VarOutOfScope(VarId),
    VarBoundTwice(VarId),
    /// Bereich kleiner als 1.
    EmptyRange(VarId),
    /// Definition dominiert die Benutzung nicht.
    ValNotDefined(ValId),
    ValDefinedTwice(ValId),
    Rule {
        val: ValId,
        error: IrError,
    },
    WrongType {
        val: ValId,
        declared: DType,
        inferred: DType,
    },
    /// Group- und Thread-Schleifen: Reihenfolge, Achse oder Nachbarn passen nicht.
    Placement {
        var: VarId,
        reason: &'static str,
    },
    Carry {
        acc: AccId,
        reason: &'static str,
    },
    OutOfBounds {
        what: String,
        range: Interval,
        len: i64,
    },
    /// Der Codegen dividiert abschneidend; das ist nur auf nichtnegativen Werten floor.
    NegativeDivision(String),
    /// Teiler, Modul oder Grenze nicht positiv.
    BadConstant(String),
    IndexType {
        val: ValId,
        dtype: DType,
    },
    Access {
        mem: MemId,
        reason: &'static str,
    },
    NoStore,
}

impl fmt::Display for KernelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unknown(what, i) => write!(f, "{what}{i} existiert nicht"),
            Self::VarOutOfScope(v) => write!(f, "i{} ausserhalb ihrer Schleife", v.0),
            Self::VarBoundTwice(v) => write!(f, "i{} zweimal gebunden", v.0),
            Self::EmptyRange(v) => write!(f, "i{} hat einen leeren Bereich", v.0),
            Self::ValNotDefined(v) => write!(f, "%{} ist hier nicht definiert", v.0),
            Self::ValDefinedTwice(v) => write!(f, "%{} zweimal definiert", v.0),
            Self::Rule { val, error } => write!(f, "%{}: {error}", val.0),
            Self::WrongType {
                val,
                declared,
                inferred,
            } => write!(f, "%{}: Typ {declared} angegeben, {inferred} folgt", val.0),
            Self::Placement { var, reason } => write!(f, "Schleife i{}: {reason}", var.0),
            Self::Carry { acc, reason } => write!(f, "a{}: {reason}", acc.0),
            Self::OutOfBounds { what, range, len } => {
                write!(
                    f,
                    "{what}: Bereich {}..={} verlaesst 0..{len}",
                    range.min, range.max
                )
            }
            Self::NegativeDivision(e) => write!(f, "Division eines moeglicherweise negativen {e}"),
            Self::BadConstant(e) => write!(f, "Konstante in {e} muss positiv sein"),
            Self::IndexType { val, dtype } => {
                write!(f, "%{} vom Typ {dtype} ist kein Index", val.0)
            }
            Self::Access { mem, reason } => write!(f, "m{}: {reason}", mem.0),
            Self::NoStore => write!(f, "Kernel ohne Store"),
        }
    }
}

impl std::error::Error for KernelError {}

type Res<T> = Result<T, KernelError>;

#[derive(Clone, Copy, PartialEq)]
enum AccState {
    Fresh,
    Open,
    Closed,
}

/// Prueft alle Invarianten der Schleifen-IR und meldet die erste Verletzung.
pub fn verify_kernel(k: &Kernel) -> Res<()> {
    let mut c = Checker {
        k,
        bound: vec![false; k.vars.len()],
        scope: Vec::new(),
        lets: HashMap::new(),
        defined: vec![false; k.vals.len()],
        visible: Vec::new(),
        accs: vec![AccState::Fresh; k.accs.len()],
        threads: [None; 3],
        stored: vec![false; k.mems.len()],
    };
    for (i, a) in k.accs.iter().enumerate() {
        check_reduce(a.op, a.dtype).map_err(|_| KernelError::Carry {
            acc: AccId(i as u32),
            reason: "Reduktion auf diesem Datentyp nicht erlaubt",
        })?;
    }
    c.body(&k.body)?;
    if let Some(v) = c.bound.iter().position(|b| !b) {
        return Err(KernelError::VarOutOfScope(VarId(v as u32)));
    }
    if let Some(v) = c.defined.iter().position(|d| !d) {
        return Err(KernelError::ValNotDefined(ValId(v as u32)));
    }
    if !c.stored.contains(&true) {
        return Err(KernelError::NoStore);
    }
    Ok(())
}

struct Scope<'a> {
    var: VarId,
    /// Art und getragene Akkumulatoren; `None` bei Let.
    looped: Option<(Exec, &'a [AccId])>,
}

struct Checker<'a> {
    k: &'a Kernel,
    bound: Vec<bool>,
    /// Offene Schleifen und Let-Variablen, von aussen nach innen.
    scope: Vec<Scope<'a>>,
    /// Definition der offenen und geschlossenen Let-Variablen.
    lets: HashMap<VarId, &'a Ix>,
    defined: Vec<bool>,
    visible: Vec<ValId>,
    accs: Vec<AccState>,
    threads: [Option<i64>; 3],
    stored: Vec<bool>,
}

impl<'a> Checker<'a> {
    fn body(&mut self, body: &'a [Stmt]) -> Res<()> {
        let visible = self.visible.len();
        let mut closed = Vec::new();
        for s in body {
            self.stmt(s, body.len() == 1, &mut closed)?;
        }
        self.visible.truncate(visible);
        // Ein hier geschlossener Akkumulator ist ausserhalb dieses Rumpfs nicht mehr lesbar, wohl
        // aber beim naechsten Durchlauf wieder oeffenbar.
        for a in closed {
            self.accs[AccId::index(a)] = AccState::Fresh;
        }
        Ok(())
    }

    fn stmt(&mut self, s: &'a Stmt, alone: bool, closed: &mut Vec<AccId>) -> Res<()> {
        match s {
            Stmt::Loop {
                var,
                exec,
                carries,
                body,
            } => {
                self.bind(*var)?;
                self.placement(*var, *exec, alone)?;
                let opened = self.open(*exec, carries)?;
                let looped = Some((*exec, carries.as_slice()));
                self.scope.push(Scope { var: *var, looped });
                self.body(body)?;
                self.scope.pop();
                for a in opened {
                    self.accs[a.index()] = AccState::Closed;
                    closed.push(a);
                }
                Ok(())
            }
            Stmt::Let { var, ix, body } => {
                self.ix(ix)?;
                self.bind(*var)?;
                self.lets.insert(*var, ix);
                self.scope.push(Scope {
                    var: *var,
                    looped: None,
                });
                self.body(body)?;
                self.scope.pop();
                Ok(())
            }
            Stmt::Def(v) => self.def(*v),
            Stmt::Store { mem, at, val } => self.store(*mem, at, *val),
            Stmt::Accumulate { acc, val } => self.accumulate(*acc, *val),
        }
    }

    fn bind(&mut self, v: VarId) -> Res<()> {
        let n = *self
            .k
            .vars
            .get(v.index())
            .ok_or(KernelError::Unknown("i", v.0))?;
        if n < 1 {
            return Err(KernelError::EmptyRange(v));
        }
        if std::mem::replace(&mut self.bound[v.index()], true) {
            return Err(KernelError::VarBoundTwice(v));
        }
        Ok(())
    }

    fn placement(&mut self, var: VarId, exec: Exec, alone: bool) -> Res<()> {
        let fail = |reason| Err(KernelError::Placement { var, reason });
        let axis = match exec {
            Exec::Seq => return Ok(()),
            Exec::Group(a) | Exec::Thread(a) => usize::from(a),
        };
        if axis > 2 {
            return fail("Achse groesser als 2");
        }
        // Barrieren zwischen Thread-Phasen gibt es noch nicht.
        if !alone {
            return fail("parallele Schleife muss allein in ihrem Rumpf stehen");
        }
        for outer in &self.scope {
            match (outer.looped, exec) {
                (Some((Exec::Group(a), _)), Exec::Group(b)) if a != b => {}
                (Some((Exec::Group(_), _)), Exec::Thread(_)) => {}
                (Some((Exec::Thread(a), _)), Exec::Thread(b)) if a != b => {}
                (Some((Exec::Group(_) | Exec::Thread(_), _)), _) => {
                    return fail("Achse doppelt oder Group innerhalb von Thread");
                }
                _ => return fail("parallele Schleife innerhalb einer sequenziellen"),
            }
        }
        if let Exec::Thread(_) = exec {
            let n = self.k.vars[var.index()];
            if *self.threads[axis].get_or_insert(n) != n {
                return fail("Thread-Schleifen derselben Achse mit verschiedenem Bereich");
            }
        }
        Ok(())
    }

    /// Oeffnet die Akkumulatoren, fuer die dies die aeusserste tragende Schleife ist.
    fn open(&mut self, exec: Exec, carries: &[AccId]) -> Res<Vec<AccId>> {
        let mut opened = Vec::new();
        for &acc in carries {
            let fail = |reason| Err(KernelError::Carry { acc, reason });
            let state = *self
                .accs
                .get(acc.index())
                .ok_or(KernelError::Unknown("a", acc.0))?;
            if exec != Exec::Seq {
                return fail("Reduktion ueber parallele Schleifen gibt es noch nicht");
            }
            if opened.contains(&acc) {
                return fail("doppelt genannt");
            }
            match state {
                AccState::Closed => return fail("zweimal geoeffnet"),
                AccState::Open if !self.innermost_carries(acc) => {
                    return fail("tragende Schleifen sind nicht direkt verschachtelt");
                }
                AccState::Open => {}
                AccState::Fresh => {
                    self.accs[acc.index()] = AccState::Open;
                    opened.push(acc);
                }
            }
        }
        Ok(opened)
    }

    fn innermost_carries(&self, acc: AccId) -> bool {
        let inner = self.scope.iter().rev().find_map(|s| s.looped);
        inner.is_some_and(|(_, carries)| carries.contains(&acc))
    }

    fn accumulate(&mut self, acc: AccId, val: ValId) -> Res<()> {
        self.used(val)?;
        let a = self
            .k
            .accs
            .get(acc.index())
            .ok_or(KernelError::Unknown("a", acc.0))?;
        let fail = |reason| Err(KernelError::Carry { acc, reason });
        if self.accs[acc.index()] != AccState::Open || !self.innermost_carries(acc) {
            return fail("Accumulate ausserhalb der tragenden Schleife");
        }
        if self.k.vals[val.index()].1 != a.dtype {
            return fail("Wert hat anderen Datentyp");
        }
        Ok(())
    }

    fn used(&self, v: ValId) -> Res<DType> {
        let (_, d) = self
            .k
            .vals
            .get(v.index())
            .ok_or(KernelError::Unknown("%", v.0))?;
        if !self.visible.contains(&v) {
            return Err(KernelError::ValNotDefined(v));
        }
        Ok(*d)
    }

    fn def(&mut self, val: ValId) -> Res<()> {
        let k = self.k;
        let (v, declared) = k
            .vals
            .get(val.index())
            .ok_or(KernelError::Unknown("%", val.0))?;
        if self.defined[val.index()] {
            return Err(KernelError::ValDefinedTwice(val));
        }
        let rule = |error| KernelError::Rule { val, error };
        let same = |a, b| -> Res<DType> {
            if a != b {
                return Err(rule(IrError::DTypeMismatch { a, b }));
            }
            Ok(a)
        };
        let inferred = match v {
            Val::Const(s) => s.dtype(),
            Val::Load { mem, at } => {
                let m = self.access(*mem, at)?;
                if m.writable {
                    let reason = "Load aus beschreibbarem Puffer";
                    return Err(KernelError::Access { mem: *mem, reason });
                }
                m.dtype
            }
            Val::Inside { ix, bound } => {
                self.ix(ix)?;
                if *bound < 1 {
                    return Err(KernelError::BadConstant(format!("%{}", val.0)));
                }
                DType::Bool
            }
            Val::Unary(o, a) => {
                let d = self.used(*a)?;
                check_unary(*o, d).map_err(rule)?;
                d
            }
            Val::Binary(o, a, b) => {
                let d = same(self.used(*a)?, self.used(*b)?)?;
                check_binary(*o, d).map_err(rule)?;
                d
            }
            Val::Compare(o, a, b) => {
                let d = same(self.used(*a)?, self.used(*b)?)?;
                check_compare(*o, d).map_err(rule)?;
                DType::Bool
            }
            Val::Select(c, a, b) => {
                same(self.used(*c)?, DType::Bool)?;
                same(self.used(*a)?, self.used(*b)?)?
            }
            Val::Cast(d, a) => {
                self.used(*a)?;
                *d
            }
            Val::Acc(acc) => {
                let a = k
                    .accs
                    .get(acc.index())
                    .ok_or(KernelError::Unknown("a", acc.0))?;
                if self.accs[acc.index()] != AccState::Closed {
                    return Err(KernelError::Carry {
                        acc: *acc,
                        reason: "gelesen, bevor die tragende Schleife geschlossen ist",
                    });
                }
                a.dtype
            }
        };
        if inferred != *declared {
            return Err(KernelError::WrongType {
                val,
                declared: *declared,
                inferred,
            });
        }
        self.defined[val.index()] = true;
        self.visible.push(val);
        Ok(())
    }

    /// Alle Atome sind sichtbar und wohlgeformt.
    fn ix(&self, ix: &Ix) -> Res<()> {
        let mut result = Ok(());
        ix.visit(&mut |a| {
            if result.is_ok() {
                result = self.atom(a);
            }
        });
        result
    }

    fn atom(&self, a: &Atom) -> Res<()> {
        let text = || super::text::atom(a);
        match a {
            Atom::Var(v) if self.scope.iter().any(|s| s.var == *v) => Ok(()),
            Atom::Var(v) => Err(KernelError::VarOutOfScope(*v)),
            Atom::Data(v) => match self.used(*v)? {
                d if d.is_int() => Ok(()),
                dtype => Err(KernelError::IndexType { val: *v, dtype }),
            },
            Atom::Div(_, n) | Atom::Mod(_, n) | Atom::Clamp(_, n) if *n < 1 => {
                Err(KernelError::BadConstant(text()))
            }
            Atom::Div(e, _) | Atom::Mod(e, _) if e.range(self.k).min < 0 => {
                Err(KernelError::NegativeDivision(text()))
            }
            Atom::Div(..) | Atom::Mod(..) | Atom::Clamp(..) => Ok(()),
        }
    }

    fn access(&self, mem: MemId, at: &Ix) -> Res<&'a super::Mem> {
        let m = self
            .k
            .mems
            .get(mem.index())
            .ok_or(KernelError::Unknown("m", mem.0))?;
        self.ix(at)?;
        let range = at.range(self.k);
        if !range.within(m.len) {
            return Err(KernelError::OutOfBounds {
                what: format!("m{}[{at}]", mem.0),
                range,
                len: m.len,
            });
        }
        Ok(m)
    }

    fn store(&mut self, mem: MemId, at: &Ix, val: ValId) -> Res<()> {
        let d = self.used(val)?;
        let m = self.access(mem, at)?;
        let fail = |reason| Err(KernelError::Access { mem, reason });
        if !m.writable {
            return fail("Store in nur lesbaren Puffer");
        }
        if m.dtype != d {
            return fail("Store mit anderem Datentyp");
        }
        // Zwei Stores muessten zusaetzlich gegeneinander disjunkt sein.
        if std::mem::replace(&mut self.stored[mem.index()], true) {
            return fail("mehr als ein Store");
        }
        if !self.injective(at) {
            return fail("Stores verschiedener Iterationen nicht nachweislich disjunkt");
        }
        Ok(())
    }

    /// Trifft jede Belegung der offenen Schleifen eine eigene Adresse? Hinreichende Bedingung: nach
    /// Einsetzen der Let-Variablen ist die Adresse affin, und jeder Koeffizient ist groesser als
    /// alles, was die kleineren Terme zusammen erreichen (gemischtes Stellenwertsystem).
    fn injective(&self, at: &Ix) -> bool {
        let mut at = at.clone();
        while at
            .terms()
            .iter()
            .any(|(a, _)| matches!(a, Atom::Var(v) if self.lets.contains_key(v)))
        {
            at = at.map(
                &|v| {
                    self.lets
                        .get(&v)
                        .map_or_else(|| Ix::var(v), |e| (*e).clone())
                },
                &|v| v,
                self.k,
            );
        }
        let mut terms = Vec::new();
        for (a, c) in at.terms() {
            let Atom::Var(v) = a else { return false };
            terms.push((c.unsigned_abs(), *v));
        }
        let mut loops = self.scope.iter().filter(|s| s.looped.is_some());
        let all_present = loops
            .all(|s| self.k.vars[s.var.index()] == 1 || terms.iter().any(|(_, v)| *v == s.var));
        terms.sort_unstable();
        let mut reach = 0u128;
        all_present
            && terms.iter().all(|(c, v)| {
                let c = u128::from(*c);
                let free = c > reach;
                reach += c * (self.k.var(*v).max.unsigned_abs());
                free
            })
    }
}
