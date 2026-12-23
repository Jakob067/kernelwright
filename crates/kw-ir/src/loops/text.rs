//! Textform der Schleifen-IR. `parse_kernel(k.to_string()) == k` fuer jeden gueltigen Kernel; die
//! Regeln prueft `verify_kernel`.
//!
//! ```text
//! kernel {
//!   m0 = buffer f32[12]
//!   m1 = buffer mut f32[4]
//!   a0 = reduce.sum f32
//!   for i0 in 0..4 group.0 {
//!     for i1 in 0..3 seq carries a0 {
//!       %0 = load m0[i0*3 + i1] : f32
//!       a0 <- %0
//!     }
//!     %1 = read a0 : f32
//!     m1[i0] <- %1
//!   }
//! }
//! ```

use super::{
    Acc, AccId, Atom, Exec, Ix, Kernel, Mem, MemId, Stmt, Tile, TileAxis, Val, ValId, VarId,
};
use crate::op::{BinaryOp, CmpOp, ReduceOp, UnaryOp};
use crate::text::{ParseError, format_scalar, parse_scalar};
use crate::types::DType;
use std::collections::BTreeMap;
use std::fmt;

pub(super) fn atom(a: &Atom) -> String {
    match a {
        Atom::Var(v) => format!("i{}", v.0),
        Atom::Data(v) => format!("%{}", v.0),
        Atom::Div(e, n) => format!("div({e}, {n})"),
        Atom::Mod(e, n) => format!("mod({e}, {n})"),
        Atom::Clamp(e, n) => format!("clamp({e}, {n})"),
    }
}

impl fmt::Display for Ix {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut sep = "";
        for (a, c) in self.terms() {
            write!(f, "{sep}{}", atom(a))?;
            if *c != 1 {
                write!(f, "*{c}")?;
            }
            sep = " + ";
        }
        if self.offset() != 0 || self.terms().is_empty() {
            write!(f, "{sep}{}", self.offset())?;
        }
        Ok(())
    }
}

impl fmt::Display for Exec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Group(a) => write!(f, "group.{a}"),
            Self::Thread(a) => write!(f, "thread.{a}"),
            Self::Simd => f.write_str("simd"),
            Self::Lane => f.write_str("lane"),
            Self::Seq => f.write_str("seq"),
            Self::Unroll => f.write_str("unroll"),
        }
    }
}

impl fmt::Display for Val {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Const(s) => return write!(f, "const {}", format_scalar(*s)),
            Self::Load { mem, at } => return write!(f, "load m{}[{at}]", mem.0),
            Self::Inside { ix, bound } => return write!(f, "inside({ix}, {bound})"),
            Self::Acc(a) => return write!(f, "read a{}", a.0),
            Self::Unary(o, _) => f.write_str(o.name())?,
            Self::Binary(o, ..) => f.write_str(o.name())?,
            Self::Compare(o, ..) => f.write_str(o.name())?,
            Self::Select(..) => f.write_str("select")?,
            Self::Cast(..) => f.write_str("cast")?,
        }
        for (i, o) in self.operands().iter().enumerate() {
            write!(f, "{}%{}", if i == 0 { " " } else { ", " }, o.0)?;
        }
        Ok(())
    }
}

impl fmt::Display for Kernel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "kernel {{")?;
        for (i, m) in self.mems.iter().enumerate() {
            let mutable = if m.writable { "mut " } else { "" };
            writeln!(f, "  m{i} = buffer {mutable}{}[{}]", m.dtype, m.len)?;
        }
        for (i, a) in self.accs.iter().enumerate() {
            writeln!(f, "  a{i} = {} {}", a.op.name(), a.dtype)?;
        }
        self.print(f, &self.body, 2)?;
        writeln!(f, "}}")
    }
}

impl Kernel {
    fn print(&self, f: &mut fmt::Formatter<'_>, body: &[Stmt], n: usize) -> fmt::Result {
        let extent = |v: VarId| self.vars.get(v.index()).copied().unwrap_or(0);
        for s in body {
            write!(f, "{:n$}", "")?;
            match s {
                Stmt::Loop {
                    var,
                    exec,
                    carries,
                    body,
                } => {
                    write!(f, "for i{} in 0..{} {exec}", var.0, extent(*var))?;
                    let mut sep = " carries ";
                    for a in carries {
                        write!(f, "{sep}a{}", a.0)?;
                        sep = ", ";
                    }
                    writeln!(f, " {{")?;
                    self.print(f, body, n + 2)?;
                    writeln!(f, "{:n$}}}", "")?;
                }
                Stmt::Let { var, ix, body } => {
                    writeln!(f, "let i{} in 0..{} = {ix} {{", var.0, extent(*var))?;
                    self.print(f, body, n + 2)?;
                    writeln!(f, "{:n$}}}", "")?;
                }
                Stmt::Def(v) => match self.vals.get(v.index()) {
                    Some((val, d)) => writeln!(f, "%{} = {val} : {d}", v.0)?,
                    None => writeln!(f, "%{} = ?", v.0)?,
                },
                Stmt::Store { mem, at, val } => writeln!(f, "m{}[{at}] <- %{}", mem.0, val.0)?,
                Stmt::Accumulate { acc, val } => writeln!(f, "a{} <- %{}", acc.0, val.0)?,
                Stmt::Tile(t) => {
                    let (a, b) = (&t.a, &t.b);
                    write!(f, "tile a{} = m{}[{}]", t.acc.0, a.0.0, a.1)?;
                    writeln!(f, " x m{}[{}] {{", b.0.0, b.1)?;
                    for (name, x) in [("rows", &t.rows), ("cols", &t.cols)] {
                        let (step, var) = (x.step, x.var);
                        write!(f, "{:n$}  {name} i{} in 0..{}", "", step.0, extent(step))?;
                        writeln!(f, " to i{} in 0..{} from {}", var.0, extent(var), x.at)?;
                    }
                    for v in &t.over {
                        writeln!(f, "{:n$}  over i{} in 0..{}", "", v.0, extent(*v))?;
                    }
                    writeln!(
                        f,
                        "{:n$}  inner i{} in 0..{}",
                        "",
                        t.inner.0,
                        extent(t.inner)
                    )?;
                    self.print(f, &t.body, n + 2)?;
                    writeln!(f, "{:n$}}}", "")?;
                }
            }
        }
        Ok(())
    }
}

type Res<T> = Result<T, String>;

/// Liest genau die Form, die `Display` schreibt. Leerzeilen und `#`-Kommentare sind erlaubt.
pub fn parse_kernel(text: &str) -> Result<Kernel, ParseError> {
    let mut p = Parser {
        lines: text
            .lines()
            .enumerate()
            .map(|(i, l)| (i + 1, l.trim()))
            .filter(|(_, l)| !l.is_empty() && !l.starts_with('#'))
            .collect::<Vec<_>>()
            .into_iter()
            .peekable(),
        line: 0,
        kernel: Kernel::default(),
        vars: BTreeMap::new(),
        vals: BTreeMap::new(),
    };
    p.kernel().map_err(|message| ParseError {
        line: p.line,
        message,
    })?;
    Ok(p.kernel)
}

struct Parser<'a> {
    lines: std::iter::Peekable<std::vec::IntoIter<(usize, &'a str)>>,
    line: usize,
    kernel: Kernel,
    vars: BTreeMap<u32, i64>,
    vals: BTreeMap<u32, (Val, DType)>,
}

fn number<T: std::str::FromStr>(s: &str) -> Res<T> {
    s.trim()
        .parse()
        .map_err(|_| format!("Zahl erwartet: '{s}'"))
}

/// `i3`, `%3`, `m3` oder `a3`
fn id(prefix: &str, s: &str) -> Res<u32> {
    let digits = s.trim().strip_prefix(prefix);
    number(digits.ok_or_else(|| format!("'{prefix}N' erwartet, nicht '{s}'"))?)
}

/// `f32[12]`
fn buffer_type(s: &str) -> Res<(DType, i64)> {
    let inner = s.strip_suffix(']').and_then(|s| s.split_once('['));
    let (d, len) = inner.ok_or_else(|| format!("Puffertyp erwartet: '{s}'"))?;
    Ok((dtype(d)?, number(len)?))
}

fn dtype(s: &str) -> Res<DType> {
    DType::from_name(s.trim()).ok_or_else(|| format!("Datentyp '{s}' unbekannt"))
}

/// Tabelle mit lueckenlosen Nummern ab 0.
fn dense<T>(table: BTreeMap<u32, T>, what: &str) -> Res<Vec<T>> {
    for (want, got) in table.keys().enumerate() {
        if want as u32 != *got {
            return Err(format!("{what}{want} fehlt"));
        }
    }
    Ok(table.into_values().collect())
}

impl Parser<'_> {
    fn next(&mut self) -> Res<&str> {
        let (line, text) = self.lines.next().ok_or("unerwartetes Ende")?;
        self.line = line;
        Ok(text)
    }

    fn kernel(&mut self) -> Res<()> {
        if self.next()? != "kernel {" {
            return Err("'kernel {' erwartet".into());
        }
        while let Some((_, l)) = self.lines.peek() {
            let Some((lhs, rhs)) = l
                .split_once(" = ")
                .filter(|(l, _)| l.starts_with(['m', 'a']))
            else {
                break;
            };
            let (lhs, rhs) = (lhs.to_owned(), rhs.to_owned());
            self.next()?;
            if let Some(t) = rhs.strip_prefix("buffer ") {
                if id("m", &lhs)? as usize != self.kernel.mems.len() {
                    return Err(format!("{lhs} ist nicht die naechste Puffernummer"));
                }
                let (writable, t) = match t.strip_prefix("mut ") {
                    Some(t) => (true, t),
                    None => (false, t),
                };
                let (dtype, len) = buffer_type(t)?;
                self.kernel.mems.push(Mem {
                    dtype,
                    len,
                    writable,
                });
            } else {
                if id("a", &lhs)? as usize != self.kernel.accs.len() {
                    return Err(format!("{lhs} ist nicht die naechste Akkumulatornummer"));
                }
                let (op, d) = rhs.split_once(' ').ok_or("Reduktion und Typ erwartet")?;
                let op = ReduceOp::from_name(op).ok_or_else(|| format!("'{op}' unbekannt"))?;
                let dtype = dtype(d)?;
                self.kernel.accs.push(Acc { op, dtype });
            }
        }
        self.kernel.body = self.body()?;
        if self.lines.next().is_some() {
            return Err("Text nach dem Kernel".into());
        }
        self.kernel.vars = dense(std::mem::take(&mut self.vars), "i")?;
        self.kernel.vals = dense(std::mem::take(&mut self.vals), "%")?;
        Ok(())
    }

    /// Bis zur schliessenden Klammer.
    fn body(&mut self) -> Res<Vec<Stmt>> {
        let mut out = Vec::new();
        loop {
            let line = self.next()?.to_owned();
            if line == "}" {
                return Ok(out);
            }
            out.push(self.stmt(&line)?);
        }
    }

    fn range(&mut self, s: &str) -> Res<VarId> {
        let (v, n) = s.split_once(" in 0..").ok_or("'iN in 0..M' erwartet")?;
        let v = id("i", v)?;
        if self.vars.insert(v, number(n)?).is_some() {
            return Err(format!("i{v} zweimal gebunden"));
        }
        Ok(VarId(v))
    }

    fn tile_axis(&mut self, name: &str) -> Res<TileAxis> {
        let line = self.next()?.to_owned();
        let rest = line
            .strip_prefix(name)
            .ok_or(format!("'{name}' erwartet"))?;
        let (step, rest) = rest.split_once(" to ").ok_or("' to ' fehlt")?;
        let (var, at) = rest.split_once(" from ").ok_or("' from ' fehlt")?;
        Ok(TileAxis {
            step: self.range(step)?,
            var: self.range(var)?,
            at: index(at)?,
        })
    }

    /// `acc = m0[ix] x m1[ix]`
    fn tile(&mut self, head: &str) -> Res<Stmt> {
        let (acc, operands) = head.split_once(" = ").ok_or("'=' fehlt")?;
        let (a, b) = operands.split_once(" x ").ok_or("' x ' fehlt")?;
        let (rows, cols) = (self.tile_axis("rows")?, self.tile_axis("cols")?);
        let mut over = Vec::new();
        let inner = loop {
            let line = self.next()?.to_owned();
            if let Some(l) = line.strip_prefix("over") {
                over.push(self.range(l)?);
            } else {
                let l = line.strip_prefix("inner").ok_or("'inner' erwartet")?;
                break self.range(l)?;
            }
        };
        Ok(Stmt::Tile(Box::new(Tile {
            rows,
            cols,
            over,
            inner,
            acc: AccId(id("a", acc)?),
            a: element(a)?,
            b: element(b)?,
            body: self.body()?,
        })))
    }

    fn stmt(&mut self, line: &str) -> Res<Stmt> {
        if let Some(l) = line.strip_prefix("tile ") {
            return self.tile(l.strip_suffix(" {").ok_or("'{' fehlt")?);
        }
        if let Some(l) = line.strip_prefix("for ") {
            let l = l.strip_suffix(" {").ok_or("'{' fehlt")?;
            let (l, carries) = l.split_once(" carries ").unwrap_or((l, ""));
            let (range, exec) = l.rsplit_once(' ').ok_or("Schleifenart fehlt")?;
            let var = self.range(range)?;
            let exec = match exec.split_once('.') {
                None if exec == "seq" => Exec::Seq,
                None if exec == "unroll" => Exec::Unroll,
                None if exec == "simd" => Exec::Simd,
                None if exec == "lane" => Exec::Lane,
                Some(("group", a)) => Exec::Group(number(a)?),
                Some(("thread", a)) => Exec::Thread(number(a)?),
                _ => return Err(format!("Schleifenart '{exec}' unbekannt")),
            };
            let carries = carries
                .split(',')
                .filter(|s| !s.is_empty())
                .map(|s| id("a", s).map(AccId))
                .collect::<Res<_>>()?;
            let body = self.body()?;
            return Ok(Stmt::Loop {
                var,
                exec,
                carries,
                body,
            });
        }
        if let Some(l) = line.strip_prefix("let ") {
            let l = l.strip_suffix(" {").ok_or("'{' fehlt")?;
            let (range, ix) = l.split_once(" = ").ok_or("'=' fehlt")?;
            let var = self.range(range)?;
            let (ix, body) = (index(ix)?, self.body()?);
            return Ok(Stmt::Let { var, ix, body });
        }
        if let Some((to, val)) = line.split_once(" <- ") {
            let val = ValId(id("%", val)?);
            return Ok(match to.strip_suffix(']').and_then(|t| t.split_once('[')) {
                Some((m, at)) => Stmt::Store {
                    mem: MemId(id("m", m)?),
                    at: index(at)?,
                    val,
                },
                None => Stmt::Accumulate {
                    acc: AccId(id("a", to)?),
                    val,
                },
            });
        }
        let (v, rest) = line.split_once(" = ").ok_or("Anweisung unbekannt")?;
        let (rhs, d) = rest.rsplit_once(" : ").ok_or("' : Typ' fehlt")?;
        let (v, d) = (id("%", v)?, dtype(d)?);
        if self.vals.insert(v, (value(rhs, d)?, d)).is_some() {
            return Err(format!("%{v} zweimal definiert"));
        }
        Ok(Stmt::Def(ValId(v)))
    }
}

fn value(s: &str, d: DType) -> Res<Val> {
    if let Some(args) = s.strip_prefix("inside(").and_then(|s| s.strip_suffix(')')) {
        let (ix, bound) = args.rsplit_once(", ").ok_or("inside(ix, n) erwartet")?;
        let (ix, bound) = (index(ix)?, number(bound)?);
        return Ok(Val::Inside { ix, bound });
    }
    let (name, rest) = s
        .split_once(' ')
        .ok_or_else(|| format!("Wert erwartet: '{s}'"))?;
    match name {
        "const" => {
            let c = parse_scalar(d, rest).ok_or_else(|| format!("'{rest}' ist kein {d}"))?;
            return Ok(Val::Const(c));
        }
        "load" => {
            let (mem, at) = element(rest)?;
            return Ok(Val::Load { mem, at });
        }
        "read" => return Ok(Val::Acc(AccId(id("a", rest)?))),
        _ => {}
    }
    let args: Vec<ValId> = rest
        .split(',')
        .map(|a| id("%", a).map(ValId))
        .collect::<Res<_>>()?;
    let unknown = || format!("Operation '{name}' mit {} Operanden", args.len());
    match args.as_slice() {
        [a] if name == "cast" => Some(Val::Cast(d, *a)),
        [a] => UnaryOp::from_name(name).map(|o| Val::Unary(o, *a)),
        [a, b] => BinaryOp::from_name(name)
            .map(|o| Val::Binary(o, *a, *b))
            .or_else(|| CmpOp::from_name(name).map(|o| Val::Compare(o, *a, *b))),
        [c, a, b] if name == "select" => Some(Val::Select(*c, *a, *b)),
        _ => None,
    }
    .ok_or_else(unknown)
}

/// `m3[ix]`
fn element(s: &str) -> Res<(MemId, Ix)> {
    let at = s.strip_suffix(']').and_then(|r| r.split_once('['));
    let (m, at) = at.ok_or_else(|| format!("'mN[ix]' erwartet, nicht '{s}'"))?;
    Ok((MemId(id("m", m)?), index(at)?))
}

fn index(s: &str) -> Res<Ix> {
    let mut rest = s;
    let e = sum(&mut rest)?;
    if !rest.trim().is_empty() {
        return Err(format!("Rest '{rest}' im Index '{s}'"));
    }
    Ok(e)
}

fn eat(s: &mut &str, token: &str) -> bool {
    let t = s.trim_start();
    match t.strip_prefix(token) {
        Some(r) => {
            *s = r;
            true
        }
        None => false,
    }
}

fn integer(s: &mut &str) -> Res<i64> {
    let t = s.trim_start();
    let end = t
        .char_indices()
        .find(|(i, c)| !(c.is_ascii_digit() || (*i == 0 && *c == '-')))
        .map_or(t.len(), |(i, _)| i);
    let n = number(&t[..end])?;
    *s = &t[end..];
    Ok(n)
}

fn sum(s: &mut &str) -> Res<Ix> {
    let mut e = Ix::constant(0);
    loop {
        let term = term(s)?;
        let c = if eat(s, "*") { integer(s)? } else { 1 };
        e = Ix::raw_sum([(&e, 1), (&term, c)], 0);
        if !eat(s, "+") {
            return Ok(e);
        }
    }
}

fn term(s: &mut &str) -> Res<Ix> {
    if eat(s, "i") {
        return Ok(Ix::var(VarId(
            integer(s)?.try_into().map_err(|_| "Nummer")?,
        )));
    }
    if eat(s, "%") {
        return Ok(Ix::data(ValId(
            integer(s)?.try_into().map_err(|_| "Nummer")?,
        )));
    }
    let make: fn(Box<Ix>, i64) -> Atom = if eat(s, "div(") {
        Atom::Div
    } else if eat(s, "mod(") {
        Atom::Mod
    } else if eat(s, "clamp(") {
        Atom::Clamp
    } else {
        return integer(s).map(Ix::constant);
    };
    let e = sum(s)?;
    if !eat(s, ",") {
        return Err("',' erwartet".into());
    }
    let n = integer(s)?;
    if !eat(s, ")") {
        return Err("')' erwartet".into());
    }
    Ok(Ix::atom(make(Box::new(e), n)))
}
