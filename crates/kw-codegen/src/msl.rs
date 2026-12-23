//! Metal Shading Language 4.0. Genauigkeit und Sonderfaelle: DECISIONS.md, D21.

use kw_ir::loops::{Acc, Atom, Exec, Ix, Kernel, Ranges, Stmt, Val, ValId, VarId, atom_range};
use kw_ir::{BinaryOp, CmpOp, DType, ReduceOp, Scalar, UnaryOp, format_scalar};
use std::fmt;

/// Kopf jeder Bibliothek. `safe` allein liesse FMA innerhalb eines Ausdrucks zu.
pub const PRELUDE: &str = "\
#include <metal_stdlib>
using namespace metal;
#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)
";

/// Bindungsstellen fuer Puffer (Metal Feature Set Tables).
const MAX_BUFFERS: usize = 31;

#[derive(Clone, PartialEq, Eq, Debug)]
pub enum CodegenError {
    TooManyBuffers(usize),
    /// Ein Zwischenergebnis des Index koennte i64 verlassen.
    IndexOverflow(String),
    /// Reduktion auf einem Datentyp ohne neutrales Element.
    NoNeutral(Acc),
}

impl fmt::Display for CodegenError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TooManyBuffers(n) => write!(f, "{n} Puffer, Metal bindet {MAX_BUFFERS}"),
            Self::IndexOverflow(e) => write!(f, "Index {e} kann 64 Bit verlassen"),
            Self::NoNeutral(a) => write!(f, "{} auf {} hat kein Neutrales", a.op.name(), a.dtype),
        }
    }
}

impl std::error::Error for CodegenError {}

type Res<T> = Result<T, CodegenError>;

/// Funktion `name` fuer einen verifizierten Kernel, ohne `PRELUDE`.
pub fn msl(k: &Kernel, name: &str) -> Res<String> {
    if k.mems.len() > MAX_BUFFERS {
        return Err(CodegenError::TooManyBuffers(k.mems.len()));
    }
    let threads: u64 = k.grid().threads.iter().product();
    let mut e = Emitter {
        k,
        out: format!("[[max_total_threads_per_threadgroup({threads})]]\nkernel void {name}("),
        depth: 1,
        open: vec![false; k.accs.len()],
    };
    for (i, m) in k.mems.iter().enumerate() {
        let access = if m.writable { "" } else { "const " };
        let ty = type_name(m.dtype);
        e.out += &format!("\n    {access}device {ty}* m{i} [[buffer({i})]],");
    }
    e.out += "\n    uint3 group_at [[threadgroup_position_in_grid]],";
    e.out += "\n    uint3 thread_at [[thread_position_in_threadgroup]]) {\n";
    e.body(&k.body)?;
    e.out += "}\n";
    Ok(e.out)
}

/// Typ von Variablen und Pufferelementen. bf16 liegt als Bitmuster in ushort: als bfloat bewegt,
/// loescht die GPU subnormale Werte, obwohl niemand rechnet (gefunden durch `kw edges`, pad bf16).
fn type_name(d: DType) -> &'static str {
    match d {
        DType::Bool => "bool",
        DType::I32 => "int",
        DType::I64 => "long",
        DType::F16 => "half",
        DType::BF16 => "ushort",
        DType::F32 => "float",
    }
}

/// Zahl hinter der Variablen `x`.
fn number(d: DType, x: &str) -> String {
    match d {
        DType::BF16 => format!("as_type<bfloat>({x})"),
        _ => x.to_owned(),
    }
}

/// Gegenstueck zu `number`: `e` ist ein Ausdruck vom Zahlentyp.
fn stored(d: DType, e: String) -> String {
    match d {
        DType::BF16 => format!("as_type<ushort>({e})"),
        _ => e,
    }
}

/// Bitgenau; Dezimalliterale koennten runden und kennen kein NaN.
fn constant(s: Scalar) -> String {
    let bits = match s {
        Scalar::Bool(b) => return b.to_string(),
        Scalar::I32(x) => format!("as_type<int>({:#x}u)", x as u32),
        Scalar::I64(x) => format!("as_type<long>({:#x}ul)", x as u64),
        Scalar::F16(b) => format!("as_type<half>(ushort({b:#x}))"),
        Scalar::BF16(b) => format!("ushort({b:#x})"),
        Scalar::F32(b) => format!("as_type<float>({b:#x}u)"),
    };
    format!("{bits} /* {} */", format_scalar(s))
}

/// Vorzeichenbehafteter Ueberlauf ist in MSL undefiniert, die IR verlangt Umlauf.
fn wrapping(d: DType, op: char, a: &str, b: &str) -> String {
    let (s, u) = match d {
        DType::I32 => ("int", "uint"),
        _ => ("long", "ulong"),
    };
    format!("as_type<{s}>(as_type<{u}>({a}) {op} as_type<{u}>({b}))")
}

/// `precise::name` in float, einmal zurueck gerundet. Fuer bf16 gibt es keine Mathefunktionen, fuer
/// half stehen nicht alle in Tabelle 8.3.
fn in_float(d: DType, name: &str, args: &[&str]) -> String {
    let args: Vec<_> = args
        .iter()
        .map(|x| format!("float({})", number(d, x)))
        .collect();
    let y = format!("precise::{name}({})", args.join(", "));
    match d {
        DType::F16 => format!("half({y})"),
        DType::BF16 => stored(d, format!("bfloat({y})")),
        _ => y,
    }
}

fn unary(o: UnaryOp, d: DType, x: &str) -> String {
    let negated = || match d {
        DType::I32 => wrapping(d, '-', "0", x),
        DType::I64 => wrapping(d, '-', "0l", x),
        _ => stored(d, format!("-{}", number(d, x))),
    };
    let math = |name: &str| match d {
        DType::F16 => format!("{name}({x})"),
        _ => in_float(d, name, &[x]),
    };
    match o {
        UnaryOp::Not => format!("!{x}"),
        UnaryOp::Neg => negated(),
        UnaryOp::Abs if d.is_int() => format!("{x} < 0 ? {} : {x}", negated()),
        UnaryOp::Abs => math("fabs"),
        UnaryOp::Recip => {
            let one = if d == DType::BF16 {
                "bfloat"
            } else {
                type_name(d)
            };
            stored(d, format!("{one}(1) / {}", number(d, x)))
        }
        UnaryOp::Floor
        | UnaryOp::Sqrt
        | UnaryOp::Exp
        | UnaryOp::Log
        | UnaryOp::Sin
        | UnaryOp::Cos
        | UnaryOp::Tanh => math(o.name()),
    }
}

fn binary(o: BinaryOp, d: DType, a: &str, b: &str) -> String {
    let (x, y) = (number(d, a), number(d, b));
    let arithmetic = |op: char| {
        if d.is_int() {
            wrapping(d, op, a, b)
        } else {
            stored(d, format!("{x} {op} {y}"))
        }
    };
    match o {
        BinaryOp::Add => arithmetic('+'),
        BinaryOp::Sub => arithmetic('-'),
        BinaryOp::Mul => arithmetic('*'),
        // `a / c` mit einer Konstanten c macht der Metal-Compiler zu a * half(1 / c), auch mit
        // math_mode(safe): bis 1,41 ULP, 24 % falsch gerundet (D29). half(float(a) / float(b))
        // verengt er zurueck auf half. Das hier ist korrekt gerundet, siehe tests/msl.rs.
        BinaryOp::Div if d == DType::F16 => format!("half(float({a}) * (1.0f / float({b})))"),
        BinaryOp::Div => arithmetic('/'),
        // Auch fuer half ueber float: das Ergebnis ist dort exakt darstellbar, und fmod(half)
        // liefert x - y * trunc(x / y), also +0 statt -0 fuer negative Vielfache.
        BinaryOp::Rem => in_float(d, "fmod", &[a, b]),
        BinaryOp::Pow => in_float(d, "pow", &[a, b]),
        // D7: NaN propagiert, bei Gleichheit gewinnt a.
        BinaryOp::Max if d.is_float() => format!("({x} >= {y} || {x} != {x}) ? {a} : {b}"),
        BinaryOp::Max => format!("max({a}, {b})"),
        BinaryOp::And => format!("{a} && {b}"),
        BinaryOp::Or => format!("{a} || {b}"),
    }
}

/// Bewegt Bits, auch zwischen Gleitkommazahlen.
fn select(d: DType, c: &str, a: &str, b: &str) -> String {
    let bits = match d {
        DType::F16 => "ushort",
        DType::F32 => "uint",
        DType::BF16 | DType::Bool | DType::I32 | DType::I64 => return format!("{c} ? {a} : {b}"),
    };
    let t = type_name(d);
    format!("as_type<{t}>({c} ? as_type<{bits}>({a}) : as_type<{bits}>({b}))")
}

fn cast(to: DType, from: DType, x: &str) -> String {
    let t = type_name(to);
    let y = number(from, x);
    match (to, from) {
        (a, b) if a == b => x.to_owned(),
        (DType::Bool, DType::BF16) => format!("float({y}) != 0"),
        (DType::Bool, _) => format!("{x} != {}(0)", type_name(from)),
        // bfloat wandelt nur nach und von float.
        (DType::BF16, _) => stored(to, format!("bfloat(float({y}))")),
        (_, DType::BF16) => format!("{t}(float({y}))"),
        _ => format!("{t}({x})"),
    }
}

/// Ausdruck und ob er in long gerechnet wird.
struct Index {
    text: String,
    long: bool,
}

impl Index {
    fn as_width(&self, long: bool) -> String {
        match (self.long, long) {
            (false, true) => format!("long({})", self.text),
            (true, false) => format!("int({})", self.text),
            _ => self.text.clone(),
        }
    }
}

fn needs_long(reach: i128) -> bool {
    reach > i32::MAX.into()
}

fn literal(x: impl fmt::Display, long: bool) -> String {
    format!("{x}{}", if long { "l" } else { "" })
}

struct Emitter<'a> {
    k: &'a Kernel,
    out: String,
    depth: usize,
    /// Akkumulatoren, deren aeusserste tragende Schleife gerade offen ist.
    open: Vec<bool>,
}

impl Emitter<'_> {
    fn line(&mut self, s: &str) {
        self.out += &"  ".repeat(self.depth);
        self.out += s;
        self.out.push('\n');
    }

    fn block(&mut self, head: &str, body: &[Stmt]) -> Res<()> {
        self.line(&format!("{head}{{"));
        self.depth += 1;
        self.body(body)?;
        self.depth -= 1;
        self.line("}");
        Ok(())
    }

    fn body(&mut self, body: &[Stmt]) -> Res<()> {
        body.iter().try_for_each(|s| self.stmt(s))
    }

    fn var(&self, v: VarId) -> Index {
        Index {
            text: format!("i{}", v.0),
            long: needs_long(self.k.var(v).max),
        }
    }

    /// Die Summe der Betraege begrenzt jedes Zwischenergebnis; passt sie in int, rechnet int.
    fn ix(&self, e: &Ix) -> Res<Index> {
        if let ([(a, 1)], 0) = (e.terms(), e.offset()) {
            return self.atom(a);
        }
        let mut reach = i128::from(e.offset()).abs();
        for (a, c) in e.terms() {
            let r = atom_range(a, self.k);
            reach += r.min.abs().max(r.max.abs()) * i128::from(*c).abs();
        }
        if reach > i64::MAX.into() {
            return Err(CodegenError::IndexOverflow(e.to_string()));
        }
        let long = needs_long(reach);
        let mut text = String::new();
        let mut add = |c: i64, factor: Option<String>| {
            let sign = match (text.is_empty(), c < 0) {
                (true, false) => "",
                (true, true) => "-",
                (false, false) => " + ",
                (false, true) => " - ",
            };
            let c = literal(c.unsigned_abs(), long);
            text += sign;
            text += &match factor {
                Some(f) if c == "1" || c == "1l" => f,
                Some(f) => format!("{f} * {c}"),
                None => c,
            };
        };
        for (a, c) in e.terms() {
            add(*c, Some(self.atom(a)?.as_width(long)));
        }
        if e.offset() != 0 || e.terms().is_empty() {
            add(e.offset(), None);
        }
        let text = if e.as_constant().is_some() {
            text
        } else {
            format!("({text})")
        };
        Ok(Index { text, long })
    }

    fn atom(&self, a: &Atom) -> Res<Index> {
        // Dividiert wird ohne Vorzeichen: der Verifier garantiert nichtnegative Operanden, und
        // Teilen durch Konstanten ist so billiger.
        let divide = |e: &Ix, op: char, n: i64| -> Res<Index> {
            let e = self.ix(e)?;
            let long = e.long || needs_long(n.into());
            let (s, u) = if long {
                ("long", "ulong")
            } else {
                ("int", "uint")
            };
            let text = format!(
                "{s}({u}({}) {op} {n}{})",
                e.text,
                if long { "ul" } else { "u" }
            );
            Ok(Index { text, long })
        };
        match a {
            Atom::Var(v) => Ok(self.var(*v)),
            Atom::Data(v) => Ok(Index {
                text: format!("v{}", v.0),
                long: self.k.vals[v.index()].1 == DType::I64,
            }),
            Atom::Div(e, n) => divide(e, '/', *n),
            Atom::Mod(e, n) => divide(e, '%', *n),
            Atom::Clamp(e, n) => {
                let e = self.ix(e)?;
                let long = e.long || needs_long((*n).into());
                let (lo, hi) = (literal(0, long), literal(n - 1, long));
                let text = format!("clamp({}, {lo}, {hi})", e.as_width(long));
                Ok(Index { text, long })
            }
        }
    }

    /// Bedingung 0 <= e < n mit `x` als Text von e; Teile, die der Wertebereich beweist, fallen weg.
    fn inside(&self, e: &Ix, x: &str, n: i64) -> Option<String> {
        let range = e.range(self.k);
        let low = (range.min < 0).then(|| format!("{x} >= 0"));
        let high = (range.max >= n.into()).then(|| format!("{x} < {n}"));
        match (low, high) {
            (Some(a), Some(b)) => Some(format!("{a} && {b}")),
            (a, b) => a.or(b),
        }
    }

    fn stmt(&mut self, s: &Stmt) -> Res<()> {
        match s {
            Stmt::Loop {
                var,
                exec,
                carries,
                body,
            } => {
                let mut opened = Vec::new();
                for a in carries {
                    if std::mem::replace(&mut self.open[a.index()], true) {
                        continue;
                    }
                    opened.push(a);
                    let acc = self.k.accs[a.index()];
                    let start = acc.neutral().ok_or(CodegenError::NoNeutral(acc))?;
                    let (ty, start) = (type_name(acc.dtype), constant(start));
                    self.line(&format!("{ty} a{} = {start};", a.0));
                }
                let v = self.var(*var);
                let ty = if v.long { "long" } else { "int" };
                let builtin = |what: &str, axis: &u8| {
                    let axis = ["x", "y", "z"][usize::from(*axis)];
                    format!("const {ty} {} = {ty}({what}.{axis});", v.text)
                };
                match exec {
                    Exec::Group(a) => self.line(&builtin("group_at", a)),
                    Exec::Thread(a) => self.line(&builtin("thread_at", a)),
                    Exec::Seq => {
                        let (i, n) = (&v.text, self.k.vars[var.index()]);
                        let head = format!("for ({ty} {i} = 0; {i} < {n}; ++{i}) ");
                        self.block(&head, body)?;
                    }
                }
                if *exec != Exec::Seq {
                    self.body(body)?;
                }
                for a in opened {
                    self.open[a.index()] = false;
                }
                Ok(())
            }
            Stmt::Let { var, ix, body } => {
                let v = self.var(*var);
                let ty = if v.long { "long" } else { "int" };
                let e = self.ix(ix)?;
                // Vor dem Kuerzen auf int vergleichen, sonst kaeme ein zu grosser Index zurueck.
                let x = if e.long == v.long { &v.text } else { &e.text };
                let when = self.inside(ix, x, self.k.vars[var.index()]);
                self.line(&format!("const {ty} {} = {};", v.text, e.as_width(v.long)));
                match when {
                    Some(c) => self.block(&format!("if ({c}) "), body),
                    None => self.body(body),
                }
            }
            Stmt::Def(v) => {
                let (val, d) = &self.k.vals[v.index()];
                let rhs = self.value(val)?;
                self.line(&format!("const {} v{} = {rhs};", type_name(*d), v.0));
                Ok(())
            }
            Stmt::Store { mem, at, val } => {
                let at = self.ix(at)?.text;
                self.line(&format!("m{}[{at}] = v{};", mem.0, val.0));
                Ok(())
            }
            Stmt::Accumulate { acc, val } => {
                let a = self.k.accs[acc.index()];
                let op = match a.op {
                    ReduceOp::Sum => BinaryOp::Add,
                    ReduceOp::Max => BinaryOp::Max,
                };
                let (acc, val) = (format!("a{}", acc.0), format!("v{}", val.0));
                self.line(&format!("{acc} = {};", binary(op, a.dtype, &acc, &val)));
                Ok(())
            }
        }
    }

    fn value(&self, v: &Val) -> Res<String> {
        let name = |v: &ValId| format!("v{}", v.0);
        let of = |v: &ValId| self.k.vals[v.index()].1;
        Ok(match v {
            Val::Const(s) => constant(*s),
            Val::Load { mem, at } => format!("m{}[{}]", mem.0, self.ix(at)?.text),
            Val::Inside { ix, bound } => {
                let x = self.ix(ix)?.text;
                self.inside(ix, &x, *bound).unwrap_or("true".into())
            }
            Val::Unary(o, a) => unary(*o, of(a), &name(a)),
            Val::Binary(o, a, b) => binary(*o, of(a), &name(a), &name(b)),
            Val::Compare(o, a, b) => {
                let op = match o {
                    CmpOp::Eq => "==",
                    CmpOp::Ne => "!=",
                    CmpOp::Lt => "<",
                    CmpOp::Le => "<=",
                };
                let d = of(a);
                format!("{} {op} {}", number(d, &name(a)), number(d, &name(b)))
            }
            Val::Select(c, a, b) => select(of(a), &name(c), &name(a), &name(b)),
            Val::Cast(d, a) => cast(*d, of(a), &name(a)),
            Val::Acc(a) => format!("a{}", a.0),
        })
    }
}
