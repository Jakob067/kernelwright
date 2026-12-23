//! Metal Shading Language 4.0. Genauigkeit und Sonderfaelle: DECISIONS.md, D21.

use kw_ir::loops::{
    Acc, AccId, Atom, Exec, Ix, Kernel, LANES, MemId, Ranges, Stmt, Tile, TileAxis, Val, ValId,
    VarId, atom_range,
};
use kw_ir::{BinaryOp, CmpOp, DType, ReduceOp, Scalar, UnaryOp, format_scalar};
use std::fmt;

/// Kopf jeder Bibliothek. `safe` allein liesse FMA innerhalb eines Ausdrucks zu.
const PRELUDE: &str = "\
#include <metal_stdlib>
using namespace metal;
#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)
";

/// Zusaetzlich fuer Kernel mit Kacheln. Kostet rund 90 ms Kompilierzeit.
const TILES: &str = "\
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
";

/// Kopf fuer eine Bibliothek aus diesen Kerneln.
pub fn prelude(kernels: &[&Kernel]) -> String {
    let tiles = kernels.iter().any(|k| has_tile(&k.body));
    format!("{PRELUDE}{}", if tiles { TILES } else { "" })
}

fn has_tile(body: &[Stmt]) -> bool {
    body.iter().any(|s| match s {
        Stmt::Tile(_) => true,
        Stmt::Loop { body, .. } | Stmt::Let { body, .. } => has_tile(body),
        _ => false,
    })
}

/// Bindungsstellen fuer Puffer (Metal Feature Set Tables).
const MAX_BUFFERS: usize = 31;

#[derive(Clone, PartialEq, Eq, Debug)]
pub enum CodegenError {
    TooManyBuffers(usize),
    /// Ein Zwischenergebnis des Index koennte i64 verlassen.
    IndexOverflow(String),
    /// Reduktion auf einem Datentyp ohne neutrales Element.
    NoNeutral(Acc),
    /// `matmul2d` verlangt Vielfache von 8, mindestens eines davon ein Vielfaches von 16.
    TileSize {
        rows: i64,
        cols: i64,
    },
}

impl fmt::Display for CodegenError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TooManyBuffers(n) => write!(f, "{n} Puffer, Metal bindet {MAX_BUFFERS}"),
            Self::IndexOverflow(e) => write!(f, "Index {e} kann 64 Bit verlassen"),
            Self::NoNeutral(a) => write!(f, "{} auf {} hat kein Neutrales", a.op.name(), a.dtype),
            Self::TileSize { rows, cols } => write!(f, "matmul2d kann keine {rows}x{cols}-Kacheln"),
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
        simds: if k.uses_simd() {
            k.grid().threads[0] as i64 / LANES
        } else {
            0
        },
        simd: false,
        lane: false,
        widened: widened(k),
    };
    let mut tiled = vec![false; k.mems.len()];
    mark_tiled(&k.body, &mut tiled);
    for (i, m) in k.mems.iter().enumerate() {
        // `tensor` nimmt keine const-Zeiger an, matmul2d keine const-Elemente.
        let access = if m.writable || tiled[i] { "" } else { "const " };
        let ty = type_name(m.dtype);
        e.out += &format!("\n    {access}device {ty}* m{i} [[buffer({i})]],");
    }
    e.out += "\n    uint3 group_at [[threadgroup_position_in_grid]],";
    if k.uses_simd() {
        e.out += "\n    ushort simd_at [[simdgroup_index_in_threadgroup]],";
        e.out += "\n    ushort lane_at [[thread_index_in_simdgroup]],";
    }
    e.out += "\n    uint3 thread_at [[thread_position_in_threadgroup]]) {\n";
    e.body(&k.body)?;
    e.out += "}\n";
    Ok(e.out)
}

fn mark_tiled(body: &[Stmt], out: &mut [bool]) {
    for s in body {
        match s {
            Stmt::Tile(t) => {
                out[t.a.0.index()] = true;
                out[t.b.0.index()] = true;
            }
            Stmt::Loop { body, .. } | Stmt::Let { body, .. } => mark_tiled(body, out),
            _ => {}
        }
    }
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

fn folding(o: ReduceOp) -> BinaryOp {
    match o {
        ReduceOp::Sum => BinaryOp::Add,
        ReduceOp::Max => BinaryOp::Max,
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
        // verengt er zurueck auf half; das exakte Verdoppeln verhindert es.
        BinaryOp::Div if d == DType::F16 => {
            format!("half((float({a}) * 2.0f) / (float({b}) * 2.0f))")
        }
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
        (DType::BF16, DType::Bool) => stored(to, format!("{y} ? bfloat(1) : bfloat(0)")),
        (DType::BF16, _) => stored(to, format!("bfloat(float({y}))")),
        (_, DType::BF16) => format!("{t}(float({y}))"),
        // float(b) * -3.0f macht der Compiler zu b ? -3.0f : +0.0f.
        (_, DType::Bool) if to.is_float() => format!("{x} ? {t}(1) : {t}(0)"),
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

/// Kacheloperand fuer `tensor`: Schritt 1 entlang der ersten Achse, `step` entlang der zweiten.
struct Operand {
    base: String,
    /// Die eigene Achse (Zeilen von A, Spalten von B) ist die mit Schritt 1.
    transposed: bool,
    step: i64,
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
    /// SIMD-Gruppen je Threadgruppe, 0 ohne Simd-Schleife.
    simds: i64,
    /// Innerhalb der Simd-Schleife; dort innerhalb einer Lane-Schleife oder Kachel.
    simd: bool,
    lane: bool,
    /// f32-Werte, die der Compiler auf half oder bfloat zurueckverfolgen kann.
    widened: Vec<bool>,
}

fn widened(k: &Kernel) -> Vec<bool> {
    let mut out: Vec<bool> = Vec::with_capacity(k.vals.len());
    for (v, d) in &k.vals {
        let narrow = |v: &ValId| matches!(k.vals[v.index()].1, DType::F16 | DType::BF16);
        out.push(match v {
            _ if *d != DType::F32 => false,
            Val::Cast(_, x) => narrow(x),
            v => v.operands().iter().any(|x| out[x.index()]),
        });
    }
    out
}

/// Traegt eine Lane-Schleife innerhalb von `body` den Akkumulator?
fn across_lanes(body: &[Stmt], acc: AccId) -> bool {
    body.iter().any(|s| match s {
        Stmt::Loop {
            exec,
            carries,
            body,
            ..
        } => {
            carries.contains(&acc) && (*exec == Exec::Lane || across_lanes(body, acc))
                || across_lanes(body, acc)
        }
        Stmt::Let { body, .. } => across_lanes(body, acc),
        _ => false,
    })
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
                let (i, n) = (&v.text, self.k.vars[var.index()]);
                match exec {
                    Exec::Group(a) => {
                        self.line(&builtin("group_at", a));
                        self.body(body)?;
                    }
                    Exec::Thread(a) => {
                        self.line(&builtin("thread_at", a));
                        self.body(body)?;
                    }
                    Exec::Simd => {
                        // Eine schmale Phase laesst SIMD-Gruppen aus.
                        let guard = if n < self.simds {
                            format!("if (simd_at < {n}) ")
                        } else {
                            String::new()
                        };
                        self.line(&format!("{guard}{{"));
                        self.depth += 1;
                        self.line(&format!("const {ty} {i} = {ty}(simd_at);"));
                        self.simd = true;
                        self.body(body)?;
                        self.simd = false;
                        self.depth -= 1;
                        self.line("}");
                    }
                    Exec::Lane => {
                        self.lane = true;
                        self.line("{");
                        self.depth += 1;
                        self.line(&format!("const {ty} {i} = {ty}(lane_at);"));
                        if n < LANES {
                            self.block(&format!("if ({i} < {n}) "), body)?;
                        } else {
                            self.body(body)?;
                        }
                        self.depth -= 1;
                        self.line("}");
                        self.lane = false;
                    }
                    Exec::Seq => {
                        let head = format!("for ({ty} {i} = 0; {i} < {n}; ++{i}) ");
                        self.block(&head, body)?;
                    }
                    Exec::Unroll => {
                        for at in 0..n {
                            self.line("{");
                            self.depth += 1;
                            self.line(&format!("const {ty} {i} = {};", literal(at, v.long)));
                            self.body(body)?;
                            self.depth -= 1;
                            self.line("}");
                        }
                    }
                }
                for a in opened {
                    self.open[a.index()] = false;
                    if across_lanes(std::slice::from_ref(s), *a) {
                        self.combine(*a);
                    }
                    if *exec == Exec::Simd {
                        self.exchange(*a, n)?;
                    }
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
                // Ausserhalb von Lane rechnen alle Spuren denselben Wert.
                let once = match (self.simds, self.simd, self.lane) {
                    (0, ..) | (_, _, true) => "",
                    (_, true, false) => "if (lane_at == 0) ",
                    // Neben den Phasen laeuft jeder Thread der Gruppe mit.
                    (_, false, false) => "if (simd_at == 0 && lane_at == 0) ",
                };
                self.line(&format!("{once}m{}[{at}] = v{};", mem.0, val.0));
                Ok(())
            }
            Stmt::Accumulate { acc, val } => {
                let a = self.k.accs[acc.index()];
                let op = folding(a.op);
                let (acc, val) = (format!("a{}", acc.0), format!("v{}", val.0));
                self.line(&format!("{acc} = {};", binary(op, a.dtype, &acc, &val)));
                Ok(())
            }
            Stmt::Tile(t) => self.tile(t),
        }
    }

    /// Vereinigt die Teilergebnisse von `n` SIMD-Gruppen: jede legt ihres in den Speicher der
    /// Threadgruppe, nach der Barriere liest Spur i das der Gruppe i, und die Spuren vereinigen sie.
    fn exchange(&mut self, acc: AccId, n: i64) -> Res<()> {
        let a = self.k.accs[acc.index()];
        let start = constant(a.neutral().ok_or(CodegenError::NoNeutral(a))?);
        let (name, ty) = (format!("a{}", acc.0), type_name(a.dtype));
        self.line(&format!("threadgroup {ty} part{}[{n}];", acc.0));
        self.line(&format!(
            "if (simd_at < {n} && lane_at == 0) part{}[simd_at] = {name};",
            acc.0
        ));
        self.line("threadgroup_barrier(mem_flags::mem_threadgroup);");
        self.line(&format!(
            "{name} = lane_at < {n} ? part{}[lane_at] : {start};",
            acc.0
        ));
        self.combine(acc);
        Ok(())
    }

    /// Vereinigt die Teilergebnisse der Spuren zu einem Wert, den danach alle haben. Ein Baum der
    /// Tiefe 5 mit fester Reihenfolge; `simd_sum` und `simd_max` sichern weder Rundung noch NaN zu.
    fn combine(&mut self, acc: AccId) {
        let a = self.k.accs[acc.index()];
        let (op, name, ty) = (folding(a.op), format!("a{}", acc.0), type_name(a.dtype));
        for step in [16, 8, 4, 2, 1] {
            let other = match a.dtype {
                DType::I64 => {
                    format!(
                        "as_type<long>(simd_shuffle_xor(as_type<int2>({name}), ushort({step})))"
                    )
                }
                DType::Bool => format!("bool(simd_shuffle_xor(uchar({name}), ushort({step})))"),
                _ => format!("simd_shuffle_xor({name}, ushort({step}))"),
            };
            self.line("{");
            self.depth += 1;
            self.line(&format!("const {ty} other = {other};"));
            // Beide Partner rechnen in derselben Reihenfolge, sonst koennte max(+0, -0) abweichen.
            self.line(&format!("const bool low = (lane_at & {step}) == 0;"));
            self.line(&format!("const {ty} x = low ? {name} : other;"));
            self.line(&format!("const {ty} y = low ? other : {name};"));
            self.line(&format!("{name} = {};", binary(op, a.dtype, "x", "y")));
            self.depth -= 1;
            self.line("}");
        }
    }

    fn tile(&mut self, t: &Tile) -> Res<()> {
        let extent = |v: VarId| self.k.vars[v.index()];
        let (rows, cols) = (extent(t.rows.step), extent(t.cols.step));
        if rows % 8 != 0 || cols % 8 != 0 || (rows % 16 != 0 && cols % 16 != 0) {
            return Err(CodegenError::TileSize { rows, cols });
        }
        let id = t.acc.0;
        let a = self.operand(t, &t.rows, &t.a)?;
        let b = self.operand(t, &t.cols, &t.b)?;
        let number = |d: DType| {
            if d == DType::BF16 {
                "bfloat"
            } else {
                type_name(d)
            }
        };
        let element = |m: MemId| number(self.k.mems[m.index()].dtype);
        let (ta, tb) = (element(t.a.0), element(t.b.0));

        self.line(&format!(
            "constexpr auto d{id} = mpp::tensor_ops::matmul2d_descriptor({rows}, {cols}, \
             static_cast<int>(dynamic_extent), {}, {}, false, \
             mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);",
            a.transposed, !b.transposed
        ));
        self.line(&format!(
            "mpp::tensor_ops::matmul2d<d{id}, execution_simdgroup> op{id};"
        ));
        for (name, ty) in [("A", ta), ("B", tb)] {
            self.line(&format!(
                "using {name}{id} = tensor<device {ty}, dextents<int, 2>, tensor_inline>;"
            ));
        }
        self.line(&format!(
            "auto t{id} = op{id}.get_destination_cooperative_tensor<A{id}, B{id}, float>();"
        ));
        self.line("#pragma unroll");
        self.line(&format!(
            "for (ushort e = 0; e < t{id}.get_capacity(); ++e) t{id}[e] = 0;"
        ));
        for (x, what) in [(&t.rows, "rows"), (&t.cols, "cols")] {
            let at = self.ix(&x.at)?;
            let (n, size) = (extent(x.var), extent(x.step));
            let long = at.long || needs_long(n.into());
            let ty = if long { "long" } else { "int" };
            let (n, size) = (literal(n, long), literal(size, long));
            let at = at.as_width(long);
            self.line(&format!(
                "const int {what}{id} = int(min({size}, {n} - {ty}({at})));"
            ));
        }
        let inner = extent(t.inner);
        let mut depth = 0;
        for v in &t.over {
            let (i, n) = (self.var(*v), extent(*v));
            let ty = if i.long { "long" } else { "int" };
            let i = i.text;
            self.line(&format!("for ({ty} {i} = 0; {i} < {n}; ++{i}) {{"));
            self.depth += 1;
            depth += 1;
        }
        self.line("{");
        for (name, ty, mem, x, own) in [
            ("A", ta, t.a.0, &a, format!("rows{id}")),
            ("B", tb, t.b.0, &b, format!("cols{id}")),
        ] {
            let (first, second) = if x.transposed {
                (own, inner.to_string())
            } else {
                (inner.to_string(), own)
            };
            self.line(&format!(
                "  {name}{id} x{name}((device {ty}*)(m{} + {}), dextents<int, 2>({first}, {second}), \
                 array<int, 2>{{1, {}}});",
                mem.0, x.base, x.step
            ));
        }
        self.line(&format!("  op{id}.run(xA, xB, t{id});"));
        self.line("}");
        for _ in 0..depth {
            self.depth -= 1;
            self.line("}");
        }

        self.line("#pragma unroll");
        self.line(&format!(
            "for (ushort e = 0; e < t{id}.get_capacity(); ++e) if (t{id}.is_valid_element(e)) {{"
        ));
        self.depth += 1;
        self.line(&format!(
            "const auto at = t{id}.get_multidimensional_index(e);"
        ));
        let (r, c) = (self.var(t.rows.step).text, self.var(t.cols.step).text);
        self.line(&format!("const int {r} = at[1], {c} = at[0];"));
        self.line(&format!("if ({r} < rows{id} && {c} < cols{id}) {{"));
        self.depth += 1;
        for x in [&t.rows, &t.cols] {
            let (v, at) = (self.var(x.var), self.ix(&x.at)?);
            let ty = if v.long { "long" } else { "int" };
            let step = self.var(x.step).text;
            let at = at.as_width(v.long);
            self.line(&format!("const {ty} {} = {at} + {step};", v.text));
        }
        self.line(&format!("const float a{id} = t{id}[e];"));
        self.lane = true;
        self.body(&t.body)?;
        self.lane = false;
        for _ in 0..2 {
            self.depth -= 1;
            self.line("}");
        }
        Ok(())
    }

    /// Zerlegt den Index eines Kacheloperanden in Anfang und Schritte.
    fn operand(&self, t: &Tile, own: &TileAxis, (_, at): &(MemId, Ix)) -> Res<Operand> {
        let bad = || CodegenError::IndexOverflow(at.to_string());
        let (step, rest) = at.linear_in(own.var).ok_or_else(bad)?;
        let (inner, rest) = rest.linear_in(t.inner).ok_or_else(bad)?;
        let base = Ix::sum([(&rest, 1), (&own.at, step)], 0, self.k);
        let transposed = inner != 1;
        let step = if transposed { inner } else { step };
        if step > i32::MAX.into() {
            return Err(bad());
        }
        Ok(Operand {
            base: self.ix(&base)?.text,
            transposed,
            step,
        })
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
            Val::Unary(o, a) => match (o, self.widened[a.index()], name(a)) {
                // Kommt x aus half oder bfloat, nimmt der Compiler fuer 1/x und sqrt(x) eine
                // ungenauere Fassung (1 ULP daneben, D39). Diese Formen haben denselben Wert.
                (UnaryOp::Recip, true, x) => format!("copysign(1.0f, {x}) / fabs({x})"),
                (UnaryOp::Sqrt, true, x) => format!("precise::sqrt(max({x}, -INFINITY))"),
                (o, _, x) => unary(*o, of(a), &x),
            },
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
