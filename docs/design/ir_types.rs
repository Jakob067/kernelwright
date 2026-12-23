//! Entwurf Graph-IR und Schleifen-IR. Kein Crate: wird zu Beginn von Etappe A bzw. B nach kw-ir
//! uebernommen. Geprueft durch `docs/design/check.sh`.

macro_rules! ids { ($($n:ident),* $(,)?) => { $(
    #[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Debug)] pub struct $n(pub u32); )* } }
ids!(NodeId, DenseId, VarId, IxId, ValId, AccId, MemId);

// ---------------------------------------------------------------- gemeinsam

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum DType {
    Bool,
    I32,
    I64,
    F16,
    BF16,
    F32,
}

/// Skalar als Bitmuster: Eq/Hash sind damit exakt (-0.0 != +0.0, NaN-Payload bleibt erhalten).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Scalar {
    Bool(bool),
    I32(i32),
    I64(i64),
    F16(u16),
    BF16(u16),
    F32(u32),
}

/// Dimension 0 ist erlaubt (leerer Tensor), Rang 0 ist ein Skalar.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct Shape(pub Box<[u64]>);

#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct Ty {
    pub dtype: DType,
    pub shape: Shape,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum UnaryOp {
    Neg,
    Abs,
    Exp,
    Log,
    Sin,
    Cos,
    Tanh,
    Sqrt,
    Recip,
    Floor,
    Not,
}
/// Max: `a >= b || a != a ? a : b`. NaN propagiert, bei Gleichheit gewinnt der erste Operand
/// (deckt sich mit torch.maximum/relu auf der CPU inklusive -0.0, siehe bench/probes/ulp.py).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum BinaryOp {
    Add,
    Sub,
    Mul,
    Div,
    Rem,
    Pow,
    Max,
    And,
    Or,
}
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum CmpOp {
    Eq,
    Ne,
    Lt,
    Le,
}
/// Neutrale Elemente: Sum = +0.0, Max = -inf bzw. Integer-Minimum.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum ReduceOp {
    Sum,
    Max,
}

// ---------------------------------------------------------------- Graph-IR: was

/// Reine Umindizierung ohne Kopie; nur Pad braucht zusaetzlich eine Bereichsabfrage.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub enum ViewOp {
    Reshape(Shape),
    Permute(Box<[u8]>),
    /// Nur Dimensionen der Groesse 1 duerfen wachsen. Einzige Form von Broadcasting.
    Expand(Shape),
    Pad {
        lo: Box<[u64]>,
        hi: Box<[u64]>,
        value: Scalar,
    },
    Slice {
        start: Box<[u64]>,
        len: Box<[u64]>,
        step: Box<[u64]>,
    },
    /// Achse N -> [O, size] mit Quellindex o*stride + k*dilation. Fuer Conv und Pooling.
    Window {
        axis: u8,
        size: u64,
        stride: u64,
        dilation: u64,
    },
}

/// Bleibt als Knoten erhalten, bis `lower_composite` ihn in Window/Mul/Reduce zerlegt oder die
/// Partitionierung einen Bibliotheksaufruf waehlt. Der Interpreter wertet immer die Zerlegung aus.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub enum Composite {
    /// [..b, m, k] x [..b, k, n]; Batch-Dimensionen sind bereits explizit expandiert.
    MatMul { a: NodeId, b: NodeId },
    /// NCHW x OIHW, Eingabe bereits gepaddet.
    Conv2d {
        x: NodeId,
        w: NodeId,
        stride: [u64; 2],
        dilation: [u64; 2],
        groups: u64,
    },
}

#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub enum Op {
    Input(u32),
    /// Rang 0; groessere Konstanten entstehen durch Reshape + Expand.
    Const(Scalar),
    /// Gewichte/Tabellen, ueber Inhalts-Hash geteilt.
    Dense(DenseId),
    Unary(UnaryOp, NodeId),
    Binary(BinaryOp, NodeId, NodeId),
    Compare(CmpOp, NodeId, NodeId),
    Select {
        cond: NodeId,
        t: NodeId,
        f: NodeId,
    },
    Cast(DType, NodeId),
    /// Entfernt die Achsen; `axes` ist aufsteigend und nicht leer.
    Reduce {
        op: ReduceOp,
        axes: Box<[u8]>,
        x: NodeId,
    },
    View(ViewOp, NodeId),
    /// out[..a, i.., ..b] = data[..a, index[i..], ..b]. Index ausserhalb: Fehler im Interpreter.
    Gather {
        data: NodeId,
        axis: u8,
        index: NodeId,
    },
    Composite(Composite),
}

#[derive(Clone, Debug)]
pub struct Node {
    pub op: Op,
    pub ty: Ty,
}

/// Arena-Reihenfolge ist topologisch (Operanden haben kleinere IDs), damit azyklisch per Konstruktion.
/// Hash-Consing ueber (op, ty).
#[derive(Clone, Default, Debug)]
pub struct Graph {
    pub nodes: Vec<Node>,
    pub interned: std::collections::HashMap<(Op, Ty), NodeId>,
    pub outputs: Vec<NodeId>,
}

// ---------------------------------------------------------------- Schleifen-IR: wie
//
// Semantik: die *sequenzielle* Ausfuehrung des Baums, unabhaengig von `Exec`. `Exec` ist nur eine
// Abbildung auf die Hardware; ein Schritt ist gueltig, wenn sie diese Semantik erhaelt (bis auf in
// `Fp` erlaubte Umordnung). Zwischen aufeinanderfolgenden Thread-Schleifen liegt logisch eine Barriere.

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Exec {
    Group(u8),
    Thread(u8),
    Seq,
    Unroll,
    Vector,
}

/// `carries` ist orthogonal zu `exec`: eine Reduktion kann sequenziell, ausgerollt oder ueber Threads
/// laufen. Schliesst eine Thread-Schleife mit `carries`, kombiniert der Codegen ueber die Gruppe
/// (CUDA: Shared Memory, Metal: simd_/threadgroup). Group mit `carries` lehnt der Verifier ab.
#[derive(Clone, Debug)]
pub struct LoopVar {
    pub name: &'static str,
    pub extent: u32,
    pub exec: Exec,
    pub carries: Vec<AccId>,
}

/// Affin per Konstruktion (Mul/Div/Mod nur mit Konstanten), Div/Mod abrundend.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Ix {
    Const(i64),
    Var(VarId),
    Add(IxId, IxId),
    Mul(IxId, i64),
    Div(IxId, std::num::NonZeroU32),
    Mod(IxId, std::num::NonZeroU32),
    /// Datenabhaengiger Index (Gather). `bound`: gueltig ist 0..bound.
    Data {
        val: ValId,
        bound: u32,
    },
}
/// Geschlossenes Intervall, beim Einfuegen in die Arena berechnet.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Range {
    pub min: i64,
    pub max: i64,
}

/// SSA. Loads sind durch `Stmt::Def` an eine Stelle gebunden, damit gegen Stores geordnet.
#[derive(Clone, PartialEq, Debug)]
pub enum Val {
    Const(Scalar),
    Index(IxId),
    Load {
        mem: MemId,
        at: Vec<IxId>,
    },
    Unary(UnaryOp, ValId),
    Binary(BinaryOp, ValId, ValId),
    Compare(CmpOp, ValId, ValId),
    Select(ValId, ValId, ValId),
    Cast(DType, ValId),
    /// Nur durch einen expliziten Schritt erzeugt; der Backend-Compiler kontrahiert nie selbst.
    Fma(ValId, ValId, ValId),
    /// Erst lesbar, nachdem alle Schleifen geschlossen sind, die den Akkumulator tragen.
    Acc(AccId),
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Space {
    Global {
        writable: bool,
    },
    /// Pro Gruppe.
    Shared,
    /// Pro Thread. Fuehrende Indizes sind genau die Thread-Variablen; der Codegen streicht sie.
    Local,
}
#[derive(Clone, Debug)]
pub struct Mem {
    pub name: &'static str,
    pub dtype: DType,
    pub space: Space,
    pub dims: Vec<u32>,
}

#[derive(Clone, Debug)]
pub enum Stmt {
    Loop {
        var: VarId,
        body: Vec<Stmt>,
    },
    Def(ValId),
    Store {
        mem: MemId,
        at: Vec<IxId>,
        val: ValId,
    },
    Accumulate {
        acc: AccId,
        val: ValId,
    },
    /// Rest nicht teilbarer Splits: `body` laeuft nur fuer ix < bound.
    Guard {
        ix: IxId,
        bound: u32,
        body: Vec<Stmt>,
    },
}

/// Erlaubte Abweichungen von der sequenziellen Gleitkomma-Semantik.
#[derive(Clone, Copy, Default, Debug)]
pub struct Fp {
    pub reassoc_sum: bool,
    pub contract: bool,
}

#[derive(Clone, Default, Debug)]
pub struct Kernel {
    pub name: &'static str,
    pub mems: Vec<Mem>,
    pub vars: Vec<LoopVar>,
    pub accs: Vec<(&'static str, ReduceOp, DType)>,
    pub ixs: Vec<(Ix, Range)>,
    pub vals: Vec<(Val, DType)>,
    pub body: Vec<Stmt>,
    pub fp: Fp,
}

// ---------------------------------------------------------------- Suche

/// Replay = Kernel nach der Absenkung + Folge von Schritten. IDs werden deterministisch vergeben.
#[derive(Clone, PartialEq, Debug)]
pub enum Step {
    /// v -> aussen*factor + innen; nicht teilbar ergibt Guard.
    Split {
        var: VarId,
        factor: u32,
    },
    Interchange {
        outer: VarId,
    },
    SetExec {
        var: VarId,
        exec: Exec,
    },
    /// Benachbarte Schleifen gleichen Bereichs verschmelzen.
    FuseLoops {
        first: VarId,
        second: VarId,
    },
    /// Wert zwischenspeichern statt neu berechnen.
    Materialize {
        val: ValId,
        space: Space,
    },
    /// Global gelesene Kachel zuerst nach Shared kopieren.
    Stage {
        mem: MemId,
        tile: Vec<VarId>,
    },
    Contract {
        add: ValId,
    },
}
