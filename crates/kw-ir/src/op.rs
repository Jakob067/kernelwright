use crate::types::{DType, Scalar, Shape};

/// Index in die Arena eines Graphen.
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Debug)]
pub struct NodeId(pub u32);

impl NodeId {
    pub fn index(self) -> usize {
        self.0 as usize
    }
}

macro_rules! named_ops {
    ($(#[$m:meta])* $t:ident { $($v:ident = $n:literal),* $(,)? }) => {
        $(#[$m])*
        #[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
        pub enum $t { $($v),* }
        impl $t {
            pub const ALL: &'static [Self] = &[$(Self::$v),*];
            pub fn name(self) -> &'static str {
                match self { $(Self::$v => $n),* }
            }
            pub fn from_name(s: &str) -> Option<Self> {
                Self::ALL.iter().copied().find(|o| o.name() == s)
            }
        }
    };
}

named_ops!(
    /// Neg/Abs auf Zahlen (Integer mit Ueberlauf modulo 2^n), Not auf Bool, der Rest auf Gleitkomma.
    UnaryOp {
        Neg = "neg", Abs = "abs", Exp = "exp", Log = "log", Sin = "sin", Cos = "cos",
        Tanh = "tanh", Sqrt = "sqrt", Recip = "recip", Floor = "floor", Not = "not",
    }
);
named_ops!(
    /// Add/Sub/Mul/Max auf Zahlen (Integer modulo 2^n), Div/Rem/Pow auf Gleitkomma, And/Or auf Bool.
    /// Rem ist fmod (Vorzeichen des Dividenden). Max propagiert NaN.
    BinaryOp {
        Add = "add", Sub = "sub", Mul = "mul", Div = "div", Rem = "rem", Pow = "pow",
        Max = "max", And = "and", Or = "or",
    }
);
named_ops!(
    /// Lt/Le nicht auf Bool.
    CmpOp { Eq = "cmp.eq", Ne = "cmp.ne", Lt = "cmp.lt", Le = "cmp.le" }
);
named_ops!(
    /// Neutrale Elemente: Sum = +0.0, Max = -inf bzw. Integer-Minimum.
    ReduceOp { Sum = "reduce.sum", Max = "reduce.max" }
);

/// Reine Umindizierung ohne Kopie; nur Pad braucht zusaetzlich eine Bereichsabfrage.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub enum ViewOp {
    Reshape(Shape),
    /// Ausgabeachse i liest Eingabeachse perm[i].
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

/// Bleibt als Knoten erhalten, bis `lower_composite` ihn zerlegt oder die Partitionierung einen
/// Bibliotheksaufruf waehlt. Der Interpreter wertet immer die Zerlegung aus. Nur Gleitkomma.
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
    Unary(UnaryOp, NodeId),
    Binary(BinaryOp, NodeId, NodeId),
    Compare(CmpOp, NodeId, NodeId),
    Select {
        cond: NodeId,
        t: NodeId,
        f: NodeId,
    },
    Cast(DType, NodeId),
    /// Entfernt die Achsen; `axes` ist streng aufsteigend und nicht leer.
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

impl Op {
    pub fn operands(&self) -> Vec<NodeId> {
        let mut c = self.clone();
        let mut out = Vec::new();
        c.for_each_operand_mut(|id| out.push(*id));
        out
    }

    /// Gleiche Operation mit umbenannten Operanden.
    #[must_use]
    pub fn map_operands(&self, f: impl Fn(NodeId) -> NodeId) -> Self {
        let mut c = self.clone();
        c.for_each_operand_mut(|id| *id = f(*id));
        c
    }

    fn for_each_operand_mut(&mut self, mut f: impl FnMut(&mut NodeId)) {
        match self {
            Self::Input(_) | Self::Const(_) => {}
            Self::Unary(_, x) | Self::Cast(_, x) | Self::Reduce { x, .. } | Self::View(_, x) => {
                f(x);
            }
            Self::Binary(_, a, b)
            | Self::Compare(_, a, b)
            | Self::Gather {
                data: a, index: b, ..
            }
            | Self::Composite(Composite::MatMul { a, b } | Composite::Conv2d { x: a, w: b, .. }) => {
                f(a);
                f(b);
            }
            Self::Select { cond, t, f: e } => {
                f(cond);
                f(t);
                f(e);
            }
        }
    }
}
