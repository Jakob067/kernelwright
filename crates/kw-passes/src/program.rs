//! Welche Knoten einen Puffer bekommen und welcher Kernel ihn schreibt.

use crate::decompose::{Decomposed, decompose};
use crate::fuse::fuse;
use crate::memory::plan;
use crate::region::{Region, Root};
use crate::schedule::Schedule;
use kw_ir::loops::{
    Acc, Buffer, Kernel, KernelError, Launch, Program, ProgramError, Slot, verify_kernel,
    verify_program,
};
use kw_ir::{Graph, IrError, NodeId, Op, ViewOp};
use std::collections::{BTreeSet, HashMap, HashSet};
use std::fmt;

/// Groesster Tensor in Elementen, auch fuer Produkte innerhalb von Matmul/Conv. Haelt jede
/// Indexrechnung weit unter 2^63.
const MAX_ELEMENTS: u64 = 1 << 40;

#[derive(Clone, PartialEq, Eq, Debug)]
pub enum LowerError {
    Ir(IrError),
    TooLarge(u64),
    /// Nichtleerer Index in eine leere Achse; jeder Index waere ausserhalb.
    GatherFromEmpty(NodeId),
    /// Composite nach `decompose`.
    Composite(NodeId),
    /// Eingaben werden geladen, nie berechnet.
    ComputedInput(NodeId),
    NoNeutral(Acc),
    /// Der Rest des Kernels braucht andere Elemente eines Matrixprodukts als das eigene.
    Unfusable,
    /// Ein Pass hat seine Nachbedingung verletzt; mit dem Text des Kernels.
    Kernel(KernelError, String),
    Program(ProgramError),
}

impl fmt::Display for LowerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Ir(e) => write!(f, "Zerlegung: {e}"),
            Self::TooLarge(n) => write!(f, "{n} Elemente, erlaubt sind {MAX_ELEMENTS}"),
            Self::GatherFromEmpty(n) => write!(f, "%{}: gather aus leerer Achse", n.0),
            Self::Composite(n) => write!(f, "%{}: Composite nicht zerlegt", n.0),
            Self::ComputedInput(n) => write!(f, "%{}: Eingabe ohne Puffer", n.0),
            Self::NoNeutral(a) => write!(f, "{} auf {} hat kein Neutrales", a.op.name(), a.dtype),
            Self::Unfusable => write!(f, "Knoten passen nicht in einen Kernel"),
            Self::Kernel(e, k) => write!(f, "Absenkung erzeugt ungueltigen Kernel: {e}\n{k}"),
            Self::Program(e) => write!(f, "Absenkung erzeugt ungueltiges Programm: {e}"),
        }
    }
}

impl std::error::Error for LowerError {}

impl From<IrError> for LowerError {
    fn from(e: IrError) -> Self {
        Self::Ir(e)
    }
}

/// Abschaltbare Passes.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Options {
    /// Ohne: jeder Kernel laeuft sequenziell in einem Thread.
    pub parallelize: bool,
    /// Ohne: Matmul und Conv laufen als gewoehnliche Schleifen.
    pub tiles: bool,
    /// Ohne: jeder Rechenknoten bekommt seinen eigenen Kernel und Puffer.
    pub fuse: bool,
    /// Ohne: jedes Zwischenergebnis hat eigenen Speicher.
    pub reuse: bool,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            parallelize: true,
            tiles: true,
            fuse: true,
            reuse: true,
        }
    }
}

impl Options {
    /// Kein Pass: ein sequenzieller Kernel je Rechenknoten.
    pub const NONE: Self = Self {
        parallelize: false,
        tiles: false,
        fuse: false,
        reuse: false,
    };

    /// Schalter zu einem Namen, fuer `--skip` und `skip=`.
    pub fn pass(&mut self, name: &str) -> Option<&mut bool> {
        match name {
            "parallelize" => Some(&mut self.parallelize),
            "tiles" => Some(&mut self.tiles),
            "fuse" => Some(&mut self.fuse),
            "reuse" => Some(&mut self.reuse),
            _ => None,
        }
    }

    /// Alles ausser den genannten Passes; `all` steht fuer jeden. Fehler: der unbekannte Name.
    pub fn without<'a>(names: impl IntoIterator<Item = &'a str>) -> Result<Self, &'a str> {
        let mut o = Self::default();
        for name in names {
            match name {
                "all" => o = Self::NONE,
                name => *o.pass(name).ok_or(name)? = false,
            }
        }
        Ok(o)
    }
}

/// Vorbedingung: `g` ist verifiziert. Nachbedingung: `verify_program` nimmt das Ergebnis an, und
/// jeder Ausgabepuffer enthaelt den Wert der Graph-Ausgabe innerhalb der Schranken aus D8.
pub fn lower(g: &Graph, options: Options) -> Result<Program, LowerError> {
    let Decomposed {
        graph,
        inline,
        contractions,
    } = decompose(g)?;
    let sizes = graph.nodes().iter().map(|n| n.ty.shape.numel());
    if let Some(n) = sizes.max().filter(|&n| n > MAX_ELEMENTS) {
        return Err(LowerError::TooLarge(n));
    }
    let region = Region {
        graph: &graph,
        inline,
        stored_views: HashSet::new(),
        contractions: &contractions,
        layouts: HashMap::new(),
    };
    let mut l = Lowering {
        p: Program {
            inputs: graph.input_types().into_iter().cloned().collect(),
            outputs: graph
                .outputs()
                .iter()
                .map(|&o| graph.ty(o).clone())
                .collect(),
            ..Program::default()
        },
        region,
        schedule: Schedule {
            parallel: options.parallelize,
            tiles: options.tiles,
            ..Schedule::default()
        },
        buffers: HashMap::new(),
        kernels: HashMap::new(),
    };
    for (id, n) in graph.ids().zip(graph.nodes()) {
        if let Op::Input(i) = n.op {
            let b = l.buffer(id, Slot::Input(i as usize));
            l.buffers.insert(id, b);
        }
    }

    // Eine Ausgabe, die ein berechneter Knoten oder dessen Reshape ist, bekommt dessen Puffer.
    // Eingaben, Konstanten, uebrige Views und Wiederholungen werden kopiert.
    let mut wanted = BTreeSet::new();
    let mut copies = Vec::new();
    let mut roots = Vec::new();
    for (i, &o) in graph.outputs().iter().enumerate() {
        let b = l.buffer(o, Slot::Output(i));
        let node = l.region.behind_reshapes(o);
        if graph.ty(o).shape.numel() == 0 {
            continue;
        }
        if l.region.is_buffer(node) && !l.buffers.contains_key(&node) {
            l.buffers.insert(node, b);
            wanted.insert(node);
            roots.push(Root { node, copy: false });
        } else {
            copies.push((o, b));
            roots.push(Root {
                node: o,
                copy: true,
            });
        }
    }
    if options.fuse {
        fuse(&mut l.region, &roots, &l.schedule)?;
    }

    // Operanden haben kleinere Nummern: von hinten nach vorn sind beim Absenken eines Knotens alle
    // Leser bekannt, ungelesene Knoten fallen weg.
    let mut launches = Vec::new();
    for &(node, b) in copies.iter().rev() {
        launches.push(l.launch(Root { node, copy: true }, b, &mut wanted)?);
    }
    while let Some(node) = wanted.pop_last() {
        let (root, b) = (Root { node, copy: false }, l.buffers[&node]);
        launches.push(l.launch(root, b, &mut wanted)?);
    }
    launches.reverse();
    l.p.launches = launches;
    plan(&mut l.p, options.reuse);
    if cfg!(debug_assertions) {
        verify_program(&l.p).map_err(LowerError::Program)?;
    }
    Ok(l.p)
}

struct Lowering<'a> {
    p: Program,
    region: Region<'a>,
    schedule: Schedule,
    buffers: HashMap<NodeId, usize>,
    kernels: HashMap<Kernel, usize>,
}

impl Lowering<'_> {
    fn buffer(&mut self, n: NodeId, slot: Slot) -> usize {
        let ty = self.region.graph.ty(n);
        self.p.buffers.push(Buffer {
            dtype: ty.dtype,
            len: ty.shape.numel() as i64,
            slot,
            fill: None,
        });
        self.p.buffers.len() - 1
    }

    /// Start, der `root` nach Puffer `to` schreibt. Gelesene Knoten kommen nach `wanted`.
    fn launch(
        &mut self,
        root: Root,
        to: usize,
        wanted: &mut BTreeSet<NodeId>,
    ) -> Result<Launch, LowerError> {
        let lowered = self.region.kernel(root, &self.schedule)?;
        let k = checked(lowered.kernel)?;
        let mut args = Vec::new();
        for s in lowered.sources {
            let b = match self.buffers.get(&s) {
                Some(&b) => b,
                None => {
                    let b = self.buffer(s, Slot::Temp { offset: 0 });
                    self.buffers.insert(s, b);
                    b
                }
            };
            if !matches!(self.p.buffers[b].slot, Slot::Input(_)) {
                wanted.insert(s);
            }
            args.push(b);
        }
        args.push(to);
        let next = self.p.kernels.len();
        let kernel = *self.kernels.entry(k.clone()).or_insert(next);
        if kernel == next {
            self.p.kernels.push(k);
        }
        Ok(Launch { kernel, args })
    }
}

fn checked(k: Kernel) -> Result<Kernel, LowerError> {
    if cfg!(debug_assertions) {
        verify_kernel(&k).map_err(|e| LowerError::Kernel(e, k.to_string()))?;
    }
    Ok(k)
}

impl Region<'_> {
    fn behind_reshapes(&self, mut n: NodeId) -> NodeId {
        while let Op::View(ViewOp::Reshape(_), x) = self.graph.node(n).op {
            n = x;
        }
        n
    }
}
