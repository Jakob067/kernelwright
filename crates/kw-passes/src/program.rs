//! Welche Knoten einen Puffer bekommen und welcher Kernel ihn schreibt.

use crate::cost::estimate;
use crate::decompose::{Decomposed, decompose};
use crate::fuse::fuse;
use crate::layout::{Laid, layout};
use crate::memory::plan;
use crate::problem::Problem;
use crate::region::{Region, Root};
use crate::schedule::Schedule;
use kw_ir::loops::{
    Acc, Buffer, Kernel, KernelError, Launch, Program, ProgramError, Slot, verify_kernel,
    verify_program,
};
use kw_ir::{Graph, IrError, NodeId, Op, ViewOp, extract};
use std::collections::{BTreeSet, HashMap, HashSet};
use std::fmt;

/// Groesster Tensor in Elementen, auch fuer Produkte innerhalb von Matmul/Conv. Haelt jede
/// Indexrechnung weit unter 2^63.
const MAX_ELEMENTS: u64 = 1 << 40;

/// So viele Threads fasst eine Gruppe hoechstens (Metal Feature Set Tables, jede Apple-GPU).
pub const MAX_THREADS: u64 = 1024;

/// Laengste erlaubte Laufzeit eines Kernels nach Schaetzung.
const MAX_SECONDS: u64 = 10;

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
    /// Der Plan verlangt mehr Threads je Gruppe als `MAX_THREADS`.
    TooManyThreads(u64),
    /// Geschaetzte Laufzeit eines Kernels in Sekunden. Metal bricht ihn nicht zuverlaessig ab, und
    /// solange er laeuft, steht die GPU fuer den ganzen Rechner fast still.
    TooSlow(u64),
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
            Self::TooSlow(s) => {
                write!(f, "ein Kernel liefe etwa {s} s, erlaubt sind {MAX_SECONDS}")
            }
            Self::TooManyThreads(n) => {
                write!(f, "{n} Threads je Gruppe, erlaubt sind {MAX_THREADS}")
            }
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
    /// Ohne: Faltungen lesen und schreiben NCHW.
    pub layout: bool,
    /// Ohne: jeder Rechenknoten bekommt seinen eigenen Kernel und Puffer.
    pub fuse: bool,
    /// Ohne: auch was nur von festen Eingaben abhaengt, laeuft bei jedem Lauf.
    pub prepare: bool,
    /// Ohne: jedes Zwischenergebnis hat eigenen Speicher.
    pub reuse: bool,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            parallelize: true,
            tiles: true,
            layout: true,
            fuse: true,
            prepare: true,
            reuse: true,
        }
    }
}

impl Options {
    /// Fester Plan mit diesen Schaltern.
    pub fn schedule(&self) -> Schedule {
        Schedule {
            parallel: self.parallelize,
            tiles: self.tiles,
            ..Schedule::default()
        }
    }

    /// Kein Pass: ein sequenzieller Kernel je Rechenknoten.
    pub const NONE: Self = Self {
        parallelize: false,
        tiles: false,
        layout: false,
        fuse: false,
        prepare: false,
        reuse: false,
    };

    /// Schalter zu einem Namen, fuer `--skip` und `skip=`.
    pub fn pass(&mut self, name: &str) -> Option<&mut bool> {
        match name {
            "parallelize" => Some(&mut self.parallelize),
            "tiles" => Some(&mut self.tiles),
            "layout" => Some(&mut self.layout),
            "fuse" => Some(&mut self.fuse),
            "prepare" => Some(&mut self.prepare),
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
    lower_fixed(g, &[], options)
}

/// Wie `lower`; der Aufrufer verspricht, dass die Eingaben `fixed` zwischen zwei Laeufen gleich
/// bleiben oder er die vorbereitenden Starts wiederholt.
pub fn lower_fixed(g: &Graph, fixed: &[usize], options: Options) -> Result<Program, LowerError> {
    let schedule = options.schedule();
    lower_planned(g, fixed, options, &mut |_| schedule.clone()).map(|(p, _)| p)
}

/// Wer einen eigenen Puffer bekommt.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Fusion {
    /// Jeder Rechenknoten.
    None,
    /// Nach geschaetzter Zeit.
    Estimated,
    /// Nur die Ausgabe; der ganze Graph ist ein Kernel.
    All,
}

/// Waehlt den Plan eines Kernels.
pub type Planner<'a> = &'a mut dyn FnMut(&Problem) -> Schedule;

/// Wie `lower_fixed`, aber `planner` bestimmt den Plan je Kernel. Was einen Kernel bildet, haengt davon
/// nicht ab: die Fusion rechnet immer mit dem festen Plan. Liefert dazu je Start die Aufgabe seines
/// Kernels.
pub fn lower_planned(
    g: &Graph,
    fixed: &[usize],
    options: Options,
    planner: Planner,
) -> Result<(Program, Vec<Problem>), LowerError> {
    let fixed = if options.prepare { fixed } else { &[] };
    let laid = if options.layout {
        layout(g)?
    } else {
        Laid {
            graph: g.clone(),
            stored: HashSet::new(),
        }
    };
    let fusion = if options.fuse {
        Fusion::Estimated
    } else {
        Fusion::None
    };
    lower_laid(&laid, fixed, options, fusion, planner)
}

pub(crate) fn lower_laid(
    laid: &Laid,
    fixed: &[usize],
    options: Options,
    fusion: Fusion,
    planner: Planner,
) -> Result<(Program, Vec<Problem>), LowerError> {
    let Decomposed {
        graph,
        inline,
        contractions,
        stored,
        origin,
        result,
    } = decompose(&laid.graph, &laid.stored)?;
    let sizes = graph.nodes().iter().map(|n| n.ty.shape.numel());
    if let Some(n) = sizes.max().filter(|&n| n > MAX_ELEMENTS) {
        return Err(LowerError::TooLarge(n));
    }
    let region = Region {
        graph: &graph,
        inline,
        stored_views: stored,
        contractions: &contractions,
        fixed: only_from(&graph, fixed),
    };
    let mut l = Lowering {
        p: Program {
            inputs: graph.input_types().into_iter().cloned().collect(),
            outputs: graph
                .outputs()
                .iter()
                .map(|&o| graph.ty(o).clone())
                .collect(),
            fixed: fixed.to_vec(),
            ..Program::default()
        },
        region,
        laid,
        origin,
        result,
        planner,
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
        let computed = !matches!(graph.node(node).op, Op::View(..));
        if computed && l.region.is_buffer(node) && !l.buffers.contains_key(&node) {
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
    match fusion {
        Fusion::None => {}
        Fusion::Estimated => fuse(&mut l.region, &roots, &options.schedule())?,
        Fusion::All => {
            let own = |n: &NodeId| {
                roots.contains(&Root {
                    node: *n,
                    copy: false,
                })
            };
            let stored = l.region.stored_views.clone();
            let hidden = |n: &NodeId| !own(n) && !stored.contains(n);
            l.region.inline.extend(graph.ids().filter(hidden));
        }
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
    if options.prepare {
        launches = prepare(&mut l.p, launches);
    }
    let (launches, problems) = launches.into_iter().unzip();
    l.p.launches = launches;
    plan(&mut l.p, options.reuse);
    if cfg!(debug_assertions) {
        verify_program(&l.p).map_err(LowerError::Program)?;
    }
    Ok((l.p, problems))
}

struct Lowering<'a, 'p> {
    p: Program,
    region: Region<'a>,
    /// Graph vor `decompose` und die Zuordnung seiner Knoten.
    laid: &'a Laid,
    origin: Vec<NodeId>,
    result: Vec<NodeId>,
    planner: Planner<'p>,
    buffers: HashMap<NodeId, usize>,
    kernels: HashMap<Kernel, usize>,
}

impl Lowering<'_, '_> {
    /// Teilgraph, den der Kernel fuer `root` rechnet.
    fn problem(&self, root: Root) -> Result<Problem, LowerError> {
        let at = self.origin[root.node.index()];
        let is_buffer = |n: NodeId| self.region.is_buffer(self.result[n.index()]);
        let view = matches!(self.laid.graph.node(at).op, Op::View(..));
        if root.copy && !view && is_buffer(at) {
            // Kopie eines schon gerechneten Puffers.
            let mut graph = Graph::new();
            let x = graph.input(self.laid.graph.ty(at).clone())?;
            graph.set_outputs(vec![x])?;
            return Ok(Problem {
                graph,
                margin: false,
            });
        }
        let (graph, _) = extract(&self.laid.graph, &[at], is_buffer)?;
        let margin = !root.copy && view;
        Ok(Problem { graph, margin })
    }

    fn buffer(&mut self, n: NodeId, slot: Slot) -> usize {
        let node = self.region.graph.node(n);
        let ty = &node.ty;
        // Ein gespeicherter Rand wird nur einmal gefuellt; Kernel schreiben das Innere.
        let fill = match (&node.op, slot) {
            (Op::View(ViewOp::Pad { value, .. }, _), Slot::Temp { .. }) => Some(*value),
            _ => None,
        };
        self.p.buffers.push(Buffer {
            dtype: ty.dtype,
            len: ty.shape.numel() as i64,
            slot,
            fill,
        });
        self.p.buffers.len() - 1
    }

    /// Start, der `root` nach Puffer `to` schreibt, und seine Aufgabe. Gelesene Knoten kommen nach
    /// `wanted`.
    fn launch(
        &mut self,
        root: Root,
        to: usize,
        wanted: &mut BTreeSet<NodeId>,
    ) -> Result<(Launch, Problem), LowerError> {
        let problem = self.problem(root)?;
        let schedule = (self.planner)(&problem);
        let lowered = self.region.kernel(root, &schedule)?;
        let k = checked(lowered.kernel)?;
        let threads = k.grid().threads.iter().product();
        if threads > MAX_THREADS {
            return Err(LowerError::TooManyThreads(threads));
        }
        let seconds = estimate(&k);
        if seconds > MAX_SECONDS as f64 {
            return Err(LowerError::TooSlow(seconds as u64));
        }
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
        Ok((Launch { kernel, args }, problem))
    }
}

/// Zieht alle Starts nach vorn, die nur feste Eingaben und einander lesen und keine Ausgabe schreiben.
fn prepare<T>(p: &mut Program, launches: Vec<(Launch, T)>) -> Vec<(Launch, T)> {
    let mut known: Vec<bool> = p
        .buffers
        .iter()
        .map(|b| matches!(b.slot, Slot::Input(i) if p.fixed.contains(&i)))
        .collect();
    let (mut once, mut always) = (Vec::new(), Vec::new());
    for l in launches {
        let mems = &p.kernels[l.0.kernel].mems;
        let args = || mems.iter().zip(&l.0.args);
        let stays = args().all(|(m, &b)| {
            if m.writable {
                matches!(p.buffers[b].slot, Slot::Temp { .. })
            } else {
                known[b]
            }
        });
        if stays {
            for (_, &b) in args().filter(|(m, _)| m.writable) {
                known[b] = true;
            }
            once.push(l);
        } else {
            always.push(l);
        }
    }
    p.prepared = once.len();
    once.extend(always);
    once
}

/// Knoten, die von mindestens einer der Eingaben `fixed` und von keiner anderen abhaengen.
fn only_from(g: &Graph, fixed: &[usize]) -> HashSet<NodeId> {
    let mut found = HashSet::new();
    let mut constant = HashSet::new();
    for (id, n) in g.ids().zip(g.nodes()) {
        let of = n.op.operands();
        let is_fixed = match n.op {
            Op::Input(i) => fixed.contains(&(i as usize)),
            _ => of.iter().any(|o| found.contains(o)),
        };
        let known = |o: &NodeId| found.contains(o) || constant.contains(o);
        if is_fixed && of.iter().all(known) {
            found.insert(id);
        } else if !matches!(n.op, Op::Input(_)) && of.iter().all(|o| constant.contains(o)) {
            constant.insert(id);
        }
    }
    found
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
