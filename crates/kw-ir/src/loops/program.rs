use super::{Kernel, KernelError, verify_kernel};
use crate::types::{DType, Scalar, Ty};
use std::fmt;

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Slot {
    Input(usize),
    Output(usize),
    /// Zwischenergebnis ab Byte `offset` im gemeinsamen Block der Runtime. Puffer duerfen sich
    /// ueberlappen, wenn ihre Lebensdauern es nicht tun.
    Temp {
        offset: u64,
    },
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Buffer {
    pub dtype: DType,
    /// Elemente
    pub len: i64,
    pub slot: Slot,
    /// Nur Temp: Inhalt vor dem ersten Lauf. Kernel duerfen dann einen Teil auslassen, er behaelt
    /// diesen Wert ueber alle Laeufe; der Speicher gehoert deshalb diesem Puffer allein.
    pub fill: Option<Scalar>,
}

impl Buffer {
    pub fn bytes(&self) -> u64 {
        self.len.unsigned_abs() * self.dtype.size_bytes() as u64
    }
}

/// Ein Kernelstart; `args[i]` ist der Puffer fuer Parameter i.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Launch {
    pub kernel: usize,
    pub args: Vec<usize>,
}

/// Abgesenkter Graph: Kernelstarts in Ausfuehrungsreihenfolge. Gleiche Kernel gibt es einmal.
#[derive(Clone, PartialEq, Eq, Default, Debug)]
pub struct Program {
    pub inputs: Vec<Ty>,
    pub outputs: Vec<Ty>,
    pub buffers: Vec<Buffer>,
    pub kernels: Vec<Kernel>,
    pub launches: Vec<Launch>,
    /// Eingaben, die zwischen zwei Laeufen gleich bleiben (Gewichte).
    pub fixed: Vec<usize>,
    /// So viele Starts am Anfang haengen nur von `fixed` ab. Sie laufen einmal, alle spaeteren bei
    /// jedem Lauf.
    pub prepared: usize,
}

impl Program {
    /// Groesse des Blocks fuer alle Zwischenergebnisse in Byte.
    pub fn temp_bytes(&self) -> u64 {
        let end = |b: &Buffer| match b.slot {
            Slot::Temp { offset } => Some(offset + b.bytes()),
            Slot::Input(_) | Slot::Output(_) => None,
        };
        self.buffers.iter().filter_map(end).max().unwrap_or(0)
    }
}

#[derive(Clone, PartialEq, Eq, Debug)]
pub enum ProgramError {
    Kernel {
        kernel: usize,
        error: KernelError,
    },
    /// Nummer, Datentyp oder Laenge eines Arguments passt nicht zum Parameter.
    Argument {
        launch: usize,
        param: usize,
    },
    ReadBeforeWrite {
        launch: usize,
        buffer: usize,
    },
    WrittenTwice {
        buffer: usize,
    },
    WritesInput {
        launch: usize,
        buffer: usize,
    },
    /// Puffer passt nicht zum Typ der Ein- oder Ausgabe, oder es gibt ihn nicht genau einmal.
    Slot(Slot),
    NeverWritten {
        buffer: usize,
    },
    /// Zwei Zwischenergebnisse leben gleichzeitig im selben Speicher.
    Overlap {
        a: usize,
        b: usize,
    },
    /// Vorbereitender Start haengt von einer veraenderlichen Eingabe ab oder schreibt eine Ausgabe.
    Prepared {
        launch: usize,
        buffer: usize,
    },
    /// Vorbelegung bei Ein- oder Ausgabe oder mit falschem Datentyp.
    Fill {
        buffer: usize,
    },
}

impl fmt::Display for ProgramError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Kernel { kernel, error } => write!(f, "Kernel {kernel}: {error}"),
            Self::Argument { launch, param } => {
                write!(f, "Start {launch}: Argument {param} passt nicht zum Kernel")
            }
            Self::ReadBeforeWrite { launch, buffer } => {
                write!(
                    f,
                    "Start {launch} liest Puffer {buffer}, bevor er geschrieben ist"
                )
            }
            Self::WrittenTwice { buffer } => write!(f, "Puffer {buffer} wird zweimal geschrieben"),
            Self::WritesInput { launch, buffer } => {
                write!(f, "Start {launch} schreibt in Eingabepuffer {buffer}")
            }
            Self::Slot(s) => write!(f, "{s:?} passt nicht zu genau einem Puffer"),
            Self::NeverWritten { buffer } => write!(f, "Puffer {buffer} wird nie geschrieben"),
            Self::Overlap { a, b } => write!(f, "Puffer {a} und {b} ueberschreiben sich"),
            Self::Prepared { launch, buffer } => {
                write!(
                    f,
                    "Start {launch} soll nur einmal laufen, benutzt aber Puffer {buffer}"
                )
            }
            Self::Fill { buffer } => write!(f, "Puffer {buffer}: Vorbelegung unzulaessig"),
        }
    }
}

impl std::error::Error for ProgramError {}

pub fn verify_program(p: &Program) -> Result<(), ProgramError> {
    for (kernel, k) in p.kernels.iter().enumerate() {
        verify_kernel(k).map_err(|error| ProgramError::Kernel { kernel, error })?;
    }
    let slots = |tys: &[Ty], slot: fn(usize) -> Slot| {
        for (i, ty) in tys.iter().enumerate() {
            let s = slot(i);
            let mut found = p.buffers.iter().filter(|b| b.slot == s);
            let fits = |b: &Buffer| {
                b.dtype == ty.dtype && u64::try_from(b.len).is_ok_and(|n| n == ty.shape.numel())
            };
            if !found.next().is_some_and(fits) || found.next().is_some() {
                return Err(ProgramError::Slot(s));
            }
        }
        Ok(())
    };
    slots(&p.inputs, Slot::Input)?;
    slots(&p.outputs, Slot::Output)?;

    let mut written: Vec<bool> = p
        .buffers
        .iter()
        .map(|b| matches!(b.slot, Slot::Input(_)))
        .collect();
    for (launch, l) in p.launches.iter().enumerate() {
        let k = p.kernels.get(l.kernel).ok_or(ProgramError::Argument {
            launch,
            param: usize::MAX,
        })?;
        if k.mems.len() != l.args.len() {
            let param = l.args.len();
            return Err(ProgramError::Argument { launch, param });
        }
        let args = || k.mems.iter().zip(&l.args).enumerate();
        for (param, (m, &buffer)) in args() {
            let fits = |b: &Buffer| b.dtype == m.dtype && b.len == m.len;
            if !p.buffers.get(buffer).is_some_and(fits) {
                return Err(ProgramError::Argument { launch, param });
            }
            if !m.writable && !written[buffer] {
                return Err(ProgramError::ReadBeforeWrite { launch, buffer });
            }
        }
        let changes = |&&b: &&usize| match p.buffers[b].slot {
            Slot::Input(i) => !p.fixed.contains(&i),
            Slot::Output(_) => true,
            Slot::Temp { .. } => false,
        };
        if launch < p.prepared
            && let Some(&buffer) = l.args.iter().find(changes)
        {
            return Err(ProgramError::Prepared { launch, buffer });
        }
        for (_, (_, &buffer)) in args().filter(|(_, (m, _))| m.writable) {
            if matches!(p.buffers[buffer].slot, Slot::Input(_)) {
                return Err(ProgramError::WritesInput { launch, buffer });
            }
            if std::mem::replace(&mut written[buffer], true) {
                return Err(ProgramError::WrittenTwice { buffer });
            }
        }
    }
    if let Some(buffer) = (0..written.len()).find(|&b| !written[b] && p.buffers[b].len > 0) {
        return Err(ProgramError::NeverWritten { buffer });
    }
    verify_memory(p)
}

/// Spielt zwei Laeufe durch und merkt sich, wem jedes Stueck des Blocks zuletzt gehoerte. Jeder Leser
/// muss seinen Puffer noch ganz vorfinden, und kein Start schreibt in etwas, das er liest.
fn verify_memory(p: &Program) -> Result<(), ProgramError> {
    let range = |b: usize| match p.buffers[b].slot {
        Slot::Temp { offset } => Some(offset..offset + p.buffers[b].bytes()),
        Slot::Input(_) | Slot::Output(_) => None,
    };
    let overlap = |a: usize, b: usize| match (range(a), range(b)) {
        (Some(x), Some(y)) => x.start < y.end && y.start < x.end,
        _ => false,
    };
    let kept: Vec<usize> = (0..p.buffers.len())
        .filter(|&b| p.buffers[b].fill.is_some())
        .collect();
    for &a in &kept {
        let ok = p.buffers[a].fill.map(Scalar::dtype) == Some(p.buffers[a].dtype);
        if !ok || range(a).is_none() {
            return Err(ProgramError::Fill { buffer: a });
        }
        if let Some(b) = (0..p.buffers.len()).find(|&b| b != a && overlap(a, b)) {
            return Err(ProgramError::Overlap { a, b });
        }
    }
    let mut intact = vec![true; p.buffers.len()];
    for l in p.launches.iter().chain(p.launches.iter().skip(p.prepared)) {
        let params = || p.kernels[l.kernel].mems.iter().zip(&l.args);
        let written = || params().filter(|(m, _)| m.writable).map(|(_, &b)| b);
        for (_, &a) in params().filter(|(m, _)| !m.writable) {
            if !intact[a] {
                let b = (0..p.buffers.len()).find(|&b| b != a && overlap(a, b));
                return Err(ProgramError::Overlap {
                    a,
                    b: b.unwrap_or(a),
                });
            }
            if let Some(b) = written().find(|&b| overlap(a, b)) {
                return Err(ProgramError::Overlap { a, b });
            }
        }
        for b in written() {
            for (a, ok) in intact.iter_mut().enumerate() {
                *ok = a == b || *ok && !overlap(a, b);
            }
        }
    }
    Ok(())
}
