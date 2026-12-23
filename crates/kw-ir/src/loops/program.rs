use super::{Kernel, KernelError, verify_kernel};
use crate::types::{DType, Ty};
use std::fmt;

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Slot {
    Input(usize),
    Output(usize),
    /// Zwischenergebnis, gehoert der Runtime.
    Temp,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Buffer {
    pub dtype: DType,
    /// Elemente
    pub len: i64,
    pub slot: Slot,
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
        for (_, (_, &buffer)) in args().filter(|(_, (m, _))| m.writable) {
            if matches!(p.buffers[buffer].slot, Slot::Input(_)) {
                return Err(ProgramError::WritesInput { launch, buffer });
            }
            if std::mem::replace(&mut written[buffer], true) {
                return Err(ProgramError::WrittenTwice { buffer });
            }
        }
    }
    match (0..written.len()).find(|&b| !written[b] && p.buffers[b].len > 0) {
        Some(buffer) => Err(ProgramError::NeverWritten { buffer }),
        None => Ok(()),
    }
}
