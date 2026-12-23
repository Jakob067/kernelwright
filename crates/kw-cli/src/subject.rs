use crate::case::Case;
use crate::oracle::Oracle;
use kw_interp::{Platform, Tensor, run_program};
use kw_ir::Graph;
use kw_ir::loops::parse_kernel;
use kw_passes::{Options, lower_fixed};
use std::fmt;
use std::path::PathBuf;

/// Gegenseite des Interpreters.
pub trait Subject {
    /// Legt die Schranken fest, gegen die geprueft wird.
    fn platform(&self) -> Platform;
    fn run(&mut self, case: &Case) -> Result<Vec<Tensor>, RunError>;
}

#[derive(Clone, PartialEq, Eq, Debug)]
pub enum RunError {
    /// Die Gegenseite selbst ist defekt; der Lauf muss abbrechen.
    Broken(String),
    /// Sie lehnt diesen Graphen ab; zaehlt als Fehlschlag des Graphen.
    Rejected(String),
}

impl fmt::Display for RunError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Broken(m) => write!(f, "defekt: {m}"),
            Self::Rejected(m) => write!(f, "abgelehnt: {m}"),
        }
    }
}

impl std::error::Error for RunError {}

pub(crate) fn rejected(e: impl fmt::Display) -> RunError {
    RunError::Rejected(e.to_string())
}

#[derive(Clone, PartialEq, Debug)]
pub enum Against {
    /// PyTorch auf der CPU, in einem eigenen Prozess.
    Torch { python: PathBuf, script: PathBuf },
    /// Abgesenkte Schleifen-IR, sequenziell interpretiert. Prueft Absenkung und Passes ohne GPU.
    Loops(Options),
    /// Erzeugte Kernel auf der GPU dieses Rechners.
    Metal(Options),
}

impl Against {
    pub fn spawn(&self) -> Result<Box<dyn Subject>, RunError> {
        Ok(match self {
            Self::Torch { python, script } => Box::new(Oracle::spawn(python, script)?),
            Self::Loops(o) => Box::new(Loops(*o)),
            #[cfg(target_os = "macos")]
            Self::Metal(o) => Box::new(crate::gpu::Gpu::metal(*o)?),
            #[cfg(not(target_os = "macos"))]
            Self::Metal(_) => return Err(RunError::Broken("Metal gibt es nur auf macOS".into())),
        })
    }
}

/// Eingaben, die in der Pruefung als fest gelten.
pub fn every_second(g: &Graph) -> Vec<usize> {
    (1..g.input_types().len()).step_by(2).collect()
}

struct Loops(Options);

impl Subject for Loops {
    /// Der Schleifen-Interpreter rundet wie der Graph-Interpreter; von den vorhandenen Schranken
    /// sind die fuer torch die engsten.
    fn platform(&self) -> Platform {
        Platform::TorchCpu
    }

    fn run(&mut self, case: &Case) -> Result<Vec<Tensor>, RunError> {
        let p = lower_fixed(&case.graph, &every_second(&case.graph), self.0).map_err(rejected)?;
        for k in &p.kernels {
            if parse_kernel(&k.to_string()).as_ref() != Ok(k) {
                return Err(rejected(format!("Round-Trip verletzt:\n{k}")));
            }
        }
        run_program(&p, &case.inputs).map_err(rejected)
    }
}

/// Schon gerechnete Ausgaben, etwa die eines torch.compile-Laufs.
pub struct Recorded {
    pub platform: Platform,
    pub outputs: Vec<Tensor>,
}

impl Subject for Recorded {
    fn platform(&self) -> Platform {
        self.platform
    }

    fn run(&mut self, _: &Case) -> Result<Vec<Tensor>, RunError> {
        Ok(self.outputs.clone())
    }
}
