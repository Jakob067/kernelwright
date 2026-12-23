use crate::case::Case;
use crate::oracle::Oracle;
use kw_interp::{Platform, Tensor, run_program};
use kw_ir::Ty;
use kw_ir::loops::parse_kernel;
use kw_passes::{Options, lower};
use kw_runtime::{Backend, Executable};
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

fn rejected(e: impl fmt::Display) -> RunError {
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
            Self::Metal(o) => gpu(*o)?,
        })
    }
}

struct Loops(Options);

impl Subject for Loops {
    /// Der Schleifen-Interpreter rundet wie der Graph-Interpreter; von den vorhandenen Schranken
    /// sind die fuer torch die engsten.
    fn platform(&self) -> Platform {
        Platform::TorchCpu
    }

    fn run(&mut self, case: &Case) -> Result<Vec<Tensor>, RunError> {
        let p = lower(&case.graph, self.0).map_err(rejected)?;
        for k in &p.kernels {
            if parse_kernel(&k.to_string()).as_ref() != Ok(k) {
                return Err(rejected(format!("Round-Trip verletzt:\n{k}")));
            }
        }
        run_program(&p, &case.inputs).map_err(rejected)
    }
}

#[cfg(target_os = "macos")]
fn gpu(options: Options) -> Result<Box<dyn Subject>, RunError> {
    let device = kw_runtime::Metal::new().map_err(|e| RunError::Broken(e.to_string()))?;
    Ok(Box::new(Gpu { device, options }))
}

#[cfg(not(target_os = "macos"))]
fn gpu(_: Options) -> Result<Box<dyn Subject>, RunError> {
    Err(RunError::Broken("Metal gibt es nur auf macOS".into()))
}

#[cfg(target_os = "macos")]
struct Gpu<B: Backend> {
    device: B,
    options: Options,
}

#[cfg(target_os = "macos")]
impl<B: Backend> Subject for Gpu<B> {
    fn platform(&self) -> Platform {
        Platform::Metal
    }

    fn run(&mut self, case: &Case) -> Result<Vec<Tensor>, RunError> {
        let p = lower(&case.graph, self.options).map_err(rejected)?;
        let types = p.outputs.clone();
        let e = Executable::new(&self.device, p).map_err(rejected)?;
        let bytes = |t: &Ty| t.shape.numel() as usize * t.dtype.size_bytes();
        let mut inputs = Vec::new();
        for t in &case.inputs {
            let mut b = self.device.alloc(bytes(t.ty())).map_err(rejected)?;
            self.device
                .upload(&mut b, &t.to_bytes())
                .map_err(rejected)?;
            inputs.push(b);
        }
        let outputs = types.iter().map(|t| self.device.alloc(bytes(t)));
        let outputs: Vec<_> = outputs.collect::<Result<_, _>>().map_err(rejected)?;
        let calls = e.calls(&inputs, &outputs).map_err(rejected)?;
        self.device.run(&calls).map_err(rejected)?;
        let read = |(t, b): (&Ty, &B::Buffer)| {
            Tensor::from_bytes(t.clone(), &self.device.download(b)).map_err(rejected)
        };
        types.iter().zip(&outputs).map(read).collect()
    }
}
