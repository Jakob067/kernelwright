//! Geraete, Speicher, Kompilierung, Ausfuehrung, Zeitmessung.

mod executable;
#[cfg(target_os = "macos")]
mod metal;

pub use executable::Executable;
#[cfg(target_os = "macos")]
pub use metal::Metal;

use kw_codegen::CodegenError;
use kw_ir::loops::{Grid, Kernel};
use std::fmt;
use std::sync::Arc;
use std::time::Duration;

/// Was Compiler und Suche von einer GPU brauchen. Ein zweites Backend implementiert genau das.
pub trait Backend {
    type Pipeline;
    type Buffer;

    /// Kompiliert verifizierte Kernel; schon bekannte kommen aus dem Cache.
    fn compile(&self, kernels: &[Kernel]) -> Result<Vec<Arc<Self::Pipeline>>, RuntimeError>;
    /// Neuer Puffer mit undefiniertem Inhalt.
    fn alloc(&self, bytes: usize) -> Result<Self::Buffer, RuntimeError>;
    fn size(buffer: &Self::Buffer) -> usize;
    /// `bytes` ab `offset` in demselben Speicher.
    fn view(
        &self,
        of: &Self::Buffer,
        offset: usize,
        bytes: usize,
    ) -> Result<Self::Buffer, RuntimeError>;
    /// Schreibt `data` an den Anfang des Puffers.
    fn upload(&self, to: &mut Self::Buffer, data: &[u8]) -> Result<(), RuntimeError>;
    fn download(&self, from: &Self::Buffer) -> Vec<u8>;
    /// Fuehrt die Folgen ohne Pause nacheinander aus und wartet auf das Ende. Liefert die GPU-Zeit
    /// je Folge. Folgen, die in denselben Puffer schreiben, ueberlappen sich nicht.
    fn run_each(&self, batches: &[Vec<Call<Self>>]) -> Result<Vec<Duration>, RuntimeError>;

    /// Fuehrt die Aufrufe nacheinander aus und wartet auf das Ende. Liefert die GPU-Zeit.
    fn run(&self, calls: &[Call<Self>]) -> Result<Duration, RuntimeError> {
        Ok(self.run_each(&[calls.to_vec()])?.into_iter().sum())
    }
}

/// Ein Kernelstart. Entsteht nur in `Executable::calls`, das die Puffergroessen prueft.
pub struct Call<'a, B: Backend + ?Sized> {
    pipeline: &'a B::Pipeline,
    buffers: Vec<&'a B::Buffer>,
    grid: Grid,
}

impl<B: Backend + ?Sized> Clone for Call<'_, B> {
    fn clone(&self) -> Self {
        Self {
            pipeline: self.pipeline,
            buffers: self.buffers.clone(),
            grid: self.grid,
        }
    }
}

impl<'a, B: Backend + ?Sized> Call<'a, B> {
    pub fn pipeline(&self) -> &'a B::Pipeline {
        self.pipeline
    }

    pub fn buffers(&self) -> &[&'a B::Buffer] {
        &self.buffers
    }

    pub fn grid(&self) -> Grid {
        self.grid
    }
}

#[derive(Clone, PartialEq, Eq, Debug)]
pub enum RuntimeError {
    NoDevice,
    Codegen(CodegenError),
    /// Der GPU-Compiler lehnt den erzeugten Quelltext ab.
    Compile {
        message: String,
        source: String,
    },
    OutOfMemory {
        bytes: usize,
    },
    /// Zu wenig Platz fuer Puffer `buffer` des Programms bzw. fuer die hochgeladenen Daten.
    BufferTooSmall {
        buffer: usize,
        needs: usize,
        has: usize,
    },
    /// Falsche Zahl von Ein- oder Ausgabepuffern.
    Arguments {
        expected: usize,
        got: usize,
    },
    /// Die GPU hat den Befehlspuffer abgebrochen.
    Execution(String),
    /// Der Kernel rechnet mit `LANES` Spuren je SIMD-Gruppe.
    SimdWidth {
        lanes: usize,
    },
    /// Uebergebener Puffer oder Befehlspuffer gehoert zu einer anderen GPU.
    ForeignObject,
}

impl fmt::Display for RuntimeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoDevice => write!(f, "keine GPU gefunden"),
            Self::Codegen(e) => write!(f, "Codegen: {e}"),
            Self::Compile { message, source } => write!(f, "GPU-Compiler: {message}\n{source}"),
            Self::OutOfMemory { bytes } => write!(f, "{bytes} Byte GPU-Speicher nicht verfuegbar"),
            Self::BufferTooSmall { buffer, needs, has } => {
                write!(f, "Puffer {buffer} hat {has} Byte, noetig sind {needs}")
            }
            Self::Arguments { expected, got } => write!(f, "{got} statt {expected} Puffer"),
            Self::Execution(m) => write!(f, "Ausfuehrung abgebrochen: {m}"),
            Self::SimdWidth { lanes } => write!(f, "SIMD-Gruppen haben hier {lanes} Spuren"),
            Self::ForeignObject => write!(f, "Objekt gehoert zu einer anderen GPU"),
        }
    }
}

impl std::error::Error for RuntimeError {}

impl From<CodegenError> for RuntimeError {
    fn from(e: CodegenError) -> Self {
        Self::Codegen(e)
    }
}
