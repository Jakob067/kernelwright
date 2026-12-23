use crate::{Backend, Call, RuntimeError};
use kw_ir::loops::{Grid, Program, Slot};
use std::sync::Arc;

/// Kompiliertes Programm. Besitzt seine Zwischenpuffer, sie leben ueber alle Ausfuehrungen.
pub struct Executable<B: Backend> {
    program: Program,
    pipelines: Vec<(Arc<B::Pipeline>, Grid)>,
    /// Je Puffer des Programms; `None` bei Ein- und Ausgaben, die der Aufrufer stellt.
    temps: Vec<Option<B::Buffer>>,
}

impl<B: Backend> Executable<B> {
    /// Vorbedingung: `verify_program` nimmt `program` an. Davon haengt die Speichersicherheit auf
    /// der GPU ab: die Kernel pruefen keine Grenzen.
    pub fn new(backend: &B, program: Program) -> Result<Self, RuntimeError> {
        let pipelines = backend.compile(&program.kernels)?;
        let grids = program.kernels.iter().map(|k| k.grid());
        let pipelines = pipelines.into_iter().zip(grids).collect();
        let temps = program.buffers.iter().map(|b| match b.slot {
            Slot::Temp => backend
                .alloc(b.len as usize * b.dtype.size_bytes())
                .map(Some),
            Slot::Input(_) | Slot::Output(_) => Ok(None),
        });
        Ok(Self {
            temps: temps.collect::<Result<_, _>>()?,
            program,
            pipelines,
        })
    }

    pub fn program(&self) -> &Program {
        &self.program
    }

    /// Bindet Puffer an die Starts des Programms, in Ausfuehrungsreihenfolge.
    pub fn calls<'a>(
        &'a self,
        inputs: &'a [B::Buffer],
        outputs: &'a [B::Buffer],
    ) -> Result<Vec<Call<'a, B>>, RuntimeError> {
        for (expected, got) in [
            (self.program.inputs.len(), inputs.len()),
            (self.program.outputs.len(), outputs.len()),
        ] {
            if expected != got {
                return Err(RuntimeError::Arguments { expected, got });
            }
        }
        let bound = |buffer: usize| {
            let b = &self.program.buffers[buffer];
            let to = match (b.slot, &self.temps[buffer]) {
                (Slot::Input(i), _) => &inputs[i],
                (Slot::Output(i), _) => &outputs[i],
                (Slot::Temp, Some(t)) => t,
                (Slot::Temp, None) => return Err(RuntimeError::OutOfMemory { bytes: 0 }),
            };
            let (needs, has) = (b.len as usize * b.dtype.size_bytes(), B::size(to));
            if has < needs {
                return Err(RuntimeError::BufferTooSmall { buffer, needs, has });
            }
            Ok(to)
        };
        let launches = self.program.launches.iter();
        launches
            .map(|l| {
                let (pipeline, grid) = &self.pipelines[l.kernel];
                Ok(Call {
                    pipeline: pipeline.as_ref(),
                    grid: *grid,
                    buffers: l.args.iter().map(|&b| bound(b)).collect::<Result<_, _>>()?,
                })
            })
            .collect()
    }
}
