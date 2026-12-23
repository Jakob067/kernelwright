use crate::{Backend, Call, RuntimeError};
use kw_ir::loops::{Grid, Program, Slot};
use std::sync::Arc;

/// Kompiliertes Programm. Besitzt seine Zwischenpuffer, sie leben ueber alle Ausfuehrungen.
pub struct Executable<B: Backend> {
    program: Program,
    pipelines: Vec<(Arc<B::Pipeline>, Grid)>,
    /// Je Puffer des Programms ein Ausschnitt desselben Blocks; `None` bei Ein- und Ausgaben, die
    /// der Aufrufer stellt.
    temps: Vec<Option<B::Buffer>>,
}

impl<B: Backend> Executable<B> {
    /// Vorbedingung: `verify_program` nimmt `program` an. Davon haengt die Speichersicherheit auf
    /// der GPU ab: die Kernel pruefen keine Grenzen.
    pub fn new(backend: &B, program: Program) -> Result<Self, RuntimeError> {
        let pipelines = backend.compile(&program.kernels)?;
        let grids = program.kernels.iter().map(|k| k.grid());
        let pipelines = pipelines.into_iter().zip(grids).collect();
        let block = backend.alloc(program.temp_bytes() as usize)?;
        let temps = program.buffers.iter().map(|b| {
            let Slot::Temp { offset } = b.slot else {
                return Ok::<_, RuntimeError>(None);
            };
            let mut view = backend.view(&block, offset as usize, b.bytes() as usize)?;
            if let Some(fill) = b.fill {
                let mut one = Vec::new();
                fill.write_le(&mut one);
                backend.upload(&mut view, &one.repeat(b.len as usize))?;
            }
            Ok(Some(view))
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

    /// Bindet Puffer an die Starts des Programms, in Ausfuehrungsreihenfolge. `prepare`: mit den
    /// vorbereitenden; noetig beim ersten Lauf und immer, wenn sich feste Eingaben geaendert haben.
    pub fn calls<'a>(
        &'a self,
        inputs: &'a [B::Buffer],
        outputs: &'a [B::Buffer],
        prepare: bool,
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
                (Slot::Temp { .. }, Some(t)) => t,
                (Slot::Temp { .. }, None) => return Err(RuntimeError::OutOfMemory { bytes: 0 }),
            };
            let (needs, has) = (b.len as usize * b.dtype.size_bytes(), B::size(to));
            if has < needs {
                return Err(RuntimeError::BufferTooSmall { buffer, needs, has });
            }
            Ok(to)
        };
        let skipped = if prepare { 0 } else { self.program.prepared };
        let launches = self.program.launches.iter().skip(skipped);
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
