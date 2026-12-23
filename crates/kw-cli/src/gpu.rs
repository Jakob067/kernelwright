use crate::case::Case;
use crate::subject::{Lowering, RunError, Subject, rejected};
use kw_interp::{Platform, Tensor};
use kw_ir::Ty;
use kw_ir::loops::Program;
use kw_runtime::{Backend, Executable, Metal};

/// Rechnet jeden Fall mit frisch abgesenkten Kerneln auf der GPU.
pub struct Gpu<B: Backend> {
    device: B,
    lowering: Lowering,
}

impl Gpu<Metal> {
    pub fn metal(lowering: Lowering) -> Result<Self, RunError> {
        let device = Metal::new().map_err(|e| RunError::Broken(e.to_string()))?;
        Ok(Self { device, lowering })
    }
}

impl<B: Backend> Subject for Gpu<B> {
    fn platform(&self) -> Platform {
        Platform::Metal
    }

    fn run(&mut self, case: &Case) -> Result<Vec<Tensor>, RunError> {
        execute(
            &self.device,
            self.lowering.program(&case.graph)?,
            &case.inputs,
        )
    }
}

/// Rechnet `p` auf diesen Eingaben.
pub fn execute<B: Backend>(
    device: &B,
    p: Program,
    inputs: &[Tensor],
) -> Result<Vec<Tensor>, RunError> {
    let types = p.outputs.clone();
    let e = Executable::new(device, p).map_err(rejected)?;
    let bytes = |t: &Ty| t.shape.numel() as usize * t.dtype.size_bytes();
    let mut buffers = Vec::new();
    for t in inputs {
        let mut b = device.alloc(bytes(t.ty())).map_err(rejected)?;
        device.upload(&mut b, &t.to_bytes()).map_err(rejected)?;
        buffers.push(b);
    }
    let outputs = types.iter().map(|t| device.alloc(bytes(t)));
    let outputs: Vec<_> = outputs.collect::<Result<_, _>>().map_err(rejected)?;
    // Der zweite Lauf benutzt, was der erste vorbereitet hat.
    let again = e.program().prepared > 0;
    for prepare in [Some(true), again.then_some(false)].into_iter().flatten() {
        let calls = e.calls(&buffers, &outputs, prepare).map_err(rejected)?;
        device.run(&calls).map_err(rejected)?;
    }
    let read = |(t, b): (&Ty, &B::Buffer)| {
        Tensor::from_bytes(t.clone(), &device.download(b)).map_err(rejected)
    };
    types.iter().zip(&outputs).map(read).collect()
}
