use crate::case::Case;
use crate::subject::{RunError, Subject, every_second, rejected};
use kw_interp::{Platform, Tensor};
use kw_ir::Ty;
use kw_passes::{Options, lower_fixed};
use kw_runtime::{Backend, Executable, Metal};

/// Rechnet jeden Fall mit frisch abgesenkten Kerneln auf der GPU.
pub struct Gpu<B: Backend> {
    device: B,
    options: Options,
}

impl Gpu<Metal> {
    pub fn metal(options: Options) -> Result<Self, RunError> {
        let device = Metal::new().map_err(|e| RunError::Broken(e.to_string()))?;
        Ok(Self { device, options })
    }
}

impl<B: Backend> Subject for Gpu<B> {
    fn platform(&self) -> Platform {
        Platform::Metal
    }

    fn run(&mut self, case: &Case) -> Result<Vec<Tensor>, RunError> {
        let p =
            lower_fixed(&case.graph, &every_second(&case.graph), self.options).map_err(rejected)?;
        let types = p.outputs.clone();
        let e = Executable::new(&self.device, p).map_err(rejected)?;
        let bytes = |t: &Ty| t.shape.numel() as usize * t.dtype.size_bytes();
        let mut inputs = Vec::new();
        for t in &case.inputs {
            let mut b = self.device.alloc(bytes(t.ty())).map_err(rejected)?;
            let data = t.to_bytes();
            self.device.upload(&mut b, &data).map_err(rejected)?;
            inputs.push(b);
        }
        let outputs = types.iter().map(|t| self.device.alloc(bytes(t)));
        let outputs: Vec<_> = outputs.collect::<Result<_, _>>().map_err(rejected)?;
        // Der zweite Lauf benutzt, was der erste vorbereitet hat.
        let again = e.program().prepared > 0;
        for prepare in [Some(true), again.then_some(false)].into_iter().flatten() {
            let calls = e.calls(&inputs, &outputs, prepare).map_err(rejected)?;
            self.device.run(&calls).map_err(rejected)?;
        }
        let read = |(t, b): (&Ty, &B::Buffer)| {
            Tensor::from_bytes(t.clone(), &self.device.download(b)).map_err(rejected)
        };
        types.iter().zip(&outputs).map(read).collect()
    }
}
