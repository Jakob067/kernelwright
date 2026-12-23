//! Python-Modul `kernelwright._native`: Graph-IR aufbauen und auf MPS-Tensoren ausfuehren.
//! Die Abbildung von ATen auf die Graph-IR steht in `python/kernelwright/ops.py`.

mod graph;
#[cfg(target_os = "macos")]
mod mps;

#[pyo3::pymodule]
mod _native {
    #[pymodule_export]
    use super::graph::Graph;
    #[cfg(target_os = "macos")]
    #[pymodule_export]
    use super::mps::{Executable, stats};
}
