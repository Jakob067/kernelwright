//! Ausfuehrung auf MPS-Tensoren. Die Kernel laufen im Befehlspuffer von PyTorch: ohne Kopien und in
//! Programmreihenfolge mit dessen eigenen Operationen.

use crate::graph::Graph;
use kw_ir::Ty;
use kw_passes::{Options, Problem, lower_planned};
use kw_runtime::{Backend, Call, Metal, RuntimeError};
use kw_search::{Db, replay};
use objc2::{msg_send, runtime::AnyObject};
use pyo3::exceptions::{PyRuntimeError, PyTypeError};
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::PyTuple;
use pyo3::{IntoPyObjectExt, intern};
use std::ffi::{CStr, CString, c_void};
use std::path::PathBuf;
use std::ptr::NonNull;

type Buffer = <Metal as Backend>::Buffer;
type Getter = unsafe extern "C-unwind" fn() -> *mut c_void;

/// Die GPU und die oeffentlichen C++-Funktionen aus torch/mps.h.
struct Gpu {
    metal: Metal,
    get_dispatch_queue: Getter,
    get_command_buffer: Getter,
    commit: unsafe extern "C-unwind" fn(),
}

/// Eine GPU-Verbindung und ein Kompilier-Cache fuer den ganzen Prozess.
static GPU: PyOnceLock<Gpu> = PyOnceLock::new();

fn error(e: impl std::fmt::Display) -> PyErr {
    PyRuntimeError::new_err(e.to_string())
}

impl Gpu {
    fn get(py: Python<'_>) -> PyResult<&Self> {
        GPU.get_or_try_init(py, || {
            let torch = py.import("torch")?;
            let version: String = torch.getattr("__version__")?.str()?.extract()?;
            if !version.starts_with("2.16.") {
                let text =
                    format!("torch {version}: die MPS-Schnittstelle ist nur fuer 2.16 geprueft");
                return Err(error(text));
            }
            let path = torch.getattr("__path__")?.get_item(0)?;
            let path = format!("{}/lib/libtorch_cpu.dylib", path.extract::<String>()?);
            let c_path = CString::new(path.as_str())?;
            // SAFETY: gueltiger C-String. NOLOAD fuehrt keinen neuen Code aus, sondern findet nur die
            // Bibliothek, die `import torch` geladen hat.
            let lib = unsafe { libc::dlopen(c_path.as_ptr(), libc::RTLD_NOW | libc::RTLD_NOLOAD) };
            let lib = NonNull::new(lib).ok_or_else(|| error(format!("{path} nicht geladen")))?;
            let find = |name: &CStr| {
                // SAFETY: `lib` ist ein gueltiges Handle, `name` ein gueltiger C-String.
                let f = NonNull::new(unsafe { libc::dlsym(lib.as_ptr(), name.as_ptr()) });
                f.ok_or_else(|| error(format!("{name:?} fehlt in {path}")))
            };
            let queue = find(c"_ZN5torch3mps18get_dispatch_queueEv")?;
            let commands = find(c"_ZN5torch3mps18get_command_bufferEv")?;
            let commit = find(c"_ZN5torch3mps6commitEv")?;
            // SAFETY: torch/mps.h deklariert `DispatchQueue_t get_dispatch_queue()`,
            // `MTLCommandBuffer_t get_command_buffer()` und `void commit()`; beide Typen sind Zeiger.
            // Itanium-ABI: eine Funktion ohne Parameter mit Zeiger als Ergebnis ruft sich wie in C.
            unsafe {
                Ok(Self {
                    metal: Metal::new().map_err(error)?,
                    get_dispatch_queue: std::mem::transmute::<NonNull<c_void>, Getter>(queue),
                    get_command_buffer: std::mem::transmute::<NonNull<c_void>, Getter>(commands),
                    commit: std::mem::transmute::<NonNull<c_void>, unsafe extern "C-unwind" fn()>(
                        commit,
                    ),
                })
            }
        })
    }
}

unsafe extern "C" {
    // dispatch/queue.h
    fn dispatch_sync_f(queue: *mut c_void, context: *mut c_void, work: extern "C" fn(*mut c_void));
}

/// Nach so vielen Kernelstarts geht der Befehlspuffer zum ersten Mal ab. Die GPU faengt dann an, waehrend
/// die CPU den Rest einreiht; jedes weitere Abschicken kostet mehr, als es bringt (D57).
const HEAD_START: usize = 24;

/// Aufrufe, die PyTorch als Naechstes ausfuehren soll.
struct Job<'a> {
    gpu: &'a Gpu,
    calls: Vec<Call<'a, Metal>>,
    done: Result<(), RuntimeError>,
}

// SAFETY: Nicht `Send` sind nur die `MTLBuffer`. `Job` bindet sie, ohne ihren Inhalt zu lesen, und
// bleibt auf einem Thread: `Python::detach` ruft sofort auf, `dispatch_sync_f` wartet.
unsafe impl Send for Job<'_> {}

impl Job<'_> {
    /// Schreibt die Aufrufe in Befehlspuffer von PyTorch und schickt sie ab.
    fn submit(mut self) -> Result<(), RuntimeError> {
        extern "C" fn work(job: *mut c_void) {
            // SAFETY: `submit` uebergibt seinen `Job` und wartet; solange benutzt ihn nur `work`.
            let job = unsafe { &mut *job.cast::<Job<'_>>() };
            let first = job.calls.len().min(HEAD_START);
            let (head, rest) = job.calls.split_at(first);
            let parts = [head, rest].into_iter().filter(|part| !part.is_empty());
            // SAFETY: Laeuft auf der Queue von PyTorch, wie beide Funktionen es verlangen.
            // `get_command_buffer` beendet den offenen Encoder und liefert den offenen
            // Befehlspuffer (in 2.16.0 am Maschinencode geprueft), den nur Code auf dieser Queue
            // benutzt: einen `MPSCommandBuffer`, dessen `rootCommandBuffer` der eigentliche
            // `MTLCommandBuffer` ist. Er haelt seine Puffer; Ein- und Ausgaben verwaltet PyTorch wie
            // bei eigenen Operationen, die Zwischenpuffer benutzt nur diese Queue.
            let submit = |part: &[Call<'_, Metal>]| unsafe {
                let commands = (job.gpu.get_command_buffer)().cast::<AnyObject>();
                let root: *mut AnyObject = msg_send![commands, rootCommandBuffer];
                NonNull::new(root.cast())
                    .ok_or(RuntimeError::ForeignObject)
                    .and_then(|c| job.gpu.metal.encode(c, part))
                    .map(|()| (job.gpu.commit)())
            };
            job.done = parts.into_iter().try_for_each(submit);
        }
        // SAFETY: Die Queue lebt so lange wie der Prozess. `dispatch_sync_f` kehrt erst nach `work`
        // zurueck, der Zeiger auf `self` bleibt also gueltig.
        unsafe {
            let queue = (self.gpu.get_dispatch_queue)();
            dispatch_sync_f(queue, std::ptr::from_mut(&mut self).cast(), work);
        }
        self.done
    }
}

/// Was die Kernel ueber einen Tensor annehmen.
struct Signature {
    dtype: Py<PyAny>,
    shape: Py<PyTuple>,
    item: usize,
    ty: Ty,
}

impl Signature {
    fn new(py: Python<'_>, ty: &Ty) -> PyResult<Self> {
        use kw_ir::DType::*;
        let name = match ty.dtype {
            Bool => "bool",
            I32 => "int32",
            I64 => "int64",
            F16 => "float16",
            BF16 => "bfloat16",
            F32 => "float32",
        };
        Ok(Self {
            dtype: py.import("torch")?.getattr(name)?.unbind(),
            shape: PyTuple::new(py, ty.shape.dims())?.unbind(),
            item: ty.dtype.size_bytes(),
            ty: ty.clone(),
        })
    }

    /// Puffer des Tensors, ohne Kopie.
    fn buffer(&self, t: &Bound<'_, PyAny>, gpu: &Gpu) -> PyResult<Buffer> {
        let py = t.py();
        let matches = t.getattr(intern!(py, "is_mps"))?.is_truthy()?
            && t.getattr(intern!(py, "dtype"))?.is(&self.dtype)
            && t.getattr(intern!(py, "shape"))?.eq(&self.shape)?
            && t.call_method0(intern!(py, "is_contiguous"))?.is_truthy()?
            && !t.call_method0(intern!(py, "is_neg"))?.is_truthy()?;
        if !matches {
            let got = format!(
                "{}{} auf {}, Schritte {}",
                t.getattr("dtype")?,
                t.getattr("shape")?,
                t.getattr("device")?,
                t.call_method0("stride")?
            );
            let want = &self.ty;
            return Err(PyTypeError::new_err(format!(
                "erwartet {want} zusammenhaengend auf mps, bekommen {got}"
            )));
        }
        let storage = t.call_method0(intern!(py, "untyped_storage"))?;
        let raw: usize = storage.call_method0(intern!(py, "data_ptr"))?.extract()?;
        let offset: usize = t.call_method0(intern!(py, "storage_offset"))?.extract()?;
        let buffer = match NonNull::new(raw as *mut c_void) {
            // SAFETY: Der Datenzeiger eines MPS-Speichers ist sein `MTLBuffer`
            // (`getMTLBufferStorage` in ATen/native/mps/OperationUtils.h). Er lebt mindestens so
            // lange wie der hier geliehene Tensor, danach haelt ihn der Rueckgabewert.
            Some(raw) => unsafe { gpu.metal.wrap(raw, offset * self.item) },
            // Leere Tensoren haben keinen Speicher.
            None => gpu.metal.alloc(0),
        };
        buffer.map_err(error)
    }
}

/// Kompiliertes Programm fuer feste Formen und Datentypen.
#[pyclass(frozen)]
pub struct Executable {
    program: kw_runtime::Executable<Metal>,
    inputs: Vec<Signature>,
    outputs: Vec<Signature>,
    /// Kernelstarts je Ausfuehrung ohne gefundenen Plan.
    #[pyo3(get)]
    unplanned: usize,
}

// SAFETY: Nicht `Send` und `Sync` sind nur die `MTLBuffer` der Zwischenergebnisse. `Executable`
// reicht sie ausschliesslich an die serielle Queue von PyTorch weiter; die CPU liest sie nie.
unsafe impl Send for Executable {}
// SAFETY: wie oben.
unsafe impl Sync for Executable {}

#[pymethods]
impl Executable {
    /// `plans`: Messdatenbank von `kw search`. Ein Kernel, den sie nicht kennt, folgt dem festen
    /// Regelwerk und zaehlt in `unplanned`. Von einem anderen Geraet stammende Plaene rechnen
    /// richtig, sind dort aber nicht unbedingt schnell.
    #[new]
    #[pyo3(signature = (graph, *, fixed = Vec::new(), skip = Vec::new(), plans = None))]
    fn new(
        py: Python<'_>,
        graph: &Graph,
        fixed: Vec<usize>,
        skip: Vec<String>,
        plans: Option<PathBuf>,
    ) -> PyResult<Self> {
        let gpu = Gpu::get(py)?;
        let graph = &graph.0;
        let outputs = graph.outputs().iter().map(|&o| graph.ty(o));
        let inputs = graph.input_types().into_iter();
        let options = Options::without(skip.iter().map(String::as_str))
            .map_err(|p| PyTypeError::new_err(format!("Pass '{p}' unbekannt")))?;
        let db = plans.as_ref().map(|path| {
            let text = std::fs::read_to_string(path)?;
            Db::parse(&text).map_err(|e| error(format!("{}: {e}", path.display())))
        });
        let db = db.transpose()?.unwrap_or_default();
        let mut planner = |p: &Problem| match db.get(p) {
            Some(r) => replay(&r.best),
            None => options.schedule(),
        };
        let planned = lower_planned(graph, &fixed, options, &mut planner);
        let (program, problems) = planned.map_err(error)?;
        let every_run = problems.iter().skip(program.prepared);
        let unplanned = every_run.filter(|p| db.get(p).is_none()).count();
        Ok(Self {
            program: kw_runtime::Executable::new(&gpu.metal, program).map_err(error)?,
            inputs: inputs
                .map(|t| Signature::new(py, t))
                .collect::<PyResult<_>>()?,
            outputs: outputs
                .map(|t| Signature::new(py, t))
                .collect::<PyResult<_>>()?,
            unplanned,
        })
    }

    /// Reiht das Programm bei PyTorch ein, ohne auf die GPU zu warten. Prueft jeden Tensor gegen
    /// Datentyp und Form des Graphen; `outputs` werden ueberschrieben. `prepare`: siehe
    /// `kw_runtime::Executable::calls`.
    #[pyo3(signature = (inputs, outputs, prepare = true))]
    fn run(
        &self,
        py: Python<'_>,
        inputs: Vec<Bound<'_, PyAny>>,
        outputs: Vec<Bound<'_, PyAny>>,
        prepare: bool,
    ) -> PyResult<()> {
        let gpu = Gpu::get(py)?;
        let bind = |what: &str, tensors: &[Bound<'_, PyAny>], want: &[Signature]| {
            if tensors.len() != want.len() {
                let (got, want) = (tensors.len(), want.len());
                return Err(PyTypeError::new_err(format!("{got} statt {want} {what}n")));
            }
            let pairs = tensors.iter().zip(want).enumerate();
            let buffer = |(i, (t, s)): (usize, (&Bound<'_, PyAny>, &Signature))| {
                s.buffer(t, gpu).map_err(|e| {
                    let text = format!("{what} {i}: {}", e.value(py));
                    PyErr::from_type(e.get_type(py), text)
                })
            };
            pairs.map(buffer).collect::<PyResult<Vec<Buffer>>>()
        };
        let inputs = bind("Eingabe", &inputs, &self.inputs)?;
        let outputs = bind("Ausgabe", &outputs, &self.outputs)?;
        let calls = self
            .program
            .calls(&inputs, &outputs, prepare)
            .map_err(error)?;
        if calls.is_empty() {
            return Ok(());
        }
        let done = Ok(());
        let job = Job { gpu, calls, done };
        py.detach(move || job.submit()).map_err(error)
    }

    /// Zahl der Kernelstarts je Ausfuehrung, ohne die vorbereitenden.
    #[getter]
    fn launches(&self) -> usize {
        self.program.program().launches.len() - self.prepared()
    }

    /// Zahl der vorbereitenden Kernelstarts.
    #[getter]
    fn prepared(&self) -> usize {
        self.program.program().prepared
    }

    /// Groesse des Speichers fuer Zwischenergebnisse in Byte.
    #[getter]
    fn temp_bytes(&self) -> u64 {
        self.program.program().temp_bytes()
    }

    /// (Datentyp, Form) je Ausgabe, passend fuer `torch.empty`.
    #[getter]
    fn outputs(&self, py: Python<'_>) -> PyResult<Vec<Py<PyAny>>> {
        let pair = |s: &Signature| (&s.dtype, &s.shape).into_py_any(py);
        self.outputs.iter().map(pair).collect()
    }
}

/// (Cache-Treffer, kompilierte Kernel, GPU-Bytes dieses Prozesses einschliesslich PyTorch).
#[pyfunction]
pub fn stats(py: Python<'_>) -> PyResult<(u64, u64, usize)> {
    let metal = &Gpu::get(py)?.metal;
    let (hits, compiled) = metal.cache_stats();
    Ok((hits, compiled, metal.allocated()))
}
