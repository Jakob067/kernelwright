use crate::{Backend, Call, RuntimeError};
use kw_codegen::{PRELUDE, msl};
use kw_ir::loops::{Grid, Kernel};
use objc2::rc::{Retained, autoreleasepool};
use objc2::runtime::ProtocolObject;
use objc2_foundation::{NSError, NSString};
use objc2_metal::{
    MTLBuffer, MTLCommandBuffer, MTLCommandBufferStatus, MTLCommandEncoder, MTLCommandQueue,
    MTLCompileOptions, MTLComputeCommandEncoder, MTLComputePipelineState,
    MTLCreateSystemDefaultDevice, MTLDevice, MTLLanguageVersion, MTLLibrary,
    MTLMathFloatingPointFunctions, MTLMathMode, MTLResourceOptions, MTLSize,
};
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

// MTLCreateSystemDefaultDevice braucht CoreGraphics im Prozess (Doku von objc2-metal).
#[link(name = "CoreGraphics", kind = "framework")]
unsafe extern "C" {}

type Obj<T> = Retained<ProtocolObject<T>>;

/// Darueber fliegen Kernel aus dem Cache, die kein `Executable` mehr benutzt. Ohne Grenze meldet der
/// Treiber nach einigen zehntausend Kerneln "exceeded compiled variants footprint limit".
const CACHE_LIMIT: usize = 1024;

/// Standard-GPU mit eigener Befehlswarteschlange und Kompilier-Cache.
pub struct Metal {
    device: Obj<dyn MTLDevice>,
    queue: Obj<dyn MTLCommandQueue>,
    /// Schluessel ist der Kernel selbst; gleicher Kernel heisst gleicher Quelltext.
    cache: Mutex<HashMap<Kernel, Arc<Pipeline>>>,
    hits: AtomicU64,
    misses: AtomicU64,
}

pub struct Pipeline(Obj<dyn MTLComputePipelineState>);

/// Gemeinsam von CPU und GPU benutzter Speicher. Nicht `Sync`: Lesen und Schreiben durch die CPU
/// waere sonst neben einem laufenden `run` eines anderen Threads moeglich.
pub struct Buffer {
    raw: Obj<dyn MTLBuffer>,
    bytes: usize,
}

fn text(e: &NSError) -> String {
    e.localizedDescription().to_string()
}

impl Metal {
    pub fn new() -> Result<Self, RuntimeError> {
        let device = MTLCreateSystemDefaultDevice().ok_or(RuntimeError::NoDevice)?;
        let queue = device.newCommandQueue().ok_or(RuntimeError::NoDevice)?;
        Ok(Self {
            device,
            queue,
            cache: Mutex::default(),
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
        })
    }

    pub fn name(&self) -> String {
        self.device.name().to_string()
    }

    /// Von diesem Prozess auf der GPU belegte Bytes.
    pub fn allocated(&self) -> usize {
        self.device.currentAllocatedSize()
    }

    /// (Treffer, kompilierte Kernel) des Kompilier-Caches.
    pub fn cache_stats(&self) -> (u64, u64) {
        let read = |c: &AtomicU64| c.load(Ordering::Relaxed);
        (read(&self.hits), read(&self.misses))
    }

    fn build(&self, kernels: &[&Kernel]) -> Result<Vec<Arc<Pipeline>>, RuntimeError> {
        let name = |i: usize| format!("kernel_{i}");
        let mut source = PRELUDE.to_owned();
        for (i, k) in kernels.iter().enumerate() {
            source.push('\n');
            source += &msl(k, &name(i))?;
        }
        let failed = |message: String| RuntimeError::Compile {
            message,
            source: source.clone(),
        };
        let options = MTLCompileOptions::new();
        options.setLanguageVersion(MTLLanguageVersion::Version4_0);
        options.setMathMode(MTLMathMode::Safe);
        options.setMathFloatingPointFunctions(MTLMathFloatingPointFunctions::Precise);
        let library = self
            .device
            .newLibraryWithSource_options_error(&NSString::from_str(&source), Some(&options))
            .map_err(|e| failed(text(&e)))?;
        let pipeline = |i: usize| {
            let function = library
                .newFunctionWithName(&NSString::from_str(&name(i)))
                .ok_or_else(|| failed(format!("{} fehlt in der Bibliothek", name(i))))?;
            self.device
                .newComputePipelineStateWithFunction_error(&function)
                .map(|p| Arc::new(Pipeline(p)))
                .map_err(|e| failed(text(&e)))
        };
        (0..kernels.len()).map(pipeline).collect()
    }
}

/// Haengt die Aufrufe an einen offenen Encoder an. Encoder dieser Art fuehren Starts nacheinander
/// aus, jeder sieht die Schreibzugriffe der vorherigen.
fn encode(encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>, calls: &[Call<Metal>]) {
    let size = |n: [u64; 3]| MTLSize {
        width: n[0] as usize,
        height: n[1] as usize,
        depth: n[2] as usize,
    };
    for c in calls {
        encoder.setComputePipelineState(&c.pipeline.0);
        for (i, b) in c.buffers.iter().enumerate() {
            // SAFETY: `Executable::calls` hat Anzahl und Groesse der Puffer gegen den Kernel
            // geprueft, dessen Zugriffe der Verifier in diesen Grenzen bewiesen hat. Der
            // Befehlspuffer haelt eine Referenz auf den Puffer, bis die GPU fertig ist.
            unsafe { encoder.setBuffer_offset_atIndex(Some(&b.raw), 0, i) };
        }
        let Grid { groups, threads } = c.grid;
        encoder.dispatchThreadgroups_threadsPerThreadgroup(size(groups), size(threads));
    }
}

impl Backend for Metal {
    type Pipeline = Pipeline;
    type Buffer = Buffer;

    fn compile(&self, kernels: &[Kernel]) -> Result<Vec<Arc<Pipeline>>, RuntimeError> {
        let lock = || self.cache.lock().unwrap_or_else(PoisonError::into_inner);
        let missing: Vec<&Kernel> = {
            let cache = lock();
            kernels.iter().filter(|k| !cache.contains_key(k)).collect()
        };
        let count = |c: &AtomicU64, n: usize| c.fetch_add(n as u64, Ordering::Relaxed);
        count(&self.hits, kernels.len() - missing.len());
        count(&self.misses, missing.len());
        if !missing.is_empty() {
            let built = autoreleasepool(|_| self.build(&missing))?;
            lock().extend(missing.into_iter().cloned().zip(built));
        }
        let mut cache = lock();
        let found = kernels.iter().filter_map(|k| cache.get(k).cloned());
        let found = found.collect();
        if cache.len() > CACHE_LIMIT {
            cache.retain(|_, p| Arc::strong_count(p) > 1);
        }
        Ok(found)
    }

    fn alloc(&self, bytes: usize) -> Result<Buffer, RuntimeError> {
        // Laenge 0 lehnt Metal ab; leere Tensoren bekommen einen Platzhalter.
        let raw = self
            .device
            .newBufferWithLength_options(bytes.max(1), MTLResourceOptions::StorageModeShared)
            .ok_or(RuntimeError::OutOfMemory { bytes })?;
        Ok(Buffer { raw, bytes })
    }

    fn size(buffer: &Buffer) -> usize {
        buffer.bytes
    }

    fn upload(&self, to: &mut Buffer, data: &[u8]) -> Result<(), RuntimeError> {
        if data.len() > to.bytes {
            return Err(RuntimeError::BufferTooSmall {
                buffer: 0,
                needs: data.len(),
                has: to.bytes,
            });
        }
        // SAFETY: `contents` zeigt bei StorageModeShared auf mindestens `bytes` gueltige Bytes. Die
        // GPU greift nicht gleichzeitig zu, weil `run` wartet und `to` exklusiv geliehen ist.
        unsafe {
            let start = to.raw.contents().cast::<u8>().as_ptr();
            std::ptr::copy_nonoverlapping(data.as_ptr(), start, data.len());
        }
        Ok(())
    }

    fn download(&self, from: &Buffer) -> Vec<u8> {
        let mut out = vec![0; from.bytes];
        // SAFETY: wie in `upload`; `Buffer` ist nicht `Sync`, also laeuft kein `run` daneben.
        unsafe {
            let start = from.raw.contents().cast::<u8>().as_ptr();
            std::ptr::copy_nonoverlapping(start, out.as_mut_ptr(), from.bytes);
        }
        out
    }

    fn run(&self, calls: &[Call<Self>]) -> Result<Duration, RuntimeError> {
        if calls.is_empty() {
            return Ok(Duration::ZERO);
        }
        let failed = |m: &str| RuntimeError::Execution(m.to_owned());
        autoreleasepool(|_| {
            let commands = self
                .queue
                .commandBuffer()
                .ok_or(failed("kein Befehlspuffer"))?;
            let encoder = commands
                .computeCommandEncoder()
                .ok_or(failed("kein Encoder"))?;
            encode(&encoder, calls);
            encoder.endEncoding();
            commands.commit();
            commands.waitUntilCompleted();
            if let Some(e) = commands.error() {
                return Err(RuntimeError::Execution(text(&e)));
            }
            if commands.status() != MTLCommandBufferStatus::Completed {
                return Err(failed("Befehlspuffer nicht abgeschlossen"));
            }
            let seconds = commands.GPUEndTime() - commands.GPUStartTime();
            Ok(Duration::from_secs_f64(seconds.max(0.0)))
        })
    }
}
