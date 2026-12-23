use crate::{Backend, Call, RuntimeError};
use kw_codegen::{msl, prelude};
use kw_ir::loops::{Grid, Kernel, LANES};
use objc2::rc::{Retained, autoreleasepool};
use objc2::runtime::ProtocolObject;
use objc2_foundation::{NSError, NSString};
use objc2_metal::{
    MTLBuffer, MTLCommandBuffer, MTLCommandBufferStatus, MTLCommandEncoder, MTLCommandQueue,
    MTLCompileOptions, MTLComputeCommandEncoder, MTLComputePipelineState,
    MTLCreateSystemDefaultDevice, MTLDevice, MTLLanguageVersion, MTLLibrary,
    MTLMathFloatingPointFunctions, MTLMathMode, MTLResource, MTLResourceOptions, MTLSize,
};
use std::collections::HashMap;
use std::ffi::c_void;
use std::ptr::NonNull;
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
    /// Beginn innerhalb von `raw`; nur bei fremden Puffern (`Metal::wrap`) ungleich 0.
    offset: usize,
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

    /// Fremder Puffer ab `offset`, ohne Kopie. Er lebt mindestens so lange wie das Ergebnis.
    ///
    /// # Safety
    /// `raw` zeigt auf einen lebenden `MTLBuffer` mit `StorageModeShared`.
    pub unsafe fn wrap(&self, raw: NonNull<c_void>, offset: usize) -> Result<Buffer, RuntimeError> {
        let raw: *mut ProtocolObject<dyn MTLBuffer> = raw.as_ptr().cast();
        // SAFETY: laut Vertrag ein lebendes Objekt dieses Protokolls.
        let raw = unsafe { Retained::retain(raw) }.ok_or(RuntimeError::ForeignObject)?;
        if !self.owns(&raw.device()) {
            return Err(RuntimeError::ForeignObject);
        }
        let (needs, has) = (offset, raw.length());
        let bytes = has.checked_sub(offset);
        let bytes = bytes.ok_or(RuntimeError::BufferTooSmall {
            buffer: 0,
            needs,
            has,
        })?;
        Ok(Buffer { raw, offset, bytes })
    }

    /// Haengt die Aufrufe an einen fremden Befehlspuffer an, schickt ihn aber nicht ab. Die GPU
    /// sieht Schreibzugriffe frueherer Encoder, wenn deren Puffer Hazard-Tracking haben.
    ///
    /// # Safety
    /// - `commands` zeigt auf einen lebenden, nicht abgeschickten `MTLCommandBuffer` ohne offenen
    ///   Encoder, der seine Puffer selbst haelt und den bis zur Rueckkehr niemand sonst benutzt.
    /// - Bis die GPU ihn abgearbeitet hat, greift die CPU nicht auf die Puffer der Aufrufe zu, und
    ///   keine andere Warteschlange benutzt sie.
    pub unsafe fn encode(
        &self,
        commands: NonNull<c_void>,
        calls: &[Call<Self>],
    ) -> Result<(), RuntimeError> {
        let commands: NonNull<ProtocolObject<dyn MTLCommandBuffer>> = commands.cast();
        // SAFETY: laut Vertrag ein lebendes Objekt dieses Protokolls.
        let commands = unsafe { commands.as_ref() };
        autoreleasepool(|_| {
            if !self.owns(&commands.device()) {
                return Err(RuntimeError::ForeignObject);
            }
            let failed = || RuntimeError::Execution("kein Encoder".to_owned());
            let encoder = commands.computeCommandEncoder().ok_or_else(failed)?;
            encode(&encoder, calls);
            encoder.endEncoding();
            Ok(())
        })
    }

    fn owns(&self, device: &ProtocolObject<dyn MTLDevice>) -> bool {
        std::ptr::eq(Retained::as_ptr(&self.device), device)
    }

    fn build(&self, kernels: &[&Kernel]) -> Result<Vec<Arc<Pipeline>>, RuntimeError> {
        let name = |i: usize| format!("kernel_{i}");
        let mut source = prelude(kernels);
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
                .map_err(|e| failed(text(&e)))
                .and_then(|p| match p.threadExecutionWidth() {
                    lanes if kernels[i].uses_simd() && lanes as i64 != LANES => {
                        Err(RuntimeError::SimdWidth { lanes })
                    }
                    _ => Ok(Arc::new(Pipeline(p))),
                })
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
        encoder.setComputePipelineState(&c.pipeline().0);
        for (i, b) in c.buffers().iter().enumerate() {
            // SAFETY: `Executable::calls` hat Anzahl und Groesse der Puffer gegen den Kernel
            // geprueft, dessen Zugriffe der Verifier in diesen Grenzen bewiesen hat. Der
            // Befehlspuffer haelt eine Referenz auf den Puffer, bis die GPU fertig ist.
            unsafe { encoder.setBuffer_offset_atIndex(Some(&b.raw), b.offset, i) };
        }
        let Grid { groups, threads } = c.grid();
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
        let offset = 0;
        Ok(Buffer { raw, offset, bytes })
    }

    fn size(buffer: &Buffer) -> usize {
        buffer.bytes
    }

    fn view(&self, of: &Buffer, offset: usize, bytes: usize) -> Result<Buffer, RuntimeError> {
        let (needs, has) = (offset + bytes, of.bytes);
        if needs > has {
            return Err(RuntimeError::BufferTooSmall {
                buffer: 0,
                needs,
                has,
            });
        }
        Ok(Buffer {
            raw: of.raw.clone(),
            offset: of.offset + offset,
            bytes,
        })
    }

    fn upload(&self, to: &mut Buffer, data: &[u8]) -> Result<(), RuntimeError> {
        if data.len() > to.bytes {
            return Err(RuntimeError::BufferTooSmall {
                buffer: 0,
                needs: data.len(),
                has: to.bytes,
            });
        }
        // SAFETY: `contents` zeigt bei StorageModeShared auf mindestens `offset + bytes` gueltige
        // Bytes. Die GPU greift nicht gleichzeitig zu: `run` wartet, `to` ist exklusiv geliehen, und
        // fuer `encode` sichert das der Aufrufer zu.
        unsafe {
            let start = to.raw.contents().cast::<u8>().as_ptr().add(to.offset);
            std::ptr::copy_nonoverlapping(data.as_ptr(), start, data.len());
        }
        Ok(())
    }

    fn download(&self, from: &Buffer) -> Vec<u8> {
        let mut out = vec![0; from.bytes];
        // SAFETY: wie in `upload`; `Buffer` ist nicht `Sync`, also laeuft kein `run` daneben.
        unsafe {
            let start = from.raw.contents().cast::<u8>().as_ptr().add(from.offset);
            std::ptr::copy_nonoverlapping(start, out.as_mut_ptr(), from.bytes);
        }
        out
    }

    fn run_each(&self, batches: &[Vec<Call<Self>>]) -> Result<Vec<Duration>, RuntimeError> {
        let failed = |m: &str| RuntimeError::Execution(m.to_owned());
        autoreleasepool(|_| {
            let mut sent = Vec::with_capacity(batches.len());
            for calls in batches {
                if calls.is_empty() {
                    sent.push(None);
                    continue;
                }
                let commands = self.queue.commandBuffer();
                let commands = commands.ok_or(failed("kein Befehlspuffer"))?;
                let encoder = commands.computeCommandEncoder();
                let encoder = encoder.ok_or(failed("kein Encoder"))?;
                encode(&encoder, calls);
                encoder.endEncoding();
                commands.commit();
                sent.push(Some(commands));
            }
            // Erst auf alle warten: auch nach einem Fehler darf keiner mehr laufen, wenn der
            // Aufrufer seine Puffer zurueckbekommt.
            sent.iter().flatten().for_each(|c| c.waitUntilCompleted());
            let time = |c: Option<Obj<dyn MTLCommandBuffer>>| {
                let Some(c) = c else {
                    return Ok(Duration::ZERO);
                };
                if let Some(e) = c.error() {
                    return Err(RuntimeError::Execution(text(&e)));
                }
                if c.status() != MTLCommandBufferStatus::Completed {
                    return Err(failed("Befehlspuffer nicht abgeschlossen"));
                }
                let seconds = c.GPUEndTime() - c.GPUStartTime();
                Ok(Duration::from_secs_f64(seconds.max(0.0)))
            };
            sent.into_iter().map(time).collect()
        })
    }
}
