//! Braucht eine GPU; laeuft ueber ./check-gpu.sh.
#![cfg(target_os = "macos")]
#![allow(clippy::unwrap_used)]

use kw_ir::loops::{Buffer, Launch, Program, Slot, parse_kernel, verify_kernel};
use kw_ir::{DType, Ty};
use kw_runtime::{Backend, Executable, Metal, RuntimeError};
use std::process::Command;

/// Kopiert vier Werte ab Element `from`; ungeprueft.
fn copy_from(from: i64) -> Program {
    let k = format!(
        "kernel {{\nm0 = buffer i32[4]\nm1 = buffer mut i32[4]\nfor i0 in 0..4 thread.0 {{\n\
         %0 = load m0[i0 + {from}] : i32\nm1[i0] <- %0\n}}\n}}"
    );
    let ty = || Ty::new(DType::I32, [4]);
    let buffer = |slot| Buffer {
        dtype: DType::I32,
        len: 4,
        slot,
        fill: None,
    };
    Program {
        inputs: vec![ty()],
        outputs: vec![ty()],
        buffers: vec![buffer(Slot::Input(0)), buffer(Slot::Output(0))],
        kernels: vec![parse_kernel(&k).unwrap()],
        launches: vec![Launch {
            kernel: 0,
            args: vec![0, 1],
        }],
        ..Program::default()
    }
}

fn values(x: [i32; 4]) -> Vec<u8> {
    x.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn run(gpu: &Metal, p: Program) -> Result<Vec<u8>, RuntimeError> {
    let e = Executable::new(gpu, p)?;
    let mut input = gpu.alloc(16)?;
    gpu.upload(&mut input, &values([1, 2, 3, 4]))?;
    let (inputs, outputs) = ([input], [gpu.alloc(16)?]);
    let time = gpu.run(&e.calls(&inputs, &outputs, true)?)?;
    assert!(time.as_nanos() > 0);
    Ok(gpu.download(&outputs[0]))
}

#[test]
#[ignore = "braucht eine GPU"]
fn runs_and_caches_kernels_by_content() {
    let gpu = Metal::new().unwrap();
    for _ in 0..3 {
        assert_eq!(run(&gpu, copy_from(0)).unwrap(), values([1, 2, 3, 4]));
    }
    assert_eq!(gpu.cache_stats(), (2, 1));
}

#[test]
#[ignore = "braucht eine GPU"]
fn wrong_buffers_are_typed_errors() {
    let gpu = Metal::new().unwrap();
    let e = Executable::new(&gpu, copy_from(0)).unwrap();
    let buffer = |n| gpu.alloc(n).unwrap();
    let missing = e.calls(&[], &[buffer(16)], true).err();
    let (expected, got) = (1, 0);
    assert_eq!(missing, Some(RuntimeError::Arguments { expected, got }));
    let small = e.calls(&[buffer(16)], &[buffer(15)], true).err();
    let (buffer, needs, has) = (1, 16, 15);
    let want = RuntimeError::BufferTooSmall { buffer, needs, has };
    assert_eq!(small, Some(want));
    let huge = gpu.alloc(1 << 50).err();
    assert_eq!(huge, Some(RuntimeError::OutOfMemory { bytes: 1 << 50 }));
}

/// Gegenprobe zur Shader-Validierung in check-gpu.sh: ein Zugriff ausserhalb wird gemeldet. Nur
/// deshalb belegt dort eine leere Ausgabe etwas.
#[test]
#[ignore = "braucht eine GPU"]
fn shader_validation_reports_out_of_bounds_loads() {
    const CHILD: &str = "KW_OUT_OF_BOUNDS";
    if std::env::var_os(CHILD).is_some() {
        run(&Metal::new().unwrap(), copy_from(1 << 22)).unwrap();
        return;
    }
    let name = "shader_validation_reports_out_of_bounds_loads";
    let child = Command::new(std::env::current_exe().unwrap())
        .args([name, "--exact", "--ignored", "--nocapture"])
        .envs(
            [
                CHILD,
                "MTL_SHADER_VALIDATION",
                "MTL_SHADER_VALIDATION_REPORT_TO_STDERR",
            ]
            .map(|k| (k, "1")),
        )
        .output()
        .unwrap();
    let log = String::from_utf8_lossy(&child.stderr);
    assert!(log.contains("Invalid device load"), "{log}");
}

/// Zwei Phasen: 5 SIMD-Gruppen summieren je 32 Werte in denselben Akkumulator, den auch die Spuren
/// tragen; danach schreiben 2 die Ausgabe. Jeder Beitrag muss genau einmal ankommen.
#[test]
#[ignore = "braucht eine GPU"]
fn phases_add_up_every_lane_of_every_simd_group() {
    let k = "\
kernel {
  m0 = buffer i32[480]
  m1 = buffer mut i32[150]
  a0 = reduce.sum i32
  for i0 in 0..3 group.0 {
    for i1 in 0..5 simd carries a0 {
      for i2 in 0..32 lane carries a0 {
        %0 = load m0[i0*160 + i1*32 + i2] : i32
        a0 <- %0
      }
    }
    %1 = read a0 : i32
    for i3 in 0..2 simd {
      for i4 in 0..25 lane {
        m1[i0*50 + i3*25 + i4] <- %1
      }
    }
  }
}
";
    let k = parse_kernel(k).unwrap();
    verify_kernel(&k).unwrap();
    let buffer = |len, slot| Buffer {
        dtype: DType::I32,
        len,
        slot,
        fill: None,
    };
    let p = Program {
        inputs: vec![Ty::new(DType::I32, [480])],
        outputs: vec![Ty::new(DType::I32, [150])],
        buffers: vec![buffer(480, Slot::Input(0)), buffer(150, Slot::Output(0))],
        kernels: vec![k],
        launches: vec![Launch {
            kernel: 0,
            args: vec![0, 1],
        }],
        ..Program::default()
    };
    let gpu = Metal::new().unwrap();
    let e = Executable::new(&gpu, p).unwrap();
    let bytes = |x: &[i32]| x.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    let input: Vec<i32> = (0..480).map(|i| i * i % 1009).collect();
    let mut from = gpu.alloc(480 * 4).unwrap();
    gpu.upload(&mut from, &bytes(&input)).unwrap();
    let (inputs, outputs) = ([from], [gpu.alloc(150 * 4).unwrap()]);
    gpu.run(&e.calls(&inputs, &outputs, true).unwrap()).unwrap();
    let sums = input.chunks(160).map(|c| c.iter().sum::<i32>());
    let want: Vec<i32> = sums.flat_map(|s| [s; 50]).collect();
    assert_eq!(gpu.download(&outputs[0]), bytes(&want));
}
