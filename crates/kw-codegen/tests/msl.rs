//! Textausgabe. Ob Metal sie annimmt und richtig rechnet, prueft `./check-gpu.sh`.
#![allow(clippy::unwrap_used)]

use kw_codegen::{CodegenError, msl, prelude};
use kw_ir::loops::{parse_kernel, verify_kernel};

fn emit(text: &str) -> Result<String, CodegenError> {
    let k = parse_kernel(text).unwrap();
    verify_kernel(&k).unwrap();
    msl(&k, "k")
}

const POOL: &str = "\
kernel {
  m0 = buffer f16[30]
  m1 = buffer i64[10]
  m2 = buffer mut f16[10]
  a0 = reduce.sum f32
  for i0 in 0..3 group.0 {
    for i1 in 0..4 thread.0 {
      let i2 in 0..10 = i0*4 + i1 {
        %0 = load m1[i2] : i64
        for i3 in 0..3 seq carries a0 {
          %1 = load m0[i3 + clamp(%0, 10)*3] : f16
          %2 = inside(i3 + -1, 2) : bool
          %3 = const -0.5 : f16
          %4 = select %2, %1, %3 : f16
          %5 = cast %4 : f32
          a0 <- %5
        }
        %6 = read a0 : f32
        %7 = cast %6 : f16
        m2[i2] <- %7
      }
    }
  }
}
";

#[test]
fn emits_guards_accumulators_and_bit_exact_constants() {
    let want = "\
[[max_total_threads_per_threadgroup(4)]]
kernel void k(
    const device half* m0 [[buffer(0)]],
    const device long* m1 [[buffer(1)]],
    device half* m2 [[buffer(2)]],
    uint3 group_at [[threadgroup_position_in_grid]],
    uint3 thread_at [[thread_position_in_threadgroup]]) {
  const int i0 = int(group_at.x);
  const int i1 = int(thread_at.x);
  const int i2 = (i0 * 4 + i1);
  if (i2 < 10) {
    const long v0 = m1[i2];
    float a0 = as_type<float>(0x0u) /* 0.0 */;
    for (int i3 = 0; i3 < 3; ++i3) {
      const half v1 = m0[(i3 + int(clamp(v0, 0l, 9l)) * 3)];
      const bool v2 = (i3 - 1) >= 0;
      const half v3 = as_type<half>(ushort(0xb800)) /* -0.5 */;
      const half v4 = as_type<half>(v2 ? as_type<ushort>(v1) : as_type<ushort>(v3));
      const float v5 = float(v4);
      a0 = a0 + v5;
    }
    const float v6 = a0;
    const half v7 = half(v6);
    m2[i2] = v7;
  }
}
";
    assert_eq!(emit(POOL).unwrap(), want);
}

/// Ein Element mit Index `ix` aus `len` Elementen.
fn load(len: i64, extent: i64, ix: &str) -> String {
    format!(
        "kernel {{\nm0 = buffer i32[{len}]\nm1 = buffer mut i32[{extent}]\n\
         for i0 in 0..{extent} seq {{\n%0 = load m0[{ix}] : i32\nm1[i0] <- %0\n}}\n}}"
    )
}

#[test]
fn index_width_follows_the_largest_intermediate_value() {
    let fits = emit(&load(1 << 31, 1 << 16, "i0*32768")).unwrap();
    assert!(fits.contains("m0[(i0 * 32768)]"), "{fits}");
    let wide = emit(&load(1 << 33, 1 << 16, "i0*65537")).unwrap();
    assert!(wide.contains("m0[(long(i0) * 65537l)]"), "{wide}");
    // Das Ergebnis passt in int, der Zwischenwert vor der Division nicht.
    let inner = emit(&load(1 << 20, 1 << 16, "div(i0*65537, 65536)")).unwrap();
    assert!(
        inner.contains("m0[long(ulong((long(i0) * 65537l)) / 65536ul)]"),
        "{inner}"
    );
}

#[test]
fn division_is_unsigned() {
    let s = emit(&load(8, 24, "mod(div(i0, 2), 7)")).unwrap();
    assert!(s.contains("m0[int(uint(int(uint(i0) / 2u)) % 7u)]"), "{s}");
}

#[test]
fn accumulators_reopen_in_every_iteration() {
    let s = emit(
        "kernel {\nm0 = buffer i32[6]\nm1 = buffer mut i32[2]\na0 = reduce.max i32\n\
         for i0 in 0..2 seq {\nfor i1 in 0..3 seq carries a0 {\n%0 = load m0[i0*3 + i1] : i32\n\
         a0 <- %0\n}\n%1 = read a0 : i32\nm1[i0] <- %1\n}\n}",
    )
    .unwrap();
    let start = s.find("int a0 = as_type<int>(0x80000000u)").unwrap();
    assert!(s.find("for (int i0").unwrap() < start && start < s.find("for (int i1").unwrap());
}

/// Regression: als bfloat ausgewaehlte subnormale Werte kamen als 0 an.
#[test]
fn bfloat_moves_as_bits_and_computes_as_number() {
    let s = emit(
        "kernel {\nm0 = buffer bf16[2]\nm1 = buffer mut bf16[2]\nfor i0 in 0..2 seq {\n\
         %0 = load m0[i0] : bf16\n%1 = const 1.0 : bf16\n%2 = cmp.lt %0, %1 : bool\n\
         %3 = select %2, %0, %1 : bf16\n%4 = add %3, %1 : bf16\n%5 = exp %4 : bf16\n\
         m1[i0] <- %5\n}\n}",
    )
    .unwrap();
    for line in [
        "const device ushort* m0",
        "const ushort v0 = m0[i0];",
        "const bool v2 = as_type<bfloat>(v0) < as_type<bfloat>(v1);",
        "const ushort v3 = v2 ? v0 : v1;",
        "const ushort v4 = as_type<ushort>(as_type<bfloat>(v3) + as_type<bfloat>(v1));",
        "as_type<ushort>(bfloat(precise::exp(float(as_type<bfloat>(v4)))));",
    ] {
        assert!(s.contains(line), "{line} fehlt in\n{s}");
    }
}

const TILE: &str = "\
kernel {
  m0 = buffer bf16[100]
  m1 = buffer bf16[165]
  m2 = buffer mut f32[660]
  a0 = reduce.sum f32
  for i0 in 0..2 group.0 {
    for i1 in 0..2 simd {
      tile a0 = m0[i3*5 + i6] x m1[i5 + i6*33] {
        rows i2 in 0..16 to i3 in 0..20 from i0*16
        cols i4 in 0..32 to i5 in 0..33 from i1*32
        inner i6 in 0..5
        %0 = read a0 : f32
        m2[i3*33 + i5] <- %0
      }
    }
  }
}
";

#[test]
fn tiles_clip_at_the_edge_and_load_the_tensor_header() {
    let s = emit(TILE).unwrap();
    for line in [
        "device ushort* m0 [[buffer(0)]]",
        "matmul2d_descriptor(16, 32, static_cast<int>(dynamic_extent), false, false, false,",
        "const int rows0 = int(min(16, 20 - int((i0 * 16))));",
        "A0 xA((device bfloat*)(m0 + (i0 * 80)), dextents<int, 2>(5, rows0), array<int, 2>{1, 5});",
        "B0 xB((device bfloat*)(m1 + (i1 * 32)), dextents<int, 2>(cols0, 5), array<int, 2>{1, 33});",
        "if (i2 < rows0 && i4 < cols0) {",
        "const int i3 = (i0 * 16) + i2;",
        "      m2[(i3 * 33 + i5)] = v0;",
    ] {
        assert!(s.contains(line), "{line} fehlt in\n{s}");
    }
    let (tile, plain) = (parse_kernel(TILE).unwrap(), parse_kernel(POOL).unwrap());
    assert!(prelude(&[&plain, &tile]).contains("MetalPerformancePrimitives"));
    assert!(!prelude(&[&plain]).contains("MetalPerformancePrimitives"));
    let odd = TILE
        .replace("i2 in 0..16", "i2 in 0..12")
        .replace("i0 in 0..2", "i0 in 0..1");
    let (rows, cols) = (12, 32);
    assert_eq!(emit(&odd), Err(CodegenError::TileSize { rows, cols }));
}

/// Jede Spur summiert ihren Teil; danach haben alle dasselbe Ergebnis, und nur eine schreibt.
#[test]
fn lanes_combine_in_a_fixed_order_and_store_once() {
    let s = emit(
        "kernel {\nm0 = buffer i64[60]\nm1 = buffer mut i64[4]\na0 = reduce.max i64\n\
         for i0 in 0..4 simd {\nfor i1 in 0..15 lane carries a0 {\n\
         %0 = load m0[i0*15 + i1] : i64\na0 <- %0\n}\n%1 = read a0 : i64\nm1[i0] <- %1\n}\n}",
    )
    .unwrap();
    assert!(s.contains("max_total_threads_per_threadgroup(128)"), "{s}");
    assert!(s.contains("if (i1 < 15) {"), "{s}");
    let mut rest = s.as_str();
    for step in [16, 8, 4, 2, 1] {
        let line = format!("as_type<long>(simd_shuffle_xor(as_type<int2>(a0), ushort({step})))");
        rest = rest
            .split_once(&line)
            .unwrap_or_else(|| panic!("{line}\n{s}"))
            .1;
    }
    assert!(rest.contains("if (lane_at == 0) m1[i0] = v1;"), "{s}");
}

#[test]
fn limits_are_typed_errors() {
    let mems: String = (0..31).map(|i| format!("m{i} = buffer f32[1]\n")).collect();
    let k =
        format!("kernel {{\n{mems}m31 = buffer mut f32[1]\n%0 = const 1.0 : f32\nm31[0] <- %0\n}}");
    assert_eq!(emit(&k), Err(CodegenError::TooManyBuffers(32)));
    // Garantiert im Puffer, aber das Zwischenergebnis verlaesst i64.
    let k = "kernel {\nm0 = buffer i64[4]\nm1 = buffer mut i64[4]\nfor i0 in 0..4 seq {\n\
             %0 = load m0[i0] : i64\n%1 = load m0[clamp(%0*3, 4)] : i64\nm1[i0] <- %1\n}\n}";
    assert!(matches!(emit(k), Err(CodegenError::IndexOverflow(_))));
}

#[test]
fn phases_exchange_partial_results_behind_a_barrier() {
    let text = "\
kernel {
  m0 = buffer f32[384]
  m1 = buffer mut f32[180]
  m2 = buffer mut f32[3]
  a0 = reduce.sum f32
  for i0 in 0..3 group.0 {
    for i1 in 0..4 simd carries a0 {
      for i2 in 0..32 lane carries a0 {
        %0 = load m0[i0*128 + i1*32 + i2] : f32
        a0 <- %0
      }
    }
    %1 = read a0 : f32
    m2[i0] <- %1
    for i3 in 0..2 simd {
      for i4 in 0..30 lane {
        m1[i0*60 + i3*30 + i4] <- %1
      }
    }
  }
}
";
    let source = emit(text).unwrap();
    let order = [
        // Erst die Spuren jeder SIMD-Gruppe, dann die Gruppen.
        "simd_shuffle_xor(a0, ushort(1))",
        "threadgroup float part0[4];",
        "if (simd_at < 4 && lane_at == 0) part0[simd_at] = a0;",
        "threadgroup_barrier(mem_flags::mem_threadgroup);",
        "a0 = lane_at < 4 ? part0[lane_at] : as_type<float>(0x0u)",
        "simd_shuffle_xor(a0, ushort(1))",
        "const float v1 = a0;",
        // Neben den Phasen schreibt genau ein Thread, und die schmale Phase laesst Gruppen aus.
        "if (simd_at == 0 && lane_at == 0) m2[i0] = v1;",
        "if (simd_at < 2) {",
    ];
    let mut rest = source.as_str();
    for line in order {
        let at = rest.find(line);
        rest =
            &rest[at.unwrap_or_else(|| panic!("'{line}' fehlt oder steht zu frueh:\n{source}"))..];
    }
}
