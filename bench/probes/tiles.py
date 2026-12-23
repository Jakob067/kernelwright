"""R1: Koennen zur Laufzeit erzeugte Kernel bei Matmul und Conv mit PyTorch auf MPS mithalten?

Kachelt mit `matmul2d` aus MetalPerformancePrimitives (Header der installierten macOS-Version) und
wendet ReLU auf das Ergebnis im Register an. Conv ist eine Summe solcher Kacheln ueber die Zeilen des
Fensters; Fensterspalte und Kanal sind eine Achse, weil sie in NHWC zusammenhaengen.

    .venv/bin/python bench/probes/tiles.py      (ca. 60 s)
"""
import platform
import statistics
import subprocess
import time

import torch
import torch.nn.functional as F

SOURCE = """
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;
using T = {t};
using X = tensor<device T, dextents<int, 2>, tensor_inline>;
[[max_total_threads_per_threadgroup(32)]]
kernel void tile(device T* a [[buffer(0)]], device T* b [[buffer(1)]], device T* y [[buffer(2)]],
                 uint3 at [[threadgroup_position_in_grid]]) {{
  constexpr auto d = matmul2d_descriptor({tm}, {tn}, static_cast<int>(dynamic_extent), false, {right},
                                         false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<d, execution_simdgroup> op;
  auto r = op.get_destination_cooperative_tensor<X, X, float>();
  #pragma unroll
  for (ushort i = 0; i < r.get_capacity(); ++i) r[i] = 0;
  const int col = at.x * {tn}, row = at.y * {tm}, line = at.z;
  const int m = min({tm}, {m} - row), n = min({tn}, {n} - col);
  for (int h = 0; h < {kh}; ++h) {{
    X l(a + (line * {stride} + h) * {pitch} + row * {step}, dextents<int, 2>({k}, m), array<int, 2>{{1, {step}}});
    X w({weight}, dextents<int, 2>({extent}), array<int, 2>{{1, {jump}}});
    op.run(l, w, r);
  }}
  #pragma unroll
  for (ushort i = 0; i < r.get_capacity(); ++i) if (r.is_valid_element(i)) {{
    auto p = r.get_multidimensional_index(i);
    if (p[0] < n && p[1] < m) y[(line * {m} + row + p[1]) * {n} + col + p[0]] = max(T(r[i]), T(0));
  }}
}}
"""
TILES = ((8, 32), (16, 16), (16, 32), (32, 32), (64, 32), (32, 64))


def interleaved(candidates, rounds=9, budget=0.004):
    """Median in us je Aufruf; jede Runde misst alle Kandidaten, damit Takt und Waerme alle treffen."""
    reps, times = {}, {name: [] for name in candidates}
    for name, f in candidates.items():
        f()
        torch.mps.synchronize()
        start = time.perf_counter()
        for _ in range(3):
            f()
        torch.mps.synchronize()
        reps[name] = max(2, min(300, int(budget / ((time.perf_counter() - start) / 3))))
    order = list(candidates.items())
    for r in range(rounds):
        for name, f in order if r % 2 else order[::-1]:
            start = time.perf_counter()
            for _ in range(reps[name]):
                f()
            torch.mps.synchronize()
            times[name].append((time.perf_counter() - start) / reps[name] * 1e6)
    return {name: statistics.median(t) for name, t in times.items()}


def error(got, want):
    return ((got.cpu().double() - want).norm() / want.norm()).item()


def report(name, eager, args, y, unpack, want, lines, **p):
    candidates, errors, compiling = {"Eager+relu": eager}, {}, []
    for tm, tn in TILES:
        start = time.perf_counter()
        shader = torch.mps.compile_shader(SOURCE.format(tm=tm, tn=tn, **p))
        f = lambda s=shader, g=(-(-p["n"] // tn) * 32, -(-p["m"] // tm), lines): s.tile(*args, threads=g, group_size=(32, 1, 1))
        f()
        torch.mps.synchronize()
        compiling.append(time.perf_counter() - start)
        errors[f"{tm}x{tn}"] = error(unpack(y), want)
        candidates[f"{tm}x{tn}"] = f
    us = interleaved(candidates)
    best = min(list(us)[1:], key=us.get)
    print(f"{name:26s} {us['Eager+relu']:7.0f} {us[best]:7.0f} {us['Eager+relu'] / us[best]:5.2f}x {best:>6s} "
          f"{max(list(us.values())[1:]) / us[best]:6.1f} {error(eager(), want):9.1e} {max(errors.values()):9.1e} "
          f"{statistics.median(compiling) * 1e3:7.0f}", flush=True)


def matmul(t, dtype, m, k, n):
    a, w = torch.randn(m, k, device="mps", dtype=dtype), torch.randn(n, k, device="mps", dtype=dtype)
    y = torch.empty(m, n, device="mps", dtype=dtype)
    want = (a.cpu().double() @ w.cpu().double().T).clamp(min=0)
    report(f"{t} linear {m}x{k}x{n}", lambda: F.relu(F.linear(a, w)), (a, w, y), y, lambda y: y, want, 1, t=t, m=m, n=n, k=k, kh=1,
           stride=1, pitch=0, step=k, right="true", weight=f"b + col * {k}", extent=f"{k}, n", jump=k)


def conv(t, dtype, i, o, size, k, s):
    p = k // 2
    x, w = torch.randn(1, i, size, size, device="mps", dtype=dtype), torch.randn(o, i, k, k, device="mps", dtype=dtype)
    want = F.conv2d(x.cpu().double(), w.cpu().double(), stride=s, padding=p).clamp(min=0)
    out, padded = want.shape[2], size + 2 * p
    nhwc = F.pad(x, (p, p, p, p)).permute(0, 2, 3, 1).contiguous()
    hwio = w.permute(2, 3, 1, 0).contiguous()
    y = torch.empty(1, out, out, o, device="mps", dtype=dtype)
    report(f"{t} conv {i}->{o} {size} k{k} s{s}", lambda: F.relu(F.conv2d(x, w, stride=s, padding=p)), (nhwc, hwio, y), y,
           lambda y: y.permute(0, 3, 1, 2), want, out, t=t, m=out, n=o, k=k * i, kh=k, stride=s, pitch=padded * i,
           step=s * i, right="false", weight=f"b + h * {k * i * o} + col", extent=f"n, {k * i}", jump=o)


power = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True).stdout.splitlines()[0]
print(f"torch {torch.__version__}, macOS {platform.mac_ver()[0]}, {power}")
print("Fehler: normweise gegen f64. Spreizung: langsamste durch schnellste Kachel.")
print(f"{'':26s} {'Eager':>7s} {'Kachel':>7s} {'':6s} {'beste':>6s} {'Spreiz':>6s} {'F Eager':>9s} {'F Kachel':>9s} {'Comp/ms':>7s}")
for t, dtype in (("float", torch.float32), ("half", torch.float16)):
    for shape in ((64, 784, 512), (1024, 784, 512), (256, 768, 3072), (256, 768, 50257)):
        matmul(t, dtype, *shape)
    for shape in ((3, 64, 224, 7, 2), (64, 64, 56, 3, 1), (128, 128, 28, 3, 1), (256, 256, 14, 3, 1), (512, 512, 7, 3, 1),
                  (64, 256, 56, 1, 1), (256, 64, 56, 1, 1)):
        conv(t, dtype, *shape)
