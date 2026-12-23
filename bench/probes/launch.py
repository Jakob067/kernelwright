"""R4: Was kostet ein Kernelstart ueber kernelwright auf PyTorch-Speicher, verglichen mit Eager und
Inductor? Winzige Tensoren, damit nur der Aufwand drumherum bleibt. Vorher: crates/kw-python/build.sh

    .venv/bin/python bench/probes/launch.py      (ca. 10 s)
"""
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "crates/kw-python/python"))

import torch

from kernelwright import _native


def measure(name, f, reps=500, batches=15):
    """Median [Minimum..Maximum] in us je Aufruf: bis zur Rueckkehr, und bis die GPU fertig ist."""
    for _ in range(50):
        f()
    torch.mps.synchronize()
    host, total = [], []
    for _ in range(batches):
        start = time.perf_counter()
        for _ in range(reps):
            f()
        returned = time.perf_counter()
        torch.mps.synchronize()
        host.append((returned - start) / reps * 1e6)
        total.append((time.perf_counter() - start) / reps * 1e6)
    row = " | ".join(f"{statistics.median(v):7.2f} [{min(v):.2f}..{max(v):.2f}]" for v in (host, total))
    print(f"{name:36s} {row}")


def chain(length, inputs=1):
    """Programm aus `length` Kerneln, das `inputs` Tensoren entgegennimmt."""
    g = _native.Graph()
    xs = [g.input("f32", [8]) for _ in range(inputs)]
    y = xs[0]
    for i in range(length):
        y = g.elementwise("neg" if i % 2 else "abs", [y])
    g.set_outputs([y])
    return _native.Executable(g, skip=["fuse"])


x, out = torch.randn(8, device="mps"), torch.empty(8, device="mps")
power = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True).stdout.splitlines()[0]
print(f"torch {torch.__version__}, macOS {platform.mac_ver()[0]}, {power}")
print(f"{'us je Aufruf':36s} bis zur Rueckkehr | bis die GPU fertig ist")
for kernels in (1, 10, 100):
    e = chain(kernels)
    measure(f"kernelwright, {kernels} Kernel", lambda: e.run([x], [out]), 500 if kernels < 100 else 100)
e = chain(1, inputs=100)
measure("kernelwright, 1 Kernel, 100 Eingaben", lambda: e.run([x] * 100, [out]), 100)
measure("Eager, neg mit out=", lambda: torch.neg(x, out=out))
with torch.no_grad():
    for backend in ("inductor", "kernelwright"):
        f = torch.compile(lambda a: -a.abs(), backend=backend)
        measure(f"torch.compile, {backend}, -abs(x)", lambda: f(x))
