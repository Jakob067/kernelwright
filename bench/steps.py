"""GPU-Zeit je Schritt eines von Inductor kompilierten Modells, fuer den Vergleich je Kernel.

    .venv/bin/python bench/steps.py MODELL      JSON: [Name, Shapes, Shape des Ergebnisses, Mikrosekunden]

Inductor erzeugt ein Python-Programm, das Metal-Kernel und Bibliotheksaufrufe nacheinander startet. Hier
laeuft jeder Schritt allein, viele Male zwischen zwei Synchronisationen.
"""
import json
import sys
import time

import torch
from torch._inductor.runtime import runtime_utils
from torch._inductor.select_algorithm import extern_kernels

from models import on_mps

steps, active = [], False


def timed(name, f):
    def run(*args, **kwargs):
        global active
        if not active:
            return f(*args, **kwargs)
        active = False  # was `f` selbst aufruft, gehoert zu diesem Schritt
        try:
            def loop(n):
                torch.mps.synchronize()
                start = time.perf_counter()
                for _ in range(n):
                    out = f(*args, **kwargs)
                torch.mps.synchronize()
                return (time.perf_counter() - start) / n * 1e6, out
            loop(3)
            n = max(5, min(500, int(3000 / loop(5)[0])))
            tried = [loop(n) for _ in range(3)]
        finally:
            active = True
        tensors = [a for a in (*args, *kwargs.values()) if isinstance(a, torch.Tensor)]
        out = tried[-1][1]
        shape = list(out.shape) if isinstance(out, torch.Tensor) else None
        steps.append([name, [list(t.shape) for t in tensors], shape, min(t for t, _ in tried)])
        return out
    return run


def install():
    original = runtime_utils.compile_mps_shaders
    runtime_utils.compile_mps_shaders = lambda kernels: {k: timed(k, f) for k, f in original(kernels).items()}
    for name in ("addmm", "baddbmm", "bmm", "conv1x1_via_mm", "convolution", "mm"):
        setattr(extern_kernels, name, timed(name, getattr(extern_kernels, name)))
    call = torch._ops.OpOverload.__call__
    torch._ops.OpOverload.__call__ = lambda self, /, *a, **k: timed(self.name(), lambda *a, **k: call(self, *a, **k))(*a, **k)


def main(name):
    global active
    install()
    model, args = on_mps(name)
    run = torch.compile(model, mode="max-autotune", dynamic=False)
    with torch.no_grad():
        want = model(*args)
        for _ in range(3):
            run(*args)
        active = True
        got = run(*args)
        active = False
    a, b = (x if isinstance(x, torch.Tensor) else x.logits for x in (want, got))
    # Auch zerlegt muss dasselbe herauskommen, sonst wurde etwas anderes gemessen.
    assert (a - b).norm() <= 1e-3 * a.norm(), "Ergebnis falsch"
    print(json.dumps(steps))


if __name__ == "__main__":
    main(sys.argv[1])
