"""GPU-Zeit je Schritt eines von Inductor kompilierten Modells, fuer den Vergleich je Kernel.

    .venv/bin/python bench/steps.py MODELL      JSON: [Name, Shapes, Shape des Ergebnisses, Mikrosekunden]

Inductor erzeugt ein Python-Programm, das Metal-Kernel und Bibliotheksaufrufe nacheinander startet. Hier
laeuft jeder Schritt allein. Gemessen wird wie bei unseren Kerneln (`kw times`): Ende minus Start eines
Befehlspuffers auf der GPU, ohne CPU. `torch.mps.Event` taugt dafuer nicht, es traegt die Zeit, zu der die
CPU die Fertigmeldung bearbeitet.
"""
import ctypes
import json
import statistics
import sys
from pathlib import Path

import torch
from torch._inductor.runtime import runtime_utils
from torch._inductor.select_algorithm import extern_kernels

from models import VISION, on_mps

steps, active = [], False
# Haelt den Takt der GPU oben, waehrend die CPU einreiht.
ballast, BALLAST = torch.rand(2048, 2048, device="mps"), 1
REPEATS = 7


def library(path):
    def function(name, result, *args):
        return ctypes.CFUNCTYPE(result, *args)((name, ctypes.CDLL(path)))
    return function


pointer, work = ctypes.c_void_p, ctypes.CFUNCTYPE(None, ctypes.c_void_p)
# torch/mps.h: get_dispatch_queue, get_command_buffer, commit. Die letzten beiden nur auf der Queue.
torch_cpu = library(str(Path(torch.__file__).parent / "lib/libtorch_cpu.dylib"))
queue = torch_cpu("_ZN5torch3mps18get_dispatch_queueEv", pointer)
command_buffer = torch_cpu("_ZN5torch3mps18get_command_bufferEv", pointer)
commit = torch_cpu("_ZN5torch3mps6commitEv", None)
system = library("/usr/lib/libobjc.A.dylib")
selector = system("sel_registerName", pointer, ctypes.c_char_p)
send = system("objc_msgSend", pointer, pointer, pointer)
send_double = system("objc_msgSend", ctypes.c_double, pointer, pointer)
dispatch_sync = library(None)("dispatch_sync_f", None, pointer, pointer, work)


def open_buffer(submit=False):
    """Der offene Befehlspuffer, behalten bis `release`; mit `submit` geht er danach ab."""
    kept = []

    @work
    def on_queue(_):
        kept.append(send(send(command_buffer(), selector(b"rootCommandBuffer")), selector(b"retain")))
        if submit:
            commit()
    dispatch_sync(queue(), None, on_queue)
    return kept[0]


def gpu_time(f, n):
    """Sekunden auf der GPU fuer `n` Aufrufe von `f`, das letzte Ergebnis, und ob alles in einem
    Befehlspuffer lief. Nur dann stimmt die Zeit: sonst laufen Teile neben der Vorlast."""
    for _ in range(BALLAST):
        torch.mm(ballast, ballast)
    before = open_buffer(submit=True)
    first = open_buffer()
    for _ in range(n):
        out = f()
    last = open_buffer()
    # Erst wenn die Vorlast fertig ist; unabhaengige Befehlspuffer ueberlappen auf der GPU.
    send(before, selector(b"waitUntilCompleted"))
    torch.mps.synchronize()
    seconds = send_double(last, selector(b"GPUEndTime")) - send_double(last, selector(b"GPUStartTime"))
    for buffer in (before, first, last):
        send(buffer, selector(b"release"))
    return seconds, out, first == last


def timed(name, f):
    def run(*args, **kwargs):
        global active
        if not active:
            return f(*args, **kwargs)
        active = False  # was `f` selbst aufruft, gehoert zu diesem Schritt
        try:
            call = lambda: f(*args, **kwargs)
            call()
            # PyTorch schickt nach einigen Kerneln von selbst ab. So viele Aufrufe, wie zusammenbleiben.
            n, tried = 16, []
            while len(tried) < REPEATS:
                seconds, out, whole = gpu_time(call, n)
                if whole:
                    tried.append(seconds / n * 1e6)
                else:
                    assert n > 1, f"{name}: schon ein Aufruf braucht mehrere Befehlspuffer"
                    n, tried = n // 2, []
        finally:
            active = True
        tensors = [a for a in (*args, *kwargs.values()) if isinstance(a, torch.Tensor)]
        shape = list(out.shape) if isinstance(out, torch.Tensor) else None
        steps.append([name, [list(t.shape) for t in tensors], shape, statistics.median(tried)])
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
    if name in VISION:  # der schnellste Modus von Inductor in Gate F
        model = model.to(memory_format=torch.channels_last)
        args = [a.to(memory_format=torch.channels_last) for a in args]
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
