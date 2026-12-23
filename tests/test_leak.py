"""Gate B: kein Speicherleck ueber 10.000 Ausfuehrungen. Eigener Prozess, damit sonst nichts mitzaehlt.

    .venv/bin/python tests/test_leak.py
"""
import ctypes
import gc
import os
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "crates/kw-python/python"))

import torch
import torch.nn as nn

import kernelwright as kw
from kernelwright import _native

RUNS = 10_000
# Byte je Ausfuehrung im Prozessspeicher. Vor der ersten Messung festgelegt: ein vergessenes
# Objective-C-Objekt mit seinen Tabellen ist groesser. Im GPU-Speicher ist gar kein Zuwachs erlaubt.
LIMIT = 100

libc = ctypes.CDLL(None)
libc.malloc.restype = ctypes.c_void_p
libc.malloc.argtypes = [ctypes.c_size_t]


def footprint():
    """Speicher, den macOS diesem Prozess zurechnet, einschliesslich GPU."""
    usage = (ctypes.c_uint64 * 64)()
    if libc.proc_pid_rusage(os.getpid(), 0, usage) != 0:
        raise OSError("proc_pid_rusage")
    return usage[2 + 7]  # rusage_info_v0: uuid[16], dann sieben Werte vor ri_phys_footprint


def growth(what, step, runs=RUNS):
    """Zuwachs ueber `runs` Ausfuehrungen, nach 2000 zum Aufwaermen: Prozessspeicher in Byte je Lauf,
    dann in Byte die von PyTorch belegten GPU-Puffer und alles, was Metal fuer den Prozess haelt."""
    def measure():
        torch.mps.synchronize()
        gc.collect()
        return footprint(), torch.mps.current_allocated_memory(), _native.stats()[2]
    for _ in range(2000):
        step()
    before = measure()
    for _ in range(runs):
        step()
    process, tensors, metal = (b - a for a, b in zip(before, measure()))
    print(f"{what}: {runs} Laeufe, Prozess {process / runs:+.1f} Byte je Lauf, Tensoren {tensors:+d} Byte, Metal {metal:+d} Byte")
    return process / runs, tensors, metal


def program():
    """exp liegt in einem eigenen Zwischenpuffer von 16 KiB; Fusion wuerde ihn einsparen."""
    g = _native.Graph()
    a = g.input("f32", (64, 64))
    b = g.elementwise("exp", [a])
    g.set_outputs([g.elementwise("add", [b, a]), g.reduce("reduce.sum", b, [1])])
    return _native.Executable(g, skip=["fuse"])


class Leak(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(0)
        model = nn.Sequential(nn.Linear(784, 512), nn.ReLU(), nn.Linear(512, 256), nn.ReLU(), nn.Linear(256, 10))
        run = torch.no_grad()(torch.compile(model.eval().to("mps"), backend="kernelwright"))
        x = torch.randn(8, 784, device="mps")
        cls.mlp = staticmethod(lambda: run(x))

    def check(self, what, step):
        process, tensors, metal = growth(what, step)
        self.assertLessEqual(process, LIMIT)
        self.assertLessEqual(tensors, 0)
        self.assertLessEqual(metal, 0)

    def test_running(self):
        self.check("MLP ausfuehren", self.mlp)
        self.assertEqual(kw.counters["Graphen"], 1)

    def test_building(self):
        self.check("Programm anlegen und verwerfen", program)

    def test_deliberate_leaks_are_noticed(self):
        def lose_memory():
            self.mlp()
            ctypes.memset(libc.malloc(256), 1, 256)
        kept = []
        self.assertGreater(growth("absichtlich: 256 Byte verlieren", lose_memory)[0], LIMIT)
        self.assertGreater(growth("absichtlich: Ausgaben behalten", lambda: kept.append(self.mlp()), 1000)[1], 0)
        self.assertGreater(growth("absichtlich: Programme behalten", lambda: kept.append(program()), 1000)[2], 0)


if __name__ == "__main__":
    unittest.main()
