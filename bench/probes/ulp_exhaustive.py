"""Maximale ULP-Abweichung von torch-CPU (f32) gegen f64-gerundet ueber ALLE 2^32 Eingaben.
Damit sind die Schranken in D8 bewiesen statt aus Stichproben geschaetzt.
Aufruf: python bench/probes/ulp_exhaustive.py [PROZESSE]"""
import multiprocessing as mp
import sys
import time

import numpy as np
import torch

BLOCK = 1 << 22
FNS = {"exp": np.exp, "log": np.log, "sin": np.sin, "cos": np.cos, "tanh": np.tanh}


def key(a):
    i = a.view(np.int32).astype(np.int64)
    return np.where(i < 0, -(i & 0x7FFFFFFF), i)


def block(start):
    torch.set_num_threads(1)
    x = np.arange(start, start + BLOCK, dtype=np.uint64).astype(np.uint32).view(np.float32)
    res = {}
    with np.errstate(all="ignore"):
        wide = x.astype(np.float64)
        for n, f in FNS.items():
            r, e = getattr(torch, n)(torch.from_numpy(x)).numpy(), f(wide).astype(np.float32)
            fin = np.isfinite(r) & np.isfinite(e)
            bad = int(np.count_nonzero(~fin & ~((np.isnan(r) & np.isnan(e)) | (r == e))))
            d = np.where(fin, np.abs(key(r) - key(e)), 0)
            i = int(d.argmax())
            res[n] = (int(d[i]), float(x[i]), int(np.count_nonzero(d == 2)), bad)
    return res


if __name__ == "__main__":
    jobs = int(sys.argv[1]) if len(sys.argv) > 1 else 12
    t = time.time()
    with mp.get_context("spawn").Pool(jobs) as pool:
        parts = pool.map(block, range(0, 1 << 32, BLOCK), chunksize=4)
    print(f"torch {torch.__version__} cpu={torch.backends.cpu.get_cpu_capability()}, alle 2^32 f32-Eingaben")
    print("op    max_ulp  bei            anzahl_2ulp  klassenfehler(inf/nan)")
    for n in FNS:
        m, at, _, _ = max((p[n] for p in parts), key=lambda v: v[0])
        print(f"{n:5s} {m:7d}  {at:<13.7g} {sum(p[n][2] for p in parts):12d} {sum(p[n][3] for p in parts):6d}")
    print(f"{time.time() - t:.0f} s", file=sys.stderr)
