"""Ergaenzung zu ulp.py: pow und fmod (f32), sowie alle f16/bf16-Werte erschoepfend fuer unaere Ops."""
import numpy as np, torch
from ulp_util import ulp, special_ties
rng = np.random.default_rng(1); N = 5_000_000
with np.errstate(all="ignore"):
    for lbl, a, b in (("alle_bits", *(rng.integers(0, 2**32, N, dtype=np.uint32).view(np.float32) for _ in range(2))),
                      ("[0,20]^[-8,8]", rng.uniform(0, 20, N).astype(np.float32), rng.uniform(-8, 8, N).astype(np.float32))):
        A, B = torch.from_numpy(a), torch.from_numpy(b)
        print("pow ", lbl, ulp(torch.pow(A, B).numpy(), np.power(a.astype(np.float64), b.astype(np.float64)).astype(np.float32)))
        print("fmod", lbl, ulp(torch.fmod(A, B).numpy(), np.fmod(a.astype(np.float64), b.astype(np.float64)).astype(np.float32)))
bits = torch.arange(-2**15, 2**15, dtype=torch.int32).to(torch.int16)
for dt in (torch.float16, torch.bfloat16):
    x = bits.view(dt)
    for n in ("exp", "log", "sin", "cos", "tanh", "sqrt", "reciprocal"):
        r = getattr(torch, n)(x); e = getattr(torch, n)(x.double()).to(dt)
        k = lambda t: (lambda i: torch.where(i < 0, -(i & 0x7fff), i))(t.view(torch.int16).int())
        fin = r.isfinite() & e.isfinite(); cls = (~fin & ~((r.isnan() & e.isnan()) | (r == e))).sum().item()
        print(f"{str(dt):15s} {n:10s} max_ulp={(k(r)-k(e)).abs()[fin].max().item()} klassenfehler={cls}")
special_ties()
