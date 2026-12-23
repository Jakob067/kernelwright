"""Risiko-Sonde: maximale ULP-Abweichung von PyTorch-CPU (f32) gegen f64-gerundet.
Vektor- und Skalarpfad getrennt, Sonderwerte separat."""
import numpy as np, torch
N = 20_000_000
def key(a):
    i = a.view(np.int32).astype(np.int64); return np.where(i < 0, -(i & 0x7fffffff), i)
def ulp(x, y):
    fin = np.isfinite(x) & np.isfinite(y)
    cls = np.count_nonzero(~fin & ~((np.isnan(x) & np.isnan(y)) | (x == y)))
    d = np.abs(key(x) - key(y))[fin]
    return int(d.max()), float((d > 0).mean()), int(cls)
rng = np.random.default_rng(0)
bits = rng.integers(0, 2**32, N, dtype=np.uint32).view(np.float32)
uni = rng.uniform(-20, 20, N).astype(np.float32)
fns = dict(exp=np.exp, log=np.log, sin=np.sin, cos=np.cos, tanh=np.tanh, sqrt=np.sqrt, reciprocal=np.reciprocal)
print(f"torch {torch.__version__} cpu={torch.backends.cpu.get_cpu_capability()} N={N}")
print("op          eingabe   max_ulp  anteil!=0  klassenfehler(inf/nan)")
with np.errstate(all="ignore"):
    for n, f in fns.items():
        for lbl, x in (("alle_bits", bits), ("[-20,20]", uni)):
            r = getattr(torch, n)(torch.from_numpy(x)).numpy(); e = f(x.astype(np.float64)).astype(np.float32)
            print(f"{n:11s} {lbl:9s} {ulp(r, e)[0]:8d} {ulp(r, e)[1]:9.4f} {ulp(r, e)[2]:6d}")
    print("-- Sonderwerte")
    t = lambda *v: torch.tensor(v, dtype=torch.float32)
    nz, nan, inf = -0.0, float("nan"), float("inf")
    print("relu(-0,nan,-inf)", torch.relu(t(nz, nan, -inf)).tolist(), " relu 64x(-0) vektorpfad", set(map(str, torch.relu(torch.full((64,), nz)).tolist())))
    print("maximum(0,-0),(-0,0),(nan,1),(1,nan)", torch.maximum(t(0, nz, nan, 1), t(nz, 0, 1, nan)).tolist())
    print("amax([1,nan])", torch.amax(t(1, nan)).item(), " sum([])", torch.sum(torch.empty(0)).item(), " sum([-0,-0])", torch.sum(t(nz, nz)).item())
    try: print("amax([])", torch.amax(torch.empty(0)))
    except Exception as ex: print("amax([]) ->", type(ex).__name__, str(ex)[:90])
    print("softmax([1,nan])", torch.softmax(t(1, nan), 0).tolist(), " softmax([inf,1])", torch.softmax(t(inf, 1), 0).tolist(), " softmax([-inf,-inf])", torch.softmax(t(-inf, -inf), 0).tolist())
    print("-- Reduktion: |fehler| / (u * sum|x|), u=2^-24")
    for n in (1000, 10**6, 10**8):
        x = rng.standard_normal(n).astype(np.float32); s = x.astype(np.float64).sum(); a = np.abs(x.astype(np.float64)).sum()
        seq = np.cumsum(x, dtype=np.float32)[-1]
        print(f"n={n:>9d} torch={abs(torch.from_numpy(x).sum().item()-s)/(2**-24*a):.2e} sequentiell_f32={abs(float(seq)-s)/(2**-24*a):.2e}")
