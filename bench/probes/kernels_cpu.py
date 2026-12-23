"""Prueft docs/design/kernels/*.cu ueber den CPU-Shim gegen torch (CPU)."""
import ctypes, subprocess, pathlib, numpy as np, torch
R = pathlib.Path(__file__).resolve().parents[2]; so = R / "target/design/shim.so"; so.parent.mkdir(parents=True, exist_ok=True)
subprocess.run(["g++", "-std=c++20", "-O1", "-ffp-contract=off", "-Wno-unknown-pragmas", "-shared", "-fPIC", "-pthread",
                str(R / "docs/design/kernels/shim.cpp"), "-o", str(so)], check=True)
L = ctypes.CDLL(str(so)); P = lambda a: a.ctypes.data_as(ctypes.c_void_p)
g = torch.Generator().manual_seed(0)
a, b, c = (torch.randn(512, 1024, generator=g) for _ in range(3))
a[0, :4] = torch.tensor([float("nan"), float("inf"), 0.0, -0.0]); b[0, :4] = torch.tensor([1.0, 0.0, 1.0, 1.0]); c[0, :4] = torch.tensor([0, 0, 0, -0.0])
y = np.empty((512, 1024), np.float32); L.run_relu(P(a.numpy()), P(b.numpy()), P(c.numpy()), P(y))
r = torch.relu(a * b + c).numpy()
same = (y.view(np.int32) == r.view(np.int32)) | (np.isnan(y) & np.isnan(r))
print("relu: abweichende Elemente (bitweise, NaN==NaN):", int((~same).sum()), "von", y.size); assert same.all()
x = torch.randn(64, 1000, generator=g) * 5
x[1, 7] = float("nan"); x[2, 999] = float("inf"); x[3] = -float("inf"); x[4, 500] = -float("inf"); x[5, 249:251] = 80
y = np.empty((64, 1000), np.float32); L.run_softmax(P(x.numpy()), P(y))
r = torch.softmax(x.double(), 1).numpy()
assert (np.isnan(y) == np.isnan(r)).all(); ok = ~np.isnan(r) & (r > 1.2e-38)
rel = np.abs(y - r)[ok] / r[ok]
print(f"softmax: NaN-Muster gleich ({int(np.isnan(r).sum())} NaN), max. rel. Fehler gegen f64 = {rel.max():.2e}"); assert rel.max() < 1000 * 2**-24
