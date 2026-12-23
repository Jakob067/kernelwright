import numpy as np, torch
def key(a):
    i = a.view(np.int32).astype(np.int64); return np.where(i < 0, -(i & 0x7fffffff), i)
def ulp(x, y):
    fin = np.isfinite(x) & np.isfinite(y)
    cls = np.count_nonzero(~fin & ~((np.isnan(x) & np.isnan(y)) | (x == y)))
    return dict(max_ulp=int(np.abs(key(x) - key(y))[fin].max()), klassenfehler=int(cls))
def special_ties():
    for n in (1, 7, 8, 64, 67):
        z, m = torch.zeros(n), torch.full((n,), -0.0)
        s = lambda t: "".join("-" if v else "+" for v in torch.signbit(t).tolist())
        print(f"n={n}: maximum(0,-0)={set(s(torch.maximum(z, m)))} maximum(-0,0)={set(s(torch.maximum(m, z)))} sum(-0)={s(m.sum()[None])} sum(-0 ueber Achse der Groesse 1)={set(s(m[:, None].sum(1)))}")
