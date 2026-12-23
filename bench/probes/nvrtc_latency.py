"""Risiko-Sonde: NVRTC-Latenz Quelltext -> CUBIN je Variante (keine GPU noetig).
Aufruf: python bench/probes/nvrtc_latency.py [arch]"""
import ctypes as C, glob, os, pathlib, statistics as S, sys, time
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
R = pathlib.Path(__file__).resolve().parents[2]; K = R / "docs/design/kernels"
import torch  # nur fuer den Pfad der mitgelieferten NVRTC
SO = glob.glob(str(pathlib.Path(torch.__file__).parents[1] / "nvidia/cu13/lib/libnvrtc.so.*"))[0]
ARCH = sys.argv[1] if len(sys.argv) > 1 else "sm_90"
def compile_(args):
    src, name, opts = args
    N = C.CDLL(SO); p = C.c_void_p(); t = time.perf_counter()
    assert N.nvrtcCreateProgram(C.byref(p), src, name, 0, None, None) == 0
    o = [f"--gpu-architecture={ARCH}".encode(), b"--fmad=false", b"--ftz=false", b"--prec-div=true", b"--prec-sqrt=true", *opts]
    rc = N.nvrtcCompileProgram(p, len(o), (C.c_char_p * len(o))(*o))
    n = C.c_size_t(); N.nvrtcGetProgramLogSize(p, C.byref(n)); log = C.create_string_buffer(n.value); N.nvrtcGetProgramLog(p, log)
    if rc: raise RuntimeError(f"{name} {opts} rc={rc}\n{log.value.decode()}")
    N.nvrtcGetCUBINSize(p, C.byref(n)); sz = n.value; N.nvrtcDestroyProgram(C.byref(p))
    return time.perf_counter() - t, sz, log.value.decode().strip()
if __name__ == "__main__":
    N = C.CDLL(SO); a, b = C.c_int(), C.c_int(); N.nvrtcVersion(C.byref(a), C.byref(b)); print(f"NVRTC {a.value}.{b.value} arch={ARCH}")
    k = C.c_int(); N.nvrtcGetNumSupportedArchs(C.byref(k)); arr = (C.c_int * k.value)(); N.nvrtcGetSupportedArchs(arr); print("Architekturen:", list(arr))
    relu, soft = (K / "relu_sched.cu").read_bytes(), (K / "softmax_sched.cu").read_bytes()
    compile_((relu, b"warm", []))
    for nm, s in (("relu_sched", relu), ("softmax_sched", soft)):
        for lbl, extra in (("standard", []), ("--minimal", [b"--minimal"])):
            r = [compile_((s, nm.encode(), extra)) for _ in range(10)]
            print(f"{nm:14s} {lbl:10s} median {S.median(x[0] for x in r)*1e3:6.1f} ms  min {min(x[0] for x in r)*1e3:6.1f}  max {max(x[0] for x in r)*1e3:6.1f}  cubin {r[0][1]} B  log={r[0][2]!r}")
    var = [(soft, b"softmax", [b"--minimal", f"-DKW_T={T}".encode(), f"-DKW_U={1000//T}".encode()]) for T in (1000, 500, 250, 200, 125, 100, 50, 40)]
    print("T x U   :", "  ".join(f"{T}x{1000//T}:{compile_(v)[0]*1e3:.0f}ms" for T, v in zip((1000, 500, 250, 200, 125, 100, 50, 40), var)))
    for w in (1, 4):
        with ProcessPoolExecutor(w, mp_context=mp.get_context("spawn")) as ex:
            list(ex.map(compile_, var[:w] * 2)); t = time.perf_counter(); list(ex.map(compile_, var * 5)); d = time.perf_counter() - t
        print(f"Durchsatz {w} Prozess(e): {40/d:.1f} Varianten/s")
