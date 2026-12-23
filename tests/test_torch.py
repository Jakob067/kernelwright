"""torch.compile-Backend gegen PyTorch selbst.

Massstab sind die hergeleiteten Schranken (`kw judge`), keine eigenen Toleranzen. Fuer jeden erfassten
Graphen muessen Eager-PyTorch auf der CPU und die Kernel auf der GPU im Intervall liegen: das erste
prueft die Abbildung ATen -> Graph-IR, das zweite die Ausfuehrung.

    .venv/bin/python tests/test_torch.py            alles, braucht eine GPU
    .venv/bin/python tests/test_torch.py Mapping    nur die Abbildung, ohne GPU
"""
import copy
import gc
import re
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "crates/kw-python/python"))

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch._decomp import core_aten_decompositions
from torch._dynamo.backends.common import aot_autograd
from torch.utils._pytree import tree_leaves

import kernelwright as kw
from kernelwright.ops import TABLE, to_graph

FLOATS = (torch.float32, torch.float16, torch.bfloat16)


# --- Vergleich
def text(tensors):
    """data-Zeilen, bitgenau."""
    lines = []
    for i, t in enumerate(tensors):
        t = t.detach().cpu().reshape(-1)
        if t.dtype.is_floating_point:
            bits = t.view({2: torch.int16, 4: torch.int32}[t.element_size()]).tolist()
            mask = (1 << 8 * t.element_size()) - 1
            words = (f"bits({x & mask:#x})" for x in bits)
        else:
            words = (str(x).lower() for x in t.tolist())
        lines.append(" ".join([f"data {i}", *words]))
    return "\n".join(lines) + "\n"


def judge(graph, inputs, outputs, platform):
    """Prueft `outputs` gegen den Graphen; liefert (Elemente, unentscheidbare)."""
    with tempfile.TemporaryDirectory() as d:
        case, out = Path(d, "fall.txt"), Path(d, "ausgaben.txt")
        case.write_text(str(graph) + text(inputs))
        out.write_text(text(outputs))
        r = subprocess.run([ROOT / "target/release/kw", "judge", "--against", platform, case, out],
                           capture_output=True, text=True)
        if r.returncode != 0:
            kept = ROOT / "target/torch-fehler.txt"
            kept.write_text(case.read_text())
            raise AssertionError(f"{r.stdout}{r.stderr}Fall: {kept}")
    return tuple(int(x) for x in re.findall(r"(\d+) (?:Elemente|unentscheidbar)", r.stdout))


class Recorder:
    """Backend, das jeden Graphen mit seinen Eingaben und Ergebnissen festhaelt."""

    def __init__(self, compile):
        self.compile, self.calls, self.targets = compile, [], set()
        self.backend = aot_autograd(fw_compiler=kw.training, inference_compiler=self,
                                    decompositions=core_aten_decompositions())

    def __call__(self, gm, example_inputs):
        graph, _ = to_graph(gm)
        self.targets |= {n.target for n in gm.graph.nodes if n.op == "call_function"}
        run = self.compile(gm, example_inputs)

        def call(*args):
            got = run(*args)
            self.calls.append((graph, (*args, *graph.constants), [x for x in got if isinstance(x, torch.Tensor)]))
            return got
        return call


# --- Faelle: jede Funktion bekommt zwei 8x8-Tensoren und liefert einen neuen Tensor.
CASES = {
    "neg": lambda a, b: -a,
    "abs": lambda a, b: a.abs(),
    "exp": lambda a, b: a.exp(),
    "log": lambda a, b: a.log(),
    "sin": lambda a, b: a.sin(),
    "cos": lambda a, b: a.cos(),
    "tanh": lambda a, b: a.tanh(),
    "sqrt": lambda a, b: a.sqrt(),
    "reciprocal": lambda a, b: a.reciprocal(),
    "floor": lambda a, b: a.floor(),
    "add": lambda a, b: a + b,
    "add alpha": lambda a, b: torch.add(a, b, alpha=2),
    "sub alpha 0.1": lambda a, b: torch.sub(a, b, alpha=0.1),
    "add Zahl": lambda a, b: a + 0.1,
    "mul Zahl": lambda a, b: a * 0.1,
    "add Broadcast": lambda a, b: a + b[0] + b[:, :1],
    "sub": lambda a, b: a - b,
    "Zahl - x": lambda a, b: 1 - a,
    "mul": lambda a, b: a * b,
    "div": lambda a, b: a / b,
    "div Zahl": lambda a, b: a / 3,
    "div 0.1": lambda a, b: a / 0.1,
    "Zahl / x": lambda a, b: 0.1 / b,
    "fmod": lambda a, b: torch.fmod(a, b),
    "fmod Zahl": lambda a, b: torch.fmod(a, 0.3),
    "maximum": lambda a, b: torch.maximum(a, b),
    "minimum": lambda a, b: torch.minimum(a, b),
    "pow": lambda a, b: a ** b,
    "pow 2": lambda a, b: a ** 2,
    "pow 3": lambda a, b: a ** 3,
    "pow -2": lambda a, b: a ** -2,
    "pow 0.5": lambda a, b: a ** 0.5,
    "pow -0.5": lambda a, b: a ** -0.5,
    "pow -1": lambda a, b: a ** -1,
    "pow 0": lambda a, b: a ** 0,
    "pow 1.7": lambda a, b: a ** 1.7,
    "Zahl ** x": lambda a, b: 2 ** a,
    "eq": lambda a, b: a == b,
    "ne": lambda a, b: a != b,
    "lt": lambda a, b: a < b,
    "le": lambda a, b: a <= b,
    "gt": lambda a, b: a > b,
    "ge": lambda a, b: a >= b,
    "eq Zahl": lambda a, b: a == 1,
    "ne Zahl": lambda a, b: a != 1,
    "lt Zahl": lambda a, b: a < 0.1,
    "le Zahl": lambda a, b: a <= 0.1,
    "gt Zahl": lambda a, b: a > 0.1,
    "ge Zahl": lambda a, b: a >= 0.1,
    "and": lambda a, b: (a > 0) & (b > 0),
    "or": lambda a, b: (a > 0) | (b > 0),
    "not": lambda a, b: ~(a > 0),
    "logical_and": lambda a, b: torch.logical_and(a, b),
    "logical_or": lambda a, b: torch.logical_or(a, b),
    "logical_not": lambda a, b: torch.logical_not(a),
    "where": lambda a, b: torch.where(a > b, a, b),
    "where Zahl": lambda a, b: torch.where(a > 0, a, 0.5),
    "masked_fill": lambda a, b: a.masked_fill(b > 0, -1.0),
    "clamp": lambda a, b: a.clamp(-1, 1),
    "clamp min": lambda a, b: a.clamp(min=0.5),
    "clamp max": lambda a, b: a.clamp(max=0.5),
    "hardtanh": lambda a, b: F.hardtanh(a),
    "relu6": lambda a, b: F.relu6(a),
    "relu": lambda a, b: F.relu(a),
    "leaky_relu": lambda a, b: F.leaky_relu(a),
    "leaky_relu 0.3": lambda a, b: F.leaky_relu(a, 0.3),
    "sigmoid": lambda a, b: torch.sigmoid(a),
    "silu": lambda a, b: F.silu(a),
    "gelu": lambda a, b: F.gelu(a, approximate="tanh"),
    "dropout": lambda a, b: -F.dropout(a, 0.5, training=False),
    "sum": lambda a, b: a.sum(),
    "sum 1": lambda a, b: a.sum(1),
    "sum 0 keep": lambda a, b: a.sum(0, keepdim=True),
    "sum Bool": lambda a, b: (a > 0).sum(),
    "mean": lambda a, b: a.mean(),
    "mean -1": lambda a, b: a.mean(-1),
    "amax": lambda a, b: a.amax(1),
    "amax alle": lambda a, b: a.amax(),
    "amin": lambda a, b: a.amin(0, keepdim=True),
    "var": lambda a, b: a.var(-1),
    "var alle": lambda a, b: a.var(correction=0),
    "std": lambda a, b: a.std(0),
    "softmax": lambda a, b: F.softmax(a, -1),
    "softmax 0": lambda a, b: F.softmax(a, 0),
    "log_softmax": lambda a, b: F.log_softmax(a, -1),
    "softmax gross": lambda a, b: F.softmax(a * 100, -1),
    "log_softmax gross": lambda a, b: F.log_softmax(a * 100, -1),
    "layer_norm": lambda a, b: F.layer_norm(a, (8,)),
    "layer_norm affin": lambda a, b: F.layer_norm(a, (8,), b[0], b[1]),
    "layer_norm 2D": lambda a, b: F.layer_norm(a, (8, 8)),
    "mm": lambda a, b: a @ b,
    "bmm": lambda a, b: a.view(2, 4, 8) @ b.view(2, 8, 4),
    "mv": lambda a, b: a @ b[0],
    "addmm": lambda a, b: torch.addmm(b, a, b, beta=0.5, alpha=2),
    "addmm beta 0": lambda a, b: torch.addmm(b, a, b, beta=0),
    "linear 3D": lambda a, b: F.linear(a.view(2, 4, 8), b[:5], b[0, :5]),
    "conv2d": lambda a, b: F.conv2d(a.view(1, 1, 8, 8), b[:4].view(2, 1, 4, 4), b[4, :2], 2, 1),
    "conv2d Gruppen": lambda a, b: F.conv2d(a.view(2, 2, 4, 4), b[:2].view(4, 1, 2, 2), groups=2, dilation=2),
    "conv1d": lambda a, b: F.conv1d(a.view(2, 4, 8), b[:4, :3].reshape(4, 1, 3), b[4, :4], padding=2, groups=4),
    "batch_norm": lambda a, b: F.batch_norm(a, b[0], b[1].abs(), b[2], b[3]),
    "batch_norm 2D": lambda a, b: F.batch_norm(a.view(2, 2, 4, 4), b[0, :2], b[1, :2].abs()),
    "max_pool2d": lambda a, b: F.max_pool2d(a[None], 3, 2, 1),
    "max_pool2d ceil": lambda a, b: F.max_pool2d(a.view(2, 2, 4, 4), 3, 2, ceil_mode=True),
    "rsqrt": lambda a, b: a.rsqrt(),
    "log1p": lambda a, b: a.log1p(),
    "log1p klein": lambda a, b: (a * 1e-3).log1p(),
    "any": lambda a, b: (a > 1).any(),
    "any 1": lambda a, b: a.any(1),
    "any 0 1": lambda a, b: a.view(2, 4, 8).any((0, 1)),
    "cat": lambda a, b: torch.cat([a, b[:2], a[1:2]]),
    "cat -1": lambda a, b: torch.cat([a > 0, b < 0], -1),
    "stack": lambda a, b: torch.stack([a, b], 1),
    "split": lambda a, b: a.split([3, 5], 1)[1] - b[:, :5],
    "embedding": lambda a, b: F.embedding((a > 0).long() + 2, b),
    "index": lambda a, b: a[:, (b[0] > 0).long() - 1],
    "Konstante": lambda a, b: a + torch.arange(8, dtype=a.dtype, device=a.device).cumsum(0),
    "Konstante -0": lambda a, b: a * torch.full((8,), -0.0, dtype=a.dtype, device=a.device),
    "Maske": lambda a, b: a.masked_fill(torch.ones(8, 8, device=a.device).triu(1).bool(), -1.0),
    "attention": lambda a, b: F.scaled_dot_product_attention(a.view(1, 2, 4, 8), b.view(1, 2, 4, 8), a.view(1, 2, 4, 8), is_causal=True),
    "view": lambda a, b: -a.view(4, 16),
    "flatten": lambda a, b: -a.flatten(),
    "unsqueeze": lambda a, b: -a.unsqueeze(1),
    "squeeze": lambda a, b: -a[:1].squeeze(0),
    "detach": lambda a, b: -a.detach(),
    "expand": lambda a, b: -a[:, None].expand(8, 3, 8),
    "permute": lambda a, b: -a.view(2, 4, 8).permute(2, 0, -2),
    "transpose": lambda a, b: a.t() + a,
    "slice": lambda a, b: -a[1:7:2, -3:],
    # Fund an Mamba mit Laengen, die keine Zweierpotenz sind.
    "constant_pad_nd": lambda a, b: F.pad(a * b, (0, 3, 2, 0)) + 1,
    "constant_pad_nd, Wert": lambda a, b: F.pad(a * b, (1, 2), value=-1.5),
    "constant_pad_nd, negativ": lambda a, b: F.pad(a * b, (-2, 1, 1, -3), value=0.5),
    "select": lambda a, b: -a[-2],
    "Kopie": lambda a, b: a.clone(),
    "full": lambda a, b: a + torch.full((8,), 2.0, dtype=a.dtype, device=a.device),
    "ones_like": lambda a, b: a + torch.ones_like(a),
    "nach f16": lambda a, b: a.to(torch.float16) * 0.1,
    "nach bf16": lambda a, b: a.to(torch.bfloat16),
    "f16 + a": lambda a, b: a.to(torch.float16) + b,
    "nach f16, gleiches Geraet": lambda a, b: a.to(a.device, torch.float16),
    "nach Bool": lambda a, b: a.bool(),
    "Bool nach a": lambda a, b: (a > 0).to(a.dtype),
    "Bool * a": lambda a, b: (a > 0) * b,
}
# Wo CPU-Eager auf schmalen Typen ein schlechtes Orakel ist, gilt die f32-Rechnung, einmal gerundet:
# - f16 rechnet pow statt sqrt, also inf statt nan fuer -inf; MPS und die anderen Typen nehmen sqrt.
# - log_softmax liegt bis 3,1 ULP (f16) und 1,4 ULP (bf16) neben f64; MPS-Eager 0,5 ULP.
CPU_REFERENCE = {
    "pow 0.5": lambda a, b: (a.float() ** 0.5).to(a.dtype),
    "pow -0.5": lambda a, b: (a.float() ** -0.5).to(a.dtype),
    "log_softmax": lambda a, b: F.log_softmax(a.float(), -1).to(a.dtype),
    "log_softmax gross": lambda a, b: F.log_softmax((a * 100).float(), -1).to(a.dtype),
    "attention": lambda a, b: math_attention(a.view(1, 2, 4, 8), b.view(1, 2, 4, 8)),
}


def math_attention(a, b):
    """Zerlegt wie im erfassten Graphen; sonst nimmt die CPU einen Kernel, der anders rundet."""
    with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
        return F.scaled_dot_product_attention(a, b, a, is_causal=True)


# Erzeugt PyTorch nur, wenn die Tensoren auf MPS liegen; das prueft der GPU-Teil.
MPS_ONLY = {torch.ops.aten._scaled_dot_product_efficient_attention.default}
# Ganze Zahlen; b ist nie 0.
INTEGER_CASES = {
    "neg": lambda a, b: -a,
    "abs": lambda a, b: a.abs(),
    "add": lambda a, b: a + b,
    "mul Zahl": lambda a, b: a * 3,
    "sub": lambda a, b: 7 - a,
    "div": lambda a, b: a / b,
    "mal Kommazahl": lambda a, b: a * 0.5,
    "Vergleich mit Kommazahl": lambda a, b: a > 0.5,
    "minimum": lambda a, b: torch.minimum(a, b),
    "clamp": lambda a, b: a.clamp(-3, 3),
    "amin": lambda a, b: a.amin(1),
    "amax": lambda a, b: a.amax(0),
    "sum": lambda a, b: a.sum(1),
    "mean": lambda a, b: a.float().mean(),
    "relu": lambda a, b: F.relu(a),
    "nach i32": lambda a, b: a.to(torch.int32) + 1,
    "nach f16": lambda a, b: a.clamp(-9, 9).to(torch.float16),
    "exp": lambda a, b: torch.exp(a.clamp(-9, 9)),
}


def float_inputs(dtype):
    r = torch.Generator().manual_seed(0)
    yield "zufaellig", torch.randn(8, 8, generator=r).to(dtype), torch.randn(8, 8, generator=r).to(dtype)
    # Jedes Paar aus Sonderwerten.
    s = torch.tensor([0.0, -0.0, 1.0, -1.5, 3.0, float("inf"), -float("inf"), float("nan")], dtype=dtype)
    yield "Sonderwerte", s[:, None].expand(8, 8).contiguous(), s[None].expand(8, 8).contiguous()


def integer_inputs(dtype):
    r = torch.Generator().manual_seed(0)
    top = torch.iinfo(dtype)
    a = torch.randint(-10, 11, (8, 8), generator=r, dtype=dtype)
    a[0, :5] = torch.tensor([top.min, top.max, top.min + 1, 1 << 24, (1 << 24) + 1], dtype=dtype)
    a[1, :3] = top.max // 2  # die Summe passt nicht in den Typ
    b = torch.randint(1, 10, (8, 8), generator=r, dtype=dtype)
    yield "ganze Zahlen", a, b


class Case(unittest.TestCase):
    maxDiff = None

    def check_all(self, cases, dtypes, inputs, device):
        """Ein Graph mit allen Faellen als Ausgaben, je Datentyp einmal uebersetzt."""
        used = set()
        for dtype in dtypes:
            compile = (lambda gm, _: gm) if device == "cpu" else kw.inference
            recorder = Recorder(compile)
            f = torch.compile(lambda a, b: [f(a, b) for f in cases.values()], backend=recorder.backend)
            for name, a, b in inputs(dtype):
                with self.subTest(dtype=dtype, daten=name), torch.no_grad():
                    f(a.to(device), b.to(device))
                    self.assertEqual(len(recorder.calls), 1, "Graph zerfallen")
                    graph, args, got = recorder.calls.pop()
                    self.assertEqual(len(got), len(cases))
                    if device == "cpu":
                        got = [CPU_REFERENCE.get(name, g)(a, b) for name, g in cases.items()]
                    try:
                        judge(graph, args, got, "torch" if device == "cpu" else "metal")
                    except AssertionError as e:
                        i = int(re.search(r"Ausgabe (\d+)", str(e))[1])
                        raise AssertionError(f"{list(cases)[i]}: {e}") from None
            used |= recorder.targets
        return used


class Mapping(Case):
    """ATen -> Graph-IR, gegen Eager-PyTorch auf der CPU. Ohne GPU."""

    def test_every_table_entry(self):
        used = self.check_all(CASES, FLOATS, float_inputs, "cpu")
        used |= self.check_all(INTEGER_CASES, (torch.int64, torch.int32), integer_inputs, "cpu")
        missing = {t for t in TABLE if t not in used}
        self.assertEqual(missing, MPS_ONLY, "ungetestete Tabelleneintraege")


def mlp(dtype=torch.float32):
    torch.manual_seed(0)
    layers = [nn.Linear(784, 512), nn.LayerNorm(512), nn.ReLU(), nn.Linear(512, 256), nn.GELU("tanh"),
              nn.Dropout(0.1), nn.Linear(256, 10), nn.LogSoftmax(-1)]
    return nn.Sequential(*layers).eval().to(dtype)


class Gpu(Case):
    """Ausfuehrung ueber torch.compile(backend="kernelwright") auf MPS."""

    def setUp(self):
        torch._dynamo.reset()
        kw.counters.clear()

    def test_every_table_entry(self):
        used = self.check_all(CASES, FLOATS, float_inputs, "mps")
        self.assertLessEqual(MPS_ONLY, used)
        self.check_all(INTEGER_CASES, (torch.int64, torch.int32), integer_inputs, "mps")

    def test_accuracy_matches_eager(self):
        """Fehler gegen f64 je Operation hoechstens doppelt so gross wie der von Eager auf derselben GPU.

        Rundet eine Abbildung zu oft, weitet das ihre eigenen Schranken; `judge` merkt es nicht."""
        r = torch.Generator().manual_seed(1)
        pairs = [torch.randn(2, 8, 8, generator=r) for _ in range(48)]
        for dtype in FLOATS:
            f = self.compiled(lambda a, b: [f(a, b) for f in CASES.values()])
            got, eager, exact = ([[] for _ in CASES] for _ in range(3))
            for pair in pairs:
                a, b = pair.to(dtype)
                on_gpu = a.to("mps"), b.to("mps")
                rows = f(*on_gpu), [g(*on_gpu) for g in CASES.values()], [g(a.double(), b.double()) for g in CASES.values()]
                for store, row in zip((got, eager, exact), rows):
                    for values, y in zip(store, row):
                        values.append(y.cpu().double().reshape(-1))
            for name, *ys in zip(CASES, got, eager, exact):
                y, e, x = (torch.cat(v) for v in ys)
                finite = y.isfinite() & e.isfinite() & x.isfinite()
                y, e = ((v - x)[finite].norm().item() for v in (y, e))
                with self.subTest(dtype=dtype, fall=name):
                    self.assertGreater(finite.sum().item(), 0)
                    self.assertLessEqual(y, 2 * e)

    def test_mlp_end_to_end(self):
        """Gate B. Der Fehler gegen f64 darf hoechstens doppelt so gross sein wie der von Eager, gemessen
        am genaueren von CPU und MPS (D31). Intervalle taugen hier nicht, sie wachsen mit der Tiefe."""
        for dtype in FLOATS:
            with self.subTest(dtype=dtype), torch.no_grad():
                model, x = mlp(dtype), torch.randn(64, 784).to(dtype)
                exact = copy.deepcopy(model).double()(x.double())

                def error(y):
                    self.assertEqual((y.dtype, y.shape), (dtype, exact.shape))
                    return ((y.cpu().double() - exact).norm() / exact.norm()).item()
                cpu = error(model(x))
                model, x = model.to("mps"), x.to("mps")
                mps = error(model(x))
                got = error(torch.compile(model, backend="kernelwright")(x))
                print(f"MLP {dtype}: Fehler {got:.2e}, Eager MPS {mps:.2e}, Eager CPU {cpu:.2e}")
                self.assertLessEqual(got, 2 * min(cpu, mps))
        self.assertEqual(kw.counters["Graphen"], 3)
        self.assertEqual(kw.counters["kopierte Eingaben"], 0)

    def compiled(self, f):
        return torch.no_grad()(torch.compile(f, backend="kernelwright", dynamic=False))

    def test_inputs_with_offset_and_strides(self):
        x = torch.arange(24.0, device="mps").view(4, 6)
        f = self.compiled(lambda a: a * 2)
        self.assertEqual(f(x[1:3]).tolist(), (x[1:3] * 2).tolist())
        self.assertEqual(kw.counters["kopierte Eingaben"], 0)
        self.assertEqual(f(x.t()).tolist(), (x.t() * 2).tolist())
        self.assertEqual(kw.counters["kopierte Eingaben"], 1)
        for dtype in (torch.bool, torch.float16, torch.int64):
            y = x.reshape(-1).to(dtype)[1:4]  # Versatz von 1, 2 und 8 Byte
            self.assertEqual(self.compiled(lambda a: a.to(torch.float32) + 1)(y).tolist(), (y.float() + 1).tolist())

    def test_keeps_program_order_with_eager_operations(self):
        f = self.compiled(lambda a: a + 1)
        for size in (4, 1 << 20):
            x = torch.zeros(size, device="mps")
            for i in range(20):
                x.fill_(i)
                y = f(x)
                x.fill_(-1)  # laeuft auf der GPU erst nach dem Programm
                z = f(y)
                self.assertEqual((y.min().item(), y.max().item(), z.min().item()), (i + 1, i + 1, i + 2))

    def test_memory_survives_until_the_gpu_is_done(self):
        n = 1 << 22
        x = torch.ones(n, dtype=torch.int32, device="mps")
        results = []
        for i in range(8):
            f = self.compiled(lambda a, k=i: ((a * 3 + k) * 5 - a).sum())
            results.append(f(x * 1))
            del f
            torch._dynamo.reset()  # wirft Programm und Zwischenpuffer weg
            gc.collect()
            torch.empty(n, dtype=torch.int32, device="mps").fill_(7)
        self.assertEqual([r.item() for r in results], [((3 + i) * 5 - 1) * n for i in range(8)])

    def test_outputs_that_are_no_new_tensors(self):
        def f(a):
            b = a.exp()
            return a, b, b, b.view(-1), None, 3, a[0]
        x = torch.randn(2, 3, device="mps")
        a, b, c, d, none, three, row = self.compiled(f)(x)
        self.assertIsNone(none)
        self.assertEqual(three, 3)
        self.assertEqual(a.tolist(), x.tolist())
        self.assertEqual(row.tolist(), x[0].tolist())
        self.assertEqual(b.tolist(), c.tolist())
        self.assertEqual(b.view(-1).tolist(), d.tolist())

    def test_mutated_buffers(self):
        class Counting(nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("calls", torch.zeros(1))

            def forward(self, x):
                self.calls.add_(1)
                return x * self.calls

        m = Counting().to("mps")
        f = self.compiled(m)
        x = torch.ones(3, device="mps")
        self.assertEqual([f(x).tolist() for _ in range(3)], [[1] * 3, [2] * 3, [3] * 3])
        self.assertEqual(m.calls.item(), 3)

    def test_frozen_weights_follow_every_change(self):
        """Mit `freezing` wird Umgepacktes wiederverwendet, aber nie, nachdem sich ein Gewicht geaendert hat."""
        torch.manual_seed(0)
        model = nn.Sequential(nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.Conv2d(32, 8, 3))
        model = model.eval().to("mps")
        x = torch.randn(2, 3, 16, 16, device="mps")
        f = torch.no_grad()(torch.compile(model, backend="kernelwright", options={"freezing": True}))
        conv, norm = model[0], model[1]

        def swap():
            conv.weight = nn.Parameter(torch.randn_like(conv.weight))

        def set_data():
            conv.weight.data = torch.randn_like(conv.weight)

        def twice():  # der erste neue Tensor ist wieder frei, bevor der zweite seinen Speicher bekommt
            swap()
            swap()
        changes = {
            "nichts": lambda: None,
            "in place": lambda: conv.weight.mul_(-2),
            "Buffer": lambda: norm.running_mean.add_(0.5),
            "load_state_dict": lambda: model.load_state_dict({k: v * 1.5 for k, v in model.state_dict().items()}),
            "neuer Parameter": swap,
            "neue Daten": set_data,
            "zweimal neu": twice,
        }
        with torch.no_grad():
            for name, change in changes.items():
                with self.subTest(name):
                    before = f(x)
                    prepared = kw.counters["Vorbereitungen"]
                    change()
                    got, want = f(x), model(x)
                    self.assertLess((got - want).abs().max().item(), 1e-4 * want.abs().max().item())
                    if name == "nichts":
                        self.assertEqual(kw.counters["Vorbereitungen"], prepared)
                    else:
                        self.assertGreater((got - before).abs().max().item(), 1e-3 * want.abs().max().item())
                    self.assertEqual(f(x).tolist(), got.tolist())
        self.assertGreater(kw.counters["Vorbereitungen"], 5)

    def test_unknown_options_are_an_error(self):
        x = torch.ones(2, device="mps")
        self.refuses("Optionen unbekannt: freezin", lambda a: a + 1, x, options={"freezin": True})

    def test_found_plans_are_replayed(self):
        x = torch.linspace(0, 1, 4096, device="mps")
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "plans.txt"
            path.write_text("# Testgeraet\n\naufgabe\n%0 = input 0 : f32[4096]\n%1 = exp %0 : f32[4096]\n"
                            "return %1\nfund threads 512\n1.0e-6 threads 512\n2.0e-6\n")
            options = {"plans": str(path)}
            for f, missing in (lambda a: a.exp(), 0), (lambda a: a.sin(), 1):
                kw.counters.clear()
                got = torch.no_grad()(torch.compile(f, backend="kernelwright", options=options))(x)
                self.assertTrue(torch.allclose(got, f(x), rtol=1e-6, atol=1e-6))
                self.assertEqual(kw.counters["Kernelstarts je Aufruf"], 1)
                self.assertEqual(kw.counters["davon ohne gefundenen Plan"], missing)
            path.write_text("kein Geraet")
            self.refuses("Zeile '# GERAET' fehlt", lambda a: a + 1, x, options=options)

    def test_empty_tensors(self):
        f = self.compiled(lambda a: (a * 2, a.sum(0)))
        y, total = f(torch.empty(0, 3, device="mps"))
        self.assertEqual((tuple(y.shape), total.tolist()), ((0, 3), [0, 0, 0]))

    def test_threads_share_a_program(self):
        f = self.compiled(lambda a: (a.exp() + 1).log().sum(-1))
        inputs = [torch.full((64, 64), float(i), device="mps") for i in range(4)]
        expected = [f(x).tolist() for x in inputs]
        wrong = []

        def work(i):
            for _ in range(50):
                if f(inputs[i]).tolist() != expected[i]:
                    wrong.append(i)
        threads = [threading.Thread(target=work, args=(i,)) for i in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(wrong, [])

    def test_every_shape_gets_its_own_program(self):
        f = self.compiled(lambda a: a * 2)
        for n in (2, 3, 4):
            self.assertEqual(f(torch.ones(n, device="mps")).tolist(), [2] * n)
        self.assertEqual(kw.counters["Graphen"], 3)

    def refuses(self, message, f, *args, grad=False, **options):
        f = torch.compile(f, backend="kernelwright", **options)
        with torch.set_grad_enabled(grad), self.assertRaisesRegex(Exception, message):
            f(*args)

    def test_unsupported_is_a_clear_error(self):
        x = torch.ones(2, 3, device="mps")
        self.refuses(r"aten\.erf\.default \(2x\)", lambda a: a.erf() + (a + 1).erf(), x)
        self.refuses("approximate='tanh'", lambda a: F.gelu(a), x)
        self.refuses("Datentyp torch.uint8", lambda a: a + 1, x.to(torch.uint8))
        self.refuses("nur auf mps", lambda a: a + 1, x.cpu())
        self.refuses("nur auf mps", lambda a: (a + 1, torch.ones(3)), x)  # Eager liefert hier einen CPU-Tensor
        self.refuses("nur auf mps", lambda a: (a + 1).to("cpu"), x)
        self.refuses("nur Inferenz", nn.Linear(3, 3).to("mps"), x, grad=True)
        self.refuses("dynamic=False", lambda a: a + 1, x, dynamic=True)


if __name__ == "__main__":
    torch.manual_seed(0)
    unittest.main()
