"""Core-ATen -> Graph-IR. Was hier nicht steht, wird abgelehnt und nie still uebergangen."""
import math
import operator
from collections import Counter

import torch
from torch._subclasses.fake_tensor import unset_fake_temporarily

from . import _native

NAMES = {
    torch.bool: "bool", torch.int32: "i32", torch.int64: "i64",
    torch.float16: "f16", torch.bfloat16: "bf16", torch.float32: "f32",
}
DTYPES = {name: dtype for dtype, name in NAMES.items()}
NARROW = (torch.float16, torch.bfloat16)


class Unsupported(NotImplementedError):
    pass


def name_of(dtype):
    if dtype not in NAMES:
        raise Unsupported(f"Datentyp {dtype}")
    return NAMES[dtype]


class Graph(_native.Graph):
    """Graph-IR im Aufbau samt der Tensoren, die schon beim Uebersetzen feststehen."""

    def __init__(self):
        # CPU-Tensoren fuer die Eingaben, die auf die des FX-Graphen folgen.
        self.constants = []

    def tensor(self, t):
        """Lauter gleiche Werte werden ein Konstantenknoten, alles andere ein Puffer."""
        flat = t.reshape(-1)
        same = (flat == flat[:1]).all() and not (t.dtype.is_floating_point and (flat.signbit() != flat[:1].signbit()).any())
        if same:  # auch ohne Elemente
            return constant(self, flat[0].item() if len(flat) else 0, t.dtype).expand(t.shape)
        self.constants.append(t.contiguous())
        return Value(self, self.input(name_of(t.dtype), tuple(t.shape)))


class Value:
    """Knoten der Graph-IR. Ergaenzt, was ATen implizit macht: Broadcasting und Zahlen als Operanden."""

    def __init__(self, graph, id):
        self.graph, self.id = graph, id
        self.dtype, self.shape = DTYPES[graph.dtype(id)], tuple(graph.shape(id))

    def to(self, dtype):
        return self if dtype == self.dtype else Value(self.graph, self.graph.cast(self.id, name_of(dtype)))

    def reshape(self, shape):
        """Hoechstens eine -1 heisst wie in PyTorch: was uebrig bleibt."""
        known = math.prod(d for d in shape if d != -1)
        shape = tuple(math.prod(self.shape) // known if d == -1 else d for d in shape)
        return self if shape == self.shape else Value(self.graph, self.graph.reshape(self.id, shape))

    def expand(self, shape):
        shape = tuple(shape)
        x = self.reshape((1,) * (len(shape) - len(self.shape)) + self.shape)
        return x if shape == x.shape else Value(x.graph, x.graph.expand(x.id, shape))

    def pad(self, lo, hi, value):
        if not any(lo) and not any(hi):
            return self
        return Value(self.graph, self.graph.pad(self.id, list(lo), list(hi), number(value, self.dtype)))

    def window(self, axis, size, stride, dilation):
        """Achse N -> [Fenster, size]."""
        return Value(self.graph, self.graph.window(self.id, axis, size, stride, dilation))

    def op(self, name, *others):
        """Elementweise auf dem Datentyp von `self`, siehe `apply`."""
        return apply(self.graph, name, self.dtype, self, *others)

    def reduce(self, name, dims, keepdim=False):
        """`dims` leer oder None heisst alle Achsen, wie in ATen."""
        rank = len(self.shape)
        if rank == 0:
            return self
        axes = sorted(d % rank for d in dims) if dims else list(range(rank))
        kept = [1 if i in axes else n for i, n in enumerate(self.shape) if keepdim or i not in axes]
        return Value(self.graph, self.graph.reduce(name, self.id, axes)).reshape(kept)

    def sum(self, dims, keepdim=False):
        return self.reduce("reduce.sum", dims, keepdim)

    def count(self, dims):
        return math.prod(self.shape[d] for d in dims) if dims and self.shape else math.prod(self.shape)

    def mean(self, dims, keepdim=False):
        return self.sum(dims, keepdim) / self.count(dims)

    def wide(self):
        """Fuer Zusammengesetztes: f16 und bf16 rechnen in f32 und runden einmal, wie ATen selbst."""
        return self.to(torch.float32) if self.dtype in NARROW else self

    def __add__(self, x): return self.op("add", x)
    def __sub__(self, x): return self.op("sub", x)
    def __mul__(self, x): return self.op("mul", x)
    def __truediv__(self, x): return self.op("div", x)
    def __rsub__(self, x): return apply(self.graph, "sub", self.dtype, x, self)
    def __rtruediv__(self, x): return apply(self.graph, "div", self.dtype, x, self)
    def __neg__(self): return self.op("neg")
    __radd__, __rmul__ = __add__, __mul__


def number(x, dtype):
    return bool(x) if dtype == torch.bool else x


def constant(graph, x, dtype):
    return Value(graph, graph.constant(name_of(dtype), number(x, dtype)))


def apply(graph, name, dtype, *xs):
    """Elementweise Operation in `dtype`, mit Broadcasting. Python-Zahlen werden Konstanten.

    mul und div nehmen eine Zahl mit ihrem f32-Wert, auch wenn der Tensor f16 oder bf16 ist. Alle
    anderen Operationen runden sie vorher auf dessen Typ (gemessen, DECISIONS.md D32)."""
    inexact = [x for x in xs if not isinstance(x, Value) and torch.tensor(x, dtype=dtype).item() != x]
    if name in ("mul", "div") and dtype in NARROW and inexact:
        return apply(graph, name, torch.float32, *xs).to(dtype)
    return elementwise(name, *(value(graph, x, dtype) for x in xs))


def elementwise(name, *xs):
    shape = torch.broadcast_shapes(*(x.shape for x in xs))
    return Value(xs[0].graph, xs[0].graph.elementwise(name, [x.expand(shape).id for x in xs]))


def value(graph, x, dtype):
    return x.to(dtype) if isinstance(x, Value) else constant(graph, x, dtype)


# --- Tabelle. Jede Funktion bekommt den Graphen, das erwartete Ergebnis (Fake-Tensor) und die
# Argumente des ATen-Schemas. Den Datentyp des Ergebnisses stellt `to_graph` am Ende her, Operanden
# passt jede Funktion selbst an.
TABLE = {}


def lowers(*names):
    def register(f):
        for name in names:
            packet, overload = name.split(".")
            TABLE[getattr(getattr(torch.ops.aten, packet), overload)] = f
        return f
    return register


def unary(name):
    return lambda g, out, self: self.to(out.dtype).op(name)


lowers("rsqrt.default")(lambda g, out, self: 1 / self.to(out.dtype).wide().op("sqrt"))


@lowers("log1p.default")
def log1p(g, out, self):
    """log(u) * x / (u - 1) mit u = 1 + x: der Rundungsfehler von u kuerzt sich heraus (Kahan)."""
    x = self.to(out.dtype).wide()
    u = 1 + x
    y = elementwise("select", u.op("cmp.eq", 1), x, u.op("log") * (x / (u - 1)))
    return elementwise("select", u.op("cmp.eq", math.inf), u, y)


for aten, ir in {"abs": "abs", "neg": "neg", "exp": "exp", "log": "log", "sin": "sin", "cos": "cos", "tanh": "tanh",
                 "sqrt": "sqrt", "reciprocal": "recip", "floor": "floor"}.items():
    lowers(f"{aten}.default")(unary(ir))


def arithmetic(name):
    def lower(g, out, self, other, alpha=1):
        return apply(g, name, out.dtype, self, other if alpha == 1 else value(g, other, out.dtype) * alpha)
    return lower


lowers("add.Tensor")(arithmetic("add"))
lowers("sub.Tensor")(arithmetic("sub"))
lowers("mul.Tensor", "mul.Scalar")(arithmetic("mul"))
lowers("div.Tensor")(arithmetic("div"))
lowers("fmod.Tensor", "fmod.Scalar")(arithmetic("rem"))
lowers("maximum.default")(arithmetic("max"))


def minimum(a, b):
    # -x laeuft bei der kleinsten ganzen Zahl ueber, -1 - x nicht.
    flip = (lambda x: -x) if a.dtype.is_floating_point else (lambda x: -1 - x)
    return flip(flip(a).op("max", flip(value(a.graph, b, a.dtype))))


lowers("minimum.default")(lambda g, out, self, other: minimum(self.to(out.dtype), other.to(out.dtype)))


@lowers("pow.Tensor_Scalar", "pow.Tensor_Tensor", "pow.Scalar")
def power(g, out, self, exponent):
    if isinstance(self, Value) and not isinstance(exponent, Value):
        x = self.to(out.dtype).wide()
        # Dieselben Sonderfaelle wie ATen: sqrt(-inf) ist nan, pow(-inf, 0.5) dagegen inf.
        special = {0.5: lambda: x.op("sqrt"), -0.5: lambda: 1 / x.op("sqrt"), 2: lambda: x * x,
                   3: lambda: x * x * x, -1: lambda: 1 / x, -2: lambda: 1 / (x * x)}
        if exponent in special:
            return special[exponent]()
    return apply(g, "pow", out.dtype, self, exponent)


def logical(name):
    return lambda g, out, *xs: apply(g, name, torch.bool, *xs)


def only_bool(lower):
    def checked(g, out, *xs):
        if out.dtype != torch.bool:
            raise Unsupported(f"auf {out.dtype}")
        return lower(g, out, *xs)
    return checked


lowers("logical_and.default")(logical("and"))
lowers("logical_or.default")(logical("or"))
lowers("logical_not.default")(logical("not"))
lowers("bitwise_and.Tensor")(only_bool(logical("and")))
lowers("bitwise_or.Tensor")(only_bool(logical("or")))
lowers("bitwise_not.default")(only_bool(logical("not")))


def compare(name, swap=False):
    def lower(g, out, self, other):
        # Zahlen und 0-dimensionale Tensoren zaehlen bei der Typanpassung schwaecher.
        meta = [torch.empty(x.shape, dtype=x.dtype, device="meta") if isinstance(x, Value) else x for x in (self, other)]
        a, b = (other, self) if swap else (self, other)
        return apply(g, name, torch.result_type(*meta), a, b)
    return lower


for aten, (ir, swap) in {"eq": ("cmp.eq", False), "ne": ("cmp.ne", False), "lt": ("cmp.lt", False),
                         "le": ("cmp.le", False), "gt": ("cmp.lt", True), "ge": ("cmp.le", True)}.items():
    lowers(f"{aten}.Tensor", f"{aten}.Scalar")(compare(ir, swap))


@lowers("where.self")
def where(g, out, condition, self, other):
    return elementwise("select", condition.to(torch.bool), self.to(out.dtype), other.to(out.dtype))


@lowers("clamp.default")
def clamp(g, out, self, min=None, max=None):
    x = self.to(out.dtype)
    x = x if min is None else x.op("max", min)
    return x if max is None else minimum(x, max)


lowers("hardtanh.default")(lambda g, out, self, min_val=-1, max_val=1: clamp(g, out, self, min_val, max_val))
lowers("relu.default")(lambda g, out, self: self.op("max", 0))


@lowers("leaky_relu.default")
def leaky_relu(g, out, self, negative_slope=0.01):
    return elementwise("select", self.op("cmp.lt", 0), self * negative_slope, self)


@lowers("sigmoid.default")
def sigmoid(g, out, self):
    return 1 / (1 + (-self.to(out.dtype).wide()).op("exp"))


@lowers("gelu.default")
def gelu(g, out, self, approximate="none"):
    if approximate != "tanh":
        raise Unsupported("nur approximate='tanh'; die exakte Form braucht erf")
    x = self.wide()
    return 0.5 * x * (1 + (math.sqrt(2 / math.pi) * (x + 0.044715 * (x * x * x))).op("tanh"))


# --- Reduktionen und Normalisierung
@lowers("sum.dim_IntList")
def total(g, out, self, dim=None, keepdim=False, dtype=None):
    return self.to(out.dtype).sum(dim, keepdim)


@lowers("mean.dim", "mean.default")
def mean(g, out, self, dim=None, keepdim=False, dtype=None):
    return self.to(out.dtype).wide().mean(dim, keepdim)


@lowers("any.default", "any.dim", "any.dims")
def any_(g, out, self, dim=None, keepdim=False):
    dims = [dim] if type(dim) is int else dim
    return self.to(torch.bool).to(torch.int32).reduce("reduce.max", dims, keepdim)


@lowers("amax.default")
def amax(g, out, self, dim=None, keepdim=False):
    return self.reduce("reduce.max", dim, keepdim)


@lowers("amin.default")
def amin(g, out, self, dim=None, keepdim=False):
    flip = (lambda x: -x) if self.dtype.is_floating_point else (lambda x: -1 - x)
    return flip(flip(self).reduce("reduce.max", dim, keepdim))


@lowers("var.correction")
def var(g, out, self, dim=None, correction=1, keepdim=False):
    x = self.wide()
    centered = x - x.mean(dim, keepdim=True)
    return (centered * centered).sum(dim, keepdim) / max(x.count(dim) - correction, 0)


@lowers("_softmax.default")
def softmax(g, out, self, dim, half_to_float):
    x = self.wide()
    e = (x - x.reduce("reduce.max", [dim], True)).op("exp")
    return e / e.sum([dim], True)


@lowers("_log_softmax.default")
def log_softmax(g, out, self, dim, half_to_float):
    x = self.wide()
    x = x - x.reduce("reduce.max", [dim], True)
    return x - x.op("exp").sum([dim], True).op("log")


@lowers("native_layer_norm.default")
def layer_norm(g, out, input, normalized_shape, weight, bias, eps):
    x = input.wide()
    dims = list(range(-len(normalized_shape), 0))
    mean = x.mean(dims, True)
    centered = x - mean
    scale = 1 / ((centered * centered).mean(dims, True) + eps).op("sqrt")
    y = centered * scale
    y = y if weight is None else y * weight.wide()
    y = y if bias is None else y + bias.wide()
    return y, mean, scale


@lowers("_native_batch_norm_legit_no_training.default")
def batch_norm(g, out, input, weight, bias, running_mean, running_var, momentum, eps):
    """x * scale + shift wie PyTorch auf der CPU; beides haengt nur vom Kanal ab."""
    x = input.wide()
    scale = 1 / (running_var.wide() + eps).op("sqrt")
    scale = scale if weight is None else scale * weight.wide()
    shift = -(running_mean.wide() * scale)
    shift = shift if bias is None else bias.wide() + shift
    per_channel = lambda v: v.reshape((-1,) + (1,) * (len(x.shape) - 2))
    return x * per_channel(scale) + per_channel(shift), None, None


# --- Matrixprodukte, Faltung, Pooling
def matmul(a, b):
    return Value(a.graph, a.graph.matmul(a.id, b.id))


lowers("mm.default", "bmm.default")(lambda g, out, self, mat2: matmul(self, mat2))


@lowers("addmm.default")
def addmm(g, out, self, mat1, mat2, beta=1, alpha=1):
    product = matmul(mat1, mat2)
    product = product if alpha == 1 else product * alpha
    if beta == 0:  # laut Doku wird `self` dann nicht gelesen, auch kein NaN
        return product
    return product + (self if beta == 1 else self * beta)


@lowers("_scaled_dot_product_efficient_attention.default")
def attention(g, out, query, key, value, attn_bias, compute_log_sumexp, dropout_p=0.0, is_causal=False, scale=None):
    """So fasst PyTorch `scaled_dot_product_attention` auf MPS. Zwischen den Schritten wird nicht gerundet."""
    if dropout_p:
        raise Unsupported("Dropout")
    q, k, v = (x.wide() for x in (query, key, value))
    order = [*range(len(k.shape) - 2), len(k.shape) - 1, len(k.shape) - 2]
    scores = matmul(q, permute(g, None, k, order)) * (scale or 1 / math.sqrt(q.shape[-1]))
    if is_causal:
        past = g.tensor(torch.ones(scores.shape[-2:], dtype=torch.bool).tril())
        scores = elementwise("select", past, scores, constant(g, -math.inf, scores.dtype))
    if attn_bias is not None:
        scores = scores + attn_bias.wide()
    return matmul(softmax(g, None, scores, -1, False), v), None, None, None


def per_axis(x, rank):
    """ATen erlaubt eine Zahl fuer alle Achsen."""
    x = [x] if type(x) is int else list(x)
    return x * rank if len(x) == 1 else x


@lowers("convolution.default")
def convolution(g, out, input, weight, bias, stride, padding, dilation, transposed, output_padding, groups):
    rank = len(input.shape) - 2
    if transposed or rank not in (1, 2):
        raise Unsupported("transponiert" if transposed else f"{rank} raeumliche Achsen")
    stride, padding, dilation = (per_axis(v, rank) for v in (stride, padding, dilation))
    x = input.pad([0, 0, *padding], [0, 0, *padding], 0)
    if rank == 1:  # eine Achse der Laenge 1 davor
        x, weight = (v.reshape((*v.shape[:2], 1, v.shape[2])) for v in (x, weight))
        stride, dilation = [1, *stride], [1, *dilation]
    y = Value(g, g.conv2d(x.id, weight.id, stride, dilation, groups)).reshape(out.shape)
    return y if bias is None else y + bias.reshape((-1,) + (1,) * rank)


@lowers("max_pool2d_with_indices.default")
def max_pool2d(g, out, self, kernel_size, stride=(), padding=0, dilation=1, ceil_mode=False):
    x, batched = self, len(self.shape) == 4
    x = x if batched else x.reshape((1, *x.shape))
    size, padding, dilation = (per_axis(v, 2) for v in (kernel_size, padding, dilation))
    stride = per_axis(stride, 2) if stride else size
    # Mit ceil_mode ragt das letzte Fenster ueber den Rand hinaus; die Zielform kennt der Fake-Tensor.
    end = [(n - 1) * s + d * (k - 1) + 1 for n, s, d, k in zip(out[0].shape[-2:], stride, dilation, size)]
    after = [max(e - lo - n, 0) for e, lo, n in zip(end, padding, x.shape[2:])]
    lowest = -math.inf if x.dtype.is_floating_point else torch.iinfo(x.dtype).min
    x = x.pad([0, 0, *padding], [0, 0, *after], lowest)
    x = x.window(2, size[0], stride[0], dilation[0]).window(4, size[1], stride[1], dilation[1])
    return x.reduce("reduce.max", [3, 5]).reshape(out[0].shape), None


# --- Umformungen. Die Zielform kennt der Fake-Tensor.
lowers("view.default", "unsqueeze.default", "squeeze.dims")(lambda g, out, self, *_: self.reshape(out.shape))
lowers("expand.default")(lambda g, out, self, *_: self.expand(out.shape))
lowers("clone.default", "alias.default")(lambda g, out, self, memory_format=None: self)


@lowers("permute.default")
def permute(g, out, self, dims):
    return Value(g, g.permute(self.id, [d % len(self.shape) for d in dims]))


@lowers("slice.Tensor")
def slice_(g, out, self, dim=0, start=None, end=None, step=1):
    dim %= len(self.shape)
    taken = range(self.shape[dim])[slice(start, end, step)]
    starts, steps = [0] * len(self.shape), [1] * len(self.shape)
    starts[dim], steps[dim] = taken.start, step
    return Value(g, g.slice(self.id, starts, list(out.shape), steps))


@lowers("constant_pad_nd.default")
def constant_pad(g, out, self, pad, value=0):
    """`pad` nennt Paare (davor, dahinter) ab der letzten Achse; negative Werte schneiden ab."""
    lo, hi = [0] * len(self.shape), [0] * len(self.shape)
    for i in range(0, len(pad), 2):
        lo[-1 - i // 2], hi[-1 - i // 2] = pad[i], pad[i + 1]
    x = self
    if min(pad, default=0) < 0:
        cut = [max(-n, 0) for n in lo]
        kept = [n - a - max(-b, 0) for n, a, b in zip(self.shape, cut, hi)]
        x = Value(g, g.slice(self.id, cut, kept, [1] * len(kept)))
    return x.pad([max(n, 0) for n in lo], [max(n, 0) for n in hi], value)


@lowers("select.int")
def select(g, out, self, dim, index):
    dim %= len(self.shape)
    index %= self.shape[dim]
    kept = [1 if i == dim else n for i, n in enumerate(self.shape)]
    starts = [index if i == dim else 0 for i in range(len(kept))]
    return Value(g, g.slice(self.id, starts, kept, [1] * len(kept))).reshape(out.shape)


@lowers("split_with_sizes.default")
def split_with_sizes(g, out, self, split_sizes, dim=0):
    ends = [sum(split_sizes[:i + 1]) for i in range(len(split_sizes))]
    return [slice_(g, o, self, dim, end - n, end) for o, n, end in zip(out, split_sizes, ends)]


@lowers("cat.default")
def cat(g, out, tensors, dim=0):
    """Jeder Teil auf volle Laenge aufgefuellt, dann nach dem Index ausgewaehlt: keine Rechnung auf den
    Werten, also bleiben -0.0 und NaN erhalten."""
    dim %= len(out.shape)
    result, at = None, 0
    for t in tensors:
        if t.shape == (0,) and len(out.shape) > 1:  # laut Doku erlaubt und ohne Wirkung
            continue
        lo, hi = [0] * len(out.shape), [0] * len(out.shape)
        lo[dim], hi[dim] = at, out.shape[dim] - at - t.shape[dim]
        at += t.shape[dim]
        x = t.to(out.dtype).pad(lo, hi, 0)
        inside = lambda: constant(g, True, torch.bool).expand(t.shape).pad(lo, hi, False)
        result = x if result is None else elementwise("select", inside(), x, result)
    return result


# --- Zugriff ueber Tabellen
def gather(g, data, axis, index):
    return Value(g, g.gather(data.id, axis, index.id))


lowers("embedding.default")(lambda g, out, weight, indices, *_: gather(g, weight, 0, indices))


@lowers("index.Tensor")
def index(g, out, self, indices):
    used = [(axis, i) for axis, i in enumerate(indices) if i is not None]
    if len(used) != 1 or used[0][1].dtype == torch.bool:
        raise Unsupported("nur ein Index, und der mit ganzen Zahlen")
    axis, i = used[0]
    return gather(g, self, axis, elementwise("select", i.op("cmp.lt", 0), i + self.shape[axis], i))


# --- Konstanten und Typen. `out` traegt Datentyp und Form schon.
lowers("full_like.default")(
    lambda g, out, self, fill_value, **_: constant(g, fill_value, out.dtype).expand(out.shape))


@lowers("_to_copy.default")
def to_copy(g, out, self, **_):
    # Ein Geraetewechsel im Inneren ist nicht beobachtbar; Ein- und Ausgaben prueft `inference`.
    return self.to(out.dtype)


def deterministic(target):
    """Darf PyTorch das beim Uebersetzen einmal ausrechnen, statt bei jedem Aufruf?"""
    if not isinstance(target, torch._ops.OpOverload) or target._schema.is_mutable:
        return False
    return torch.Tag.nondeterministic_seeded not in target.tags and not target._schema.name.startswith("aten::empty")


def evaluate(n, values):
    """Knoten, der nur von Konstanten abhaengt (Positionen, Masken): PyTorch rechnet ihn auf der CPU aus."""
    args, kwargs = (torch.fx.node.map_arg(a, values.__getitem__) for a in (n.args, n.kwargs))
    if "device" in kwargs:
        kwargs = {**kwargs, "device": "cpu"}
    return n.target(*args, **kwargs)


def to_graph(gm):
    # torch.compile uebersetzt mit FakeTensors. Ein Zugriff auf Werte waere dort ein Fehler, den Dynamo
    # verschluckt: Der Rest des Modells liefe still in Eager.
    with unset_fake_temporarily():
        return convert(gm)


def convert(gm):
    """FX-Graph aus AOTAutograd -> (Graph-IR, Ausgaben). Eine Ausgabe ist die Nummer eines
    IR-Ergebnisses oder, in einem Tupel verpackt, ein Wert, der kein Tensor ist."""
    nodes, constant_nodes = list(gm.graph.nodes), set()
    for n in nodes:
        foldable = n.target is operator.getitem or n.op == "call_function" and deterministic(n.target)
        if foldable and constant_nodes.issuperset(n.all_input_nodes):
            constant_nodes.add(n)
    known = lambda n: n in constant_nodes or n.target in TABLE or n.target is operator.getitem
    missing = Counter(str(n.target) for n in nodes if n.op == "call_function" and not known(n))
    missing.update(f"{n.op} {n.target}" for n in nodes if n.op not in ("placeholder", "call_function", "output"))
    if missing:
        raise Unsupported("nicht unterstuetzt: " + ", ".join(f"{t} ({k}x)" for t, k in missing.most_common()))
    graph, values, folded = Graph(), {}, {}
    for n in (n for n in nodes if n.op == "placeholder"):
        out = n.meta.get("val")
        if not isinstance(out, torch.Tensor) or not all(type(d) is int for d in out.shape):
            raise Unsupported(f"Eingabe {n} hat keine feste Form: torch.compile(..., dynamic=False) verwenden")
        values[n] = Value(graph, graph.input(name_of(out.dtype), tuple(out.shape)))

    def use(n):
        """Wert eines Knotens; eine Konstante kommt erst in den Graphen, wenn sie jemand braucht."""
        if n not in values:
            values[n] = graph.tensor(folded[n])
        return values[n]

    for n in (n for n in nodes if n.op == "call_function"):
        if n in constant_nodes:
            folded[n] = evaluate(n, folded)
        else:
            values[n] = lower(graph, n, n.meta.get("val"), use)
    results = gm.graph.output_node().args[0]
    tensors = [r for r in results if isinstance(r, torch.fx.Node)]
    graph.set_outputs([use(r).id for r in tensors])
    numbers = iter(range(len(tensors)))
    return graph, [next(numbers) if isinstance(r, torch.fx.Node) else (r,) for r in results]


def lower(graph, n, out, use):
    args, kwargs = (torch.fx.node.map_arg(a, use) for a in (n.args, n.kwargs))
    try:
        if n.target is operator.getitem:
            if args[0][args[1]] is None:
                raise Unsupported("dieses Ergebnis berechnet kernelwright nicht")
            return args[0][args[1]]
        result = TABLE[n.target](graph, out, *args, **kwargs)
    except (Unsupported, TypeError, ValueError) as e:
        raise Unsupported(f"{n.format_node()}: {e}") from e
    single = isinstance(out, torch.Tensor)
    pairs = [(result, out)] if single else list(zip(result, out))
    done = tuple(r and r.to(o.dtype) for r, o in pairs)
    for r, (_, o) in zip(done, pairs):
        if r is not None and r.shape != tuple(o.shape):
            raise AssertionError(f"{n.format_node()}: Form {r.shape} statt {tuple(o.shape)}")
    return done[0] if single else done
