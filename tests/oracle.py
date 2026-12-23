"""PyTorch-Orakel fuer die Graph-IR. Liest Graphen in Textform und rechnet sie mit torch (CPU).

Eigenstaendiger Parser und eigene Semantik: nichts hiervon ist aus dem Rust-Code abgeleitet, sonst
wuerde ein Fehler in Printer oder Interpreter auf beiden Seiten gleich auftreten.
Protokoll: crates/kw-cli/src/oracle.rs.
"""
import re
import struct
import sys

import torch
import torch.nn.functional as F

DTYPES = {
    "bool": torch.bool, "i32": torch.int32, "i64": torch.int64,
    "f16": torch.float16, "bf16": torch.bfloat16, "f32": torch.float32,
}
UNARY = {
    "neg": torch.neg, "abs": torch.abs, "exp": torch.exp, "log": torch.log, "sin": torch.sin,
    "cos": torch.cos, "tanh": torch.tanh, "sqrt": torch.sqrt, "recip": torch.reciprocal,
    "floor": torch.floor, "not": torch.logical_not,
}
BINARY = {
    "add": torch.add, "sub": torch.sub, "mul": torch.mul, "div": torch.div, "pow": torch.pow,
    "max": torch.maximum, "and": torch.logical_and, "or": torch.logical_or,
    # f32-fmod liefert NaN, sobald |a/b| ueberlaeuft (DECISIONS.md, D12)
    "rem": lambda a, b: torch.fmod(a.double(), b.double()).to(a.dtype),
    "cmp.eq": torch.eq, "cmp.ne": torch.ne, "cmp.lt": torch.lt, "cmp.le": torch.le,
}
LINE = re.compile(r"%(\d+) = (\S+)(.*) : (\w+)\[(.*)\]$")
ATTR = re.compile(r"(\w+)=(\[[^\]]*\]|\S+)")


def ints(s):
    return [int(x) for x in s.strip("[]").split(",") if x.strip()]


def scalar(s, dtype):
    if s.startswith("bits("):
        n = int(s[5:-1], 16)
        if dtype == torch.float32:
            return torch.frombuffer(bytearray(struct.pack("<I", n)), dtype=dtype)[0]
        return torch.frombuffer(bytearray(struct.pack("<H", n)), dtype=dtype)[0]
    if dtype == torch.bool:
        return torch.tensor(s == "true")
    return torch.tensor(float(s) if dtype.is_floating_point else int(s), dtype=dtype)


def evaluate(text, inputs):
    vals = []
    for line in text.splitlines():
        if line.startswith("return"):
            return [vals[int(i)] for i in re.findall(r"%(\d+)", line)]
        m = LINE.match(line)
        if not m:
            raise ValueError(f"unlesbar: {line!r}")
        _, op, rest, dt, shape = m.groups()
        dt, shape = DTYPES[dt], ints(shape)
        at = dict(ATTR.findall(rest))
        x = [vals[int(i)] for i in re.findall(r"%(\d+)", rest)]
        if op == "input":
            r = inputs[int(rest)]
        elif op == "const":
            r = scalar(rest.strip(), dt)
        elif op in UNARY:
            r = UNARY[op](*x)
        elif op in BINARY:
            r = BINARY[op](*x)
        elif op == "select":
            r = torch.where(*x)
        elif op == "cast":
            r = x[0].to(dt)
        elif op == "reduce.sum":
            r = torch.sum(x[0], dim=ints(at["axes"]), dtype=dt)
        elif op == "reduce.max":
            r = torch.amax(x[0], dim=ints(at["axes"]))
        elif op == "reshape":
            r = x[0].reshape(shape)
        elif op == "expand":
            r = x[0].expand(shape)
        elif op == "permute":
            r = x[0].permute(ints(at["perm"]))
        elif op == "pad":
            r = torch.empty(shape, dtype=dt)
            r[...] = scalar(at["value"], dt)
            r[tuple(slice(l, l + n) for l, n in zip(ints(at["lo"]), x[0].shape))] = x[0]
        elif op == "slice":
            start, ln, step = ints(at["start"]), ints(at["len"]), ints(at["step"])
            r = x[0]
            for d, (a, n, s) in enumerate(zip(start, ln, step)):
                r = r.index_select(d, a + s * torch.arange(n))
        elif op == "window":
            a, size, stride, dil = (int(at[k]) for k in ("axis", "size", "stride", "dilation"))
            r = x[0].unfold(a, (size - 1) * dil + 1, stride)[..., ::dil].movedim(-1, a + 1)
        elif op == "gather":
            a = int(at["axis"])
            r = torch.index_select(x[0], a, x[1].reshape(-1)).reshape(shape)
        elif op == "matmul":
            r = torch.matmul(*x)
        elif op == "conv2d":
            # In f64: die f32-Pfade rechnen 3x3-Kerne ungenauer und machen aus inf NaN (D15)
            r = F.conv2d(*(t.double() for t in x), stride=ints(at["stride"]), dilation=ints(at["dilation"]), groups=int(at["groups"])).to(dt)
        else:
            raise ValueError(f"Operation {op!r} unbekannt")
        if r.dtype != dt or list(r.shape) != shape:
            raise TypeError(f"{line}: torch liefert {r.dtype}{list(r.shape)}")
        vals.append(r)
    raise ValueError("return fehlt")


def raw(t):
    # Kopie statt contiguous(): das behaelt bei Achsen der Laenge 1 Strides != 1, view(uint8) scheitert.
    flat = torch.empty(t.numel(), dtype=t.dtype).copy_(t.reshape(-1))
    return flat.view(torch.uint8).numpy().tobytes()


def main():
    torch.set_num_threads(1)
    inp, out = sys.stdin.buffer, sys.stdout.buffer

    def receive():
        head = inp.read(4)
        if len(head) < 4:
            sys.exit(0)
        return inp.read(struct.unpack("<I", head)[0])

    def send(b):
        out.write(struct.pack("<I", len(b)))
        out.write(b)

    def tensor(b, dt, shape):
        t = torch.frombuffer(bytearray(b), dtype=dt) if b else torch.empty(0, dtype=dt)
        return t.reshape(shape)

    while True:
        text = receive().decode()
        types = re.findall(r"= input \d+ : (\w+)\[(.*)\]", text)
        inputs = [tensor(receive(), DTYPES[d], ints(s)) for d, s in types]
        try:
            with torch.no_grad():
                res = [raw(r) for r in evaluate(text, inputs)]
        except Exception as e:  # Grenze zum Aufrufer: jede Meldung geht zurueck, keine wird verschluckt
            send(b"error")
            send(f"{type(e).__name__}: {e}".encode())
        else:
            send(b"ok")
            for r in res:
                send(r)
        out.flush()


if __name__ == "__main__":
    main()
