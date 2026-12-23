"""torch.compile-Backend "kernelwright" fuer Inferenz auf MPS. Registriert sich beim Import."""
import functools
import threading
from collections import Counter

import torch
from torch._decomp import core_aten_decompositions
from torch._dynamo import register_backend
from torch._dynamo.backends.common import aot_autograd
from torch._guards import TracingContext
from torch._subclasses.fake_tensor import unset_fake_temporarily

from . import _native
from .ops import Unsupported, to_graph

# Was unterwegs passiert ist und Zeit kostet; Teil jedes Berichts.
counters = Counter()


class Program:
    """Kompilierter Graph; Aufruf mit den Tensoren seiner Eingaben.

    `fixed`: Eingaben, die sich selten aendern. Was nur von ihnen abhaengt (umgepackte Gewichte,
    zusammengefasste Normalisierung), wird einmal gerechnet und erst wieder, wenn eine davon anderen
    Speicher oder eine andere Version hat. PyTorch erhoeht die Version bei jeder In-place-Operation,
    nur nicht ueber `.data`; deshalb ist das eine Option und nicht der Standard."""

    def __init__(self, gm, fixed=(), skip=(), plans=None):
        self.graph, self.results = to_graph(gm)
        with unset_fake_temporarily():
            self.constants = [c.to("mps") for c in self.graph.constants]
        self.fixed = list(fixed)
        inputs = sum(n.op == "placeholder" for n in gm.graph.nodes)
        always = range(inputs, inputs + len(self.constants))
        self.executable = _native.Executable(self.graph, fixed=[*self.fixed, *always], skip=list(skip),
                                             plans=plans)
        self.types = self.executable.outputs
        # Zustand der festen Eingaben bei der letzten Vorbereitung, als (Tensor, Version). Der Verweis
        # haelt den Speicher am Leben: gleiche Adresse heisst dann derselbe Speicher.
        self.prepared_for = None
        self.lock = threading.Lock()
        counters["Graphen"] += 1
        counters["Kernelstarts je Aufruf"] += self.executable.launches
        if plans is not None:
            counters["davon ohne gefundenen Plan"] += self.executable.unplanned

    def __call__(self, *args):
        inputs = [a.resolve_neg().contiguous() for a in args]
        counters["kopierte Eingaben"] += sum(a is not b for a, b in zip(args, inputs))
        outputs = [torch.empty(shape, dtype=dtype, device="mps") for dtype, shape in self.types]
        fixed = [args[i] for i in self.fixed]
        with self.lock:  # zwischen Vorbereiten und Rechnen darf kein anderer Thread vorbereiten
            known = self.prepared_for
            prepare = known is None or any(
                a._version != version or a.data_ptr() != b.data_ptr() for a, (b, version) in zip(fixed, known))
            self.executable.run([*inputs, *self.constants], outputs, prepare)
            if prepare:
                self.prepared_for = [(a.detach(), a._version) for a in fixed]
                counters["Vorbereitungen"] += self.executable.prepared > 0
        return [outputs[r] if type(r) is int else r[0] for r in self.results]


def inference(gm, example_inputs, freezing=False, skip=(), plans=None):
    results = (n.meta["val"] for n in gm.graph.output_node().all_input_nodes)
    devices = {x.device.type for x in (*example_inputs, *results) if isinstance(x, torch.Tensor)}
    if devices - {"mps"}:
        raise Unsupported(f"Ein- oder Ausgaben auf {', '.join(sorted(devices))}; kernelwright rechnet nur auf mps")
    context = TracingContext.try_get()
    known = context.fw_metadata.static_input_indices if freezing and context and context.fw_metadata else []
    return Program(gm, known, skip, plans)


def training(gm, example_inputs):
    raise Unsupported("kernelwright kann nur Inferenz: Aufruf in torch.no_grad() oder torch.inference_mode() setzen")


def backend(gm, example_inputs, options=None):
    """Optionen: `freezing` (True): Parameter und Buffer des Modells gelten als `fixed`, siehe `Program`.
    `skip`: Namen von Passes, die ausfallen sollen, wie bei `kw --skip`.
    `plans`: Datei von `kw search` mit dem besten Plan je Kernel."""
    options = dict(options or {})
    chosen = {"freezing": bool(options.pop("freezing", False)), "skip": tuple(options.pop("skip", ())),
              "plans": options.pop("plans", None)}
    if options:
        raise ValueError(f"Optionen unbekannt: {', '.join(options)}")
    compile = aot_autograd(fw_compiler=training, inference_compiler=functools.partial(inference, **chosen),
                           decompositions=core_aten_decompositions)
    return compile(gm, example_inputs)


register_backend(backend, name="kernelwright")
