"""torch.compile-Backend "kernelwright" fuer Inferenz auf MPS. Registriert sich beim Import."""
from collections import Counter

import torch
from torch._decomp import core_aten_decompositions
from torch._dynamo import register_backend
from torch._dynamo.backends.common import aot_autograd
from torch._subclasses.fake_tensor import unset_fake_temporarily

from . import _native
from .ops import Unsupported, to_graph

# Was unterwegs passiert ist und Zeit kostet; Teil jedes Berichts.
counters = Counter()


class Program:
    """Kompilierter Graph; Aufruf mit den Tensoren seiner Eingaben."""

    def __init__(self, gm):
        self.graph, self.results = to_graph(gm)
        with unset_fake_temporarily():
            self.constants = [c.to("mps") for c in self.graph.constants]
        self.executable = _native.Executable(self.graph)
        self.types = self.executable.outputs
        counters["Graphen"] += 1
        counters["Kernelstarts je Aufruf"] += self.executable.launches

    def __call__(self, *args):
        inputs = [a.resolve_neg().contiguous() for a in args]
        counters["kopierte Eingaben"] += sum(a is not b for a, b in zip(args, inputs))
        outputs = [torch.empty(shape, dtype=dtype, device="mps") for dtype, shape in self.types]
        self.executable.run([*inputs, *self.constants], outputs)
        return [outputs[r] if type(r) is int else r[0] for r in self.results]


def inference(gm, example_inputs):
    results = (n.meta["val"] for n in gm.graph.output_node().all_input_nodes)
    devices = {x.device.type for x in (*example_inputs, *results) if isinstance(x, torch.Tensor)}
    if devices - {"mps"}:
        raise Unsupported(f"Ein- oder Ausgaben auf {', '.join(sorted(devices))}; kernelwright rechnet nur auf mps")
    return Program(gm)


def training(gm, example_inputs):
    raise Unsupported("kernelwright kann nur Inferenz: Aufruf in torch.no_grad() oder torch.inference_mode() setzen")


backend = aot_autograd(fw_compiler=training, inference_compiler=inference, decompositions=core_aten_decompositions)
register_backend(backend, name="kernelwright")
