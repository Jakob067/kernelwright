"""Risiko-Sonde: Op-Histogramm nach Dynamo + AOTAutograd + core-ATen-Zerlegung,
Graph-Breaks und Anteil von Conv/Matmul an den Skalaroperationen. Nur CPU, zufaellige Gewichte.
Aufruf: python bench/probes/capture.py <resnet18|resnet50|mobilenet|gpt2|mamba>"""
import json, sys, time
from collections import Counter
import torch
from torch._dynamo.backends.common import aot_autograd
from torch._decomp import core_aten_decompositions

def make(name):
    if name in ("resnet18", "resnet50"):
        import torchvision
        return getattr(torchvision.models, name)(), (torch.randn(1, 3, 224, 224),)
    if name == "mobilenet":
        import torchvision
        return torchvision.models.mobilenet_v3_large(), (torch.randn(1, 3, 224, 224),)
    if name == "gpt2":
        from transformers import GPT2Config, GPT2LMHeadModel
        m = GPT2LMHeadModel(GPT2Config(use_cache=False, attn_implementation="sdpa"))
        return m, (torch.randint(0, 50257, (1, 256)),)
    if name == "mamba":
        from transformers import MambaConfig, MambaForCausalLM
        m = MambaForCausalLM(MambaConfig(vocab_size=1024, hidden_size=256, num_hidden_layers=2, use_cache=False))
        return m, (torch.randint(0, 1024, (1, 64)),)
    raise SystemExit(name)

HEAVY = {"convolution", "_convolution", "mm", "bmm", "matmul", "addmm", "baddbmm", "linear",
         "scaled_dot_product_attention", "_scaled_dot_product_flash_attention_for_cpu"}
VIEW = {"view", "reshape", "permute", "transpose", "t", "expand", "unsqueeze", "squeeze", "slice",
        "select", "_unsafe_view", "alias", "detach", "split", "split_with_sizes", "getitem"}

def numel(v):
    if isinstance(v, torch.Tensor): return v.numel()
    if isinstance(v, (tuple, list)): return sum(numel(x) for x in v)
    return 0

def flops(name, node):
    s = [a.meta["val"].shape for a in node.args if isinstance(a, torch.fx.Node) and isinstance(a.meta.get("val"), torch.Tensor)]
    out = node.meta["val"]
    out = out[0] if isinstance(out, (tuple, list)) else out
    if "convolution" in name: return 2 * out.numel() * s[1][1:].numel()
    if name in ("mm", "bmm"): return 2 * out.numel() * s[0][-1]
    if name in ("addmm", "baddbmm"): return 2 * out.numel() * s[1][-1]
    if "scaled_dot" in name:  # QK^T + (QK^T)V
        *b, L, E = s[0]; S = s[1][-2]
        return 4 * torch.Size(b).numel() * L * S * E
    raise NotImplementedError(name)

hist, unique, heavy, light, graphs = Counter(), set(), 0, 0, 0
def compiler(gm, _):
    global heavy, light, graphs
    graphs += 1
    for n in gm.graph.nodes:
        if n.op != "call_function": continue
        nm = getattr(n.target, "_schema", None)
        nm = nm.name.split("::")[-1] if nm else n.target.__name__
        hist[nm] += 1
        shp = tuple(tuple(a.meta["val"].shape) for a in n.args if isinstance(a, torch.fx.Node) and isinstance(a.meta.get("val"), torch.Tensor))
        if nm not in VIEW: unique.add((nm, shp))
        if nm in HEAVY: heavy += flops(nm, n)
        elif nm not in VIEW:
            light += max([numel(n.meta["val"])] + [torch.Size(s).numel() for s in shp])
    return gm

name = sys.argv[1]
torch.manual_seed(0)
m, args = make(name); m.eval()
with torch.no_grad():
    ref = m(*args)
    t = time.time()
    ex = torch._dynamo.explain(m)(*args)
    c = torch.compile(m, backend=aot_autograd(fw_compiler=compiler, decompositions=core_aten_decompositions()))
    out = c(*args)
f = lambda o: o if isinstance(o, torch.Tensor) else o.logits
err = (f(ref) - f(out)).abs().max().item()
print(json.dumps(dict(model=name, graphs=graphs, graph_breaks=ex.graph_break_count, nodes=sum(hist.values()),
    distinct_ops=len(hist), unique_nonview_op_shape=len(unique), heavy_flops=heavy, light_elemops=light,
    heavy_share=round(heavy / (heavy + light), 4), max_abs_diff_vs_eager=err, secs=round(time.time() - t, 1),
    hist=dict(hist.most_common()))))
