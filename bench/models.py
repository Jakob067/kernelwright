"""Modelle mit zufaelligen Gewichten und festen Formen: zum Entwickeln, als Quelle echter Kernel und
fuer den Vergleich mit Inductor (Etappe F).

    .venv/bin/python bench/models.py NAME DATEI     Graph-IR des Modells schreiben, fuer `kw profile`
                                                    und als Quelle echter Kernel (`bench/graphs/`)
"""
import logging
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "crates/kw-python/python"))
warnings.filterwarnings("ignore")
logging.disable(logging.WARNING)

import torch

import kernelwright as kw


def make(name):
    """(Modell, Eingaben) auf der CPU."""
    torch.manual_seed(0)
    if name in VISION:
        import torchvision
        model = getattr(torchvision.models, name)()
        # Mit Zufallsgewichten und Statistik 0/1 schrumpfen die Werte je Schicht bis zum Unterlauf, und
        # jeder Vergleich der Ausgaben waere wertlos. Einmal im Trainingsmodus setzt die Statistik.
        for m in model.modules():
            if isinstance(m, torch.nn.BatchNorm2d):
                m.momentum = 1.0
        with torch.no_grad():
            model.train()(torch.randn(8, 3, 224, 224))
        return model.eval(), (torch.randn(1, 3, 224, 224),)
    from transformers import (GPT2Config, GPT2LMHeadModel, LlamaConfig, LlamaForCausalLM, MambaConfig,
                              MambaForCausalLM, OPTConfig, OPTForCausalLM)
    if name == "gpt2":
        config = GPT2Config(n_layer=4, n_embd=256, n_head=4, use_cache=False)
        return GPT2LMHeadModel(config).eval(), (torch.randint(0, 50257, (1, 128)),)
    if name == "mamba":
        config = MambaConfig(vocab_size=1024, hidden_size=256, num_hidden_layers=2, use_cache=False)
        return MambaForCausalLM(config).eval(), (torch.randint(0, 1024, (1, 64)),)
    if name == "gpt2_124m":
        return GPT2LMHeadModel(GPT2Config(use_cache=False)).eval(), (torch.randint(0, 50257, (1, 128)),)
    if name == "mamba_130m":
        config = MambaConfig(hidden_size=768, num_hidden_layers=24, use_cache=False)
        return MambaForCausalLM(config).eval(), (torch.randint(0, config.vocab_size, (1, 128)),)
    if name == "llama":
        config = LlamaConfig(vocab_size=8000, hidden_size=384, intermediate_size=1024, num_hidden_layers=2,
                             num_attention_heads=6, num_key_value_heads=6, use_cache=False)
        return LlamaForCausalLM(config).eval(), (torch.randint(0, 8000, (1, 96)),)
    if name == "opt":
        config = OPTConfig(vocab_size=8000, hidden_size=320, word_embed_proj_dim=320, ffn_dim=1280,
                           num_hidden_layers=2, num_attention_heads=5, use_cache=False)
        return OPTForCausalLM(config).eval(), (torch.randint(0, 8000, (1, 80)),)
    raise SystemExit(f"Modell {name} unbekannt: {', '.join(NAMES + CORPUS + BENCH)}")


VISION = ("resnet18", "mobilenet_v3_large", "squeezenet1_1", "shufflenet_v2_x1_0", "mnasnet1_0",
          "regnet_y_400mf", "resnet50", "efficientnet_b0")
# Entwicklungsmodelle: ganz gemessen (Gate C).
NAMES = ("resnet18", "mobilenet_v3_large", "gpt2", "mamba")
# Nur Quelle weiterer Kernel fuer Suche und Kostenmodell.
CORPUS = ("squeezenet1_1", "shufflenet_v2_x1_0", "mnasnet1_0", "regnet_y_400mf", "llama", "opt")
# Vergleich mit Inductor, festgelegt vor der ersten Messung (D48).
BENCH = ("resnet50", "efficientnet_b0", "gpt2_124m", "mamba_130m")


def tensor(out):
    return out if isinstance(out, torch.Tensor) else out.logits


def on_mps(name, dtype=torch.float32):
    model, args = make(name)
    args = tuple(a.to("mps", dtype) if a.is_floating_point() else a.to("mps") for a in args)
    return model.to("mps", dtype), args


if __name__ == "__main__":
    name, path = sys.argv[1:]
    programs, original = [], kw.Program.__init__

    def record(self, *args):
        original(self, *args)
        programs.append(self)
    kw.Program.__init__ = record
    model, args = on_mps(name)
    with torch.no_grad():
        torch.compile(model, backend="kernelwright", options={"freezing": True})(*args)
    (program,) = programs
    fixed = ",".join(map(str, program.fixed))
    Path(path).write_text(f"# fest {fixed}\n{program.graph}")
