"""Gate C: Kernelzahl, Zwischenspeicher und Laufzeit je Testmodell, mit und ohne Fusion, gegen Eager.

    .venv/bin/python bench/gate_c.py        (ca. 60 s, Rohdaten nach bench/results/gate_c.json)

Ein Prozess je Modell, alle Varianten verschraenkt. Eine Probe ist eine Folge von Aufrufen mit
wechselnden Eingaben zwischen zwei Synchronisationen. Inductor laeuft nur zur Einordnung mit; der
Vergleich mit vollem Protokoll ist Etappe F.
"""
import json
import platform
import random
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROUNDS, SAMPLE = 25, 0.02
RESULTS = Path(__file__).resolve().parent / "results/gate_c.json"
VARIANTS = {
    "eager": None,
    "ohne Fusion": {"backend": "kernelwright", "options": {"skip": ["fuse"]}},
    "mit Fusion": {"backend": "kernelwright"},
    "mit Fusion, freezing": {"backend": "kernelwright", "options": {"freezing": True}},
    "inductor": {"backend": "inductor"},
}


def measure(name):
    import torch

    import models
    from models import kw, on_mps, tensor
    model, args = on_mps(name)
    # Wechselnde Eingaben: ein Ergebnis, das nur einmal gerechnet wird, faellt beim Vergleich auf.
    inputs = [args, *(tuple(a.flip(-1) if i else a.roll(1, -1) for a in args) for i in range(2))]
    report, runs = {}, {}
    with torch.no_grad():
        wanted = [tensor(model(*x)).float() for x in inputs]
        for variant, how in VARIANTS.items():
            torch._dynamo.reset()
            kw.counters.clear()
            programs, original = [], kw.Program.__init__

            def record(self, *a):
                original(self, *a)
                programs.append(self.executable)
            kw.Program.__init__ = record
            start = time.perf_counter()
            run = model if how is None else torch.compile(model, **how)
            got = [tensor(run(*x)).float() for x in inputs]
            torch.mps.synchronize()
            kw.Program.__init__ = original
            r = report[variant] = {"erste drei Aufrufe s": time.perf_counter() - start}
            r["Abweichung"] = max(((g - w).norm() / w.norm()).item() for g, w in zip(got, wanted))
            if how and how["backend"] == "kernelwright":
                (e,) = programs  # genau ein Graph, nichts laeuft nebenher in Eager
                r |= {"Kernelstarts": e.launches, "vorbereitend": e.prepared, "Zwischenspeicher MB": e.temp_bytes / 1e6}
            runs[variant] = run

        def sample(run, n):
            torch.mps.synchronize()
            start = time.perf_counter()
            for i in range(n):
                run(*inputs[i % 3])
            torch.mps.synchronize()
            return (time.perf_counter() - start) / n * 1e3
        # Jede Variante behaelt ihren Code: reset() verwirft nur, was danach neu uebersetzt wuerde.
        repeats = {}
        for variant, run in runs.items():
            sample(run, 5)
            repeats[variant] = max(3, round(SAMPLE * 1e3 / sample(run, 10)))
        times = {v: [] for v in runs}
        order = random.Random(0)
        for _ in range(ROUNDS):
            for v in order.sample(list(runs), len(runs)):
                times[v].append(sample(runs[v], repeats[v]))
    for v, t in times.items():
        report[v]["ms"] = t
    print(json.dumps(report))


def main():
    import models
    out = {"rechner": platform.platform(), "strom": subprocess.run(
        ["pmset", "-g", "batt"], capture_output=True, text=True).stdout.splitlines()[0]}
    for name in models.NAMES:
        r = subprocess.run([sys.executable, __file__, name], capture_output=True, text=True)
        if r.returncode:
            sys.exit(r.stderr)
        out[name] = report = json.loads(r.stdout.splitlines()[-1])
        eager = statistics.median(report["eager"]["ms"])
        print(f"\n{name:<22} {'Starts':>6} {'Zwischen MB':>11} {'ms':>7} {'p25-p75':>13} {'gegen Eager':>11} {'Abweichung':>10}")
        for variant, v in report.items():
            q = statistics.quantiles(v["ms"], n=4)
            memory = f"{v['Zwischenspeicher MB']:.1f}" if "Kernelstarts" in v else "-"
            print(f"  {variant:<20} {v.get('Kernelstarts', '-'):>6} {memory:>11} {q[1]:>7.3f} {q[0]:>6.3f}-{q[2]:<6.3f} "
                  f"{eager / q[1]:>10.2f}x {v['Abweichung']:>10.1e}")
    RESULTS.parent.mkdir(exist_ok=True)
    RESULTS.write_text(json.dumps(out, indent=1))
    print("\n" + out["strom"])


if __name__ == "__main__":
    measure(sys.argv[1]) if len(sys.argv) > 1 else main()
