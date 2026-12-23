"""Gate F: vier Modelle gegen Eager und torch.compile, nach dem Protokoll aus docs/auftrag.md.

    .venv/bin/python bench/gate_f.py            alles: Graphen, Suche, Kompilierung, Laufzeit, Kernel
    .venv/bin/python bench/gate_f.py bericht    nur die Tabellen aus den gespeicherten Rohdaten

Laufzeit: je Modell PROCESSES frische Prozesse, die nacheinander allein messen. In jeder Runde kommt
jedes System einmal dran, in zufaelliger Reihenfolge. Eine Probe ist eine Folge von Aufrufen mit
wechselnden Eingaben zwischen zwei Synchronisationen. Gezaehlt wird erst, wenn die Ausgaben stimmen.
"""
import copy
import json
import math
import os
import platform
import random
import re
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "bench/results"
RAW = RESULTS / "gate_f.json"
KW = ROOT / "target/release/kw"
MODELS = ("resnet50", "efficientnet_b0", "gpt2_124m", "mamba_130m")
PROCESSES, ROUNDS, SAMPLE = 5, 12, 0.03
# Frische Prozesse je System fuer die Zeit bis zum ersten Ergebnis.
COLD = 3
# Frische Prozesse fuer die Kernelzeiten, bei uns und bei Inductor. Nach fremder Last misst der erste
# Prozess einzelne Kernel bis 2x zu langsam.
KERNEL_RUNS = 7, 3
# So viele Prozesse duerfen je Modell verworfen werden, weil der Strom gewechselt hat.
DISCARDS = 3

AUTOTUNE = {"max_autotune": True, "coordinate_descent_tuning": True}


def plans(name):
    return {"freezing": True, "plans": str(RESULTS / f"plans_{name}.txt")}


# Name -> (Argumente von torch.compile, channels_last). None: Eager.
OURS = "kernelwright, gelernte Suche"
SYSTEMS = {
    "Eager": (None, False),
    "Eager, channels_last": (None, True),
    "Inductor": ({}, False),
    "Inductor reduce-overhead": ({"mode": "reduce-overhead"}, False),
    "Inductor max-autotune": ({"mode": "max-autotune"}, False),
    "Inductor max-autotune, freezing": ({"options": AUTOTUNE | {"freezing": True}}, False),
    "Inductor max-autotune, channels_last": ({"mode": "max-autotune"}, True),
    "Inductor max-autotune, freezing, channels_last": ({"options": AUTOTUNE | {"freezing": True}}, True),
    "kernelwright ohne Suche": ({"backend": "kernelwright", "options": {"freezing": True}}, False),
    # Das Hauptergebnis, festgelegt vor der Messung: die ganze Kette mit gelerntem Kostenmodell.
    OURS: ({"backend": "kernelwright", "options": plans("learned")}, False),
    "kernelwright, messende Suche": ({"backend": "kernelwright", "options": plans("measured")}, False),
}
COLD_SYSTEMS = ("Inductor max-autotune", OURS)
# Dasselbe Programm ein zweites Mal: So weit liegen zwei gleiche Systeme auseinander.
AGAIN = "Rauschen: " + OURS


def pmset(*args):
    return subprocess.run(["pmset", "-g", *args], capture_output=True, text=True).stdout.splitlines()


def source():
    return pmset("batt")[0].split("'")[1]


def power():
    """Was sich ohne Administratorrechte ueber den Zustand des Rechners sagen laesst."""
    mode = [x.split()[-1] for x in pmset() if "powermode" in x]
    return {"strom": source(), "powermode": mode[0] if mode else "?",
            "waerme": " ".join(x.strip() for x in pmset("therm") if x.strip())}


def plugged(run):
    """Hing der Rechner vor, in und nach jeder Runde am Netzteil?"""
    return all("AC" in x for x in (run["vorher"]["strom"], *run["Strom je Runde"], run["nachher"]["strom"]))


# --- Prozesse, die messen
def resized(name, args, seed):
    """Dieselbe Eingabe in einer zufaelligen Groesse nahe der urspruenglichen."""
    import torch

    from models import VISION
    pick = random.Random(seed)
    (x,) = args
    if name in VISION:
        return (torch.nn.functional.interpolate(x, size=(pick.randrange(200, 256), pick.randrange(200, 256))),)
    # Ueber eine Achse geschnitten: Ein Ausschnitt aus (1, 256) behielte dessen Schrittweiten, und Dynamo
    # uebersetzte beim naechsten Aufruf noch einmal.
    return (x.repeat(1, 2).reshape(-1)[:pick.randrange(96, 256)].reshape(1, -1),)


def build(name, wanted, seed=None):
    """Modell je System und die Aufrufe dazu; mit `seed` in einer zufaelligen Groesse."""
    import torch

    from models import VISION, make
    model, args = make(name)
    if seed is not None:
        args = resized(name, args, seed)
    # Wechselnde Eingaben: ein Ergebnis, das nur einmal gerechnet wird, faellt beim Vergleich auf.
    inputs = [args, *(tuple(a.flip(-1) if i else a.roll(1, -1) for a in args) for i in range(2))]
    # Alle Systeme uebersetzen dieselbe Funktion. An der Grenze liefe der Rest still in Eager weiter.
    torch._dynamo.config.recompile_limit = 10 * len(SYSTEMS)
    torch._dynamo.config.fail_on_recompile_limit_hit = True
    on_gpu = copy.deepcopy(model).to("mps")
    moved = [tuple(a.to("mps") for a in x) for x in inputs]
    last = {"memory_format": torch.channels_last}
    out = {}
    for system in wanted:
        how, nhwc = SYSTEMS[system]
        if nhwc and name not in VISION:
            continue
        m = copy.deepcopy(on_gpu).to(**last) if nhwc else on_gpu
        x = [tuple(a.to(**last) for a in x) for x in moved] if nhwc else moved
        out[system] = (m if how is None else torch.compile(m, dynamic=False, **how), x)
    return model, inputs, out


def cold(name, system, seed=None):
    """Zeit bis zum ersten Ergebnis in einem frischen Prozess, danach die naechsten Aufrufe.

    Den Shader-Cache von macOS leert ein frischer Prozess nicht. Eine zufaellige Groesse umgeht ihn: Ihre
    Kernel hat dieser Rechner noch nie uebersetzt."""
    import torch

    from models import tensor
    _, _, runs = build(name, [system], seed)
    run, x = runs[system]
    times = []
    with torch.no_grad():
        # Eager zuerst, damit Laden und erste Benutzung der GPU niemandem angerechnet werden.
        tensor(getattr(run, "_orig_mod", run)(*x[0]))
        for i in range(10):
            torch.mps.synchronize()
            start = time.perf_counter()
            run(*x[i % 3])
            torch.mps.synchronize()
            times.append(time.perf_counter() - start)
            # Alle Eingaben sind gleich gross: Uebersetzt wird einmal, sonst stimmt der Vergleich nicht.
            torch.compiler.set_stance("fail_on_recompile")
    print(json.dumps(times))


def steady(name, seed):
    import torch

    from models import kw, tensor
    order = random.Random(int(seed))
    systems = [s for s in SYSTEMS]
    model, inputs, runs = build(name, order.sample(systems, len(systems)))
    report = {"vorher": power(), "Fehler": {}, "ms": {}, "Latenz ms": {}, "Taktprobe ms": [], "Strom je Runde": []}
    with torch.no_grad():
        double = [tuple(a.double() if a.is_floating_point() else a for a in x) for x in inputs]
        exact = copy.deepcopy(model).double()
        exact = [tensor(exact(*x)) for x in double]

        def error(run, x):
            pairs = zip(x, exact)
            return max(((tensor(run(*x)).cpu().double() - e).norm() / e.norm()).item() for x, e in pairs)
        cpu = error(model, inputs)
        for system, (run, x) in runs.items():
            kw.counters.clear()
            report["Fehler"][system] = error(run, x)
            if kw.counters:
                report.setdefault("Zaehler", {})[system] = dict(kw.counters)
        # Dasselbe Mass wie in Gate B: hoechstens doppelt so ungenau wie Eager.
        limit = report["Schranke"] = 2 * max(cpu, report["Fehler"]["Eager"])
        wrong = {s: e for s, e in report["Fehler"].items() if not e <= limit}
        if wrong:
            sys.exit(f"{name}: Ausgaben falsch, Schranke {limit:.1e}: {wrong}")
        missing = {s: n for s, c in report["Zaehler"].items() if (n := c.get("davon ohne gefundenen Plan"))}
        if missing:
            sys.exit(f"{name}: Kernel ohne Plan: {missing}")
        del exact, double
        runs[AGAIN] = runs[OURS]
        probe = torch.rand(1024, 1024, device="mps")

        def sample(run, x, n):
            torch.mps.synchronize()
            start = time.perf_counter()
            for i in range(n):
                run(*x[i % 3])
            torch.mps.synchronize()
            return (time.perf_counter() - start) / n * 1e3
        print("bereit", flush=True)
        input()  # ab hier misst nur dieser Prozess
        torch.compiler.set_stance("fail_on_recompile")
        repeats = {}
        for system, (run, x) in runs.items():
            sample(run, x, 10)
            repeats[system] = max(3, round(SAMPLE * 1e3 / sample(run, x, 10)))
            report["ms"][system], report["Latenz ms"][system] = [], []
        for _ in range(ROUNDS):
            report["Strom je Runde"].append(source())
            report["Taktprobe ms"].append(sample(torch.mm, [(probe, probe)] * 3, 20))
            for system in order.sample(list(runs), len(runs)):
                run, x = runs[system]
                # Nach fremder Arbeit einmal ungezaehlt, damit niemand die Caches des Vorgaengers erbt.
                sample(run, x, 1)
                report["ms"][system].append(sample(run, x, repeats[system]))
                report["Latenz ms"][system].append(statistics.median(sample(run, x[i:], 1) for i in range(3)))
    report["nachher"] = power()
    print(json.dumps(report))


# --- Ablauf
def child(*args, env=None):
    env = os.environ | (env or {})
    return subprocess.Popen([sys.executable, __file__, *map(str, args)], stdin=subprocess.PIPE,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)


def finish(process, send=None):
    out, err = process.communicate(send)
    if process.returncode:
        sys.exit(err[-3000:])
    return json.loads(out.splitlines()[-1])


def search(files):
    """Beide Suchen von vorn; Sekunden je Modell."""
    out = {}
    for name, options in {"learned": ["--learn", str(RESULTS / "search.txt")], "measured": []}.items():
        path = RESULTS / f"plans_{name}.txt"
        path.unlink(missing_ok=True)
        r = subprocess.run([KW, "search", *files, "--db", path, *options], capture_output=True, text=True)
        if r.returncode:
            sys.exit(r.stderr)
        found = re.findall(r"^(\d+) Kernel, (\d+) Plaene gemessen, ([\d.]+) s$", r.stdout, re.M)
        out[name] = {m: {"Kernel": int(k), "Plaene": int(p), "s": float(s)} for m, (k, p, s) in zip(MODELS, found, strict=True)}
        learned = re.search(r"gelernt in ([\d.]+) s", r.stdout)
        out[name]["lernen s"] = float(learned[1]) if learned else 0.0
    return out


def kernels(name, file):
    """Zeit je Kernel bei uns und je Schritt bei Inductor, Median ueber frische Prozesse."""
    def repeat(times, *command):
        done = [subprocess.run([*map(str, command)], capture_output=True, text=True) for _ in range(times)]
        if bad := [r.stderr for r in done if r.returncode]:
            sys.exit(bad[0][-3000:])
        return [r.stdout.splitlines() for r in done]

    ours = [[line.split("\t") for line in lines]
            for lines in repeat(KERNEL_RUNS[0], KW, "times", file, "--db", RESULTS / "plans_learned.txt")]
    theirs = [json.loads(lines[-1]) for lines in repeat(KERNEL_RUNS[1], sys.executable, ROOT / "bench/steps.py", name)]
    middle = lambda rows, i: statistics.median(float(r[i]) for r in rows)
    out = {"kernelwright": [], "Inductor": []}
    for same in zip(*ours, strict=True):
        starts, _, _, *rest = same[0]
        assert all(r[0] == starts and r[3:] == rest for r in same), "andere Kernel je Prozess"
        out["kernelwright"].append([int(starts), middle(same, 1), middle(same, 2), *rest])
    for same in zip(*theirs, strict=True):
        assert all(r[:3] == same[0][:3] for r in same), "andere Schritte je Prozess"
        out["Inductor"].append([*same[0][:3], middle(same, 3)])
    return out


def main():
    out = {"rechner": platform.platform(), "beginn": time.strftime("%Y-%m-%d %H:%M"), "zustand": power()}
    say = lambda text: print(f"[{time.strftime('%H:%M:%S')}] {text}", flush=True)
    if "Battery" in out["zustand"]["strom"]:
        say("ACHTUNG: Akkubetrieb. Das Protokoll verlangt das Netzteil.")
    say("Graphen")
    files = [ROOT / f"bench/graphs_f/{m}.txt" for m in MODELS]
    writers = [subprocess.Popen([sys.executable, ROOT / "bench/models.py", m, f]) for m, f in zip(MODELS, files)]
    if any([w.wait() for w in writers]):
        sys.exit("Graphen nicht geschrieben")
    say("Suche")
    out["suche"] = search(files)
    for name in MODELS:
        out[name] = {kind: {s: [] for s in COLD_SYSTEMS} for kind in ("kalt", "neu")}
        say(f"{name}: erste Aufrufe")
        for _ in range(COLD):
            for kind, *seed in (("kalt",), ("neu", random.randrange(10**9))):
                for system in random.sample(COLD_SYSTEMS, len(COLD_SYSTEMS)):
                    # Leerer Cache: sonst laedt Inductor, was ein frueherer Lauf kompiliert hat.
                    with tempfile.TemporaryDirectory() as folder:
                        env = {"TORCHINDUCTOR_CACHE_DIR": folder}
                        out[name][kind][system].append(finish(child("cold", name, system, *seed, env=env)))
        say(f"{name}: Laufzeit")
        good, bad = out[name]["laeufe"], out[name]["verworfen"] = [], []
        seed = 0
        while (missing := PROCESSES - len(good)) > 0 and len(bad) <= DISCARDS:
            # Kompilieren duerfen drei zugleich, messen nur einer, und erst wenn alle fertig sind.
            workers = [child("steady", name, seed + i) for i in range(min(3, missing))]
            seed += len(workers)
            for w in workers:
                if w.stdout.readline().strip() != "bereit":
                    finish(w)
            for run in [finish(w, "\n") for w in workers]:
                # Entscheidet allein der Strom, nie das Ergebnis; auch Verworfenes bleibt in den Rohdaten.
                (good if plugged(run) else bad).append(run)
            if bad:
                say(f"{name}: {len(bad)} Prozesse verworfen, Strom gewechselt")
        say(f"{name}: Kernel")
        out[name]["kernel"] = kernels(name, ROOT / f"bench/graphs_f/{name}.txt")
        RAW.write_text(json.dumps(out))
        table(out, name)
        costly(out[name]["kernel"])
    say("fertig")
    return summary(out)


# --- Auswertung
def interval(samples, value, draws=2000):
    """95-%-Intervall von `value`, das je Prozess eine Liste bekommt: erst Prozesse ziehen, dann Proben."""
    pick = random.Random(0)
    drawn = []
    for _ in range(draws):
        processes = pick.choices(samples, k=len(samples))
        drawn.append(value([pick.choices(p, k=len(p)) for p in processes]))
    drawn.sort()
    return drawn[int(0.025 * draws)], drawn[int(0.975 * draws)]


def pooled(samples):
    return statistics.median(x for p in samples for x in p)


def against_rival(out, name):
    """Schnellster Modus von Inductor und je Runde das Verhaeltnis seiner Zeit zu unserer."""
    runs = out[name]["laeufe"]
    middle = {s: pooled([r["ms"][s] for r in runs]) for s in runs[0]["ms"] if s.startswith("Inductor")}
    rival = min(middle, key=middle.get)
    return rival, [[a / b for a, b in zip(r["ms"][rival], r["ms"][OURS])] for r in runs]


def verdict(out, name):
    """Text und +1, 0, -1. Ein Unterschied zaehlt erst, wenn das ganze Intervall ausserhalb des
    Rauschens liegt, also weiter von 1 weg als das Intervall zweier gleicher Programme."""
    runs = out[name]["laeufe"]
    rival, ratios = against_rival(out, name)
    band = max(abs(x - 1) for x in interval([[a / b for a, b in zip(r["ms"][OURS], r["ms"][AGAIN])] for r in runs], pooled))
    low, high = interval(ratios, pooled)
    sign = 1 if low > 1 + band else -1 if high < 1 - band else 0
    word = {1: "schneller als", -1: "langsamer als", 0: "kein Unterschied zu"}[sign]
    warn = "; UEBER 2x: Messfehler ausschliessen" if pooled(ratios) > 2 else ""
    return f"{word} '{rival}', {pooled(ratios):.3f}x ({low:.3f}-{high:.3f}), Rauschband {band:.4f}{warn}", sign


def protocol(out):
    """Verstoesse gegen das Protokoll aus docs/auftrag.md."""
    for name in MODELS:
        runs = out[name]["laeufe"]
        if len(runs) < 5 or min(sum(len(r["ms"][s]) for r in runs) for s in runs[0]["ms"]) < 50:
            yield f"{name}: weniger als 5 Prozesse oder 50 Proben"
        for r in runs:
            if not plugged(r):
                yield f"{name}: nicht am Netzteil"
            if missing := set(r["ms"]) - {AGAIN} - set(r["Fehler"]):
                yield f"{name}: Ausgaben ungeprueft: {missing}"
            if any(not e <= r["Schranke"] for e in r["Fehler"].values()):
                yield f"{name}: Ausgaben ausserhalb der Schranke"


def summary(out):
    signs = [verdict(out, m)[1] for m in MODELS]
    print(f"\nGegen den schnellsten Modus von Inductor: {signs.count(1)} Modelle schneller, {signs.count(0)} kein Unterschied, {signs.count(-1)} langsamer")
    broken = sorted(set(protocol(out)))
    print("\n".join(broken) or "Protokoll eingehalten")
    print("GATE F " + ("VERFEHLT" if broken else "ERFUELLT"))
    return not broken


def table(out, name):
    runs = out[name]["laeufe"]
    ms = {s: [r["ms"][s] for r in runs] for s in runs[0]["ms"]}
    middle = {s: pooled(t) for s, t in ms.items()}
    rival = min((s for s in middle if s.startswith("Inductor")), key=middle.get)
    eager = min((s for s in middle if s.startswith("Eager")), key=middle.get)
    n = sum(map(len, ms[OURS]))
    print(f"\n{name}: {n} Proben aus {len(runs)} Prozessen; Gegner ist '{rival}'")
    print(f"  {'':<47} {'ms':>7} {'p25-p75':>15} {'Latenz':>7} {'gegen Inductor (95 %)':>24} {'Eager':>6} {'Fehler':>8}")
    for s in sorted(middle, key=middle.get):
        # Je Runde ein Verhaeltnis: Was den ganzen Rechner bremst, kuerzt sich heraus.
        ratios = [[r / t for r, t in zip(a, b)] for a, b in zip(ms[rival], ms[s])]
        low, high = interval(ratios, pooled)
        q = statistics.quantiles([x for p in ms[s] for x in p], n=4)
        late = pooled([r["Latenz ms"][s] for r in runs])
        errors = max(r["Fehler"].get(s, 0) for r in runs)
        print(f"  {s:<47} {middle[s]:>7.3f} {q[0]:>7.3f}-{q[2]:<7.3f} {late:>7.3f} "
              f"{pooled(ratios):>7.3f}x ({low:.3f}-{high:.3f}) {middle[eager] / middle[s]:>5.2f}x "
              + (f"{errors:>8.1e}" if errors else ""))
    noise = [[a / b for a, b in zip(x, y)] for x, y in zip(ms[OURS], ms[AGAIN])]
    print("  Rauschen {:.4f} ({:.4f}-{:.4f}), Taktprobe {:.3f} ms, {:.3f}-{:.3f}".format(
        pooled(noise), *interval(noise, pooled), *(f(x for r in runs for x in r["Taktprobe ms"]) for f in (statistics.median, min, max))))
    print(f"  Urteil: {verdict(out, name)[0]}")
    late = {s: pooled([r["Latenz ms"][s] for r in runs]) for s in middle}
    quick = min((s for s in late if s.startswith("Inductor")), key=late.get)
    ratios = [[a / b for a, b in zip(r["Latenz ms"][quick], r["Latenz ms"][OURS])] for r in runs]
    print("  Einzelner Aufruf: {:.3f}x ({:.3f}-{:.3f}) gegen '{}'".format(pooled(ratios), *interval(ratios, pooled), quick))
    print(f"  Erster Aufruf, Median aus {COLD} Prozessen; in Klammern der zweite und ab dem sechsten")
    for s in COLD_SYSTEMS:
        parts = []
        for kind in ("neu", "kalt"):
            times = out[name][kind][s]
            first, second = (statistics.median(t[i] for t in times) for i in (0, 1))
            settled = statistics.median(statistics.median(t[5:]) for t in times)
            parts.append(f"{first:>6.2f} s ({second * 1e3:.1f} und {settled * 1e3:.1f} ms)")
        print(f"    {s:<32} nie uebersetzt {parts[0]:<28} System-Cache warm {parts[1]}")
    for kind in ("learned", "measured"):
        found = out["suche"][kind][name]
        print(f"  Suche {kind:<8} {found['Kernel']} Kernel, {found['Plaene']} Plaene, {found['s']:.1f} s")
    print(f"  Fehlerschranke {min(r['Schranke'] for r in runs):.1e} gegen f64; {runs[0]['Zaehler'][OURS]}")
    states = {json.dumps(r[k], ensure_ascii=False) for r in runs for k in ("vorher", "nachher")}
    print("  " + "; ".join(states))
    print(f"  Verworfen wegen Stromwechsel: {len(out[name]['verworfen'])} Prozesse")


def ours_as_rows(kernels):
    """(Name, (Multiplikationen, Gewichte) oder None, Starts, Mikrosekunden je Start) je Kernel."""
    silent = ("input", "const", "reshape", "expand", "permute", "slice", "pad", "window")
    for starts, _, us, _, problem in kernels:
        shapes, work, name, parts, made = {}, None, "", {}, 0
        for line in problem.split("|"):
            m = re.match(r"%(\d+) = ([\w.]+) ?(.*) : \w+\[(.*)\]$", line)
            if not m:
                continue
            node, op, rest, shape = m.groups()
            shape = shapes[node] = [int(x) for x in shape.split(", ") if x]
            a, b, *_ = [shapes[x] for x in re.findall(r"%(\d+)", rest)] + [[], []]
            if op == "matmul":
                work = math.prod(shape) * a[-1], math.prod(b)
                many, made = math.prod(shape[:-2]), math.prod(shape)
                name = f"{a[-2]}x{a[-1]} * {b[-2]}x{b[-1]}" + (f" ({many} mal)" if many > 1 else "")
            elif op == "conv2d":
                work = math.prod(shape) * math.prod(b[1:]), math.prod(b)
                name, made = f"Faltung {'x'.join(map(str, b))} auf {shape[2]}x{shape[3]}", math.prod(shape)
            elif op not in silent:
                parts[op] = None
        size = f"Ausgabe {'x'.join(map(str, shape))}"
        # Ein kleines Produkt kann mitten in einem viel groesseren Kernel stecken.
        name = f"ohne Produkt, {size}" if not name else name if math.prod(shape) == made else f"{name}, {size}"
        yield f"{name}; {' '.join(parts)}".removesuffix("; "), work, starts, us


def theirs_by_work(steps):
    """(Multiplikationen, Gewichte) -> [Anzahl, us der Produkte, us der Kernel bis zum naechsten Produkt]."""
    out, last = {}, None
    for name, shapes, result, us in steps:
        work = None
        if name in ("mm", "bmm", "addmm", "baddbmm"):
            a, b, result = shapes[-3:]
            work = math.prod(result) * a[-1], math.prod(b)
        elif name == "convolution":
            work = math.prod(result) * math.prod(shapes[1][1:]), math.prod(shapes[1])
        elif "scaled_dot_product" in name:
            work = "attention"
        if work is not None:
            last = out.setdefault(work, [0, 0.0, 0.0])
            last[0] += 1
            last[1] += us
        elif last is not None:
            last[2] += us
    return out


def costly(kernels):
    """Die zehn teuersten Kernel je Lauf, daneben die Schritte von Inductor mit gleich viel Arbeit. Beides
    ist reine GPU-Zeit, jeder Kernel allein."""
    rows = sorted(ours_as_rows(kernels["kernelwright"]), key=lambda r: -r[2] * r[3])
    total = sum(r[2] * r[3] for r in rows)
    theirs = theirs_by_work(kernels["Inductor"])
    steps = kernels["Inductor"]
    print(f"\n  Je Lauf {total:.0f} us in {sum(r[2] for r in rows)} Kernelstarts, Inductor {sum(s[3] for s in steps):.0f} us in {len(steps)} Schritten")
    print(f"  {'Starts':>8} {'us':>7} {'Anteil':>6}   Inductor: {'Zahl':>4} {'Produkt':>7} {'danach':>6}   Kernel")
    for name, work, starts, us in rows[:10]:
        n, product, after = theirs.get(work, (0, 0.0, 0.0))
        other = f"{n:>4} {product / n:>7.1f} {after / n:>6.1f}" if n else f"{'-':>4} {'-':>7} {'-':>6}"
        print(f"  {starts:>7}x {us:>7.1f} {starts * us / total:>6.1%}             {other}   {name[:100]}")
    # Streng gegen uns: unser Kernel samt allem, was darin steckt, gegen Inductors Produkt allein.
    lost = [(starts * (us - theirs[work][1] / theirs[work][0]), us, theirs[work][1] / theirs[work][0], starts, name)
            for name, work, starts, us in rows if work in theirs]
    lost = sorted((x for x in lost if x[0] > 0), reverse=True)
    print(f"  Langsamer als Inductors Produkt allein: {len(lost)} Kernel, zusammen {sum(x[0] for x in lost):.0f} us je Lauf")
    for total_us, us, other, starts, name in lost[:5]:
        print(f"  {starts:>7}x {us:>7.1f} statt {other:>6.1f} us, {total_us:>5.0f} us je Lauf   {name[:90]}")


if __name__ == "__main__":
    match sys.argv[1:]:
        case []:
            sys.exit(not main())
        case ["bericht"]:
            data = json.loads(RAW.read_text())
            for m in MODELS:
                table(data, m)
                costly(data[m]["kernel"])
            sys.exit(not summary(data))
        case ["cold", name, system, *seed]:
            cold(name, system, *map(int, seed))
        case ["steady", name, seed]:
            steady(name, seed)
        case _:
            sys.exit(__doc__)
