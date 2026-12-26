# kernelwright

[![CI](https://github.com/Jakob067/kernelwright/actions/workflows/ci.yml/badge.svg)](https://github.com/Jakob067/kernelwright/actions/workflows/ci.yml)

Ein ML-Compiler in Rust für PyTorch auf Apple-GPUs. Er hängt sich als Backend in `torch.compile` ein, fasst die Operationen eines Modells in wenige GPU-Kernel zusammen und sucht für jeden Kernel die schnellste Variante. Ein gelerntes Kostenmodell wählt dafür vor, sodass je Kernel nur eine Handvoll Varianten gemessen wird.

## Ergebnis

Millisekunden je Lauf, weniger ist besser. Inductor ist der Compiler, den `torch.compile` sonst benutzt. Verglichen wird mit dem schnellsten von sechs seiner Modi.

| Modell | ohne Compiler | Inductor | kernelwright | schneller als Inductor | bei einzelnen Aufrufen |
|---|---|---|---|---|---|
| ResNet-50 | 3,376 | 2,826 | 2,135 | **1,32x** | 1,21x |
| EfficientNet-B0 | 1,932 | 1,257 | 0,720 | **1,74x** | 1,18x |
| GPT-2 124M | 8,063 | 7,100 | 5,265 | **1,35x** | 1,32x |
| Mamba 130M | 78,96 | 15,26 | 10,53 | **1,45x** | 1,42x |

Gemessen auf einem M5 Pro mit PyTorch 2.16.0 in f32, mit festen Shapes und zufälligen Gewichten, 60 Proben aus 5 Prozessen. Die Ausgaben sind so genau wie ohne Compiler.

**Zur Einordnung**
- Inductors Metal-Backend ist laut eigenem Quelltext ein Prototyp. Über CUDA sagt die Tabelle nichts.
- Bei GPT-2 kommen 75 % des Gewinns aus einem einzigen Kernel, der Ausgabeschicht.
- Übersetzen und Suchen zusammen dauern bei drei von vier Modellen länger als Inductors Übersetzung.

Alle Messwerte stehen im [Bericht](docs/etappe-f.md), auch die Kernel, bei denen Inductor schneller ist.

## Installieren

Nur das Backend, für Python 3.13 auf einem Mac mit Apple-Chip und macOS 26. Rust braucht es dafür nicht:

```bash
pip install https://github.com/Jakob067/kernelwright/releases/download/v0.1.0/kernelwright-0.1.0-cp313-cp313-macosx_26_0_arm64.whl
```

Das zieht PyTorch 2.16 nach. Die Suche, die Tests und die Messungen brauchen das Repo.

## Ausprobieren

Aus dem Quelltext. Nötig sind ein Mac mit Apple-Chip und macOS 26, Rust (getestet mit 1.100.1) und [uv](https://docs.astral.sh/uv/). Xcode braucht es nicht, die Command Line Tools reichen.

```bash
git clone https://github.com/Jakob067/kernelwright.git
cd kernelwright
uv venv --python 3.13 .venv
uv pip install --python .venv/bin/python -r tests/requirements.txt
crates/kw-python/build.sh
```

Kommt Rust aus Homebrew und `cargo` wird nicht gefunden, hilft `export PATH=/opt/homebrew/opt/rustup/bin:$PATH`.

Ein kleines Beispiel, gespeichert als `beispiel.py`:

```python
import torch
import kernelwright  # meldet das Backend bei torch.compile an

model = torch.nn.Sequential(
    torch.nn.Conv2d(3, 64, 3, padding=1), torch.nn.BatchNorm2d(64), torch.nn.ReLU(),
    torch.nn.Conv2d(64, 64, 3, padding=1), torch.nn.BatchNorm2d(64), torch.nn.ReLU(),
).eval().to("mps")
x = torch.randn(1, 3, 224, 224, device="mps")

fast = torch.compile(model, backend="kernelwright", options={"freezing": True})
with torch.no_grad():
    print("groesste Abweichung:", (fast(x) - model(x)).abs().max().item())
print(dict(kernelwright.counters))
```

```bash
PYTHONPATH=crates/kw-python/python .venv/bin/python beispiel.py
```

```text
groesste Abweichung: 8.940696716308594e-07
{'Graphen': 1, 'Kernelstarts je Aufruf': 3, 'kopierte Eingaben': 0, 'Vorbereitungen': 1}
```

Aus sechs Schichten werden drei Kernelstarts.

`freezing` behandelt die Gewichte als fest und rechnet sie einmal in die günstigste Lage um. Wer sie danach über `.data` ändert, bekommt alte Ergebnisse.

### Mit Suche

Ohne weitere Angaben gilt ein festes Regelwerk. Für die Zahlen oben kommt die Suche dazu, hier für ResNet-18:

```bash
cargo build --release
target/release/kw search bench/graphs/resnet18.txt --db plaene.txt --learn bench/results/search.txt
```

Danach `options={"freezing": True, "plans": "plaene.txt"}` an `torch.compile` übergeben.

## Grenzen

- Nur Inferenz, nur auf `mps`, nur feste Shapes. Getestet ist ein einziger Rechner.
- Abgebildet sind 84 ATen-Operationen. Es fehlen zum Beispiel exaktes GELU, `avg_pool2d` und transponierte Faltungen. Was fehlt, ergibt einen Fehler mit dem Namen der Operation, nie einen stillen Rückfall.
- Die Suche läuft bisher nur für die Modelle aus `bench/models.py`. Für eigene Modelle fehlt noch der Befehl, der ihren Graphen schreibt; sie laufen mit dem festen Regelwerk.

## Aufbau

| Schritt | Crate |
|---|---|
| Graph von `torch.compile` übernehmen, Kernel auf MPS-Tensoren starten | `kw-python` |
| Graph-IR (was gerechnet wird) und Schleifen-IR (wie) | `kw-ir` |
| Fusion, Speicherlage, Speicherplan | `kw-passes` |
| Suche je Kernel und gelerntes Kostenmodell | `kw-search`, `kw-cost` |
| Metal-Quelltext erzeugen | `kw-codegen` |
| Übersetzen, ausführen, Zeit messen | `kw-runtime` |
| Referenz-Interpreter mit hergeleiteten Fehlerschranken | `kw-interp` |
| Programm `kw`: Differenztests, Suche, Messungen | `kw-cli` |

## Tests und Messungen

```bash
./check.sh        # ohne GPU, auch unter Linux: 10.000 Zufallsgraphen gegen PyTorch und mehr
./check-gpu.sh    # dieselben Graphen auf der GPU, dazu zufällige Pläne aus dem Suchraum
```

Zur Kontrolle der Tests selbst gibt es 14 absichtlich eingebaute Fehler, die alle gefunden werden müssen. Die Tabelle oben erzeugt `bench/gate_f.py` in rund 28 Minuten, am Netzteil und mit den Paketen aus `bench/probes/requirements.txt`.

## Mehr dazu

- [Abschluss](docs/abschluss.md): Ziel, Etappen und Grenzen auf einer Seite
- [Entscheidungen](DECISIONS.md): was gewählt wurde, was es kostet und woher Ideen stammen
- [Entwurf der Schleifen-IR](docs/design/00-ir.md)

## Lizenz

[MIT](LICENSE). Die Lizenzen der im Python-Modul mitgelinkten Bibliotheken stehen in [THIRD-PARTY-LICENSES.txt](THIRD-PARTY-LICENSES.txt).
