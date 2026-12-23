# Stand

**Etappe:** A, B und C erfüllt (`docs/etappe-a.md`, `docs/etappe-b.md`, `docs/etappe-c.md`). D läuft (`docs/design/03-suche.md`). Branch `etappe-d`, nichts gepusht.

**Umgebung:** MacBook, Apple M5 Pro (6+12 CPU-Kerne, 20 GPU-Kerne), 24 GB, macOS 26.7.3, Metal 4. Rust 1.100.1, Python 3.13.18, torch 2.16.0 mit MPS. Kein Xcode, nur Command Line Tools: `metal` (Offline-Compiler) fehlt, `makeLibrary(source:)` zur Laufzeit funktioniert. Backend ist damit Metal (D13).

**Letzter Beweis:** `./check.sh` (21 s) und `./check-gpu.sh` grün: 10.000 Graphen auf Schleifen-IR und GPU ohne Abweichung, auch mit jedem Pass einzeln abgeschaltet; 14/14 Mutanten. `bench/gate_c.py`: MobileNetV3 2,5x, GPT-2 klein 2,4x, Mamba 20x schneller als Eager, ResNet-18 0,93x (mit `freezing` gleichauf).

**Offen**
1. Risiko-Experimente R3 und R5 sind jetzt möglich (`docs/design/01-risiken.md`).
2. CI (`.github/workflows/ci.yml`) ist geschrieben, aber nie gelaufen: kein Push.
3. ResNet-18 schlägt Eager noch nicht. Dort liegt die Zeit in 3x3-Faltungen mit 7x7 und 14x14 Bildpunkten.

**Nächster Schritt:** D: Suchraum und Beam Search stehen und sind gefuzzt. Messplatz je Aufgabe (`kw search`) läuft. Es fehlen Messdatenbank, Differenztest je Fund, Korpus mit mindestens 50 Kerneln, Gate.

**Hinweis:** Lange Downloads von PyPI werden auf diesem Rechner nach rund 12 MB je Verbindung langsam. Große Wheels in 10-MB-Bereichen laden und den SHA-256 prüfen.
