# Stand

**Etappe:** A erfüllt (`docs/etappe-a.md`). B läuft: erster Gate-Teil (Graphen aus A auf der GPU) grün, es fehlen torch.compile-Backend, MLP und Lecktest. Branch `etappe-b`, nichts gepusht.

**Umgebung:** MacBook, Apple M5 Pro (6+12 CPU-Kerne, 20 GPU-Kerne), 24 GB, macOS 26.7.3, Metal 4. Rust 1.100.1, Python 3.13.18, torch 2.16.0 mit MPS. Kein Xcode, nur Command Line Tools: `metal` (Offline-Compiler) fehlt, `makeLibrary(source:)` zur Laufzeit funktioniert. Backend ist damit Metal (D13).

**Letzter Beweis:** `./check.sh` (ohne GPU) und `./check-gpu.sh`: 10.000 Graphen auf der GPU ohne Abweichung, 0,53 % unentscheidbar, 14/14 Mutanten, 164 Operationen auf Randwerten, 400 Graphen mit Metal-Validierung.

**Offen**
1. Zählen Bibliotheksaufrufe (MPS/MPSGraph) für Conv/Matmul im Endziel? Bestimmt den Zuschnitt der Runtime in B. (Owner)
2. Risiko-Experimente R3, R4, R5 brauchen die Runtime (`docs/design/01-risiken.md`).
3. CI (`.github/workflows/ci.yml`) ist geschrieben, aber nie gelaufen: kein Push.
4. `capture.py` lief auf dem Mac noch nicht (torchvision, transformers nicht installiert).

**Nächster Schritt:** kw-python: PyO3-Bindings und torch.compile-Backend, das in den Befehlspuffer von PyTorch schreibt. Dabei R4 messen (µs je Start auf MPS-Speicher).

**Hinweis:** Lange Downloads von PyPI werden auf diesem Rechner nach rund 12 MB je Verbindung langsam. Große Wheels in 10-MB-Bereichen laden und den SHA-256 prüfen.
