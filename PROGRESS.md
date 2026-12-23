# Stand

**Etappe:** A bis F erfüllt (`docs/etappe-a.md` bis `docs/etappe-f.md`), Zusammenfassung in `docs/abschluss.md`. Branch `etappe-f`, Pull Request gegen `main`.

**Umgebung:** MacBook, Apple M5 Pro (6+12 CPU-Kerne, 20 GPU-Kerne), 24 GB, macOS 26.7.3, Metal 4. Rust 1.100.1, Python 3.13.18, torch 2.16.0 mit MPS. Kein Xcode, nur Command Line Tools: `metal` (Offline-Compiler) fehlt, `makeLibrary(source:)` zur Laufzeit funktioniert. Backend ist damit Metal (D13).

**Letzter Beweis:** `./check.sh` und `./check-gpu.sh` grün. `bench/gate_f.py`: gegen den schnellsten von sechs Inductor-Modi ResNet-50 1,32x, EfficientNet-B0 1,74x, GPT-2 124M 1,35x, Mamba 130M 1,45x; Protokoll eingehalten.

**Offen**
1. Die CI (`.github/workflows/ci.yml`, Linux, ohne GPU) läuft mit dem Pull Request zum ersten Mal; ihr Ergebnis steht dort. Vorher geprüft ist nur eine Kopie mit abgeschaltetem macOS-Code auf dem Mac.
2. Risiko-Experimente R3 und R5 (`docs/design/01-risiken.md`) sind nicht gemacht.
3. Schmale Matrixprodukte (1x1-Faltungen) sind langsamer als Apples Bibliothek; Zahlen in `docs/etappe-f.md`.
4. Die Fusion nutzt noch die handgeschriebene Schätzung, nicht das gelernte Kostenmodell.
5. Nicht unterstützt: exakte GELU (`erf`), `avg_pool2d`, SDPA mit gruppierten Köpfen.

**Nächster Schritt:** Pull Request ansehen und zusammenführen; das entscheidet der Owner.

**Hinweis:** Lange Downloads von PyPI werden auf diesem Rechner nach rund 12 MB je Verbindung langsam. Große Wheels in 10-MB-Bereichen laden und den SHA-256 prüfen.
