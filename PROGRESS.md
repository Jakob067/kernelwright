# Stand

**Etappe:** A erfüllt (`docs/etappe-a.md`). B nicht begonnen. Branch `etappe-a`, nichts gepusht.

**Umgebung:** MacBook, Apple M5 Pro (6+12 CPU-Kerne, 20 GPU-Kerne), 24 GB, macOS 26.7.3, Metal 4. Rust 1.100.1, Python 3.13.18, torch 2.16.0 mit MPS. Kein Xcode, nur Command Line Tools: `metal` (Offline-Compiler) fehlt, `makeLibrary(source:)` zur Laufzeit funktioniert. Backend ist damit Metal (D13).

**Letzter Beweis:** `./check.sh`: 71 Rust-Tests, Entwurfsprüfung, 8 gespeicherte Fälle, 14/14 Mutanten, 10.000 Graphen ohne Abweichung, 0,23 % unentscheidbar. Zusätzlich 300.000 Graphen mit anderen Seeds ohne Abweichung.

**Offen**
1. Zählen Bibliotheksaufrufe (MPS/MPSGraph) für Conv/Matmul im Endziel? Bestimmt den Zuschnitt der Runtime in B. (Owner)
2. ULP-Schranken und Subnormal-Verhalten der Metal-Mathefunktionen aus der Metal-Spezifikation in D8 eintragen, vor dem ersten GPU-Test.
3. Risiko-Experimente R3, R4, R5 brauchen die Runtime (`docs/design/01-risiken.md`).
4. CI (`.github/workflows/ci.yml`) ist geschrieben, aber nie gelaufen: kein Push.
5. `capture.py` lief auf dem Mac noch nicht (torchvision, transformers nicht installiert).

**Nächster Schritt:** Etappe B. Schleifen-IR aus `docs/design/ir_types.rs` nach kw-ir, sequenzieller Interpreter dafür, Absenkung ohne Fusion, dann kw-codegen (MSL) und kw-runtime (Metal). Vor dem Codegen R4 messen: leerer Kernel auf MPS-Speicher von PyTorch, µs je Start.

**Hinweis:** Lange Downloads von PyPI werden auf diesem Rechner nach rund 12 MB je Verbindung langsam. Große Wheels in 10-MB-Bereichen laden und den SHA-256 prüfen.
