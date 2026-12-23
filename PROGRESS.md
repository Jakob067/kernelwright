# Stand

**Etappe:** A erfüllt (`docs/etappe-a.md`). B: alle drei Gate-Teile grün (`./check-gpu.sh`), es fehlen Selbstreview und Bericht. Branch `etappe-b`, nichts gepusht.

**Umgebung:** MacBook, Apple M5 Pro (6+12 CPU-Kerne, 20 GPU-Kerne), 24 GB, macOS 26.7.3, Metal 4. Rust 1.100.1, Python 3.13.18, torch 2.16.0 mit MPS. Kein Xcode, nur Command Line Tools: `metal` (Offline-Compiler) fehlt, `makeLibrary(source:)` zur Laufzeit funktioniert. Backend ist damit Metal (D13).

**Letzter Beweis:** `./check.sh` (22 s, ohne GPU) und `./check-gpu.sh` (32 s): 10.000 Graphen auf der GPU ohne Abweichung, 0,50 % unentscheidbar, 14/14 Mutanten, 217 Operationen auf Randwerten; MLP über torch.compile in f32, f16 und bf16 so genau wie Eager; 10.000 Läufe ohne Speicherzuwachs; Metal-Validierung ohne Meldung.

**Offen**
1. Zählen Bibliotheksaufrufe (MPS/MPSGraph) für Conv/Matmul im Endziel? Bestimmt den Zuschnitt der Runtime in B. (Owner)
2. Risiko-Experimente R3 und R5 sind jetzt möglich (`docs/design/01-risiken.md`).
3. CI (`.github/workflows/ci.yml`) ist geschrieben, aber nie gelaufen: kein Push.
4. `capture.py` lief auf dem Mac noch nicht (torchvision, transformers nicht installiert).

**Nächster Schritt:** Review von B, Bericht `docs/etappe-b.md`, danach Etappe C (Fusion, Speicherplanung).

**Hinweis:** Lange Downloads von PyPI werden auf diesem Rechner nach rund 12 MB je Verbindung langsam. Große Wheels in 10-MB-Bereichen laden und den SHA-256 prüfen.
