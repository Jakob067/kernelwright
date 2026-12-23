# Stand

**Etappe:** A und B erfüllt (`docs/etappe-a.md`, `docs/etappe-b.md`). Als Nächstes C (Fusion, Speicherplanung). Branch `etappe-b`, nichts gepusht.

**Umgebung:** MacBook, Apple M5 Pro (6+12 CPU-Kerne, 20 GPU-Kerne), 24 GB, macOS 26.7.3, Metal 4. Rust 1.100.1, Python 3.13.18, torch 2.16.0 mit MPS. Kein Xcode, nur Command Line Tools: `metal` (Offline-Compiler) fehlt, `makeLibrary(source:)` zur Laufzeit funktioniert. Backend ist damit Metal (D13).

**Letzter Beweis:** `./check.sh` (22 s, ohne GPU) und `./check-gpu.sh` (32 s): 10.000 Graphen auf der GPU ohne Abweichung, 0,50 % unentscheidbar, 14/14 Mutanten, 217 Operationen auf Randwerten; MLP über torch.compile in f32, f16 und bf16 so genau wie Eager; 10.000 Läufe ohne Speicherzuwachs; Metal-Validierung ohne Meldung.

**Offen**
1. Zählen Bibliotheksaufrufe (MPS/MPSGraph) für Conv/Matmul im Endziel? Unser naives Matmul ist bei Batch 1024 12-mal langsamer. (Owner)
2. Risiko-Experimente R3 und R5 sind jetzt möglich (`docs/design/01-risiken.md`).
3. CI (`.github/workflows/ci.yml`) ist geschrieben, aber nie gelaufen: kein Push.
4. `capture.py` lief auf dem Mac noch nicht (torchvision, transformers nicht installiert).
5. Für die Zielmodelle fehlen Operationen in `ops.py`: ResNet 3, MobileNet 2, mamba 6, gpt2 7 (`docs/etappe-b.md`).

**Nächster Schritt:** Etappe C mit kurzem Entwurf beginnen: Fusion elementweiser Knoten und Reduktionen, Wiederverwendung der Zwischenpuffer.

**Hinweis:** Lange Downloads von PyPI werden auf diesem Rechner nach rund 12 MB je Verbindung langsam. Große Wheels in 10-MB-Bereichen laden und den SHA-256 prüfen.
