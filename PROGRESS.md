# Stand

**Etappe:** A und B erfüllt (`docs/etappe-a.md`, `docs/etappe-b.md`). C läuft auf Branch `etappe-c`, nichts gepusht. Gebaut: Kacheln, Fusion, NHWC-Layout, Speicherplan, Vorbereitung fester Eingaben, Operationen für ResNet-18, MobileNetV3, GPT-2 und Mamba. Es fehlen der Bericht je Testmodell (Kernelzahl, Spitzenspeicher, Laufzeit mit und ohne Fusion), das eigene Review und `docs/etappe-c.md`.

**Umgebung:** MacBook, Apple M5 Pro (6+12 CPU-Kerne, 20 GPU-Kerne), 24 GB, macOS 26.7.3, Metal 4. Rust 1.100.1, Python 3.13.18, torch 2.16.0 mit MPS. Kein Xcode, nur Command Line Tools: `metal` (Offline-Compiler) fehlt, `makeLibrary(source:)` zur Laufzeit funktioniert. Backend ist damit Metal (D13).

**Letzter Beweis:** `./check.sh` und `./check-gpu.sh` grün: 10.000 Graphen auf Schleifen-IR und GPU ohne Abweichung, 14/14 Mutanten, 319 Operationen auf Randwerten, 14 Tests über torch.compile, kein Speicherzuwachs, Metal-Validierung ohne Meldung.

**Vorläufige Zeiten** (Einzelprozess, 30 Läufe, kein Protokoll; vor der GPU-Störung gemessen): ResNet-18 Eager 1,21 / kernelwright 1,43 / mit `freezing` 1,34 ms; MobileNetV3 1,64 / 0,68 / 0,66; GPT-2 klein 1,92 / 0,84 / 0,84; Mamba 3,52 / 0,20 / 0,19. Der Faktor 18 bei Mamba gilt bis zur Prüfung als Messfehler.

**Offen**
1. Zählen Bibliotheksaufrufe (MPS/MPSGraph) für Conv/Matmul im Endziel? Unser naives Matmul ist bei Batch 1024 12-mal langsamer. (Owner)
2. Risiko-Experimente R3 und R5 sind jetzt möglich (`docs/design/01-risiken.md`).
3. CI (`.github/workflows/ci.yml`) ist geschrieben, aber nie gelaufen: kein Push.
4. **GPU nach dem Endlos-Kernel (D43) neu starten, bevor gemessen wird.** Probe: `kw profile` auf einem winzigen Graphen muss rund 1 us zeigen, nicht 16 bis 60.
5. ResNet-18 ist langsamer als Eager. Offen: warum `freezing` nur 90 statt der 245 us Umpackzeit spart (`kw profile`, Zeile „Am Stueck“), Kacheln bei 7x7 und 14x14, BatchNorm der ersten Faltung landet im Pooling-Kernel.

**Nächster Schritt:** Nach dem Neustart Punkt 5 messen, dann `bench` für den Bericht zu Gate C.

**Hinweis:** Lange Downloads von PyPI werden auf diesem Rechner nach rund 12 MB je Verbindung langsam. Große Wheels in 10-MB-Bereichen laden und den SHA-256 prüfen.
