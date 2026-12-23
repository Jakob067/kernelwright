# Stand

**Etappe:** A bis E erfüllt (`docs/etappe-a.md` bis `docs/etappe-e.md`). F läuft. Branch `etappe-d`, nichts gepusht.

**Umgebung:** MacBook, Apple M5 Pro (6+12 CPU-Kerne, 20 GPU-Kerne), 24 GB, macOS 26.7.3, Metal 4. Rust 1.100.1, Python 3.13.18, torch 2.16.0 mit MPS. Kein Xcode, nur Command Line Tools: `metal` (Offline-Compiler) fehlt, `makeLibrary(source:)` zur Laufzeit funktioniert. Backend ist damit Metal (D13).

**Letzter Beweis:** `./check.sh` und `./check-gpu.sh` grün. `kw guided bench/graphs/*.txt`: auf ungesehenen Kerneln im Median 0,9 % langsamer als die messende Suche bei 13x weniger Messungen. D: 328 Kernel, Median 1,21x schneller als das feste Regelwerk.

**Offen**
1. Risiko-Experimente R3 und R5 sind jetzt möglich (`docs/design/01-risiken.md`).
2. CI (`.github/workflows/ci.yml`) ist geschrieben, aber nie gelaufen: kein Push.
3. ResNet-18 schlägt Eager noch nicht. Dort liegt die Zeit in 3x3-Faltungen mit 7x7 und 14x14 Bildpunkten.

**Nächster Schritt:** F: gefundene Pläne im torch.compile-Backend, Messung der vier Modelle aus D48 gegen Eager und Inductor nach Protokoll.

**Hinweis:** Lange Downloads von PyPI werden auf diesem Rechner nach rund 12 MB je Verbindung langsam. Große Wheels in 10-MB-Bereichen laden und den SHA-256 prüfen.
