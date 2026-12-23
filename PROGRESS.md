# Stand

**Etappe:** A bis D erfüllt (`docs/etappe-a.md` bis `docs/etappe-d.md`). E läuft. Branch `etappe-d`, nichts gepusht.

**Umgebung:** MacBook, Apple M5 Pro (6+12 CPU-Kerne, 20 GPU-Kerne), 24 GB, macOS 26.7.3, Metal 4. Rust 1.100.1, Python 3.13.18, torch 2.16.0 mit MPS. Kein Xcode, nur Command Line Tools: `metal` (Offline-Compiler) fehlt, `makeLibrary(source:)` zur Laufzeit funktioniert. Backend ist damit Metal (D13).

**Letzter Beweis:** `./check.sh` und `./check-gpu.sh` grün. `kw plans bench/graphs/*.txt`: 328 Kernel aus zehn Modellen, Median 1,21x schneller als das feste Regelwerk, alle Differenztests bestanden; ganze Modelle 1,08x bis 2,00x.

**Offen**
1. Risiko-Experimente R3 und R5 sind jetzt möglich (`docs/design/01-risiken.md`).
2. CI (`.github/workflows/ci.yml`) ist geschrieben, aber nie gelaufen: kein Push.
3. ResNet-18 schlägt Eager noch nicht. Dort liegt die Zeit in 3x3-Faltungen mit 7x7 und 14x14 Bildpunkten.

**Nächster Schritt:** E: Merkmale, Gradient Boosting in Rust (`kw-cost`), Kreuzvalidierung nach Modell und Kernel-Familie, Einbau in die Suche.

**Hinweis:** Lange Downloads von PyPI werden auf diesem Rechner nach rund 12 MB je Verbindung langsam. Große Wheels in 10-MB-Bereichen laden und den SHA-256 prüfen.
