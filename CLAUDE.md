# kernelwright

ML-Compiler in Rust: torch.compile-Backend -> Graph-IR -> Fusion -> Schleifen-IR -> GPU-Kernel, Variantenwahl per Suche mit gelerntem Kostenmodell. Ziel und Gates: `docs/auftrag.md`. Stand: `PROGRESS.md`. Entscheidungen: `DECISIONS.md`. Alle drei zu Sitzungsbeginn lesen, vor jedem Commit mit Architektur- oder Standänderung aktualisieren.

## Regeln
- „Fertig“ = Befehl ausgeführt, Ausgabe gezeigt. Tests, Toleranzen und Gates nie abschwächen.
- Keine Platzhalter, hartkodierten Ergebnisse oder stillen Fallbacks. Nicht unterstützt = klarer Fehler oder gezählter Fallback.
- Kein Spezialfall nach Modellname oder Shape. Kein übernommener Code aus tinygrad/TVM/Inductor; Ideenquellen in DECISIONS.md.
- APIs in der Doku bzw. den Headern der installierten Version prüfen, nicht aus dem Gedächtnis.
- Jeder Bug bekommt einen Regressionstest. Nach zwei Fehlversuchen: drei Hypothesen, billigste zuerst.
- Vor jedem Commit grün: `cargo fmt`, `cargo clippy -- -D warnings`, alle Tests.
- `unsafe` nur in kw-runtime und an FFI-Grenzen, mit SAFETY-Kommentar. Kein `unwrap` in Bibliothekscode.
- Crates erst anlegen, wenn ihre Etappe beginnt.
- Nichts pushen oder veröffentlichen ohne Freigabe des Owners. Lokal committen ist erlaubt.
- Stopp und fragen: Gate falsch/unerreichbar, schwer umkehrbare Architektur, Treiber/Dienste/Zugangsdaten, Änderungen außerhalb des Repos.
- Mit dem Owner auf Senior-Niveau, Deutsch, knapp: Entscheidungen, Trade-offs, Messwerte, Risiken.

## Befehle
```bash
uv venv --python 3.13 .venv && uv pip install --python .venv/bin/python -r bench/probes/requirements.txt
docs/design/check.sh                             # IR-Entwurf prüfen, Stufen drucken
.venv/bin/python bench/probes/kernels_cpu.py     # Beispielkernel auf CPU-Shim gegen torch
.venv/bin/python bench/probes/nvrtc_latency.py   # NVRTC ohne GPU: Kompilierbarkeit und Latenz
.venv/bin/python bench/probes/capture.py gpt2    # Op-Abdeckung (resnet18|resnet50|mobilenet|gpt2|mamba)
.venv/bin/python bench/probes/ulp.py             # Genauigkeit des PyTorch-Orakels
```

## Architektur
Kernidee der Schleifen-IR: Semantik ist die sequenzielle Ausführung; `Exec` (Group/Thread/Seq/Unroll/Vector) ist nur eine Abbildung. Typen: `docs/design/ir_types.rs`, Entwurf: `docs/design/00-ir.md`.
