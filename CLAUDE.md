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
Rust liegt auf dem Mac unter `/opt/homebrew/opt/rustup/bin` und fehlt im PATH der Shell.
```bash
export PATH=/opt/homebrew/opt/rustup/bin:$PATH
uv venv --python 3.13 .venv && uv pip install --python .venv/bin/python -r tests/requirements.txt
./check.sh                                       # alles vor einem Commit ohne GPU, enthaelt Gate A (ca. 20 s)
./check-gpu.sh                                   # alles mit GPU, enthaelt Gate B (ca. 30 s)
crates/kw-python/build.sh                        # Python-Modul bauen, danach PYTHONPATH=crates/kw-python/python
crates/kw-python/wheel.sh                        # Wheel zum Weitergeben nach dist/
python3 crates/kw-python/licenses.py             # THIRD-PARTY-LICENSES.txt neu schreiben, wenn sich Abhaengigkeiten aendern
.venv/bin/python tests/test_torch.py Mapping     # ATen -> Graph-IR ohne GPU; ohne Argument auch die GPU-Tests
target/release/kw judge FALL AUSGABEN            # fremde Ausgaben gegen die Schranken eines Falls pruefen
.venv/bin/python bench/gate_c.py                 # Gate C: Kernelzahl, Speicher, Laufzeit je Modell (ca. 65 s, Rechner in Ruhe lassen)
.venv/bin/python bench/models.py NAME DATEI      # Graph-IR eines Testmodells schreiben, fuer kw profile
.venv/bin/python bench/probes/launch.py          # Aufwand je Aufruf gegen Eager und Inductor
target/release/kw fuzz --seeds 10000..310000 --jobs 10   # breiter Lauf auf anderen Seeds
target/release/kw fuzz --against metal --plans random    # zufaellige Plaene aus dem Suchraum, auch mit --against loops
target/release/kw show SEED                      # Zufallsfall ausgeben; `kw` allein zeigt alle Befehle
target/release/kw profile SEED|DATEI             # GPU-Zeit je Kernelstart gegen das Kostenmodell; --fixed N,A..B, --skip PASS
target/release/kw search bench/graphs/*.txt      # besten Plan je Kernel suchen, Ergebnis in bench/results/search.txt (5 min, Rechner in Ruhe lassen)
target/release/kw plans bench/graphs/*.txt       # Gate D: Funde abspielen, nachmessen, pruefen (55 s)
target/release/kw guided bench/graphs/*.txt      # Gate E: Kostenmodell gegen messende Suche, Zufall, Schaetzung (2,5 min)
target/release/kw learn bench/graphs/*.txt       # Kreuzvalidierung und Ablation des Kostenmodells ohne GPU (24 s)
target/release/kw search DATEI --db NEU --learn bench/results/search.txt   # Suche mit Kostenmodell, vier Messungen je Kernel
.venv/bin/python bench/gate_f.py                 # Gate F: vier Modelle gegen Eager und Inductor (25 min, Netzteil, Rechner in Ruhe lassen)
.venv/bin/python bench/gate_f.py bericht         # nur die Tabellen aus bench/results/gate_f.json
target/release/kw times DATEI --db PLAENE        # GPU-Zeit je Kernel mit Regelwerk und mit Fund
target/release/kw kernels SEED|DATEI             # Schleifen-IR und Metal-Quelltext eines Falls
target/release/kw replay --against metal DATEI   # Fall auf der GPU; --against loops ohne GPU
uv pip install --python .venv/bin/python -r bench/probes/requirements.txt   # zusaetzlich fuer capture.py
.venv/bin/python bench/probes/ulp_exhaustive.py  # Genauigkeit des Orakels ueber alle f32 (ca. 30 s)
docs/design/check.sh                             # IR-Entwurf prüfen, Stufen drucken
.venv/bin/python bench/probes/kernels_cpu.py     # Beispielkernel auf CPU-Shim gegen torch
.venv/bin/python bench/probes/nvrtc_latency.py   # NVRTC ohne GPU: Kompilierbarkeit und Latenz
.venv/bin/python bench/probes/capture.py gpt2    # Op-Abdeckung (resnet18|resnet50|mobilenet|gpt2|mamba)
.venv/bin/python bench/probes/ulp.py             # Genauigkeit des PyTorch-Orakels
```

## Architektur
`kw-ir` (Graph-IR und `loops`, je mit Verifier und Text) <- `kw-interp` (`eval` rechnet, `bounds` leitet Toleranzen her, `run_program` fuehrt die Schleifen-IR sequenziell aus). `kw-passes` (Graph -> Schleifen-IR) -> `kw-codegen` (MSL) -> `kw-runtime` (Trait `Backend`, Metal, Cache; `unsafe` nur hier und in kw-python). `kw-search` sucht je Kernel (`kw-passes::Problem`) den schnellsten Plan (`Schedule`) und misst dafuer; `bench/graphs/` haelt die Graphen der Korpusmodelle. `kw-cost` lernt aus der Messdatenbank, welcher Plan schnell ist, und ersetzt in der Suche die Messung. `kw-cli` vergleicht den Interpreter mit torch, Schleifen-IR oder GPU (Generator, Shrinker, Mutanten, Randwerte). `kw-python` baut Graphen aus FX (`python/kernelwright/ops.py`, Tabelle ATen -> Graph-IR) und haengt die Kernel an den Befehlspuffer von PyTorch (`src/mps.rs`); die Backend-Option `plans` nennt eine Messdatenbank mit gefundenen Plaenen. `tests/oracle.py` ist absichtlich unabhaengig vom Rust-Code. Fuzz-Funde landen verkleinert in `tests/cases/`.

Kernidee der Schleifen-IR: Semantik ist die sequenzielle Ausführung; `Exec` (Group/Thread/Seq/Unroll/Vector) ist nur eine Abbildung. Code: `crates/kw-ir/src/loops/`, Entwurf: `docs/design/00-ir.md`.
