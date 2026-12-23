# Stand

**Etappe:** Start (Entwurf) abgeschlossen. Etappe A nicht begonnen.

**Umgebung:** Entwurf entstand in einer Cloud-VM ohne GPU. Ab jetzt lokal auf dem Mac des Owners, kein Push (D13).

**Letzter Beweis**
- `docs/design/check.sh`: IR-Typen kompilieren mit `-D warnings`; relu/softmax gebaut, gedruckt (`docs/design/stages.txt`), sequenziell ausgewertet.
- `bench/probes/kernels_cpu.py`: CUDA-Quelltexte über CPU-Shim: relu bitgleich mit torch, softmax rel. Fehler 3,9e-6 gegen f64.
- `bench/probes/nvrtc_latency.py`: beide Kernel kompilieren mit NVRTC 13.2 für sm_90. Auf einer GPU lief noch nichts.

**Offen**
1. Mac prüfen: Chip, macOS, Metal, RAM, Rust, Python, torch/MPS. Kein Apple Silicon: stopp und Owner fragen.
2. Zählen Bibliotheksaufrufe (auf Metal: MPS/MPSGraph) für Conv/Matmul im Endziel? (Owner)
3. Zugesicherte ULP-Schranken der Metal-Mathefunktionen aus der Metal-Spezifikation in D8 eintragen, vor dem ersten GPU-Test.
4. Risiko-Experimente R3, R4, R5 brauchen die GPU (`docs/design/01-risiken.md`).

**Nächster Schritt:** 1. `docs/design/check.sh`, `ulp.py`, `ulp2.py`, `kernels_cpu.py` auf dem Mac ausführen (`nvrtc_latency.py` läuft dort nicht). 2. Etappe A: `crates/kw-ir` aus `docs/design/ir_types.rs`, danach kw-interp, dann Generator/Orakel/Shrinker in kw-cli. Von Etappe A existiert noch kein Code.
