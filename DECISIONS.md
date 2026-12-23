# Entscheidungen

Format: Entscheidung | Alternativen | Grund | Quelle. „Messung“ verweist auf `bench/probes/results/`.

**D1 Hash-consed SSA-Arena, topologisch per Konstruktion.** Alternative: petgraph, Zeigergraph. Azyklizität ist damit kein Verifier-Fall, sondern eine ID-Ordnung. Preis: Pässe bauen neu statt zu mutieren.

**D2 Zwei Ops über den Auftrag hinaus: `Gather` und `Window`.**
- `Gather`: Embedding/Index ist mit dem vorgegebenen Satz nur als One-Hot-Reduktion über das ganze Vokabular ausdrückbar (O(V) pro Token). Messung: gpt2 braucht `embedding` und `index`, mamba `embedding`.
- `Window` (o*stride + k*dilation): Conv/Pooling ginge über expand+reshape+slice, hinge dann aber an der Stärke der Mod/Div-Vereinfachung. Idee der Alternative: tinygrad (`_pool`).
- Preis: zwei weitere Fälle in Interpreter, Verifier, Codegen.

**D3 Matmul/Conv als `Composite`-Knoten mit definierter Zerlegung.** Alternative: sofort zerlegen und per Mustersuche wiederfinden. Wiedererkennen nach Vereinfachung ist fragil; der Knoten kann später Bibliotheksaufruf oder zerlegt werden. Der Interpreter wertet immer die Zerlegung aus.

**D4 Reduktion ist kein Schleifentyp.** Abweichung vom Auftrag (Art: parallel|sequenziell|Reduktion|ausgerollt|vektorisiert). `carries` (was wird reduziert) ist orthogonal zu `Exec` (wo läuft es); sonst sind ausgerollte und Thread-parallele Reduktionen nicht darstellbar, softmax braucht beide.

**D5 Semantik der Schleifen-IR = sequenzielle Ausführung.** Alternative: Barrieren und Parallelität als Semantik. Vorteil: jede Variante ist ohne GPU gegen den Interpreter prüfbar, Gültigkeit eines Schritts ist eine lokale Bedingung. Preis: Kernel, deren Korrektheit auf echter Nebenläufigkeit beruht (Atomics, Group-übergreifende Reduktion), sind nicht darstellbar.

**D6 Gleitkomma-Freiheiten sind explizit (`Fp`).** Backend-Flags immer `--fmad=false --ftz=false --prec-div=true --prec-sqrt=true`; NVRTC-Default wäre `fmad=true` (nvrtc.h, 13.2). FMA nur über `Step::Contract`, Summenumordnung nur mit `reassoc_sum`. Vor Etappe F muss Contract an sein, sonst verschenken wir Durchsatz gegen Inductor.

**D7 Sonderwerte.** `max(a,b) = a>=b || a!=a ? a : b`; relu(x) = max(x, 0). Deckt sich mit torch-CPU inkl. relu(-0) = -0 und NaN-Propagation (Messung ulp.txt). sum([]) = +0.0, sum([-0,-0]) = +0.0. max-Reduktion über leere Achse: Fehler. Vorzeichen der Null bei `Reduce(Max)` ist unspezifiziert, weil es von der Reihenfolge abhängt.

**D8 Toleranzen (vor dem ersten Test festgelegt).** Feste ULP-Grenzen auf Graph-Ausgaben sind unbrauchbar: Auslöschung verstärkt beliebig, die Grenze wäre entweder falsch-rot oder wertlos. Stattdessen laufende Fehleranalyse: der Interpreter führt je Element eine Schranke e mit, die Toleranz ist die Summe der Schranken beider Seiten. u = 2^-24 (f32), 2^-11 (f16), 2^-8 (bf16).

| Klasse | Lokaler Fehler je Op | Begründung |
|---|---|---|
| Bool, Integer, Vergleich, Select, View, Gather | exakt | keine Rundung |
| add, sub, mul, div, sqrt, recip, cast | 1 ULP | korrekt gerundet wäre 0,5; torch-CPU weicht bei sqrt bis 1 ULP ab (Messung) |
| exp, log, sin, cos, tanh; PyTorch vs. Interpreter | 2 ULP | 1 ULP gemessen auf 2 x 20 Mio. Stichproben, nicht erschöpfend, daher +1 |
| dieselben, GPU vs. Interpreter | **offen** | aus der CUDA-Doku zu übernehmen, siehe PROGRESS |
| sum über n | min(n-1, 4·√n)·u·Σ\|x\| | Interpreter summiert in f64. n-1 ist der Worst Case jeder Reihenfolge, aber ab n ≈ 10^6 wertlos (6 % relativ). 4·√n ist die probabilistische Schranke (Higham/Mary 2019) mit λ = 4; sie wird absichtlich rot, wenn eine f32-Summe stagniert (z. B. 10^8 Einsen sequenziell) |
| max | exakt bis auf ±0 | |

NaN muss auf NaN treffen, Inf auf gleiches Inf. Elemente, deren Vergleich/Overflow/Null-Vorzeichen innerhalb e kippt, sind „unentscheidbar“: gezählt, berichtet, höchstens 1 % aller Elemente eines Laufs, sonst ist das Gate rot. Preis: der Interpreter bekommt einen zweiten Wert je Element; er liegt in einem eigenen Modul, damit die Referenz selbst simpel bleibt. torch-CPU bleibt gemessen unter 0,1·u·Σ|x| (n = 10^3 bis 10^8, normalverteilt).

**D9 Kein `__restrict__` bei In-place-Wiederverwendung.** Sobald die Speicherplanung (C) Ein- und Ausgabe teilt, wäre es UB. Codegen muss Aliasing aus dem Plan erhalten.

**D10 Korpus für D/E getrennt von F.** Drei Modelle liefern zu wenige Kernel-Familien für einen Split nach Familie UND Modell. Training auf anderen Modellen; die F-Modelle werden für das Kostenmodell nie gesehen.

**D11 Abhängigkeiten bisher:** nur Python-Sonden (torch, torchvision, transformers; Versionen in `bench/probes/requirements.txt`). Keine Rust-Crates.

**D12 `rem` (fmod) prüft das Orakel in f64.** `torch.fmod` liefert in f32 NaN, sobald |a/b| > f32-Maximum ist (Messung: 246.055 von 2 Mio. zufälligen Bitmustern); über f64 waren alle 2 Mio. exakt. `pow`: 2 ULP wie exp/log, gemessen maximal 1 (`ulp2.txt`).

**D13 Zielrechner ist der Mac des Owners, alles lokal, kein Push (Owner).** Damit Backend Metal, sofern Apple Silicon; das ist noch zu prüfen. Preis: Inductor auf MPS ist laut eigenem Quelltext ein Prototyp (`docs/design/00-ir.md`), ein Sieg dort trägt das Endziel nur eingeschränkt. Alle ULP-Messungen stammen von x86/AVX-512 und sind auf dem Mac zu wiederholen.
