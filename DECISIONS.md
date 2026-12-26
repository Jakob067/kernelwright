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
| exp, log, sin, cos, tanh; PyTorch vs. Interpreter | 2 ULP zwischen gerundeten Werten | x86: 1 ULP auf Stichproben. M5 Pro: erschöpfend über alle 2^32 f32 höchstens 1 (exp, log, tanh) bzw. 2 (sin, cos), `m5pro/ulp_exhaustive.txt` |
| dieselben, Metal vs. Interpreter | f32: 4 ULP (exp, log, sin, cos), 5 (tanh), 16 (pow); f16, bf16: 1 ULP | Metal-Spezifikation 4.1, Tabellen 8.1, 8.3, 8.4, siehe D21 |
| sum über n | min(n-1, 4·√n)·u·Σ\|x\| | Interpreter summiert in f64. n-1 ist der Worst Case jeder Reihenfolge, aber ab n ≈ 10^6 wertlos (6 % relativ). 4·√n ist die probabilistische Schranke (Higham/Mary 2019) mit λ = 4; sie wird absichtlich rot, wenn eine f32-Summe stagniert (z. B. 10^8 Einsen sequenziell) |
| max | exakt bis auf ±0 | |

NaN muss auf NaN treffen, Inf auf gleiches Inf. Elemente, deren Vergleich/Overflow/Null-Vorzeichen innerhalb e kippt, sind „unentscheidbar“: gezählt, berichtet, höchstens 1 % aller Elemente eines Laufs, sonst ist das Gate rot. Preis: der Interpreter bekommt einen zweiten Wert je Element; er liegt in einem eigenen Modul, damit die Referenz selbst simpel bleibt. torch-CPU bleibt gemessen unter 0,1·u·Σ|x| (n = 10^3 bis 10^8, normalverteilt).

**D9 Kein `__restrict__` bei In-place-Wiederverwendung.** Sobald die Speicherplanung (C) Ein- und Ausgabe teilt, wäre es UB. Codegen muss Aliasing aus dem Plan erhalten.

**D10 Korpus für D/E getrennt von F.** Drei Modelle liefern zu wenige Kernel-Familien für einen Split nach Familie UND Modell. Training auf anderen Modellen; die F-Modelle werden für das Kostenmodell nie gesehen.

**D11 Abhängigkeiten bisher:** nur Python-Sonden (torch, torchvision, transformers; Versionen in `bench/probes/requirements.txt`). Keine Rust-Crates.

**D12 `rem` (fmod) prüft das Orakel in f64.** `torch.fmod` liefert in f32 NaN, sobald |a/b| > f32-Maximum ist (Messung: 246.055 von 2 Mio. zufälligen Bitmustern); über f64 waren alle 2 Mio. exakt. `pow`: 2 ULP wie exp/log, gemessen maximal 1 (`ulp2.txt`).

**D13 Zielrechner ist der Mac des Owners, alles lokal, kein Push (Owner).** Damit Backend Metal, sofern Apple Silicon; das ist noch zu prüfen. Preis: Inductor auf MPS ist laut eigenem Quelltext ein Prototyp (`docs/design/00-ir.md`), ein Sieg dort trägt das Endziel nur eingeschränkt. Alle ULP-Messungen stammen von x86/AVX-512 und sind auf dem Mac zu wiederholen. Nachtrag 2026-12-23: Der Owner hat Push und Merge des Stands A bis F freigegeben, das Repo ist öffentlich. Jeder weitere Push braucht wieder eine Freigabe.

**D14 Umfang der Graph-IR in Etappe A.** `Dense` aus dem Entwurf entfällt: Gewichte kommen über torch.compile als Eingaben, ein zweiter Weg hätte keinen Nutzer. Div/Rem/Pow nur auf Gleitkomma, weil torch Integer-Division durch 0 als Fehler behandelt. Float -> Integer außerhalb des Zielbereichs und für NaN ist unspezifiziert (torch-CPU: plattformabhängig).

**D15 Composite ist nur bis auf Kontraktion festgelegt.** In Matmul/Conv darf eine Implementierung mul+add zu FMA zusammenziehen, breiter akkumulieren und den Startwert der Summe wählen. Produkte, die nur durch Rundung überlaufen, sind deshalb unentscheidbar, das Vorzeichen einer Null ist frei. Außerhalb von Composite gilt D6 unverändert. Gefunden durch den Fuzzer (BLAS). Alternative: exakte Zerlegung verlangen; dann wäre jede echte BLAS falsch.

**D16 conv2d prüft das Orakel in f64** (wie `rem`, D12). torch-f32 liefert auf dem M5 Pro bei 3x3-Kernen NaN statt inf und 1208,913 statt 1208,953; vermutlich Winograd, nicht am Quelltext geprüft. Folge für F: Ausgabevergleich mit Eager-PyTorch braucht bei Convs eine eigene, vorher festgelegte Toleranz.

**D17 Schranken als Intervalle, unabhängig vom Interpreter-Wert.** Referenz UND Gegenseite müssen im Intervall liegen. Die erste Fassung nahm den Referenzwert ins Intervall auf und hätte dadurch falsche Interpreter-Ergebnisse gedeckt; gefunden durch Mutanten. Alternative Ableitungen (lineare Fehleranalyse): an Knicken und Polen falsch.

**D18 Mutanten gehören zum Gate.** 14 absichtlich falsche Semantiken müssen gefunden werden. Preis: rund 15 s je Lauf. Ohne sie wären D17 und ein Zirkelschluss in den Schranken unbemerkt geblieben.

**D19 Große Tensoren nur für Reduktionen.** Jeder 250. Graph reduziert 2^17 bis 2^20 Elemente, gerechnet wird danach nur mit dem Ergebnis. Vorher stellten 0,4 % der Graphen 95 % der Elemente und verdeckten, dass kleine Graphen mit 1,29 % über dem Deckel für unentscheidbare Elemente lagen.

**D20 Keine Rust-Abhängigkeiten in Etappe A.** Eigene f16/bf16-Umwandlung (erschöpfend getestet) und SplitMix64, damit Seeds nicht von Bibliotheksversionen abhängen.

**D21 GPU-Schranken kommen aus der Metal-Spezifikation 4.1 (4. Juni 2026), festgelegt vor dem ersten GPU-Lauf.**
- ULP-Werte aus den Tabellen 8.1 (f32, `precise`), 8.3 (half) und 8.4 (bfloat). pow auf half steht dort nicht und bfloat hat keine Mathefunktionen: beides rechnet der Codegen in f32 und rundet einmal, macht höchstens 0,5 + 16/2^13 ULP.
- Subnormale dürfen vor und nach jeder Rechenoperation 0 werden, Vorzeichen frei (8.1, 8.5). Ausgenommen sind Bitbewegungen (View, Select, Gather, Kopien) und Umwandlungen nach half (8.6). Das ist Hardware-Verhalten: PyTorch-Eager auf MPS rechnet 1e-40·1 = 0. Vergleiche mit subnormalen Operanden sind damit unentscheidbar und fallen unter den 1-%-Deckel.
- Rundung: korrekt gerundet, aber wahlweise zur geraden Zahl oder zur Null (8.2). Beides liegt innerhalb der 1 ULP aus D8.
- `math_mode(safe)` lässt FMA innerhalb eines Ausdrucks zu (1.6.3). Der Codegen setzt deshalb zusätzlich `#pragma METAL fp contract(off)`, sonst wäre D6 verletzt.
- Alternative: erst messen, dann die Schranke setzen. Verworfen, das wäre eine nachträglich passend gemachte Toleranz.

**D22 Schleifen-IR startet kleiner als der Entwurf.** Drin sind Group/Thread/Seq, flache Indizes, geschachtelte Reduktionen und `Let` (abgeleitete Variable, Rumpf läuft nur im Bereich; ersetzt `Guard`). Nicht drin: Unroll, Vector, Shared-/Local-Speicher, FMA, Reduktion über Threads. Sie kommen mit ihrem ersten Nutzer in C/D. Preis: eine Reduktion auf ein Element läuft in einem einzigen Thread, bis D sie verteilt. Totale Semantik: Pad lädt mit begrenztem Index und wählt danach, Gather begrenzt den Index auf die Achse. Kein Kernel kann damit außerhalb lesen, auch nicht bei falschen Daten; ein Index außerhalb liefert dann aber einen beliebigen Wert statt eines Fehlers.

**D23 Indexvereinfachung darf Wertebereiche nie vergrößern.** Davon hängen die Beweise „im Puffer“ und „Division nur auf nichtnegativen Werten“ ab. Die erste Fassung ersetzte `2·(i mod 2) + i div 2` durch `2·i - 3·(i div 2)`: gleicher Wert, Bereich -3..6 statt 0..3. Geprüft an 20.000 Zufallsausdrücken.

**D24 Summen in Blöcken von rund √n, akkumuliert in f32.** Die Rundungstiefe bleibt so unter min(n-1, 4·√n), das ist die Toleranz aus D8. Eine durchlaufende f32-Summe kann sie ab n = 18 verletzen. f16/bf16 werden einmal am Ende gerundet. Preis: zwei Schleifen statt einer. Idee: blocked summation, Higham, Accuracy and Stability, Kap. 4.

**D25 Metal-Codegen: was die Gegenproben erzwungen haben.** (a) bf16 liegt im Kernel als `ushort`-Bitmuster und wird nur zum Rechnen umgedeutet; als `bfloat` ausgewählte subnormale Werte kamen als 0 an. (b) `rem` rechnet auch für half in f32: `fmod(half)` liefert +0 statt -0 für negative Vielfache, das Ergebnis ist in f32 exakt. (c) Konstanten als Bitmuster. (d) Indizes in `int`, wenn die Summe der Beträge aller Terme in 31 Bit passt, sonst `long`; Division immer vorzeichenlos.

**D26 Abhängigkeiten der Runtime: `objc2`, `objc2-foundation`, `objc2-metal`.** Typgeprüfte, aus den Apple-Headern erzeugte Bindings; nur auf macOS, nur mit den benutzten Features. Alternativen: `metal` (als veraltet markiert, verweist auf objc2), eigene `msgSend`-Aufrufe (viel mehr eigenes `unsafe`).

**D27 Kompilier-Cache: Schlüssel ist der Kernel selbst, nur im Speicher.** Struktureller Vergleich statt Hash des Quelltexts, damit keine Kollision möglich ist. Ab 1024 Einträgen fliegen unbenutzte Kernel hinaus; ohne Grenze meldete der Treiber bei 46.000 Kerneln „exceeded compiled variants footprint limit“. Kein eigener Platten-Cache: macOS hält einen je Programm (Gate A auf der GPU: 13,4 s beim ersten, 5,8 s beim zweiten Lauf).

**D28 GPU-Gate besteht aus vier Teilen.** Zufallsgraphen, Mutanten, Randwerte (`kw edges`: jede Operation auf allen 16-Bit-Mustern und auf Paaren von Sonderwerten) und ein Teillauf mit Apples Shader-Validierung. Letztere schreibt ihre Meldungen nur ins Systemlog und liefert bei Fehlzugriffen still 0; deshalb `MTL_SHADER_VALIDATION_REPORT_TO_STDERR=1` und ein Test, der einen absichtlichen Fehlzugriff verlangt.

**D29 half-Division läuft als `half(float(a) * (1.0f / float(b)))`.** Der Metal-Compiler macht aus `a / c` mit konstantem c eine Multiplikation mit dem gerundeten Kehrwert, auch mit `math_mode(safe)`. Gemessen: 24–32 % falsch gerundet, bis 1,41 ULP; laut Tabelle 8.3 der Spezifikation ist korrekt gerundet zugesichert. `half(float(a) / float(b))` verengt er zurück auf half, das hilft nicht. f32 und bf16 sind nicht betroffen. Die neue Form ist für alle 2^20 Mantissenpaare korrekt gerundet (Test in kw-codegen). Gefunden durch 2 von 50.000 Zufallsgraphen; `kw edges` prüft seitdem jede zweistellige Operation auch mit konstantem Operanden. Toleranz unverändert.

**D30 Matmul/Conv auf f16/bf16 rechnen in f32 und runden einmal; die Summenschranke wird enger.** Vorher rundete die Zerlegung jedes Produkt auf den schmalen Typ: Fehler gegen f64 1,4- bis 1,75-mal so groß wie bei Eager-PyTorch, und `300·300` lief in f16 über. Jetzt gleichauf (Faktor 1,00; f32: 0,28 bis 0,54). Die Casts liegen im selben Kernel, kosten also keinen Puffer. Die Schranke aus D8 rechnete für f16/bf16-Summen noch mit der Rundungseinheit des schmalen Typs und hätte eine schmal akkumulierende Implementierung durchgelassen; jetzt gilt u = 2^-24 plus eine Rundung am Ende. PyTorch-CPU hält das ebenfalls ein (10.000 Graphen, alle Randwerte). Offen: `linear` mit Bias rundet zweimal (Faktor 1,33 bis 1,45), bis C beides fusioniert.

**D31 Genauigkeit ganzer Netze: Fehler gegen f64 höchstens doppelt so groß wie der von Eager-PyTorch.** Normweise gemessen, Bezug ist der genauere Lauf von CPU und MPS; festgelegt vor der Messung. Die Intervalle aus D17 taugen hier nicht: sie wachsen je Schicht um rund √n (f16-MLP: 640 von 640 Ausgaben unentscheidbar). Dasselbe Kriterium gilt je Operation, dort gegen Eager auf derselben GPU: eine Abbildung, die zu oft rundet, weitet ihre eigenen Intervalle und fällt sonst nicht auf. Dieser Bezug ist nach der Messung gewählt: `exp`, `log`, `pow` in f32 sind auf der GPU bis 2,7-mal ungenauer als auf der CPU, aber genau so wie Eager-MPS (dieselben Metal-Funktionen); absolut begrenzt sie D21.

**D32 ATen -> Graph-IR: PyTorchs Core-ATen-Zerlegung plus eigene Tabelle (70 Einträge).** Was fehlt, ist ein Fehler, der alle fehlenden Operationen nennt; kein Rückfall auf Eager. Alternative: mehr Zerlegungen von PyTorch nehmen; die runden f16/bf16 nach jedem Schritt. Zusammengesetztes (Softmax, LayerNorm, GELU, Potenzen) rechnet deshalb in f32 und rundet einmal, wie ATen. Python-Zahlen: `mul` und `div` nehmen ihren f32-Wert, alle anderen Operationen den auf den Tensor-Typ gerundeten (gemessen auf CPU und MPS; bei `fmod` und `pow` sind sich beide uneins, wir folgen der CPU). Die exakte GELU braucht `erf`, das weder die Graph-IR noch Metal hat. Feste Formen verlangen `torch.compile(..., dynamic=False)`, sobald ein Modell mehrere Formen sieht.

**D33 Kernel laufen im Befehlspuffer von PyTorch.** Über die öffentlichen Funktionen `get_dispatch_queue`, `get_command_buffer` und `commit` aus `torch/mps.h`, geladen mit `dlsym`: keine Kopien, Programmreihenfolge mit Eager-Operationen. Alternativen: eigene Warteschlange mit `MTLSharedEvent` (Synchronisation auf beiden Seiten), C++-Shim gegen die torch-Header (zweites Build-System). Preis: Bindung an Interna, deshalb Fehler bei jeder anderen Version als 2.16. `commit` je Aufruf kostet rund 6 der 8 µs Grundaufwand; ohne es liefe die GPU erst los, wenn PyTorch das nächste Mal abschickt. Messwerte: `m5pro/launch.txt`.

**D34 Abhängigkeiten von kw-python: `pyo3` (Auftrag), `libc` (`dlopen`, `dlsym`), `objc2` (schon in der Runtime).** Kein maturin: `crates/kw-python/build.sh` baut mit cargo und verlinkt das Modul in das Paket. Preis: kein Wheel, bis jemand eines braucht.

**D35 Leck-Gate misst drei Größen, jede mit einem absichtlichen Leck geprüft.** Prozessspeicher (`phys_footprint`, höchstens 100 Byte je Lauf, vorher festgelegt), belegte Puffer in PyTorchs Allokator und Metals `currentAllocatedSize` (beide 0). Metals Zähler allein übersieht verlorene Ausgaben, weil sie aus einem schon belegten Heap kommen.

**D36 Matmul und Conv laufen als selbst erzeugte Kacheln über `matmul2d` (MetalPerformancePrimitives), nicht als MPS-Aufruf.** Damit ist die offene Frage nach Bibliotheksaufrufen beantwortet, ohne sie zu brauchen. `matmul2d` ist eine Funktion der Shadersprache; Kachelgröße, Schleifen, Layout und alles nach der Summe erzeugen wir. Sonde `bench/probes/tiles.py`: 22 von 22 Fällen mit ReLU mindestens so schnell wie Eager (f32 1,2- bis 2,7-mal, f16 1,05- bis 5,8-mal), Fehler gegen f64 höchstens 1,7-mal Eager. Zwischen bester und schlechtester Kachel liegen Faktoren von 1,2 bis 5. Preis: macOS 26 und rund 90 ms Kompilierzeit je Kernel, sobald der Header eingebunden ist; der Vorteil hängt an den Matrixeinheiten des M5.

**D37 Conv = Summe von Matmul-Kacheln über die Fensterzeilen.** Fensterspalte und Kanal sind in NHWC zusammenhängend und werden eine innere Dimension. Idee: Batch-Reduce-GEMM (Georganas et al., 2020). Alternative: `convolution2d` aus derselben Bibliothek; bei der Mehrzahl der probierten Kachelgrößen normweise Fehler um 0,3, ohne Fehlermeldung.

**D38 Der Kernel-Bauer plant selbst; `parallelize` als eigener Umbau entfällt.** Er bekommt einen `Schedule` und baut direkt den fertigen Kernel: Werte stehen im äußersten Rumpf, der ihre Indizes kennt; Achsen, von denen nicht alle Reduktionen abhängen, werden innere Schleifen; Reduktionen entlang des Speichers laufen auf den 32 Spuren einer SIMD-Gruppe. Verworfen: den naiven Kernel nachträglich umbauen; ihm sieht man nicht mehr an, was Spur oder Kachel sein könnte. Preis: zwei Durchläufe je Kernel, der erste zeigt die Abhängigkeiten. Der Beweis disjunkter Stores liest die Adresse jetzt als Ziffernfolge (v, v div n, v mod n) und setzt Kachelvariablen nur ein, wenn es ohne nicht geht.

**D39 Fusion macht Compiler-Umformungen sichtbar, die einzeln nicht auftreten.** Auf Werten, die aus half oder bfloat stammen, rechnet Metal `sqrt` und `1/x` in einer Fassung, die bei 13 % bzw. 7 % der Werte 1 ULP danebenliegt, auch mit `precise::` und `math_mode(safe)`; `float(bool) * -3.0f` liefert +0 statt -0. Ersatz mit gleichem Wert: `sqrt(max(x, -INFINITY))`, `copysign(1, x) / fabs(x)`, `b ? 1 : 0`. `kw edges` prüft deshalb jede Operation auch zwischen zwei Umwandlungen. Ersetzt außerdem die Form aus D29: über alle 2^32 half-Paare waren 5.980 Quotienten falsch gerundet (subnormale Ergebnisse); `half((float(a)*2) / (float(b)*2))` hat dort und für 370 Konstanten keinen Fehler.

**D40 Eine Fusionsregel: geschätzte Zeit der betroffenen Kernel sinkt oder bleibt gleich.** Von den Ausgaben her wird jeder Knoten probeweise in alle Kernel gezogen, die ihn laden. Damit braucht es keine Liste erlaubter Muster; Doppelarbeit, zu wenig parallele Zeilen, zweites Matrixprodukt und Puffergrenze fallen aus der Schätzung. Modell: Start + max(Rechenschritte, Bytes), Konstanten mit `kw profile` auf dem M5 Pro gemessen (Abweichung in den Mikrofällen unter 35 %). Preis: gilt für diese GPU, bis E ein gelerntes Modell hat; der Pass baut je Knoten die Kernel seiner Leser neu.

**D41 Speicherlage der Faltungen als Umbau des Graphen.** `layout` ersetzt die Eingabe einer Faltung durch die gespeicherte View `Pad(Permute(x))` in NHWC mit dem größten verlangten Rand und das Gewicht durch OHWI; alle anderen Leser bekommen die Umkehrung als View. Der Rand steht fest im Puffer und wird nie überschrieben. 1x1 ohne Rand wird Matmul. Verworfen: Achsenreihenfolge als Eigenschaft des Puffers; so bleibt es Graph-IR, die der Interpreter prüft. Preis: Puffer mit Rand sind von der Wiederverwendung ausgenommen. Wirkung: ResNet-18 31 -> 1,4 ms.

**D42 Feste Eingaben: ein Programm hat vorbereitende Starts, die nur einmal laufen.** Der Verifier spielt zwei Läufe durch, der Interpreter und die GPU-Prüfung rechnen sie. Für Konstanten immer an, für Gewichte nur mit `options={"freezing": True}`: Änderungen erkennen wir an Speicher und Version, aber Schreiben über `.data` erhöht keine Version. In F bekommt Inductor `freezing` ebenfalls.

**D43 Kernel mit geschätzt über 10 s werden abgelehnt (`TooSlow`).** Anlass: Vorbereitung zählte mit Kosten 0, dadurch war jede Doppelarbeit umsonst, und ein Kernel mit 10^22 Iterationen ging an die GPU. Metal brach ihn nicht ab; auch nach dem Ende des Prozesses blieb die GPU ausgelastet und 25- bis 60-mal langsamer. Vorbereitung zählt jetzt ein Tausendstel, und die Grenze gilt für jeden Kernel.

**D44 Feste Kachelregel: groß, solange es genug Kacheln gibt.** 32x32 oder 16x32, wenn mindestens 400 Kacheln entstehen (etwa 20 je GPU-Kern) und höchstens ein Viertel über den Rand gerechnet wird, sonst 16x16 oder 8x16. Vorher zählte nur der Rand; bei 7x7 und 14x14 Bildpunkten war die GPU damit nicht ausgelastet. ResNet-18, Summe der Kernel: 1115 -> 980 us. Die Regel ist grob; sie ist die Vergleichsbasis für die Suche in D.

**D45 Teilgraphen, die nur von Konstanten abhängen, rechnet PyTorch einmal beim Übersetzen auf der CPU** (Positionen, Masken), außerhalb des Fake-Modus. Im Fake-Modus würde Dynamo den Fehler schlucken und still in Eager weiterrechnen; die Tests verlangen deshalb genau einen Graphen.

**D46 Speicherplan: Puffer nach Größe absteigend, jeweils an die kleinste passende Stelle im gemeinsamen Block.** Ideenquelle: Pisarchyk und Lee 2020, „Efficient Memory Management for Deep Neural Net Inference“. Vorbereitete Puffer und Puffer mit festem Rand behalten ihren Platz.

**D47 Messstand: alle Proben eines Vergleichs gehen ohne Pause an die GPU.** Wartet die CPU zwischen den Proben, fällt der Takt, und dieselbe Variante misst sich bis 8 % verschieden. Am Stück, 9 Proben zu je 1 ms, verschränkt: zwei Messungen desselben Kernels weichen im Median 0,05 % ab, in 90 % der Fälle unter 0,2 % (72 Kernel aus drei Modellen; vorher 0,5 bis 1,2 %). Preis: Gemessen wird im warmen Cache. Ob ein Gewinn im ganzen Modell ankommt, muss man dort nachmessen.

**D48 Modelle für Etappe F, festgelegt vor jeder Messung an ihnen:** ResNet-50 (torchvision, 1x3x224x224), GPT-2 mit 124 Mio. Parametern (Standard-`GPT2Config`, 1x128 Tokens), EfficientNet-B0 (torchvision, 1x3x224x224, viele kleine Operationen) und Mamba in der Größe von mamba-130m (24 Schichten, 768 breit, 1x128 Tokens). Alle f32, Gewichte zufällig, BatchNorm kalibriert. Alle vier kommen in den Bericht, auch wenn sie verlieren. Die kleinen Geschwister aus Etappe C (ResNet-18, MobileNetV3, GPT-2 mit 4 und Mamba mit 2 Schichten) sind Entwicklungsmodelle; Kernel, die auch in den F-Modellen vorkommen, sieht das Kostenmodell im Training nicht (D10).

**D49 Matmul und Conv rechnet der Interpreter ohne Zwischenspeicher.** Die Operanden kommen weiter aus der Zerlegung, nur Produkt und Summe laufen je Ausgabeelement; ein Test vergleicht Werte und Schranken mit der ausgeschriebenen Zerlegung. Anlass: Differenztests auf Kerneln echter Größe. 3x3-Faltung mit 115 Mio. Produkten: 17 s und 8 GB -> 1,4 s und 1 GB.

**D50 Gesucht wird über Schrittfolgen je Kernel, nicht über freie IR-Umbauten.** Alternative: Schritte schreiben die Schleifen-IR direkt um (Idee: Schedules in Halide, BEAM in tinygrad). Hier ändern sie den Plan, und die Absenkung baut den Kernel daraus neu. Damit gibt es nur einen Weg, Kernel zu erzeugen, und jeder Fund lässt sich als kurzer Text speichern. Preis: Was der Plan nicht ausdrücken kann, findet die Suche nicht.

**D51 Der Verifier setzt Threadnummern aus Stellen in verschiedenen Achsen zusammen.** Ein Block verteilt Quotient und Rest der Gruppennummer auf Zeile und Spalte; der alte Beweis für disjunkte Stores verlangte beide im selben Ausdruck. Gefunden, weil ein erlaubter Schritt abgelehnt wurde. Gegentests: fehlende, überlappende und doppelt gezählte Stellen.

**D52 Reduktion über mehrere SIMD-Gruppen (`teilen`) als Akkumulator, den eine Simd-Schleife trägt.** Alternative: Speicher der Threadgruppe als eigener Puffer in der IR, mit eigenen Regeln für Initialisierung und Wettläufe. So bleibt er ein Detail des Codegens: Teilergebnis ablegen, Barriere, Spur i liest das der Gruppe i, dann derselbe Baum wie zwischen Spuren. Mehrere Simd-Schleifen in einer Gruppe sind damit Phasen (Softmax: Maximum, Summe, Ausgabe). Grenze: 32 SIMD-Gruppen, eine Threadgruppe je Ergebnis. Messung: Summe über 1 Mio. f32 317 -> 56 µs, Softmax über 4 x 50257 Werte 193 -> 6,9 µs. Löst den schlimmsten Teil von D22; das feste Regelwerk benutzt es noch nicht.

**D53 Die Suche bewertet Verhältnisse zum Regelwerk aus derselben Runde, keine Sekunden.** Zwischen zwei Messungen wird kompiliert, danach läuft die GPU mit anderem Takt; dieselbe Variante brauchte 12,99 und 25,2 µs. Jede Messung enthält deshalb das Regelwerk, verglichen wird je Runde. Preis: eine zusätzliche Variante je Messung.

**D54 Kostenmodell: Gradient Boosting (Friedman 2001) auf 31 Merkmalen, eigene Implementierung.** Zielgröße ist das logarithmierte Verhältnis zum Regelwerk derselben Aufgabe. Eine Bibliothek brächte eine große Abhängigkeit für 200 Zeilen. Gelernt wird bei jedem Aufruf aus der Messdatenbank (0,6 s); eine Modelldatei könnte veralten.

**D55 Teilung für E: ein Modell je (Netze, Familie), beides beim Lernen verboten.** Familie ist die Menge der Rechenoperationen ohne Shapes und Attribute, festgelegt vor dem ersten Ergebnis. Zusätzlich berichtet: Teilung nach der prägenden Operation.

**D56 Budget für E: vier Pläne und das Regelwerk, grob gemessen.** Damit sind es sowohl nach Varianten als auch nach Proben mehr als 10x weniger Messungen als in D.

**D57 Der erste Befehlspuffer geht nach 24 Kernelstarts ab, der Rest am Ende.** Sonst wartet die GPU, bis die CPU alles eingereiht hat. Einzelner Aufruf: EfficientNet-B0 1,34 -> 1,28 ms, GPT-2 7,05 -> 6,94 ms, Dauerlauf unverändert. Alle 8 Starts abzuschicken bringt nicht mehr und kostet im Dauerlauf bis zu 7 %.

**D58 Umsortierte Operanden eines Matmul dürfen in einen eigenen Puffer; die Fusion entscheidet nach geschätzter Zeit.** Anlass: Bei GPT-2 las das Produkt hinter der Attention durch `permute` und `reshape`; entlang der Summe ist der Index dann nicht linear, `matmul2d` fiel aus. 99 -> 24 µs je Schicht. Meist entsteht keine Kopie, weil schon der Kernel davor in der neuen Reihenfolge schreibt. Folge: andere Kernel in den Transformern, deshalb Datenbank, Gate D und Gate E neu gemessen.

**D59 Regeln für den Vergleich in F, festgelegt vor der Messung.** Unser Hauptergebnis ist die Kette mit gelerntem Kostenmodell, nicht die messende Suche. Gegner ist der schnellste von sechs Modi: Standard, `reduce-overhead`, `max-autotune`, dazu mit `freezing`, mit einem Modell in `channels_last` (sonst packt Inductor die Gewichte bei jedem Aufruf um) und mit beidem. Ein Unterschied zählt erst, wenn das ganze 95-%-Intervall außerhalb des Rauschbands liegt, das zwei gleiche Programme im selben Lauf ergeben. Alle mit `dynamic=False`. Neukompilieren ist während der Messung ein Fehler: Dynamo hört sonst nach 8 Varianten einer Funktion still auf und rechnet in Eager weiter.

**D60 Kernelzeiten in F: Ende minus Start eines Befehlspuffers auf der GPU, auf beiden Seiten.** Alternativen verworfen: Wanduhr rechnet den CPU-Aufwand mit und lässt kleine Kernel des Gegners zu langsam aussehen; `torch.mps.Event` trägt die Zeit, zu der die CPU die Fertigmeldung bearbeitet; Vorlast und Messung in zwei Puffern überlappen auf der GPU. Preis: Die Schrittmessung greift über `ctypes` auf drei exportierte Funktionen von PyTorch zu.

**D61 Der erste Aufruf wird zusätzlich mit zufälligen, nie übersetzten Größen gemessen.** Der Shader-Cache von macOS überlebt den Prozess und machte unseren ersten Aufruf doppelt so schnell. Ihn zu leeren hieße, Dateien außerhalb des Repos zu löschen.

**D62 Wheel mit maturin; ersetzt „kein Wheel“ aus D34.** Anlass: Der Owner will Pakete im Repo. maturin ist nur Build-Abhängigkeit (`pyproject.toml`); `build.sh` bleibt für die Entwicklung. Weitergabe als Anhang eines GitHub-Release: GitHub Packages nimmt weder Python noch Rust, die Crates bleiben `publish = false`. `wheel.sh` entfernt Pfade des Rechners (`--remap-path-prefix`, keine SBOM). Alle gelinkten Crates erlauben MIT; ihre Hinweise erzeugt `licenses.py`, `check.sh` prüft die Datei. Nicht auf PyPI. Preis: ein Wheel je Python-Version, gebaut von Hand auf dem Mac.
