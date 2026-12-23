# Entwurf Etappe C: Fusion, Kacheln, Speicherplan

## Vom Graphen zum Programm
1. `decompose` löst Composite auf und merkt sich die Summenknoten von Matmul/Conv (`Contraction`).
2. `split` (nicht gebaut) sollte lange Reduktionen mit wenigen Ergebnissen in zwei Stufen teilen. Kein Testmodell braucht es; bis dahin läuft eine Summe über alles in einem Thread (D22).
3. `layout` speichert Conv-Eingaben als NHWC mit festem Rand und Gewichte als OHWI, damit Fensterspalte und Kanal eine zusammenhängende Achse sind (D41).
4. `fuse` entscheidet je Knoten: eigener Puffer oder am Verwendungsort berechnen.
5. `kernel` baut je Puffer einen Kernel mit festem Plan (`Schedule`); D sucht später über genau diesen Plan.
6. `memory` legt Zwischenpuffer mit getrennter Lebensdauer übereinander.

Jeder Schritt ist über `Options` abschaltbar.

## Fusion
Knoten werden von den Ausgaben her besucht. Ein Knoten kommt in den Kernel seines Verbrauchers, wenn
- alle Verbraucher im selben Kernel liegen (oder er billiger neu zu rechnen als zu laden ist),
- der Kernel höchstens eine Kontraktion und höchstens 30 Puffer behält,
- der geschätzte Aufwand nicht steigt: Startkosten + max(Rechenzeit bei der Parallelität des Kernels, Speicherzeit).

Die letzte Regel deckt die drei Fälle des Auftrags mit einem Kriterium ab: elementweise in elementweise spart Speicherzugriffe; elementweise in Reduktion ebenso; Reduktion in elementweise lohnt nur, wenn genug Zeilen parallel laufen. Doppelte Arbeit (Conv-Eingabe je Fensterposition neu rechnen) fällt durch dieselbe Regel auf. Preis: ein grobes Maschinenmodell mit drei Konstanten, das E durch Messung ersetzt.

Reduktionen werden aus inneren Schleifen herausgezogen: Jeder Wert steht im äußersten Rumpf, in dem seine Indizes bekannt sind. Achsen, von denen eine Reduktion nicht abhängt, werden innere Schleifen.

## Erweiterung der Schleifen-IR
Semantik bleibt sequenziell (D5).
- **`Exec::Simd`, `Exec::Lane`:** eine Iteration je SIMD-Gruppe bzw. je Spur (32). Mehrere Lane-Schleifen dürfen nacheinander stehen; ein von einer Lane-Schleife getragener Akkumulator wird nach dem Schließen über einen Baum aus `simd_shuffle_xor` vereinigt. Nicht `simd_sum`/`simd_max`: deren Rundungstiefe und NaN-Verhalten sind nicht zugesichert.
- **`Stmt::Tile`:** eine Kachel (TM x TN) der Kontraktion, gerechnet von einer SIMD-Gruppe mit `matmul2d`, dann ein Rumpf je Element (Bias, Normalisierung, Aktivierung, Store). Zeilen- und Spaltenindex sind Let-Variablen, der Rand ist damit Teil der Semantik.

Alternativen: Schwelle „Matmul als MPS-Aufruf“ (keine Fusion ins Register, zweite Art von Start); `convolution2d` aus derselben Bibliothek (falsche Ergebnisse bei vielen Kachelgrößen, Bedingungen undokumentiert).

## Risiken
| Risiko | Gegenmittel |
|---|---|
| Fusion ändert Rundung oder Sonderwerte | gleiche Zufallsgraphen, Randwerte, Mutanten; mit und ohne jeden Schritt |
| Speicherplan legt lebende Puffer übereinander | Verifier rechnet Lebensdauern unabhängig nach; Interpreter führt mit demselben Plan aus |
| Matrixeinheiten sind auf anderen GPUs langsam | gilt nur für diesen Rechner, im Bericht nennen |
