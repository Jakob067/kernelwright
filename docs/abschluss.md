# Abschluss

## Endziel: erreicht, mit einer Einschränkung
Verlangt waren mindestens drei echte Modelle mit festen Shapes, schneller als `torch.compile` (Inductor), reproduzierbar gemessen und technisch erklärt. Es sind vier von vier: ResNet-50 1,32x, EfficientNet-B0 1,74x, GPT-2 124M 1,35x, Mamba 130M 1,45x, jeweils gegen den schnellsten von sechs Modi. Ausgaben so genau wie Eager.

**Einschränkung:** Der Gegner ist Inductor auf Metal, laut eigenem Quelltext ein Prototyp. Auf CUDA ist er viel weiter; dort ist nichts gemessen.

## Etappen
| | Gate | Ergebnis |
|---|---|---|
| A | Graph-IR, Interpreter, Differenztests | 10.000 Zufallsgraphen gegen torch, 14 von 14 eingebauten Fehlern gefunden |
| B | Schleifen-IR bis GPU-Kernel | dieselben Graphen auf der GPU, kein Speicherleck |
| C | Fusion und Speicherplan | bis 11x weniger Kernelstarts, drei von vier Modellen schneller als Eager |
| D | Suche je Kernel | 327 Kernel, Median 1,22x gegen das feste Regelwerk |
| E | gelerntes Kostenmodell | im Median 1,3 % langsamer als D, mit 13,6x weniger Messungen |
| F | Vergleich mit Inductor | vier von vier Modellen schneller |

## Woher der Vorsprung kommt
1. **Fusion:** BatchNorm, Aktivierung und Zustandsrechnung laufen im Kernel des Matrixprodukts statt in eigenen.
2. **Eigene Matmul-Kacheln** statt Bibliotheksaufrufen, vor allem bei großen Faltungen und der Ausgabeschicht der Sprachmodelle. Bei GPT-2 macht diese eine Schicht 75 % des Gewinns aus.
3. **Suche:** hebt ResNet-50 von 1,14x auf 1,32x und EfficientNet-B0 von 1,07x auf 1,74x. Mit Kostenmodell dauert sie zwei bis vier Sekunden je Modell.

## Wo es nicht reicht
- Schmale 1x1-Faltungen sind langsamer als Apples Bibliothek.
- Übersetzen und Suchen zusammen dauern bei drei von vier Modellen länger als Inductors Übersetzung.
- Einzelne Aufrufe gewinnen weniger als der Dauerlauf (EfficientNet-B0 1,18x statt 1,74x).
- Gewichte müssen fest sein (`freezing`), Shapes auch. Gemessen ist eine einzige GPU, in f32.

## Nachmachen
```bash
export PATH=/opt/homebrew/opt/rustup/bin:$PATH
./check.sh                              # ohne GPU, 20 s
./check-gpu.sh                          # mit GPU, 30 s
.venv/bin/python bench/gate_f.py        # alle Zahlen aus F, 28 min, am Netzteil
```
