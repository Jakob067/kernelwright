# Bericht Etappe F: Vier Modelle gegen Eager und Inductor

## 1. Gate: erfüllt
Ein Befehl erzeugt alles: `.venv/bin/python bench/gate_f.py` (28 min, Ausgabe `bench/results/gate_f.txt`, Rohdaten `bench/results/gate_f.json`). M5 Pro, Netzteil, torch 2.16.0, f32, zufällige Gewichte. 60 Proben aus 5 frischen Prozessen je System, gegen den schnellsten von sechs Inductor-Modi. Modelle, Gegner und Hauptsystem (gelernte Suche) standen vorher fest (D48, D59).

| | Eager | Inductor | kernelwright | gegen Inductor (95 %) | einzelner Aufruf |
|---|---|---|---|---|---|
| ResNet-50 | 3,376 ms | 2,826 ms | **2,135 ms** | **1,32x** (1,322 bis 1,327) | 1,21x |
| EfficientNet-B0 | 1,932 ms | 1,257 ms | **0,720 ms** | **1,74x** (1,738 bis 1,751) | 1,18x |
| GPT-2 124M, 128 Tokens | 8,063 ms | 7,100 ms | **5,265 ms** | **1,35x** (1,348 bis 1,353) | 1,32x |
| Mamba 130M, 128 Tokens | 78,96 ms | 15,26 ms | **10,53 ms** | **1,45x** (1,449 bis 1,454) | 1,42x |

- **Rauschen:** Zwei gleiche Programme weichen höchstens 0,15 % ab.
- **Genauigkeit:** Fehler gegen f64 bei allen Systemen gleich groß, höchstens 1,02-mal der von Eager (Mamba, 6,0e-4).
- **Beitrag der Suche:** ohne Suche 1,14x, 1,07x, 1,27x, 1,13x. Die messende Suche käme auf 1,33x, 1,72x, 1,40x, 1,49x.
- **Drei Läufe:** ResNet 1,33/1,33/1,32, EfficientNet 1,67/1,73/1,74, GPT-2 1,33/1,32/1,35, Mamba 1,38/1,46/1,45. Es zählt der letzte. Der erste verfehlte das Gate, weil bei GPT-2 der Strom wechselte. Die Streuung kommt von der Suche, die jedes Mal andere Pläne findet. Ein weiterer brach ab (Abschnitt 4).

| Vorlauf | Inductor `max-autotune` | kernelwright | Suche: gelernt / messend |
|---|---|---|---|
| ResNet-50 | 1,92 s (1,82) | 2,03 s (0,77) | 2,9 / 29,6 s |
| EfficientNet-B0 | 2,75 s (2,46) | 2,05 s (0,98) | 4,1 / 35,9 s |
| GPT-2 124M | 2,09 s (1,99) | 1,43 s (0,97) | 2,2 / 17,5 s |
| Mamba 130M | 26,2 s (25,5) | 20,7 s (20,3) | 3,2 / 19,4 s |

Erster Aufruf mit nie übersetzten Größen, in Klammern mit warmem Shader-Cache von macOS. Die Suche läuft einmal je Modell und kommt dazu: **Bis zum ersten schnellen Lauf ist Inductor bei drei von vier Modellen früher fertig.** Warm ist alles ab dem zweiten bis sechsten Aufruf.

## 2. Wo wir gewinnen und verlieren
Reine GPU-Zeit je Kernel, die zehn teuersten je Modell stehen in `gate_f.txt`.

- **ResNet-50** (1823 gegen 2668 µs): 3x3-Faltungen auf 7x7 und 14x14 Bildpunkten, 88 gegen 199 und 46 gegen 71 µs. BatchNorm und ReLU laufen im selben Kernel, Inductor braucht dafür eigene. **Verlust:** 1x1-Faltungen mit vielen Kanälen (43 gegen 34 µs) und 3x3 auf 56x56 (37 gegen 31), zusammen 65 µs.
- **EfficientNet-B0** (584 gegen 894 µs): Depthwise-Faltungen, 7 gegen 24 µs, und 99 statt 185 Starts; rund 40 % des Vorsprungs sind gesparte Zeit zwischen den Kernels. **Verlust:** schmale 1x1-Faltungen, 27 von 67 Kerneln mit Produkt sind langsamer. Einzelne Aufrufe gewinnen deshalb nur 1,18x.
- **GPT-2** (5000 gegen 6924 µs): **75 % des Gewinns ist ein Kernel**, die Ausgabeschicht 128x768 mal 768x50257, 1260 gegen 2704 µs. Ohne sie bliebe rund 1,1x. **Verlust:** zweite MLP-Schicht, 108 gegen 101 µs.
- **Mamba** (9384 gegen 14644 µs): vor allem Fusion der Zustandsrechnung, 459 statt 626 Starts. Die Ausgabeschicht bringt 27 % des Gewinns. Kein Produkt ist langsamer.

**Über 2x (Protokoll):** Die Ausgabeschicht habe ich einzeln per Wanduhr nachgemessen, mit beiden Gewichtslagen: 1328 gegen 2780 µs, gleicher Fehler gegen f64. Warum Apples Bibliothek dort langsam ist, weiß ich nicht.

## 3. Entscheidungen und ihr Preis
- **Umsortierte Matmul-Operanden bekommen einen Puffer (D58).** GPT-2 mit dem Regelwerk 7,8 auf 5,5 ms. Preis: D und E mussten neu gemessen werden.
- **Früh abschicken (D57).** Einzelner Aufruf bis 5 % schneller. Preis: eine feste Zahl, 24 Starts.

## 4. Review: gefundene Fehler, die ersten drei zu unseren Gunsten
- **Inductors Kernel sahen zu langsam aus:** Wanduhr statt GPU-Zeit, und nicht sein schnellster Modus. Bei EfficientNet 1496 statt 894 µs.
- **Unser erster Aufruf sah doppelt so schnell aus,** weil macOS übersetzte Shader behält.
- **`freezing` und `channels_last` zusammen** fehlten als Modus des Gegners.
- **Kernelzeiten bis 2x zu hoch** im ersten Prozess nach fremder Last; jetzt Median aus sieben Prozessen.
- **Mamba lief nur mit Zweierpotenzen als Länge,** `constant_pad_nd` fehlte. Ein Lauf brach daran ab.

## 5. Bekannte Schwächen
- **Der Gegner ist Inductor auf Metal.** Dieses Backend ist laut eigenem Quelltext ein Prototyp. Über CUDA sagt das Ergebnis nichts.
- `freezing` setzt feste Gewichte voraus; Schreiben über `.data` bemerken wir nicht (D42).
- Fusion entscheidet noch die handgeschriebene Schätzung. In EfficientNet zieht sie ein winziges Produkt in einen großen Kernel.
- Takt und Temperatur sind ohne Administratorrechte nicht lesbar; ersatzweise läuft eine Taktprobe mit (Median 0,339 bis 0,340 ms in allen Modellen).
- Eine GPU, ein Rechner, feste Shapes, nur f32 gemessen. Die CI (Linux, ohne GPU) lief erst nach diesem Bericht zum ersten Mal, grün.
