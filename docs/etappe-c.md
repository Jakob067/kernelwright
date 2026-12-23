# Bericht Etappe C: Fusion und Speicherplanung

## 1. Gate: erfüllt
Befehle: `.venv/bin/python bench/gate_c.py` (65 s, Rohdaten `bench/results/gate_c.json`), `./check.sh` (21 s), `./check-gpu.sh`. M5 Pro, Akkubetrieb.

| Modell (f32, zufällige Gewichte) | | Kernelstarts | Zwischenspeicher | Laufzeit | gegen Eager |
|---|---|---|---|---|---|
| ResNet-18, 224x224 | ohne Fusion | 264 | 17,9 MB | 1,676 ms | 0,73x |
| | mit Fusion | 41 | 17,9 MB | 1,312 ms | 0,93x |
| MobileNetV3-L, 224x224 | ohne Fusion | 809 | 18,6 MB | 1,917 ms | 0,86x |
| | mit Fusion | 75 | 13,9 MB | 0,664 ms | **2,49x** |
| GPT-2, 4 Schichten, 128 Tokens | ohne Fusion | 224 | 2,2 MB | 1,049 ms | 1,84x |
| | mit Fusion | 38 | 1,6 MB | 0,806 ms | **2,39x** |
| Mamba, 2 Schichten, 64 Tokens | ohne Fusion | 184 | 8,8 MB | 0,444 ms | 8,20x |
| | mit Fusion | 30 | 4,0 MB | 0,181 ms | **20,2x** |

- **Schneller als Eager:** drei von vier Modellen. ResNet-18 ist 7 % langsamer; mit `freezing` (Gewichte einmal umgepackt, 55,6 MB) 1,217 gegen 1,226 ms, also kein nennenswerter Unterschied.
- **Differenztests:** 0 Fehlschläge auf je 10.000 Graphen in Schleifen-IR und GPU, dazu mit jedem Pass einzeln abgeschaltet (Schleifen-IR). 14/14 Mutanten, 319 Operationen auf Randwerten. Andere Seeds: 150.000 Graphen auf der Schleifen-IR, 20.000 auf der GPU.
- **Ganze Modelle:** in f16 und bf16 ist der Fehler gegen f64 höchstens 1,03-mal so groß wie bei Eager; in f32 weichen wir höchstens 2,5e-6 von Eager ab.

**Mamba, Faktor 20:** kein Messfehler, aber ein schwacher Gegner. Das Modell schleift in Python über die Zeitschritte, Eager macht 1815 Einzelaufrufe. Gegenprobe mit geprüfter Kopie jeder Ausgabe zur CPU: 0,56 gegen 3,93 ms. Inductor kommt auf 0,320 ms.

## 2. Einordnung gegen Inductor
Ein Prozess, Standardmodus, 25 Proben, Akku: Das ist nicht das Protokoll von F. Inductor: ResNet-18 1,617 ms, MobileNetV3 1,241 ms, GPT-2 1,281 ms, Mamba 0,320 ms. Er ist bei ResNet-18 langsamer als Eager; der Maßstab dort ist also Eager.

## 3. Entscheidungen und ihr Preis
- **Eine Fusionsregel nach geschätzter Zeit (D40).** Preis: gierig; die erste Faltung von ResNet bleibt ohne BatchNorm und ReLU, weil der Pooling-Kernel sie vorher nimmt.
- **Conv-Eingaben als NHWC mit festem Rand (D41).** Preis: diese Puffer werden nicht wiederverwendet, daher spart Fusion bei ResNet-18 keinen Speicher.
- **`freezing` nur auf Wunsch (D42).** Schreiben über `.data` bemerken wir nicht. Inductor bekommt dieselbe Freiheit in F.

## 4. Review: gefundene Fehler
- **Endlos-Kernel (D43).** Vorbereitung zählte in der Fusion als kostenlos, ein Kernel mit 10^22 Iterationen blockierte die GPU bis zum Neustart des Rechners. Jetzt mit Kosten und einer Ablehnung ab geschätzt 10 s.
- **Lücke im Fuzzer.** Nur 3 von 544 Faltungen lagen hinter einem Rand, der neue Layout-Pass war kaum geprüft. Generator erweitert, Abdeckung per Test gefordert, zwei eingebaute Layout-Fehler werden gefunden.
- **Leerer Vergleich.** MobileNet lief in f16 mit Zufallsgewichten in den Unterlauf, jede Ausgabe hätte bestanden. Die BatchNorm-Statistik wird jetzt kalibriert.
- Vorbereitende Starts lasen einen Ausgabepuffer (Fuzz-Fund, Regressionsfall).

## 5. Bekannte Schwächen
- Kernel am Stück brauchen bei ResNet-18 1198 us, einzeln gemessen in Summe 980. Die Ursache ist nicht belegt; Verdacht: kalte Caches.
- Reduktionen auf ein Element laufen in einem Thread (D22), der geplante Pass `split` fehlt.
- Exakte GELU (`erf`) fehlt. `linear` mit Bias rundet in f16 zweimal. CI ist nie gelaufen.

## 6. Etappe D, größtes Risiko
Messrauschen: Derselbe kurze Kernel braucht mal 13,9, mal 28 us, vermutlich wegen des Taktes der GPU. Eine Suche, die darauf hereinfällt, wählt Glückstreffer. D braucht zuerst einen Messstand, der dieselbe Variante zweimal gleich bewertet.
