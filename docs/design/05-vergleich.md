# Entwurf Etappe F: Vergleich gegen Eager und Inductor

## Frage
Rechnen ganze Modelle mit festen Shapes schneller als mit dem schnellsten Modus von `torch.compile`? Ein Befehl erzeugt alle Zahlen: `.venv/bin/python bench/gate_f.py`. `gate_f.py bericht` druckt die Tabellen nur aus den Rohdaten (`bench/results/gate_f.json`).

## Vorab festgelegt
- **Modelle (D48):** ResNet-50, EfficientNet-B0, GPT-2 124M, Mamba in der Größe von 130M. Keins wird ausgetauscht.
- **Hauptergebnis (D59):** die ganze Kette mit gelerntem Kostenmodell. Das Regelwerk ohne Suche und die messende Suche stehen nur daneben.
- **Gegner (D59):** der schnellste von sechs Modi von Inductor, ausgewählt nach der Messung, also zu seinen Gunsten.
- **Urteil:** Ein Unterschied zählt, wenn das ganze 95-%-Intervall außerhalb des Rauschbands liegt. Das Band liefern zwei gleiche Programme im selben Lauf.

## Ablauf
| Teil | Messung |
|---|---|
| Suche | Sekunden und Zahl der gemessenen Pläne je Modell, jedes Mal von vorn |
| Kompilierung | erster Aufruf in je drei frischen Prozessen, leerer Cache bei Inductor |
| Warmup | zweiter Aufruf und die weiteren, bis sich die Zeit setzt |
| Stationär | fünf frische Prozesse, je 12 Runden, je Runde jedes System einmal in zufälliger Reihenfolge |
| Kernel | unsere Kernel einzeln, daneben die Schritte von Inductor mit gleich viel Arbeit |

- Eine Probe ist eine Folge von Aufrufen von rund 30 ms zwischen zwei `torch.mps.synchronize()`, dazu getrennt die Latenz einzelner Aufrufe.
- Wechselt während eines Prozesses der Strom vom Netzteil auf den Akku, wird er verworfen, gezählt und neu gemessen. Das Ergebnis spielt dabei keine Rolle; er bleibt in den Rohdaten.
- Kernelzeiten sind auf beiden Seiten Ende minus Start eines Befehlspuffers auf der GPU, ohne CPU. Inductor wird dafür in seinem schnellsten Modus zerlegt.
- Drei Prozesse kompilieren zugleich, gemessen wird immer nur in einem.
- Je Runde ein Verhältnis zum Gegner, damit sich kürzt, was den ganzen Rechner bremst. Das Intervall zieht erst Prozesse, dann Proben.

## Risiken
| Risiko | Gegenmittel |
|---|---|
| Ein System rechnet still etwas anderes | Ausgaben aller Systeme vor jeder Zeit gegen f64 auf der CPU, höchstens doppelter Fehler von Eager |
| Dynamo fällt nach acht Varianten still auf Eager zurück | Grenze erhöht, Überschreiten ist ein Fehler, Neukompilieren während der Messung auch |
| Ein Ergebnis wird wiederverwendet statt gerechnet | wechselnde Eingaben |
| Zeitlich getrennte Befehlspuffer überlappen auf der GPU | ein Schritt zählt nur, wenn er ganz in einem Puffer lief |
| Wärme oder Takt | zufällige Reihenfolge, feste Matmul als Taktprobe in jeder Runde |

Temperatur und Takt selbst sind ohne Administratorrechte nicht lesbar. Protokolliert sind Stromversorgung, Energiemodus, Wärmewarnungen und die Taktprobe.
