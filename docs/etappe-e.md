# Bericht Etappe E: Gelerntes Kostenmodell

## 1. Gate: erfüllt
Befehl: `target/release/kw guided bench/graphs/*.txt` (2,5 min, Ausgabe in `bench/results/gate_e.txt`). M5 Pro, Netzteil. Zahlen vom dritten Lauf, nach D58; die ersten beiden ergaben 0,7 % und 0,9 %. 327 Kernel; jeder wird von einem Modell bewertet, das weder seine Familie noch eines seiner Netze gesehen hat. Alle Verfahren messen vier Pläne und das Regelwerk, danach folgt eine unabhängige Messung.

| | schneller als das Regelwerk | langsamer als D (95 %) | 90 %-Quantil |
|---|---|---|---|
| messende Suche (D) | 1,225 | | |
| **Kostenmodell** | **1,165** | **1,3 %** (0,4 bis 2,2) | 1,186 |
| Kostenmodell, Familien nur grob | 1,061 | 6,4 % (4,2 bis 9,5) | 1,344 |
| handgeschriebene Schätzung | 1,076 | 6,1 % (4,9 bis 7,2) | 1,543 |
| Zufall | 1,017 | 11,9 % (9,9 bis 14,4) | 1,683 |
| festes Regelwerk | 1,000 | 22,5 % (18,8 bis 25,7) | 1,898 |

- **Messungen:** 1.635 statt 22.262 Varianten (13,6x weniger), 8.175 statt 122.982 Proben (15,0x weniger). Ein Kernel kostet 0,07 s statt rund 1 s.
- **Differenztest:** 327 von 327 Funden bestanden.
- **Ganze Modelle:** Gewinn mit E gegen Gewinn mit D: Mamba 1,29/1,69, SqueezeNet 1,86/1,93, ResNet-18 1,07/1,14, ShuffleNet 1,26/1,31; die übrigen sechs höchstens 0,05 auseinander.

## 2. Ablation
Bester von k vorgeschlagenen gegen den besten gemessenen Plan, Median. Befehl: `kw learn bench/graphs/*.txt` (24 s, ohne GPU, `bench/results/ablation.txt`).

| Merkmale | k = 1 | k = 4 | | Merkmale | k = 1 | k = 4 |
|---|---|---|---|---|---|---|
| alle | 1,082 | 1,013 | | nur Schätzung | 1,470 | 1,258 |
| ohne Schätzung | 1,082 | 1,011 | | nur Aufteilung | 1,146 | 1,038 |
| ohne Aufteilung | 1,153 | 1,031 | | nur Rechenaufwand | 1,341 | 1,141 |
| ohne Rechenaufwand | 1,100 | 1,012 | | nur Speicherzugriffe | 1,213 | 1,066 |
| ohne Speicherzugriffe | 1,075 | 1,014 | | | | |

Am meisten trägt die Aufteilung (Gruppen, Threads, Kacheln). Jede andere Gruppe lässt sich weglassen, ohne dass es bei vier Vorschlägen messbar schlechter wird; sie ersetzen sich gegenseitig.

## 3. Entscheidungen und ihr Preis
- **Gradient Boosting, selbst geschrieben (D54).** Preis: rund 200 Zeilen. Ein neuronales Modell habe ich nicht versucht, die Baseline reicht für das Gate.
- **Lernparameter vor dem ersten Ergebnis gesetzt, nie nachgestellt.** Preis: vermutlich ist mehr drin.
- **Familie = Menge der Rechenoperationen (D55).** Preis: `div matmul` und `matmul` sind verschiedene Familien, aber verwandt. Deshalb die zweite, grobe Teilung in der Tabelle.

## 4. Review: gefundene Fehler
- **Leck in der Auswertung.** Die Datenbank ist nach gemessener Zeit sortiert; bei gleicher Bewertung gewann der schnellste Plan. Die Schätzung sah dadurch perfekt aus (1,000 statt 1,531). Gleichstände zählen jetzt pessimistisch, mit Test.
- **Ein Merkmal ging beim Umbau verloren**, aufgefallen beim Nachzählen gegen den Entwurf.
- **Merkmale hingen von der Reihenfolge einer Hashtabelle ab**, das Modell war nicht bitgleich reproduzierbar.

## 5. Bekannte Schwächen
- **Neue Arten von Kerneln:** Ohne jedes Beispiel derselben Art ist das Modell nicht besser als die Schätzung.
- **Einzelne Kernel verlieren viel:** Bei 10 % sind es über 18 %, im schlimmsten Fall 4,2x: zwei Kernel aus Mamba, bei denen keiner der vier Vorschläge etwas taugte. Mehr Vielfalt unter den Vorschlägen wäre der nächste Versuch.
- Die Übertragung auf eine zweite GPU ist nicht geprüft; es gibt hier nur eine.

## 6. Etappe F, größtes Risiko
Große Kernel. ResNet-50 und GPT-2 124M verbringen ihre Zeit in Matrixprodukten, bei denen die Suche im Median nur 1,15x bringt. Ob das gegen Inductor reicht, ist offen.
