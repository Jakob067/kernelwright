# Bericht Etappe E: Gelerntes Kostenmodell

## 1. Gate: erfüllt
Befehl: `target/release/kw guided bench/graphs/*.txt` (2,5 min, Ausgabe in `bench/results/gate_e.txt`). M5 Pro, Akkubetrieb. 328 Kernel; jeder wird von einem Modell bewertet, das weder seine Familie noch eines seiner Netze gesehen hat. Alle Verfahren messen vier Pläne und das Regelwerk, danach folgt eine unabhängige Messung.

| | schneller als das Regelwerk | langsamer als D (95 %) | 90 %-Quantil |
|---|---|---|---|
| messende Suche (D) | 1,217 | | |
| **Kostenmodell** | **1,158** | **0,9 %** (0,4 bis 1,9) | 1,195 |
| Kostenmodell, Familien nur grob | 1,058 | 6,1 % (4,3 bis 8,3) | 1,354 |
| handgeschriebene Schätzung | 1,078 | 5,3 % (4,6 bis 6,8) | 1,559 |
| Zufall | 1,021 | 10,9 % (8,8 bis 13,6) | 1,675 |
| festes Regelwerk | 1,000 | 21,7 % (17,2 bis 25,3) | 1,851 |

- **Messungen:** 1.640 statt 21.596 Varianten (13,2x weniger), 8.200 statt 119.724 Proben (14,6x weniger). Ein Kernel kostet 0,07 s statt rund 1 s.
- **Differenztest:** 328 von 328 Funden bestanden.
- **Ganze Modelle:** Gewinn mit E gegen Gewinn mit D: GPT-2 1,07/1,09, Mamba 1,44/1,66, ResNet-18 1,07/1,13, SqueezeNet 1,79/1,93; die übrigen sechs höchstens 0,05 auseinander.

## 2. Ablation
Bester von k vorgeschlagenen gegen den besten gemessenen Plan, Median. Befehl: `kw learn bench/graphs/*.txt` (24 s, ohne GPU, `bench/results/ablation.txt`).

| Merkmale | k = 1 | k = 4 | | Merkmale | k = 1 | k = 4 |
|---|---|---|---|---|---|---|
| alle | 1,066 | 1,008 | | nur Schätzung | 1,462 | 1,217 |
| ohne Schätzung | 1,093 | 1,008 | | nur Aufteilung | 1,141 | 1,035 |
| ohne Aufteilung | 1,143 | 1,028 | | nur Rechenaufwand | 1,322 | 1,153 |
| ohne Rechenaufwand | 1,094 | 1,010 | | nur Speicherzugriffe | 1,193 | 1,069 |
| ohne Speicherzugriffe | 1,080 | 1,013 | | | | |

Am meisten trägt die Aufteilung (Gruppen, Threads, Kacheln). Die übrigen Gruppen ersetzen sich weitgehend gegenseitig.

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
- **Einzelne Kernel verlieren viel:** Bei 10 % sind es über 19 %, im schlimmsten Fall 2,1x (Depthwise-Faltung).
- Die Übertragung auf eine zweite GPU ist nicht geprüft; es gibt hier nur eine.

## 6. Etappe F, größtes Risiko
Große Kernel. ResNet-50 und GPT-2 124M verbringen ihre Zeit in Matrixprodukten, bei denen die Suche im Median nur 1,15x bringt. Ob das gegen Inductor reicht, ist offen.
