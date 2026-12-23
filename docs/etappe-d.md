# Bericht Etappe D: Suchraum und Beam Search

## 1. Gate: erfüllt
Befehle: `target/release/kw search bench/graphs/*.txt` (sucht, 5 min, schreibt `bench/results/search.txt`), dann in einem neuen Prozess `target/release/kw plans bench/graphs/*.txt` (spielt die Funde ab, misst nach, prüft; 55 s; Ausgabe in `bench/results/gate_d.txt`). M5 Pro, Netzteil. Zahlen vom neuen Lauf nach D58; der erste ergab 1,213.

Korpus: alle 327 verschiedenen Kernel, die bei zehn Modellen in jedem Lauf starten. Er stand vor der Suche fest, keiner fehlt.

| Beschleunigung gegen das feste Regelwerk | |
|---|---|
| Median (95 %-Intervall) | **1,216** (1,184 bis 1,260) |
| Quartile, Minimum, Maximum | 1,092 und 1,435; 0,991; 22,6 |
| schneller / kein Unterschied / langsamer | 307 / 20 / 0 |
| Rauschen: Regelwerk gegen sich selbst | Median 0,1 %, 95 % unter 1,3 % |
| Differenztest der Funde | 327 von 327, 34 Mio. Elemente, 0 unentscheidbar |

| Familie | Kernel | Median |
|---|---|---|
| Faltung und Matmul | 195 | 1,14 |
| Depthwise-Faltung | 40 | 2,19 |
| Reduktion | 52 | 1,31 |
| elementweise | 40 | 1,27 |

**Kommt der Gewinn im Modell an?** Ja. GPU-Zeit ganzer Läufe: GPT-2 1,08x, Llama 1,14x, Mamba 1,65x, MNASNet 1,47x, MobileNetV3 1,36x, OPT 1,19x, RegNet 1,40x, ResNet-18 1,14x, ShuffleNet 1,30x, SqueezeNet 1,96x.

## 2. Gewinne über 2x
32 Kernel. Kein Messfehler: die ganzen Modelle bestätigen sie. Meist ist das Regelwerk schwach, nicht der Fund genial.
- **22,6x, Max-Pooling:** das Regelwerk verteilt Fenster aus 3 Werten auf 32 Spuren, 29 laufen leer.
- **bis 7x, Depthwise-Faltung:** Threads liefen über Bildspalten statt über Kanäle, die im Speicher nebeneinander liegen.
- **5,6x, Mittelwert je Kanal:** zu wenige parallele Ergebnisse; Aufteilen auf mehrere SIMD-Gruppen hilft.

## 3. Entscheidungen und ihr Preis
- **Schritte ändern den Plan, nicht die IR (D50).** Preis: Was der Plan nicht ausdrückt, findet die Suche nicht.
- **Teilergebnisse über den Speicher der Threadgruppe als Eigenschaft der Simd-Schleife (D52).** Preis: eine Threadgruppe je Ergebnis.
- **Fusion bleibt fest.** Preis: Ein anderer Zuschnitt der Kernel könnte mehr bringen als jeder Plan.

## 4. Review: gefundene Fehler
- **Runden der Suche waren nicht vergleichbar (D53).** Nach dem Kompilieren taktet die GPU bis zu doppelt so schnell oder langsam. Jetzt zählt nur das Verhältnis zum Regelwerk aus derselben Runde; zwei Suchen finden damit fast immer denselben Plan.
- **Verlorene Spuren.** Trugen Simd- und Lane-Schleife denselben Akkumulator, kam nur Spur 0 an. Der Plan erzeugt das nicht, die IR erlaubt es. Test auf GPU und Codegen.
- **Zu große Gruppen** (über 1024 Threads) erreichten den GPU-Compiler; jetzt ein typisierter Fehler.
- **Abgelehnte gültige Blöcke:** der Verifier konnte Stellen aus zwei Achsen nicht zusammensetzen (D51).
- **Suche zu flach:** Mit 6 Schritten endeten viele Funde an der Grenze; jetzt 16, gebraucht werden höchstens 11.

## 5. Bekannte Schwächen
- Die Datenbank kennt Gerät und System, aber nicht den Stand des Compilers. Ändert sich die Absenkung, muss neu gesucht werden; `kw plans` würde es zeigen.
- Das feste Regelwerk ist unverändert, damit der Vergleich ehrlich bleibt.

## 6. Etappe E, größtes Risiko
Die Suche misst im Median 44 Pläne je Kernel, zusammen 19.344. E darf höchstens ein Zehntel messen und nur 5 % verlieren. Das Modell muss auf Familien, die es nie gesehen hat, die richtigen drei bis vier Kandidaten nach vorn sortieren.
