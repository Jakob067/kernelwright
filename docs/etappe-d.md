# Bericht Etappe D: Suchraum und Beam Search

## 1. Gate: erfüllt
Befehle: `target/release/kw search bench/graphs/*.txt` (sucht, 5 min, schreibt `bench/results/search.txt`), dann in einem neuen Prozess `target/release/kw plans bench/graphs/*.txt` (spielt die Funde ab, misst nach, prüft; 55 s; Ausgabe in `bench/results/gate_d.txt`). M5 Pro, Akkubetrieb.

Korpus: alle 328 verschiedenen Kernel, die bei zehn Modellen in jedem Lauf starten. Er stand vor der Suche fest, keiner fehlt.

| Beschleunigung gegen das feste Regelwerk | |
|---|---|
| Median (95 %-Intervall) | **1,213** (1,169 bis 1,249) |
| Quartile, Minimum, Maximum | 1,091 und 1,436; 0,979; 22,8 |
| schneller / kein Unterschied / langsamer | 304 / 22 / 2 |
| Rauschen: Regelwerk gegen sich selbst | Median 0,1 %, 95 % unter 1,3 % |
| Differenztest der Funde | 328 von 328, 34 Mio. Elemente, 0 unentscheidbar |

| Familie | Kernel | Median |
|---|---|---|
| Faltung und Matmul | 194 | 1,15 |
| Depthwise-Faltung | 40 | 2,21 |
| Reduktion | 52 | 1,30 |
| elementweise | 42 | 1,26 |

**Kommt der Gewinn im Modell an?** Ja. GPU-Zeit ganzer Läufe: GPT-2 1,08x, Llama 1,21x, Mamba 1,67x, MNASNet 1,46x, MobileNetV3 1,36x, OPT 1,21x, RegNet 1,44x, ResNet-18 1,13x, ShuffleNet 1,30x, SqueezeNet 2,00x.

## 2. Gewinne über 2x
31 Kernel. Kein Messfehler: die ganzen Modelle bestätigen sie. Meist ist das Regelwerk schwach, nicht der Fund genial.
- **22,8x, Max-Pooling:** das Regelwerk verteilt Fenster aus 3 Werten auf 32 Spuren, 29 laufen leer.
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
- **Suche zu flach:** Mit 6 Schritten endeten viele Funde an der Grenze; jetzt 16, gebraucht werden höchstens 9.

## 5. Bekannte Schwächen
- Alles im Akkubetrieb gemessen.
- Die Datenbank kennt Gerät und System, aber nicht den Stand des Compilers. Ändert sich die Absenkung, muss neu gesucht werden; `kw plans` würde es zeigen.
- Das feste Regelwerk ist unverändert, damit der Vergleich ehrlich bleibt.

## 6. Etappe E, größtes Risiko
Die Suche misst im Median 43 Pläne je Kernel, zusammen 18.660. E darf höchstens ein Zehntel messen und nur 5 % verlieren. Das Modell muss auf Familien, die es nie gesehen hat, die richtigen drei bis vier Kandidaten nach vorn sortieren.
