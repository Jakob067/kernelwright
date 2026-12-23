# Bericht Etappe A: Graph-IR und Interpreter

## 1. Gate: erfüllt
Befehl: `./check.sh` (rund 20 s auf M5 Pro, Akkubetrieb)

| Forderung | Ergebnis |
|---|---|
| 10.000 Zufallsgraphen stimmen mit PyTorch überein | `Seeds 0..10000: 10000 Graphen, 91121 Knoten, 0 Fehlschlaege` |
| Verifier lehnt mindestens 20 kaputte Graphen ab | 47, jeder mit dem erwarteten Fehlergrund |
| Fehlschläge werden automatisch minimal | 14 von 14 eingebauten Fehlern schrumpfen auf genau eine Operation |

## 2. Messwerte
| | Gate-Lauf | andere Seeds (10000..310000) |
|---|---|---|
| Graphen / Fehlschläge | 10.000 / 0 | 300.000 / 0 |
| verglichene Elemente | 3,0 Mio. | 63,5 Mio. |
| bitgleich gefordert | 56,4 % | 66,5 % |
| mit Schranke (davon breiter als 1 %) | 43,3 % (2,1 %) | 33,2 % (7,8 %) |
| unentscheidbar, erlaubt 1 % | 0,23 % | 0,36 % |

torch-CPU auf dem M5 Pro, alle 2^32 f32-Eingaben: exp, log, tanh höchstens 1 ULP, sin und cos höchstens 2 ULP.

## 3. Entscheidungen und ihr Preis
- **Intervalle statt fester Toleranzen (D8, D17).** Preis: 505 Zeilen Analyse, mehr als der Interpreter selbst.
- **Composite nur bis auf Kontraktion festgelegt (D15).** Preis: Überläufe in Matmul/Conv sind nicht prüfbar.
- **conv2d-Orakel in f64 (D16).** Preis: geprüft wird die Mathematik, nicht das f32-Verhalten von torch.

Fehler unterwegs, alle mit Regressionstest: zwei Löcher im Prüfer, durch die falsche Interpreter-Werte ihre eigene Schranke aufgeweitet hätten (Mutanten), 2-ULP-Schranke ab dem falschen Bezugspunkt (Fuzzer), Strides im Orakel (Fuzzer). Im Interpreter selbst fand der Vergleich keinen Fehler.

## 4. Bekannte Schwächen
- `pow` ist nur auf 10 Mio. Stichproben vermessen, nicht erschöpfend.
- 7,8 % der Elemente im breiten Lauf haben eine Schranke über 1 %; dort ist der Vergleich schwach.
- Eingebaute Mutanten decken Fehlerarten ab, an die ich gedacht habe, nicht mehr.
- Seeds sind je Plattform reproduzierbar; `exp2` der Systembibliothek kann Eingaben auf Linux im letzten Bit ändern.
- CI ist nie gelaufen (kein Push).

## 5. Etappe B, größtes Risiko
Gleitkomma auf der GPU: Metals Mathefunktionen sind ungenauer als die der CPU, und das Verhalten bei Subnormalen ist zu klären. Die Schranken müssen vor dem ersten GPU-Test aus der Spezifikation kommen, sonst werden sie nachträglich passend gemacht. Danach folgt R4, der Overhead je Kernelstart neben PyTorch.
