# Entwurf Etappe E: Gelerntes Kostenmodell

## Aufgabe
Die messende Suche (D) probiert im Median 43 Pläne je Kernel auf der GPU. Das Kostenmodell übernimmt diese Bewertung: Beam Search läuft unverändert, `score` ist aber eine Vorhersage statt einer Messung. Gemessen werden nur noch die vier besten Vorschläge und das Regelwerk.

## Zielgröße
`ln(Zeit / Zeit des Regelwerks)` derselben Aufgabe. Damit lernt das Modell Rangfolgen innerhalb einer Aufgabe und nicht, wie groß die Aufgabe ist. Der Takt der GPU kürzt sich heraus (D53). Jede Aufgabe zählt gleich viel, egal wie viele Pläne gemessen sind.

## Merkmale (31, dazu ihr Abstand zum Regelwerk)
| Gruppe | Inhalt |
|---|---|
| Schätzung | das handgeschriebene Maschinenmodell aus `kw-passes`: Rechen- und Speicherzeit |
| Aufteilung | Gruppen, Threads, Kachelgröße, Phasen, Spuren |
| Rechenaufwand | Schritte je Thread, Schleifen, Divisionen im Index, untätige Spuren |
| Speicherzugriffe | Cachezeilen je Ladebefehl, Anteil neuer Zeilen, geteilte Zeilen benachbarter SIMD-Gruppen und Threadgruppen |

Die Speichermerkmale entstehen durch Abspielen weniger Threads: eine SIMD-Gruppe aus der Mitte, ihre Nachbarin und eine aus der nächsten Threadgruppe, höchstens vier Iterationen je Schleife. Das ist genauer als eine Formel über Schrittweiten, weil Verschachtelung und Randabfragen richtig mitlaufen.

## Lerner
Gradient Boosting mit Regressionsbäumen, 200 Bäume der Tiefe 5, eigene Implementierung (rund 200 Zeilen, deterministisch, keine Abhängigkeit). Die Parameter standen vor dem ersten Ergebnis fest und wurden danach nicht geändert. Gelernt wird aus der Messdatenbank in unter einer Sekunde; eine Modelldatei gibt es deshalb nicht.

## Teilung der Daten
Ein Kernel wird nur von einem Modell bewertet, das
- keinen Kernel aus einem Netz gesehen hat, in dem er vorkommt, und
- keinen Kernel seiner Familie gesehen hat.

Familie heißt: dieselbe Menge von Rechenoperationen, ohne Shapes, Attribute und Verdrahtung (70 Familien). Zusätzlich berichtet wird eine viel strengere Teilung nach der prägenden Operation (Depthwise, Faltung und Matmul, Reduktion, elementweise): Wie gut ist das Modell auf einer Art Kernel, die es nie gesehen hat?

## Vergleich
Gleiches Budget für alle: vier Pläne und das Regelwerk, grob gemessen. Zufall zieht verschiedene Schrittfolgen aus demselben Suchraum. „Schätzung“ ist dieselbe Beam Search mit dem handgeschriebenen Modell. Danach treten alle Gewinner in einer unabhängigen, genauen Messung gegeneinander an.

## Risiken
| Risiko | Gegenmittel |
|---|---|
| Leck zwischen Lernen und Prüfen | Test mit auffälligen Werten in allem, was verboten ist |
| Suche nutzt Fehler des Modells aus | gemessen wird immer; das Regelwerk ist immer dabei |
| Datenbank enthält vor allem gute Pläne | Prüfung im echten Suchlauf, nicht nur auf gemessenen Plänen |
