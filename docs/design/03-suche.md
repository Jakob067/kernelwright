# Entwurf Etappe D: Suchraum und Beam Search

## Einheit der Suche: `Problem`
Ein Kernel, herausgelöst aus seinem Modell: der Teilgraph, den er rechnet, mit seinen Puffern als Eingaben. Als Text ist er Schlüssel der Messdatenbank, Testfall und später Eingabe des Kostenmodells. Gleiche Kernel aus verschiedenen Modellen sind dieselbe Aufgabe. Ein Test prüft auf 3000 Zufallsgraphen und den Entwicklungsmodellen, dass der herausgelöste Kernel Zeile für Zeile der des ganzen Programms ist.

Fusion und Speicherplan bleiben fest. Gesucht wird nur über den Plan je Kernel (`Schedule`); gemeinsam zu suchen wäre ein anderes, viel größeres Problem.

## Schritte
| Schritt | Was er ändert |
|---|---|
| `kachel RxC`, `schleifen` | Matrixprodukt mit `matmul2d` in Kacheln oder als Schleifen (Tiling) |
| `gruppe RxC` | benachbarte Kacheln in einer Threadgruppe, je eine SIMD-Gruppe |
| `threads N` | Gruppengröße, zeilenweise verteilt |
| `block A:N,...` | rechteckiger Ausschnitt je Gruppe; die Reihenfolge der Achsen ist die der Schleifen (Tiling, Schleifentausch) |
| `spuren an/aus` | Reduktion über die Spuren einer SIMD-Gruppe (Vektorisierung) |
| `ausrollen N` | innerste Reduktionsschleifen ausschreiben |
| `teilen N` | Reduktion auf N SIMD-Gruppen verteilen, Teilergebnisse über den Speicher der Threadgruppe (lokaler Speicher) |

Ein Fund ist die Folge seiner Schritte ab dem festen Regelwerk, als Text gespeichert. Abspielen heißt: Schritte anwenden, absenken, derselbe Kernel.

## Gültigkeit
Kein Schritt ist Vertrauenssache. Jeder Kernel geht durch den Verifier (Zugriffe, disjunkte Stores, eine Schreibstelle je Element), dann gelten zwei Grenzen der GPU: höchstens 1024 Threads je Gruppe und geschätzt höchstens 10 s Laufzeit. Ein Schritt über eine Grenze fällt weg. Ein Kernel, den der Verifier ablehnt, ist ein Fehler der Absenkung und bricht die Suche ab.

Der Fuzzer rechnet dieselben Zufallsgraphen mit zufälligen Schrittfolgen je Kernel (`--plans random`), auf der Schleifen-IR und auf der GPU.

## Suche
Beam Search: aus jedem der besten `width` Pläne alle Schritte, gleiche Kernel nur einmal, alle neuen messen, die besten behalten. Ende, wenn eine Runde nichts verbessert.

Alle Varianten einer Aufgabe rechnen auf denselben Puffern und wechseln sich in der Messung ab. Grob messen reicht zum Aussortieren; die besten treten noch einmal gegeneinander an.

**Der Gewinner einer Suche ist geschönt:** unter vielen gleich guten Varianten gewinnt die mit dem glücklichsten Messwert. Berichtet wird deshalb nur eine unabhängige Nachmessung von Fund und Regelwerk, und als Rauschen gilt derselbe Vergleich des Regelwerks mit sich selbst.

## Risiken
| Risiko | Gegenmittel |
|---|---|
| Fund ist allein schnell, im Modell nicht (Caches, Nachbarn) | ganze Modelle mit gefundenen Plänen nachmessen |
| Suche nutzt eine Schwäche des Messstands aus | Nachmessung in anderer Reihenfolge, Differenztest je Fund |
| Auswahl der Kernel schönt das Ergebnis | Korpus steht vor der Suche fest, alle Kernel zählen |
