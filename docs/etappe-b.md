# Bericht Etappe B: Schleifen-IR, Codegen, Runtime, torch.compile

## 1. Gate: erfüllt
Befehl: `./check-gpu.sh` (32 s), dazu `./check.sh` ohne GPU (22 s). M5 Pro, Akkubetrieb.

| Forderung | Ergebnis |
|---|---|
| Alle Graphen aus A laufen auf der GPU mit gleichem Ergebnis | `Seeds 0..10000: 10000 Graphen, 91120 Knoten, 0 Fehlschlaege`, 0,50 % unentscheidbar (erlaubt 1 %) |
| Ein MLP läuft über `torch.compile(backend="kernelwright")` | f32, f16, bf16; Fehler gegen f64: 6,2e-8, 2,4e-4, 2,0e-3. Eager auf MPS: 7,4e-8, 2,4e-4, 2,0e-3 |
| Kein Speicherleck über 10.000 Ausführungen | Prozess -25 bis +12 Byte je Lauf, GPU 0 Byte. Über 200.000 Läufe 272 KiB, davon 256 in den ersten 40.000 |

Die Prüfung selbst ist geprüft: 14 von 14 eingebauten Fehlern gefunden, drei absichtliche Lecks bemerkt, Metals Validierung meldet einen absichtlichen Fehlzugriff, `check-gpu.sh` wird bei kaputten Teilen rot.

## 2. Messwerte
| | kernelwright | Eager MPS | Inductor |
|---|---|---|---|
| Aufwand je Aufruf, winziger Kernel (`bench/probes/launch.py`) | 15 µs | 1 µs | 6 µs |
| MLP 784-512-256-10, Batch 64 (grob, Median aus 12) | 196 µs | 69 µs | 63 µs |
| dasselbe, Batch 1024 | 2463 µs | 221 µs | 210 µs |

Tempo war kein Ziel von B: Die Kernel sind naiv, ein Knoten ist ein Kernel, ohne Kacheln und Fusion. f32-Matmul ist 1,8- bis 3,6-mal genauer als Eager (n = 64 und 784), f16 und bf16 gleichauf.

## 3. Entscheidungen und ihr Preis
- **Kernel laufen im Befehlspuffer von PyTorch (D33).** Keine Kopien, richtige Reihenfolge. Preis: gebunden an torch 2.16.
- **Eigene ATen-Tabelle, kein Rückfall auf Eager (D32).** Preis: jede fehlende Operation ist Handarbeit.
- **Genauigkeit ganzer Netze gegen f64, höchstens doppelter Eager-Fehler (D31).** Preis: hängt an der Qualität von Eager.
- **Schranken aus der Metal-Spezifikation, vor dem ersten GPU-Lauf (D21).** Seitdem nur verengt (D30).

Gefunden und mit Regressionstest behoben: Apples Compiler rundet `half / Konstante` falsch (D29, 2 von 50.000 Graphen); `fmod(half)` verliert das Vorzeichen der Null; subnormale bf16-Werte gingen verloren; Matmul in f16 rundete jedes Produkt; `x ** -2` in f16 war 3-mal ungenauer als Eager; `torch.ones(3)` ohne `device` kam still auf MPS statt CPU zurück; `detach()` wurde abgelehnt.

## 4. Bekannte Schwächen
- Für die Zielmodelle fehlen Operationen: ResNet 3 (Conv, BatchNorm, MaxPool), MobileNet 2, mamba 6, gpt2 7; dazu `scaled_dot_product_attention` und die exakte GELU (`erf`).
- Zwischenpuffer werden nicht wiederverwendet; große Netze brauchen dadurch viel Speicher (C).
- Eine Reduktion auf ein einziges Element läuft in einem GPU-Thread (D22).
- `linear` mit Bias rundet in f16 zweimal, Fehler bis 1,45-mal Eager (C).
- Nach der letzten Änderung an f16/bf16-Matmul liefen auf der GPU nur die 10.000 Gate-Graphen, nicht der breite Lauf mit 70.000.
- CI ist nie gelaufen (kein Push). Der Zweig ohne macOS ist mit clippy geprüft, nicht unter Linux.

## 5. Etappe C, größtes Risiko
Fusion muss die Kernelzahl senken, ohne Arbeit zu verdoppeln oder die Bindungsgrenze von 31 Puffern zu reißen. Das größte Risiko fürs Endziel bleibt R1: Bei Batch 1024 ist unser Matmul 12-mal langsamer als Apples. Entweder schließen Kacheln und Suche (D, E) diese Lücke, oder Matmul/Conv müssen als Bibliotheksaufruf zählen dürfen.
