# Fünf größte Risiken

| # | Risiko | Billigstes Experiment | Stand |
|---|---|---|---|
| R1 | Conv/Matmul dominieren, dort ruft Inductor cuDNN/cuBLAS bzw. getunte Templates. Ein generierter Kernel gewinnt das kaum; der Vorsprung muss aus dem Rest kommen (Amdahl). | Anteil je Modell: Operationen auf CPU, danach Zeitanteil per Profiler im schnellsten Inductor-Modus auf der Ziel-GPU | CPU-Teil: 91 % (mamba) bis 99,8 % (resnet18) der Skalaroperationen. Überschätzt den Zeitanteil, da der Rest speichergebunden ist. GPU-Teil: weitgehend ausgeräumt. Erzeugte `matmul2d`-Kacheln mit fusioniertem ReLU sind in 22 von 22 Fällen mindestens so schnell wie Eager (`m5pro/tiles.txt`, D36) |
| R2 | Capture bricht oder Op-Satz reicht nicht | Fünf Modelle durch Dynamo + AOTAutograd + core ATen, Ops zählen | Ausgeräumt für Capture: je 1 Graph, 0 Breaks, 10–34 Ops. Bestätigt für Op-Satz: Gather fehlt (D2); batch_norm, layer_norm, softmax, max_pool, cumsum, cat müssen wir selbst zerlegen |
| R3 | Effekte aus der Suche liegen im Messrauschen | A/A-Test: identischer Kernel als zwei „Systeme“, 5 Prozesse x 50 Messungen; kleinster nachweisbarer Effekt | offen, GPU nötig |
| R4 | Runtime-Overhead und gemeinsamer Speicher/Befehlspuffer mit PyTorch | Winzige Kernel per PyO3 auf PyTorch-Speicher; µs je Aufruf gegen Inductor (`bench/probes/launch.py`) | Gemessen: 8 µs je Aufruf plus 1 µs je Kernel, 0,6 µs je Eingabe; über torch.compile 15 µs gegen 6 µs bei Inductor. Bei Modellen ab einigen ms unkritisch, solange Fusion die Kernelzahl klein hält |
| R5 | Kostenmodell generalisiert nicht: effektive Stichprobe ist die Zahl der Familien, nicht der Varianten | Direkt nach B: 50 Kernel x 100 Zufallsvarianten, Gradient Boosting mit Leave-Family-Out, Regret von Top-k gegen Zufall | offen, GPU nötig |

Geprüft und herabgestuft: **NVRTC-Latenz als Suchbremse.** softmax-Varianten 74–106 ms, 12 Varianten/s mit einem Prozess, 30/s mit vier (sm_90, `--minimal`; ein früherer, nicht gespeicherter Lauf lag bei 45/s, die VM rauscht). 1000 Kandidaten je Kernel kosten damit etwa 33–83 s. Gilt für kleine Kernel; große Fusionen nachmessen.
