#!/usr/bin/env bash
# Gate B: alles, was die GPU dieses Rechners braucht. Aufruf: ./check-gpu.sh [SEEDS]
# (Standard: 10000 Zufallsgraphen, dieselben wie in Gate A)
set -euo pipefail
cd "$(dirname "$0")"
seeds="${1:-10000}"
cargo build --release --quiet
cargo test --quiet -p kw-runtime --test gpu --no-run 2> /dev/null
crates/kw-python/build.sh
kw=target/release/kw
torch=".venv/bin/python tests/test_torch.py"
log=$(mktemp -d)
trap 'rm -rf "$log"' EXIT

names=()
pids=()
part() { # part NAME BEFEHL...: unabhaengiger Teil im Hintergrund
  names+=("$1")
  "${@:2}" > "$log/$1" 2>&1 &
  pids+=($!)
}
graphs() { # graphs SEEDS JOBS
  $kw replay --against metal tests/cases/*.txt && $kw edges --against metal &&
    $kw fuzz --against metal --seeds "0..$1" --jobs "$2"
}
# Apples Validierung meldet Zugriffe ausserhalb der Puffer und API-Fehler. Dass sie das wirklich tut,
# prueft shader_validation_reports_out_of_bounds_loads. Ihre Meldungen beenden den Prozess nicht.
validated() {
  export MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 MTL_SHADER_VALIDATION_REPORT_TO_STDERR=1
  "$@"
}
part runtime cargo test --quiet -p kw-runtime --test gpu -- --ignored
part graphen graphs "$seeds" 5
part suchraum $kw fuzz --against metal --plans random --seeds "0..$seeds" --jobs 4
part mutanten $kw mutants --against metal --seeds "0..$seeds" --jobs 4
part torch.compile $torch Gpu
part validierung-graphen validated graphs 400 2
part validierung-suchraum validated $kw fuzz --against metal --plans random --seeds 0..400 --jobs 2
# Ohne die beiden Vergleiche mit Eager: dessen eigener var-Kernel verstoesst gegen die Validierung.
part validierung-torch validated $torch Gpu -k table_entry -k strides -k order -k survives -k threads -k mutated -k empty -k shape
# Zuletzt und allein: Neben fremder Last waechst ein Vorrat von PyTorch einmalig um rund 10 MB und
# schrumpft danach wieder. Ueber 120.000 Laeufe unter Last blieb der Speicher gleich.
while jobs -r | grep -q .; do sleep 0.2; done
part speicherleck .venv/bin/python tests/test_leak.py

rc=0
for i in "${!pids[@]}"; do
  out="$log/${names[i]}"
  state=gruen
  wait "${pids[i]}" || state=ROT
  if [[ ${names[i]} == validierung-* ]]; then
    grep -q 'GPU Validation Enabled' "$out" || { state=ROT; echo "Validierung war nicht an" >> "$out"; }
    ! grep -q -E 'Invalid|failed assertion' "$out" || state=ROT
  fi
  echo "=== ${names[i]}: $state"
  if [ $state = ROT ]; then
    rc=1
    cat "$out"
  else
    grep -vE 'Validation Enabled$|^[.]*$|^-+$|bestanden,' "$out" || true # nichts uebrig ist kein Fehler
  fi
done
[ $rc -eq 0 ] && echo "GPU GRUEN" || echo "FEHLGESCHLAGEN"
exit $rc
