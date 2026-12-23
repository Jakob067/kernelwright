#!/usr/bin/env bash
# Alles, was die GPU dieses Rechners braucht. Aufruf: ./check-gpu.sh [SEEDS]
# (Standard 10000, das ist der erste Teil von Gate B)
set -euo pipefail
cd "$(dirname "$0")"
seeds="${1:-10000}"
cargo build --release --quiet
kw=target/release/kw
log=$(mktemp -d)
trap 'rm -rf "$log"' EXIT
cargo test --quiet -p kw-runtime --test gpu -- --ignored > "$log/tests" 2>&1 || { cat "$log/tests"; exit 1; }
grep 'test result' "$log/tests"
$kw replay --against metal tests/cases/*.txt
$kw edges --against metal
$kw fuzz --against metal --seeds "0..$seeds"
$kw mutants --against metal --seeds "0..$seeds"

# Dieselben Kernel mit Apples Validierung: Zugriffe ausserhalb der Puffer und API-Fehler. Dass sie
# solche Zugriffe meldet, prueft shader_validation_reports_out_of_bounds_loads.
echo "--- mit Metal-Validierung"
export MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 MTL_SHADER_VALIDATION_REPORT_TO_STDERR=1
{ $kw edges --against metal && $kw replay --against metal tests/cases/*.txt &&
  $kw fuzz --against metal --seeds 0..400 --jobs 4
} > "$log/validierung" 2>&1 || { cat "$log/validierung"; exit 1; }
if grep -m 20 -E 'Invalid|failed assertion' "$log/validierung"; then
  echo "FEHLGESCHLAGEN: Metal-Validierung"; exit 1
fi
grep -E 'Fehlschlaege|Enabled' "$log/validierung" | sort -u
echo "GPU GRUEN"
