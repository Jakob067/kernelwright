#!/usr/bin/env bash
# Alles, was vor einem Commit gruen sein muss und keine GPU braucht.
# Aufruf: ./check.sh [SEEDS]   (Standard 10000, das ist Gate A)
set -euo pipefail
cd "$(dirname "$0")"
cargo fmt --check
cargo clippy --quiet --all-targets -- -D warnings
python3 crates/kw-python/licenses.py --check
cargo build --release --quiet
crates/kw-python/build.sh
log=$(mktemp -d)
trap 'rm -rf "$log"' EXIT
# Unabhaengige Teile gleichzeitig; ein Fehler in einem Teil laesst das Skript scheitern.
cargo test --quiet > "$log/1-tests" 2>&1 & pids=($!)
docs/design/check.sh > "$log/2-entwurf" 2>&1 & pids+=($!)
target/release/kw replay tests/cases/*.txt > "$log/3-faelle" 2>&1 & pids+=($!)
target/release/kw mutants --jobs 4 --seeds 0..10000 > "$log/4-mutanten" 2>&1 & pids+=($!)
target/release/kw fuzz --jobs 4 --seeds "0..${1:-10000}" > "$log/5-fuzz" 2>&1 & pids+=($!)
target/release/kw edges > "$log/7-randwerte" 2>&1 & pids+=($!)
# Absenkung in Schleifen, sequenziell interpretiert: mit allen Passes, ohne alle und mit
# zufaelligen Plaenen aus dem Suchraum.
{ target/release/kw replay --against loops tests/cases/*.txt &&
  target/release/kw edges --against loops &&
  target/release/kw fuzz --against loops --jobs 2 --seeds "0..${1:-10000}" &&
  target/release/kw fuzz --against loops --jobs 2 --seeds "0..${1:-10000}" --skip all &&
  target/release/kw fuzz --against loops --jobs 2 --seeds "0..${1:-10000}" --plans random
} > "$log/6-schleifen" 2>&1 & pids+=($!)
# Jeder Pass einzeln abgeschaltet.
for pass in parallelize tiles layout fuse prepare reuse; do
  echo "ohne $pass:"
  target/release/kw fuzz --against loops --jobs 2 --seeds "0..${1:-10000}" --skip $pass || exit 1
done > "$log/9-passes" 2>&1 & pids+=($!)
.venv/bin/python tests/test_torch.py Mapping > "$log/8-torch" 2>&1 & pids+=($!)
rc=0
for p in "${pids[@]}"; do wait "$p" || rc=1; done
sed -i.bak 's/^test result/  test result/' "$log/1-tests"
grep -E 'test result|FAILED|panicked|error' "$log/1-tests" | grep -v ' 0 passed' || true
tail -n 1 "$log/2-entwurf"
cat "$log/3-faelle" "$log/4-mutanten" "$log/5-fuzz" "$log/7-randwerte"
echo "--- Schleifen-IR gegen Graph-Interpreter"
grep -vE '^  |^unentscheidbar|^verglichene' "$log/6-schleifen" "$log/9-passes" -h || true
echo "--- ATen -> Graph-IR gegen Eager-PyTorch"
cat "$log/8-torch"
[ $rc -eq 0 ] && echo "ALLES GRUEN" || echo "FEHLGESCHLAGEN"
exit $rc
