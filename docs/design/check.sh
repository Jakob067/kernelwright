#!/usr/bin/env bash
# Prueft den IR-Entwurf: typkorrekt ohne Warnungen, Beispiele ausdrueckbar, Auswertung stimmt.
set -euo pipefail
cd "$(dirname "$0")/../.."
mkdir -p target/design
rustc --edition 2024 -O -D warnings docs/design/ir_examples.rs -o target/design/ir_examples
target/design/ir_examples
