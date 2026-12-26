#!/usr/bin/env bash
# Baut das Wheel zum Weitergeben nach dist/. Braucht macOS auf Apple Silicon und uv.
set -euo pipefail
cd "$(dirname "$0")/../.."
python3 crates/kw-python/licenses.py --check
# Ohne das stehen Pfade samt Benutzername dieses Rechners in den Panik-Meldungen des Moduls.
export RUSTFLAGS="--remap-path-prefix=$HOME=~ --remap-path-prefix=$PWD=."
# Das Backend braucht macOS 26; sonst liesse sich das Wheel auch auf aelteren Systemen installieren.
export MACOSX_DEPLOYMENT_TARGET=26.0
uv build --wheel --python .venv/bin/python --out-dir dist
