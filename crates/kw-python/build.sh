#!/usr/bin/env bash
# Baut das Python-Modul und macht das Paket unter crates/kw-python/python importierbar.
set -euo pipefail
cd "$(dirname "$0")/../.."
cargo build --release --quiet -p kw-python
lib=target/release/lib_native.dylib
[ -f "$lib" ] || lib=target/release/lib_native.so
ln -sfn "../../../../$lib" crates/kw-python/python/kernelwright/_native.so
