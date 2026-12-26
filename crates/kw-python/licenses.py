"""Schreibt THIRD-PARTY-LICENSES.txt: die Lizenzen dessen, was im Python-Modul mitgelinkt ist.

`--check` vergleicht nur. Alle gelinkten Crates erlauben MIT; wir verteilen sie unter MIT."""
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "THIRD-PARTY-LICENSES.txt"

# Die objc2-Crates liefern keine Lizenzdatei mit. Wortlaut aus LICENSE-MIT.txt von
# github.com/madsmtm/objc2; die Standardbibliothek entsprechend aus github.com/rust-lang/rust.
MIT = """Permission is hereby granted, free of charge, to any
person obtaining a copy of this software and associated
documentation files (the "Software"), to deal in the
Software without restriction, including without
limitation the rights to use, copy, modify, merge,
publish, distribute, sublicense, and/or sell copies of
the Software, and to permit persons to whom the Software
is furnished to do so, subject to the following
conditions:

The above copyright notice and this permission notice
shall be included in all copies or substantial portions
of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF
ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED
TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A
PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT
SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY
CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION
OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR
IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
DEALINGS IN THE SOFTWARE.
"""


def cargo(*args):
    return subprocess.run(["cargo", *args], cwd=ROOT, check=True, capture_output=True, text=True).stdout


def text():
    tree = cargo("tree", "--locked", "-p", "kw-python", "--target", "aarch64-apple-darwin",
                 "-e", "normal,no-proc-macro", "--prefix", "none", "-f", "{p}")
    linked = sorted({tuple(line.split()[:2]) for line in tree.splitlines()})
    meta = json.loads(cargo("metadata", "--locked", "--format-version", "1"))
    packages = {(p["name"], "v" + p["version"]): p for p in meta["packages"]}
    parts = ["Third-party software linked into the kernelwright Python module, used under the MIT license.\n"]
    for key in linked:
        p = packages[key]
        if p["source"] is None:  # eigenes Crate
            continue
        name = f"{p['name']} {p['version']}"
        if not re.search(r"\bMIT\b", p["license"] or ""):
            sys.exit(f"{name}: Lizenz {p['license']} erlaubt kein MIT")
        file = Path(p["manifest_path"]).parent / "LICENSE-MIT"
        if file.exists():
            license = file.read_text()
        elif p["repository"] == "https://github.com/madsmtm/objc2":
            license = "Copyright Mads Marquart\n\n" + MIT
        else:
            sys.exit(f"{name}: kein Lizenztext bekannt")
        parts.append(f"{name}\n{p['repository']}\n\n{license.strip()}\n")
    parts.append("Rust standard library\nhttps://github.com/rust-lang/rust\n\n"
                 "Copyright (c) The Rust Project Contributors\n\n" + MIT)
    return ("\n" + "-" * 72 + "\n\n").join(parts)


if __name__ == "__main__":
    if "--check" not in sys.argv:
        OUT.write_text(text())
    elif not OUT.exists() or OUT.read_text() != text():
        sys.exit(f"{OUT.name} ist veraltet: python3 crates/kw-python/licenses.py")
