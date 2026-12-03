#!/usr/bin/env bash
# One-time setup (needs internet once): installs a portable Python inside this folder (runtime/python)
# together with the libraries Book LLM uses. After this the folder is fully self-contained.
# Python build: python-build-standalone 3.12.16 (github.com/astral-sh/python-build-standalone),
# checked against its published SHA-256 below.
set -e
DIR="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd)"
ARCHIVE="$DIR/runtime/python-3.12-portable.tar.gz"
SHA="386028a53cceb3be3c1ef8d8828f707d7d3aab67631049f9806e0fb3665a40c8"

echo "$SHA  $ARCHIVE" | sha256sum -c -
rm -rf "$DIR/runtime/python"
tar -xzf "$ARCHIVE" -C "$DIR/runtime"
"$DIR/runtime/python/bin/python3" -m pip install --upgrade pip
"$DIR/runtime/python/bin/python3" -m pip install -r "$DIR/requirements.txt"
"$DIR/runtime/python/bin/python3" -c "import numpy, pypdf, ebooklib, bs4, docx, fitz, PySide6; print('Portable Python ready.')"
rm -f "$ARCHIVE"
echo "Done. Book LLM now uses runtime/python. The old .venv folder is no longer needed and can be deleted."
