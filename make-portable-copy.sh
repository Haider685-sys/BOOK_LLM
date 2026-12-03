#!/usr/bin/env bash
# Packs the whole Book LLM folder (program, AI engine, models, OCR data, learned books) into ONE file:
#     BookLLM-portable.tar   (created next to this folder)
# A single .tar file copies safely to any USB drive (FAT32 excepted: it can't hold files over 4 GB;
# use an exFAT or NTFS drive). On the other PC:
#     tar -xf BookLLM-portable.tar
#     BOOK_LLM/install-shortcut.sh        # adds "Book LLM" to that PC's applications menu
set -e
DIR="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd)"
PARENT="$(dirname "$DIR")"
NAME="$(basename "$DIR")"
OUT="$PARENT/BookLLM-portable.tar"

if [ ! -x "$DIR/runtime/python/bin/python3" ]; then
    echo "The portable Python runtime (runtime/python) is not installed yet, so the copy would not run"
    echo "on another PC. See README.md, section 'Moving to another PC'."
    exit 1
fi

echo "Packing $DIR  ->  $OUT"
echo "(about 14 GB: this takes a few minutes)"
tar -cf "$OUT" -C "$PARENT" \
    --exclude="$NAME/.venv" --exclude="__pycache__" --exclude="$NAME/*.log" \
    --exclude="$NAME/books/*.part" \
    "$NAME"
echo
echo "Done: $OUT ($(du -h "$OUT" | cut -f1))"
echo "Copy that file to the other PC, then run there:"
echo "    tar -xf BookLLM-portable.tar"
echo "    $NAME/install-shortcut.sh"
