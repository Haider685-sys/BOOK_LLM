#!/usr/bin/env bash
# Adds "Book LLM" to this PC's applications menu, pointing at wherever this folder now lives.
# Run it once after copying the folder to a new PC (or after moving the folder).
set -e
DIR="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd)"
chmod +x "$DIR/bookai" "$DIR/make-portable-copy.sh" "$DIR/runtime/ollama/bin/ollama" 2>/dev/null || true
APPS="$HOME/.local/share/applications"
mkdir -p "$APPS"
cat > "$APPS/book-llm.desktop" <<EOF
[Desktop Entry]
Type=Application
Name=Book LLM
GenericName=Offline Book Assistant
Comment=Learns your books and answers questions about them, fully offline
Exec="$DIR/bookai" app
Icon=$DIR/assets/book-llm.svg
Terminal=false
Categories=Education;
Keywords=book;pdf;ai;llm;offline;study;
StartupWMClass=book-llm
EOF
chmod +x "$APPS/book-llm.desktop"
update-desktop-database "$APPS" >/dev/null 2>&1 || true
echo "Added 'Book LLM' to the applications menu (it may take a moment, or a log-out, to appear)."
