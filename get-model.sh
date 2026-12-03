#!/usr/bin/env bash
# Downloads an Ollama model and copies it into this folder's models/ (needs internet, once).
#   ./get-model.sh qwen3-vl:8b-instruct
# Uses the PC's installed Ollama to download (it resumes after interruptions), then copies the files into
# models/ and checks each one's checksum. Progress: get-model.log in this folder.
DIR="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd)"
MODEL="${1:?usage: ./get-model.sh MODEL}"
LOG="$DIR/get-model.log"
SRC="${OLLAMA_MODELS_DIR:-/usr/share/ollama/.ollama/models}"
say() { echo "$(date '+%Y-%m-%d %H:%M:%S')  $*" | tee -a "$LOG"; }

command -v ollama >/dev/null || { say "ERROR: Ollama is not installed on this PC (needed only for downloading)."; exit 1; }
say "Downloading $MODEL ..."
ok=""
for attempt in $(seq 1 60); do
    if ollama pull "$MODEL" 2>&1 | tr '\r' '\n' | grep -q "^success"; then ok=1; break; fi
    say "  attempt $attempt interrupted; retrying in 15 s (download resumes where it stopped)"
    sleep 15
done
[ -n "$ok" ] || { say "ERROR: download kept failing. Run this script again later."; exit 1; }
say "Downloaded. Copying into $DIR/models ..."

name="${MODEL%%:*}"; tag="${MODEL#*:}"; [ "$tag" = "$MODEL" ] && tag=latest
case "$name" in */*) rel="$name" ;; *) rel="library/$name" ;; esac
MF="$SRC/manifests/registry.ollama.ai/$rel/$tag"
[ -f "$MF" ] || { say "ERROR: manifest not found at $MF"; exit 1; }
mkdir -p "$DIR/models/blobs" "$DIR/models/manifests/registry.ollama.ai/$rel"
for d in $(grep -o 'sha256:[0-9a-f]\{64\}' "$MF" | sort -u); do
    f="sha256-${d#sha256:}"
    if [ ! -f "$DIR/models/blobs/$f" ]; then cp "$SRC/blobs/$f" "$DIR/models/blobs/$f.tmp" && mv "$DIR/models/blobs/$f.tmp" "$DIR/models/blobs/$f"; fi
    [ "$(sha256sum "$DIR/models/blobs/$f" | cut -d' ' -f1)" = "${d#sha256:}" ] || { say "ERROR: $f is damaged; delete it and run again."; exit 1; }
done
cp "$MF" "$DIR/models/manifests/registry.ollama.ai/$rel/$tag"
say "DONE: $MODEL is installed in Book LLM. Close and reopen Book LLM to use it."
