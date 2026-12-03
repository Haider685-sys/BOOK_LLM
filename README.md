# Book LLM — offline "learn a book, then ask it anything"

Give it a book (PDF, EPUB, DOCX, TXT, MD). It learns the book, then answers any question about it,
with page/chapter citations. Runs 100% offline on your own GPU, and the whole folder can be copied to another PC (see
[Moving to another PC](#moving-to-another-pc)).

## Setting up from GitHub

The repository holds only the program. The AI engine, the models (about 15 GB), the OCR data and your books
are not in it. On 64-bit Linux, with [Ollama](https://ollama.com/download) installed and internet for this
one-time setup, run from the cloned folder:

```bash
# 1. Python libraries (Python 3.9 or newer)
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt

# 2. AI engine: copy the installed Ollama into the folder
mkdir -p runtime/ollama/bin runtime/ollama/lib runtime/tessdata
cp "$(command -v ollama)" runtime/ollama/bin/
cp -a /usr/local/lib/ollama runtime/ollama/lib/

# 3. Models
for m in qwen3:8b nomic-embed-text qwen3-vl:4b-instruct qwen3-vl:8b-instruct; do ./get-model.sh "$m"; done

# 4. OCR data for scanned pages (Ubuntu/Debian)
sudo apt install tesseract-ocr && cp /usr/share/tesseract-ocr/5/tessdata/eng.traineddata runtime/tessdata/

# 5. Menu entry, then start
./install-shortcut.sh && ./bookai app
```

After that it runs offline. `setup-portable-python.sh` also needs the Python archive named inside it, which is
not in the repository; the `.venv` from step 1 is enough to run on the same PC.

## Quick start — desktop app

Open **Book LLM** from your applications menu, or run:

```bash
~/Downloads/BOOK_LLM/bookai app
```

1. Click **Add a book** (or drop PDF/EPUB/DOCX/TXT files onto the window). A progress card shows it
   reading, indexing and studying the book. You can already ask questions once indexing is done.
2. Type a question and press Enter. The answer streams in with highlighted citations. Click
   **read the passages** under an answer to see exactly which parts of the book it used.
3. Use the tick boxes in the Library to choose which books to ask about. To remove a book, right-click it
   or select it and click **Remove selected book**.

It's a normal desktop window (Qt), not a browser page, and it doesn't run a web server. If you close it while a
book is being learned, it resumes the next time you open it. When it's started from the menu, messages
are logged to `book_llm.log`.

## Quick start — terminal

```bash
cd ~/Downloads/BOOK_LLM

# 1. drop one or more books into the books/ folder
cp ~/some-book.pdf books/

# 2. run it — new books are learned automatically, then a chat starts
./bookai
```

```
You: Who is the main character and what does she want?
Book: ... [ch. 1]  [ch. 3]
Sources: [ch. 1], [ch. 3]
```

In chat: `/sources` shows the exact passages used, `/new` starts a fresh conversation, `/exit` quits.

## Commands

| Command | What it does |
|---|---|
| `./bookai app` (or `./bookai gui`) | Open the desktop app |
| `./bookai` | Learn any new books in `books/`, then chat about all of them in the terminal |
| `./bookai learn FILE [--name NAME]` | Learn a book from anywhere on disk |
| `./bookai learn FILE --quick` | Index only (fast, skips study notes) |
| `./bookai learn FILE --force` | Re-learn from scratch |
| `./bookai ask "question" [--book NAME] [--show-sources]` | One question, one answer |
| `./bookai chat --book NAME` | Chat about one specific book |
| `./bookai books` | List learned books |
| `./bookai forget NAME` | Remove a learned book |
| `./bookai --model NAME app` | Use a different model from `models/` |

## How "learning" works

Retraining the model's weights on every book would be slow, need a lot of GPU memory, and make
a small model *more* likely to make up details. Instead Book LLM learns each book like a
student does:

1. **Read** — extracts the text and keeps page numbers (PDF) or chapter names (EPUB/TXT/DOCX).
   Scanned pages are read with OCR.
2. **Index** — splits it into overlapping ~220-word passages and builds two indexes: a semantic
   one (`nomic-embed-text` embeddings, matches meaning) and a keyword one (BM25, matches exact
   names, numbers and terms).
3. **Read equations** (PDFs) — equations printed as pictures are converted to exact LaTeX by the
   vision model `qwen3-vl:4b-instruct`, matched to their numbers, and put back into the text.
4. **Read figures** (PDFs) — every captioned figure (graphs, block diagrams, images) is described by
   the vision model `qwen3-vl:8b-instruct`: axes, curves, values, blocks and connections. The
   descriptions are searchable, and the app shows the figure itself next to answers that use it.
5. **Map concepts** — `qwen3:8b` goes through the book section by section and records every technical
   concept: its definition, other names and abbreviations, defining equations, related concepts and
   pages. Questions about a concept get its definitions and connections from across the whole book.
6. **Study** — the local LLM reads the *whole* book section by section, writes detailed study notes
   for each section, and then writes an overview of the whole book. This is what lets it answer broad
   questions ("what are the main themes?") as well as detailed ones.
7. **Answer** — for each question it pulls the best matching passages, notes, concepts and figures,
   and the LLM answers **only from them**, with citations. If the book doesn't say, it says so.
   Tick **Think deeper** in the app (or `ask --deep`) for concept explanations, derivations and
   comparisons: the model reasons step by step first (about 20–60 seconds).

Learning only happens once per book; you can stop it and it picks up later. Everything is
saved in `library/<book-id>/`. For a 900-page textbook on an RTX 5070, expect roughly 3 to 4 hours
in total, most of it reading figures.

## Everything is inside this folder (offline + portable)

| Folder / file | What it is |
|---|---|
| `bookai` | Launcher: starts the bundled AI engine, then the app or command |
| `book_llm.py`, `app.py` | The program (learning + answering, and the desktop app) |
| `runtime/ollama/` | Local AI engine (Ollama 0.32.4) with GPU support for NVIDIA (CUDA), AMD (ROCm), Vulkan, or plain CPU |
| `models/` | The AI models: `qwen3:8b` (answers, notes, concepts), `nomic-embed-text` (search), `qwen3-vl:4b-instruct` (equations), `qwen3-vl:8b-instruct` (figures) |
| `runtime/python/` | Portable Python 3.12 with all libraries (installed by `setup-portable-python.sh`) |
| `runtime/tessdata/` | OCR language data for scanned pages (no Tesseract install needed) |
| `books/` | Copies of the books you added |
| `library/` | What it learned from each book (index, study notes, overview) |
| `settings.ini` | Which books are ticked in the app |

No internet is used when it runs. The bundled engine runs on its own port (11435) with the models
in `models/`, so it never mixes with an Ollama installed on the PC.

### Moving to another PC

1. On this PC run `./make-portable-copy.sh`. It creates one file, `BookLLM-portable.tar` (about 14 GB),
   next to this folder. Copy that file to the other PC with a USB drive formatted **exFAT** or **NTFS**
   (FAT32 can't hold files over 4 GB).
2. On the other PC run:
   ```bash
   tar -xf BookLLM-portable.tar
   BOOK_LLM/install-shortcut.sh      # adds "Book LLM" to that PC's applications menu
   ```
3. Open **Book LLM** from the menu. Your learned books come along, so nothing needs re-learning.

Requirements on the other PC: 64-bit Linux with a desktop from 2021 or newer (e.g. Ubuntu 22.04+), and
about 15 GB of disk. An NVIDIA GPU with its driver installed gives fast answers (2–5 s). Without a
GPU it still works on the CPU, but answers and learning are much slower.

## Settings (environment variables)

| Variable | Default | |
|---|---|---|
| `BOOK_LLM_MODEL` | `qwen3:8b` | Chat model (must exist in `models/`) |
| `BOOK_LLM_EMBED_MODEL` | `nomic-embed-text` | Embedding model (re-learn books with `--force` if changed) |
| `BOOK_LLM_CTX` | `12288` | Context window in tokens |
| `BOOK_LLM_PORT` | `11435` | Port of the bundled AI engine |
| `BOOK_LLM_LIBRARY` | `./library` | Where learned books are stored |
| `BOOK_LLM_INBOX` | `./books` | Where added books are copied |

## Notes

- **Scanned PDF pages** (images with no text layer) are read automatically with OCR, using the bundled
  language data in `runtime/tessdata/`. To OCR a book that was learned before OCR was available,
  re-learn it with `./bookai learn books/FILE.pdf --force`.
- **Page questions:** "explain page 728" or "what does p. 40-42 say about X" pulls those exact pages.
  Page numbers are the ones your PDF viewer shows (or the book's printed numbers, if the PDF defines them).
- Equations are extracted from PDFs as plain text, so questions about the exact form of an equation
  are weaker than questions about concepts and explanations.
- The answers are only as good as what's in the book and what the passage search finds. In the app,
  **read the passages** under an answer shows exactly what the model was looking at.
