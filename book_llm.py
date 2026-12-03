#!/usr/bin/env python3
"""
Book LLM - a fully offline assistant that learns books and answers questions about them.

How "learning" a book works
  1. Read     - extract the text (PDF, EPUB, DOCX, TXT, MD) and keep page / chapter locations.
  2. Index    - split it into overlapping passages and embed each one (semantic search),
                plus a keyword index (BM25) for exact names, numbers and terms.
  3. Study    - the local LLM reads the whole book section by section and writes detailed
                study notes, then a book overview. These are searchable too, so broad
                questions ("what is the main theme?") work as well as specific ones.
  4. Answer   - for every question the most relevant passages + notes are retrieved and the
                LLM answers from them only, citing pages/chapters.

Everything runs locally through Ollama (https://ollama.com). No internet needed after setup.

Usage
  python book_llm.py                       # learn new books in ./books, then start chatting
  python book_llm.py learn path/to/book.pdf
  python book_llm.py ask "Who is the narrator?" [--book NAME]
  python book_llm.py chat [--book NAME]
  python book_llm.py books
  python book_llm.py forget NAME
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import socket
import sys
import time
import urllib.error
import urllib.request
import warnings
from collections import Counter, defaultdict
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

warnings.filterwarnings("ignore")

# --------------------------------------------------------------------------- config

HERE = Path(__file__).resolve().parent
LIBRARY_DIR = Path(os.environ.get("BOOK_LLM_LIBRARY", HERE / "library"))
INBOX_DIR = Path(os.environ.get("BOOK_LLM_INBOX", HERE / "books"))
OLLAMA_URL = os.environ.get("BOOK_LLM_OLLAMA_URL", "http://localhost:11434").rstrip("/")
CHAT_MODEL = os.environ.get("BOOK_LLM_MODEL", "qwen3:8b")
EMBED_MODEL = os.environ.get("BOOK_LLM_EMBED_MODEL", "nomic-embed-text")
EQ_MODEL = os.environ.get("BOOK_LLM_EQ_MODEL", "qwen3-vl:4b-instruct")   # reads equation images -> LaTeX
FIG_MODEL = os.environ.get("BOOK_LLM_FIG_MODEL", "qwen3-vl:8b-instruct")  # describes figures and graphs
TOP_FIGURES = 2           # figures given to the model per question (more when the user names them)
NUM_CTX = int(os.environ.get("BOOK_LLM_CTX", "12288"))
# OCR language data bundled with the program (PyMuPDF has the Tesseract engine built in)
TESSDATA_DIR = Path(os.environ.get("TESSDATA_PREFIX") or HERE / "runtime" / "tessdata")
if (TESSDATA_DIR / "eng.traineddata").exists():
    os.environ["TESSDATA_PREFIX"] = str(TESSDATA_DIR)

CHUNK_WORDS = 220          # target passage length
CHUNK_OVERLAP = 40         # words shared between neighbouring passages
SECTION_CHUNKS = 10        # passages per study-notes section (~2,000 words)
TOP_PASSAGES = 8           # passages given to the model per question
TOP_NOTES = 3              # study-note sections given to the model per question
SUPPORTED = {".pdf", ".epub", ".txt", ".md", ".docx"}

_TTY = sys.stdout.isatty()


def _c(code: str, s: str) -> str:
    return f"\033[{code}m{s}\033[0m" if _TTY else s


def dim(s): return _c("2", s)
def bold(s): return _c("1", s)
def green(s): return _c("32", s)
def yellow(s): return _c("33", s)
def red(s): return _c("31", s)
def cyan(s): return _c("36", s)


class BookLLMError(Exception):
    pass


# --------------------------------------------------------------------------- ollama client

_THINK_SUPPORTED = True


def _request(path: str, payload: Optional[dict] = None, timeout: int = 900):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(
        OLLAMA_URL + path, data=data, headers={"Content-Type": "application/json"},
        method="POST" if data is not None else "GET")
    try:
        return urllib.request.urlopen(req, timeout=timeout)
    except urllib.error.HTTPError as e:
        body = e.read().decode(errors="replace")
        try:
            msg = json.loads(body).get("error", body)
        except ValueError:
            msg = body
        raise BookLLMError(f"Ollama error ({e.code}): {msg}") from None
    except urllib.error.URLError:
        raise BookLLMError(
            f"Cannot reach Ollama at {OLLAMA_URL}. Start it with:  ollama serve") from None


def ensure_models(need_chat: bool = True) -> None:
    with _request("/api/tags", timeout=10) as r:
        names = {m["name"] for m in json.load(r).get("models", [])}

    def have(model: str) -> bool:
        return model in names or (":" not in model and f"{model}:latest" in names)

    missing = [m for m in ([EMBED_MODEL] + ([CHAT_MODEL] if need_chat else [])) if not have(m)]
    if missing:
        cmds = "\n".join(f"  ollama pull {m}" for m in missing)
        raise BookLLMError(f"Missing Ollama model(s). Download once (needs internet):\n{cmds}")


def have_model(model: str) -> bool:
    try:
        with _request("/api/tags", timeout=10) as r:
            names = {m["name"] for m in json.load(r).get("models", [])}
    except BookLLMError:
        return False
    return model in names or (":" not in model and f"{model}:latest" in names)


def embed(texts: List[str], progress: Optional[Callable[[int, int], None]] = None) -> np.ndarray:
    out = []
    batch = 32
    for i in range(0, len(texts), batch):
        with _request("/api/embed", {"model": EMBED_MODEL, "input": texts[i:i + batch],
                                     "truncate": True, "keep_alive": "30m"}) as r:
            out.extend(json.load(r)["embeddings"])
        if progress:
            progress(min(i + batch, len(texts)), len(texts))
    v = np.asarray(out, dtype=np.float32)
    v /= np.linalg.norm(v, axis=1, keepdims=True) + 1e-12
    return v


def _doc_prefix() -> str:
    return "search_document: " if "nomic" in EMBED_MODEL else ""


def _query_prefix() -> str:
    return "search_query: " if "nomic" in EMBED_MODEL else ""


_THINK_RE = re.compile(r"<think>.*?</think>\s*", re.S)


def chat(messages: List[dict], stream_to: Optional[Callable[[str], None]] = None,
         temperature: float = 0.7, max_tokens: int = 2000, think: bool = False,
         on_think: Optional[Callable[[int], None]] = None) -> str:
    """Call the local chat model. If stream_to is given, tokens are passed to it as they arrive.

    Sampling follows Qwen's recommended non-thinking settings: near-greedy decoding (very low
    temperature) can make these models repeat themselves forever, and max_tokens is a hard
    stop so a runaway reply can never hang the program.
    """
    global _THINK_SUPPORTED
    think = think and _THINK_SUPPORTED
    options = {"num_ctx": NUM_CTX, "temperature": temperature, "top_p": 0.8,
               "top_k": 20, "num_predict": max_tokens, "repeat_penalty": 1.05}
    if think:   # Qwen's recommended settings for thinking mode; reasoning needs room
        options.update(temperature=0.6, top_p=0.95, num_predict=max(max_tokens, 7000), num_ctx=NUM_CTX + 6144)
    payload = {"model": CHAT_MODEL, "messages": messages, "stream": stream_to is not None,
               "keep_alive": "30m", "options": options}
    if _THINK_SUPPORTED:
        payload["think"] = think
    try:
        return _chat_call(payload, stream_to, on_think)
    except BookLLMError as e:
        if _THINK_SUPPORTED and "think" in str(e).lower() and "support" in str(e).lower():
            _THINK_SUPPORTED = False          # model has no thinking mode; retry plainly
            return chat(messages, stream_to, temperature, max_tokens)
        raise
    except (socket.timeout, TimeoutError):
        raise BookLLMError("The model took too long to reply (timed out). Try again, or use a "
                           "smaller model with --model.") from None


def _chat_call(payload: dict, stream_to: Optional[Callable[[str], None]],
               on_think: Optional[Callable[[int], None]] = None) -> str:
    resp = _request("/api/chat", payload, timeout=600)
    thought = 0
    with resp:
        if stream_to is None:
            return _THINK_RE.sub("", json.load(resp)["message"]["content"]).strip()
        parts, in_think, pending = [], False, ""
        for line in resp:
            if not line.strip():
                continue
            msg = json.loads(line)
            if msg.get("error"):
                raise BookLLMError(msg["error"])
            piece = msg.get("message", {}).get("content", "")
            if on_think and msg.get("message", {}).get("thinking"):
                thought += len(msg["message"]["thinking"].split()) or 1
                on_think(thought)                       # reasoning is not shown, only its progress
            # filter any <think>...</think> block that a model emits inline
            pending += piece
            while pending:
                if in_think:
                    end = pending.find("</think>")
                    if end < 0:
                        pending = pending[-8:]
                        break
                    pending, in_think = pending[end + 8:].lstrip(), False
                else:
                    start = pending.find("<think>")
                    if start < 0:
                        # hold back a possible partial "<think>" tag at the end
                        keep = len(pending) - (7 if "<" in pending[-7:] else 0)
                        emit, pending = pending[:keep], pending[keep:]
                        if emit:
                            parts.append(emit)
                            stream_to(emit)
                        break
                    if pending[:start]:
                        parts.append(pending[:start])
                        stream_to(pending[:start])
                    pending, in_think = pending[start + 7:], True
            if msg.get("done"):
                break
        if pending and not in_think:
            parts.append(pending)
            stream_to(pending)
        return "".join(parts).strip()


# --------------------------------------------------------------------------- reading books

def clean_text(t: str) -> str:
    t = t.replace("\r", "\n").replace("­", "").replace("﻿", "")
    t = re.sub(r"(\w)-\n\s*(\w)", r"\1\2", t)      # join words hyphenated across lines
    t = re.sub(r"[ \t\f\v ]+", " ", t)
    t = re.sub(r" *\n *", "\n", t)
    t = re.sub(r"\n{3,}", "\n\n", t)
    return t.strip()


LOAD_WARNINGS: List[str] = []       # filled by loaders, saved with the book and shown to the user


def _pdf_pages_pymupdf(path: Path) -> Tuple[List[Tuple[str, List[str]]], Optional[str]]:
    import fitz  # PyMuPDF
    doc = fitz.open(str(path))
    if doc.needs_pass and not doc.authenticate(""):
        raise BookLLMError("This PDF is password protected.")
    texts = [p.get_text() for p in doc]
    scanned = [i for i, p in enumerate(doc) if len(texts[i].split()) < 5 and p.get_images()]
    if scanned:
        if (TESSDATA_DIR / "eng.traineddata").exists() or shutil.which("tesseract"):
            print(f"  {dim(f'{len(scanned)} pages are scanned images: reading them with OCR...')}")
            prog = Progress("OCR     ")
            for k, i in enumerate(scanned, 1):
                try:
                    tp = doc[i].get_textpage_ocr(dpi=300, full=True, language="eng")
                    texts[i] = doc[i].get_text(textpage=tp)
                except Exception:
                    pass
                prog(k, len(scanned))
        else:
            LOAD_WARNINGS.append(
                f"{len(scanned)} of {len(doc)} pages are scanned images and were skipped. "
                f"OCR language data is missing: put eng.traineddata in runtime/tessdata/ and re-learn the book.")
    pages = [(doc[i].get_label() or str(i + 1), texts[i].split("\n")) for i in range(len(doc))]
    title = (doc.metadata or {}).get("title") or None
    return pages, title


def _pdf_pages_pypdf(path: Path) -> Tuple[List[Tuple[str, List[str]]], Optional[str]]:
    import logging
    from pypdf import PdfReader
    logging.getLogger("pypdf").setLevel(logging.ERROR)      # font warnings are noise here
    reader = PdfReader(str(path))
    if reader.is_encrypted:
        try:
            reader.decrypt("")
        except Exception:
            raise BookLLMError("This PDF is password protected.")
    try:
        labels = list(reader.page_labels)
    except Exception:
        labels = []
    pages = []
    for i, page in enumerate(reader.pages):
        try:
            txt = page.extract_text() or ""
        except Exception:
            txt = ""
        label = labels[i] if i < len(labels) and labels[i] else str(i + 1)
        pages.append((label, txt.split("\n")))
    empty = sum(1 for _, lines in pages if len(" ".join(lines).split()) < 5)
    if empty > 0.1 * len(pages):
        LOAD_WARNINGS.append(f"{empty} of {len(pages)} pages have no readable text (probably scanned images).")
    title = None
    try:
        title = (reader.metadata or {}).get("/Title")
    except Exception:
        pass
    return pages, (str(title).strip() or None) if title else None


def load_pdf(path: Path) -> Tuple[List[Tuple[str, str]], Optional[str]]:
    try:
        pages, title = _pdf_pages_pymupdf(path)
    except ImportError:
        pages, title = _pdf_pages_pypdf(path)
    pages = [(label, [ln for ln in lines if ln.strip()]) for label, lines in pages]

    # Remove running headers/footers: lines at the top/bottom of a page that repeat across pages
    # once digits are ignored ("Melvin-5220033 book ISBN ... 19:29 420", "420 CHAPTER 9 Adaptive ...").
    def norm(ln: str) -> str:
        return re.sub(r"\d+", "#", " ".join(ln.lower().split()))

    edge = 3
    counts: Counter = Counter()
    for _, lines in pages:
        counts.update({norm(ln) for ln in lines[:edge] + lines[-edge:]})
    limit = max(4, int(0.02 * len(pages)))

    def boiler(ln: str, label: str) -> bool:
        k, s = norm(ln), ln.strip()
        if s == label:
            return True                          # bare page number
        if len(s) > 150 or len(s) < 15:
            return False                         # keep short lines: "(4.12)", "9.3", "Problems"
        if counts[k] >= limit:
            return True
        # repeated line that carries this page's own number = header/footer
        return counts[k] >= 3 and (s == label or s.startswith(label + " ") or s.endswith(" " + label))

    segs = []
    for label, lines in pages:
        n = len(lines)
        kept = [ln for j, ln in enumerate(lines)
                if not ((j < edge or j >= n - edge) and boiler(ln, label))]
        txt = clean_text("\n".join(kept))
        if txt:
            segs.append((f"p. {label}", txt))
    return segs, (title.strip() if isinstance(title, str) and title.strip() else None)


def load_epub(path: Path) -> Tuple[List[Tuple[str, str]], Optional[str]]:
    import ebooklib
    from bs4 import BeautifulSoup
    from ebooklib import epub
    book = epub.read_epub(str(path), options={"ignore_ncx": True})
    meta = book.get_metadata("DC", "title")
    title = meta[0][0] if meta else None
    segs, n = [], 0
    for idref, _ in book.spine:
        item = book.get_item_with_id(idref)
        if item is None or item.get_type() != ebooklib.ITEM_DOCUMENT:
            continue
        soup = BeautifulSoup(item.get_content(), "html.parser")
        for tag in soup(["script", "style"]):
            tag.decompose()
        text = clean_text(soup.get_text("\n"))
        # drop Project Gutenberg licence boilerplate if present
        m = re.search(r"\*\*\* ?START OF (THE|THIS) PROJECT GUTENBERG.*?\*\*\*", text)
        if m:
            text = text[m.end():].strip()
        m = re.search(r"\*\*\* ?END OF (THE|THIS) PROJECT GUTENBERG", text)
        at_end = m is not None
        if at_end:
            text = text[:m.start()].strip()
        if len(text.split()) < 20:
            if at_end:
                break
            continue
        n += 1
        label = f"section {n}"
        h = soup.find(["h1", "h2", "h3"])
        if h:
            head = " ".join(h.get_text(" ", strip=True).split())[:60]
            if head:
                label = head
        segs.append((label, text))
        if at_end:
            break
    return segs, title


HEADING_RE = re.compile(
    r"^(#{1,3}\s+\S.*"
    r"|(CHAPTER|Chapter|PART|Part|BOOK|Book|SECTION|Section|LESSON|Lesson|UNIT|Unit)\s+"
    r"([0-9]+|[IVXLCDM]+|[A-Z][a-zA-Z]+)\b.{0,60}"
    r"|(PROLOGUE|Prologue|EPILOGUE|Epilogue|INTRODUCTION|Introduction|PREFACE|Preface|FOREWORD|"
    r"Foreword|CONCLUSION|Conclusion|APPENDIX|Appendix|AFTERWORD|Afterword)\b[\w .:'\-]{0,50})$")


def _segments_from_paragraphs(paras: List[Tuple[str, bool]]) -> List[Tuple[str, str]]:
    segs, label, buf, prev_blank, want_title = [], None, [], True, False
    for text, is_head in paras:
        text = text.strip()
        if not text:
            buf.append("")
            prev_blank = True
            continue
        auto_head = prev_blank and len(text) < 70 and HEADING_RE.match(text)
        prev_blank = False
        if is_head or auto_head:
            if any(b.strip() for b in buf):
                segs.append((label, clean_text("\n".join(buf))))
            buf, label = [], " ".join(text.lstrip("#").split())[:50]
            # "CHAPTER IV." alone -> pick up the chapter title on the next line
            want_title = len(label.split()) <= 2
        elif want_title and not any(b.strip() for b in buf) and len(text) < 60:
            label = f"{label} {text}"[:60]
            want_title = False
        else:
            want_title = False
            buf.append(text)
    if any(b.strip() for b in buf):
        segs.append((label, clean_text("\n".join(buf))))
    if len(segs) <= 1:                      # no headings found: label by position instead
        words = " ".join(t for _, t in segs).split() if segs else []
        text_all = segs[0][1] if segs else ""
        paras_all = text_all.split("\n")
        segs, buf, count, n = [], [], 0, 1
        for p in paras_all:
            buf.append(p)
            count += len(p.split())
            if count >= 1000:
                segs.append((f"section {n}", "\n".join(buf)))
                buf, count, n = [], 0, n + 1
        if buf and words:
            segs.append((f"section {n}", "\n".join(buf)))
    return [(lbl or "start", t) for lbl, t in segs]


def _read_text_file(path: Path) -> str:
    raw = path.read_bytes()
    for enc in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def load_txt(path: Path) -> Tuple[List[Tuple[str, str]], Optional[str]]:
    text = _read_text_file(path).replace("\r\n", "\n")
    # strip Project Gutenberg licence header/footer if present
    m = re.search(r"\*\*\* ?START OF (THE|THIS) PROJECT GUTENBERG.*?\*\*\*", text)
    if m:
        text = text[m.end():]
    m = re.search(r"\*\*\* ?END OF (THE|THIS) PROJECT GUTENBERG", text)
    if m:
        text = text[:m.start()]
    return _segments_from_paragraphs([(ln, False) for ln in text.split("\n")]), None


def load_docx(path: Path) -> Tuple[List[Tuple[str, str]], Optional[str]]:
    import docx
    d = docx.Document(str(path))
    paras = []
    for p in d.paragraphs:
        style = (p.style.name or "").lower() if p.style is not None else ""
        paras.append((p.text, style.startswith(("heading", "title"))))
    for table in d.tables:
        for row in table.rows:
            paras.append((" | ".join(c.text.strip() for c in row.cells), False))
    title = (d.core_properties.title or "").strip() or None
    return _segments_from_paragraphs(paras), title


def load_book(path: Path) -> Tuple[List[Tuple[str, str]], Optional[str]]:
    ext = path.suffix.lower()
    loader = {".pdf": load_pdf, ".epub": load_epub, ".docx": load_docx,
              ".txt": load_txt, ".md": load_txt}.get(ext)
    if loader is None:
        raise BookLLMError(f"Unsupported file type '{ext}'. Supported: {', '.join(sorted(SUPPORTED))}")
    LOAD_WARNINGS.clear()
    return loader(path)


# --------------------------------------------------------------------------- chunking

_SENT_RE = re.compile(r"(?<=[.!?。\"'”])\s+|\n\n+")


def _merge_loc(a: str, b: str) -> str:
    if a == b:
        return a
    if a.startswith("p. ") and b.startswith("p. "):
        return f"pp. {a[3:]}-{b[3:]}"
    return f"{a} - {b}"


def make_chunks(segments: List[Tuple[str, str]]) -> List[dict]:
    units = []                                   # (text, n_words, location)
    for loc, text in segments:
        for sent in _SENT_RE.split(text):
            words = sent.split()
            for i in range(0, len(words), CHUNK_WORDS):
                piece = words[i:i + CHUNK_WORDS]
                if piece:
                    units.append((" ".join(piece), len(piece), loc))
    chunks, cur, cur_len, fresh = [], [], 0, 0

    def flush():
        chunks.append({"i": len(chunks), "text": " ".join(u[0] for u in cur),
                       "loc": _merge_loc(cur[0][2], cur[-1][2])})

    for u in units:
        cur.append(u)
        cur_len += u[1]
        fresh += 1
        if cur_len >= CHUNK_WORDS:
            flush()
            keep, k = [], 0
            for x in reversed(cur):
                if k + x[1] > CHUNK_OVERLAP:
                    break
                keep.insert(0, x)
                k += x[1]
            cur, cur_len, fresh = keep, k, 0
    if cur and fresh:
        flush()
    return chunks


# --------------------------------------------------------------------------- keyword search (BM25)

STOPWORDS = set("""a an and are as at be been but by can could did do does for from had has have he
her hers him his how i if in into is it its me my no not of on or our she so than that the their them
then there these they this those to was we were what when where which who whom why will with would you
your about also any all just more most other some such only own same very s t""".split())


def tokenize(text: str) -> List[str]:
    out = []
    for w in re.findall(r"[a-z0-9]+", text.lower()):
        if w in STOPWORDS:
            continue
        if len(w) > 4 and w.endswith("s") and not w.endswith("ss"):
            w = w[:-1]                          # very light plural folding
        out.append(w)
    return out


class BM25:
    def __init__(self, docs: List[List[str]], k1: float = 1.5, b: float = 0.75):
        self.n = len(docs)
        self.dl = np.array([len(d) for d in docs], dtype=np.float32)
        self.avgdl = float(self.dl.mean()) if self.n else 1.0
        self.k1, self.b = k1, b
        self.index: Dict[str, List[Tuple[int, int]]] = defaultdict(list)
        for i, d in enumerate(docs):
            for term, tf in Counter(d).items():
                self.index[term].append((i, tf))
        self.idf = {t: math.log(1 + (self.n - len(p) + 0.5) / (len(p) + 0.5))
                    for t, p in self.index.items()}

    def scores(self, query: List[str]) -> np.ndarray:
        s = np.zeros(self.n, dtype=np.float32)
        for term in set(query):
            idf = self.idf.get(term)
            if idf is None:
                continue
            for i, tf in self.index[term]:
                s[i] += idf * tf * (self.k1 + 1) / (
                    tf + self.k1 * (1 - self.b + self.b * self.dl[i] / self.avgdl))
        return s


# --------------------------------------------------------------------------- library storage

def slugify(s: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9]+", "-", s).strip("-").lower()
    return s[:60] or "book"


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _read_json(path: Path, default=None):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def _write_json(path: Path, obj) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(path)


def all_books() -> List[dict]:
    books = []
    if LIBRARY_DIR.exists():
        for d in sorted(LIBRARY_DIR.iterdir()):
            meta = _read_json(d / "meta.json")
            if meta and meta.get("status") in ("indexed", "ready"):
                books.append(meta)
    return books


def resolve_books(query: Optional[str]) -> List[str]:
    books = all_books()
    if not books:
        raise BookLLMError(
            f"No books learned yet. Put a book in {INBOX_DIR}/ or run:  bookai learn <file>")
    if not query:
        return [b["id"] for b in books]
    q = query.lower()
    exact = [b["id"] for b in books if b["id"] == q or b["title"].lower() == q]
    if exact:
        return exact
    hits = [b["id"] for b in books if q in b["id"] or q in b["title"].lower()]
    if not hits:
        names = ", ".join(b["id"] for b in books)
        raise BookLLMError(f"No book matches '{query}'. Learned books: {names}")
    return hits


# --------------------------------------------------------------------------- learning

Reporter = Optional[Callable[[str, int, int], None]]     # (stage, done, total) -> None


def _say(msg: str, report: Reporter = None) -> None:
    print(msg)
    if report:
        report(re.sub(r"\033\[[0-9;]*m", "", msg).strip(), 0, 0)


class Progress:
    def __init__(self, label: str, report: Reporter = None, stage: str = ""):
        self.label, self.t0, self.report, self.stage = label, time.time(), report, stage or label.strip()

    def __call__(self, done: int, total: int):
        if self.report:
            self.report(self.stage, done, total)
        frac = done / max(total, 1)
        el = time.time() - self.t0
        eta = (el / frac - el) if frac > 0 else 0
        bar = "#" * int(frac * 28)
        msg = f"\r  {self.label} [{bar:<28}] {done}/{total}"
        if 0 < frac < 1 and el > 3:
            msg += f"  ~{int(eta // 60)}m{int(eta % 60):02d}s left"
        sys.stdout.write(msg + " " * 6)
        sys.stdout.flush()
        if done >= total:
            sys.stdout.write("\n")


NOTES_PROMPT = """You are studying the book "{title}". Below is one section of it ({loc}).

Write thorough study notes for this section so that someone could answer detailed exam questions
WITHOUT the original text. Capture:
- every person / character mentioned and what they say, do, want or are described as
- events and plot points in order, with cause and effect
- key ideas, arguments, definitions, rules, lessons, and examples
- all specific facts: names, numbers, dates, places, objects, titles
- important or memorable quotes (exact words)

Use concise bullet points. Use only information from the section; never invent anything.

SECTION:
{text}"""

MERGE_PROMPT = """Below are study notes covering consecutive parts of the book "{title}".
Combine them into one condensed summary of this stretch of the book: main events/ideas in order,
the key people/concepts and important facts. Keep it under 350 words. Use only the notes.

NOTES:
{text}"""

OVERVIEW_PROMPT = """Below are summaries covering the whole book "{title}" from start to finish.
Write an overview of the book (about 400 words) covering: what the book is about and its genre/type,
how it is structured, the main characters or key concepts, the major events or arguments in order,
how it ends or what it concludes, and its main themes or takeaways. Use only the summaries.

SUMMARIES:
{text}"""


def _study(title: str, chunks: List[dict], bdir: Path, report: Reporter = None) -> None:
    sections = [chunks[i:i + SECTION_CHUNKS] for i in range(0, len(chunks), SECTION_CHUNKS)]
    notes = _read_json(bdir / "notes.json", []) or []
    if len(notes) < len(sections):
        print(f"  {dim('Studying the book and writing notes (this is the slow part; safe to stop with Ctrl+C and resume later)')}")
        prog = Progress("notes   ", report, "Studying the book and writing notes")
        prog(len(notes), len(sections))
        for si in range(len(notes), len(sections)):
            sec = sections[si]
            loc = _merge_loc(sec[0]["loc"].split(" - ")[0], sec[-1]["loc"].split(" - ")[-1])
            text = " ".join(c["text"] for c in sec)
            msgs = [{"role": "user", "content": NOTES_PROMPT.format(title=title, loc=loc, text=text)}]
            try:
                out = chat(msgs, max_tokens=1800)
            except BookLLMError:
                out = chat(msgs, max_tokens=1200)          # one retry, shorter
            notes.append({"i": si, "loc": loc, "text": out, "chunks": [c["i"] for c in sec]})
            _write_json(bdir / "notes.json", notes)
            prog(len(notes), len(sections))

    if not (bdir / "notes_vectors.npy").exists() or len(np.load(bdir / "notes_vectors.npy")) != len(notes):
        vec = embed([_doc_prefix() + f"Notes on {n['loc']}: {n['text']}" for n in notes])
        np.save(bdir / "notes_vectors.npy", vec)

    if not (bdir / "overview.txt").exists():
        _say(f"  {dim('Writing a book overview...')}", report)
        level = [n["text"] for n in notes]
        while sum(len(t.split()) for t in level) > 5000:       # hierarchical condensation
            groups, nxt, cur, cur_words = [], [], [], 0
            for t in level:
                cur.append(t)
                cur_words += len(t.split())
                if cur_words > 3500:
                    groups.append(cur)
                    cur, cur_words = [], 0
            if cur:
                groups.append(cur)
            for g in groups:
                nxt.append(chat([{"role": "user", "content": MERGE_PROMPT.format(
                    title=title, text="\n\n---\n\n".join(g))}], max_tokens=700))
            if len(nxt) >= len(level):
                break
            level = nxt
        overview = chat([{"role": "user", "content": OVERVIEW_PROMPT.format(
            title=title, text="\n\n---\n\n".join(level))}], max_tokens=1000)
        (bdir / "overview.txt").write_text(overview, encoding="utf-8")


# --------------------------------------------------------------------------- equations

EQ_PROMPT = """This image shows a mathematical expression from a textbook.
Transcribe it into LaTeX exactly as printed: same symbols, letters, subscripts, superscripts, primes,
brackets, fractions and functions. If it has several lines, use \\begin{aligned} ... \\end{aligned}
with & at the alignment points and \\\\ between lines. Do not include an equation number.
Output ONLY the LaTeX, with no $ signs, no code fences and no explanation.
If the image is not a mathematical expression (for example a photo, chart or diagram), output NOT_MATH."""

EQ_NUM_RE = re.compile(r"^\((\d{1,2}\.\d{1,3}[a-z]?)\)$")


def _equation_candidates(path: Path) -> List[dict]:
    """Equation images in a PDF, in reading order, each paired with its printed number if any."""
    import fitz
    doc = fitz.open(str(path))
    out = []
    for pno, page in enumerate(doc):
        label = page.get_label() or str(pno + 1)
        W, H = page.rect.width, page.rect.height
        info = page.get_text("dict")
        nums, lines = [], []
        for blk in info["blocks"]:
            if blk["type"] != 0:
                continue
            for ln in blk["lines"]:
                t = "".join(sp["text"] for sp in ln["spans"]).strip()
                m = EQ_NUM_RE.match(t)
                if m:
                    nums.append((ln["bbox"][1], ln["bbox"][3], m.group(1)))
                elif t:
                    lines.append((ln["bbox"][3], ln["bbox"][0], t))
        imgs = [blk["bbox"] for blk in info["blocks"] if blk["type"] == 1]
        imgs.sort(key=lambda r: (r[1], r[0]))
        used = set()
        for k, (x0, y0, x1, y1) in enumerate(imgs):
            w, h = x1 - x0, y1 - y0
            if h <= 4 or w <= 8 or h > 0.30 * H or w * h > 0.20 * W * H:
                continue                                   # specks or real figures/photos
            num = None
            for j, (ny0, ny1, n) in enumerate(nums):       # number printed beside or just below
                if j not in used and ny0 >= y0 - 6 and ny0 <= y1 + 30:
                    num = n
                    used.add(j)
                    break
            if num is None and w < 45 and h < 20:
                continue        # a tiny symbol inside a sentence: too small to read reliably
            above = [t for (ly1, lx0, t) in sorted(lines) if ly1 <= y0 + 3]
            before = " ".join(" ".join(above[-2:]).split())[-60:] if above else ""
            out.append({"page": label, "pno": pno, "k": k, "bbox": [x0, y0, x1, y1], "num": num,
                        "before": before})
    return out


FIG_CAPTION_RE = re.compile(r"^\s*(?:FIGURE|Figure|FIG\.|Fig\.)\s*(\d{1,2}[.\-]\d{1,3}[a-z]?)\b")


def _figure_candidates(path: Path) -> List[dict]:
    """Figures in a PDF, found by their captions ("FIGURE 6.23 ..."): the region between the body text
    above the caption and the caption itself (or below it, for captions printed above the figure)."""
    import fitz
    doc = fitz.open(str(path))
    out = []
    for pno, page in enumerate(doc):
        W, H = page.rect.width, page.rect.height
        blocks = page.get_text("dict")["blocks"]
        texts = []
        for b in blocks:
            if b["type"] != 0:
                continue
            t = " ".join("".join(sp["text"] for sp in ln["spans"]) for ln in b["lines"]).strip()
            if t:
                texts.append((b["bbox"], " ".join(t.split())))
        art = [fitz.Rect(b["bbox"]) for b in blocks if b["type"] == 1
               and (b["bbox"][3] - b["bbox"][1]) >= 30 and (b["bbox"][2] - b["bbox"][0]) >= 60]
        art += [fitz.Rect(d["rect"]) for d in page.get_drawings()
                if d["rect"].width > 20 or d["rect"].height > 20]

        def body(bb):          # a paragraph of running text (not an axis label or a caption)
            return (bb[2] - bb[0]) > 0.55 * W and len(t_of(bb)) > 120

        def t_of(bb):
            return next((t for b2, t in texts if b2 == bb), "")

        for bbox, text in texts:
            m = FIG_CAPTION_RE.match(text)
            if not m:
                continue
            cy0, cy1 = bbox[1], bbox[3]
            above = [b for b, _ in texts if b[3] <= cy0 + 1 and body(b)]
            top = max([b[3] for b in above], default=0) + 2
            region = fitz.Rect(24, top, W - 24, cy0 - 2)
            has_art = [a for a in art if a.intersects(region)]
            if not has_art or region.height < 40:          # caption printed ABOVE its figure
                below = [b for b, _ in texts if b[1] >= cy1 - 1 and body(b)]
                bottom = min([b[1] for b in below], default=H) - 2
                region = fitz.Rect(24, cy1 + 2, W - 24, bottom)
                has_art = [a for a in art if a.intersects(region)]
            if not has_art or region.height < 40:
                continue
            tight = fitz.Rect(has_art[0])
            for a in has_art[1:]:
                tight |= a
            for b, _ in texts:                              # keep axis labels and legends next to the art
                r = fitz.Rect(b)
                if r.intersects(region) and not body(b) and not FIG_CAPTION_RE.match(t_of(b)):
                    tight |= r
            tight = (tight & region) + (-6, -6, 6, 6)
            out.append({"page": page.get_label() or str(pno + 1), "pno": pno, "num": m.group(1),
                        "caption": text[:400], "bbox": [round(v, 1) for v in tight],
                        "upper": text.lstrip().startswith(("FIGURE", "FIG."))})
    # Books that print captions in capitals ("FIGURE 1.9 ...") refer to figures in the running text as
    # "Figure 1.9 shows ...": keep only the capitalised ones there.
    if sum(1 for f in out if f["upper"]) >= 0.5 * max(1, len(out)):
        out = [f for f in out if f["upper"]]
    seen, unique = set(), []
    for f in out:
        if (f["num"], f["page"]) not in seen:
            seen.add((f["num"], f["page"]))
            unique.append(f)
    return unique


FIG_PROMPT = """This image is Figure {num} from the book "{title}".
Its caption reads: "{caption}"

Describe the figure for a student who cannot see it, so they can answer questions about it.
- First say what kind of figure it is (graph, block diagram, flow chart, photo, radar image, table...).
- Graph: name the x and y axes with their labels, units and ranges; describe every curve or data series
  with its label and how it behaves (rises, falls, peaks, crosses), and give the key values you can read
  (start and end values, peaks, crossings, values at marked points). Mention legends and annotations.
- Diagram: name every block and describe how they connect, following the arrows in order.
- Several panels (a), (b), ...: describe each one.
Only describe what is visible; say "about" for values read off a curve. Do not explain theory that is not
shown. Write 80 to 250 words of plain text, no headings."""


def describe_figure(png: bytes, num: str, caption: str, title: str, model: str = "") -> Optional[str]:
    import base64
    payload = {"model": model or FIG_MODEL, "stream": False, "keep_alive": "10m",
               "messages": [{"role": "user", "content": FIG_PROMPT.format(num=num, title=title, caption=caption),
                             "images": [base64.b64encode(png).decode()]}],
               "options": {"temperature": 0.2, "top_p": 0.8, "top_k": 20, "num_predict": 700,
                           "repeat_penalty": 1.05, "num_ctx": 8192}}
    if _THINK_SUPPORTED:
        payload["think"] = False
    try:
        with _request("/api/chat", payload, timeout=300) as r:
            out = _THINK_RE.sub("", json.load(r)["message"]["content"]).strip()
    except (socket.timeout, TimeoutError):
        return None
    return out or None


def figure_model() -> Optional[str]:
    """The vision model for figures, if installed. No fallback to the small equation model: it misreads
    graphs, so figure reading waits until this one is present (it then runs on the next start)."""
    return FIG_MODEL if have_model(FIG_MODEL) else None


def _read_figures(path: Path, bdir: Path, title: str, model: str, report: Reporter = None) -> int:
    """Describes every captioned figure in the PDF with the vision model (resumable)."""
    import fitz
    store = _read_json(bdir / "figures.json", {}) or {}
    if store.get("model") != model:
        store = {"model": model, "next": 0, "items": []}
    cands = _figure_candidates(path)
    (bdir / "figures").mkdir(exist_ok=True)
    if store["next"] < len(cands):
        print(f"  {dim(f'Reading {len(cands)} figures (resumable)...')}")
        doc = fitz.open(str(path))
        prog = Progress("figures ", report, "Reading figures")
        prog(store["next"], len(cands))
        for idx in range(store["next"], len(cands)):
            f = cands[idx]
            page = doc[f["pno"]]
            rect = fitz.Rect(f["bbox"])
            zoom = min(200, max(110, int(1100 / max(rect.width, rect.height) * 72)))   # ~1100 px long side
            png = page.get_pixmap(clip=rect, dpi=zoom).tobytes("png")
            desc = describe_figure(png, f["num"], f["caption"], title, model)
            if desc:
                name = f"fig_{f['num'].replace('.', '_')}_p{f['page']}.png"
                page.get_pixmap(clip=rect, dpi=110).save(str(bdir / "figures" / name))
                store["items"].append({"page": f["page"], "num": f["num"], "caption": f["caption"],
                                       "desc": desc, "image": name})
            store["next"] = idx + 1
            _write_json(bdir / "figures.json", store)
            prog(idx + 1, len(cands))
    items = store["items"]
    if items:
        vec = embed([_doc_prefix() + figure_text(f) for f in items])
        np.save(bdir / "figures_vectors.npy", vec)
    return len(items)


def figure_text(f: dict) -> str:
    return f"Figure {f['num']} (p. {f['page']}). Caption: {f['caption']}\nWhat the figure shows: {f['desc']}"


def _clean_latex(s: str) -> str:
    s = s.strip()
    s = re.sub(r"^```(?:latex|tex)?\s*|\s*```$", "", s).strip()
    for a, b in (("$$", "$$"), ("\\[", "\\]"), ("$", "$")):
        if s.startswith(a) and s.endswith(b) and len(s) > len(a) + len(b):
            s = s[len(a):-len(b)].strip()
    return s


def read_equation_image(png: bytes) -> Optional[str]:
    import base64
    payload = {"model": EQ_MODEL, "stream": False, "keep_alive": "10m",
               "messages": [{"role": "user", "content": EQ_PROMPT,
                             "images": [base64.b64encode(png).decode()]}],
               "options": {"temperature": 0.1, "top_p": 0.8, "top_k": 20, "num_predict": 600,
                           "repeat_penalty": 1.05, "num_ctx": 4096}}
    if _THINK_SUPPORTED:
        payload["think"] = False
    try:
        with _request("/api/chat", payload, timeout=300) as r:
            out = _THINK_RE.sub("", json.load(r)["message"]["content"])
    except (socket.timeout, TimeoutError):
        return None
    out = _clean_latex(out)
    if not out or "NOT_MATH" in out or len(out) > 1500:
        return None
    return out


def _read_equations(path: Path, bdir: Path, report: Reporter = None) -> int:
    """Reads every equation image in the PDF into LaTeX (resumable). Returns the number found."""
    import fitz
    store = _read_json(bdir / "equations.json", {}) or {}
    if store.get("model") != EQ_MODEL:
        store = {"model": EQ_MODEL, "next": 0, "items": []}
    cands = _equation_candidates(path)
    if store["next"] < len(cands):
        print(f"  {dim(f'Reading {len(cands)} equation images into LaTeX (resumable)...')}")
        doc = fitz.open(str(path))
        prog = Progress("equation", report, "Reading equations")
        prog(store["next"], len(cands))
        last_save = time.time()
        for idx in range(store["next"], len(cands)):
            c = cands[idx]
            page = doc[c["pno"]]
            rect = fitz.Rect(c["bbox"]) + (-3, -3, 3, 3)
            png = page.get_pixmap(clip=rect, dpi=300).tobytes("png")
            latex = read_equation_image(png)
            if latex:
                store["items"].append({"page": c["page"], "num": c["num"], "latex": latex,
                                       "y": round(c["bbox"][1], 1), "before": c.get("before", "")})
            store["next"] = idx + 1
            if time.time() - last_save > 5 or idx + 1 == len(cands):
                _write_json(bdir / "equations.json", store)
                last_save = time.time()
            prog(idx + 1, len(cands))
    _write_json(bdir / "equations.json", store)
    return len(store["items"])


def load_equations(bdir: Path) -> Dict[str, List[dict]]:
    """page label -> equations on that page (in order)."""
    by_page: Dict[str, List[dict]] = defaultdict(list)
    for e in (_read_json(bdir / "equations.json", {}) or {}).get("items", []):
        by_page[e["page"]].append(e)
    return by_page


_REF_BEFORE = re.compile(r"(Equations?|Eqs?\.|and|or|to|in|of|from|see|using)\s*$", re.I)


def insert_equations(text: str, loc: str, eqs_by_page: Dict[str, List[dict]]) -> str:
    """Put the LaTeX of the equations on this passage's pages back where the book shows them."""
    span = _loc_pages(loc)
    if not span or not eqs_by_page:
        return text
    pages = [str(n) for n in range(span[0], span[1] + 1)]
    extra = []
    for pg in pages:
        for e in eqs_by_page.get(pg, []):
            block = f"\n$$ {e['latex']} $$" + (f"  ({e['num']})" if e["num"] else "") + "\n"
            done = False
            if e["num"]:
                token = f"({e['num']})"
                start = 0
                while True:
                    i = text.find(token, start)
                    if i < 0:
                        break
                    if not _REF_BEFORE.search(text[max(0, i - 14):i]):
                        text = text[:i] + block + text[i + len(token):]
                        done = True
                        break
                    start = i + len(token)
            if not done and not e["num"] and e.get("before"):
                anchor = " ".join(e["before"].split())[-30:]
                flat = " ".join(text.split())
                if len(anchor) >= 12 and anchor in flat and flat != text:
                    text = flat                                  # chunks are single-spaced already
                i = text.find(anchor) if len(anchor) >= 12 else -1
                if i >= 0:
                    j = i + len(anchor)
                    text = text[:j] + block + text[j:]
                    done = True
            if not done and not e["num"]:
                extra.append(f"$$ {e['latex']} $$")
    if extra:
        text += "\n(Other equations shown on " + loc + ":)\n" + "\n".join(extra)
    return text


# --------------------------------------------------------------------------- concept map

CONCEPT_PROMPT = """Below is a section of the book "{title}" ({loc}). Page numbers are marked like [pp. 12-13].

List the technical concepts this section defines or explains: terms, quantities, parameters, methods,
algorithms, components, effects. For each concept give:
- name: as the book writes it
- also_called: abbreviations or other names used in the text (e.g. "CA CFAR")
- definition: one or two sentences in the book's own terms, using only this text
- equations: numbers of the equations that define or use it, e.g. "6.148" (only numbers shown in the text)
- related: other concepts it is connected to in this text, each as "concept: how they relate" in a few words
- page: the page where it is explained
List at most 15 concepts, the most important first. Skip everyday words and concepts only mentioned in passing.

SECTION:
{text}"""

CONCEPT_SCHEMA = {"type": "object", "required": ["concepts"], "properties": {"concepts": {"type": "array", "items": {
    "type": "object", "required": ["name", "definition"], "properties": {
        "name": {"type": "string"}, "also_called": {"type": "array", "items": {"type": "string"}},
        "definition": {"type": "string"}, "equations": {"type": "array", "items": {"type": "string"}},
        "related": {"type": "array", "items": {"type": "string"}}, "page": {"type": "string"}}}}}}


def _norm_concept(name: str) -> str:
    words = re.findall(r"[a-z0-9]+", name.lower().replace("-", " "))
    return " ".join(w[:-1] if len(w) > 4 and w.endswith("s") and not w.endswith("ss") else w for w in words)


def _extract_concepts(text: str, loc: str, title: str) -> List[dict]:
    payload = {"model": CHAT_MODEL, "stream": False, "keep_alive": "30m", "format": CONCEPT_SCHEMA,
               "messages": [{"role": "user", "content": CONCEPT_PROMPT.format(title=title, loc=loc, text=text)}],
               "options": {"num_ctx": NUM_CTX, "temperature": 0.3, "top_p": 0.8, "top_k": 20,
                           "num_predict": 2500, "repeat_penalty": 1.05}}
    if _THINK_SUPPORTED:
        payload["think"] = False
    try:
        with _request("/api/chat", payload, timeout=600) as r:
            out = json.loads(json.load(r)["message"]["content"])
        return [c for c in out.get("concepts", []) if c.get("name") and c.get("definition")][:15]
    except (ValueError, KeyError, socket.timeout, TimeoutError):
        return []


def _merge_concepts(raw: List[dict]) -> List[dict]:
    """One entry per concept across the whole book: names and abbreviations that match are merged."""
    key_of: Dict[str, str] = {}
    merged: Dict[str, dict] = {}
    for c in raw:
        m = re.match(r"^(.*?)\s*\(([^()]{1,25})\)\s*$", c["name"])
        if m and m.group(1).strip():
            c = dict(c, name=m.group(1).strip(), also_called=list(c.get("also_called") or []) + [m.group(2).strip()])
        keys = [_norm_concept(c["name"])] + [_norm_concept(a) for a in c.get("also_called") or [] if len(a) >= 2]
        keys = [k for k in keys if k]
        if not keys:
            continue
        home = next((key_of[k] for k in keys if k in key_of), keys[0])
        e = merged.setdefault(home, {"name": c["name"].strip(), "names": Counter(), "aliases": set(),
                                     "definitions": [], "equations": [], "related": {}, "pages": set()})
        e["names"][c["name"].strip()] += 1
        for k in keys:
            key_of.setdefault(k, home)
        e["aliases"].update(a.strip() for a in c.get("also_called") or [] if a.strip())
        pg = str(c.get("page") or c.get("_loc", "")).replace("pp.", "").replace("p.", "").strip()
        m = re.match(r"\d+", pg)
        page = m.group(0) if m else None
        if page:
            e["pages"].add(int(page))
        if len(e["definitions"]) < 3 and c["definition"].strip():
            e["definitions"].append({"text": c["definition"].strip(), "page": page or c.get("_loc", "")})
        for q in c.get("equations") or []:
            q = q.strip("() ").replace("Eq.", "").strip()
            if re.fullmatch(r"\d{1,2}\.\d{1,3}[a-z]?", q) and q not in e["equations"]:
                e["equations"].append(q)
        for r in c.get("related") or []:
            name, _, how = r.partition(":")
            if name.strip() and len(e["related"]) < 10:
                e["related"].setdefault(name.strip(), how.strip())
    out = []
    for e in merged.values():
        e["name"] = e["names"].most_common(1)[0][0]
        out.append({"name": e["name"], "aliases": sorted(a for a in e["aliases"] if a != e["name"])[:6],
                    "definitions": e["definitions"], "equations": e["equations"][:8],
                    "related": e["related"], "pages": sorted(e["pages"])[:20],
                    "mentions": sum(e["names"].values())})
    out.sort(key=lambda e: -e["mentions"])
    return out


def concept_text(c: dict) -> str:
    also = f" (also: {', '.join(c['aliases'])})" if c["aliases"] else ""
    return f"{c['name']}{also}: " + " ".join(d["text"] for d in c["definitions"][:2])


def _map_concepts(chunks: List[dict], bdir: Path, title: str, report: Reporter = None) -> int:
    """Builds the book's concept map from its sections (resumable)."""
    sections = [chunks[i:i + SECTION_CHUNKS] for i in range(0, len(chunks), SECTION_CHUNKS)]
    store = _read_json(bdir / "concepts_raw.json", {}) or {}
    if store.get("model") != CHAT_MODEL:
        store = {"model": CHAT_MODEL, "next": 0, "items": []}
    eqs = load_equations(bdir)
    if store["next"] < len(sections):
        print(f"  {dim('Mapping the concepts in the book (resumable)...')}")
        prog = Progress("concepts", report, "Mapping concepts")
        prog(store["next"], len(sections))
        for si in range(store["next"], len(sections)):
            sec = sections[si]
            loc = _merge_loc(sec[0]["loc"].split(" - ")[0], sec[-1]["loc"].split(" - ")[-1])
            text = "\n\n".join(f"[{c['loc']}] {insert_equations(c['text'], c['loc'], eqs)}" for c in sec)
            for c in _extract_concepts(text, loc, title):
                c["_loc"] = loc
                store["items"].append(c)
            store["next"] = si + 1
            _write_json(bdir / "concepts_raw.json", store)
            prog(si + 1, len(sections))
    concepts = _merge_concepts(store["items"])
    _write_json(bdir / "concepts.json", concepts)
    if concepts:
        np.save(bdir / "concepts_vectors.npy", embed([_doc_prefix() + concept_text(c) for c in concepts]))
    return len(concepts)


def learn(path, name: Optional[str] = None, quick: bool = False, force: bool = False,
          report: Reporter = None) -> str:
    path = Path(path).expanduser().resolve()
    if not path.is_file():
        raise BookLLMError(f"File not found: {path}")
    if path.suffix.lower() not in SUPPORTED:
        raise BookLLMError(f"Unsupported file type '{path.suffix}'. Supported: {', '.join(sorted(SUPPORTED))}")
    ensure_models(need_chat=not quick)

    digest = file_sha256(path)
    book_id = slugify(name or path.stem)
    bdir = LIBRARY_DIR / book_id
    meta = _read_json(bdir / "meta.json", {}) or {}

    if meta and (force or meta.get("sha256") != digest):
        shutil.rmtree(bdir)
        meta = {}
    needs_eq = (path.suffix.lower() == ".pdf" and (
        (meta.get("equations") != "done" and have_model(EQ_MODEL))
        or (meta.get("figures") != "done" and figure_model() is not None))) or (
        not quick and meta.get("status") == "ready" and meta.get("concepts") != "done")
    if meta.get("status") == "ready" and (quick or meta.get("studied")) and not needs_eq:
        print(f"{green('*')} '{meta['title']}' is already learned.")
        return book_id

    bdir.mkdir(parents=True, exist_ok=True)
    print(f"\n{bold('Learning')} {path.name}  ->  {cyan(book_id)}")

    if meta.get("status") in ("indexed", "ready") and (bdir / "vectors.npy").exists():
        chunks = _read_json(bdir / "chunks.json")
        title = meta["title"]
        _say(f"  {dim('Reusing existing index.')}", report)
    else:
        _say(f"  {dim('Reading the book...')}", report)
        segments, title = load_book(path)
        title = title or name or path.stem.replace("_", " ").strip()
        words = sum(len(t.split()) for _, t in segments)
        if words < 50:
            raise BookLLMError(
                "Almost no text could be extracted. If this is a scanned PDF, install OCR and try again:\n"
                "  copy eng.traineddata into runtime/tessdata/ (or install tesseract-ocr)")
        warning = " ".join(LOAD_WARNINGS) or None
        if warning:
            _say(f"  {yellow('Warning: ' + warning)}", report)
        chunks = make_chunks(segments)
        print(f"  {words:,} words  ->  {len(chunks):,} passages")
        _write_json(bdir / "chunks.json", chunks)
        vec = embed([_doc_prefix() + c["text"] for c in chunks],
                    progress=Progress("indexing", report, "Indexing passages"))
        np.save(bdir / "vectors.npy", vec)
        meta = {"id": book_id, "title": title, "source": str(path), "file": path.name,
                "sha256": digest, "words": words, "passages": len(chunks),
                "embed_model": EMBED_MODEL, "learned_at": time.strftime("%Y-%m-%d %H:%M"),
                "status": "indexed", "studied": False, "want_study": not quick,
                "warning": warning}
        _write_json(bdir / "meta.json", meta)

    if path.suffix.lower() == ".pdf" and meta.get("equations") != "done":
        if have_model(EQ_MODEL):
            n = _read_equations(path, bdir, report)
            meta["equations"] = "done"
            meta["equation_count"] = n
            _write_json(bdir / "meta.json", meta)
            _say(f"  {dim(f'{n} equations read.')}", report)
        else:
            _say(f"  {yellow(f'Equation model {EQ_MODEL} not found: equations shown as images in the PDF are skipped.')}", report)
    if path.suffix.lower() == ".pdf" and meta.get("figures") != "done":
        fm = figure_model()
        if fm:
            n = _read_figures(path, bdir, title, fm, report)
            meta["figures"] = "done"
            meta["figure_count"] = n
            meta["figure_model"] = fm
            _write_json(bdir / "meta.json", meta)
            _say(f"  {dim(f'{n} figures described.')}", report)
    if not quick and meta.get("concepts") != "done":
        n = _map_concepts(chunks, bdir, title, report)
        meta["concepts"] = "done"
        meta["concept_count"] = n
        _write_json(bdir / "meta.json", meta)
        _say(f"  {dim(f'{n} concepts mapped.')}", report)
    if not quick:
        _study(title, chunks, bdir, report)
        meta["studied"] = True
        meta["chat_model"] = CHAT_MODEL
    meta["status"] = "ready"
    _write_json(bdir / "meta.json", meta)
    print(f"{green('*')} Learned '{title}'. You can now ask questions about it.\n")
    return book_id


def pending_inbox_files(quick: bool = False) -> List[Path]:
    """Book files in the inbox folder that are new, changed, or not fully learned yet."""
    INBOX_DIR.mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in INBOX_DIR.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED)
    known = {}
    if files and LIBRARY_DIR.exists():
        for d in LIBRARY_DIR.iterdir():
            m = _read_json(d / "meta.json")
            if m:
                known[m.get("sha256")] = m
    out = []
    eq_ok = bool(files) and have_model(EQ_MODEL)
    fig_ok = bool(files) and figure_model() is not None
    for f in files:
        m = known.get(file_sha256(f))
        if not (m and m.get("status") == "ready" and (quick or m.get("studied"))):
            out.append(f)
        elif m.get("want_study", True) and m.get("concepts") != "done":     # resume an unfinished concept map
            out.append(f)
        elif f.suffix.lower() == ".pdf" and ((eq_ok and m.get("equations") != "done")
                                             or (fig_ok and m.get("figures") != "done")):
            out.append(f)
    return out


def sync_inbox(quick: bool = False) -> None:
    """Learn any new or changed book files placed in the inbox folder."""
    for f in pending_inbox_files(quick):
        try:
            learn(f, quick=quick)
        except BookLLMError as e:
            print(red(f"Could not learn {f.name}: {e}"))


# --------------------------------------------------------------------------- retrieval + answering

PAGE_REF_RE = re.compile(
    r"\b(?:pages?|pgs?\.?|pp?\.)\s*(\d{1,5})(?:\s*(?:-|\u2013|to|and|through|till|until)\s*(?:pages?\s*|p\.\s*)?(\d{1,5}))?",
    re.I)


GENERIC_WORDS = set(tokenize(
    "say says said explain explanation topic topics summarize summarise summary describe description tell "
    "discuss mean meaning written write given give talk talking content contents question questions answer "
    "answers please book there here detail details briefly simple simply words word thing things"))


def requested_pages(text: str) -> List[Tuple[int, int]]:
    """'page 728', 'p. 12', 'pages 40-42', 'pp. 3 to 5' -> [(728, 728), ...]"""
    out = []
    for m in PAGE_REF_RE.finditer(text):
        a = int(m.group(1))
        b = int(m.group(2) or a)
        if b < a:
            a, b = b, a
        out.append((a, min(b, a + 8)))
    return out


def _loc_pages(loc: str) -> Optional[Tuple[int, int]]:
    m = re.fullmatch(r"pp?\. (\d+)(?:-(\d+))?", loc)
    if not m:
        return None
    return int(m.group(1)), int(m.group(2) or m.group(1))


FIG_REF_RE = re.compile(r"\b(?:FIGURES?|Figures?|FIGS?\.|Figs?\.)\s*(\d{1,2}[.\-]\d{1,3}[a-z]?)\b")


class Library:
    def __init__(self, book_ids: List[str]):
        self.items: List[dict] = []
        self.meta: Dict[str, dict] = {}
        self.overview: Dict[str, str] = {}
        self.equations: Dict[str, Dict[str, List[dict]]] = {}
        self.figures: List[dict] = []
        fig_vecs = []
        self.concepts: List[dict] = []
        con_vecs = []
        self.eq_by_num: Dict[str, Dict[str, str]] = {}
        self._qv = None
        vecs = []
        for bid in book_ids:
            bdir = LIBRARY_DIR / bid
            meta = _read_json(bdir / "meta.json")
            if meta.get("embed_model") != EMBED_MODEL:
                print(yellow(f"Warning: '{bid}' was indexed with {meta.get('embed_model')}; "
                             f"re-learn it with --force to use {EMBED_MODEL}."))
            self.meta[bid] = meta
            chunks = _read_json(bdir / "chunks.json", [])
            self.items += [{"book": bid, "kind": "text", **c} for c in chunks]
            vecs.append(np.load(bdir / "vectors.npy"))
            nv = bdir / "notes_vectors.npy"
            notes = _read_json(bdir / "notes.json", []) or []
            if notes and nv.exists() and len(np.load(nv)) == len(notes):
                self.items += [{"book": bid, "kind": "notes", **n} for n in notes]
                vecs.append(np.load(nv))
            self.equations[bid] = load_equations(bdir)
            self.eq_by_num[bid] = {e["num"]: e["latex"] for es in self.equations[bid].values()
                                   for e in es if e.get("num")}
            cons = _read_json(bdir / "concepts.json", []) or []
            cv = bdir / "concepts_vectors.npy"
            if cons and cv.exists() and len(np.load(cv)) == len(cons):
                self.concepts += [dict(c, book=bid) for c in cons]
                con_vecs.append(np.load(cv))
            figs = (_read_json(bdir / "figures.json", {}) or {}).get("items", [])
            fv = bdir / "figures_vectors.npy"
            if figs and fv.exists() and len(np.load(fv)) == len(figs):
                for k, f in enumerate(figs):
                    self.figures.append({"book": bid, "kind": "figure", "i": k, "num": f["num"],
                                         "loc": f"p. {f['page']}", "text": figure_text(f),
                                         "image_path": str(bdir / "figures" / f["image"])})
                fig_vecs.append(np.load(fv))
            ov = bdir / "overview.txt"
            if ov.exists():
                self.overview[bid] = ov.read_text(encoding="utf-8").strip()
        self.vecs = np.vstack(vecs)
        self.fig_vecs = np.vstack(fig_vecs) if fig_vecs else None
        self.con_vecs = np.vstack(con_vecs) if con_vecs else None
        self._con_names = []                     # (normalised name, concept) longest first, for matching
        for c in self.concepts:
            for n in [c["name"]] + c.get("aliases", []):
                k = _norm_concept(n)
                if len(k) >= 3:
                    self._con_names.append((k, c))
        self._con_names.sort(key=lambda kc: -len(kc[0]))
        self.bm25 = BM25([tokenize(it["text"]) for it in self.items])
        self.multi = len(book_ids) > 1

    def pinned_for_pages(self, ranges: List[Tuple[int, int]]) -> List[dict]:
        """Passages whose page span overlaps the pages the user asked about."""
        out = []
        for it in self.items:
            if it["kind"] != "text":
                continue
            span = _loc_pages(it["loc"])
            if span and any(span[0] <= b and span[1] >= a for a, b in ranges):
                out.append(it)
        return out[:14]

    def search(self, query: str) -> Tuple[List[dict], List[dict]]:
        # Questions like "explain page 728" name a page: always include that page's own text,
        # because semantic search can't match a page number.
        self._qv = None
        ranges = requested_pages(query)
        pinned = self.pinned_for_pages(ranges) if ranges else []
        # "explain Figure 6.23": the text on the figure's page and the passages that discuss it
        named = {m.group(1).replace("-", ".") for m in FIG_REF_RE.finditer(query)}
        if named:
            fig_pages = [_loc_pages(f["loc"]) for f in self.figures if f["num"] in named]
            fig_pages = [pg for pg in fig_pages if pg]
            have = {(x["book"], x["i"]) for x in pinned}
            about = [it for it in self.items if it["kind"] == "text" and (it["book"], it["i"]) not in have and (
                any(fm.group(1).replace("-", ".") in named for fm in FIG_REF_RE.finditer(it["text"]))
                or any(_loc_pages(it["loc"]) and _loc_pages(it["loc"])[0] <= pg[0] <= _loc_pages(it["loc"])[1]
                       for pg in fig_pages))]
            pinned = pinned + about[:6]
            query = FIG_REF_RE.sub(" ", query)
        if pinned:
            query = PAGE_REF_RE.sub(" ", query)
            if not [w for w in tokenize(query) if w not in GENERIC_WORDS]:
                # nothing to search for besides the page itself: add the surrounding text for context
                have = {(p["book"], p["i"]) for p in pinned}
                by_pos = {(it["book"], it["i"]): it for it in self.items if it["kind"] == "text"}
                extra = []
                for p in pinned:
                    for k in (p["i"] - 1, p["i"] + 1):
                        nb = by_pos.get((p["book"], k))
                        if nb and (nb["book"], nb["i"]) not in have:
                            have.add((nb["book"], nb["i"]))
                            extra.append(nb)
                pinned_ids = {(p["book"], p["i"]) for p in pinned}
                notes = [it for it in self.items if it["kind"] == "notes"
                         and any((it["book"], c) in pinned_ids for c in it.get("chunks", []))][:TOP_NOTES]
                key = lambda it: (it["book"], it["i"])
                return sorted(pinned + extra[:4], key=key), sorted(notes, key=key)
        passages, notes = self._ranked(query, max(3, TOP_PASSAGES - len(pinned)), exclude=pinned)
        if pinned:
            pinned_ids = {(p["book"], p["i"]) for p in pinned}
            page_notes = [it for it in self.items if it["kind"] == "notes"
                          and any((it["book"], c) in pinned_ids for c in it.get("chunks", []))]
            notes = page_notes[:TOP_NOTES] + [n for n in notes if n not in page_notes]
            notes = notes[:TOP_NOTES]
            passages = pinned + passages
        key = lambda it: (it["book"], it["i"])          # present in reading order
        return sorted(passages, key=key), sorted(notes, key=key)

    def _ranked(self, query: str, n_passages: int, exclude: List[dict]) -> Tuple[List[dict], List[dict]]:
        skip = {(e["book"], e["i"], e["kind"]) for e in exclude}
        qv = embed([_query_prefix() + query])[0]
        self._qv = qv
        dense = self.vecs @ qv
        sparse = self.bm25.scores(tokenize(query))
        fused = np.zeros(len(self.items), dtype=np.float32)
        for r, i in enumerate(np.argsort(-dense)[:150]):
            fused[i] += 1.0 / (60 + r)
        for r, i in enumerate(np.argsort(-sparse)[:150]):
            if sparse[i] <= 0:
                break
            fused[i] += 1.0 / (60 + r)
        order = np.argsort(-fused)
        passages, notes = [], []
        for i in order:
            it = self.items[i]
            if (it["book"], it["i"], it["kind"]) in skip:
                continue
            if it["kind"] == "text" and len(passages) < n_passages:
                passages.append(it)
            elif it["kind"] == "notes" and len(notes) < TOP_NOTES:
                notes.append(it)
            if len(passages) >= n_passages and len(notes) >= TOP_NOTES:
                break
        return passages, notes

    def find_concepts(self, query: str, limit: int = 4) -> List[dict]:
        """Concepts the question is about: named in it (or by abbreviation), else the closest by meaning."""
        if not self.concepts:
            return []
        q = f" {_norm_concept(query)} "
        found: List[dict] = []
        for k, c in self._con_names:
            if f" {k} " in q and c not in found:
                found.append(c)
                q = q.replace(f" {k} ", " ")            # "cell averaging cfar" shouldn't also match "cfar"
            if len(found) >= limit:
                break
        if len(found) < 2 and self._qv is not None and self.con_vecs is not None:
            sims = self.con_vecs @ self._qv
            for i in np.argsort(-sims)[:2]:
                if sims[i] >= 0.70 and self.concepts[i] not in found:
                    found.append(self.concepts[i])
        return found[:limit]

    def concept_card(self, c: dict) -> str:
        """A concept with its definition(s), equations and connections, as material for the model."""
        lines = [f"CONCEPT: {c['name']}" + (f" (also called: {', '.join(c['aliases'])})" if c.get("aliases") else "")]
        for d in c["definitions"][:2]:
            pg = d["page"]
            tag = f"[p. {pg}]" if str(pg).isdigit() else f"[{pg}]"
            lines.append(f"- Definition {tag}: {d['text']}")
        for num in c.get("equations", [])[:4]:
            latex = self.eq_by_num.get(c["book"], {}).get(num)
            if latex:
                lines.append(f"- Equation ({num}): $$ {latex} $$")
        if c.get("related"):
            rel = []
            for name, how in list(c["related"].items())[:6]:
                other = next((x for k, x in self._con_names if k == _norm_concept(name)), None)
                meaning = how or (other["definitions"][0]["text"][:140] if other and other["definitions"] else "")
                rel.append(f"{name}" + (f" ({meaning})" if meaning else ""))
            lines.append("- Related concepts: " + "; ".join(rel))
        if c.get("pages"):
            lines.append("- Discussed on pages: " + ", ".join(str(x) for x in c["pages"][:12]))
        return "\n".join(lines)

    def definition_passages(self, concepts: List[dict], have: List[dict], limit: int = 2) -> List[dict]:
        """The passage where each concept is first explained, if it isn't in the material already."""
        got = {(h["book"], h["i"]) for h in have if h["kind"] == "text"}
        out = []
        for c in concepts:
            pages = [int(d["page"]) for d in c["definitions"] if str(d["page"]).isdigit()]
            if not pages:
                continue
            names = [c["name"].lower()] + [a.lower() for a in c.get("aliases", [])]
            for it in self.items:
                span = _loc_pages(it["loc"]) if it["kind"] == "text" else None
                if span and it["book"] == c["book"] and span[0] <= pages[0] <= span[1] \
                        and any(n in it["text"].lower() for n in names) and (it["book"], it["i"]) not in got:
                    out.append(it)
                    got.add((it["book"], it["i"]))
                    break
            if len(out) >= limit:
                break
        return out

    def find_figures(self, query: str, passages: List[dict]) -> List[dict]:
        """Figures to show the model: ones the question names, ones the passages refer to, and the
        best match by meaning."""
        if not self.figures:
            return []
        named = {m.group(1).replace("-", ".") for m in FIG_REF_RE.finditer(query)}
        out = [f for f in self.figures if f["num"] in named]
        if named:
            return out[:4]
        mentioned: Dict[str, int] = defaultdict(int)
        for p in passages:
            for m in FIG_REF_RE.finditer(p["text"]):
                mentioned[m.group(1).replace("-", ".")] += 1
        books = {p["book"] for p in passages}
        cands = [f for f in self.figures if f["book"] in books and f["num"] in mentioned]
        cands.sort(key=lambda f: -mentioned[f["num"]])
        out = cands[:TOP_FIGURES]
        if len(out) < TOP_FIGURES and self._qv is not None and self.fig_vecs is not None:
            sims = self.fig_vecs @ self._qv
            best = int(np.argmax(sims))
            if sims[best] >= 0.62 and self.figures[best] not in out:
                out.append(self.figures[best])
        pages = requested_pages(query)
        if pages:
            out += [f for f in self.figures if f not in out and _loc_pages(f["loc"])
                    and any(a <= _loc_pages(f["loc"])[0] <= b for a, b in pages)]
        return out[:TOP_FIGURES + 1]

    def tag(self, it: dict) -> str:
        if it["kind"] == "figure":
            loc = f"Fig. {it['num']}, {it['loc']}"
            return f"[{self.meta[it['book']]['title']}, {loc}]" if self.multi else f"[{loc}]"
        loc = it["loc"] if it["kind"] == "text" else f"notes, {it['loc']}"
        return f"[{self.meta[it['book']]['title']}, {loc}]" if self.multi else f"[{loc}]"


SYSTEM_PROMPT = """You are Book LLM, an expert reading assistant running offline. You answer questions
about the book(s) the user gave you, using ONLY the BOOK MATERIAL supplied with each question
(an overview, study notes, and verbatim excerpts).

Rules:
- Base every statement on the BOOK MATERIAL. Do not add outside knowledge about the book, its author or its topic.
- Prefer the verbatim excerpts for exact facts and quotes; use the notes and overview for the big picture.
- Cite where facts come from by copying, character for character, the bracketed tag printed above the
  excerpt or note you used. Never make up a page or chapter number, and never cite a tag that does not
  appear in the material.
- If the material only partly answers the question, answer that part and say what is not covered.
- Equations from the book appear in the excerpts as LaTeX between $$ and $$, followed by their number.
  When you give an equation, copy that LaTeX exactly, inside $$ ... $$, with its number, e.g.
  $$ f[k] = A\\delta[k-k_0] + w[k] $$ (8.97). Never invent, simplify or change an equation; if the
  equation the user wants is not in the material, say so.
- The CONCEPT MAP gives each concept's definition, equations and related concepts from across the
  whole book: use it to explain what a concept means and how it connects to others, citing its pages.
- FIGURES are described in words by a vision model that looked at the figure image. Use them to explain
  what a figure shows, cite them by their tag (e.g. [Fig. 6.23, p. 512]), and say "about" for values
  read off a graph. The book's own text is more reliable than a figure description when they differ.
- If the question names a page, the excerpts tagged with that page number ARE that page: explain or
  answer from them (a tag like [pp. 727-728] covers text running across both pages).
- If the answer is not in the material, say "I couldn't find that in the book." and do not guess.
- Answer clearly and directly. Match the length to the question."""

CONDENSE_PROMPT = """Rewrite the user's latest question as a single standalone question, replacing
pronouns and references ("he", "that chapter", "it") with what they refer to in the conversation.
Reply with only the rewritten question.

CONVERSATION:
{history}

LATEST QUESTION: {question}"""


class Assistant:
    def __init__(self, book_ids: List[str], lib: Optional[Library] = None):
        self.lib = lib or Library(book_ids)
        self.history: List[Tuple[str, str]] = []
        self.last_sources: List[dict] = []
        self.last_concepts: List[dict] = []

    def _standalone(self, question: str) -> str:
        if not self.history:
            return question
        hist = "\n".join(f"User: {q}\nAssistant: {a[:600]}" for q, a in self.history[-3:])
        out = chat([{"role": "user", "content": CONDENSE_PROMPT.format(history=hist, question=question)}],
                   temperature=0.3, max_tokens=150)
        return out.strip().strip('"') or question

    def _material(self, passages: List[dict], notes: List[dict], figures: Optional[List[dict]] = None,
                  concepts: Optional[List[dict]] = None) -> str:
        parts = []
        books_hit = list(dict.fromkeys(it["book"] for it in passages + notes))
        for bid in books_hit:
            if bid in self.lib.overview:
                parts.append(f"=== OVERVIEW of \"{self.lib.meta[bid]['title']}\" ===\n{self.lib.overview[bid]}")
        if concepts:
            parts.append("=== CONCEPT MAP (the concepts in the question, from the whole book: definitions, "
                         "equations, connections) ===\n" + "\n\n".join(self.lib.concept_card(c) for c in concepts))
        if notes:
            parts.append("=== STUDY NOTES ===\n" + "\n\n".join(
                f"{self.lib.tag(n)}\n{n['text']}" for n in notes))
        for p in passages:
            p["_shown"] = insert_equations(p["text"], p["loc"], self.lib.equations.get(p["book"], {}))
        parts.append("=== VERBATIM EXCERPTS (in reading order) ===\n" + "\n\n".join(
            f"{self.lib.tag(p)}\n{p['_shown']}" for p in passages))
        if figures:
            parts.append("=== FIGURES (described from the figure images by a vision model; values read off "
                         "curves are approximate) ===\n" + "\n\n".join(
                             f"{self.lib.tag(f)}\n{f['text']}" for f in figures))
        return "\n\n".join(parts)

    def ask(self, question: str, stream_to: Optional[Callable[[str], None]] = None, deep: bool = False,
            on_think: Optional[Callable[[int], None]] = None) -> str:
        query = self._standalone(question)
        passages, notes = self.lib.search(query)
        concepts = self.lib.find_concepts(query)
        extra = self.lib.definition_passages(concepts, passages)
        if extra:
            passages = sorted(passages + extra, key=lambda it: (it["book"], it["i"]))
        figures = self.lib.find_figures(query, passages)
        self.last_sources = passages + notes + figures
        self.last_concepts = concepts
        material = self._material(passages, notes, figures, concepts)
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        for q, a in self.history[-2:]:
            messages += [{"role": "user", "content": q}, {"role": "assistant", "content": a}]
        prompt = f"BOOK MATERIAL\n\n{material}\n\n=== QUESTION ===\n{question}"
        if query != question:
            prompt += f"\n(Interpreted as: {query})"
        if deep:
            prompt += ("\n\nThink it through carefully, then teach it: start with the intuition, then the precise "
                       "definitions, then the equations from the material (copied exactly) and what each symbol "
                       "means, then how it connects to related concepts in the material. Still use only the "
                       "BOOK MATERIAL.")
        messages.append({"role": "user", "content": prompt})
        answer = chat(messages, stream_to=stream_to, think=deep, on_think=on_think)
        self.history.append((question, answer))
        return answer

    def sources_line(self) -> str:
        locs = list(dict.fromkeys(self.lib.tag(s) for s in self.last_sources if s["kind"] in ("text", "figure")))
        return "Sources: " + ", ".join(locs) if locs else ""

    def print_sources(self) -> None:
        for s in self.last_sources:
            print(cyan(self.lib.tag(s)))
            t = s["text"]
            print(dim(t[:700] + ("..." if len(t) > 700 else "")) + "\n")


# --------------------------------------------------------------------------- CLI

def _stream_print(s: str) -> None:
    sys.stdout.write(s)
    sys.stdout.flush()


def cmd_learn(args) -> None:
    for f in args.files:
        learn(f, name=args.name if len(args.files) == 1 else None, quick=args.quick, force=args.force)


def cmd_ask(args) -> None:
    ensure_models()
    if not args.no_sync:
        sync_inbox(quick=args.quick)
    a = Assistant(resolve_books(args.book))
    a.ask(" ".join(args.question), stream_to=_stream_print, deep=args.deep)
    print("\n\n" + dim(a.sources_line()))
    if args.show_sources:
        print()
        a.print_sources()


def cmd_chat(args) -> None:
    ensure_models()
    if not getattr(args, "no_sync", False):
        sync_inbox(quick=getattr(args, "quick", False))
    ids = resolve_books(getattr(args, "book", None))
    a = Assistant(ids)
    try:
        import readline  # noqa: F401  (arrow keys / history in the prompt)
    except ImportError:
        pass
    titles = ", ".join(a.lib.meta[i]["title"] for i in ids)
    print(f"\n{bold('Book LLM')} - chatting about: {cyan(titles)}")
    print(dim("Ask anything about the book. Commands: /sources  /new (forget conversation)  /exit\n"))
    while True:
        try:
            q = input(green("You: ")).strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not q:
            continue
        if q.lower() in ("/exit", "/quit", "exit", "quit"):
            break
        if q.lower() == "/sources":
            a.print_sources() if a.last_sources else print(dim("No question asked yet."))
            continue
        if q.lower() == "/new":
            a.history.clear()
            print(dim("Conversation cleared.\n"))
            continue
        print(bold("Book: "), end="")
        try:
            a.ask(q, stream_to=_stream_print)
        except KeyboardInterrupt:
            print(dim("\n[stopped]"))
            continue
        except BookLLMError as e:
            print(red(f"\n{e}"))
            continue
        print("\n" + dim(a.sources_line()) + "\n")


def cmd_app(args) -> None:
    try:
        import app                      # imports this file as the module "book_llm"
    except ImportError as e:
        raise BookLLMError(f"The desktop app needs PySide6 ({e}). Install it with:\n"
                           f"  .venv/bin/pip install PySide6-Essentials")
    raise SystemExit(app.run(chat_model=CHAT_MODEL))


def cmd_books(args) -> None:
    books = all_books()
    if not books:
        print(f"No books learned yet. Put files in {INBOX_DIR}/ or run:  bookai learn <file>")
        return
    print(f"{'ID':<32} {'TITLE':<38} {'WORDS':>9}  STUDIED  LEARNED")
    for b in books:
        studied = "yes" if b.get("studied") else "no"
        print(f"{b['id'][:32]:<32} {b['title'][:38]:<38} {b['words']:>9,}  {studied:<7}  {b['learned_at']}")


def cmd_forget(args) -> None:
    bdir = LIBRARY_DIR / args.name
    if not (bdir / "meta.json").exists():
        ids = ", ".join(b["id"] for b in all_books()) or "(none)"
        raise BookLLMError(f"No book with id '{args.name}'. Learned books: {ids}")
    shutil.rmtree(bdir)
    print(f"Forgot '{args.name}'. (The original file was not touched; if it is in {INBOX_DIR.name}/, "
          f"remove it there too or it will be learned again.)")


def main(argv: Optional[List[str]] = None) -> int:
    global CHAT_MODEL
    p = argparse.ArgumentParser(prog="bookai", description="Offline book question-answering assistant.")
    p.add_argument("--model", help=f"Ollama chat model to use (default {CHAT_MODEL})")
    sub = p.add_subparsers(dest="cmd")

    s = sub.add_parser("learn", help="learn (train on) one or more books")
    s.add_argument("files", nargs="+")
    s.add_argument("--name", help="short name for the book")
    s.add_argument("--quick", action="store_true", help="index only; skip writing study notes (faster)")
    s.add_argument("--force", action="store_true", help="re-learn from scratch")
    s.set_defaults(func=cmd_learn)

    s = sub.add_parser("ask", help="ask a single question")
    s.add_argument("question", nargs="+")
    s.add_argument("--book", help="limit to one book (id or part of title)")
    s.add_argument("--show-sources", action="store_true", help="print the passages used")
    s.add_argument("--deep", action="store_true", help="think it through first (slower, better explanations)")
    s.add_argument("--no-sync", action="store_true", help=f"don't check {INBOX_DIR.name}/ for new books")
    s.add_argument("--quick", action="store_true", help="learn new inbox books without study notes")
    s.set_defaults(func=cmd_ask)

    s = sub.add_parser("chat", help="interactive question & answer session (default)")
    s.add_argument("--book", help="limit to one book (id or part of title)")
    s.add_argument("--no-sync", action="store_true")
    s.add_argument("--quick", action="store_true")
    s.set_defaults(func=cmd_chat)

    for name in ("app", "gui"):
        s = sub.add_parser(name, help="open the desktop app" if name == "app" else "same as 'app'")
        s.set_defaults(func=cmd_app)

    s = sub.add_parser("books", help="list learned books")
    s.set_defaults(func=cmd_books)

    s = sub.add_parser("forget", help="remove a learned book")
    s.add_argument("name", help="book id (see 'books')")
    s.set_defaults(func=cmd_forget)

    args = p.parse_args(argv)
    if args.model:
        CHAT_MODEL = args.model
    try:
        (args.func if args.cmd else cmd_chat)(args)
    except BookLLMError as e:
        print(red(str(e)), file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print(dim("\nStopped. Progress is saved; run the same command again to resume."))
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
