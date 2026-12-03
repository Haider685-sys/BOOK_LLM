#!/usr/bin/env python3
"""
Book LLM - desktop application.

A native window (Qt / PySide6): add books, watch them being learned, choose which books to ask
about, and chat. No browser and no web server: it calls the book engine (book_llm.py) directly,
and everything runs offline on this computer.

Run:   ./bookai app      (also: ./bookai gui, or the "Book LLM" entry in your applications menu)
"""
from __future__ import annotations

import hashlib
import html
import io
import queue
import re
import shutil
import sys
import threading
import time
import traceback
from pathlib import Path
from typing import Dict, List, Optional

from PySide6.QtCore import QObject, QSettings, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QAction, QColor, QGuiApplication, QIcon, QImage, QPalette
from PySide6.QtWidgets import (QApplication, QCheckBox, QDialog, QDialogButtonBox, QFileDialog,
                               QFrame, QHBoxLayout, QLabel, QListWidget, QListWidgetItem,
                               QMainWindow, QMenu, QMessageBox, QPlainTextEdit, QProgressBar,
                               QPushButton, QSizePolicy, QTextBrowser, QVBoxLayout, QWidget)

import book_llm as core

HERE = Path(__file__).resolve().parent
ICON_PATH = HERE / "assets" / "book-llm.svg"
FILE_FILTER = "Books (*.pdf *.epub *.docx *.txt *.md)"

LIGHT = dict(bg="#f8f7f4", panel="#f0eee8", card="#ffffff", line="#e2dfd6", line2="#d4d0c4",
             text="#1f1d1a", muted="#6d685e", faint="#9a958a", accent="#b4532a", accent2="#9a431f",
             accent_soft="#f6e6dc", on_accent="#ffffff", ok="#2f7d4f", warn="#a86b00", bad="#b3261e",
             bad_soft="#fbe9e7", user="#ece8df", cite_bg="#f3e3d8", cite_fg="#8a3b17")
DARK = dict(bg="#161514", panel="#1d1c1a", card="#242320", line="#302e2a", line2="#3d3a35",
            text="#ecebe7", muted="#a7a297", faint="#7a766d", accent="#e08a5b", accent2="#eb9d72",
            accent_soft="#3a2a20", on_accent="#1a1410", ok="#6cc28e", warn="#e0b056", bad="#f08a80",
            bad_soft="#3a2220", user="#2c2a26", cite_bg="#3b2b21", cite_fg="#f0b18d")

SUGGESTIONS = ["Summarize the whole book", "What are the main topics or key ideas?",
               "Explain the most important concept in simple terms", "How does it end / what does it conclude?"]


# --------------------------------------------------------------------------- text -> rich text

# --------------------------------------------------------------------------- math (LaTeX) rendering

ZOOM = 1.0                       # text scale of the chat; grows with the window
MATH_IMAGES: Dict[str, QImage] = {}
_MATH_SIZE: Dict[str, tuple] = {}
_MATH_FIXES = [
    (r"\\(?:big|Big|bigg|Bigg)[lrm]?(?![a-zA-Z])", ""), (r"\\left\s*\.", ""), (r"\\right\s*\.", ""),
    (r"\\tfrac(?![a-zA-Z])", r"\\frac"), (r"\\(?:displaystyle|textstyle|limits|nolimits|nonumber|notag)(?![a-zA-Z])", ""),
    (r"\\tag\*?\{[^}]*\}", ""), (r"\\(?:text|textrm|textnormal|operatorname)\s*\{", r"\\mathrm{"),
    (r"\\boldsymbol\s*\{", r"\\mathbf{"), (r"\\(?:lvert|rvert)(?![a-zA-Z])", "|"),
    (r"\\(?:lVert|rVert)(?![a-zA-Z])", r"\\Vert"), (r"\\(?:qquad)(?![a-zA-Z])", r"\\quad\\quad"),
    (r"\\mathrm\{([^{}]*)\}", lambda m: r"\mathrm{" + m.group(1).replace(" ", r"\ ") + "}"),
]


def _math_lines(latex: str) -> List[str]:
    """Split multi-line environments (aligned, split, ...) into lines matplotlib can draw."""
    body = latex.strip()
    m = re.search(r"\\begin\{(aligned|align\*?|split|gathered|gather\*?|eqnarray\*?|array|cases)\}"
                  r"(?:\{[^}]*\})?(.*)\\end\{\1\}", body, re.S)
    if m and m.group(1) != "cases":
        body = body[:m.start()] + m.group(2) + body[m.end():]
    lines = [ln.replace("&", " ").strip() for ln in re.split(r"\\\\", body)]
    return [ln for ln in lines if ln]


def _store(key: str, img: QImage) -> str:
    MATH_IMAGES[key] = img
    _MATH_SIZE[key] = (max(1, img.width() // 2), max(1, img.height() // 2))   # drawn at 2x for sharpness
    return key


def _render_ziamath(latex: str, color: str, display: bool) -> Optional[QImage]:
    """Full LaTeX math (cases, arrays, matrices, \left...\right, sums with limits) via ziamath -> SVG."""
    try:
        import ziamath as zm
        zm.config.svg2 = False                     # SVG 1.1: what Qt's SVG renderer understands
        svg = zm.Latex(latex, size=(21 if display else 16) * ZOOM, color=color, inline=not display).svg()
    except Exception:  # noqa: BLE001 - unsupported LaTeX: try the next renderer
        return None
    from PySide6.QtCore import QByteArray, QRectF
    from PySide6.QtGui import QPainter
    from PySide6.QtSvg import QSvgRenderer
    r = QSvgRenderer(QByteArray(svg.encode()))
    size = r.defaultSize()
    if not r.isValid() or size.width() <= 0 or size.height() <= 0:
        return None
    img = QImage(size.width() * 2, size.height() * 2, QImage.Format.Format_ARGB32_Premultiplied)
    img.fill(Qt.GlobalColor.transparent)           # transparent: readable in light and dark themes
    painter = QPainter(img)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    r.render(painter, QRectF(0, 0, img.width(), img.height()))
    painter.end()
    return img


def _render_mathtext(latex: str, color: str, display: bool) -> Optional[QImage]:
    """Fallback: matplotlib mathtext (a LaTeX subset), one line, transparent background."""
    fixed = latex
    for pat, rep in _MATH_FIXES:
        fixed = re.sub(pat, rep, fixed)
    if display:
        fixed = re.sub(r"\\frac(?![a-zA-Z])", r"\\dfrac", fixed)
    try:
        import matplotlib
        matplotlib.use("Agg")
        matplotlib.rcParams["mathtext.fontset"] = "stix"
        from matplotlib import mathtext
        from matplotlib.figure import Figure
        from matplotlib.font_manager import FontProperties
        prop = FontProperties(size=(15 if display else 12.5) * ZOOM)
        w, h, depth, _, _ = mathtext.MathTextParser("path").parse(f"${fixed}$", dpi=72, prop=prop)
        fig = Figure(figsize=(w / 72, h / 72))
        fig.patch.set_alpha(0)
        fig.text(0, depth / h, f"${fixed}$", fontproperties=prop, color=color)
        buf = io.BytesIO()
        fig.savefig(buf, dpi=192, format="png", transparent=True)
    except Exception:  # noqa: BLE001
        return None
    img = QImage.fromData(buf.getvalue(), "PNG")
    return None if img.isNull() else img


def math_image(latex: str, color: str, display: bool, allow_fallback: bool = True) -> Optional[str]:
    """Render LaTeX to an image (cached); returns its math:// URL, or None if it can't be drawn."""
    key = "math://" + hashlib.md5(f"{latex}|{color}|{display}|{ZOOM:.2f}".encode()).hexdigest()
    if key in MATH_IMAGES:
        return key
    img = _render_ziamath(latex, color, display)
    if img is None and allow_fallback:
        img = _render_mathtext(latex, color, display)
    return _store(key, img) if img is not None else None


def math_html(latex: str, c: dict, display: bool) -> str:
    def tag(url: str) -> str:
        w, h = _MATH_SIZE[url]
        valign = "" if display else ' style="vertical-align:middle;"'
        return f'<img src="{url}" width="{w}" height="{h}"{valign}>'

    url = math_image(latex, c["text"], display, allow_fallback=False)   # the whole thing at once
    if url:
        return tag(url)
    imgs = []                                       # fallback renderer: one line at a time
    for ln in (_math_lines(latex) if display else [latex]):
        url = math_image(ln, c["text"], display)
        if url is None:
            return f'<code style="background-color:{c["panel"]};">{html.escape(latex)}</code>'
        imgs.append(tag(url))
    return "<br>".join(imgs)


_DISPLAY_RE = re.compile(r"(?:\$\$(.+?)\$\$|\\\[(.+?)\\\])[ \t]*(\(\d{1,2}\.\d{1,3}[a-z]?\))?", re.S)
_INLINE_RE = re.compile(r"(?<![\\$])\$([^$\n]{1,300}?)\$(?!\$)|\\\((.+?)\\\)")


def md_to_html(src: str, c: dict) -> str:
    # pull math out first so Markdown rules never touch it, then draw it as images
    maths: List[tuple] = []

    def stash_display(m):
        maths.append(((m.group(1) or m.group(2)).strip(), True, m.group(3)))
        return f"\n\n\x00M{len(maths) - 1}\x00\n\n"

    def stash_inline(m):
        maths.append(((m.group(1) or m.group(2)).strip(), False, None))
        return f"\x00M{len(maths) - 1}\x00"

    src = _DISPLAY_RE.sub(stash_display, src)
    src = _INLINE_RE.sub(stash_inline, src)
    out = _md_to_html(src, c)

    def put_display(m):
        latex, _, num = maths[int(m.group(1))]
        tail = f'&nbsp;&nbsp;&nbsp;&nbsp;<span style="color:{c["muted"]};">{html.escape(num)}</span>' if num else ""
        return f'<p align="center" style="margin-top:6px; margin-bottom:10px;">{math_html(latex, c, True)}{tail}</p>'

    out = re.sub(r'<p style="[^"]*">\x00M(\d+)\x00</p>', put_display, out)
    out = re.sub(r"\x00M(\d+)\x00", lambda m: math_html(maths[int(m.group(1))][0], c,
                                                         maths[int(m.group(1))][1]), out)
    return out


def _md_to_html(src: str, c: dict) -> str:
    """Small, safe Markdown subset -> Qt rich text (paragraphs, lists, headings, quotes, code)."""
    def inline(s: str) -> str:
        s = html.escape(s, quote=False)
        s = re.sub(r"`([^`]+)`", rf'<code style="background-color:{c["panel"]};">\1</code>', s)
        s = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", s)
        s = re.sub(r"(^|[\s(])\*([^*\s][^*]*?)\*(?=[\s).,;:!?]|$)", r"\1<i>\2</i>", s)
        s = re.sub(r"\[([^\[\]]{1,90})\]",
                   rf'<span style="background-color:{c["cite_bg"]}; color:{c["cite_fg"]}; '
                   rf'font-size:small; font-weight:600;">&nbsp;\1&nbsp;</span>', s)
        return s

    out: List[str] = []
    para: List[str] = []
    quote: List[str] = []
    lst: Optional[dict] = None
    code: Optional[List[str]] = None

    def flush_para():
        nonlocal para
        if para:
            out.append('<p style="margin-top:0; margin-bottom:9px;">' + "<br>".join(inline(p) for p in para) + "</p>")
            para = []

    def flush_list():
        nonlocal lst
        if lst:
            items = "".join(f'<li style="margin-bottom:3px;">{inline(i)}</li>' for i in lst["items"])
            out.append(f'<{lst["tag"]} style="margin-top:0; margin-bottom:9px;">{items}</{lst["tag"]}>')
            lst = None

    def flush_quote():
        nonlocal quote
        if quote:
            out.append(f'<blockquote style="color:{c["muted"]}; font-style:italic;">'
                       + "<br>".join(inline(q) for q in quote) + "</blockquote>")
            quote = []

    for line in src.split("\n"):
        if code is not None:
            if line.strip().startswith("```"):
                out.append(f'<pre style="background-color:{c["panel"]};">{html.escape(chr(10).join(code))}</pre>')
                code = None
            else:
                code.append(line)
            continue
        if line.strip().startswith("```"):
            flush_para(); flush_list(); flush_quote()
            code = []
            continue
        if not line.strip():
            flush_para(); flush_list(); flush_quote()
            continue
        m = re.match(r"^\s{0,3}#{1,6}\s+(.*)$", line)
        if m:
            flush_para(); flush_list(); flush_quote()
            out.append(f'<p style="margin-top:8px; margin-bottom:5px; font-weight:700;">{inline(m.group(1))}</p>')
            continue
        m = re.match(r"^\s*>\s?(.*)$", line)
        if m:
            flush_para(); flush_list()
            quote.append(m.group(1))
            continue
        m = re.match(r"^\s*[-*•]\s+(.*)$", line)
        if m:
            flush_para(); flush_quote()
            if not lst or lst["tag"] != "ul":
                flush_list()
                lst = {"tag": "ul", "items": []}
            lst["items"].append(m.group(1))
            continue
        m = re.match(r"^\s*\d+[.)]\s+(.*)$", line)
        if m:
            flush_para(); flush_quote()
            if not lst or lst["tag"] != "ol":
                flush_list()
                lst = {"tag": "ol", "items": []}
            lst["items"].append(m.group(1))
            continue
        if lst and re.match(r"^\s{2,}\S", line):
            lst["items"][-1] += " " + line.strip()
            continue
        flush_list(); flush_quote()
        para.append(line)
    if code is not None:
        out.append(f'<pre style="background-color:{c["panel"]};">{html.escape(chr(10).join(code))}</pre>')
    flush_para(); flush_list(); flush_quote()
    return "".join(out)


# --------------------------------------------------------------------------- background work

class Bus(QObject):
    """Signals used to hand results from worker threads to the window (always delivered on the UI thread)."""
    learn_state = Signal(dict)
    learn_failed = Signal(str, str)
    token = Signal(int, str)
    answer_done = Signal(int, list, str)
    thinking = Signal(int, int)
    ollama_state = Signal(str)


class Learner:
    """Learns queued books one at a time on a background thread."""

    def __init__(self, bus: Bus):
        self.bus = bus
        self.q: "queue.Queue" = queue.Queue()
        self.lock = threading.Lock()
        self.current: Optional[dict] = None
        self.waiting: List[str] = []
        self.version = 0
        threading.Thread(target=self._run, daemon=True).start()

    def add(self, path: Path, quick: bool) -> None:
        with self.lock:
            if path.name in self.waiting or (self.current and self.current["file"] == path.name):
                return
            self.waiting.append(path.name)
        self.q.put((path, quick))
        self._emit()

    def busy(self) -> bool:
        with self.lock:
            return bool(self.current or self.waiting)

    def state(self) -> dict:
        with self.lock:
            return {"current": dict(self.current) if self.current else None,
                    "waiting": list(self.waiting), "version": self.version}

    def bump(self) -> None:
        with self.lock:
            self.version += 1
        self._emit()

    def _emit(self) -> None:
        self.bus.learn_state.emit(self.state())

    def _run(self) -> None:
        while True:
            path, quick = self.q.get()
            with self.lock:
                if path.name in self.waiting:
                    self.waiting.remove(path.name)
                self.current = {"file": path.name, "stage": "Starting...", "done": 0, "total": 0,
                                "stage_start": time.time(), "done0": 0}
            self._emit()

            def report(stage: str, done: int, total: int) -> None:
                with self.lock:
                    cur = self.current
                    if cur["stage"] != stage:
                        self.version += 1                 # e.g. indexing finished -> book is askable
                        cur.update(stage_start=time.time(), done0=done)
                    cur.update(stage=stage, done=done, total=total)
                self._emit()

            try:
                core.learn(path, quick=quick, report=report)
            except Exception as e:  # noqa: BLE001 - every failure is shown to the user
                traceback.print_exc()
                self.bus.learn_failed.emit(path.name, str(e))
            finally:
                with self.lock:
                    self.current = None
                    self.version += 1
                self._emit()


class _Stopped(Exception):
    pass


# --------------------------------------------------------------------------- widgets

_FIG_SIZE: Dict[str, tuple] = {}


def figure_html(f: dict, c: dict, max_w: int = 560) -> str:
    """The figure's picture from the book, scaled to fit, with its tag underneath."""
    path = f.get("image") or ""
    if path not in _FIG_SIZE:
        img = QImage(path)
        _FIG_SIZE[path] = (img.width(), img.height()) if not img.isNull() else (0, 0)
    w, h = _FIG_SIZE[path]
    if not w:
        return ""
    scale = min(1.0 * ZOOM, max_w * ZOOM / w)
    from PySide6.QtCore import QUrl
    url = QUrl.fromLocalFile(path).toString()
    return (f'<p align="center" style="margin-top:10px; margin-bottom:2px;">'
            f'<img src="{html.escape(url)}" width="{int(w * scale)}" height="{int(h * scale)}"></p>'
            f'<p align="center" style="margin-top:0; color:{c["muted"]}; font-size:small;">'
            f'{html.escape(f["tag"].strip("[]"))}</p>')


class MathBrowser(QTextBrowser):
    """QTextBrowser that can display rendered equations (math:// images)."""

    def loadResource(self, rtype, url):
        if url.scheme() == "math":
            img = MATH_IMAGES.get(url.toString())
            if img is not None:
                return img
        return super().loadResource(rtype, url)


class ChatView(MathBrowser):
    """Conversation view. The reading column and the text size follow the window: a wider column and
    larger text when maximized, a narrower column when the window is small."""
    zoomChanged = Signal(float)

    def __init__(self):
        super().__init__()
        self.setOpenLinks(False)
        self.setObjectName("chat")
        self.document().setDocumentMargin(18)
        self.zoom = 1.0

    def resizeEvent(self, e):
        w = self.width()
        col = min(max(820, int(w * 0.86)), 1600)          # reading column: most of the width, capped
        side = max(10, (w - col) // 2)
        self.setViewportMargins(side, 0, side, 0)
        super().resizeEvent(e)
        zoom = round(min(1.45, max(1.0, w / 1000)), 2)      # text grows on big windows
        if abs(zoom - self.zoom) >= 0.05:
            self.zoom = zoom
            self.zoomChanged.emit(zoom)


class AddBookButton(QFrame):
    """Large dashed 'Add a book' target (click to browse; files can be dropped anywhere on the window)."""
    clicked = Signal()

    def __init__(self):
        super().__init__()
        self.setObjectName("addBook")
        self.setAttribute(Qt.WidgetAttribute.WA_Hover, True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(10, 14, 10, 14)
        lay.setSpacing(2)
        head = QLabel("＋  Add a book")
        head.setObjectName("addHead")
        sub = QLabel("PDF · EPUB · DOCX · TXT · click here, or drop files on this window")
        sub.setWordWrap(True)
        sub.setObjectName("faint")
        for w in (head, sub):
            w.setAlignment(Qt.AlignmentFlag.AlignCenter)
            w.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
            lay.addWidget(w)

    def mouseReleaseEvent(self, e):
        if e.button() == Qt.MouseButton.LeftButton and self.rect().contains(e.position().toPoint()):
            self.clicked.emit()
        super().mouseReleaseEvent(e)


class BookRow(QWidget):
    """One library entry: tick box (ask about this book), title, and a muted status line."""

    def __init__(self, book: dict, checked: bool, status: str, on_toggle):
        super().__init__()
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(6, 7, 6, 7)
        lay.setSpacing(9)
        self.cb = QCheckBox()
        self.cb.setChecked(checked)
        self.cb.setToolTip("Include this book when asking questions")
        self.cb.toggled.connect(lambda v: on_toggle(book["id"], v))
        lay.addWidget(self.cb, 0, Qt.AlignmentFlag.AlignTop)
        col = QVBoxLayout()
        col.setSpacing(1)
        title = QLabel(book["title"])
        title.setObjectName("bookTitle")
        title.setWordWrap(True)
        meta = QLabel(f"{book.get('words', 0):,} words · {status}")
        meta.setObjectName("faint")
        meta.setWordWrap(True)
        col.addWidget(title)
        col.addWidget(meta)
        if book.get("warning"):
            warn = QLabel("⚠ Some pages could not be read (hover for details)")
            warn.setObjectName("warn")
            warn.setWordWrap(True)
            col.addWidget(warn)
        lay.addLayout(col, 1)


class InputBox(QPlainTextEdit):
    submitted = Signal()

    def __init__(self):
        super().__init__()
        self.setObjectName("input")
        self.setPlaceholderText("Ask anything about your book...")
        self.setTabChangesFocus(True)
        self.textChanged.connect(self._fit)
        self._fit()

    def keyPressEvent(self, e):
        if e.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter) and not (e.modifiers() & Qt.KeyboardModifier.ShiftModifier):
            self.submitted.emit()
            return
        super().keyPressEvent(e)

    def _fit(self):
        lines = max(1, min(6, int(self.document().size().height())))
        self.setFixedHeight(int(self.fontMetrics().lineSpacing() * lines + 18))


class SourcesDialog(QDialog):
    def __init__(self, parent, sources: List[dict], c: dict):
        super().__init__(parent)
        self.setWindowTitle("Passages used for this answer")
        self.resize(780, 620)
        view = MathBrowser()
        view.setObjectName("sources")
        parts = [f'<p style="color:{c["muted"]};">These are the exact parts of the book the answer was based on.</p>']
        for s in sources:
            if s["kind"] == "figure":
                parts.append(figure_html(s, c, max_w=700))
                parts.append(f'<p style="color:{c["muted"]};">What the figure shows (described by the vision model):</p>'
                             f'<p>{html.escape(s["text"]).replace(chr(10), "<br>")}</p>')
                continue
            kind = " &middot; study notes" if s["kind"] == "notes" else ""
            family = "" if s["kind"] == "notes" else "font-family:Georgia,'DejaVu Serif',serif;"
            parts.append(f'<p style="margin-top:16px; margin-bottom:4px; color:{c["cite_fg"]}; font-weight:700;">'
                         f'{html.escape(s["tag"])}{kind}</p><div style="{family}">{md_to_html(s["text"], c)}</div>')
        view.setHtml("".join(parts))
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self.reject)
        lay = QVBoxLayout(self)
        lay.addWidget(view)
        lay.addWidget(buttons)


# --------------------------------------------------------------------------- main window

class MainWindow(QMainWindow):
    def __init__(self, c: dict):
        super().__init__()
        self.c = c
        self.settings = QSettings(str(HERE / "settings.ini"), QSettings.Format.IniFormat)   # travels with the folder
        self.bus = Bus()
        self.learner = Learner(self.bus)
        self.books: List[dict] = []
        self.selected = set(self.settings.value("selected", [], type=list) or [])
        self.known = set(self.settings.value("known", [], type=list) or [])
        self.msgs: List[dict] = []
        self.history: List[tuple] = []
        self.ask_id = 0
        self.cancel_id = -1
        self.asking = False
        self.dirty = False
        self.version_seen = -1
        self.ollama_error: Optional[str] = None
        self._lib_lock = threading.Lock()
        self._lib_cache: Dict[tuple, core.Library] = {}

        self.setWindowTitle("Book LLM")
        if ICON_PATH.exists():
            self.setWindowIcon(QIcon(str(ICON_PATH)))
        self.resize(1280, 840)
        self.setMinimumSize(860, 560)
        self.setAcceptDrops(True)
        self._build()

        qc = Qt.ConnectionType.QueuedConnection
        self.bus.learn_state.connect(self.on_learn_state, qc)
        self.bus.learn_failed.connect(self.on_learn_failed, qc)
        self.bus.token.connect(self.on_token, qc)
        self.bus.answer_done.connect(self.on_answer_done, qc)
        self.bus.thinking.connect(self.on_thinking, qc)
        self.bus.ollama_state.connect(self.on_ollama_state, qc)

        self.render_timer = QTimer(self)
        self.render_timer.timeout.connect(self._render_if_dirty)
        self.render_timer.start(60)
        self.ollama_timer = QTimer(self)
        self.ollama_timer.timeout.connect(self.check_ollama)
        self.ollama_timer.start(15000)

        self.refresh_books()
        self.render_chat()
        self.check_ollama()
        self._queue_unfinished()
        self.input.setFocus()

    # ---------------------------------------------------------------- layout
    def _build(self):
        root = QWidget()
        lay = QHBoxLayout(root)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        self.setCentralWidget(root)

        # sidebar
        side = QFrame()
        side.setObjectName("sidebar")
        side.setFixedWidth(320)
        self.side = side
        s = QVBoxLayout(side)
        s.setContentsMargins(16, 18, 16, 12)
        s.setSpacing(8)

        brand_row = QHBoxLayout()
        logo = QLabel()
        if ICON_PATH.exists():
            logo.setPixmap(QIcon(str(ICON_PATH)).pixmap(34, 34))
        brand_row.addWidget(logo)
        brand_col = QVBoxLayout()
        brand_col.setSpacing(0)
        title = QLabel("Book LLM")
        title.setObjectName("brand")
        sub = QLabel("Learns your books · runs offline")
        sub.setObjectName("muted")
        brand_col.addWidget(title)
        brand_col.addWidget(sub)
        brand_row.addLayout(brand_col)
        brand_row.addStretch()
        s.addLayout(brand_row)
        s.addSpacing(8)

        self.add_btn = AddBookButton()
        self.add_btn.clicked.connect(self.choose_files)
        s.addWidget(self.add_btn)

        quick_row = QHBoxLayout()
        quick_row.setSpacing(8)
        self.quick = QCheckBox()
        quick_lbl = QLabel("Quick learn: skip study notes and the concept map. Faster, but weaker on "
                           "whole-book and concept questions.")
        quick_lbl.setObjectName("muted")
        quick_lbl.setWordWrap(True)
        quick_lbl.mousePressEvent = lambda e: self.quick.toggle()
        quick_row.addWidget(self.quick, 0, Qt.AlignmentFlag.AlignTop)
        quick_row.addWidget(quick_lbl, 1)
        s.addLayout(quick_row)

        # learning progress card
        self.job = QFrame()
        self.job.setObjectName("card")
        j = QVBoxLayout(self.job)
        j.setContentsMargins(12, 10, 12, 10)
        j.setSpacing(4)
        self.job_name = QLabel()
        self.job_name.setObjectName("strong")
        self.job_stage = QLabel()
        self.job_stage.setObjectName("muted")
        self.job_stage.setWordWrap(True)
        self.job_bar = QProgressBar()
        self.job_bar.setTextVisible(False)
        self.job_bar.setFixedHeight(7)
        self.job_count = QLabel()
        self.job_count.setObjectName("faint")
        self.job_queue = QLabel()
        self.job_queue.setObjectName("faint")
        self.job_queue.setWordWrap(True)
        for w in (self.job_name, self.job_stage, self.job_bar, self.job_count, self.job_queue):
            j.addWidget(w)
        self.job.hide()
        s.addWidget(self.job)

        lib_row = QHBoxLayout()
        lib_lbl = QLabel("LIBRARY")
        lib_lbl.setObjectName("section")
        self.count_lbl = QLabel()
        self.count_lbl.setObjectName("faint")
        lib_row.addWidget(lib_lbl)
        lib_row.addWidget(self.count_lbl)
        lib_row.addStretch()
        s.addSpacing(6)
        s.addLayout(lib_row)

        self.book_list = QListWidget()
        self.book_list.setObjectName("books")
        self.book_list.setWordWrap(True)
        self.book_list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.book_list.setVerticalScrollMode(QListWidget.ScrollMode.ScrollPerPixel)
        self.book_list.itemSelectionChanged.connect(self._sync_remove_btn)
        self.book_list.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.book_list.customContextMenuRequested.connect(self.book_menu)
        s.addWidget(self.book_list, 1)

        self.remove_btn = QPushButton("Remove selected book")
        self.remove_btn.setObjectName("ghost")
        self.remove_btn.clicked.connect(self.remove_selected)
        self.remove_btn.setEnabled(False)
        s.addWidget(self.remove_btn)

        self.status_lbl = QLabel("Checking the local model...")
        self.status_lbl.setObjectName("faint")
        self.status_lbl.setWordWrap(True)
        s.addWidget(self.status_lbl)
        lay.addWidget(side)

        # chat pane
        pane = QFrame()
        pane.setObjectName("pane")
        p = QVBoxLayout(pane)
        p.setContentsMargins(0, 0, 0, 0)
        p.setSpacing(0)

        top = QFrame()
        top.setObjectName("topbar")
        t = QHBoxLayout(top)
        t.setContentsMargins(22, 10, 16, 10)
        self.scope_lbl = QLabel()
        self.scope_lbl.setObjectName("muted")
        self.scope_lbl.setTextFormat(Qt.TextFormat.RichText)
        self.scope_lbl.setMinimumWidth(80)
        self.scope_lbl.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        new_btn = QPushButton("＋ New chat")
        new_btn.setObjectName("ghost")
        new_btn.clicked.connect(self.new_chat)
        t.addWidget(self.scope_lbl, 1)
        t.addWidget(new_btn)
        p.addWidget(top)

        self.banner = QLabel()
        self.banner.setObjectName("banner")
        self.banner.setWordWrap(True)
        self.banner.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.banner.hide()
        bw = QHBoxLayout()
        bw.setContentsMargins(22, 10, 22, 0)
        bw.addWidget(self.banner)
        p.addLayout(bw)

        self.chat = ChatView()
        self.chat.zoomChanged.connect(self.on_zoom)
        self.chat.anchorClicked.connect(self.on_link)
        p.addWidget(self.chat, 1)

        comp_wrap = QHBoxLayout()
        comp_wrap.setContentsMargins(22, 6, 22, 4)
        comp_wrap.addStretch()
        composer = QFrame()
        composer.setObjectName("composer")
        composer.setMaximumWidth(860)
        composer.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        cl = QHBoxLayout(composer)
        cl.setContentsMargins(12, 6, 6, 6)
        self.input = InputBox()
        self.input.submitted.connect(self.ask)
        self.send_btn = QPushButton("Ask")
        self.send_btn.setObjectName("primary")
        self.send_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.send_btn.clicked.connect(self.ask)
        self.deep_cb = QCheckBox("Think deeper")
        self.deep_cb.setObjectName("muted")
        self.deep_cb.setToolTip("Reasons step by step before answering: better explanations of concepts,\n"
                                "derivations and comparisons. Slower: about 20 to 60 seconds.")
        self.deep_cb.setChecked(self.settings.value("deep", False, type=bool))
        self.deep_cb.toggled.connect(lambda v: self.settings.setValue("deep", v))
        cl.addWidget(self.input, 1)
        cl.addWidget(self.deep_cb, 0, Qt.AlignmentFlag.AlignBottom)
        cl.addWidget(self.send_btn, 0, Qt.AlignmentFlag.AlignBottom)
        comp_wrap.addWidget(composer, 1)
        comp_wrap.addStretch()
        p.addLayout(comp_wrap)
        hint = QLabel("Enter to ask · Shift+Enter for a new line · answers come only from your books, with citations")
        hint.setObjectName("faint")
        hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        hint.setContentsMargins(0, 0, 0, 10)
        p.addWidget(hint)
        lay.addWidget(pane, 1)

    # ---------------------------------------------------------------- library
    def _queue_unfinished(self):
        """Learn new files in the books folder and resume any book whose learning was interrupted."""
        metas = {}
        if core.LIBRARY_DIR.exists():
            for d in core.LIBRARY_DIR.iterdir():
                m = core._read_json(d / "meta.json")
                if m:
                    metas[m.get("sha256")] = m
        for f in core.pending_inbox_files(quick=True):
            m = metas.get(core.file_sha256(f)) or {}
            self.learner.add(f, quick=not m.get("want_study", True))

    def refresh_books(self):
        self.books = core.all_books()
        for b in self.books:
            if b["id"] not in self.known:
                self.known.add(b["id"])
                self.selected.add(b["id"])          # newly learned books are selected automatically
        ids = {b["id"] for b in self.books}
        self.selected &= ids
        self._save_selection()

        cur = self.learner.state()["current"]
        learning_file = cur["file"] if cur else None
        self.book_list.blockSignals(True)
        sel_id = self._selected_book_id()
        self.book_list.clear()
        for b in self.books:
            if b.get("file") == learning_file:
                status = "studying… (you can already ask)"
            elif b.get("studied"):
                status = "studied"
            else:
                status = "quick-learned"
            row = BookRow(b, b["id"] in self.selected, status, self.on_book_toggled)
            tip = f"{b['title']}\nFile: {b.get('file')}\nLearned: {b.get('learned_at')}"
            if b.get("warning"):
                tip += f"\n\n⚠ {b['warning']}"
            row.setToolTip(tip)
            item = QListWidgetItem()
            item.setData(Qt.ItemDataRole.UserRole, b["id"])
            self.book_list.addItem(item)
            self.book_list.setItemWidget(item, row)
            if b["id"] == sel_id:
                item.setSelected(True)
        if not self.books:
            empty = QListWidgetItem("No books yet.\nAdd one above to get started.")
            empty.setFlags(Qt.ItemFlag.NoItemFlags)
            self.book_list.addItem(empty)
        self.book_list.blockSignals(False)
        self._fit_rows()
        self.count_lbl.setText(f"· {len(self.books)}" if self.books else "")
        self._sync_remove_btn()
        self.update_scope()
        if not self.msgs:
            self.render_chat()

    def _fit_rows(self):
        """Library rows as wide as the list, as tall as their wrapped text needs."""
        width = max(160, self.book_list.viewport().width() - 2)
        for i in range(self.book_list.count()):
            item = self.book_list.item(i)
            row = self.book_list.itemWidget(item)
            if row is None:
                continue
            row.setFixedWidth(width)
            h = max(row.heightForWidth(width), row.minimumSizeHint().height())
            item.setSizeHint(QSize(width, h + 2))

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self.side.setFixedWidth(min(400, max(280, int(self.width() * 0.22))))
        QTimer.singleShot(0, self._fit_rows)
        QTimer.singleShot(0, self._elide_scope)

    def on_zoom(self, zoom: float):
        global ZOOM
        ZOOM = zoom
        f = QApplication.font()
        f.setPointSizeF(f.pointSizeF() * zoom)
        self.chat.setFont(f)
        self.chat.document().setDefaultFont(f)
        self.input.setFont(f)
        self.input._fit()
        self.render_chat()

    def _selected_book_id(self) -> Optional[str]:
        items = self.book_list.selectedItems()
        return items[0].data(Qt.ItemDataRole.UserRole) if items else None

    def _sync_remove_btn(self):
        self.remove_btn.setEnabled(self._selected_book_id() is not None)

    def _save_selection(self):
        self.settings.setValue("selected", sorted(self.selected))
        self.settings.setValue("known", sorted(self.known))

    def on_book_toggled(self, bid: str, checked: bool):
        if checked:
            self.selected.add(bid)
        else:
            self.selected.discard(bid)
        self._save_selection()
        self.update_scope()

    def chosen_ids(self) -> List[str]:
        ids = [b["id"] for b in self.books if b["id"] in self.selected]
        return ids or [b["id"] for b in self.books]

    def update_scope(self):
        n = len(self.books)
        ids = [b["id"] for b in self.books if b["id"] in self.selected]
        if not n:
            txt = "No books yet"
        elif not ids or len(ids) == n:
            txt = f"<b>{html.escape(self.books[0]['title'])}</b>" if n == 1 else f"<b>all {n} books</b>"
        else:
            txt = ", ".join(f"<b>{html.escape(b['title'])}</b>" for b in self.books if b["id"] in ids)
        self._scope_html = f"Asking about: {txt}"
        self._elide_scope()

    def _elide_scope(self):
        full = getattr(self, "_scope_html", "")
        plain = re.sub(r"<[^>]+>", "", full)
        avail = max(80, self.scope_lbl.width())
        bold = self.scope_lbl.font()
        bold.setBold(True)
        from PySide6.QtGui import QFontMetrics
        fm = QFontMetrics(bold)                      # the titles are bold: measure them as bold
        if fm.horizontalAdvance(plain) <= avail:
            self.scope_lbl.setText(full)
            return
        short = fm.elidedText(plain, Qt.TextElideMode.ElideRight, avail)
        self.scope_lbl.setText("Asking about: <b>" + html.escape(short[len("Asking about: "):]) + "</b>")

    def book_menu(self, pos):
        item = self.book_list.itemAt(pos)
        if not item or not item.data(Qt.ItemDataRole.UserRole):
            return
        item.setSelected(True)
        menu = QMenu(self)
        act = QAction("Remove from library…", menu)
        act.triggered.connect(self.remove_selected)
        menu.addAction(act)
        menu.exec(self.book_list.viewport().mapToGlobal(pos))

    def remove_selected(self):
        bid = self._selected_book_id()
        book = next((b for b in self.books if b["id"] == bid), None)
        if not book:
            return
        cur = self.learner.state()["current"]
        if cur and cur["file"] == book.get("file"):
            QMessageBox.information(self, "Book LLM", "This book is still being learned. Try again when it's done.")
            return
        ok = QMessageBox.question(
            self, "Remove book",
            f"Remove “{book['title']}” from the library?\n\nThis deletes what was learned about it and its copy in "
            f"the books folder. Your original file is not touched.")
        if ok != QMessageBox.StandardButton.Yes:
            return
        shutil.rmtree(core.LIBRARY_DIR / bid, ignore_errors=True)
        src = core.INBOX_DIR / book.get("file", "")     # the copy in books/, wherever the folder now lives
        try:
            if book.get("file") and src.is_file():
                src.unlink()
        except OSError:
            pass
        self.selected.discard(bid)
        self.known.discard(bid)                     # if it's added again, it starts ticked
        self.learner.bump()
        self.refresh_books()

    # ---------------------------------------------------------------- adding books
    def choose_files(self):
        files, _ = QFileDialog.getOpenFileNames(self, "Choose books to learn", str(Path.home()), FILE_FILTER)
        if files:
            self.add_files([Path(f) for f in files])

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls() and any(u.isLocalFile() for u in e.mimeData().urls()):
            e.acceptProposedAction()

    def dropEvent(self, e):
        self.add_files([Path(u.toLocalFile()) for u in e.mimeData().urls() if u.isLocalFile()])

    def add_files(self, paths: List[Path]):
        bad = [p.name for p in paths if p.suffix.lower() not in core.SUPPORTED or not p.is_file()]
        if bad:
            QMessageBox.warning(self, "Book LLM", "These files can't be learned (use PDF, EPUB, DOCX, TXT or MD):\n\n"
                                + "\n".join(bad))
        core.INBOX_DIR.mkdir(parents=True, exist_ok=True)
        for p in paths:
            if p.suffix.lower() not in core.SUPPORTED or not p.is_file():
                continue
            dest = core.INBOX_DIR / p.name
            try:
                if p.resolve() != dest.resolve():
                    if not (dest.exists() and core.file_sha256(dest) == core.file_sha256(p)):
                        shutil.copy2(p, dest)
            except OSError as e:
                QMessageBox.warning(self, "Book LLM", f"Couldn't copy {p.name}: {e}")
                continue
            self.learner.add(dest, quick=self.quick.isChecked())

    # ---------------------------------------------------------------- learning progress
    def on_learn_state(self, st: dict):
        cur = st["current"]
        if cur:
            self.job.show()
            self.job_name.setText(f"Learning: {cur['file']}")
            self.job_stage.setText(cur["stage"])
            if cur["total"] > 0:
                self.job_bar.setRange(0, cur["total"])
                self.job_bar.setValue(cur["done"])
                stage = cur["stage"].lower()
                unit = ("sections" if "notes" in stage else "pages" if "ocr" in stage else
                        "equations" if "equation" in stage else "figures" if "figure" in stage else "passages")
                txt = f"{cur['done']} / {cur['total']} {unit}"
                elapsed = time.time() - cur["stage_start"]
                did = cur["done"] - cur["done0"]
                if did > 0 and cur["done"] < cur["total"] and elapsed > 8:
                    left = elapsed / did * (cur["total"] - cur["done"])
                    txt += f"  ·  ~{int(left // 60)} min left" if left > 90 else f"  ·  ~{int(left)}s left"
                self.job_count.setText(txt)
            else:
                self.job_bar.setRange(0, 0)               # busy animation
                self.job_count.setText("")
            self.job_queue.setVisible(bool(st["waiting"]))
            self.job_queue.setText("Next: " + ", ".join(st["waiting"]))
        else:
            self.job.hide()
        if st["version"] != self.version_seen:
            self.version_seen = st["version"]
            self.refresh_books()

    def on_learn_failed(self, name: str, err: str):
        QMessageBox.warning(self, "Couldn't learn book", f"{name}\n\n{err}")

    # ---------------------------------------------------------------- ollama status
    def check_ollama(self):
        def work():
            try:
                core.ensure_models()
                self.bus.ollama_state.emit("")
            except Exception as e:  # noqa: BLE001
                self.bus.ollama_state.emit(str(e))
        threading.Thread(target=work, daemon=True).start()

    def on_ollama_state(self, err: str):
        self.ollama_error = err or None
        if err:
            self.banner.setText(err)
            self.banner.show()
            self.status_lbl.setText(f'<span style="color:{self.c["bad"]};">●</span> Local model not available')
        else:
            self.banner.hide()
            self.status_lbl.setText(f'<span style="color:{self.c["ok"]};">●</span> {html.escape(core.CHAT_MODEL)} · offline')

    # ---------------------------------------------------------------- chat
    def get_library(self, ids: List[str]) -> core.Library:
        key = (tuple(sorted(ids)), self.learner.state()["version"])
        with self._lib_lock:
            if key not in self._lib_cache:
                self._lib_cache.clear()
                self._lib_cache[key] = core.Library(sorted(ids))
            return self._lib_cache[key]

    def ask(self, text: Optional[str] = None):
        if self.asking:
            self.cancel_id = self.ask_id               # the button is "Stop" while answering
            return
        q = (text if isinstance(text, str) else self.input.toPlainText()).strip()
        if not q:
            return
        if not self.books:
            QMessageBox.information(self, "Book LLM", "Add a book first.")
            return
        if self.ollama_error:
            QMessageBox.warning(self, "Book LLM", self.ollama_error)
            return
        self.input.clear()
        self.ask_id += 1
        aid = self.ask_id
        self.msgs.append({"role": "user", "text": q})
        deep = self.deep_cb.isChecked()
        self.msgs.append({"role": "bot", "text": "", "sources": [], "error": None, "pending": True,
                          "deep": deep, "thought": 0})
        self.asking = True
        self.send_btn.setText("Stop")
        self.render_chat(scroll=True)
        ids = self.chosen_ids()
        history = list(self.history[-3:])
        threading.Thread(target=self._answer, args=(aid, q, ids, history, deep), daemon=True).start()

    def _answer(self, aid: int, q: str, ids: List[str], history: List[tuple], deep: bool = False):
        try:
            lib = self.get_library(ids)
            a = core.Assistant(ids, lib=lib)
            a.history = history

            def on_tok(s: str):
                if self.cancel_id == aid:
                    raise _Stopped()
                self.bus.token.emit(aid, s)

            def on_think(words: int):
                if self.cancel_id == aid:
                    raise _Stopped()
                self.bus.thinking.emit(aid, words)

            a.ask(q, stream_to=on_tok, deep=deep, on_think=on_think)
            sources = [{"tag": lib.tag(s), "kind": s["kind"], "text": s.get("_shown") or s["text"],
                        "image": s.get("image_path")} for s in a.last_sources]
            self.bus.answer_done.emit(aid, sources, "")
        except _Stopped:
            self.bus.answer_done.emit(aid, [], "__stopped__")
        except core.BookLLMError as e:
            self.bus.answer_done.emit(aid, [], str(e))
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            self.bus.answer_done.emit(aid, [], f"Unexpected error: {e}")

    def on_thinking(self, aid: int, words: int):
        if aid == self.ask_id and self.msgs and self.msgs[-1]["pending"]:
            self.msgs[-1]["thought"] = words
            self.dirty = True

    def on_token(self, aid: int, s: str):
        if aid != self.ask_id or not self.msgs:
            return
        m = self.msgs[-1]
        m["pending"] = False
        m["text"] += s
        self.dirty = True

    def on_answer_done(self, aid: int, sources: list, err: str):
        if aid != self.ask_id or not self.msgs:
            return
        m = self.msgs[-1]
        m["pending"] = False
        m["sources"] = sources
        if err == "__stopped__":
            m["error"] = None if m["text"] else "Stopped."
        elif err:
            m["error"] = err
        if m["text"] and not err:
            self.history.append((self.msgs[-2]["text"], m["text"]))
        self.asking = False
        self.send_btn.setText("Ask")
        self.render_chat()
        self.input.setFocus()

    def new_chat(self):
        if self.asking:
            self.cancel_id = self.ask_id
            self.asking = False
            self.send_btn.setText("Ask")
        self.ask_id += 1
        self.msgs.clear()
        self.history.clear()
        self.render_chat()
        self.input.setFocus()

    def on_link(self, url):
        s = url.toString()
        if s.startswith("ask:"):
            self.ask(s[4:])
        elif s.startswith("src:"):
            idx = int(s[4:])
            if 0 <= idx < len(self.msgs):
                SourcesDialog(self, self.msgs[idx]["sources"], self.c).exec()

    def _render_if_dirty(self):
        if self.dirty:
            self.dirty = False
            self.render_chat()

    def render_chat(self, scroll: bool = False):
        c = self.c
        bar = self.chat.verticalScrollBar()
        at_bottom = bar.value() >= bar.maximum() - 60
        if not self.msgs:
            self.chat.setHtml(self._welcome_html())
            return
        parts = []
        for i, m in enumerate(self.msgs):
            if m["role"] == "user":
                text = html.escape(m["text"]).replace("\n", "<br>")
                parts.append(
                    f'<table width="100%" cellspacing="0" cellpadding="0" style="margin-top:18px; margin-bottom:4px;">'
                    f'<tr><td width="18%"></td><td align="right">'
                    f'<table cellspacing="0" cellpadding="10" style="background-color:{c["user"]};">'
                    f'<tr><td>{text}</td></tr></table></td></tr></table>')
            else:
                parts.append(f'<p style="margin-top:10px; margin-bottom:4px; color:{c["accent"]}; font-weight:700;">'
                             f'Book LLM</p>')
                if m["pending"]:
                    if m.get("deep") and m.get("thought"):
                        status = f"Thinking it through… ({m['thought']:,} words of reasoning so far)"
                    elif m.get("deep"):
                        status = "Searching the book, then thinking it through…"
                    else:
                        status = "Searching the book…"
                    parts.append(f'<p style="color:{c["faint"]};"><i>{status}</i></p>')
                if m["text"]:
                    parts.append(md_to_html(m["text"], c))
                if m["error"]:
                    parts.append(f'<p style="color:{c["bad"]};">{html.escape(m["error"])}</p>')
                for f in [s for s in m["sources"] if s["kind"] == "figure" and s.get("image")][:3]:
                    parts.append(figure_html(f, c))
                if m["sources"]:
                    tags = list(dict.fromkeys(s["tag"] for s in m["sources"] if s["kind"] in ("text", "figure")))
                    shown = ", ".join(html.escape(t) for t in tags[:5]) + (f" +{len(tags) - 5} more" if len(tags) > 5 else "")
                    parts.append(f'<p style="margin-top:4px; margin-bottom:14px;"><a href="src:{i}" '
                                 f'style="color:{c["muted"]}; text-decoration:none;">▸ Sources: {shown}'
                                 f' &nbsp;<span style="color:{c["accent"]};">read the passages</span></a></p>')
        self.chat.setHtml(f'<div style="color:{c["text"]};">' + "".join(parts) + "</div>")
        if scroll or at_bottom:
            bar.setValue(bar.maximum())

    def _welcome_html(self) -> str:
        c = self.c
        if not self.books:
            head = "Give me a book to learn"
            body = ("Click <b>Add a book</b> on the left, or drop a PDF, EPUB, DOCX or TXT file onto this window. "
                    "I’ll read it, study it, and then answer any question about it, completely offline.")
            chips = ""
        else:
            name = html.escape(self.books[0]["title"]) if len(self.books) == 1 else "your books"
            head = f"Ask me anything about {name}"
            body = "I answer only from what I learned in the book, and show you the pages I used."
            cells = [f'<td bgcolor="{c["card"]}" style="border: 1px solid {c["line2"]};">'
                     f'<a href="ask:{html.escape(s)}" style="color:{c["accent"]}; text-decoration:none;">'
                     f'{html.escape(s)}</a></td>' for s in SUGGESTIONS]
            rows = "".join(f"<tr>{''.join(cells[i:i + 2])}</tr>" for i in range(0, len(cells), 2))
            chips = (f'<p></p><table align="center" cellspacing="10" cellpadding="11" '
                     f'style="margin-top:14px;">{rows}</table>')
        return (f'<div style="color:{c["text"]};"><br><br><br><br><br>'
                f'<p align="center" style="font-size:26pt; color:{c["accent"]};">📖</p>'
                f'<p align="center" style="font-family:Georgia,\'DejaVu Serif\',serif; font-size:21pt; font-weight:600; '
                f'margin-top:6px; margin-bottom:8px;">{head}</p>'
                f'<p align="center" style="color:{c["muted"]};">{body}</p>{chips}</div>')

    # ---------------------------------------------------------------- closing
    def closeEvent(self, e):
        if self.learner.busy():
            ok = QMessageBox.question(self, "Quit Book LLM?",
                                      "A book is still being learned. Progress is saved and will continue "
                                      "the next time you open Book LLM.\n\nQuit now?")
            if ok != QMessageBox.StandardButton.Yes:
                e.ignore()
                return
        e.accept()


# --------------------------------------------------------------------------- styling + entry point

def stylesheet(c: dict) -> str:
    return f"""
    QMainWindow, #pane, #chat {{ background: {c['bg']}; color: {c['text']}; }}
    QWidget {{ color: {c['text']}; }}
    #sidebar {{ background: {c['panel']}; border-right: 1px solid {c['line']}; }}
    #topbar {{ border-bottom: 1px solid {c['line']}; background: {c['bg']}; }}
    QLabel#brand {{ font-family: Georgia, 'DejaVu Serif', serif; font-size: 17pt; font-weight: 600; }}
    QLabel#muted, QCheckBox#muted {{ color: {c['muted']}; }}
    QLabel#faint {{ color: {c['faint']}; font-size: 9pt; }}
    QLabel#strong {{ font-weight: 600; }}
    QLabel#section {{ color: {c['muted']}; font-size: 8.5pt; font-weight: 700; letter-spacing: 1px; }}
    QLabel#banner {{ background: {c['bad_soft']}; color: {c['bad']}; border-radius: 8px; padding: 9px 12px; }}
    #addBook {{ background: {c['card']}; border: 2px dashed {c['line2']}; border-radius: 12px; }}
    #addBook:hover {{ border-color: {c['accent']}; background: {c['accent_soft']}; }}
    QLabel#addHead {{ font-weight: 700; font-size: 11.5pt; color: {c['accent']}; background: transparent; }}
    QLabel#bookTitle {{ font-weight: 600; background: transparent; }}
    QLabel#warn {{ color: {c['warn']}; font-size: 9pt; background: transparent; }}
    QCheckBox::indicator {{ width: 16px; height: 16px; border: 1.5px solid {c['line2']}; border-radius: 4px;
                            background: {c['card']}; }}
    QCheckBox::indicator:hover {{ border-color: {c['accent']}; }}
    QCheckBox::indicator:checked {{ background: {c['accent']}; border-color: {c['accent']};
                                    image: url("{(HERE / 'assets' / 'check.svg').as_posix()}"); }}
    QPushButton#primary {{ background: {c['accent']}; color: {c['on_accent']}; border: none; border-radius: 10px;
                           padding: 9px 20px; font-weight: 700; }}
    QPushButton#primary:hover {{ background: {c['accent2']}; }}
    QPushButton#ghost {{ background: {c['card']}; border: 1px solid {c['line2']}; border-radius: 8px; padding: 6px 12px; }}
    QPushButton#ghost:hover {{ border-color: {c['accent']}; color: {c['accent']}; }}
    QPushButton#ghost:disabled {{ color: {c['faint']}; border-color: {c['line']}; }}
    #card {{ background: {c['card']}; border: 1px solid {c['line']}; border-radius: 10px; }}
    #composer {{ background: {c['card']}; border: 1px solid {c['line2']}; border-radius: 14px; }}
    QPlainTextEdit#input {{ background: transparent; border: none; font-size: 11pt; }}
    QListWidget#books {{ background: transparent; border: none; outline: none; }}
    QListWidget#books::item {{ padding: 0; border-radius: 8px; margin-bottom: 2px; }}
    QListWidget#books::item:hover {{ background: {c['card']}; }}
    QListWidget#books::item:selected {{ background: {c['accent_soft']}; color: {c['text']}; }}
    QProgressBar {{ background: {c['line']}; border: none; border-radius: 3px; }}
    QProgressBar::chunk {{ background: {c['accent']}; border-radius: 3px; }}
    QTextBrowser {{ border: none; background: {c['bg']}; selection-background-color: {c['accent_soft']}; }}
    QScrollBar:vertical {{ background: transparent; width: 10px; }}
    QScrollBar:horizontal {{ background: transparent; height: 10px; }}
    QScrollBar::handle:horizontal {{ background: {c['line2']}; border-radius: 5px; min-width: 30px; }}
    QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{ width: 0; }}
    QScrollBar::handle:vertical {{ background: {c['line2']}; border-radius: 5px; min-height: 30px; }}
    QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0; }}
    QMenu {{ background: {c['card']}; border: 1px solid {c['line2']}; }}
    QMenu::item:selected {{ background: {c['accent_soft']}; }}
    """


def _is_dark(app: QApplication) -> bool:
    try:
        return QGuiApplication.styleHints().colorScheme() == Qt.ColorScheme.Dark
    except AttributeError:
        return app.palette().color(QPalette.ColorRole.Window).lightness() < 128


def run(chat_model: Optional[str] = None) -> int:
    if chat_model:
        core.CHAT_MODEL = chat_model
    if not sys.stdout or not sys.stdout.isatty():
        # started from the applications menu: keep a log next to the program for troubleshooting
        log = open(HERE / "book_llm.log", "a", buffering=1, encoding="utf-8")
        sys.stdout = sys.stderr = log
        print(f"\n--- Book LLM started {time.strftime('%Y-%m-%d %H:%M:%S')}")
    import faulthandler
    import signal
    faulthandler.enable(file=sys.stderr, all_threads=True)       # log native crashes too
    for sig in (signal.SIGTERM, signal.SIGHUP):
        try:
            signal.signal(sig, lambda s, f: (print(f"--- Book LLM stopped by signal {s}"), sys.exit(0)))
        except (ValueError, OSError):
            pass
    app = QApplication.instance() or QApplication(sys.argv)
    app.setApplicationName("Book LLM")
    app.setDesktopFileName("book-llm")
    app.setStyle("Fusion")
    c = DARK if _is_dark(app) else LIGHT
    pal = app.palette()
    for role, key in ((QPalette.ColorRole.Window, "bg"), (QPalette.ColorRole.Base, "card"),
                      (QPalette.ColorRole.Text, "text"), (QPalette.ColorRole.WindowText, "text"),
                      (QPalette.ColorRole.Button, "card"), (QPalette.ColorRole.ButtonText, "text"),
                      (QPalette.ColorRole.Highlight, "accent"), (QPalette.ColorRole.HighlightedText, "on_accent"),
                      (QPalette.ColorRole.Link, "accent"), (QPalette.ColorRole.PlaceholderText, "faint"),
                      (QPalette.ColorRole.ToolTipBase, "card"), (QPalette.ColorRole.ToolTipText, "text")):
        pal.setColor(role, QColor(c[key]))
    app.setPalette(pal)
    f = app.font()
    f.setPointSizeF(max(f.pointSizeF(), 10.5))
    app.setFont(f)
    app.setStyleSheet(stylesheet(c))
    if ICON_PATH.exists():
        app.setWindowIcon(QIcon(str(ICON_PATH)))
    win = MainWindow(c)
    win.show()
    return app.exec()


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Book LLM desktop app")
    ap.add_argument("--model", help="Ollama chat model to use")
    sys.exit(run(ap.parse_args().model))
