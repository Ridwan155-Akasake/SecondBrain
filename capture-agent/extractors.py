"""
extractors.py — pull plain text out of attached files / URLs so the brain can read them.

Pure I/O dispatch: given a file path or an http(s) URL, return its text, or None
if we can't read that type. No LLM here. Heavy libraries are imported lazily, so a
missing optional dependency disables only that one format instead of crashing the
whole agent. Any parse error returns None — a corrupt file must never kill the loop.
"""
from __future__ import annotations

from pathlib import Path

TEXT_EXTS = {".txt", ".md", ".markdown"}
DOC_EXTS = {".pdf", ".docx", ".epub"}
# Audio is already transcribed into the note by whisper-worker — never re-extract it.
SKIP_EXTS = {".ogg", ".oga", ".mp3", ".wav", ".m4a", ".webm",
             ".png", ".jpg", ".jpeg", ".webp", ".gif"}  # images: deferred (vision/OCR later)


def supported(ext: str) -> bool:
    """True if extract_text() knows how to read this extension."""
    return ext.lower() in (TEXT_EXTS | DOC_EXTS)


def extract_text(src: str | Path) -> str | None:
    """Return extracted text for a file path or http(s) URL, or None if unsupported."""
    s = str(src).strip()
    if s.startswith(("http://", "https://")):
        return _safe(_from_url, s)

    p = Path(src)
    if not p.exists() or not p.is_file():
        return None
    ext = p.suffix.lower()
    if ext in TEXT_EXTS:
        return _safe(lambda x: x.read_text(encoding="utf-8", errors="ignore"), p)
    if ext == ".pdf":
        return _safe(_from_pdf, p)
    if ext == ".docx":
        return _safe(_from_docx, p)
    if ext == ".epub":
        return _safe(_from_epub, p)
    return None  # unknown / image / audio → caller leaves the note as-is


def _safe(fn, arg):
    try:
        text = fn(arg)
        return text.strip() if text and text.strip() else None
    except Exception:  # noqa: BLE001 - never let a bad file crash the agent
        return None


def _from_pdf(p: Path) -> str:
    from pypdf import PdfReader
    reader = PdfReader(str(p))
    return "\n".join((page.extract_text() or "") for page in reader.pages)


def _from_docx(p: Path) -> str:
    import docx  # python-docx
    d = docx.Document(str(p))
    return "\n".join(par.text for par in d.paragraphs)


def _from_epub(p: Path) -> str:
    import re
    import ebooklib
    from ebooklib import epub
    book = epub.read_epub(str(p))
    chunks = []
    for item in book.get_items_of_type(ebooklib.ITEM_DOCUMENT):
        html = item.get_content().decode("utf-8", errors="ignore")
        chunks.append(re.sub(r"<[^>]+>", " ", html))  # crude tag strip — fine for summarizing
    return re.sub(r"\s+", " ", " ".join(chunks))


def _from_url(url: str) -> str:
    import trafilatura
    downloaded = trafilatura.fetch_url(url)
    if not downloaded:
        return ""
    return trafilatura.extract(downloaded) or ""
