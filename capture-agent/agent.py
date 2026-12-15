"""
agent.py — the "plumbing" of the Capture Agent.

Single responsibility: clean captures. It
  1. watches  Inbox/  for new/changed .md notes,
  2. sends each note's body to brain.summarize(),
  3. writes an enriched copy to  Cleaned/  (the raw note is NEVER modified),
  4. skips notes it has already cleaned — dedup via a content hash stored in the
     cleaned note's own frontmatter, so restarts and re-scans are cheap and need
     no database.

Run modes:
  python agent.py --dry-run   # process existing notes, PRINT only, write nothing
  python agent.py --once       # process existing notes, write to Cleaned/, then exit
  python agent.py              # process existing, then keep watching (live)
"""
from __future__ import annotations

import hashlib
import logging
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import yaml
from watchdog.events import FileSystemEventHandler
from watchdog.observers import Observer

import brain
import extractors

INBOX = Path(os.environ.get("INBOX_DIR", "/inbox"))
CLEANED = Path(os.environ.get("CLEANED_DIR", "/cleaned"))
DEBOUNCE_SEC = float(os.environ.get("DEBOUNCE_SEC", "2"))

# Notes we treat as processable text. Everything else (images, audio, pdfs) is an
# *attachment* referenced from inside one of these notes, not a note itself.
NOTE_EXTS = {".md", ".txt"}
_WIKILINK = re.compile(r"\[\[([^\]|#]+)")      # [[documents/file.pdf]] -> documents/file.pdf
_URL = re.compile(r"https?://[^\s)\]]+")

# Hashes we've already tried THIS run (success or failure). Stops a note that
# keeps failing (e.g. an LLM timeout) from being retried forever by the watcher.
# Cleared on restart, so a transient failure still gets one fresh attempt next boot.
_attempted: set[str] = set()

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] capture-agent: %(message)s")
log = logging.getLogger("capture-agent")


# ---------- small pure helpers ----------

def split_frontmatter(text: str):
    """Return (frontmatter_dict, body_str). Tolerates notes with no frontmatter."""
    if text.startswith("---"):
        parts = text.split("---", 2)
        if len(parts) == 3:
            try:
                fm = yaml.safe_load(parts[1]) or {}
            except yaml.YAMLError:
                fm = {}
            return fm, parts[2].lstrip("\n")
    return {}, text


def content_hash(text: str) -> str:
    """Short, stable fingerprint of a note — our 'have I seen this?' marker."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def cleaned_path_for(raw: Path) -> Path:
    """Inbox/telegram/x.md  ->  Cleaned/telegram/x-cleaned.md (mirrors structure)."""
    rel = raw.relative_to(INBOX)
    return CLEANED / rel.with_name(rel.stem + "-cleaned.md")


def already_done(raw: Path, raw_hash: str) -> bool:
    """True if a cleaned file exists whose stored source_hash matches the raw note.

    This is our entire dedup mechanism — no SQLite, no ChromaDB. If the raw note
    is later edited, its hash changes, so it gets re-cleaned automatically.
    """
    cp = cleaned_path_for(raw)
    if not cp.exists():
        return False
    fm, _ = split_frontmatter(cp.read_text(encoding="utf-8", errors="ignore"))
    return fm.get("source_hash") == raw_hash


def build_cleaned(raw: Path, raw_text: str, raw_hash: str, ai: dict) -> str:
    """Merge the original note + AI fields into the cleaned-note markdown."""
    fm, body = split_frontmatter(raw_text)
    orig_tags = fm.get("tags") or []
    if isinstance(orig_tags, str):
        orig_tags = [orig_tags]

    new_fm = dict(fm)  # preserve everything the bot / whisper-worker wrote
    new_fm.update({
        "cleaned": True,
        "cleaned_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source_file": str(raw.relative_to(INBOX)).replace("\\", "/"),
        "source_hash": raw_hash,
        "ai_tags": ai["tags"],
        "ai_entities": ai["entities"],
        "ai_summary": ai["summary"],
        "tags": sorted(set(list(orig_tags) + ["cleaned"])),
    })

    fm_yaml = yaml.safe_dump(new_fm, sort_keys=False, allow_unicode=True).strip()
    entities_md = "\n".join(f"- {e}" for e in ai["entities"]) or "_none detected_"
    return (
        f"---\n{fm_yaml}\n---\n\n"
        f"**Raw capture:** [[{raw.stem}]]\n\n"   # Obsidian wikilink back to the source note
        f"## Summary (AI)\n{ai['summary'] or '_n/a_'}\n\n"
        f"## Entities\n{entities_md}\n\n"
        f"## Original\n{body.rstrip()}\n"
    )


def attachment_text(raw: Path, body: str) -> str:
    """Pull readable text out of files/URLs this note points at.

    The bot embeds attachments as wikilinks in the body (same pattern as the
    voice note's `[[audio/...ogg]]`), so we resolve `[[...]]` targets relative to
    the note's folder and ask extractors.py to read them. Audio/images are skipped
    (audio is already transcribed; images await a vision model). Also grabs the
    first URL in a link-note. Returns "" when there's nothing extra to read.
    """
    chunks: list[str] = []
    seen: set[str] = set()

    for rel in _WIKILINK.findall(body):
        rel = rel.strip()
        if rel in seen:
            continue
        seen.add(rel)
        target = (raw.parent / rel).resolve()
        if target.suffix.lower() in extractors.SKIP_EXTS:
            continue
        text = extractors.extract_text(target)
        if text:
            log.info("  + read attachment: %s (%d chars)", rel, len(text))
            chunks.append(f"[attached file: {rel}]\n{text}")

    urls = _URL.findall(body)
    if urls:
        text = extractors.extract_text(urls[0])
        if text:
            log.info("  + read linked page: %s (%d chars)", urls[0], len(text))
            chunks.append(f"[linked page: {urls[0]}]\n{text}")

    return "\n\n".join(chunks)


# ---------- one unit of work ----------

def process_one(raw: Path, *, dry_run: bool = False) -> bool:
    """Clean a single note. Returns True if it produced (or would produce) output."""
    if raw.suffix.lower() not in NOTE_EXTS or raw.name.endswith("-cleaned.md"):
        return False
    try:
        raw_text = raw.read_text(encoding="utf-8", errors="ignore")
    except OSError as e:
        log.warning("cannot read %s: %s", raw, e)
        return False

    raw_hash = content_hash(raw_text)
    if already_done(raw, raw_hash):
        log.info("skip (already cleaned): %s", raw.name)
        return False
    if raw_hash in _attempted:
        log.info("skip (already attempted this run): %s", raw.name)
        return False
    _attempted.add(raw_hash)  # mark BEFORE the slow LLM call so retries can't pile up

    _, body = split_frontmatter(raw_text)
    # Read any attached document/URL the note points at, so the LLM sees its
    # contents — not just the note's metadata. (PDF/docx/epub/txt/URL.)
    extra = attachment_text(raw, body)
    content = f"{body}\n\n{extra}" if extra else body

    log.info("cleaning: %s", raw.name)
    try:
        ai = brain.summarize(content)
    except Exception as e:  # noqa: BLE001 - one bad note must never kill the loop
        log.warning("LLM failed on %s: %s", raw.name, e)
        return False

    out = build_cleaned(raw, raw_text, raw_hash, ai)
    cp = cleaned_path_for(raw)
    if dry_run:
        log.info("[dry-run] would write %s:\n%s", cp, out)
        return True
    cp.parent.mkdir(parents=True, exist_ok=True)
    cp.write_text(out, encoding="utf-8")
    log.info("wrote: %s  (tags=%s)", cp.relative_to(CLEANED), ", ".join(ai["tags"]))
    return True


def scan_all(*, dry_run: bool = False) -> int:
    n = 0
    notes = sorted(p for p in INBOX.rglob("*") if p.suffix.lower() in NOTE_EXTS)
    for raw in notes:
        if process_one(raw, dry_run=dry_run):
            n += 1
    return n


# ---------- the live watcher ----------

class NoteHandler(FileSystemEventHandler):
    """Debounced: a wave of writes to one file triggers a single process_one."""

    def __init__(self):
        self._last: dict[str, float] = {}

    def _maybe(self, path_str: str):
        p = Path(path_str)
        if p.suffix.lower() not in NOTE_EXTS or p.name.endswith("-cleaned.md"):
            return
        now = time.time()
        if now - self._last.get(path_str, 0) < DEBOUNCE_SEC:
            return
        self._last[path_str] = now
        time.sleep(DEBOUNCE_SEC)  # let the writer (bot/syncthing) finish flushing
        process_one(p)

    def on_created(self, event):
        if not event.is_directory:
            self._maybe(event.src_path)

    def on_modified(self, event):
        if not event.is_directory:
            self._maybe(event.src_path)

    def on_moved(self, event):
        if not event.is_directory:
            self._maybe(event.dest_path)


def main():
    once = "--once" in sys.argv
    dry = "--dry-run" in sys.argv

    if not brain.health():
        log.warning("Ollama not reachable / model missing at %s (model=%s) — "
                    "is the ollama stack up?", brain.OLLAMA_URL, brain.MODEL)

    CLEANED.mkdir(parents=True, exist_ok=True)
    log.info("startup scan of %s ...", INBOX)
    done = scan_all(dry_run=dry)
    log.info("startup scan: %d note(s) %s", done, "previewed" if dry else "cleaned")

    if once or dry:
        return  # batch / dry-run modes stop here

    obs = Observer()
    obs.schedule(NoteHandler(), str(INBOX), recursive=True)
    obs.start()
    log.info("watching %s for new notes", INBOX)
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        obs.stop()
    obs.join()


if __name__ == "__main__":
    main()
