#!/usr/bin/env python3
"""
Whisper Worker
- Watches /voice/audio/ for new audio files
- Transcribes with faster-whisper
- Updates the matching <basename>-voice.md note in /voice/
"""

import os
import re
import time
import logging
from pathlib import Path

from faster_whisper import WhisperModel
from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler

logging.basicConfig(
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    level=logging.INFO,
)
log = logging.getLogger("whisper-worker")

VOICE_DIR = Path("/voice")
AUDIO_DIR = VOICE_DIR / "audio"

AUDIO_EXTS = {".ogg", ".oga", ".mp3", ".wav", ".m4a", ".webm"}

PLACEHOLDER = "_(pending — Whisper will fill this in)_"
PENDING_RE = re.compile(r"^transcription_pending:\s*true\s*$", re.MULTILINE)
ALREADY_DONE = "transcription_pending: false"


def find_matching_note(audio_path: Path) -> Path | None:
    """Find the -voice.md note paired with this audio file by timestamp prefix."""
    base = audio_path.stem
    note = VOICE_DIR / f"{base}-voice.md"
    return note if note.exists() else None


def transcribe_and_update(model: WhisperModel, audio_path: Path) -> bool:
    """Transcribe one audio file and rewrite its paired note. Returns True on success."""
    note_path = find_matching_note(audio_path)
    if note_path is None:
        log.warning(f"no matching note for {audio_path.name}")
        return False

    content = note_path.read_text(encoding="utf-8")
    if ALREADY_DONE in content:
        log.info(f"skip — already transcribed: {note_path.name}")
        return True

    log.info(f"transcribing {audio_path.name}…")
    start = time.time()
    try:
        segments, info = model.transcribe(
            str(audio_path),
            beam_size=5,
            language="en",
            vad_filter=True,
        )
        transcript = " ".join(s.text.strip() for s in segments).strip()
    except Exception as e:
        log.error(f"transcription failed for {audio_path.name}: {e}")
        return False

    elapsed = time.time() - start
    if not transcript:
        transcript = "_(silent or unrecognized audio)_"

    new_content = content.replace(PLACEHOLDER, transcript)
    new_content = PENDING_RE.sub("transcription_pending: false", new_content)
    note_path.write_text(new_content, encoding="utf-8")

    log.info(
        f"done {audio_path.name} in {elapsed:.1f}s  "
        f"(audio {info.duration:.1f}s, transcript {len(transcript)} chars)"
    )
    return True


class AudioHandler(FileSystemEventHandler):
    def __init__(self, model: WhisperModel):
        self.model = model
        self._recently_seen: dict[str, float] = {}

    def _debounce(self, path: str) -> bool:
        """Return True if we should process this path right now."""
        now = time.time()
        last = self._recently_seen.get(path, 0)
        if now - last < 2.0:
            return False
        self._recently_seen[path] = now
        return True

    def _maybe_handle(self, src_path: str):
        path = Path(src_path)
        if path.suffix.lower() not in AUDIO_EXTS:
            return
        if not self._debounce(src_path):
            return
        # Give Syncthing / Telegram bot a moment to finish writing the file
        time.sleep(1.5)
        if not path.exists():
            return
        transcribe_and_update(self.model, path)

    def on_created(self, event):
        if not event.is_directory:
            self._maybe_handle(event.src_path)

    def on_moved(self, event):
        # Syncthing often appears as moves rather than creates
        if not event.is_directory:
            self._maybe_handle(event.dest_path)

    def on_modified(self, event):
        # Only handle modifications when the matching note still pending
        if event.is_directory:
            return
        path = Path(event.src_path)
        if path.suffix.lower() not in AUDIO_EXTS:
            return
        note = find_matching_note(path)
        if note and ALREADY_DONE not in note.read_text(encoding="utf-8"):
            self._maybe_handle(event.src_path)


def process_pending_at_startup(model: WhisperModel):
    """Scan voice/audio/ once at startup and process anything still pending."""
    if not AUDIO_DIR.exists():
        log.info("audio dir does not exist yet — nothing to catch up")
        return
    candidates = [p for p in AUDIO_DIR.iterdir() if p.suffix.lower() in AUDIO_EXTS]
    if not candidates:
        log.info("no existing audio files to catch up on")
        return
    log.info(f"startup scan: {len(candidates)} audio file(s) found")
    processed = 0
    for audio in sorted(candidates):
        note = find_matching_note(audio)
        if note is None:
            continue
        if ALREADY_DONE in note.read_text(encoding="utf-8"):
            continue
        if transcribe_and_update(model, audio):
            processed += 1
    log.info(f"startup scan: transcribed {processed} pending note(s)")


def main():
    AUDIO_DIR.mkdir(parents=True, exist_ok=True)

    model_size = os.getenv("WHISPER_MODEL", "small.en")
    model_path = os.getenv("MODEL_PATH") or None
    log.info(f"loading faster-whisper model: {model_size} (cache: {model_path or 'default'})")

    model = WhisperModel(
        model_size,
        device="cpu",
        compute_type="int8",
        download_root=model_path,
    )
    log.info("model loaded")

    process_pending_at_startup(model)

    handler = AudioHandler(model)
    observer = Observer()
    observer.schedule(handler, str(AUDIO_DIR), recursive=False)
    observer.start()
    log.info(f"watching {AUDIO_DIR} for new audio files")

    try:
        while True:
            time.sleep(60)
    except KeyboardInterrupt:
        observer.stop()
    observer.join()


if __name__ == "__main__":
    main()
