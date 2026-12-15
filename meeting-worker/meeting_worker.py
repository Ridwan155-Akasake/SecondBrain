#!/usr/bin/env python3
"""
Meeting Worker
- Watches two drop zones: /input/personal and /input/agency
- Accepts video (.mp4 .mkv .mov .avi) and audio (.mp3 .wav .m4a .ogg .flac)
- Transcribes with WhisperX medium multilingual (auto language detection)
- Diarizes speakers when HF_TOKEN env var is set (requires pyannote access)
- Optionally translates non-English audio to English (TRANSLATE=true, second WhisperX pass)
- Names output files by asking Ollama for a short 4-6 word title
- Writes dual output:
    /output/secondbrain  → Obsidian markdown with frontmatter
    /output/shared       → clean readable markdown for Filebrowser sharing
- Moves processed files to a processed/ subfolder in each drop zone
"""

import os
import re
import time
import logging
from pathlib import Path
from datetime import datetime

import requests
import torch
import pandas as pd
import whisperx
from pyannote.audio import Pipeline as PyannotePipeline
from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler

logging.basicConfig(
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    level=logging.INFO,
)
log = logging.getLogger("meeting-worker")

PERSONAL_DROP   = Path("/input/personal")
AGENCY_DROP     = Path("/input/agency")
SECONDBRAIN_OUT = Path("/output/secondbrain")
SHARED_OUT      = Path("/output/shared")

MEDIA_EXTS = {
    ".mp4", ".mkv", ".mov", ".avi",           # video
    ".mp3", ".wav", ".m4a", ".ogg",           # audio
    ".flac", ".webm", ".oga",
}

MODEL_SIZE   = os.getenv("WHISPER_MODEL", "medium")
HF_TOKEN     = os.getenv("HF_TOKEN")
OLLAMA_URL   = os.getenv("OLLAMA_URL", "").rstrip("/")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2:3b")
TRANSLATE    = os.getenv("TRANSLATE", "false").lower() in ("true", "1", "yes")
DEVICE       = "cpu"
COMPUTE_TYPE = "int8"
BATCH_SIZE   = 1    # CPU-safe; raise to 8+ if GPU is ever added


# ─────────────────────────────────────────────────────────────────────────────
# Formatting helpers
# ─────────────────────────────────────────────────────────────────────────────

def _ts(seconds: float) -> str:
    s = int(seconds)
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{sec:02d}" if h else f"{m:02d}:{sec:02d}"


def _language_label(code: str) -> str:
    labels = {
        "bn": "Bengali", "en": "English", "hi": "Hindi",
        "ar": "Arabic",  "fr": "French",  "de": "German",
        "es": "Spanish", "zh": "Chinese",
    }
    return labels.get(code, code.upper())


def _collapse_duplicates(text: str) -> str:
    """Collapse immediate word/phrase repeats within a segment.

    Whisper hallucinates on silence/noise, producing runs like
    ``Okay? Okay? Okay?`` × 26. This shortens them cosmetically.
    """
    words = text.split()
    if len(words) < 3:
        return text
    for phrase_len in range(min(6, len(words) // 2), 0, -1):
        first = words[:phrase_len]
        joined_first = " ".join(first)
        count = 1
        i = phrase_len
        while i + phrase_len <= len(words) and words[i:i + phrase_len] == first:
            count += 1
            i += phrase_len
        if count >= 3 and i == len(words):
            return f"{joined_first} ×{count}"
    return text


def _iter_segments(segments: list):
    """Yield (start_seconds, speaker_or_None, cleaned_text) per useful chunk.

    When diarized, consecutive segments from the same speaker are joined into
    one paragraph under a single timestamp+speaker header.
    """
    diarized = any(s.get("speaker") for s in segments)

    if not diarized:
        for seg in segments:
            text = _collapse_duplicates(seg.get("text", "").strip())
            if text:
                yield seg.get("start", 0), None, text
        return

    buf_ts, buf_spk, buf_txt = None, None, []
    for seg in segments:
        text = _collapse_duplicates(seg.get("text", "").strip())
        if not text:
            continue
        spk = seg.get("speaker") or "Unknown"
        start = seg.get("start", 0)
        if spk == buf_spk:
            buf_txt.append(text)
        else:
            if buf_txt:
                yield buf_ts, buf_spk, " ".join(buf_txt)
            buf_ts, buf_spk, buf_txt = start, spk, [text]
    if buf_txt:
        yield buf_ts, buf_spk, " ".join(buf_txt)


def _render_body(segments: list) -> str:
    """Render transcript body — grouped when diarized, flat when not."""
    lines = []
    for start, spk, text in _iter_segments(segments):
        ts = _ts(start)
        if spk:
            lines.append(f"\n**[{ts}] {spk}:**")
            lines.append(text)
        else:
            lines.append(f"[{ts}] {text}")
    return "\n".join(lines).lstrip()


# ─────────────────────────────────────────────────────────────────────────────
# Ollama-generated title
# ─────────────────────────────────────────────────────────────────────────────

_DATE_RE = re.compile(r"(20\d{2})[-_](\d{2})[-_](\d{2})|(20\d{2})(\d{2})(\d{2})")


def _slugify(s: str, maxlen: int = 45) -> str:
    s = s.lower().strip()
    s = re.sub(r"[^a-z0-9\s\-]", "", s)
    s = re.sub(r"\s+", "-", s).strip("-")
    return s[:maxlen].rstrip("-")


def _source_date(source_path: Path, fallback: str) -> str:
    """Try to pull a YYYY-MM-DD out of the source filename; else fallback."""
    m = _DATE_RE.search(source_path.stem)
    if m:
        y = m.group(1) or m.group(4)
        mo = m.group(2) or m.group(5)
        d = m.group(3) or m.group(6)
        return f"{y}-{mo}-{d}"
    return fallback


def _title_source_text(segments: list, translated_segments: list | None) -> str:
    """Pick the best text to feed to Ollama for titling.

    Prefer the English translation when available (title prompt is in English),
    else the original. Trim to ~500 words.
    """
    src = translated_segments if translated_segments else segments
    words = []
    for start, _spk, text in _iter_segments(src):
        words.extend(text.split())
        if len(words) >= 500:
            break
    return " ".join(words[:500])


def _generate_title(text: str) -> str | None:
    """Ask Ollama for a 4-6 word English title. Return slug or None."""
    if not OLLAMA_URL or not text.strip():
        return None
    prompt = (
        "Give a short 4-6 word English title for this meeting transcript. "
        "Return only the title. No quotes, no punctuation, no explanation.\n\n"
        f"Transcript:\n{text}"
    )
    try:
        r = requests.post(
            f"{OLLAMA_URL}/api/generate",
            json={
                "model": OLLAMA_MODEL,
                "prompt": prompt,
                "stream": False,
                "options": {"temperature": 0.3, "num_predict": 30},
            },
            timeout=180,
        )
        r.raise_for_status()
        title = r.json().get("response", "").strip().strip('"\'.:*_ \n')
        title = title.splitlines()[0].strip() if title else ""
        slug = _slugify(title)
        return slug or None
    except Exception as e:
        log.warning(f"  title generation failed ({e})")
        return None


# ─────────────────────────────────────────────────────────────────────────────
# Output formatters
# ─────────────────────────────────────────────────────────────────────────────

def format_secondbrain(
    segments: list,
    translated_segments: list | None,
    title: str,
    source_path: Path,
    date: str,
    language: str,
) -> str:
    diarized = any(s.get("speaker") for s in segments)
    lang_label = _language_label(language)

    speakers_line = ""
    if diarized:
        speakers = sorted({s.get("speaker", "") for s in segments} - {""})
        speakers_line = f"speakers: [{', '.join(speakers)}]\n"

    header = (
        f"---\n"
        f"type: meeting-transcript\n"
        f"date: {date}\n"
        f"source: {source_path.name}\n"
        f"language: {lang_label}\n"
        f"language_code: {language}\n"
        f"diarized: {'true' if diarized else 'false'}\n"
        f"translated: {'true' if translated_segments else 'false'}\n"
        f"{speakers_line}"
        f"tags: [meeting, transcript]\n"
        f"---\n\n"
        f"# {title} — {date}\n\n"
    )

    body = _render_body(segments)
    out = header + body + "\n"
    if translated_segments:
        out += "\n## English Translation\n\n" + _render_body(translated_segments) + "\n"
    return out


def format_shared(
    segments: list,
    translated_segments: list | None,
    title: str,
    source_path: Path,
    date: str,
    language: str,
) -> str:
    diarized = any(s.get("speaker") for s in segments)
    lang_label = _language_label(language)
    date_pretty = datetime.strptime(date, "%Y-%m-%d").strftime("%B %d, %Y")

    head = [
        f"# {title}",
        f"**Date:** {date_pretty}",
        f"**File:** {source_path.name}",
        f"**Language:** {lang_label}",
    ]
    if diarized:
        speakers = sorted({s.get("speaker", "") for s in segments} - {""})
        head.append(f"**Speakers:** {', '.join(speakers)}")
    head += ["", "---", ""]

    out = "\n".join(head) + "\n" + _render_body(segments) + "\n"
    if translated_segments:
        out += "\n## English Translation\n\n" + _render_body(translated_segments) + "\n"
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Core worker
# ─────────────────────────────────────────────────────────────────────────────

class MeetingWorker:
    def __init__(self):
        log.info(f"Loading WhisperX model: {MODEL_SIZE}  device={DEVICE}  compute={COMPUTE_TYPE}")
        self.model = whisperx.load_model(MODEL_SIZE, DEVICE, compute_type=COMPUTE_TYPE)
        log.info("Transcription model ready")

        self._align_cache: dict = {}  # language_code → (align_model, metadata)

        self._diarize_model = None
        if HF_TOKEN:
            log.info("HF_TOKEN found — loading diarization pipeline")
            try:
                self._diarize_model = PyannotePipeline.from_pretrained(
                    "pyannote/speaker-diarization-3.1",
                    token=HF_TOKEN,
                )
                self._diarize_model.to(torch.device(DEVICE))
                log.info("Diarization pipeline ready")
            except Exception as e:
                log.warning(f"Diarization pipeline failed to load ({e}) — running without speaker labels")
        else:
            log.info("No HF_TOKEN set — transcription only (add HF_TOKEN to docker-compose.yml to enable speakers)")

        if OLLAMA_URL:
            log.info(f"Ollama titles enabled — {OLLAMA_URL}  model={OLLAMA_MODEL}")
        else:
            log.info("OLLAMA_URL not set — titles will fall back to source filename")

        log.info(f"Translation second-pass: {'ON' if TRANSLATE else 'OFF'}")

        for d in (SECONDBRAIN_OUT, SHARED_OUT, PERSONAL_DROP, AGENCY_DROP):
            d.mkdir(parents=True, exist_ok=True)
        (PERSONAL_DROP / "processed").mkdir(exist_ok=True)
        (AGENCY_DROP / "processed").mkdir(exist_ok=True)

    def _align(self, segments: list, audio, language: str) -> list:
        if language not in self._align_cache:
            try:
                log.info(f"Loading alignment model for: {language}")
                model_a, metadata = whisperx.load_align_model(
                    language_code=language, device=DEVICE
                )
                self._align_cache[language] = (model_a, metadata)
            except Exception as e:
                log.warning(f"No alignment model for '{language}' ({e}) — using segment timestamps")
                return segments
        model_a, metadata = self._align_cache[language]
        try:
            aligned = whisperx.align(
                segments, model_a, metadata, audio, DEVICE,
                return_char_alignments=False,
            )
            return aligned.get("segments", segments)
        except Exception as e:
            log.warning(f"Alignment failed ({e}) — using segment timestamps")
            return segments

    def _diarize(self, audio, segments: list) -> list:
        if not self._diarize_model:
            return segments
        try:
            waveform = torch.from_numpy(audio).unsqueeze(0)
            diarization = self._diarize_model({"waveform": waveform, "sample_rate": 16000})
            # pyannote-audio 4.x wraps the Annotation in a DiarizeOutput dataclass;
            # older versions returned an Annotation directly.
            annotation = getattr(diarization, "speaker_diarization", diarization)
            diarize_df = pd.DataFrame([
                {"start": turn.start, "end": turn.end, "speaker": speaker}
                for turn, _, speaker in annotation.itertracks(yield_label=True)
            ])
            aligned_result = {"segments": segments, "word_segments": []}
            merged = whisperx.assign_word_speakers(diarize_df, aligned_result)
            log.info("  diarization applied")
            return merged.get("segments", segments)
        except Exception as e:
            log.warning(f"  diarization failed ({e})")
            return segments

    def _translate(self, audio, language: str) -> list | None:
        """Second WhisperX pass with task=translate. English-only output.
        Skip if source is already English or translation disabled.
        """
        if not TRANSLATE or language == "en":
            return None
        try:
            t0 = time.time()
            log.info("  translation pass (task=translate)")
            raw = self.model.transcribe(audio, batch_size=BATCH_SIZE, task="translate")
            segs = raw.get("segments", [])
            log.info(f"  translation done ({len(segs)} segments, {time.time()-t0:.0f}s)")
            return segs
        except Exception as e:
            log.warning(f"  translation failed ({e})")
            return None

    def process(self, media_path: Path) -> bool:
        log.info(f"→ {media_path.name}")
        t0 = time.time()

        try:
            audio = whisperx.load_audio(str(media_path))

            raw = self.model.transcribe(audio, batch_size=BATCH_SIZE)
            language = raw.get("language", "unknown")
            segments = raw.get("segments", [])
            log.info(f"  language={language}  segments={len(segments)}")

            segments = self._align(segments, audio, language)
            segments = self._diarize(audio, segments)
            translated = self._translate(audio, language)

            # Filename: date + LLM title (or fallback stem)
            processing_date = datetime.now().strftime("%Y-%m-%d")
            date = _source_date(media_path, processing_date)
            title_text = _title_source_text(segments, translated)
            slug = _generate_title(title_text)
            display_title = slug.replace("-", " ").title() if slug else media_path.stem
            if not slug:
                slug = _slugify(media_path.stem)
            fname = f"{date}-{slug}.md"

            SECONDBRAIN_OUT.mkdir(parents=True, exist_ok=True)
            SHARED_OUT.mkdir(parents=True, exist_ok=True)

            (SECONDBRAIN_OUT / fname).write_text(
                format_secondbrain(segments, translated, display_title, media_path, date, language),
                encoding="utf-8",
            )
            (SHARED_OUT / fname).write_text(
                format_shared(segments, translated, display_title, media_path, date, language),
                encoding="utf-8",
            )

            # Move to processed/ so drop zone stays clean
            done_dir = media_path.parent / "processed"
            done_dir.mkdir(exist_ok=True)
            media_path.rename(done_dir / media_path.name)

            elapsed = time.time() - t0
            log.info(f"✓ {fname}  ({elapsed:.0f}s)")
            return True

        except Exception as e:
            log.error(f"Failed: {media_path.name} — {e}", exc_info=True)
            return False


# ─────────────────────────────────────────────────────────────────────────────
# Watchdog
# ─────────────────────────────────────────────────────────────────────────────

class DropZoneHandler(FileSystemEventHandler):
    def __init__(self, worker: MeetingWorker):
        self.worker = worker
        self._seen: dict[str, float] = {}

    def _debounce(self, path: str) -> bool:
        now = time.time()
        if now - self._seen.get(path, 0) < 5.0:
            return False
        self._seen[path] = now
        return True

    def _handle(self, src: str):
        path = Path(src)
        if path.parent.name == "processed":
            return
        if path.suffix.lower() not in MEDIA_EXTS:
            return
        if not self._debounce(src):
            return
        # Wait for large video files to finish writing
        time.sleep(5)
        if path.exists():
            self.worker.process(path)

    def on_created(self, event):
        if not event.is_directory:
            self._handle(event.src_path)

    def on_moved(self, event):
        if not event.is_directory:
            self._handle(event.dest_path)


def startup_scan(worker: MeetingWorker):
    for drop in (PERSONAL_DROP, AGENCY_DROP):
        if not drop.exists():
            continue
        files = [
            p for p in drop.iterdir()
            if p.is_file() and p.suffix.lower() in MEDIA_EXTS
        ]
        if files:
            log.info(f"Startup scan: {len(files)} file(s) in {drop}")
        for f in sorted(files):
            worker.process(f)


def main():
    worker = MeetingWorker()
    startup_scan(worker)

    handler = DropZoneHandler(worker)
    observer = Observer()
    observer.schedule(handler, str(PERSONAL_DROP), recursive=False)
    observer.schedule(handler, str(AGENCY_DROP), recursive=False)
    observer.start()

    log.info(f"Watching:")
    log.info(f"  personal: {PERSONAL_DROP}")
    log.info(f"  agency:   {AGENCY_DROP}")
    log.info(f"Output:")
    log.info(f"  SecondBrain: {SECONDBRAIN_OUT}")
    log.info(f"  Shared:      {SHARED_OUT}")

    try:
        while True:
            time.sleep(60)
    except KeyboardInterrupt:
        observer.stop()
    observer.join()


if __name__ == "__main__":
    main()
