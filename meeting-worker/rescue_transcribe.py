#!/usr/bin/env python3
"""
Rescue transcription script — bypasses WhisperX VAD chunking bug that
truncated the 2026-09-17 meeting to 4 minutes.

Uses faster-whisper directly (medium int8) with beam search and no external
VAD filter — its own internal 30s windowing covers the full audio.
Diarization via pyannote-audio 3.1 (same as meeting-worker).
Output format matches meeting_worker.format_secondbrain / format_shared.
"""

import os
import re
import sys
import time
import logging
from pathlib import Path
from datetime import datetime

import requests
import torch
from faster_whisper import WhisperModel, BatchedInferencePipeline
from pyannote.audio import Pipeline as PyannotePipeline

logging.basicConfig(
    format="%(asctime)s [%(levelname)s] %(message)s",
    level=logging.INFO,
)
log = logging.getLogger("rescue")

SOURCE          = Path("/input/agency/2026-09-17 15-34-35.mkv")
SECONDBRAIN_OUT = Path("/output/secondbrain")
SHARED_OUT      = Path("/output/shared")

MODEL_SIZE   = "medium"
HF_TOKEN     = os.getenv("HF_TOKEN")
OLLAMA_URL   = os.getenv("OLLAMA_URL", "http://host.docker.internal:11434").rstrip("/")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2:3b")
DEVICE       = "cpu"
COMPUTE_TYPE = "int8"


def _ts(seconds: float) -> str:
    s = int(seconds)
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{sec:02d}" if h else f"{m:02d}:{sec:02d}"


def _collapse_duplicates(text: str) -> str:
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


def transcribe_full(audio_path: Path):
    log.info(f"loading faster-whisper {MODEL_SIZE} {COMPUTE_TYPE} on {DEVICE}")
    model = WhisperModel(
        MODEL_SIZE,
        device=DEVICE,
        compute_type=COMPUTE_TYPE,
        download_root="/app/models",
    )
    pipeline = BatchedInferencePipeline(model=model)
    log.info("model ready — starting BATCHED transcription (batch_size=8, Silero VAD)")
    t0 = time.time()
    segments_iter, info = pipeline.transcribe(
        str(audio_path),
        batch_size=8,
        beam_size=5,
        language="en",
        vad_filter=True,                                   # Silero VAD (not the buggy WhisperX pyannote one)
        vad_parameters={"min_silence_duration_ms": 500,    # loose enough to catch all speech
                        "speech_pad_ms": 400},
        condition_on_previous_text=False,
    )
    segments = []
    for i, seg in enumerate(segments_iter):
        segments.append({
            "start": seg.start,
            "end": seg.end,
            "text": seg.text.strip(),
        })
        if (i + 1) % 25 == 0:
            log.info(f"  … segment {i+1}  t={seg.end:.0f}s  ({time.time()-t0:.0f}s elapsed)")
    log.info(f"transcription done: {len(segments)} segments, "
             f"audio {info.duration:.0f}s, wall {time.time()-t0:.0f}s")
    return segments, info


def diarize(audio_path: Path):
    if not HF_TOKEN:
        log.warning("no HF_TOKEN — skipping diarization")
        return None
    log.info("loading pyannote diarization pipeline")
    pipe = PyannotePipeline.from_pretrained(
        "pyannote/speaker-diarization-3.1",
        token=HF_TOKEN,
    )
    pipe.to(torch.device(DEVICE))
    log.info("running diarization (extra pass over audio)")
    t0 = time.time()
    diarization = pipe(str(audio_path))
    annotation = getattr(diarization, "speaker_diarization", diarization)
    turns = [
        (turn.start, turn.end, speaker)
        for turn, _, speaker in annotation.itertracks(yield_label=True)
    ]
    log.info(f"diarization done: {len(turns)} turns, wall {time.time()-t0:.0f}s")
    return turns


def attach_speakers(segments, turns):
    if not turns:
        return
    for seg in segments:
        best_spk, best_overlap = None, 0.0
        for t_start, t_end, spk in turns:
            overlap = max(0.0, min(seg["end"], t_end) - max(seg["start"], t_start))
            if overlap > best_overlap:
                best_overlap, best_spk = overlap, spk
        seg["speaker"] = best_spk or "Unknown"


def render_body(segments):
    diarized = any(s.get("speaker") for s in segments)
    lines, buf_ts, buf_spk, buf_txt = [], None, None, []
    for seg in segments:
        text = _collapse_duplicates(seg["text"])
        if not text:
            continue
        if not diarized:
            lines.append(f"[{_ts(seg['start'])}] {text}")
            continue
        spk = seg.get("speaker") or "Unknown"
        if spk == buf_spk:
            buf_txt.append(text)
        else:
            if buf_txt:
                lines.append(f"\n**[{_ts(buf_ts)}] {buf_spk}:**")
                lines.append(" ".join(buf_txt))
            buf_ts, buf_spk, buf_txt = seg["start"], spk, [text]
    if buf_txt:
        lines.append(f"\n**[{_ts(buf_ts)}] {buf_spk}:**")
        lines.append(" ".join(buf_txt))
    return "\n".join(lines).lstrip()


def generate_title(text: str) -> str | None:
    if not text.strip():
        return None
    prompt = (
        "Give a short 4-6 word English title for this meeting transcript. "
        "Return only the title. No quotes, no punctuation, no explanation.\n\n"
        f"Transcript:\n{text[:3000]}"
    )
    try:
        r = requests.post(
            f"{OLLAMA_URL}/api/generate",
            json={"model": OLLAMA_MODEL, "prompt": prompt, "stream": False,
                  "options": {"temperature": 0.3, "num_predict": 30}},
            timeout=180,
        )
        r.raise_for_status()
        title = r.json().get("response", "").strip().strip('"\'.:*_ \n')
        title = title.splitlines()[0].strip() if title else ""
        slug = re.sub(r"[^a-z0-9\s\-]", "", title.lower())
        slug = re.sub(r"\s+", "-", slug).strip("-")[:45].rstrip("-")
        return slug or None
    except Exception as e:
        log.warning(f"title generation failed ({e})")
        return None


def main():
    if not SOURCE.exists():
        log.error(f"source not found: {SOURCE}")
        sys.exit(1)

    segments, info = transcribe_full(SOURCE)
    turns = diarize(SOURCE)
    attach_speakers(segments, turns)

    diarized = any(s.get("speaker") for s in segments)
    language = info.language or "en"

    # Filename
    m = re.search(r"(20\d{2})[-_ ](\d{2})[-_ ](\d{2})", SOURCE.stem)
    date = f"{m.group(1)}-{m.group(2)}-{m.group(3)}" if m else datetime.now().strftime("%Y-%m-%d")
    title_text = " ".join(s["text"] for s in segments[:120])[:3000]
    slug = generate_title(title_text) or re.sub(r"[^a-z0-9]+", "-", SOURCE.stem.lower()).strip("-")
    display_title = slug.replace("-", " ").title()
    fname = f"{date}-{slug}.md"

    SECONDBRAIN_OUT.mkdir(parents=True, exist_ok=True)
    SHARED_OUT.mkdir(parents=True, exist_ok=True)

    body = render_body(segments)
    speakers = sorted({s.get("speaker", "") for s in segments} - {""})

    # SecondBrain (Obsidian frontmatter)
    sb = (
        f"---\n"
        f"type: meeting-transcript\n"
        f"date: {date}\n"
        f"source: {SOURCE.name}\n"
        f"language: English\n"
        f"language_code: {language}\n"
        f"diarized: {'true' if diarized else 'false'}\n"
        f"translated: false\n"
        + (f"speakers: [{', '.join(speakers)}]\n" if diarized else "")
        + f"tags: [meeting, transcript]\n"
        f"---\n\n"
        f"# {display_title} — {date}\n\n"
        f"{body}\n"
    )
    (SECONDBRAIN_OUT / fname).write_text(sb, encoding="utf-8")

    # Shared (human-readable)
    date_pretty = datetime.strptime(date, "%Y-%m-%d").strftime("%B %d, %Y")
    head = [
        f"# {display_title}",
        f"**Date:** {date_pretty}",
        f"**File:** {SOURCE.name}",
        f"**Language:** English",
    ]
    if diarized:
        head.append(f"**Speakers:** {', '.join(speakers)}")
    head += ["", "---", ""]
    shared = "\n".join(head) + "\n" + body + "\n"
    (SHARED_OUT / fname).write_text(shared, encoding="utf-8")

    log.info(f"wrote: {fname}")
    print(f"OUT_FILENAME={fname}")
    print(f"OUT_DURATION={info.duration:.0f}")
    print(f"OUT_SEGMENTS={len(segments)}")
    print(f"OUT_SPEAKERS={len(speakers) if diarized else 0}")


if __name__ == "__main__":
    main()
