#!/usr/bin/env python3
"""
Diarization-only pass. Reads an existing transcript (no speaker labels) and
runs pyannote 3.1 on the source audio to attach speakers. Skips the expensive
transcription step because the input transcript is already large-v3 quality.
"""

import os
import re
import sys
import time
import logging
import subprocess
from pathlib import Path
from datetime import datetime

import requests
import torch
from pyannote.audio import Pipeline as PyannotePipeline

logging.basicConfig(
    format="%(asctime)s [%(levelname)s] %(message)s",
    level=logging.INFO,
)
log = logging.getLogger("diarize-only")

SOURCE_AUDIO  = Path("/input/agency/2026-09-17 15-34-35.mkv")
SOURCE_TEXT   = Path("/input/agency/transcript last metting.md")
SECONDBRAIN_OUT = Path("/output/secondbrain")
SHARED_OUT      = Path("/output/shared")

HF_TOKEN     = os.getenv("HF_TOKEN")
OLLAMA_URL   = os.getenv("OLLAMA_URL", "http://host.docker.internal:11434").rstrip("/")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2:3b")
DEVICE       = "cpu"

TS_RE = re.compile(r"^`\[(\d+):(\d+):(\d+)\.(\d+)\]`\s*(.*)$")


def _ts(seconds: float) -> str:
    s = int(seconds)
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{sec:02d}" if h else f"{m:02d}:{sec:02d}"


def parse_transcript(path: Path):
    segs = []
    for line in path.read_text(encoding="utf-8").splitlines():
        m = TS_RE.match(line.strip())
        if not m:
            continue
        h, mm, s, ms, text = m.groups()
        start = int(h) * 3600 + int(mm) * 60 + int(s) + int(ms) / 1000.0
        text = text.strip()
        if text:
            segs.append({"start": start, "text": text})
    for i, seg in enumerate(segs):
        seg["end"] = segs[i + 1]["start"] if i + 1 < len(segs) else seg["start"] + 3.0
    log.info(f"parsed {len(segs)} segments from {path.name}")
    return segs


def ensure_wav(audio_path: Path) -> Path:
    """pyannote's torchaudio backend can't read duration from mkv containers.
    Convert to a 16 kHz mono wav on first use."""
    if audio_path.suffix.lower() == ".wav":
        return audio_path
    wav_path = Path("/tmp") / (audio_path.stem + ".wav")
    if wav_path.exists() and wav_path.stat().st_size > 0:
        log.info(f"reusing existing {wav_path}")
        return wav_path
    log.info(f"converting {audio_path.name} → wav (16kHz mono) via ffmpeg")
    t0 = time.time()
    subprocess.run(
        ["ffmpeg", "-y", "-i", str(audio_path),
         "-ac", "1", "-ar", "16000", "-vn", str(wav_path)],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    log.info(f"ffmpeg done: {wav_path.stat().st_size/1e6:.0f} MB, wall {time.time()-t0:.0f}s")
    return wav_path


def diarize(audio_path: Path):
    if not HF_TOKEN:
        log.error("HF_TOKEN required for diarization")
        sys.exit(1)
    wav_path = ensure_wav(audio_path)
    log.info("loading pyannote diarization pipeline")
    pipe = PyannotePipeline.from_pretrained(
        "pyannote/speaker-diarization-3.1",
        token=HF_TOKEN,
    )
    pipe.to(torch.device(DEVICE))
    log.info(f"running diarization on {wav_path.name} (~40-60 min for 75-min audio)")
    t0 = time.time()
    diarization = pipe(str(wav_path))
    annotation = getattr(diarization, "speaker_diarization", diarization)
    turns = [
        (turn.start, turn.end, speaker)
        for turn, _, speaker in annotation.itertracks(yield_label=True)
    ]
    log.info(f"diarization done: {len(turns)} turns, wall {time.time() - t0:.0f}s")
    return turns


def attach_speakers(segments, turns):
    for seg in segments:
        best_spk, best_overlap = None, 0.0
        for t_start, t_end, spk in turns:
            overlap = max(0.0, min(seg["end"], t_end) - max(seg["start"], t_start))
            if overlap > best_overlap:
                best_overlap, best_spk = overlap, spk
        seg["speaker"] = best_spk or "Unknown"


def render_body(segments):
    lines, buf_ts, buf_spk, buf_txt = [], None, None, []
    for seg in segments:
        text = seg["text"]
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
    if not SOURCE_AUDIO.exists():
        log.error(f"audio not found: {SOURCE_AUDIO}")
        sys.exit(1)
    if not SOURCE_TEXT.exists():
        log.error(f"transcript not found: {SOURCE_TEXT}")
        sys.exit(1)

    segments = parse_transcript(SOURCE_TEXT)
    turns = diarize(SOURCE_AUDIO)
    attach_speakers(segments, turns)

    m = re.search(r"(20\d{2})[-_ ](\d{2})[-_ ](\d{2})", SOURCE_AUDIO.stem)
    date = f"{m.group(1)}-{m.group(2)}-{m.group(3)}" if m else datetime.now().strftime("%Y-%m-%d")
    title_text = " ".join(s["text"] for s in segments[:120])[:3000]
    slug = generate_title(title_text) or re.sub(r"[^a-z0-9]+", "-", SOURCE_AUDIO.stem.lower()).strip("-")
    display_title = slug.replace("-", " ").title()
    fname = f"{date}-{slug}.md"

    SECONDBRAIN_OUT.mkdir(parents=True, exist_ok=True)
    SHARED_OUT.mkdir(parents=True, exist_ok=True)

    body = render_body(segments)
    speakers = sorted({s.get("speaker", "") for s in segments} - {""})

    sb = (
        f"---\n"
        f"type: meeting-transcript\n"
        f"date: {date}\n"
        f"source: {SOURCE_AUDIO.name}\n"
        f"language: English\n"
        f"language_code: en\n"
        f"diarized: true\n"
        f"translated: false\n"
        f"speakers: [{', '.join(speakers)}]\n"
        f"tags: [meeting, transcript]\n"
        f"---\n\n"
        f"# {display_title} — {date}\n\n"
        f"{body}\n"
    )
    (SECONDBRAIN_OUT / fname).write_text(sb, encoding="utf-8")

    date_pretty = datetime.strptime(date, "%Y-%m-%d").strftime("%B %d, %Y")
    head = [
        f"# {display_title}",
        f"**Date:** {date_pretty}",
        f"**File:** {SOURCE_AUDIO.name}",
        f"**Language:** English",
        f"**Speakers:** {', '.join(speakers)}",
        "", "---", "",
    ]
    shared = "\n".join(head) + "\n" + body + "\n"
    (SHARED_OUT / fname).write_text(shared, encoding="utf-8")

    log.info(f"wrote: {fname}")
    print(f"OUT_FILENAME={fname}")
    print(f"OUT_SEGMENTS={len(segments)}")
    print(f"OUT_SPEAKERS={len(speakers)}")


if __name__ == "__main__":
    main()
