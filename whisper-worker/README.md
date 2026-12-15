---
tags: [second-brain]
---

# Whisper Worker

Background service that transcribes voice notes captured by the Telegram bot.

## How it works

```mermaid
flowchart LR
    A[Telegram bot writes<br/>audio + placeholder .md] --> B[watchdog observer<br/>fires on new .ogg]
    B --> C[faster-whisper<br/>small.en, CPU]
    C --> D[Update matching<br/>YYYY-MM-DD-HHMMSS-voice.md]
    D -->|Syncthing| E[Visible on Windows]
```

1. Watches `/voice/audio/` for new audio files (`.ogg`, `.mp3`, `.wav`, `.m4a`, `.webm`, `.oga`)
2. Transcribes with faster-whisper (`small.en` model, CPU, int8 compute)
3. Locates the paired `<basename>-voice.md` note in `/voice/`
4. Replaces `_(pending — Whisper will fill this in)_` with the transcript
5. Flips frontmatter `transcription_pending: true` → `false`

A startup pass also catches up any **previously captured** voice notes whose transcription was never done — so any voice notes you've already sent via Telegram will be transcribed the first time this service runs.

## Deploy on Kali

```bash
cd ~/SecondBrain/whisper-worker
docker compose up -d --build
docker logs -f whisper-worker
```

First build:
- Pulls `python:3.12-slim` (~50 MB)
- Installs ffmpeg (~80 MB)
- pip installs faster-whisper + watchdog
- **Downloads the `small.en` model** (~244 MB) — takes 2–5 minutes depending on network
- Total build time: 5–10 minutes typical

After that, container starts in seconds because the model is baked into the image.

## Watching it work

```bash
docker logs -f whisper-worker
```

On startup you should see:
```
[INFO] whisper-worker: loading faster-whisper model: small.en (cache: /app/models)
[INFO] whisper-worker: model loaded
[INFO] whisper-worker: startup scan: N audio file(s) found
[INFO] whisper-worker: done 2026-05-30-064500.ogg in 1.2s (audio 5.0s, transcript 47 chars)
...
[INFO] whisper-worker: watching /voice/audio for new audio files
```

When a new voice note arrives from the bot:
```
[INFO] whisper-worker: transcribing 2026-05-30-074500.ogg…
[INFO] whisper-worker: done 2026-05-30-074500.ogg in 1.4s (audio 6.0s, transcript 53 chars)
```

## Test without Telegram

Synthesize a small test:

```bash
ffmpeg -f lavfi -i "sine=frequency=440:duration=3" -ac 1 \
    ~/SecondBrain/Inbox/voice/audio/test.ogg

cat > ~/SecondBrain/Inbox/voice/test-voice.md <<'EOF'
---
type: voice-note
date: 2026-05-30 14:00
source: test
audio: audio/test.ogg
duration_sec: 3
transcription_pending: true
tags: [inbox, voice]
---

# Voice Note — test

## Transcription
_(pending — Whisper will fill this in)_

## Audio
[[audio/test.ogg]]
EOF
```

Within ~10 seconds the `test-voice.md` should update — the sine wave will produce a meaningless transcript but the placeholder will be replaced (proves the pipeline). Clean up:

```bash
rm ~/SecondBrain/Inbox/voice/audio/test.ogg ~/SecondBrain/Inbox/voice/test-voice.md
```

## Tuning

Change in `docker-compose.yml`:

| Setting | Effect |
|---------|--------|
| `WHISPER_MODEL: tiny.en` | 39 MB, fastest, lowest quality |
| `WHISPER_MODEL: base.en` | 74 MB, fast, OK quality |
| `WHISPER_MODEL: small.en` | 244 MB, balanced — **default** |
| `WHISPER_MODEL: medium.en` | 769 MB, slow, very good |

After changing the model, rebuild:
```bash
docker compose up -d --build
```

(Build re-downloads the model into the image — so first build after a model change is slow.)

## Resource notes

- Runs CPU-only (Kali has no GPU)
- `compute_type=int8` chosen for best CPU performance with minimal quality loss
- Peak RAM during inference: ~1.5 GB (small.en)
- Idle RAM: ~400 MB (model stays loaded)
- ~5x real-time on Kali's CPU (5s of audio transcribes in ~1s)
