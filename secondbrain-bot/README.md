---
tags: [second-brain]
---

# Second Brain Capture Bot

Telegram bot that drops captured messages into the Second Brain Inbox on Kali.

## What it captures

| Message type | Goes to | Note file |
|---|---|---|
| Text | `Inbox/telegram/` | timestamped `.md` with frontmatter |
| Text containing URL(s) | `Inbox/telegram/` | tagged `link-note`, `needs_transcript: true` for yt-dlp |
| Voice | `Inbox/voice/audio/` + `Inbox/voice/` | audio file + placeholder note (Whisper fills transcription) |
| Photo | `Inbox/telegram/images/` + `Inbox/telegram/` | image + note linking it (caption preserved) |
| Document | `Inbox/telegram/documents/` + `Inbox/telegram/` | file + note with metadata |

## Bot commands

- `/start` — friendly intro
- `/help` — what it captures
- `/status` — count of captures today

## Security

- Whitelist of one Telegram user ID — anyone else is silently rejected and logged.
- Token and user ID live in `.env` on Kali only — never in this repo, never synced.

## Deploy on Kali

```bash
# Files arrive on Kali via Syncthing at:
cd ~/SecondBrain/secondbrain-bot

# Create .env with your secrets (NOT committed to sync)
cp .env.example .env
nano .env
# Fill in TELEGRAM_BOT_TOKEN and TELEGRAM_ALLOWED_USER_ID
chmod 600 .env

# Build and run
docker compose up -d --build

# Watch logs
docker logs -f secondbrain-bot
```

## Verify

In Telegram, message your bot:
1. Send `/start` → should reply with intro
2. Send some text → reply `💬 <filename>` and the .md appears in `~/SecondBrain/Inbox/telegram/`
3. Send a voice note → reply `🎙 ...` and audio + note appear in `~/SecondBrain/Inbox/voice/`
4. Send a photo → image + note in `~/SecondBrain/Inbox/telegram/images/`

If nothing happens, check logs:
```bash
docker logs secondbrain-bot --tail 50
```

## Rebuild after code change

```bash
docker compose up -d --build
```

## Architecture notes

- Long polling (no port exposed)
- Container runs as UID 1000 to match the host user
- Volume mount: `~/SecondBrain/Inbox` → `/inbox` inside container
- Restart policy: `unless-stopped` (survives reboot, comes back automatically)
