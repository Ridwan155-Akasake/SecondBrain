#!/usr/bin/env python3
"""
Second Brain Capture Bot + LifeQuest agent
- Whitelist by user ID (only ALLOWED_USER_ID can use it)
- Text messages go to headless Claude Code (LifeQuest vault) — see agent.py
- `note:`-prefixed text, voice, photos, documents drop into Inbox subfolders
"""

import asyncio
import logging
import os
import re
from datetime import datetime
from pathlib import Path

import agent
import approvals
import parse
import scheduler

from dotenv import load_dotenv
from telegram import BotCommand, Update
from telegram.ext import (
    Application,
    CallbackQueryHandler,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

load_dotenv()

BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
ALLOWED_USER_ID = int(os.getenv("TELEGRAM_ALLOWED_USER_ID", "0"))
INBOX = Path(os.getenv("INBOX_PATH", "/inbox"))

TELEGRAM_DIR = INBOX / "telegram"
VOICE_DIR = INBOX / "voice"
VOICE_AUDIO_DIR = VOICE_DIR / "audio"
IMAGES_DIR = TELEGRAM_DIR / "images"
DOCS_DIR = TELEGRAM_DIR / "documents"

for d in [TELEGRAM_DIR, VOICE_DIR, VOICE_AUDIO_DIR, IMAGES_DIR, DOCS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    level=logging.INFO,
)
# Suppress noisy library logs that also leak the bot token in URLs
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)
logging.getLogger("apscheduler").setLevel(logging.WARNING)
logging.getLogger("telegram.ext.Application").setLevel(logging.WARNING)

log = logging.getLogger("secondbrain-bot")

URL_RE = re.compile(r"https?://\S+")


def timestamp() -> str:
    return datetime.now().strftime("%Y-%m-%d-%H%M%S")


def date_display() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M")


def is_authorized(update: Update) -> bool:
    user = update.effective_user
    if user is None:
        return False
    if user.id != ALLOWED_USER_ID:
        log.warning(
            f"REJECTED user_id={user.id} username=@{user.username} "
            f"name={user.full_name}"
        )
        return False
    return True


# ---------- Commands ----------

async def cmd_start(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    if not is_authorized(update):
        return
    await update.message.reply_text(
        "🧠 Second Brain online.\n"
        "Text me a goal or question — the LifeQuest agent (Claude Code) "
        "handles it and writes to your vault.\n"
        "Prefix with `note:` to capture straight to the Inbox instead.\n\n"
        "Commands:\n"
        "/reset — start a fresh agent conversation\n"
        "/status — today's capture count\n"
        "/help — what I capture"
    )


async def cmd_help(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    if not is_authorized(update):
        return
    await update.message.reply_text(
        "💬 Text → LifeQuest agent (Claude Code): create quests, update "
        "steps, ask questions. /reset starts a new conversation.\n\n"
        "What I capture to the Inbox:\n"
        "📝 `note: <text>` → Inbox/telegram/\n"
        "🎙 Voice → Inbox/voice/ (audio saved, Whisper will transcribe later)\n"
        "📷 Photo → Inbox/telegram/images/ + caption note\n"
        "📄 Document → Inbox/telegram/documents/ + note\n"
        "🔗 URLs in a note → flagged for transcript fetch (yt-dlp)\n\n"
        "Reminders (⏰):\n"
        "/notify <text> — examples:\n"
        "  • 'remind me in 30 min to check GPU temps'  (one-shot, instant)\n"
        "  • 'tomorrow at 8am take out the trash'      (one-shot, instant)\n"
        "  • 'every day at 7am review tasks'           (daily, ~30-60s LLM parse)\n"
        "  • 'every Tuesday 9pm water plants'          (weekly, ~30-60s)\n"
        "  • 'randomly 5 times over 7 days: stretch'   (random pings)\n"
        "  • 'randomly for the next 7 days please read a chapter' (~once/day)\n"
        "/reminders — list active reminders\n"
        "/cancel <id> — cancel a reminder"
    )


# ---------- Reminder commands ----------

async def cmd_notify(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    if not is_authorized(update):
        return
    msg = update.message
    body = " ".join(ctx.args) if ctx.args else ""
    if not body:
        await msg.reply_text(
            "Usage: /notify <what and when>\n"
            "Examples:\n"
            "  /notify remind me in 30 min to check GPU temps\n"
            "  /notify every day at 7am review today's tasks\n"
            "  /notify every Tuesday 9pm water the plants"
        )
        return

    # Only daily/weekly ("every day at 7am") go through Ollama on this CPU box
    # (~10-60 s). One-shots, relative, and random-window are all fast-path regex.
    # ⏰ prefix throughout the reminder flow so it's visually distinct from
    # Claude/agent replies (which use 🧠).
    if parse.needs_llm(body):
        status = await msg.reply_text("⏰ Parsing recurring reminder (up to a minute)…")
    else:
        status = await msg.reply_text("⏰ Parsing…")
    parsed = await parse.parse_reminder(body)
    if parsed["kind"] == "unknown":
        await status.edit_text(
            "🤔 I couldn't figure out when. Try being explicit:\n"
            "  '… in 30 min …'\n"
            "  '… every day at 07:00 …'\n"
            "  '… on 2026-09-01 …'"
        )
        return

    try:
        rid, human = scheduler.add_reminder(ctx.application, update.effective_chat.id, parsed)
    except ValueError as e:
        await status.edit_text(f"⚠️ {e}")
        return

    # Preview the first few fire times so 'random' reminders aren't opaque.
    preview = ""
    if parsed["kind"] == "random":
        from datetime import datetime as _dt
        shown = [
            _dt.fromisoformat(t).strftime("%a %m-%d %H:%M")
            for t in parsed["fire_times"][:3]
        ]
        more = len(parsed["fire_times"]) - len(shown)
        preview = "\nUpcoming: " + ", ".join(shown) + (f" (+{more} more)" if more > 0 else "")

    # Cap the echoed text so a paragraph-length body doesn't spam the ack.
    shown_text = parsed["text"] if len(parsed["text"]) <= 80 else parsed["text"][:77] + "…"
    await status.edit_text(f'⏰ #{rid} — "{shown_text}" — {human}{preview}')


async def cmd_reminders(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    if not is_authorized(update):
        return
    rows = scheduler.list_reminders(update.effective_chat.id)
    if not rows:
        await update.message.reply_text("📭 No active reminders.")
        return
    lines = ["📋 Active reminders:"]
    for r in rows:
        text = r["text"] if len(r["text"]) <= 60 else r["text"][:57] + "…"
        lines.append(f"#{r['id']} · {scheduler.human_schedule(r)} · {text}")
    await update.message.reply_text("\n".join(lines))


async def cmd_cancel(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    if not is_authorized(update):
        return
    if not ctx.args or not ctx.args[0].isdigit():
        await update.message.reply_text("Usage: /cancel <id>  (see /reminders)")
        return
    rid = int(ctx.args[0])
    if scheduler.cancel_reminder(ctx.application, update.effective_chat.id, rid):
        await update.message.reply_text(f"❌ Cancelled #{rid}.")
    else:
        await update.message.reply_text(f"🤷 No active reminder #{rid} for this chat.")


async def cmd_status(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    if not is_authorized(update):
        return
    today = datetime.now().strftime("%Y-%m-%d")
    count = sum(1 for p in INBOX.rglob("*.md") if today in p.name)
    await update.message.reply_text(f"📊 Captures today: {count}")


async def cmd_reset(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    if not is_authorized(update):
        return
    if agent.reset_session(update.effective_chat.id):
        await update.message.reply_text("🔄 Fresh conversation — the agent forgot the old one.")
    else:
        await update.message.reply_text("🔄 No conversation to forget — you're starting fresh anyway.")


# ---------- Handlers ----------

NOTE_PREFIX_RE = re.compile(r"^note:\s*", re.IGNORECASE)
TG_MSG_LIMIT = 4096


async def handle_text(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    """Default text → LifeQuest agent. `note:` prefix → Inbox capture."""
    if not is_authorized(update):
        return
    msg = update.message
    text = msg.text or ""

    note_match = NOTE_PREFIX_RE.match(text)
    if note_match:
        await capture_text(msg, text[note_match.end():])
        return

    status = await msg.reply_text("🧠 Working on it… (Claude Code, up to 5 min)")
    async with agent.lock_for(update.effective_chat.id):
        reply = await agent.ask(update.effective_chat.id, text)

    # Telegram caps messages at 4096 chars — edit the placeholder with the
    # first chunk, send the rest as follow-ups. No parse_mode: Claude's
    # markdown isn't Telegram-markdown-safe.
    chunks = [reply[i:i + TG_MSG_LIMIT] for i in range(0, len(reply), TG_MSG_LIMIT)] or ["(empty reply)"]
    await status.edit_text(chunks[0])
    for chunk in chunks[1:]:
        await msg.reply_text(chunk)


async def capture_text(msg, text: str):
    urls = URL_RE.findall(text)
    has_urls = bool(urls)

    fname = f"{timestamp()}-text.md"
    fpath = TELEGRAM_DIR / fname

    fm = ["---"]
    fm.append("type: link-note" if has_urls else "type: text-note")
    fm.append(f"date: {date_display()}")
    fm.append("source: telegram")
    if has_urls:
        fm.append("urls:")
        for u in urls:
            fm.append(f"  - {u}")
        fm.append("needs_transcript: true")
    fm.append("tags: [inbox]")
    fm.append("---")
    fm.append("")
    fm.append(f"# Telegram — {date_display()}")
    fm.append("")
    fm.append(text)
    fm.append("")

    fpath.write_text("\n".join(fm), encoding="utf-8")
    log.info(f"text -> {fpath.name}")

    emoji = "🔗" if has_urls else "💬"
    await msg.reply_text(f"{emoji} `{fname}`", parse_mode="Markdown")


async def handle_voice(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    if not is_authorized(update):
        return
    msg = update.message
    voice = msg.voice or msg.audio
    if not voice:
        return

    ts = timestamp()
    ext = "ogg" if msg.voice else "mp3"
    audio_fname = f"{ts}.{ext}"
    audio_path = VOICE_AUDIO_DIR / audio_fname

    f = await ctx.bot.get_file(voice.file_id)
    await f.download_to_drive(audio_path)

    note_fname = f"{ts}-voice.md"
    note_path = VOICE_DIR / note_fname

    body = [
        "---",
        "type: voice-note",
        f"date: {date_display()}",
        "source: telegram",
        f"audio: audio/{audio_fname}",
        f"duration_sec: {voice.duration}",
        "transcription_pending: true",
        "tags: [inbox, voice]",
        "---",
        "",
        f"# Voice Note — {date_display()}",
        "",
        "## Transcription",
        "_(pending — Whisper will fill this in)_",
        "",
        "## Audio",
        f"[[audio/{audio_fname}]]",
        "",
    ]
    note_path.write_text("\n".join(body), encoding="utf-8")
    log.info(f"voice -> {audio_path.name}")

    await msg.reply_text(
        f"🎙 voice {voice.duration}s — `{audio_fname}` (transcription pending)",
        parse_mode="Markdown",
    )


async def handle_photo(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    if not is_authorized(update):
        return
    msg = update.message
    if not msg.photo:
        return
    photo = msg.photo[-1]  # largest resolution

    ts = timestamp()
    img_fname = f"{ts}.jpg"
    img_path = IMAGES_DIR / img_fname

    f = await ctx.bot.get_file(photo.file_id)
    await f.download_to_drive(img_path)

    note_fname = f"{ts}-photo.md"
    note_path = TELEGRAM_DIR / note_fname
    caption = msg.caption or ""

    body = [
        "---",
        "type: photo-note",
        f"date: {date_display()}",
        "source: telegram",
        f"image: images/{img_fname}",
        "tags: [inbox, photo]",
        "---",
        "",
        f"# Photo — {date_display()}",
        "",
        f"![[images/{img_fname}]]",
        "",
    ]
    if caption:
        body.extend(["## Caption", "", caption, ""])

    note_path.write_text("\n".join(body), encoding="utf-8")
    log.info(f"photo -> {img_fname}")

    await msg.reply_text(f"📷 `{img_fname}`", parse_mode="Markdown")


async def handle_document(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    if not is_authorized(update):
        return
    msg = update.message
    doc = msg.document
    if not doc:
        return

    ts = timestamp()
    safe_name = re.sub(r"[^\w.\-]", "_", doc.file_name or "file")
    doc_fname = f"{ts}-{safe_name}"
    doc_path = DOCS_DIR / doc_fname

    f = await ctx.bot.get_file(doc.file_id)
    await f.download_to_drive(doc_path)

    note_fname = f"{ts}-document.md"
    note_path = TELEGRAM_DIR / note_fname
    caption = msg.caption or ""

    body = [
        "---",
        "type: document-note",
        f"date: {date_display()}",
        "source: telegram",
        f"file: documents/{doc_fname}",
        f"mime_type: {doc.mime_type or 'unknown'}",
        f"size_bytes: {doc.file_size or 0}",
        "tags: [inbox, document]",
        "---",
        "",
        f"# Document — {date_display()}",
        "",
        f"**Filename:** {doc.file_name}",
        "",
        f"[[documents/{doc_fname}]]",
        "",
    ]
    if caption:
        body.extend(["## Caption", "", caption, ""])

    note_path.write_text("\n".join(body), encoding="utf-8")
    log.info(f"document -> {doc_fname}")

    await msg.reply_text(f"📄 `{doc.file_name}`", parse_mode="Markdown")


# ---------- Main ----------

BOT_COMMANDS = [
    BotCommand("notify",    "Set a reminder: /notify <what and when>"),
    BotCommand("reminders", "List active reminders"),
    BotCommand("cancel",    "Cancel a reminder: /cancel <id>"),
    BotCommand("status",    "Today's capture count"),
    BotCommand("reset",     "Start a fresh Claude/LifeQuest conversation"),
    BotCommand("help",      "What I capture + reminder examples"),
    BotCommand("start",     "Intro"),
]


async def post_init(app: Application) -> None:
    """Re-register persisted reminders, publish the / menu, warm Ollama."""
    scheduler.reload_all(app)
    # Populate the '/' popup in Telegram clients (this is what makes the menu
    # actually list /notify etc. — the handlers alone don't do it).
    await app.bot.set_my_commands(BOT_COMMANDS)
    # Fire-and-forget: warm-up shouldn't block startup or block on a reference.
    asyncio.create_task(parse.warm_ollama())


def main():
    if not BOT_TOKEN or ALLOWED_USER_ID == 0:
        log.error(
            "Missing TELEGRAM_BOT_TOKEN or TELEGRAM_ALLOWED_USER_ID in .env"
        )
        raise SystemExit(1)

    log.info(f"Starting. INBOX={INBOX} allowed_user={ALLOWED_USER_ID}")

    app = Application.builder().token(BOT_TOKEN).post_init(post_init).build()

    app.add_handler(CommandHandler("start", cmd_start))
    app.add_handler(CommandHandler("help", cmd_help))
    app.add_handler(CommandHandler("status", cmd_status))
    app.add_handler(CommandHandler("reset", cmd_reset))
    app.add_handler(CommandHandler("notify", cmd_notify))
    app.add_handler(CommandHandler("reminders", cmd_reminders))
    app.add_handler(CommandHandler("cancel", cmd_cancel))

    # Yes/No buttons sent by host scripts (~/homelab/scripts/ask-telegram.sh)
    app.add_handler(CallbackQueryHandler(
        lambda u, c: approvals.handle_approval(u, c, ALLOWED_USER_ID),
        pattern=approvals.PATTERN,
    ))

    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_text))
    app.add_handler(MessageHandler(filters.VOICE | filters.AUDIO, handle_voice))
    app.add_handler(MessageHandler(filters.PHOTO, handle_photo))
    app.add_handler(MessageHandler(filters.Document.ALL, handle_document))

    log.info("Polling…")
    app.run_polling(allowed_updates=Update.ALL_TYPES)


if __name__ == "__main__":
    main()
