"""
Inline-button approvals for host scripts (e.g. ~/homelab/scripts/ask-telegram.sh).

Protocol (shared dir mounted at APPROVALS_PATH, default /approvals):
  host writes  <id>.req.json   {"question": "...", "options": ["Yes", "No"], "created": <epoch>}
  host sends   a Telegram message with buttons whose callback_data = "appr:<id>:<index>"
  bot writes   <id>.ans        the chosen option label (atomic rename)
  host polls   for <id>.ans, then deletes both files.
"""

import json
import logging
import os
import re
from pathlib import Path

from telegram import Update
from telegram.ext import ContextTypes

log = logging.getLogger("secondbrain-bot.approvals")

APPROVALS = Path(os.getenv("APPROVALS_PATH", "/approvals"))
PATTERN = r"^appr:[0-9a-f]{6,32}:\d{1,2}$"
_ID_RE = re.compile(r"^[0-9a-f]{6,32}$")


async def handle_approval(update: Update, context: ContextTypes.DEFAULT_TYPE, allowed_user_id: int) -> None:
    q = update.callback_query
    user = update.effective_user
    if user is None or user.id != allowed_user_id:
        log.warning(f"REJECTED approval tap from user_id={getattr(user, 'id', None)}")
        await q.answer("Not allowed.", show_alert=True)
        return

    _, req_id, idx = q.data.split(":")
    if not _ID_RE.match(req_id):
        await q.answer("Bad request id.", show_alert=True)
        return

    req_file = APPROVALS / f"{req_id}.req.json"
    ans_file = APPROVALS / f"{req_id}.ans"
    if not req_file.exists():
        await q.answer("This request expired or was already answered.", show_alert=True)
        try:
            await q.edit_message_reply_markup(reply_markup=None)
        except Exception:
            pass
        return

    try:
        options = json.loads(req_file.read_text())["options"]
        choice = options[int(idx)]
    except Exception as e:  # malformed request file / index out of range
        log.error(f"approval {req_id}: {e}")
        await q.answer("Could not read this request.", show_alert=True)
        return

    if ans_file.exists():
        await q.answer("Already answered.")
        return

    tmp = APPROVALS / f".{req_id}.ans.tmp"
    tmp.write_text(choice)
    tmp.rename(ans_file)
    log.info(f"approval {req_id} -> {choice!r}")

    await q.answer(f"Got it: {choice}")
    try:
        original = q.message.text_html or q.message.text or ""
        await q.edit_message_text(f"{original}\n\n✅ <b>You chose:</b> {choice}", parse_mode="HTML")
    except Exception:
        await q.edit_message_reply_markup(reply_markup=None)
