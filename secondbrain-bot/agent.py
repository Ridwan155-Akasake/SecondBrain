"""
agent.py — pipe Telegram messages to headless Claude Code (the LifeQuest brain).

Runs `claude -p` with cwd = the LifeQuest vault, so the vault's CLAUDE.md rules
apply and quest notes land where Syncthing picks them up. One Claude session per
Telegram chat_id for conversational continuity: every `claude -p` call returns a
session_id; we store the latest one per chat and pass it back via --resume.

Auth: CLAUDE_CODE_OAUTH_TOKEN in the environment (from `claude setup-token`) —
long-lived, unlike interactive /login tokens which expire silently.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
from pathlib import Path

log = logging.getLogger("secondbrain-bot.agent")

VAULT = Path(os.getenv("LIFEQUEST_PATH", "/lifequest"))
TIMEOUT_SEC = int(os.getenv("AGENT_TIMEOUT_SEC", "300"))  # 5-minute cap per plan
CLAUDE_BIN = os.getenv("CLAUDE_BIN", "claude")
MODEL = os.getenv("AGENT_MODEL", "sonnet")  # sonnet | haiku | opus (opus needs Max plan)
_CONFIG_DIR = Path(os.getenv("CLAUDE_CONFIG_DIR", str(Path.home() / ".claude")))
SESSIONS_FILE = Path(os.getenv("AGENT_SESSIONS_FILE", str(_CONFIG_DIR / "telegram-sessions.json")))

# One lock per chat so a second message waits instead of racing the session id
_locks: dict[int, asyncio.Lock] = {}


def lock_for(chat_id: int) -> asyncio.Lock:
    return _locks.setdefault(chat_id, asyncio.Lock())


def _load_sessions() -> dict:
    try:
        return json.loads(SESSIONS_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _save_sessions(sessions: dict) -> None:
    try:
        SESSIONS_FILE.parent.mkdir(parents=True, exist_ok=True)
        SESSIONS_FILE.write_text(json.dumps(sessions, indent=1), encoding="utf-8")
    except OSError as e:
        log.error(f"could not persist sessions: {e}")


def reset_session(chat_id: int) -> bool:
    """Forget the chat's Claude session. Returns True if one existed."""
    sessions = _load_sessions()
    existed = sessions.pop(str(chat_id), None) is not None
    if existed:
        _save_sessions(sessions)
    return existed


async def _run_claude(prompt: str, session_id: str | None) -> tuple[int | None, bytes, bytes]:
    """Returns (returncode, stdout, stderr). returncode None = timed out."""
    cmd = [
        CLAUDE_BIN, "-p", prompt,
        "--output-format", "json",
        "--permission-mode", "acceptEdits",
        "--model", MODEL,
    ]
    if session_id:
        cmd += ["--resume", session_id]
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        cwd=VAULT,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        out, err = await asyncio.wait_for(proc.communicate(), timeout=TIMEOUT_SEC)
    except asyncio.TimeoutError:
        proc.kill()
        await proc.wait()
        return None, b"", b""
    return proc.returncode, out, err


async def ask(chat_id: int, text: str) -> str:
    """Send `text` to the chat's Claude session and return the reply text."""
    if not VAULT.is_dir():
        return f"⚠️ LifeQuest vault not found at {VAULT} — check the container's volume mount."

    sessions = _load_sessions()
    session_id = sessions.get(str(chat_id))

    try:
        rc, out, err = await _run_claude(text, session_id)
        # A stale session id (wiped volume, old session) makes claude exit
        # nonzero — retry once with a fresh session instead of failing the chat.
        if rc not in (0, None) and session_id:
            log.warning(f"resume of session {session_id} failed (rc={rc}), retrying fresh")
            session_id = None
            rc, out, err = await _run_claude(text, None)
    except FileNotFoundError:
        return (
            "⚠️ Claude Code isn't available in this container "
            f"(`{CLAUDE_BIN}` not found). Rebuild the image: "
            "docker compose up -d --build"
        )

    if rc is None:
        return (
            f"⏱ Claude was still working after {TIMEOUT_SEC // 60} minutes and was stopped. "
            "Try a smaller ask, or /reset to start a fresh conversation."
        )
    if rc != 0:
        detail = (err or out).decode("utf-8", errors="replace").strip()
        log.error(f"claude exited rc={rc}: {detail[:500]}")
        if "OAuth" in detail or "authentication" in detail.lower() or "401" in detail:
            return (
                "🔑 Claude Code auth failed. Regenerate the token on the server "
                "(`claude setup-token`), update CLAUDE_CODE_OAUTH_TOKEN in .env, "
                "then `docker compose up -d`."
            )
        return f"⚠️ Claude Code failed (exit {rc}):\n{detail[:800] or '(no output)'}"

    try:
        data = json.loads(out)
    except ValueError:
        raw = out.decode("utf-8", errors="replace").strip()
        log.error(f"unparseable claude output: {raw[:300]}")
        return raw[:3500] or "⚠️ Claude returned no output."

    # Every -p call (fresh or --resume) returns a session id; store the latest
    new_sid = data.get("session_id")
    if new_sid:
        sessions[str(chat_id)] = new_sid
        _save_sessions(sessions)

    reply = (data.get("result") or "").strip()
    if data.get("is_error"):
        log.error(f"claude is_error result: {reply[:300]}")
        return f"⚠️ Claude reported an error:\n{reply[:800] or '(no detail)'}"
    return reply or "(Claude finished but sent no text back)"
