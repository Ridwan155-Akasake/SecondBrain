"""
scheduler.py — persistent reminders on top of PTB's in-memory JobQueue.

SQLite is the source of truth; the JobQueue is a runtime projection of it. On
startup we call `reload_all(app)` which re-registers every active row so
`docker compose up -d --build` doesn't drop reminders.

Public API:
    init_db()
    add_reminder(app, chat_id, parsed) -> (id, human_schedule_str)
    list_reminders(chat_id)             -> list[Row-like dicts]
    cancel_reminder(app, chat_id, rid)  -> bool
    reload_all(app)                     -> int (count re-registered)
"""
from __future__ import annotations

import json
import logging
import os
import sqlite3
from datetime import datetime, time
from pathlib import Path
from zoneinfo import ZoneInfo

log = logging.getLogger("secondbrain-bot.scheduler")

DB_PATH = Path(os.getenv("REMINDERS_DB", "/home/bot/.claude/reminders.db"))
DEFAULT_TZ = os.getenv("TZ", "America/Chicago")

_WEEKDAY_NAMES = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


# ---------- DB ----------

def _connect() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(DB_PATH)
    con.row_factory = sqlite3.Row
    return con


def init_db() -> None:
    with _connect() as con:
        con.executescript("""
        CREATE TABLE IF NOT EXISTS reminders (
          id           INTEGER PRIMARY KEY AUTOINCREMENT,
          chat_id      INTEGER NOT NULL,
          text         TEXT    NOT NULL,
          kind         TEXT    NOT NULL,
          run_at       TEXT,
          time_of_day  TEXT,
          weekday      INTEGER,
          tz           TEXT DEFAULT 'America/Chicago',
          active       INTEGER DEFAULT 1,
          created_at   TEXT DEFAULT (datetime('now'))
        );
        CREATE INDEX IF NOT EXISTS idx_active ON reminders(active);
        """)
        # Idempotent additions for the 'random' kind (v2).
        existing = {r["name"] for r in con.execute("PRAGMA table_info(reminders)")}
        if "count" not in existing:
            con.execute("ALTER TABLE reminders ADD COLUMN count INTEGER")
        if "fire_times" not in existing:
            con.execute("ALTER TABLE reminders ADD COLUMN fire_times TEXT")  # JSON list
        if "fired_count" not in existing:
            con.execute("ALTER TABLE reminders ADD COLUMN fired_count INTEGER DEFAULT 0")


def _insert(chat_id: int, p: dict) -> int:
    fire_times = p.get("fire_times")
    with _connect() as con:
        cur = con.execute(
            """INSERT INTO reminders
               (chat_id, text, kind, run_at, time_of_day, weekday, tz, count, fire_times)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                chat_id,
                p["text"],
                p["kind"],
                p.get("run_at"),
                p.get("time_of_day"),
                p.get("weekday"),
                p.get("tz", DEFAULT_TZ),
                p.get("count"),
                json.dumps(fire_times) if fire_times else None,
            ),
        )
        return cur.lastrowid


def _increment_fired(rid: int) -> None:
    """Bump fired_count; deactivate row when all planned fires have gone off."""
    with _connect() as con:
        con.execute("UPDATE reminders SET fired_count = fired_count + 1 WHERE id=?", (rid,))
        row = con.execute(
            "SELECT fired_count, count FROM reminders WHERE id=?", (rid,)
        ).fetchone()
        if row and row["count"] and row["fired_count"] >= row["count"]:
            con.execute("UPDATE reminders SET active=0 WHERE id=?", (rid,))


def _deactivate(rid: int) -> None:
    with _connect() as con:
        con.execute("UPDATE reminders SET active=0 WHERE id=?", (rid,))


def list_reminders(chat_id: int) -> list[sqlite3.Row]:
    with _connect() as con:
        return list(con.execute(
            "SELECT * FROM reminders WHERE chat_id=? AND active=1 ORDER BY id",
            (chat_id,),
        ))


def _get(rid: int) -> sqlite3.Row | None:
    with _connect() as con:
        return con.execute("SELECT * FROM reminders WHERE id=?", (rid,)).fetchone()


# ---------- JobQueue plumbing ----------

def _job_name(rid: int) -> str:
    return f"reminder-{rid}"


async def _fire(context) -> None:
    """JobQueue callback. context.job.data = (rid, chat_id, text, kind)."""
    rid, chat_id, text, kind = context.job.data
    try:
        await context.bot.send_message(chat_id, f"⏰ {text}")
    except Exception as e:  # noqa: BLE001
        log.error(f"reminder #{rid} send failed: {e}")
        return
    log.info(f"fired reminder #{rid} ({kind}) → chat {chat_id}: {text[:80]!r}")
    if kind == "once":
        _deactivate(rid)
    elif kind == "random":
        _increment_fired(rid)


def _register(app, row) -> bool:
    """Register a single reminder's job. Returns False if it can't be scheduled
    (e.g. `once` in the past — caller should deactivate)."""
    rid = row["id"]
    tz = ZoneInfo(row["tz"] or DEFAULT_TZ)
    data = (rid, row["chat_id"], row["text"], row["kind"])
    name = _job_name(rid)

    if row["kind"] == "once":
        when = datetime.fromisoformat(row["run_at"])
        if when.tzinfo is None:
            when = when.replace(tzinfo=tz)
        if when <= datetime.now(tz):
            return False
        app.job_queue.run_once(_fire, when=when, data=data, name=name)
        return True

    if row["kind"] == "daily":
        h, m = _parse_hhmm(row["time_of_day"])
        app.job_queue.run_daily(_fire, time=time(h, m, tzinfo=tz), data=data, name=name)
        return True

    if row["kind"] == "weekly":
        h, m = _parse_hhmm(row["time_of_day"])
        # PTB weekdays: 0=Mon..6=Sun (matches our storage).
        app.job_queue.run_daily(
            _fire,
            time=time(h, m, tzinfo=tz),
            days=(row["weekday"],),
            data=data,
            name=name,
        )
        return True

    if row["kind"] == "random":
        # Register one run_once per still-future fire time. Each gets a
        # sibling name (`reminder-{id}-{idx}`) so /cancel can find them all.
        fire_times = json.loads(row["fire_times"] or "[]")
        now = datetime.now(tz)
        scheduled = 0
        for idx, iso in enumerate(fire_times):
            when = datetime.fromisoformat(iso)
            if when.tzinfo is None:
                when = when.replace(tzinfo=tz)
            if when <= now:
                continue
            app.job_queue.run_once(
                _fire, when=when, data=data, name=f"{name}-{idx}"
            )
            scheduled += 1
        return scheduled > 0

    log.warning(f"unknown kind {row['kind']!r} for reminder #{rid}; skipping")
    return False


def _parse_hhmm(s: str) -> tuple[int, int]:
    return int(s[:2]), int(s[3:])


# ---------- Public API ----------

def add_reminder(app, chat_id: int, parsed: dict) -> tuple[int, str]:
    """Insert + schedule. Returns (id, human-readable schedule string)."""
    init_db()  # cheap; idempotent
    rid = _insert(chat_id, parsed)
    row = _get(rid)
    if not _register(app, row):
        _deactivate(rid)
        raise ValueError("reminder time is already in the past")
    human = human_schedule(row)
    log.info(f"scheduled reminder #{rid} for chat {chat_id}: {human} — {parsed['text']!r}")
    return rid, human


def cancel_reminder(app, chat_id: int, rid: int) -> bool:
    row = _get(rid)
    if not row or row["chat_id"] != chat_id or not row["active"]:
        return False
    # For 'random' the jobs are named `reminder-{id}-0`, `-1`, … — match all siblings.
    prefix = _job_name(rid)
    for job in list(app.job_queue.jobs()):
        if job.name == prefix or (job.name and job.name.startswith(prefix + "-")):
            job.schedule_removal()
    _deactivate(rid)
    log.info(f"cancelled reminder #{rid} for chat {chat_id}")
    return True


def reload_all(app) -> int:
    init_db()
    with _connect() as con:
        rows = list(con.execute("SELECT * FROM reminders WHERE active=1"))
    count = 0
    for row in rows:
        try:
            if _register(app, row):
                count += 1
            else:
                # `once` reminder whose time passed while the bot was down.
                # Fire it immediately so nothing silently disappears.
                if row["kind"] == "once":
                    log.info(f"reminder #{row['id']} missed while down; firing now")
                    app.job_queue.run_once(
                        _fire, when=1,
                        data=(row["id"], row["chat_id"],
                              f"(missed) {row['text']}", "once"),
                        name=_job_name(row["id"]),
                    )
                    count += 1
                else:
                    _deactivate(row["id"])
        except Exception as e:  # noqa: BLE001
            log.error(f"failed to reload reminder #{row['id']}: {e}")
    log.info(f"reloaded {count} reminders")
    return count


def human_schedule(row) -> str:
    tz = row["tz"] or DEFAULT_TZ
    if row["kind"] == "once":
        dt = datetime.fromisoformat(row["run_at"])
        return f"once at {dt.strftime('%Y-%m-%d %H:%M')} ({tz})"
    if row["kind"] == "daily":
        return f"every day at {row['time_of_day']} ({tz})"
    if row["kind"] == "weekly":
        return f"every {_WEEKDAY_NAMES[row['weekday']]} at {row['time_of_day']} ({tz})"
    if row["kind"] == "random":
        fire_times = json.loads(row["fire_times"] or "[]")
        remaining = (row["count"] or len(fire_times)) - (row["fired_count"] or 0)
        if not fire_times:
            return f"{remaining} random pings ({tz})"
        first = datetime.fromisoformat(fire_times[0]).strftime("%m-%d %H:%M")
        last = datetime.fromisoformat(fire_times[-1]).strftime("%m-%d %H:%M")
        return f"{remaining} of {row['count']} random pings, {first} → {last} ({tz})"
    return row["kind"]


# ---------- Self-test ----------

if __name__ == "__main__":
    # `python scheduler.py` — insert + list + delete a dummy row, no Telegram.
    import tempfile

    logging.basicConfig(level=logging.INFO)
    DB_PATH = Path(tempfile.mkstemp(suffix=".db")[1])
    print(f"using tmp db: {DB_PATH}")
    init_db()
    rid = _insert(999, {
        "kind": "daily", "text": "smoke test",
        "time_of_day": "07:30", "tz": "America/Chicago",
    })
    print(f"inserted id={rid}")
    for r in list_reminders(999):
        print(dict(r))
    _deactivate(rid)
    print("deactivated. remaining:", list_reminders(999))
    DB_PATH.unlink(missing_ok=True)
