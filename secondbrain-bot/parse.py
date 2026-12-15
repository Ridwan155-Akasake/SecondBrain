"""
parse.py — turn `/notify <free text>` into a structured schedule.

Two-tier parser, biased toward speed:
  1. **Fast path** (~1 ms): regex for "in N min/hr/day", then `dateparser` for
     "tomorrow 8am", "2026-09-01 9am", etc. Handles most one-shot reminders.
  2. **LLM path** (~1-2 min on CPU): Ollama only when the text contains a
     recurrence keyword ("every", "daily", "weekly", "each"). This is the only
     shape the regex/dateparser can't express.

Why the split: this box has no GPU. `llama3.2:3b` on CPU takes ~90 s per call.
Making users wait 90 s for "remind me in 2 min" would be absurd.

Returns a dict:
    {"kind": "once",  "run_at": "2026-08-23T14:32:00-05:00", "text": "...", "tz": "..."}
    {"kind": "daily", "time_of_day": "07:00", "text": "...", "tz": "..."}
    {"kind": "weekly","weekday": 1, "time_of_day":"21:00", "text": "...", "tz": "..."}
    {"kind": "unknown"}                                  # ask user to rephrase
"""
from __future__ import annotations

import json
import logging
import os
import random as _random
import re
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import dateparser
import httpx
from dateparser.search import search_dates

log = logging.getLogger("secondbrain-bot.parse")

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://host.docker.internal:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2:3b")  # 3B on CPU (no GPU on this box); 8B is ~10× slower
DEFAULT_TZ = os.getenv("TZ", "America/Chicago")

_VALID_KINDS = {"once", "daily", "weekly", "unknown"}

# Recurrence keywords that require the LLM (fixed daily/weekly schedules).
# 'random' is handled by the regex fast-path below and deliberately excluded.
_LLM_RECUR_RE = re.compile(r"\b(every|each|daily|weekly|weekdays?|weekends?)\b", re.IGNORECASE)

_REL_RE = re.compile(
    r"\bin\s+(?P<n>\d+)\s*(?P<unit>min(?:ute)?s?|h(?:ou)?rs?|days?)\b",
    re.IGNORECASE,
)
_STRIP_PREFIX_RE = re.compile(
    r"^\s*(?:please\s+)?(?:remind\s+me\s+to|remind\s+me|tell\s+me\s+to|tell\s+me)\s+",
    re.IGNORECASE,
)

# `random(ly) [N times] (in|over|for|across) [the next] N (min|hour|day|week)[s]`
_RANDOM_RE = re.compile(
    r"\brandom(?:ly)?\b"
    r"(?:[^.]*?(?P<count>\d+)\s*times?)?"          # optional "N times"
    r"[^.]*?(?:in|over|for|across|during)\s+"      # window preposition
    r"(?:the\s+next\s+)?"
    r"(?P<num>\d+|a|an)\s*"
    r"(?P<unit>minutes?|mins?|hours?|hrs?|days?|weeks?|months?)",
    re.IGNORECASE | re.DOTALL,
)

# Waking hours for random pings (local time). Avoid pinging at 3 AM.
_WAKING_START_HOUR = 9
_WAKING_END_HOUR = 21


# ---------- Fast path ----------

def _strip_prefix(text: str) -> str:
    return _STRIP_PREFIX_RE.sub("", text).strip()


def _try_random(text: str, tz: str) -> dict | None:
    """Handle 'randomly [N times] over X days/weeks' — spread pings across a window.

    Default count = number of days in the window (so 'randomly over 7 days' →
    7 pings). Times are clamped to waking hours (09:00–21:00 local).
    """
    m = _RANDOM_RE.search(text)
    if not m:
        return None
    num_raw = m.group("num").lower()
    num = 1 if num_raw in ("a", "an") else int(num_raw)
    unit = m.group("unit").lower()
    if unit.startswith("min"):
        window = timedelta(minutes=num)
        default_count = max(num, 1)  # for the smoke-test path — e.g. "3 times in 15 min"
    elif unit.startswith(("hour", "hr")):
        window = timedelta(hours=num)
        default_count = max(num, 1)
    elif unit.startswith("day"):
        window = timedelta(days=num)
        default_count = num
    elif unit.startswith("week"):
        window = timedelta(weeks=num)
        default_count = num * 7
    else:  # month
        window = timedelta(days=num * 30)
        default_count = num * 30

    count = int(m.group("count")) if m.group("count") else default_count
    count = max(1, min(count, 200))  # sanity cap; JobQueue is in-process

    now = datetime.now(ZoneInfo(tz))
    fire_times = _random_times_in_window(now, now + window, count, tz)
    body = _strip_prefix(_RANDOM_RE.sub("", text)).strip(" ,.:-")
    return {
        "kind": "random",
        "count": count,
        "fire_times": [dt.isoformat() for dt in fire_times],
        "text": body or text.strip(),
        "tz": tz,
    }


def _random_times_in_window(start: datetime, end: datetime, count: int, tz: str) -> list[datetime]:
    """Split [start, end] into `count` equal slices; pick one random time per
    slice, biased toward waking hours."""
    tz_info = ZoneInfo(tz)
    slice_seconds = (end - start).total_seconds() / count
    times: list[datetime] = []
    for i in range(count):
        slice_start = start + timedelta(seconds=i * slice_seconds)
        slice_end = start + timedelta(seconds=(i + 1) * slice_seconds)

        # For sub-day slices, don't bother reshuffling — just pick uniformly.
        # For multi-hour+ slices, prefer waking hours: try 10× to hit them.
        candidate = None
        for _ in range(10):
            secs = _random.uniform(0, (slice_end - slice_start).total_seconds())
            c = slice_start + timedelta(seconds=secs)
            local = c.astimezone(tz_info)
            if _WAKING_START_HOUR <= local.hour < _WAKING_END_HOUR:
                candidate = c
                break
        if candidate is None:  # fell through — snap to a random waking hour that day
            local = slice_start.astimezone(tz_info).replace(
                hour=_random.randint(_WAKING_START_HOUR, _WAKING_END_HOUR - 1),
                minute=_random.randint(0, 59),
                second=0, microsecond=0,
            )
            candidate = local
        # Nudge to the future if we drifted backwards.
        now = datetime.now(tz_info)
        if candidate <= now:
            candidate = now + timedelta(minutes=_random.randint(2, 15))
        times.append(candidate)
    return sorted(times)


def _try_relative(text: str, tz: str) -> dict | None:
    """Handle 'in N min/hour/day …' — the most common one-shot shape."""
    m = _REL_RE.search(text)
    if not m:
        return None
    n = int(m.group("n"))
    unit = m.group("unit").lower()
    if unit.startswith("min"):
        delta = timedelta(minutes=n)
    elif unit.startswith("h"):
        delta = timedelta(hours=n)
    else:
        delta = timedelta(days=n)
    when = datetime.now(ZoneInfo(tz)) + delta
    body = _strip_prefix(_REL_RE.sub("", text)).strip(" ,.-")
    return {"kind": "once", "run_at": when.isoformat(), "text": body or text.strip(), "tz": tz}


def _try_dateparser(text: str, tz: str) -> dict | None:
    """Absolute one-shots: 'tomorrow 8am take out the trash', 'on 2026-09-01 pay bill'.

    Two-step: `search_dates` finds the date substring inside a sentence
    (`dateparser.parse` on a full sentence returns None). Re-parse the substring
    to get a clean datetime — search_dates itself sometimes returns wrong times.
    """
    settings = {
        "TIMEZONE": tz,
        "RETURN_AS_TIMEZONE_AWARE": True,
        "PREFER_DATES_FROM": "future",
    }
    hits = search_dates(text, settings=settings)
    if not hits:
        return None
    phrase, _ = max(hits, key=lambda x: len(x[0]))  # longest phrase = most complete
    dt = dateparser.parse(phrase, settings=settings)
    if not dt or dt <= datetime.now(ZoneInfo(tz)):
        return None
    # Strip the phrase (and common prefixes like "on") from the reminder body.
    body = re.sub(r"\bon\s+" + re.escape(phrase), "", text, flags=re.IGNORECASE)
    body = body.replace(phrase, "")
    body = _strip_prefix(body).strip(" ,.-")
    return {"kind": "once", "run_at": dt.isoformat(), "text": body or text.strip(), "tz": tz}


# ---------- LLM path ----------

def _system_prompt(now_iso: str, tz: str) -> str:
    return (
        f"Current time: {now_iso} ({tz}). "
        "Output ONE JSON object, no prose. Choose exactly ONE kind:\n"
        '  {"kind":"daily","time_of_day":"HH:MM","text":"..."}\n'
        '  {"kind":"weekly","weekday":0-6,"time_of_day":"HH:MM","text":"..."}  # 0=Mon..6=Sun\n'
        '  {"kind":"unknown"}\n'
        'Rules: 24-hour clock, zero-padded ("07:00"). `text` = the message '
        "to send the user, stripped of schedule words.\n"
        'Example: "every Tuesday 9pm water the plants" -> '
        '{"kind":"weekly","weekday":1,"time_of_day":"21:00","text":"water the plants"}'
    )


async def _ask_ollama(text: str, tz: str) -> dict | None:
    now_iso = datetime.now(ZoneInfo(tz)).strftime("%Y-%m-%dT%H:%M")
    payload = {
        "model": OLLAMA_MODEL,
        "prompt": text,
        "system": _system_prompt(now_iso, tz),
        "format": "json",
        "stream": False,
        "keep_alive": -1,  # keep model resident; first call warms, rest are faster
        "options": {"temperature": 0, "num_predict": 120},
    }
    # 240s covers cold-start of 3B on CPU (~150 s) + gen. Warm calls: ~10-30 s.
    try:
        async with httpx.AsyncClient(timeout=240.0) as client:
            r = await client.post(f"{OLLAMA_URL}/api/generate", json=payload)
            r.raise_for_status()
            raw = r.json().get("response", "")
    except (httpx.HTTPError, ValueError) as e:
        log.warning(f"Ollama call failed ({type(e).__name__}): {e}")
        return None
    try:
        return json.loads(raw)
    except ValueError:
        log.warning(f"Ollama returned non-JSON: {raw[:200]}")
        return None


async def warm_ollama() -> None:
    """Fire-and-forget: load the model on startup so the first user call is warm."""
    try:
        async with httpx.AsyncClient(timeout=240.0) as client:
            await client.post(
                f"{OLLAMA_URL}/api/generate",
                json={"model": OLLAMA_MODEL, "prompt": "ok", "stream": False, "keep_alive": -1},
            )
        log.info(f"Ollama model {OLLAMA_MODEL} warmed")
    except httpx.HTTPError as e:
        log.warning(f"Ollama warm-up failed ({type(e).__name__}): {e} — first /notify may be slow")


def _validate(d: dict, tz: str) -> dict | None:
    if not isinstance(d, dict):
        return None
    kind = d.get("kind")
    if kind not in _VALID_KINDS:
        return None
    if kind == "unknown":
        return {"kind": "unknown"}

    text = (d.get("text") or "").strip()
    if not text:
        return None

    if kind == "daily":
        tod = d.get("time_of_day")
        if not _valid_hhmm(tod):
            return None
        return {"kind": "daily", "time_of_day": tod, "text": text, "tz": tz}

    if kind == "weekly":
        tod = d.get("time_of_day")
        wd = d.get("weekday")
        if not _valid_hhmm(tod) or not isinstance(wd, int) or not 0 <= wd <= 6:
            return None
        return {"kind": "weekly", "weekday": wd, "time_of_day": tod, "text": text, "tz": tz}

    # `once` from the LLM path is rejected — we handle one-shots via fast path.
    return None


def _valid_hhmm(s) -> bool:
    if not isinstance(s, str) or len(s) != 5 or s[2] != ":":
        return False
    try:
        h, m = int(s[:2]), int(s[3:])
    except ValueError:
        return False
    return 0 <= h <= 23 and 0 <= m <= 59


# ---------- Public ----------

def needs_llm(text: str) -> bool:
    """True only for daily/weekly recurring patterns — those need the LLM.
    Random and relative one-shots use fast regex paths."""
    return bool(_LLM_RECUR_RE.search(text)) and not _RANDOM_RE.search(text)


async def parse_reminder(text: str, tz: str | None = None) -> dict:
    """Parse a `/notify` body. Always returns a dict; `kind='unknown'` = ask user to rephrase."""
    tz = tz or DEFAULT_TZ
    text = text.strip()
    if not text:
        return {"kind": "unknown"}

    # 1. Random window ("randomly N times over 7 days") — fast path.
    r = _try_random(text, tz)
    if r:
        return r

    # 2. Relative one-shot ("in 30 min") — fast path.
    r = _try_relative(text, tz)
    if r:
        return r

    # 3. Fixed recurring ("every day at 7am") — LLM path (slow on CPU).
    if _LLM_RECUR_RE.search(text):
        raw = await _ask_ollama(text, tz)
        parsed = _validate(raw, tz) if raw else None
        return parsed or {"kind": "unknown"}

    # 4. Absolute one-shot ("on 2026-09-01", "tomorrow 8am") — dateparser search.
    return _try_dateparser(text, tz) or {"kind": "unknown"}


if __name__ == "__main__":
    # `python parse.py "remind me in 2 min to test"` — no Telegram needed
    import asyncio
    import sys

    if len(sys.argv) < 2:
        print("usage: python parse.py '<reminder text>'")
        sys.exit(1)
    logging.basicConfig(level=logging.INFO)
    print(json.dumps(asyncio.run(parse_reminder(" ".join(sys.argv[1:]))), indent=2))
