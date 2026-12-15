"""
brain.py — the "brain" of the Capture Agent.

Pure functions only: text in, structured data out.
There is deliberately NO file I/O, NO watching, and NO Docker knowledge in
this file. That isolation is the whole trick for switching to LangGraph later:
when we do, `summarize()` becomes a LangGraph node almost unchanged — we only
rewrite the plumbing (agent.py), never the brain.
"""
from __future__ import annotations

import json
import os

import requests

# Ollama runs as its own container with port 11434 published on the host.
# host.docker.internal -> the host, so this container can reach it.
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://host.docker.internal:11434")
MODEL = os.environ.get("CAPTURE_MODEL", "llama3.1:8b")
# CPU inference is slow — give it room. Both are env-tunable from docker-compose.
TIMEOUT = int(os.environ.get("CAPTURE_TIMEOUT", "900"))
# Cap how much text reaches the model. Prompt-eval time on CPU scales with input
# length, so this trims worst-case latency for big documents.
MAX_CHARS = int(os.environ.get("CAPTURE_MAX_CHARS", "3000"))
# Cap how many tokens the model may GENERATE. On this CPU, generation runs ~1 tok/s,
# so an unbounded answer (e.g. a long entity list from a resume) can blow the timeout.
# This bounds the slowest part of the request.
NUM_PREDICT = int(os.environ.get("CAPTURE_NUM_PREDICT", "400"))

_PROMPT = """You are a note-processing assistant for a personal knowledge base.
Read the captured note below and respond ONLY with a JSON object with these keys:
  "tags":     3-6 short lowercase topic tags (strings, no '#')
  "entities": named people, places, tools, or projects mentioned (list of strings; [] if none)
  "summary":  2-3 plain sentences describing what this note is about

Note:
---
{content}
---"""


def summarize(content: str) -> dict:
    """Ask the local LLM to tag, extract entities, and summarize `content`.

    Returns {"tags": [...], "entities": [...], "summary": "..."}.
    Raises on network/HTTP errors so the caller decides how to handle them.
    """
    content = (content or "").strip()
    if not content:
        return {"tags": [], "entities": [], "summary": ""}

    payload = {
        "model": MODEL,
        "prompt": _PROMPT.format(content=content[:MAX_CHARS]),
        "stream": False,
        "format": "json",            # forces Ollama to return valid JSON
        "options": {"temperature": 0.2, "num_predict": NUM_PREDICT},  # low temp + bounded output
    }
    resp = requests.post(f"{OLLAMA_URL}/api/generate", json=payload, timeout=TIMEOUT)
    resp.raise_for_status()
    data = json.loads(resp.json()["response"])

    # The model occasionally returns a bare string where we expect a list — normalize.
    def as_list(v):
        if isinstance(v, list):
            return [str(x).strip() for x in v if str(x).strip()]
        if isinstance(v, str) and v.strip():
            return [v.strip()]
        return []

    return {
        "tags": as_list(data.get("tags")),
        "entities": as_list(data.get("entities")),
        "summary": str(data.get("summary", "")).strip(),
    }


def health() -> bool:
    """Quick check that Ollama is reachable and our model is pulled."""
    try:
        r = requests.get(f"{OLLAMA_URL}/api/tags", timeout=10)
        r.raise_for_status()
        names = [m.get("name", "") for m in r.json().get("models", [])]
        family = MODEL.split(":")[0]
        return any(n.startswith(family) for n in names)
    except requests.RequestException:
        return False
