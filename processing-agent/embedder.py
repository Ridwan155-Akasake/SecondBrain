"""
embedder.py — the "brain" of the Processing Agent.

Pure function: text in, embedding vector out, via the local nomic-embed-text model
on Ollama. No file I/O, no ChromaDB here (same brain/plumbing split as the capture
agent) so this stays a clean LangGraph node later.
"""
from __future__ import annotations

import os

import requests

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://host.docker.internal:11434")
EMBED_MODEL = os.environ.get("EMBED_MODEL", "nomic-embed-text")
TIMEOUT = int(os.environ.get("EMBED_TIMEOUT", "120"))
MAX_CHARS = int(os.environ.get("EMBED_MAX_CHARS", "8000"))  # nomic handles long inputs


def embed(text: str) -> list[float]:
    """Return the embedding vector for `text`, or [] if empty/failed."""
    text = (text or "").strip()
    if not text:
        return []
    resp = requests.post(
        f"{OLLAMA_URL}/api/embeddings",
        json={"model": EMBED_MODEL, "prompt": text[:MAX_CHARS]},
        timeout=TIMEOUT,
    )
    resp.raise_for_status()
    return resp.json().get("embedding", [])
