"""
ask.py — query your knowledge base (RAG: ChromaDB retrieval + local LLM answer).

Embeds your question, finds the most semantically-relevant cleaned notes in ChromaDB,
and asks the local LLM to answer using ONLY those notes (with citations). This is the
"ask your brain" tool — search + understanding + idea springboard.

Usage (run inside the processing-agent stack so it has the deps + network):
    docker compose run --rm processing-agent python ask.py "what did I note about X?"

Note: answering runs the LLM on CPU, so a reply takes a few minutes here. The future
dedicated server makes this instant.
"""
from __future__ import annotations

import os
import sys

import requests

import embedder

try:
    import chromadb
except ImportError:
    chromadb = None

CHROMA_HOST = os.environ.get("CHROMA_HOST", "host.docker.internal")
CHROMA_PORT = int(os.environ.get("CHROMA_PORT", "8001"))
COLLECTION = os.environ.get("CHROMA_COLLECTION", "second_brain")
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://host.docker.internal:11434")
ASK_MODEL = os.environ.get("ASK_MODEL", "llama3.2:3b")   # 3b = faster replies on CPU
N_CONTEXT = int(os.environ.get("ASK_N_CONTEXT", "6"))     # notes retrieved
NUM_PREDICT = int(os.environ.get("ASK_NUM_PREDICT", "400"))
TIMEOUT = int(os.environ.get("ASK_TIMEOUT", "900"))

_PROMPT = """You are the user's second brain. Answer the QUESTION using ONLY the NOTES below.
Cite the notes you used by their number, like [Note 2]. If the notes don't contain the
answer, say so plainly — do not invent facts.

NOTES:
{context}

QUESTION: {question}

ANSWER:"""


def main():
    question = " ".join(sys.argv[1:]).strip()
    if not question:
        print('usage: ask.py "your question"')
        raise SystemExit(1)
    if chromadb is None:
        print("chromadb client not installed")
        raise SystemExit(1)

    qvec = embedder.embed(question)
    if not qvec:
        print("could not embed the question (is Ollama up?)")
        raise SystemExit(1)

    client = chromadb.HttpClient(host=CHROMA_HOST, port=CHROMA_PORT)
    coll = client.get_or_create_collection(COLLECTION)
    res = coll.query(query_embeddings=[qvec], n_results=N_CONTEXT)
    docs = (res.get("documents") or [[]])[0]
    ids = (res.get("ids") or [[]])[0]
    if not docs:
        print("No relevant notes found — the knowledge base may be empty.")
        return

    context = "\n\n".join(f"[Note {i + 1}: {ids[i]}]\n{docs[i]}" for i in range(len(docs)))
    payload = {
        "model": ASK_MODEL,
        "prompt": _PROMPT.format(context=context, question=question),
        "stream": False,
        "options": {"temperature": 0.3, "num_predict": NUM_PREDICT},
    }
    print(f"\n(thinking with {ASK_MODEL} over {len(docs)} relevant notes — a few minutes on CPU...)\n")
    r = requests.post(f"{OLLAMA_URL}/api/generate", json=payload, timeout=TIMEOUT)
    r.raise_for_status()
    answer = r.json().get("response", "").strip()

    print("=== ANSWER ===\n")
    print(answer or "(no answer)")
    print("\n=== SOURCES (most relevant notes) ===")
    for i, nid in enumerate(ids, 1):
        print(f"[Note {i}] {nid}")


if __name__ == "__main__":
    main()
