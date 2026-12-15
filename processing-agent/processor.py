"""
processor.py — the Processing Agent (Phase 5). Builds the "neural path".

Batch job (run nightly by cron, or manually). It:
  1. reads every note in Cleaned/,
  2. embeds each one with nomic-embed-text (via embedder.py),
  3. stores the vectors in ChromaDB,
  4. finds, for each note, its most semantically-similar neighbours (cosine),
  5. writes suggested wikilinks + theme clusters to Graph/ and a human-readable
     note in Suggested/ for you to approve.

It NEVER edits your notes — it only suggests. Connections come from the embeddings
(meaning), not from the summaries.
"""
from __future__ import annotations

import json
import logging
import os
import re
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import yaml

import embedder

_REL_RE = re.compile(r"\n## Related\n.*?(?=\n## |\Z)", re.DOTALL)

try:
    import chromadb
except ImportError:  # pragma: no cover
    chromadb = None

CLEANED = Path(os.environ.get("CLEANED_DIR", "/cleaned"))
GRAPH = Path(os.environ.get("GRAPH_DIR", "/graph"))
SUGGESTED = Path(os.environ.get("SUGGESTED_DIR", "/suggested"))
CHROMA_HOST = os.environ.get("CHROMA_HOST", "host.docker.internal")
CHROMA_PORT = int(os.environ.get("CHROMA_PORT", "8001"))
COLLECTION = os.environ.get("CHROMA_COLLECTION", "second_brain")
SIM_THRESHOLD = float(os.environ.get("SIM_THRESHOLD", "0.75"))  # cosine similarity cutoff
TOP_K = int(os.environ.get("TOP_K", "5"))                        # neighbours per note

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] processing-agent: %(message)s")
log = logging.getLogger("processing-agent")


# ---------- helpers ----------

def split_frontmatter(text: str):
    if text.startswith("---"):
        parts = text.split("---", 2)
        if len(parts) == 3:
            try:
                fm = yaml.safe_load(parts[1]) or {}
            except yaml.YAMLError:
                fm = {}
            return fm, parts[2].lstrip("\n")
    return {}, text


def load_notes() -> list[dict]:
    notes = []
    for p in sorted(CLEANED.rglob("*-cleaned.md")):
        fm, body = split_frontmatter(p.read_text(encoding="utf-8", errors="ignore"))
        nid = fm.get("source_file") or str(p.relative_to(CLEANED)).replace("\\", "/")
        notes.append({
            "id": nid,
            "body": body,
            "summary": str(fm.get("ai_summary", "") or ""),
            "tags": fm.get("ai_tags") or [],
            "entities": fm.get("ai_entities") or [],
            "hash": fm.get("source_hash", ""),
            "path": str(p.relative_to(CLEANED)).replace("\\", "/"),
        })
    return notes


def text_to_embed(n: dict) -> str:
    parts = [n["summary"], " ".join(map(str, n["tags"])), " ".join(map(str, n["entities"])), n["body"]]
    return "\n".join(p for p in parts if p).strip()


# ---------- main ----------

def main():
    if chromadb is None:
        log.error("chromadb client not installed — cannot run. (pip install chromadb-client)")
        raise SystemExit(1)

    GRAPH.mkdir(parents=True, exist_ok=True)
    SUGGESTED.mkdir(parents=True, exist_ok=True)

    notes = load_notes()
    if not notes:
        log.info("no cleaned notes in %s — nothing to process yet.", CLEANED)
        return
    log.info("loaded %d cleaned note(s)", len(notes))

    try:
        client = chromadb.HttpClient(host=CHROMA_HOST, port=CHROMA_PORT)
        coll = client.get_or_create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})
    except Exception as e:  # noqa: BLE001
        log.error("cannot reach ChromaDB at %s:%s — is the chromadb stack up? (%s)",
                  CHROMA_HOST, CHROMA_PORT, e)
        raise SystemExit(1)

    # 1+2+3: embed and store
    emb_map: dict[str, list[float]] = {}
    ids, embeds, docs, metas = [], [], [], []
    for n in notes:
        try:
            vec = embedder.embed(text_to_embed(n))
        except Exception as e:  # noqa: BLE001
            log.warning("embed failed for %s: %s", n["id"], e)
            continue
        if not vec:
            continue
        emb_map[n["id"]] = vec
        ids.append(n["id"])
        embeds.append(vec)
        docs.append(n["summary"] or n["body"][:500] or n["id"])
        metas.append({"tags": ", ".join(map(str, n["tags"])), "path": n["path"], "hash": n["hash"]})

    if not ids:
        log.warning("no embeddings produced — aborting.")
        return
    coll.upsert(ids=ids, embeddings=embeds, documents=docs, metadatas=metas)
    log.info("stored %d embedding(s) in ChromaDB collection '%s'", len(ids), COLLECTION)

    # 4: neighbours -> links
    links, seen = [], set()
    for nid, vec in emb_map.items():
        res = coll.query(query_embeddings=[vec], n_results=min(TOP_K + 1, len(ids)))
        rids = (res.get("ids") or [[]])[0]
        rdists = (res.get("distances") or [[]])[0]
        for tid, dist in zip(rids, rdists):
            if tid == nid:
                continue
            sim = 1.0 - float(dist)  # cosine distance -> similarity
            if sim < SIM_THRESHOLD:
                continue
            key = tuple(sorted((nid, tid)))
            if key in seen:
                continue
            seen.add(key)
            links.append({"source": nid, "target": tid, "score": round(sim, 3)})
    links.sort(key=lambda x: x["score"], reverse=True)
    log.info("found %d connection(s) at cosine >= %.2f", len(links), SIM_THRESHOLD)

    # 5: clusters via union-find over the link graph
    parent = {nid: nid for nid in emb_map}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for l in links:
        ra, rb = find(l["source"]), find(l["target"])
        if ra != rb:
            parent[ra] = rb
    groups: dict[str, list[str]] = {}
    for nid in emb_map:
        groups.setdefault(find(nid), []).append(nid)
    clusters = [sorted(g) for g in groups.values() if len(g) > 1]

    (GRAPH / "links.json").write_text(json.dumps(links, indent=2, ensure_ascii=False), encoding="utf-8")
    (GRAPH / "clusters.json").write_text(json.dumps(clusters, indent=2, ensure_ascii=False), encoding="utf-8")
    _write_suggested(links, clusters)
    write_related(notes, links)  # Option A: inject [[wikilinks]] so Obsidian Graph View shows the web
    log.info("done: %d links, %d theme cluster(s) -> Graph/ + Suggested/ + ## Related in notes",
             len(links), len(clusters))


def _write_suggested(links: list[dict], clusters: list[list[str]]):
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    out = [
        "---", "type: link-suggestions", f"created: {today}",
        "tags: [second-brain, suggested, links]", "---", "",
        f"# Suggested Links — {today}", "",
        f"_{len(links)} connection(s) found by the Processing Agent. "
        "Approve one by adding the wikilink into your note; ignore to let it age out._", "",
    ]
    out.append("## Connections")
    out += [f"- **{l['score']:.2f}** · `{l['source']}` ↔ `{l['target']}`" for l in links] or ["_None above threshold yet — add more notes._"]
    if clusters:
        out += ["", "## Themes (clusters)"]
        out += [f"{i}. " + ", ".join(f"`{x}`" for x in c) for i, c in enumerate(clusters, 1)]
    (SUGGESTED / f"Links — {today}.md").write_text("\n".join(out), encoding="utf-8")


def write_related(notes: list[dict], links: list[dict]):
    """Inject a `## Related` section of [[wikilinks]] into each cleaned note.

    This is what makes the semantic web visible in Obsidian's Graph View — it links
    related CLEANED notes to each other. Idempotent: the old `## Related` section is
    stripped and rewritten each run. Does NOT touch frontmatter/source_hash, so the
    capture agent's dedup is unaffected. Requires Cleaned mounted read-write.
    """
    by_id = {n["id"]: n for n in notes}
    nbrs: dict[str, list[tuple[str, float]]] = defaultdict(list)
    for l in links:
        nbrs[l["source"]].append((l["target"], l["score"]))
        nbrs[l["target"]].append((l["source"], l["score"]))

    written = 0
    for nid, note in by_id.items():
        cp = CLEANED / note["path"]
        try:
            text = cp.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        text = _REL_RE.sub("", text).rstrip() + "\n"  # strip any previous ## Related

        related = sorted(set(nbrs.get(nid, [])), key=lambda x: x[1], reverse=True)[:TOP_K]
        if related:
            block = ["", "## Related", "_Semantically linked by the Processing Agent:_", ""]
            for tid, score in related:
                t = by_id.get(tid)
                if t:
                    block.append(f"- [[{Path(t['path']).stem}]] · {score:.2f}")
            text = text.rstrip() + "\n" + "\n".join(block) + "\n"
        try:
            cp.write_text(text, encoding="utf-8")
            written += 1
        except OSError as e:  # noqa: BLE001
            log.warning("cannot write ## Related into %s: %s", note["path"], e)
    log.info("wrote ## Related into %d cleaned note(s)", written)


if __name__ == "__main__":
    main()
