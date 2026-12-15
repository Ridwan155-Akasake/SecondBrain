# SecondBrain

> 🧪 **Beta / experimental.** Runs 24/7 on my homelab. The AI stages work, but they're too slow on
> the current low-power server, so they wait on a GPU node.
> Part of the [LifeQuest ecosystem](https://github.com/Ridwan155-Akasake/LifeQuest).

A self-hosted "second brain": anything I capture from my phone, my voice or a meeting recording
is turned into clean, linked Markdown notes in an Obsidian vault. All of it runs locally in
Docker, with local models through Ollama.

This repo is the **code only**. My own vault and notes are private.

## Architecture

```mermaid
flowchart LR
  subgraph Capture
    TG[Telegram bot<br/>text · photos · links · files · voice]
    MR[Meeting recordings<br/>audio / video drop folders]
  end

  TG --> IN[(Inbox/<br/>Markdown + frontmatter)]
  TG -->|voice .ogg| WW[whisper-worker<br/>faster-whisper]
  WW --> IN
  MR --> MW[meeting-worker<br/>WhisperX · alignment · pyannote · translate]
  MW --> MT[(Meetings/<br/>speaker-labelled transcripts)]

  IN --> CA[capture-agent<br/>summarize + tag via Ollama]
  CA --> CL[(Cleaned/)]
  CL --> PA[processing-agent<br/>nomic-embed-text → ChromaDB]
  MT --> PA
  PA --> GR[(Graph/<br/>links · clusters)]
  PA --> SU[(Suggested/<br/>links + quest ideas to approve)]
  PA --> ASK[ask.py<br/>RAG Q&A with citations]

  TG <-->|chat| AG[Telegram → Claude Code bridge<br/>writes LifeQuest quests]
  SU -->|approved| LQ[LifeQuest / HQ]
```

**Rules the whole pipeline follows**
- Raw captures are never modified. Each stage writes to its own folder.
- Every stage can be re-run: work is deduplicated by content hash in the note's own frontmatter.
- AI only **suggests** links, quests and tasks. A person approves them.

## Services

| Folder | What it does | Main tech |
|---|---|---|
| [`secondbrain-bot/`](secondbrain-bot/) | Telegram capture into `Inbox/`; reminders ("remind me…", "randomly 3 times over 2 days"); approval buttons; a chat bridge to headless Claude Code that writes LifeQuest quests | python-telegram-bot, SQLite |
| [`whisper-worker/`](whisper-worker/) | Transcribes voice notes as they arrive | faster-whisper (`small.en`, int8), watchdog |
| [`meeting-worker/`](meeting-worker/) | Turns meeting recordings into speaker-labelled transcripts with an English translation and an AI title | WhisperX, wav2vec2 alignment, pyannote 3.1, Ollama |
| [`capture-agent/`](capture-agent/) | Cleans each capture: summary, tags, extracted links → `Cleaned/` | Ollama, watchdog |
| [`processing-agent/`](processing-agent/) | Embeds notes, finds related notes and theme clusters, suggests links; `ask.py` for RAG search | nomic-embed-text, ChromaDB |
| [`ollama/`](ollama/), [`chromadb-prep/`](chromadb-prep/) | Local model server and vector store | Ollama, ChromaDB |

Sync between Windows, the server and the phone is Syncthing (not in this repo).

## Meeting worker

Recordings dropped into a watched folder (personal or team/agency) come out as:

1. **Transcript:** WhisperX `medium` with automatic language detection, word-level alignment,
   and speakers labelled by pyannote diarization. Same-speaker lines are grouped and repeated
   words collapsed ("Okay? ×26").
2. **English translation:** a second WhisperX pass when the meeting isn't in English (I work in English and Bangla).
3. **Title + file name:** a local LLM (`llama3.2:3b` through Ollama) names the file
   `YYYY-MM-DD-short-title.md`.
4. **Two outputs:** an Obsidian note with frontmatter for my vault, and a clean copy for a
   shared team folder.

**Next:** meeting briefs. A local LLM would write a summary, decisions and action items, and the
action items would go to HQ as tasks waiting for approval. Without a GPU, this is the step that
doesn't fit: a one-hour meeting already takes 60–100 minutes on CPU before any summarizing.

## Why this needs a GPU

Everything above runs on a 4-core, 2 GHz homelab APU with about 10 GB of RAM. Measured there:

| Workload | On the homelab CPU | What a GPU unlocks |
|---|---|---|
| Meeting transcription (WhisperX medium + diarization + translation) | **60–100 min per hour** of audio | Batch size 8+ and the large model; same-day briefs |
| One embedding call (nomic-embed-text) | **~115 s**, often timed out | Re-embed the whole vault nightly; live "related notes" |
| RAG "ask your brain" | Too slow to be practical | Q&A from Telegram in seconds |
| Two agents sharing one Ollama | Both time out | Parallel agents |
| Vision (classify photos and screenshots) | Not possible | New capture type |

The plan, and the open questions about which accelerators to test, are in
[LifeQuest → GPU workloads](https://github.com/Ridwan155-Akasake/LifeQuest/blob/main/docs/ecosystem/gpu-workloads.md).

## Run it

Each service is its own Docker Compose project. Copy `.env.example` to `.env` in the repo root,
fill it in, then start whichever services you want:

```bash
cp .env.example .env            # paths + secrets (never committed)
cd ollama && docker compose up -d && cd ..
docker exec ollama ollama pull llama3.2:3b && docker exec ollama ollama pull nomic-embed-text
cd secondbrain-bot && docker compose --env-file ../.env up -d --build && cd ..
cd meeting-worker  && docker compose --env-file ../.env up -d --build && cd ..
```

Paths default to `./data/...` so it runs anywhere. On my server they point at the Syncthing-shared vault.

## Status

| Stage | Status |
|---|---|
| Telegram capture, reminders, approvals | ✅ running daily |
| Voice transcription | ✅ running |
| Meeting transcription + diarization + translation | ✅ running (slow on CPU) |
| Capture agent | ✅ built |
| Embeddings + suggested links | ✅ ran on the full vault; too slow to keep live |
| RAG Q&A | 🧪 works, too slow |
| Meeting briefs → HQ tasks | 📝 planned, needs GPU |
| Vision | 📝 planned, needs GPU |
