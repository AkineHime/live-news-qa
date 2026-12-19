# Live News Q&A

Turns a live news broadcast into text as it airs, and answers questions about it. Every answer points to the exact moment it was said.

```
YouTube live / stream URL / video file
        │  yt-dlp resolves the audio stream
        ▼
ffmpeg ── 16 kHz mono PCM, read in 1 s blocks
        │
        ▼
faster-whisper (CUDA float16 → CPU int8 fallback)   rolling buffer, VAD
        │  timestamped segments
        ▼
SQLite + FTS5 ──────────────► SSE ──► live transcript in the browser
        │
        ▼  question
context selection (whole transcript, or keyword hits + last 15 min)
        │
        ▼
Gemini ──► answer with [hh:mm:ss] citations ──► click to jump in the transcript
```

## Features

- **Any source:** YouTube live streams, other yt-dlp-supported sites, direct
  HLS/HTTP streams, or a local video/audio file. *Pace like live* plays recorded
  media at real speed, which is handy for demos.
- **Live transcript:** new sentences stream into the dashboard over server-sent
  events, with timestamps, search highlighting and a "jump to live" button.
- **Grounded Q&A:** Gemini answers *only* from the transcript and cites
  timestamps. Clicking a citation scrolls the transcript to that moment.
- **Several streams at once:** each session runs in its own worker and shares
  one Whisper model on the GPU.
- **Persistent:** sessions and transcripts live in SQLite, so you can come back
  and ask about yesterday's broadcast.

## Performance

On a laptop RTX 3050 (6 GB) with `WHISPER_MODEL=small` (CUDA float16), each
12-second chunk takes about **0.3–0.4 s to transcribe, roughly 35× faster than real
time**. A live DW News stream stayed under 15 s behind the broadcast. The headroom
is what lets several streams share one GPU.

## How the streaming transcription works

Whisper is built for complete clips, not endless streams. Cutting audio every N
seconds would split words at chunk edges, so the worker keeps a **rolling
buffer**:

1. ffmpeg's audio is appended to the buffer in 1-second blocks.
2. Every `CHUNK_SECONDS` (default 12 s), the buffer is transcribed with voice
   activity detection, so silence and music are skipped.
3. Segments that end more than 1.5 s before the buffer's end, **and are followed
   by a pause**, are **committed**: saved and pushed to the browser. Everything
   after is **held back**, because it might be cut mid-word.
4. The buffer is cut **in the middle of that pause** (word-level timestamps, at
   least 0.3 s of silence). The held-back audio is transcribed again together
   with the next chunk. Cutting where speech is continuous makes Whisper hear the
   tail of the last word twice: in testing, "…city corporation | has closed…"
   came out as "immigration has closed". Cutting at pauses removed that.
5. If a speaker never pauses and the buffer passes 2.5 chunks, everything is
   committed anyway, which bounds latency.

Every segment keeps its offset from the start of the stream, which is where
the `[hh:mm:ss]` citations come from.

## Answering questions

A long broadcast still fits comfortably in Gemini's context window. Three hours
of speech is about 30k words. So the default is to send **the whole timestamped
transcript**. Past `FULL_CONTEXT_CHARS`, the context switches to **SQLite FTS5
(BM25) keyword hits plus the latest 15 minutes**. When over budget, keyword hits
are kept first and the recent window is filled newest-first.
The system prompt requires every claim to be cited and tells Gemini to say so
when the transcript doesn't cover the question.

## Quickstart

Requirements: Python 3.10+, [ffmpeg](https://ffmpeg.org/) on `PATH` (`winget install Gyan.FFmpeg`),
a [Gemini API key](https://aistudio.google.com/apikey), and optionally an NVIDIA GPU.

```bash
python -m venv .venv
.venv\Scripts\activate            # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
copy .env.example .env            # then paste your GEMINI_API_KEY into .env
python -m newstracker             # http://127.0.0.1:8000
```

Paste a YouTube live URL (any 24/7 news channel's live stream works) and click
**Start tracking**. The first lines appear after about 15 seconds. The Whisper
model downloads on first use.

## Limits

- Speed is measured, but the accuracy of the transcript and the answers is not yet.
- Questions need a Gemini API key, and the transcript is sent to Google to answer them.

## Configuration (`.env`)

| Variable | Default | |
|---|---|---|
| `GEMINI_API_KEY` | none | required for questions |
| `GEMINI_MODEL` | `gemini-2.5-flash` | any Gemini text model |
| `WHISPER_MODEL` | `small` | `tiny` … `large-v3` |
| `WHISPER_DEVICE` | `auto` | `auto` tries CUDA float16, then CPU int8 |
| `WHISPER_LANGUAGE` | auto-detect | e.g. `en`, `hi`, `ta` |
| `CHUNK_SECONDS` | `12` | lower means lower latency but less context per pass |
| `FULL_CONTEXT_CHARS` | `400000` | above this, retrieval replaces the full transcript |

## API

| | |
|---|---|
| `POST /api/sessions` `{source, pace_realtime}` | start tracking |
| `GET /api/sessions` · `GET /api/sessions/{id}` | list / inspect |
| `POST /api/sessions/{id}/stop` · `DELETE /api/sessions/{id}` | stop / delete |
| `GET /api/sessions/{id}/segments?since_id=` | transcript |
| `GET /api/sessions/{id}/search?q=` | full-text search |
| `GET /api/sessions/{id}/events` | live SSE: `segment`, `status`, `meta` events |
| `POST /api/sessions/{id}/ask` `{question}` | grounded answer with citations |

## Project layout

```
newstracker/
  ingest.py       yt-dlp source resolution + ffmpeg audio reader
  transcriber.py  faster-whisper wrapper (GPU/CPU), commit/hold-back logic
  pipeline.py     per-session worker thread, shared model, event fan-out
  store.py        SQLite schema, FTS5 search
  qa.py           context selection, prompt, Gemini call
  app.py          FastAPI routes + SSE
  static/         dashboard (vanilla JS, no build step)
tests/            pytest: store, streaming commit logic, QA, API (no GPU or key needed)
```

```bash
python -m pytest -q
```
