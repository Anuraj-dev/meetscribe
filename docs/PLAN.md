# meetscribe plan

Status: building v1 (2026-11-12). Interfaces: [ARCHITECTURE.md](ARCHITECTURE.md).

## Goal

Press one key when a meeting starts. Watch the transcript appear live, see running notes,
and get the final notes when you stop: TL;DR, decisions, action items, open questions.
Browse and search past meetings later. Everything runs on this laptop; no audio or
text leaves it.

## Machine facts (checked 2026-11-12)

- RTX 5050 Laptop, 8 GB VRAM, driver 615.78; 16 cores; 22 GB RAM.
- PipeWire 1.6.9 with pulse compatibility. `ffmpeg -f pulse` captures
  `@DEFAULT_MONITOR@` (what you hear) and `@DEFAULT_SOURCE@` (your mic) in one
  process; a 2 s test of both worked.
- `whisper-cpp` 1.9.5 (pacman) is **CPU-only**: only `libggml-base` is installed, no CUDA backend.
- LM Studio ships CUDA `llama-server` builds under `~/.lmstudio/extensions/backends/`.
- Already downloaded: `MiniCPM5-2B-Q4_K_M.gguf`, `MiniCPM-V-4_7-1B` (vision; not needed).
- Not yet downloaded: `openbmb/MiniCPM5-1B-GGUF`, the newest MiniCPM ~1B text model
  (1.08B params, 128K context, has a thinking switch).

## Pipeline

```
 mic ─────────┐                      ┌─► transcript.jsonl ─► TUI transcript pane
              ├─ ffmpeg (2 tracks) ─► VAD chunks ─► Whisper ─┤
 speakers ────┘   │                                          └─► every ~3 min ─► MiniCPM5-1B ─► running notes
                  ▼                                                                 on stop ─► notes.md
          audio/me.opus, audio/others.opus (saved as they record; survives crashes)
```

1. **Capture.** One ffmpeg process records two mono 16 kHz tracks: `me` (mic) and
   `others` (speaker monitor). It works with any meeting app (Meet in the browser,
   Zoom, Discord). Two tracks give free speaker labels, **You** and **Others**, with no
   diarization model. Audio is written to disk as it arrives.
2. **Transcribe.** Silero VAD cuts speech into segments of up to ~15 s. Each segment
   goes to Whisper `large-v3-turbo` and lands in `transcript.jsonl` with
   `{t_start, t_end, speaker, text}`. Target: text appears about 5–10 s after it's said.
   - Engine: `faster-whisper` on CUDA (it runs in the same Python process as the TUI).
     Fallback: a CUDA build of whisper.cpp (`whisper-server`). The installed one is CPU-only.
3. **Summarize.** `llama-server` (LM Studio's CUDA build) serves MiniCPM5-1B Q4_K_M on
   localhost.
   - *Live notes:* every ~3 min, send the previous notes plus only the new transcript, and
     get updated notes back. Thinking off for speed.
   - *Final notes:* on stop, send the whole transcript in one call (a 1 h meeting is
     about 12–15K tokens, which fits the 128K context). Thinking on. The output is
     structured: TL;DR, key points, decisions, action items (owner, due, timestamp),
     open questions. Every item cites a transcript timestamp, so you can jump to it and check.
   - If the 1B notes are weak in M0, use MiniCPM5-2B (already downloaded) for the final notes.
4. **Store.** Plain files, one folder per meeting:
   `~/.local/share/meetscribe/meetings/<YYYY-MM-DD_HHMM>-<title>/`
   with `audio/`, `transcript.jsonl`, `notes.md`, `meta.json`. Add SQLite FTS only once
   search needs it.

VRAM budget: Whisper turbo (int8 or fp16) ~1.5–2.5 GB + MiniCPM5-1B Q4 ~1 GB plus KV cache.
That fits easily in 8 GB, even next to a browser.

## UI: Textual TUI (recommended)

Why a TUI over a GUI:
- It's keyboard-first, which fits Omarchy/Hyprland. Float it beside the meeting window.
- It's the fastest to build, and it shares a process with the Python STT. No IPC or web
  build step.
- It still has scrollable panes, a list, search, and mouse support.

A Quickshell panel or a local web UI could come later on top of the same files.
They aren't part of v1.

```
┌ meetscribe ─────────────────────────────── ● REC 00:23:41 ─ GPU ok ┐
│ Meetings        │ Transcript                  │ Notes (live)        │
│ ▸ Today 21:04 ● │ 21:26:10 Others  we should  │ TL;DR               │
│   Nov 10 Standup│   ship the beta Friday...   │ - Beta targets Fri  │
│   Nov 09 Review │ 21:26:18 You  ok, I'll own  │ Decisions           │
│                 │   the release notes         │ - Ship beta Fri     │
│                 │ ...                         │ Action items        │
│                 │                             │ - You: rel. notes   │
│                 │                             │   [21:26:18]        │
├─────────────────┴─────────────────────────────┴─────────────────────┤
│ r rec/stop  m mark  s summarize now  / search  ⏎ jump  e export  q  │
└─────────────────────────────────────────────────────────────────────┘
```

Keys: `r` start/stop · `m` mark the current moment as important (the summary weights
it) · `s` refresh notes now · `/` search transcript or meetings · `⏎` on a note item
jumps to its timestamp · `e` export `notes.md` to the clipboard or a file ·
`tab` switch pane · `j/k` move.

CLI for scripts and Hyprland binds: `meetscribe record`, `meetscribe stop`,
`meetscribe summarize <dir>`, `meetscribe` (opens the TUI).

## Stack

Python 3.12 + `uv`, Textual, faster-whisper (CTranslate2 CUDA), silero-vad, httpx to
llama-server's OpenAI-compatible API, and ffmpeg as a subprocess.

## Milestones

- **M0, benchmarks (do first).**
  - Record a real 10–20 min meeting.
  - Measure Whisper turbo speed and accuracy on the RTX 5050. Check that Blackwell
    (sm_120) works with CTranslate2's CUDA; if not, build whisper.cpp with CUDA.
  - Compare MiniCPM5-1B and 2B notes on that transcript.
  - Exit: chosen STT engine and model, live latency under 10 s, notes with no
    invented action items.
- **M1, headless pipeline.** `meetscribe record`/`stop`/`summarize` write the meeting
  folder. Tests on a fixture recording.
- **M2, live TUI.** Three panes, live transcript, rolling notes, marks.
- **M3, history.** Meeting list, rename, search, export, delete.

## v2 milestones (2026-11-24)

Measured on the 58-min meeting of 2026-11-23: stop → notes took about 8–9 min. Refine
re-transcribed the whole meeting on the GPU (~4 min), the English pass took ~1.7 min, and
Groq final notes ~2.5 min with repeated 429s. Refine decodes each window once (forced `en`,
the Hinglish fine-tunes' Roman mode); the en+hi double decode only runs with
`language = "auto"`.

Order (reviewed with GPT 6.2 Sol). Each step ships alone and has its own gate.

1. **Replay real meetings and measure.** Replay decodes saved tracks with ffmpeg (soundfile
   rejected most real archives). Log each end-of-meeting stage. Record a baseline: CPU,
   process-tree RSS, VRAM, stop → transcript/English/notes.
2. **Model screen.** Prime fp16 vs Prime `int8_float16` vs Apex `int8_float16` on VOISU's
   40 Hinglish + 40 English + 12 negative clips, same decode settings. Gate: ≤ +2 WER points
   per language, no new name/number errors, ≥ 15% less VRAM. Then confirm on 30–50
   hand-labelled windows from a real meeting. Keep fp16 if inconclusive.
3. **Transcribe once.** Live decodes remote audio in 8–20 s windows (close at a ≥ 1 s pause
   or 20 s), with word timestamps. Speaker embeddings stay per short VAD chunk and are
   cached; each word takes the label of the chunk it overlaps. On stop, refine only
   re-clusters on the CPU and relabels words: no Whisper calls after the last window
   drains. Live notes use a committed segment sequence, not `max(t1)`, so late remote rows
   are not skipped. `meetscribe refine` stays as an explicit full re-decode. Gates: p95
   remote word → display ≤ 22 s, ≥ 95% usable word alignment, speaker-attributed WER
   within 2 points of today's final transcript.
4. **Rest of the stop spike.** Reuse embeddings, avoid full-track PCM copies, check
   clustering memory on long meetings, and stop Groq notes from waiting on the English
   pass. Only move more work live if measurements say so.
5. **Google Meet.** A Chrome MV3 extension → Native Messaging host (`meetscribe
   native-host`) → daemon, events in `screen_events.jsonl`.
   - First: drop mic speech while muted in Meet (meetscribe records the OS mic, which
     Meet's mute does not touch). Unknown or stale state keeps speech.
   - Then real speaker names: per-track sample anchors, a filtered overlap matrix +
     Hungarian assignment with abstention, provenance on speakers, a VoiceBook runner-up
     margin. Gate: zero false names on a labelled real Meet call.
   - Then the record prompt on joining a call, the calendar title (ICS, OAuth fallback),
     and an AI title only when the title is blank.

## Risks

- **A 1B model invents things.** Mitigations: a strict prompt, every item must cite a
  timestamp, drop items whose timestamp has no supporting text, 2B fallback.
- **Hindi/Hinglish.** Turbo handles Hindi but is weaker on code-mixed speech. Notes stay
  in English either way.
- **Echo.** If you don't wear headphones, the mic also picks up the others' audio and
  their words appear twice. Prefer headphones; later, drop "You" segments that
  closely match an "Others" segment at the same time.
- **Consent.** Tell participants you're recording/transcribing where that's required.

## Decisions (2026-11-12)

- Languages: English and Hinglish in, English notes out. STT language is `auto`.
- Speakers: you are named from `me_name` (default: your username, capitalized).
  Other voices are split per person with TitaNet-small embeddings. Rename them in
  the TUI and, if you like, remember the voice, so known people are named
  automatically next time.
- LLM: **MiniCPM5-2B** is the default. In the M0 test on a Hinglish snippet,
  MiniCPM5-1B missed an action item and garbled the decisions. It also failed strict
  JSON schemas and broke with thinking on. The 2B with thinking got everything
  right in 5.8 s. The 1B is still a config option (`llm.model`).
- STT: faster-whisper large-v3-turbo fp16 on the GPU runs at ~17x real time.
  CTranslate2 4.9 works on the RTX 5050 (sm_120).
- Recording lives in a daemon, so the Omarchy bar plugin works with no TUI open.
- Plugin: `raja.meetscribe`, an Omarchy shell (Quickshell) bar widget plus a
  quick-controls panel.
