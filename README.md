# meetscribe

A meeting transcriber and note-taker for Linux. It records your mic and your speakers,
transcribes live on the GPU, and writes meeting notes. You drive it from a keyboard-first
Textual TUI or the `meetscribe` CLI.

## What runs where

| Step | Model | Where |
|---|---|---|
| Speech to text | Whisper-Hindi2Hinglish-Prime (large-v3 fine-tune, Roman-script Hinglish) | Local GPU |
| Speakers | NeMo TitaNet-small voice embeddings | Local |
| English pass | MiniCPM5-2B via llama.cpp | Local GPU |
| Notes | Groq `qwen/qwen3.8-27b` | **Cloud** (fallback: MiniCPM5-2B, local) |

**Audio never leaves the machine.** By default, the transcript text is sent to
api.groq.com to write the notes. When there is no Groq key, or a Groq call fails,
meetscribe uses the local model for the notes. To keep everything on the machine:

```toml
# ~/.config/meetscribe/config.toml
[notes]
backend = "local"
```

Tell meeting participants that you are recording and transcribing, where the law requires it.
With the Groq backend, the transcript is processed by a third party.

## Notes

The cloud model doesn't write the notes document. It returns structured JSON items:
decisions, action items, open questions and who said what, each citing a transcript time.
meetscribe drops any item whose time is not near a real transcript line or whose speaker is
not in the meeting, then renders the Markdown itself. Long meetings are split into parts that
fit Groq's free tier (7,000 input tokens a minute), and one merge call combines the parts.

## Groq key

meetscribe reads `$GROQ_API_KEY`, or else the desktop keyring:

```sh
secret-tool store --label='meetscribe Groq' meetscribe-provider groq
```

## Use

```sh
meetscribe doctor     # check GPU, models, audio and llama-server
meetscribe start      # start recording (starts the daemon if needed)
meetscribe mark "pricing decision"
meetscribe stop       # finish: re-transcribe from audio, English pass, final notes
meetscribe list
meetscribe show ID    # a meeting's notes (--transcript for the transcript)
meetscribe            # the TUI
```

Meetings are stored under `~/.local/share/meetscribe/meetings/`, with the audio,
the transcript and the notes. Models go in `~/.local/share/meetscribe/models/`.

Design: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md). Plan: [docs/PLAN.md](docs/PLAN.md).
