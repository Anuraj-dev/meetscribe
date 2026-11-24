<h1 align="center">meetscribe</h1>

<p align="center">
  Local meeting transcriber and note-taker for Linux.<br />
  Record your mic and speakers, read a live transcript, and get notes when the meeting ends.
</p>

<p align="center">
  <a href="#running-it">Run it</a>
  ·
  <a href="#how-it-works">How it works</a>
  ·
  <a href="#documentation">Docs</a>
  ·
  <a href="plugin/raja.meetscribe/README.md">Omarchy plugin</a>
</p>

<p align="center">
  <img src="docs/tui-screenshot.svg" alt="The meetscribe terminal UI during a recording, with the meeting list, a live transcript with speaker names and timestamps, and live notes with a TL;DR and decisions" />
</p>

meetscribe records two tracks while a meeting runs: your microphone, and whatever plays through your speakers. Whisper transcribes both live and writes Hinglish in Roman script. It separates remote speakers by their voices, so you can name them. When you stop, it re-groups the remote voices over the whole meeting without transcribing anything again, translates the transcript to English, and writes notes with a TL;DR, decisions, action items, open questions and a who-said-what list.

A background daemon does the work. The `meetscribe` CLI, the terminal UI and an Omarchy bar plugin all send commands to it over a Unix socket. The defaults need an NVIDIA GPU. By default, notes come from Groq, which receives the transcript text. Audio never leaves your machine. Set `notes.backend` to `local` to keep the text there too.

## What you get

- **Two tracks, saved as you go.** One ffmpeg process records your default microphone as `me`, and another records the default monitor source as `others`. Each track is written to Opus at 32 kbps while it records, so the audio survives a crash.
- **Live Hinglish transcript.** Silero VAD cuts each track into speech chunks. Chunks are grouped into windows that close at a pause of 1 second or at 20 seconds, and Whisper-Hindi2Hinglish-Apex decodes each window once, with word timings, on CUDA in int8_float16. It writes Roman-script Hinglish. Names in `stt.keyterms` bias Whisper toward your spellings.
- **Speakers from voices.** TitaNet-small makes a voice embedding for each remote chunk. A chunk joins an existing speaker at a cosine of 0.5 or higher. Rename a speaker with `meetscribe rename`. Add `--remember` while the meeting is recording, and later meetings name that voice automatically at 0.6 or higher.
- **Speakers fixed when you stop.** The voice embeddings kept from the live pass are clustered offline over the whole meeting, and each word takes its chunk's new speaker. This runs on the CPU in well under a second. `meetscribe refine` still re-transcribes the saved audio when you want a second decode.
- **Notes you can check.** Groq returns decisions, action items, open questions and who-said-what as JSON, and each item cites a transcript time. meetscribe drops any item whose time is not within 15 seconds of a real transcript line, then renders the Markdown itself.
- **Local notes as a fallback.** With `notes.backend = "local"`, MiniCPM5-2B writes the notes on your machine. The same local model takes over when there is no Groq key or a Groq call fails.
- **One daemon, three ways in.** The Textual TUI and the `meetscribe` CLI share one daemon. In the TUI, `r` starts or stops, `m` marks, `s` summarizes, `/` searches and `e` exports the notes. The Omarchy bar plugin shows the recording state and elapsed time.

## Running it

Run meetscribe from the checkout with uv. `.python-version` pins Python 3.12.

### Requirements

- Linux with PulseAudio or PipeWire. `pactl list short sources` must list a `.monitor` source, which is how system audio is captured.
- `ffmpeg` on your PATH, with the libopus encoder.
- An NVIDIA GPU with CUDA. The defaults run Whisper and the local model on it.
- `llama-server`. By default meetscribe uses the newest LM Studio CUDA build under `~/.lmstudio/extensions/backends/`, then any `llama-server` on your PATH. Set `llm.server_bin` to use another binary.
- The model files listed below.
- A Groq API key, if you want cloud notes.

### Install

```sh
uv sync
uv run meetscribe doctor
```

`doctor` prints PASS or FAIL for the GPU, ffmpeg, the audio monitor, the model files, llama-server and the daemon. Fix each FAIL before you record.

### Model files

meetscribe does not download models. Put these files at the default paths, or change the paths in `config.toml`.

| Model | Default path | Used for |
| --- | --- | --- |
| Whisper-Hindi2Hinglish-Apex, converted to CTranslate2 (below) | `~/.local/share/meetscribe/models/whisper-hinglish-apex` | Transcript |
| Silero VAD | `~/.local/share/meetscribe/models/sherpa/silero_vad.onnx` | Speech chunks |
| NeMo TitaNet-small | `~/.local/share/meetscribe/models/sherpa/nemo_en_titanet_small.onnx` | Speaker voices |
| MiniCPM5-2B, Q4_K_M GGUF | `~/.lmstudio/models/openbmb/MiniCPM5-2B-GGUF/MiniCPM5-2B-Q4_K_M.gguf` | English pass, and local notes |

Apex has no published CTranslate2 build. Convert it once, in a throwaway venv so meetscribe's own environment stays small:

```sh
uv venv --python 3.12 /tmp/ct2-conv
uv pip install --python /tmp/ct2-conv/bin/python ctranslate2==4.8.2 transformers==4.56.1 torch==2.9.1 \
  --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple --index-strategy unsafe-best-match
hf download Oriserve/Whisper-Hindi2Hinglish-Apex --revision f3214eed20b4e4d4144e739982d911f87b9cb223 \
  --local-dir /tmp/apex-hf --include "model.safetensors" --include "*.json"
/tmp/ct2-conv/bin/ct2-transformers-converter --model /tmp/apex-hf \
  --output_dir ~/.local/share/meetscribe/models/whisper-hinglish-apex \
  --copy_files tokenizer.json preprocessor_config.json --quantization float16 --low_cpu_mem_usage
```

To use Whisper-Hindi2Hinglish-Prime instead (CTranslate2 build: Hub84/faster-whisper-hinglish-prime), set `stt.model` to its folder and `stt.compute_type = "float16"`.

### Groq key

meetscribe reads `GROQ_API_KEY` first, then the desktop keyring entry.

```sh
export GROQ_API_KEY=your-key
# or store the key in the keyring
secret-tool store --label='meetscribe Groq' meetscribe-provider groq
```

### Record a meeting

```sh
meetscribe start --title "Design sync"
meetscribe mark "pricing decision"
meetscribe stop
meetscribe list
meetscribe show ID --transcript
```

`start` starts the daemon if it is not running. When systemd is available, the daemon runs as the user unit `meetscribe-daemon`, so closing the terminal does not stop it. `stop` returns once the meeting is saved, and the notes finish in the background.

| Command | What it does |
| --- | --- |
| `meetscribe` | Open the terminal UI |
| `meetscribe toggle` | Start a meeting, or stop the current one |
| `meetscribe status` | Show the daemon state and the last transcript lines. `--json` prints the raw state |
| `meetscribe summarize [ID]` | Regenerate the final notes. `--live` regenerates the live notes |
| `meetscribe refine [ID]` | Redo a finished meeting from its audio: transcript, speakers, English and notes |
| `meetscribe rename ID SPEAKER_ID NAME` | Rename a speaker. `--remember` keeps the voice for later meetings |
| `meetscribe doctor` | Check the machine, the models and the daemon |

Each meeting is a folder under `~/.local/share/meetscribe/meetings/` with `audio/`, `transcript.jsonl` and `meta.json`, plus the notes as `notes.md` and `notes.json`. The daemon log is `~/.local/share/meetscribe/daemon.log`.

### Google Meet mute

meetscribe records your OS microphone, which stays live when you mute in Google Meet. The Chrome extension in `extension/` tells meetscribe when your Meet mic is off, and mic speech from those stretches is left out of the transcript. Without the extension, everything you say is transcribed, as before.

1. Open `chrome://extensions`, turn on **Developer mode**, click **Load unpacked** and pick the `extension/` folder of this checkout.
2. Check that the extension ID is `hjehfenajpcilameockomcmijnkegkpj`. The `key` in `manifest.json` fixes it.
3. Register the native messaging host, then restart Chrome:

   ```sh
   uv run meetscribe native-host install
   ```

   This writes `~/.config/google-chrome/NativeMessagingHosts/com.meetscribe.host.json` and a `native-host` launcher in `~/.local/share/meetscribe/`. The launcher runs the Python that ran `install`, so run it again if you move the checkout.

The daemon log shows `meet abc-defg-hij: mic muted at 12.3s` on each change and `dropped mic speech …: muted in Meet` for each skipped chunk. `meetscribe status --json` shows the current state under `meet`. If Chrome stops reporting for 6 seconds, meetscribe keeps your speech again. If two Meet tabs are in calls and disagree, speech is kept. The muted audio is still saved in `audio/me.ogg`, but `meetscribe refine` and replays skip it. The extension reads Meet's English labels, so with Meet in another language your speech is always kept.

### Tests

```sh
uv run pytest -m 'not gpu'
```

Tests marked `gpu` need the CUDA GPU and the model files.

## Configuration

Settings come from `~/.config/meetscribe/config.toml`. Keys you leave out keep their defaults.

| Key | Default | Effect |
| --- | --- | --- |
| `notes.backend` | `groq` | `local` keeps the notes on your machine |
| `notes.groq_model` | `qwen/qwen3.8-27b` | Groq model that writes the notes |
| `notes.live_interval_s` | `180` | Seconds between live note refreshes |
| `stt.keyterms` | `[]` | Names and jargon. Whisper is biased toward these spellings, and the English pass keeps them |
| `stt.language` | `en` | Whisper language. `en` is the Hinglish mode of the default model. `auto` tries each language in `stt.languages` |
| `audio.mic` and `audio.speakers` | `@DEFAULT_SOURCE@` and `@DEFAULT_MONITOR@` | PulseAudio source names |
| `llm.server_bin` | empty | Path to llama-server. Empty finds it automatically |
| `speakers.expected_others` | `0` | Remote voices you expect in a meeting. `0` estimates the count |

```toml
# ~/.config/meetscribe/config.toml
[notes]
backend = "local"
```

## How it works

During a meeting, each track goes through Silero VAD and then Whisper. Remote chunks pass through the speaker tracker as they arrive. Live notes refresh every 180 seconds when new speech has come in.

Stopping saves the meeting first. Then, in the background, the remote voices are clustered over the whole meeting from the embeddings kept during the live pass, and the transcript is rebuilt from the live words. Nothing is transcribed twice. The English pass translates each line with the local model, in chunks of 12 lines with 4 earlier lines as context. A line that is still in a non-Latin script after one retry is kept as written and flagged. Finally, the final notes are written. `meetscribe status` shows progress.

Cloud notes arrive as JSON, not Markdown. Long meetings are split into parts of about 10,000 characters, which keeps each request under Groq's free-tier limit of 7,000 input tokens a minute for the default model. A merge call then combines the parts.

Audio never leaves the machine. With the default `groq` backend, the transcript text goes to api.groq.com for both live and final notes. Tell meeting participants that you are recording and transcribing, where the law requires it. With the Groq backend, a third party processes the transcript.

## Documentation

- [Architecture](docs/ARCHITECTURE.md). The process layout, files on disk and module contracts.
- [Plan](docs/PLAN.md). Goals, machine facts, milestones and risks for v1.
- [Omarchy plugin](plugin/raja.meetscribe/README.md). Bar states, panel keys and how to link the plugin into Omarchy.

## License

MIT. See [LICENSE](LICENSE).
