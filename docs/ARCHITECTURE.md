# meetscribe architecture and module contracts

This is the source of truth for the interfaces between modules. Every module must
match these signatures exactly. Shared code that already exists, and that no worker
edits, is `config.py` (`Config`, `load_config`), `models.py` (`Segment`, `Speaker`,
`Mark`, `MeetingMeta`, `Notes`, `fmt_ts`, `parse_ts`) and `gpu.py` (`preload_cuda_libs`).

## Processes

```
            ┌──────────────── meetscribe daemon (one per user, Python asyncio) ────────────────┐
 ffmpeg ──► │ capture.Recorder ─► segmenter.Segmenter ─► queue ─► stt.Transcriber               │
 (2 procs)  │   (per track f32 PCM)   (per track VAD)            speakers.SpeakerTracker ─► store│
            │ live timer (180 s) / on stop ─► summarize.* ─► llm.LlamaServer (llama-server proc)│
            │ ipc server: $XDG_RUNTIME_DIR/meetscribe/daemon.sock   state: …/state.json         │
            └──────────────────────────────────────────────────────────────────────────────────┘
   clients:  meetscribe CLI (cli.py) · Textual TUI (tui/) · Omarchy plugin (reads state.json, runs CLI)
```

- The daemon owns recording, so the bar plugin can start or stop a meeting with no TUI open.
- `meetscribe <any command>` autostarts the daemon if the socket is missing.
- Whisper and the speaker embedder load when a meeting starts (about 8 s, in the background;
  windows queue meanwhile) and are freed once its final notes are written, as is
  llama-server, which starts on first use. An idle daemon holds no model; after the first
  meeting it keeps only the CUDA context (about 90 MiB).

## Files on disk

```
~/.local/share/meetscribe/
  meetings/<id>/            id = "YYYY-MM-DD_HHMM" or "YYYY-MM-DD_HHMM-<slug>", "-2"... if taken
    meta.json               MeetingMeta.to_dict(); written atomically (tmp + os.replace).
                            muted_spans: mic [t0, t1] dropped as muted in Meet
    transcript.jsonl        one Segment.to_dict() per line, appended in t0 order
    screen_events.jsonl     Meet extension reports, one {"t", "received_at", "event"} per line
    audio/me.ogg            Opus, written by ffmpeg while recording
    audio/others.ogg
    notes.live.md / notes.md         latest live notes / final notes (markdown)
    notes.live.json / notes.json     Notes.to_dict()
  voices.json               {"version":1,"voices":{name:{"embedding":[...192 floats],"count":int,"updated_at":float}}}
  daemon.log
  native-host               launcher Chrome runs for the Meet extension (`meetscribe native-host install`)
$XDG_RUNTIME_DIR/meetscribe/
  daemon.sock  state.json
```

## Transcript format given to the LLM

The format is `[hh:mm:ss] Name: text`, one line per *turn*. A turn merges consecutive
segments from the same speaker when the gap is under 2 s. `me` is named
`Config.me_name`. Others default to `Speaker 1`, `Speaker 2`, ... until renamed.

## Notes markdown (fixed headings, in this order)

```
## TL;DR
## Decisions
## Action items
## Open questions
## Who said what
```

Each bullet ends with `[hh:mm:ss]` when it comes from a specific line. Action items
read `- Owner: task (due X) [hh:mm:ss]`. An empty section says `- None`.

## Module contracts

### capture.py  (owner: audio worker)
```python
AudioCallback = Callable[[Track, np.ndarray, int], None]  # (track, float32 mono 16 kHz chunk, sample_offset)

class Recorder:
    def __init__(self, cfg: Config, out_dir: Path, on_audio: AudioCallback,
                 replay_dir: Path | None = None, realtime: bool = True): ...
    # Live: one ffmpeg per track:
    #   ffmpeg -hide_banner -loglevel error -f pulse -i <src>        (stdin=PIPE so stop() can send "q")
    #          -map 0 -ac 1 -ar 16000 -c:a libopus -b:a 32k out_dir/<track>.ogg
    #          -map 0 -ac 1 -ar 16000 -f f32le pipe:1
    #   reader thread per track: read 100 ms chunks, call on_audio(track, chunk, offset)
    # Replay: stream-decode replay_dir/me.ogg and replay_dir/others.ogg with ffmpeg (f32le 16 kHz
    #   mono), copy them to out_dir, and feed chunks interleaved by offset; realtime=True paces at
    #   wall clock, False feeds as fast as possible. A missing track replays as nothing.
    def start(self) -> None
    def stop(self) -> None             # graceful: "q" to ffmpeg, wait ≤5 s, then terminate; joins readers
    def wait_done(self, timeout: float | None = None) -> bool  # replay: True once all audio was fed
    @property
    def levels(self) -> dict[Track, float]   # recent RMS mapped to 0..1 (dBFS -60..0), per track
    @property
    def error(self) -> str | None            # ffmpeg died unexpectedly / source missing
```

### segmenter.py  (owner: audio worker)
```python
@dataclass
class SpeechChunk:
    track: Track
    t0: float          # seconds since meeting start
    t1: float
    samples: np.ndarray  # float32 16 kHz

class Segmenter:                       # one per track; Silero VAD via sherpa_onnx.VoiceActivityDetector
    def __init__(self, cfg: VadConfig, track: Track, sample_rate: int = 16000): ...
    def feed(self, samples: np.ndarray) -> list[SpeechChunk]
    def flush(self) -> list[SpeechChunk]   # end of stream: emit any pending speech
```

### stt.py  (owner: audio worker)
```python
@dataclass
class SttResult:
    text: str          # "" when dropped as silence/hallucination
    lang: str | None
    avg_logprob: float
    no_speech_prob: float
    words: list[tuple[float, float, str]]   # (t0, t1, text), seconds from the start of `samples`

class Transcriber:
    def __init__(self, cfg: SttConfig): ...      # calls gpu.preload_cuda_libs() first; loads WhisperModel
    def warmup(self) -> None                      # one dummy decode so the first real one is fast
    def transcribe(self, samples: np.ndarray) -> SttResult
    # condition_on_previous_text=False, vad_filter=False (already segmented), language=None if "auto".
    # Drop known silence hallucinations even when no_speech_prob is low: Whisper says
    # " Thank you." on pure silence with no_speech_prob=0.0. Rules: drop if text matches a
    # hallucination list (thank you / thanks for watching / subscribe / "you" / "."), and the chunk's
    # RMS is low or the text is the whole output for a < 2 s chunk; drop if no_speech_prob > 0.6
    # and avg_logprob < -1.0; drop if compression_ratio > 2.4 (repetition loops).
    # The rules run per faster-whisper segment, so one bad segment drops only its own words.
    # faster-whisper gives every segment of a decode the same scores, so the loop check uses the
    # segment's own text, avg_logprob is the mean log word probability, and the < 2 s rule only
    # applies when the segment is the whole decode. no_speech_prob is per decode.
```

### window.py
Live decode windows. A track's VAD chunks join one window until a pause of 1 s (in audio
fed, not wall time) or 20 s; a chunk that crosses the cap is split. Each window is decoded
once with word timings. Each chunk ("piece") keeps its own speaker embedding, and each word
takes the speaker of the piece it overlaps most, so one window can yield several segments.
At stop, `refine.relabel` re-clusters the cached piece embeddings on the CPU and rebuilds the
segments from the stored words; it makes no Whisper calls. Live segments are committed in
window-close order, not time order, so live notes advance by segment id (`Notes.upto_id`).

### speakers.py  (owner: audio worker)
```python
class Embedder:
    def __init__(self, cfg: SpeakersConfig): ...   # sherpa_onnx.SpeakerEmbeddingExtractor
    def embed(self, samples: np.ndarray) -> np.ndarray | None   # L2-normalized; None if < 0.5 s

class VoiceBook:
    def __init__(self, path: Path): ...            # loads voices.json if present
    def match(self, emb: np.ndarray, threshold: float) -> str | None   # best name ≥ threshold
    def remember(self, name: str, emb: np.ndarray) -> None   # running mean, renormalize, save atomically
    def names(self) -> list[str]

class SpeakerTracker:
    def __init__(self, cfg: SpeakersConfig, me_name: str, voicebook: VoiceBook,
                 existing: dict[str, Speaker] | None = None): ...
    def assign(self, track: Track, emb: np.ndarray | None, duration_s: float | None = None) -> str  # speaker_id; chunks < min_embed_s only join the closest existing voice
    # track "me" -> "me" always. "others": cosine vs each cluster centroid; ≥ threshold joins
    # (update running-mean centroid); else new id "s<N>" named from voicebook.match() if any
    # (named=True), otherwise "Speaker <N>". emb None -> previous "others" speaker (or new if none).
    @property
    def speakers(self) -> dict[str, Speaker]
    def rename(self, speaker_id: str, name: str, remember: bool) -> Speaker
    # remember=True stores the cluster centroid in the voicebook under `name`.
    def centroid(self, speaker_id: str) -> np.ndarray | None
```

### llm.py  (owner: notes worker)
```python
ChatFn = Callable[[list[dict], bool], str]     # (messages, think) -> assistant text

def find_llama_server() -> tuple[Path, list[Path]]
    # newest ~/.lmstudio/extensions/backends/llama.cpp-linux-x86_64-nvidia-cuda12-*/llama-server,
    # plus LD_LIBRARY_PATH dirs: that backend dir and ~/.lmstudio/extensions/backends/vendor/linux-llama-cuda12-vendor-*/
    # Fallback: `llama-server` on PATH. Raise FileNotFoundError with a helpful message.

class LlamaServer:
    def __init__(self, cfg: LlmConfig, log_path: Path): ...
    def ensure_running(self, timeout: float = 90) -> str   # base_url; start if /health fails; reuse if healthy
    # args: -m model --host --port -ngl gpu_layers -c ctx --jinja
    def stop(self) -> None                 # only stops a process this object started
    def chat(self, messages: list[dict], think: bool, max_tokens: int = 1500) -> str
    # POST /v1/chat/completions with chat_template_kwargs={"enable_thinking": think},
    # temperature=cfg.temperature; strip any <think>...</think> block; timeout 600 s.
    @property
    def model_name(self) -> str            # gguf file stem
```

### summarize.py  (owner: notes worker)
```python
def format_transcript(segments: list[Segment], speakers: dict[str, Speaker]) -> str
def live_notes(chat: ChatFn, segments, speakers, previous: Notes | None, think: bool = False) -> Notes
    # Incremental: previous notes markdown + only segments after previous.upto_t → updated full notes.
def final_notes(chat: ChatFn, segments, speakers, marks: list[Mark], title: str, think: bool = True) -> Notes
    # Whole transcript in one call if it fits (~20k tokens ≈ 4 chars/token); otherwise
    # map: notes per ~12k-token part (live prompt, think=False) → reduce: merge part notes (think=True).
    # Marks are listed as "moments the user flagged as important" with their timestamps.
def rename_in_notes(notes: Notes, old: str, new: str) -> Notes   # whole-word replace
def clean_notes(markdown: str, segments, speakers) -> str
    # Normalize to the 5 headings (add missing ones with "- None"), drop bullets whose cited
    # [hh:mm:ss] is not within ±15 s of any segment, strip text before the first heading.
```
The prompts must use the few-shot form validated in M0: a system rule set, then one
worked example (example transcript as the user turn, example notes as the assistant
turn), then the real transcript. With that form, MiniCPM5-2B with thinking on got
every decision, action item and open question right on the Hinglish test.

### store.py  (owner: notes worker)
```python
class Store:
    def __init__(self, cfg: Config): ...
    def create_meeting(self, title: str | None, started_at: float, me_name: str) -> MeetingDir
    def list_meetings(self) -> list[MeetingMeta]     # newest first; skip unreadable dirs
    def open(self, meeting_id: str) -> MeetingDir    # KeyError if missing
    def latest(self) -> MeetingDir | None

class MeetingDir:
    path: Path
    id: str
    def meta(self) -> MeetingMeta
    def save_meta(self, meta: MeetingMeta) -> None   # atomic
    def audio_dir(self) -> Path                      # creates path/audio
    def append_segment(self, seg: Segment) -> None   # append + flush
    def append_screen_event(self, record: dict) -> None  # screen_events.jsonl, append + flush
    def segments(self) -> list[Segment]              # tolerate a torn last line
    def write_notes(self, notes: Notes) -> Path      # by notes.kind; atomic; returns .md path
    def read_notes(self, kind: NotesKind) -> Notes | None
    def rename_speaker(self, speaker_id: str, name: str) -> None  # meta + both notes files
```

### daemon.py, ipc.py, cli.py  (owner: daemon worker)

IPC is newline-delimited JSON over the Unix socket. Request: `{"cmd": "...", ...args}`.
Reply: `{"ok": true, ...}` or `{"ok": false, "error": "..."}`.

| cmd | args | reply |
|---|---|---|
| `status` | | `{"state": <state.json object>}` |
| `start` | `title?`, `replay?` (dir), `realtime?` (bool, default true) | `{"meeting_id"}`; error if already recording |
| `stop` | | `{"meeting_id"}`; returns at once, finalization is async |
| `toggle` | `title?` | like start or stop |
| `mark` | `note?` | `{"t"}` |
| `summarize` | `meeting_id?` (default current/latest), `kind?` (`live`/`final`, default `final` unless recording) | `{"queued": true}` |
| `rename_speaker` | `meeting_id?`, `speaker_id`, `name`, `remember?` | `{"speaker"}` |
| `screen_event` | `event` (a Meet extension event, below) | `{"accepted"}`; false when not recording; error for a malformed event |
| `subscribe` | | then a stream of `{"event": "state"\|"segment"\|"notes"\|"meeting_done", "data": {...}}` until close |
| `shutdown` | | `{}` then the daemon exits after stopping any recording |

Event data: `state` → the state object; `segment` →
`Segment.to_dict() + {"meeting_id", "speaker": <name>}`; `notes` →
`Notes.to_dict() + {"meeting_id"}`; `meeting_done` → `{"meeting_id", "notes_path"}`.

`state.json` is written atomically on every change, and every 1 s while recording
(for the level meters). Clients must treat every string in it as untrusted display text.

```json
{
  "version": 1, "daemon_pid": 1234, "updated_at": 1762963200.0,
  "status": "idle | recording | finalizing | error",
  "meeting": {"id": "...", "title": "...", "started_at": 0.0, "elapsed_s": 0.0,
              "segments": 0, "marks": 0,
              "speakers": [{"id": "me", "name": "Raja", "track": "me"}]} ,
  "levels": {"me": 0.0, "others": 0.0},
  "last_lines": [{"t": 0.0, "speaker": "Raja", "text": "..."}],
  "meet": {"in_call": true, "muted": false, "code": "abc-defg-hij"},
  "notes": {"meeting_id": "...", "kind": "live", "tldr": "...", "updated_at": 0.0},
  "last_meeting": {"id": "...", "title": "...", "notes_path": "/abs/notes.md"},
  "busy": "loading models | transcribing | writing notes | null",
  "error": null
}
```
`meeting` is null when idle. `last_lines` holds at most 4 entries. `notes` covers the
current meeting if one is recording, otherwise the last one. `meet` is the latest Meet
extension report while recording, or null when idle, when no call is reported, or when the
last report is more than 6 s old. `muted` is null when the page could not read the mic button.

CLI: `meetscribe` (opens the TUI) · `meetscribe daemon [--foreground]` ·
`start [--title T] [--replay DIR] [--fast]` · `stop` · `toggle` · `mark [NOTE]` ·
`status [--json]` · `summarize [ID] [--live]` · `list` · `show ID [--transcript]` ·
`rename ID SPEAKER_ID NAME [--remember]` · `native-host [install]` · `doctor`.

`doctor` checks the GPU, model files, ffmpeg, both pulse sources, and the llama-server
binary, and prints PASS/FAIL lines. The client autostarts the daemon with
`setsid meetscribe daemon` (stdout/stderr to daemon.log) and waits up to 20 s for the socket.

### Meet extension: extension/, nativehost.py, meet.py

The OS mic stays live when you mute in Google Meet, so without help muted speech would be
transcribed. A Chrome extension reports Meet's own mic state, and the daemon drops mic
speech that falls inside a muted span.

```
meet.google.com tab ─► content.js ─sendMessage─► service-worker.js ─connectNative─►
  meetscribe native-host (stdio, Chrome starts it) ─► daemon.sock {"cmd": "screen_event"}
```

- `extension/content.js` reads the page through `extension/meet-dom.js`, the only file with
  Meet DOM selectors. It sends an event on every change and a heartbeat every 2 s while in a
  call. A tab that never joins a call sends nothing.
- `extension/service-worker.js` holds no state. Its native port is a cache that is rebuilt on
  the next event after the worker is suspended or the host disconnects.
- `meetscribe native-host` reads Chrome's framing (4-byte little-endian length, then UTF-8
  JSON, at most 1 MiB), sends each message to the daemon as `screen_event`, and answers with
  `{"ok": true, "accepted": bool}` or `{"ok": false, "error": "..."}`. It never starts the
  daemon; when the daemon is down it drops the event, logs to stderr and keeps reading. It
  exits on stdin EOF.
- `meetscribe native-host install` writes `native-host` (a launcher that execs the installing
  Python) into the data dir and `~/.config/google-chrome/NativeMessagingHosts/com.meetscribe.host.json`
  with `allowed_origins: ["chrome-extension://hjehfenajpcilameockomcmijnkegkpj/"]`. The ID is
  fixed by the public `key` in `extension/manifest.json`.

Event (extension → host → daemon `event` arg). Unknown fields are allowed and kept on disk,
so a later version can add active speakers without changing the transport.

```json
{"v": 1, "type": "meet_state", "reason": "heartbeat", "ts": 1762963200000,
 "session": "5f0c…", "code": "abc-defg-hij", "in_call": true, "muted": true}
```

`reason` is `change` or `heartbeat`; heartbeats carry the full state. `session` is a random
UUID per page load. `code` and `muted` are null when `in_call` is false; `muted` is also null
when the page could not read the mic button.

The daemon (`meet.MuteTimeline`) places each event at its arrival time, measured in seconds of
audio fed on the mic track, which is the clock speech chunks use. `ts` is the browser's
`Date.now()` and is only stored. Every accepted event is appended to `screen_events.jsonl` as
`{"t": <mic seconds>, "received_at": <epoch s>, "event": {...}}`. Events while not recording,
or during a replay, are answered `accepted: false` and not stored. The daemon still keeps the
latest in-call report per tab while idle, and a meeting that starts within 6 s of one begins
with it at 0 s, so starting while already muted is gated before the next heartbeat.

Gating, in `_handle_chunk`: a `me` chunk with at least half of `[t0, t1]` inside a muted span
is dropped before Whisper and its `[t0, t1]` is added to `meta.muted_spans`. Each tab
(`session`) is tracked on its own, and the mic counts as muted only while every tab still in
a call says muted: two tabs that disagree keep speech. A tab stops counting 6 s after its last
report, on the mic clock and on the wall clock (checked as audio arrives), so neither a silent
extension nor a stalled mic stretches a mute. No report, `muted: null`, or `in_call: false`
keeps speech as before. No pad is added after unmuting: the audio clock lags the wall clock by
capture buffering, so the unmute already lands slightly early.

Limits: the muted audio is still in `audio/me.ogg`. Anything that decodes it again skips
`meta.muted_spans`: `meetscribe refine` zeroes those spans before Whisper, and a replay of a
saved meeting gates its mic track with them. The mic button is found by an English
`aria-label`; with Meet in another language `muted` is null and speech is kept.

### tui/  (owner: TUI worker)
A Textual app: `meetscribe.tui.app:MeetscribeApp(cfg)`. Live data comes over `subscribe`
and history from `Store`. See the layout and keys in PLAN.md, plus `n` to rename the
speaker of the selected transcript line and `R` to regenerate the final notes.

### plugin/raja.meetscribe/  (owner: plugin worker)
An Omarchy shell plugin. It reads `$XDG_RUNTIME_DIR/meetscribe/state.json`, runs
`meetscribe <cmd>` for its actions, and launches the TUI in a terminal.

## Verification fixtures

`tests/fixtures/{me,others}.ogg` hold a 76.5 s synthetic meeting: four LibriSpeech
speakers, S0 on the mic track, and S1–S3 alternating on the speakers track.
`truth.json` has every segment's track, speaker label, time and text.
`meetscribe start --replay tests/fixtures --fast` must produce 3 distinct "others"
speakers plus "me", text close to the truth, and final notes.
