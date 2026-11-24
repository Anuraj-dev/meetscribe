# Transcribe once: paced replay, 2026-11-24

One paced (real-time) replay of the saved meeting `2026-11-12_2255` (28 min, two tracks)
through an isolated daemon at `54a3676`. Each track is decoded once, in live windows (1 s
gap, 20 s cap) with word timings. At stop, the cached embeddings are re-clustered and the
words relabeled; nothing is decoded again. The numbers are aggregates only; no transcript
text left the machine (`[notes] backend = "local"`).

Model: `whisper-hinglish-apex`, `compute_type = "int8_float16"`. The baseline
([stop-path baseline](2026-11-24-stop-path-baseline.md)) used Prime fp16, so model and
pipeline both differ from it.

Host: RTX 5050 Laptop GPU (8151 MiB), 16 CPU threads. 62 MiB GPU used and no compute
process before each run.

## Gates

| Gate | Result | Pass |
|---|---|---|
| (a) Whisper calls after the drain | 0 (0 after stop at all; see caveats) | yes |
| (b) word -> display p95, others | 3.07 s (p50 1.48, max 7.08, n=272 segments); gate <= 22 s | yes |
| (b) same, me (reported only) | p95 3.31 s (p50 1.78, max 7.72, n=125) | - |
| (c) usable word timestamps | 2410/2410 = 100% (11 zero-length words counted usable); gate >= 95% | yes |

## Stop path

| Milestone (from the stop) | This run (paced) | Base rerun at `5294cbb` (fast) | Baseline doc (fast) |
|---|---:|---:|---:|
| `stop.drain` | 0.000 | 203.1 | 208.9 |
| `stop.to_refined` | **0.055** | 366.6 | 388.6 |
| `stop.to_english` | **32.4** | 399.5 | 435.2 |
| `stop.to_final_notes` | **59.9** | 475.4 | 515.3 |

The fast-replay drain is live STT for the whole meeting, which a real meeting does not have
at stop. Without it, the base rerun is 475.4 - 203.1 = 272.3 s to final notes. The time
saved is the re-decode (`refine.whisper` 158.1 s, 373 decodes) plus `refine.decode` and
`refine.embed` (5.3 s). The new stop path is `relabel` 0.046 s (386 windows, 300 embedded
pieces, 2 voices), `translate` 32.3 s (33 calls) and `notes.final` 27.5 s.
`notes.final` is not like for like: 1 local LLM call here, 2 in the base rerun.

### Resources (1 s samples)

GPU is the whole device's `memory.used`. RSS and CPU cover the daemon process tree,
llama-server included. 100% CPU is one core.

| Phase | Peak GPU MiB | Peak tree RSS MiB | Peak llama RSS MiB | Peak CPU % |
|---|---:|---:|---:|---:|
| live (start -> stop, 1664 samples) | 4269 | 3823 | 1868 | 430 |
| relabel + translate | 4109 | 3956 | 2077 | 101 |
| final notes | 4109 | 3987 | 2108 | 101 |
| **whole run** | **4269** | **3987** | **2108** | **430** |
| baseline doc, whole run | 6761 | 6019 | 1806 | 610 |
| base rerun, whole run | 6761 | 5931 | 1710 | 679 |

The live peak already includes llama-server, which the 180 s live notes load. The base runs
had no live notes (stopped at once), so their peak is in translate + final notes.

### Live decoding

449 Whisper calls (1 warmup + 448 windows). Window audio: mean 1.94 s, p50 1.43 s, p95
5.06 s, max 11.91 s. Decode wall time 241 s in total for 869 s of window audio (p50 0.28 s,
p95 1.50 s, max 6.22 s per call). Queue wait from window close to decode start: p50 0 s,
p95 0.03 s, max 4.22 s.

## Transcript proxy (not WER against truth)

No hand labels exist. The new final transcript is compared with the base rerun's refined
transcript of the same audio (`5294cbb`, Prime fp16, re-decode at stop). Words are
lowercased with punctuation removed and aligned per track by Levenshtein; the base is the
reference.

| Track | Base words | New words | Word difference rate | Speaker agreement |
|---|---:|---:|---:|---:|
| me | 915 | 956 | 37.3% (S 172, D 64, I 105) | 100% (one id each side) |
| others | 1459 | 1455 | 42.1% (S 362, D 128, I 124) | 96.8% of 1331 aligned words |
| all | 2374 | 2411 | 40.2% | |

Speaker agreement maps cluster ids one to one (2 ids on each side for `others`; many to one
gives the same 96.8%). 43 of 1331 aligned `others` words take the other voice.

The 40% difference mixes three things that this run cannot separate: Apex int8 vs Prime
fp16, live windows vs refine windows, and the free spelling of Roman Hinglish (two correct
transcripts can spell the same word differently). It says the two transcripts differ a lot,
not which is better.

### Separating model from windowing

A second run of this branch with Prime fp16 (fast replay, same audio) splits the 40%:

| Comparison | me | others |
|---|---:|---:|
| Base live (Prime, VAD chunks) vs base refined (Prime) | 4.2% | 8.6% |
| This branch, Prime vs base refined (Prime) | 8.6% | 9.2% |
| This branch, Apex vs this branch, Prime | 32.3% | 41.3% |
| The same, without spelling-like substitutions | 26.1% | 35.9% |

Windowing moves the transcript about as much as the old refine pass did. The large
difference is the model: on this real meeting Apex and Prime disagree on a quarter to a
third of words, and most of it is not spelling (a substitution counts as spelling-like at a
character ratio of 0.6 or more, or the same consonant skeleton). The VOISU screen found the
two within noise, so which one is right on Raja's meetings is unknown until real windows are
hand-checked (PLAN.md step 2).

## Caveats

- One run, no repeats, no variance.
- **The drain was empty.** The replay ends in silence: the last window was decoded 7.6 s
  before the stop, and no window was open or queued at stop. A stop during speech would
  flush and decode at most one open window per track (at most 20 s of audio each) before
  `stop.saved`. That case was not measured. Zero calls after the drain holds by
  construction: the stop path calls only `relabel`, and the faster-whisper log lines in
  `daemon.log` (449, none after the stop) match the probe count.
- Latency is from the daemon's `_feed` of the 100 ms block that holds a segment's last word
  to the `segment` event. It leaves out capture buffering and TUI rendering.
- The paced run and the fast runs differ in replay speed and model, so resource and time
  differences are not all from transcribing once.
- `XDG_RUNTIME_DIR` was the relative path `new/run` (daemon and CLI run from the scratch
  directory), because the absolute scratch path exceeds the 108-byte Unix socket limit.

## Method

Isolated `XDG_CONFIG_HOME`, `XDG_DATA_HOME`, `XDG_STATE_HOME` and `XDG_RUNTIME_DIR` in a
scratch directory, with the models dir symlinked and the saved meeting copied in (the
original was not modified). Config:

```toml
[stt]
model = "/home/raja/.local/share/meetscribe/models/whisper-hinglish-apex"
compute_type = "int8_float16"

[llm]
port = 18798

[notes]
backend = "local"
```

The daemon ran under a scratch launcher (`probe.py`) that wraps `Transcriber.transcribe`,
`Daemon._feed`, `_queue`, `_handle_window`, `_commit`, `_begin_finish` and `_polish` and
logs wall times, window bounds and raw word times (no text) to a JSONL file. No repo code
was added for this.

```sh
PROBE=probe.jsonl ms.sh probe.py &                    # daemon --foreground, PID recorded
python sample.py <daemon-pid> samples.csv &           # same 1 s sampler as the baseline
ms.sh -m meetscribe start --replay <copy>/2026-11-12_2255/audio   # paced; no --fast
# the replay's end stops the meeting (Daemon._tick_loop -> _begin_finish)
python analyze.py <new-run> <base-run>
```

The base rerun used `git archive 5294cbb` (master's pipeline plus the replay and timing
commits) with Prime fp16 and the baseline's commands: fast replay, stop at once.

Definitions in `analyze.py`:

- (a) A Whisper call is "after the drain" when it starts after `_polish` is entered.
- (b) Latency is the commit wall time minus the wall time of the first `_feed` whose fed
  audio reaches the segment's last word end.
- (c) A word is usable when `t1 >= t0`, `0 <= t0` and `t1 <=` the window length, and both
  times are non-decreasing against the previous word of the same decode.
