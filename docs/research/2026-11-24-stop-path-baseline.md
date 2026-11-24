# Stop-path baseline, 2026-11-24

One fast replay of the saved meeting `2026-11-12_2255` (28 min, two tracks), stopped right
after start, through an isolated daemon with `[notes] backend = "local"` (no Groq calls).
The numbers are aggregates only. Code: `2aa8e5e` (stage timing), run before the `9ff7081`
fix. That is why the since-stop numbers below are corrected by hand (see "Clock correction").

Host: NVIDIA GeForce RTX 5050 Laptop GPU (8151 MiB), 16 CPU threads. No other compute
process was on the GPU at start; 62 MiB was used when idle.

## Results

| Milestone (from the `meetscribe stop` command) | Seconds |
|---|---:|
| stop -> refined transcript (`stop.to_refined`) | 388.6 |
| stop -> English transcript (`stop.to_english`) | 435.2 |
| stop -> final notes (`stop.to_final_notes`) | 515.3 |

| Stage (`timing stage=` line) | Seconds | Fields |
|---|---:|---|
| (event-loop delay before `_finish` ran; now `stop.scheduled`) | 8.5 | |
| `stop.recorder` | 0.000 | |
| `stop.drain` | 208.902 | 443 live segments (logged as `segments=0`: bug, fixed in `9ff7081`) |
| `stop.saved` | 208.903 | |
| `refine.decode` me | 1.310 | audio_s=1684.80 |
| `refine.decode` others | 1.032 | audio_s=1685.30 |
| `refine.embed` | 3.360 | segments=308 |
| `refine.cluster` | 0.016 | embedded=285 voices=2 |
| `refine.whisper` | 165.410 | windows=373 decodes=373 audio_s=824.32 |
| `refine` (total) | 171.155 | segments=443 refined=373 |
| `llm.start` | 3.045 | model=MiniCPM5-2B-Q4_K_M |
| `translate` | 46.594 | lines=373 calls=33 untranslated=0 |
| `notes.final` | 80.124 | backend=local local_calls=2 cloud_calls=0 retries_429=0 |

The replayed meeting length (`ended_at - started_at`) was 1685.30 s, the full audio, so
the stop did not cut the replay short.

### Resources (1 s samples, 557 total)

The GPU column is `memory.used` for the whole device. RSS and CPU% cover the daemon process
tree, llama-server included. 100% CPU means one core.

| Phase | Peak GPU MiB | Peak tree RSS MiB | Peak llama RSS MiB | Peak CPU % |
|---|---:|---:|---:|---:|
| start -> saved (live STT drain) | 5128 | 4207 | 0 | 610 |
| refine | 5128 | 4455 | 0 | 581 |
| translate + final notes | **6761** | **6019** | 1806 | 283 |
| idle after notes | 3880 | 3730 | 0 | 39 |
| **whole run** | **6761** | **6019** | **1806** | **610** |

## Caveats

- **`--fast` overstates `stop.drain`.** The replay finishes feeding in about 2 s, but the
  segmenter and live STT cannot keep up. So the 209 s drain is live STT for the whole 28-min
  meeting, done after the stop. In a real meeting live STT keeps pace, and the drain is only
  the last queued chunks. A realistic stop-to-final figure is roughly 515 - 209 = 306 s,
  which is an inference, not a measurement.
- **Clock correction.** At `2aa8e5e` the since-stop clock started when the `_finish` task
  first ran. The event loop was flooded by fast-replay VAD, so that happened 8.5 s after
  the stop command (stop CLI 17:57:23.78; first `stop.recorder` line 17:57:32.298). The
  milestone rows above add that 8.5 s, so the logged values were 380.059, 426.658 and
  506.787. Commit `9ff7081` records the stop in `_begin_finish`, logs the delay as
  `stop.scheduled`, and counts `stop.drain` segments after the drain. No real run has
  been done since that fix.
- This is a single run, with no repeats and no variance.
- The peak GPU figure (6761 MiB) is 83% of the 8151 MiB card, with STT models and
  llama-server loaded together.

## Commands

The isolated environment lives in a scratch directory `$B`, outside the repo. `W` is this
worktree.

```sh
# $B/ms.sh: never touches the user's daemon, socket or unit
unset GROQ_API_KEY
export XDG_RUNTIME_DIR=/tmp/claude-1000/msb-run XDG_DATA_HOME=$B/data \
       XDG_STATE_HOME=$B/state XDG_CONFIG_HOME=$B/config
exec "$W/.venv/bin/python" "$@"
```

```toml
# $B/config/meetscribe/config.toml
[llm]
port = 18799

[notes]
backend = "local"
```

```sh
ln -s ~/.local/share/meetscribe/models $B/data/meetscribe/models
nvidia-smi --query-compute-apps=pid,used_memory --format=csv     # must be empty
$B/ms.sh -m meetscribe daemon --foreground > $B/daemon.out 2>&1 &   # record PID
$W/.venv/bin/python $B/sample.py <daemon-pid> $B/samples.csv &      # 1 s GPU/RSS/CPU sampler
$B/ms.sh -m meetscribe start --replay ~/.local/share/meetscribe/meetings/2026-11-12_2255/audio --fast
$B/ms.sh -m meetscribe stop
grep 'timing stage=' $B/data/meetscribe/daemon.log
kill -TERM <daemon-pid>                                             # after stop.to_final_notes
```

`sample.py` reads the device's `memory.used` from `nvidia-smi` every 1 s. It also sums VmRSS
over the root PID and its descendants (via `/proc/<pid>/task/*/children`) and computes CPU%
from `utime+stime` deltas.
