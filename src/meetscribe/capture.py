"""Audio capture: live ffmpeg recording, or replay of saved OGG files.

Both modes deliver float32 mono 16 kHz chunks of 100 ms to `on_audio(track, chunk, offset)`,
where `offset` is the chunk's first sample index within its track (the track starts at 0).

Threading: in live mode `on_audio` is called from two reader threads (one per track), so
the two tracks can call it at the same time. In replay mode it is called from one feeder
thread, alternating tracks. The callback must be thread-safe; the daemon should hand the
chunk to a queue and do the real work elsewhere.
"""

from __future__ import annotations

import math
import shutil
import subprocess
import threading
import time
from collections import deque
from pathlib import Path
from typing import Callable

import numpy as np

from meetscribe.config import Config
from meetscribe.models import TRACKS, Track

AudioCallback = Callable[[Track, np.ndarray, int], None]  # (track, float32 mono 16 kHz, sample_offset)

SAMPLE_RATE = 16000
CHUNK_SAMPLES = SAMPLE_RATE // 10  # 100 ms
STOP_GRACE_S = 5.0  # how long ffmpeg gets to finish the Opus file after "q"
LEVEL_DECAY_S = 0.5  # the meter falls linearly to 0 over this long without new audio
STDERR_TAIL_LINES = 20


def chunk_level(chunk: np.ndarray) -> float:
    """RMS of a chunk on the meter scale: -60 dBFS -> 0.0, 0 dBFS -> 1.0."""
    if chunk.size == 0:
        return 0.0
    rms = float(np.sqrt(np.mean(np.square(chunk, dtype=np.float64))))
    if rms <= 0.0:
        return 0.0
    db = 20.0 * math.log10(rms)
    return min(1.0, max(0.0, (db + 60.0) / 60.0))


def _read_tail(stream, tail: deque) -> None:
    """Keep the last lines of ffmpeg's stderr so a crash can be reported; drains the pipe."""
    for raw in iter(stream.readline, b""):
        tail.append(raw.decode("utf-8", "replace").strip())


class Recorder:
    """Records or replays the two tracks. Start once; `stop()` is idempotent."""

    def __init__(
        self,
        cfg: Config,
        out_dir: Path,
        on_audio: AudioCallback,
        replay_dir: Path | None = None,
        realtime: bool = True,
    ):
        self._cfg = cfg
        self._out_dir = Path(out_dir)
        self._on_audio = on_audio
        self._replay_dir = Path(replay_dir) if replay_dir is not None else None
        self._realtime = realtime

        self._lock = threading.Lock()  # guards _levels, _error, _readers_left
        self._levels: dict[Track, tuple[float, float]] = {t: (0.0, 0.0) for t in TRACKS}  # (level, monotonic t)
        self._error: str | None = None
        self._readers_left = 0
        self._started = False
        self._stop_evt = threading.Event()
        self._done_evt = threading.Event()
        self._procs: dict[Track, subprocess.Popen] = {}
        self._threads: list[threading.Thread] = []
        self._replay_streams: dict[Track, _DecodeStream] = {}

    # ----- lifecycle -------------------------------------------------------------------

    def start(self) -> None:
        if self._started:
            raise RuntimeError("Recorder already started")
        self._started = True
        self._out_dir.mkdir(parents=True, exist_ok=True)
        if self._replay_dir is None:
            self._start_live()
        else:
            self._start_replay()

    def stop(self) -> None:
        """Live: send "q" to ffmpeg so it closes the Opus files, then terminate/kill after 5 s.
        Replay: stop feeding. Joins all reader and feeder threads. Must not be called from on_audio."""
        self._stop_evt.set()
        for proc in self._procs.values():
            _end_ffmpeg(proc)
        for stream in self._replay_streams.values():
            stream.close()  # unblocks a feeder waiting on the decoder's pipe
        for thread in self._threads:
            thread.join(timeout=STOP_GRACE_S + 5)
        self._done_evt.set()

    def wait_done(self, timeout: float | None = None) -> bool:
        """True once all audio was delivered (replay), or every live reader has ended."""
        return self._done_evt.wait(timeout)

    @property
    def levels(self) -> dict[Track, float]:
        """Recent level per track, 0..1. Falls to 0 when no new audio arrives."""
        now = time.monotonic()
        with self._lock:
            out = {}
            for track, (level, t) in self._levels.items():
                fade = max(0.0, 1.0 - (now - t) / LEVEL_DECAY_S)
                out[track] = level * fade
            return out

    @property
    def error(self) -> str | None:
        with self._lock:
            return self._error

    # ----- live ------------------------------------------------------------------------

    def _start_live(self) -> None:
        if shutil.which("ffmpeg") is None:
            raise FileNotFoundError("ffmpeg not found on PATH")
        sources = {"me": self._cfg.audio.mic, "others": self._cfg.audio.speakers}
        with self._lock:
            self._readers_left = len(sources)
        for track, source in sources.items():
            out_file = self._out_dir / f"{track}.ogg"
            # One input, two outputs: Opus on disk (survives a crash) and raw PCM for the pipeline.
            cmd = [
                "ffmpeg", "-hide_banner", "-loglevel", "error",
                "-f", "pulse", "-i", source,
                "-map", "0", "-ac", "1", "-ar", str(SAMPLE_RATE),
                "-c:a", "libopus", "-b:a", self._cfg.audio.opus_bitrate, str(out_file),
                "-map", "0", "-ac", "1", "-ar", str(SAMPLE_RATE), "-f", "f32le", "pipe:1",
            ]
            proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            self._procs[track] = proc
            tail: deque = deque(maxlen=STDERR_TAIL_LINES)
            self._spawn(_read_tail, proc.stderr, tail)
            self._spawn(self._read_live, track, proc, tail)

    def _spawn(self, fn, *args) -> None:
        thread = threading.Thread(target=fn, args=args, daemon=True, name=f"capture-{fn.__name__}")
        self._threads.append(thread)
        thread.start()

    def _read_live(self, track: Track, proc: subprocess.Popen, tail: deque) -> None:
        nbytes = CHUNK_SAMPLES * 4
        offset = 0
        try:
            while True:
                buf = proc.stdout.read(nbytes)  # blocks until nbytes or EOF
                usable = len(buf) // 4 * 4
                if usable == 0:
                    break
                chunk = np.frombuffer(buf[:usable], dtype="<f4").astype(np.float32)
                self._deliver(track, chunk, offset)
                offset += len(chunk)
        except Exception as exc:
            self._set_error(f"{track} capture failed: {exc!r}")
            # ffmpeg would block forever on a full stdout pipe, so end it before waiting below.
            _end_ffmpeg(proc)
        finally:
            rc = proc.wait()
            if not self._stop_evt.is_set():
                detail = " | ".join(tail) or "no ffmpeg output"
                self._set_error(f"{track} capture ended unexpectedly (ffmpeg exit {rc}): {detail}")
            with self._lock:
                self._readers_left -= 1
                if self._readers_left == 0:
                    self._done_evt.set()

    # ----- replay ----------------------------------------------------------------------

    def _start_replay(self) -> None:
        assert self._replay_dir is not None
        if shutil.which("ffmpeg") is None:
            raise FileNotFoundError("ffmpeg not found on PATH")
        # A missing track (e.g. the mic was off) replays as nothing; both missing is an error.
        sources = {t: self._replay_dir / f"{t}.ogg" for t in TRACKS if (self._replay_dir / f"{t}.ogg").is_file()}
        if not sources:
            raise FileNotFoundError(f"no me.ogg or others.ogg in {self._replay_dir}")
        streams: dict[Track, _DecodeStream] = {}
        try:
            for track, src in sources.items():
                streams[track] = _DecodeStream(src)
            # Read ahead one chunk so a file ffmpeg cannot decode fails in start(), not on a thread.
            for stream in streams.values():
                stream.prime()
        except Exception:
            for stream in streams.values():
                stream.close()
            raise
        self._replay_streams = streams
        for track, src in sources.items():
            shutil.copyfile(src, self._out_dir / f"{track}.ogg")
        self._spawn(self._feed_replay, streams)

    def _feed_replay(self, streams: dict[Track, _DecodeStream]) -> None:
        """Interleaves the tracks by sample offset so both advance together, like live capture.
        Decodes as it goes, so memory stays at a few chunks however long the tracks are."""
        start = time.monotonic()
        offset = 0
        live = dict(streams)
        try:
            while live:
                for track in TRACKS:
                    stream = live.get(track)
                    if stream is None:
                        continue
                    chunk = stream.read_chunk()
                    if chunk is None:  # EOF: the other track may still be longer
                        del live[track]
                        rc = stream.close()
                        if rc != 0 and not self._stop_evt.is_set():
                            self._set_error(f"replay {track} decode failed (ffmpeg exit {rc}): {stream.detail()}")
                        continue
                    if self._realtime:
                        # Wait until this chunk's wall-clock time; returns early on stop().
                        delay = start + offset / SAMPLE_RATE - time.monotonic()
                        if delay > 0 and self._stop_evt.wait(delay):
                            return
                    elif self._stop_evt.is_set():
                        return
                    self._deliver(track, chunk, offset)
                offset += CHUNK_SAMPLES
        except Exception as exc:
            self._set_error(f"replay failed: {exc!r}")
        finally:
            for stream in streams.values():
                stream.close()
            self._done_evt.set()

    # ----- shared ----------------------------------------------------------------------

    def _deliver(self, track: Track, chunk: np.ndarray, offset: int) -> None:
        now = time.monotonic()
        with self._lock:
            self._levels[track] = (chunk_level(chunk), now)
        self._on_audio(track, chunk, offset)

    def _set_error(self, message: str) -> None:
        with self._lock:
            if self._error is None:
                self._error = message


class _DecodeStream:
    """ffmpeg decoding one saved track to f32le 16 kHz mono on a pipe, read in 100 ms chunks.

    soundfile rejects most Opus files ffmpeg wrote during real meetings, while ffmpeg reads
    them all. The pipe holds at most ~64 KiB, so ffmpeg only decodes as fast as we consume.
    """

    def __init__(self, path: Path):
        self.path = path
        cmd = [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-i", str(path),
            "-map", "0:a:0", "-ac", "1", "-ar", str(SAMPLE_RATE), "-f", "f32le", "pipe:1",
        ]
        self._proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        self._tail: deque = deque(maxlen=STDERR_TAIL_LINES)
        self._stderr = threading.Thread(target=_read_tail, args=(self._proc.stderr, self._tail), daemon=True)
        self._stderr.start()
        self._pending: np.ndarray | None = None
        self._lock = threading.Lock()
        self._closed = False

    def prime(self) -> None:
        """Read the first chunk now; raise if ffmpeg produced nothing and failed."""
        self._pending = self._read()
        if self._pending is None:
            rc = self._proc.wait()
            if rc != 0:
                self._stderr.join(timeout=2)
                raise ValueError(f"cannot decode {self.path} (ffmpeg exit {rc}): {self.detail()}")

    def read_chunk(self) -> np.ndarray | None:
        """The next chunk (the last may be short), or None at EOF."""
        if self._pending is not None:
            chunk, self._pending = self._pending, None
            return chunk
        return self._read()

    def _read(self) -> np.ndarray | None:
        try:
            buf = self._proc.stdout.read(CHUNK_SAMPLES * 4)  # blocks until a full chunk or EOF
        except ValueError:  # stop() closed the pipe: same as EOF
            return None
        usable = len(buf) // 4 * 4
        if usable == 0:
            return None
        return np.frombuffer(buf[:usable], dtype="<f4").astype(np.float32)

    def close(self) -> int:
        """Ends ffmpeg if it is still running and returns its exit code. Idempotent."""
        with self._lock:
            if not self._closed:
                self._closed = True
                if self._proc.poll() is None:
                    # A decoder has nothing to save, and ffmpeg ignores SIGTERM while it is
                    # blocked writing to a full pipe, so kill it outright.
                    self._proc.kill()
                rc = self._proc.wait()
                self._stderr.join(timeout=2)
                self._proc.stdout.close()
                return rc
        return self._proc.wait()

    def detail(self) -> str:
        return " | ".join(self._tail) or "no ffmpeg output"


def _end_ffmpeg(proc: subprocess.Popen) -> None:
    """Ask ffmpeg to finish with "q" on stdin; escalate to SIGTERM, then SIGKILL."""
    if proc.poll() is None:
        try:
            proc.stdin.write(b"q\n")
            proc.stdin.flush()
        except (BrokenPipeError, OSError):
            pass
        try:
            proc.wait(timeout=STOP_GRACE_S)
        except subprocess.TimeoutExpired:
            proc.terminate()
            try:
                proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
    try:
        proc.stdin.close()
    except OSError:
        pass
