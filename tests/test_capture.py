"""Recorder: replay pacing and file copy (no GPU), levels, and one short live capture."""

from __future__ import annotations

import filecmp
import shutil
import threading
import time
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from meetscribe.capture import CHUNK_SAMPLES, Recorder, chunk_level
from meetscribe.config import Config

FIXTURES = Path(__file__).parent / "fixtures"


def _sine(amplitude: float, seconds: float = 0.1) -> np.ndarray:
    t = np.arange(int(16000 * seconds)) / 16000
    return (amplitude * np.sin(2 * np.pi * 440 * t)).astype(np.float32)


def _write_short_replay(dir_: Path, seconds: float) -> Path:
    """Two short OGG tracks for pacing tests, so they do not take the fixture's 76 s."""
    dir_.mkdir(parents=True, exist_ok=True)
    for track in ("me", "others"):
        sf.write(dir_ / f"{track}.ogg", _sine(0.3, seconds), 16000, format="OGG", subtype="OPUS")
    return dir_


def test_chunk_level_maps_dbfs_to_unit_range():
    assert chunk_level(np.zeros(1600, dtype=np.float32)) == 0.0
    assert chunk_level(_sine(1.0)) == pytest.approx(0.95, abs=0.01)  # RMS -3 dBFS
    # RMS of 0.0316 is -30 dBFS, halfway up the -60..0 scale.
    assert chunk_level(_sine(0.0316 * np.sqrt(2))) == pytest.approx(0.5, abs=0.01)
    assert chunk_level(_sine(1e-5)) == 0.0  # far below the floor clamps to 0
    assert 0.0 <= chunk_level(_sine(2.0)) <= 1.0  # over-range clamps to 1


def test_replay_feeds_every_sample_in_order_and_copies_files(tmp_path):
    seen: dict[str, list[tuple[int, int]]] = {"me": [], "others": []}
    lock = threading.Lock()
    levels_seen: list[float] = []
    out = tmp_path / "audio"

    def on_audio(track, chunk, offset):
        assert chunk.dtype == np.float32 and chunk.ndim == 1
        with lock:
            seen[track].append((offset, len(chunk)))
        levels_seen.append(rec.levels["others"])  # must not deadlock from inside the callback

    rec = Recorder(Config(), out, on_audio, replay_dir=FIXTURES, realtime=False)
    rec.start()
    try:
        assert rec.wait_done(timeout=120)
    finally:
        rec.stop()

    for track in ("me", "others"):
        decoded, _ = sf.read(FIXTURES / f"{track}.ogg", dtype="float32")
        total = sum(n for _, n in seen[track])
        assert total == len(decoded), track
        # Offsets must be contiguous, starting at 0, in chunk-size steps.
        expected = 0
        for offset, n in seen[track]:
            assert offset == expected
            assert n == CHUNK_SAMPLES or offset + n == len(decoded)
            expected += n
        assert filecmp.cmp(FIXTURES / f"{track}.ogg", out / f"{track}.ogg", shallow=False)

    assert rec.error is None
    assert all(0.0 <= v <= 1.0 for v in levels_seen)
    assert max(levels_seen) > 0.0  # the fixture has speech on the speakers track


def test_replay_realtime_paces_at_wall_clock(tmp_path):
    replay = _write_short_replay(tmp_path / "replay", seconds=1.0)
    rec = Recorder(Config(), tmp_path / "out", lambda *_: None, replay_dir=replay, realtime=True)
    t0 = time.monotonic()
    rec.start()
    try:
        assert rec.wait_done(timeout=10)
    finally:
        rec.stop()
    elapsed = time.monotonic() - t0
    assert 0.8 <= elapsed <= 5.0, elapsed


def test_stop_interrupts_realtime_replay(tmp_path):
    replay = _write_short_replay(tmp_path / "replay", seconds=30.0)
    rec = Recorder(Config(), tmp_path / "out", lambda *_: None, replay_dir=replay, realtime=True)
    rec.start()
    time.sleep(0.3)
    t0 = time.monotonic()
    rec.stop()
    assert time.monotonic() - t0 < 2.0
    assert rec.wait_done(timeout=0.01)  # stop() releases waiters


def test_levels_and_error_before_start(tmp_path):
    rec = Recorder(Config(), tmp_path / "out", lambda *_: None)
    assert rec.levels == {"me": 0.0, "others": 0.0}
    assert rec.error is None


def test_double_start_is_rejected(tmp_path):
    replay = _write_short_replay(tmp_path / "replay", seconds=0.5)
    rec = Recorder(Config(), tmp_path / "out", lambda *_: None, replay_dir=replay, realtime=False)
    rec.start()
    try:
        with pytest.raises(RuntimeError):
            rec.start()
    finally:
        rec.stop()


@pytest.mark.skipif(shutil.which("pactl") is None or shutil.which("ffmpeg") is None,
                    reason="needs pactl and ffmpeg")
def test_live_capture_writes_both_tracks(tmp_path):
    chunks: list[tuple[str, int]] = []
    lock = threading.Lock()

    def on_audio(track, chunk, offset):
        with lock:
            chunks.append((track, len(chunk)))

    out = tmp_path / "audio"
    rec = Recorder(Config(), out, on_audio)
    rec.start()
    try:
        time.sleep(2.0)
        assert rec.error is None, rec.error
    finally:
        rec.stop()  # graceful "q", so the Opus files are finalised

    for track in ("me", "others"):
        path = out / f"{track}.ogg"
        assert path.exists() and path.stat().st_size > 0, track
    with lock:
        assert {t for t, _ in chunks} == {"me", "others"}
        assert sum(n for t, n in chunks if t == "me") > 16000  # about 2 s of audio arrived
