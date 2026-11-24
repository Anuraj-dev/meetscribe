"""Segmenter on the fixture tracks (CPU only; needs the Silero model file)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from meetscribe.config import Config
from meetscribe.segmenter import Segmenter

FIXTURES = Path(__file__).parent / "fixtures"
CFG = Config()
pytestmark = pytest.mark.skipif(not Path(CFG.vad.model).exists(), reason="Silero VAD model not downloaded")


def _truth(track: str) -> list[dict]:
    return [s for s in json.loads((FIXTURES / "truth.json").read_text())["segments"] if s["track"] == track]


def _run(track: str, block: int) -> list:
    audio, sr = sf.read(FIXTURES / f"{track}.ogg", dtype="float32")
    assert sr == 16000
    seg = Segmenter(CFG.vad, track)
    chunks = []
    for i in range(0, len(audio), block):
        chunks += seg.feed(audio[i : i + block])
    chunks += seg.flush()
    return chunks


@pytest.mark.parametrize("track", ["me", "others"])
def test_finds_roughly_the_truth_segments(track):
    chunks = _run(track, block=1600)  # 100 ms feeds, like live capture
    truth = _truth(track)
    # The "others" track has a few mid-sentence pauses longer than min_silence_s, so the VAD
    # splits some utterances. Allow that, but not a wholesale over- or under-segmentation.
    assert abs(len(chunks) - len(truth)) <= 3, (len(chunks), len(truth))
    # Every truth utterance is covered by a speech chunk of the same track.
    for t in truth:
        assert any(c.t0 < t["t1"] and c.t1 > t["t0"] for c in chunks), t


@pytest.mark.parametrize("track", ["me", "others"])
def test_chunks_are_ordered_and_valid(track):
    chunks = _run(track, block=1600)
    assert chunks
    for c in chunks:
        assert c.track == track
        assert c.t1 > c.t0 >= 0.0
        assert c.t1 - c.t0 >= CFG.vad.min_speech_s - 1e-6
        assert c.samples.dtype == np.float32
        assert len(c.samples) == pytest.approx((c.t1 - c.t0) * 16000, abs=2)
    assert all(a.t1 <= b.t0 + 1e-6 for a, b in zip(chunks, chunks[1:]))


def test_result_does_not_depend_on_feed_size():
    small = [(c.t0, c.t1) for c in _run("me", block=1600)]
    large = [(c.t0, c.t1) for c in _run("me", block=16000 * 7 + 123)]
    assert small == large


def test_feed_after_flush_is_an_error():
    seg = Segmenter(CFG.vad, "me")
    seg.flush()
    with pytest.raises(RuntimeError):
        seg.feed(np.zeros(512, dtype=np.float32))



def test_in_speech_holds_through_each_chunk_and_drops_soon_after_it():
    # The windower only counts audio as a pause while this is False.
    audio, _ = sf.read(FIXTURES / "others.ogg", dtype="float32")
    seg = Segmenter(CFG.vad, "others")
    chunks, state = [], []
    for i in range(0, len(audio), 1600):
        chunks += seg.feed(audio[i : i + 1600])
        state.append(((i + 1600) / 16000, seg.in_speech))
    assert chunks
    for at, on in state:
        inside = any(c.t0 + 0.6 <= at <= c.t1 for c in chunks)
        near = any(c.t0 - 0.2 <= at <= c.t1 + 0.8 for c in chunks)  # VAD start and end lag
        assert on if inside else (not on or near), at
