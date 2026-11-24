"""Live decode windows: when they close, how a chunk splits at the cap, and which voice a word takes."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from meetscribe.window import SAMPLE_RATE, Piece, Window, Windower, piece_of, runs, text_of


@dataclass
class Chunk:
    track: str
    t0: float
    t1: float
    samples: np.ndarray


def chunk(t0: float, t1: float, value: float = 1.0) -> Chunk:
    return Chunk("others", t0, t1, np.full(round((t1 - t0) * SAMPLE_RATE), value, dtype=np.float32))


def spans(w: Window) -> list[tuple[float, float]]:
    return [(p.t0, p.t1) for p in w.pieces]


def test_a_pause_closes_the_window_once_the_audio_has_moved_past_it():
    wd = Windower("others")
    assert wd.add(chunk(0, 1)) == [] and wd.add(chunk(1.5, 2)) == []  # 0.5 s apart: same window
    assert wd.progress(2.9, in_speech=False) == []  # 0.9 s of pause so far
    closed = wd.progress(3.0, in_speech=False)
    assert [spans(w) for w in closed] == [[(0, 1), (1.5, 2)]]
    assert wd.flush() == []


def test_open_speech_holds_the_window_open_and_the_next_chunk_closes_it_after_a_gap():
    wd = Windower("others")
    wd.add(chunk(0, 1))
    assert wd.progress(5.0, in_speech=True) == []  # VAD still inside a chunk: not a pause
    closed = wd.add(chunk(5.0, 6.0))  # a gap of 4 s before this chunk
    assert [spans(w) for w in closed] == [[(0, 1)]]
    assert [spans(w) for w in wd.flush()] == [[(5.0, 6.0)]]


def test_the_cap_splits_a_chunk_that_crosses_it_at_an_exact_sample():
    wd = Windower("others", max_s=20.0)
    wd.add(chunk(0, 12, value=1.0))
    closed = wd.add(chunk(12.5, 27.5, value=2.0))  # would end the window at 27.5 s
    assert len(closed) == 1
    w = closed[0]
    assert w.t0 == 0 and w.t1 == 20.0 and len(w.samples()) == 20 * SAMPLE_RATE
    assert [p.t0 for p in w.pieces] == [0, 12.5]
    rest = wd.flush()[0]
    assert spans(rest) == [(20.0, 27.5)]
    # Every sample of the long chunk is in one window or the other, none twice.
    assert len(w.pieces[1].samples) + len(rest.pieces[0].samples) == 15 * SAMPLE_RATE


def test_a_chunk_longer_than_two_windows_fills_each_to_the_cap():
    wd = Windower("others", max_s=20.0)
    closed = wd.add(chunk(0, 45))
    assert [(w.t0, w.t1) for w in closed] == [(0, 20.0), (20.0, 40.0)]
    assert [(w.t0, w.t1) for w in wd.flush()] == [(40.0, 45.0)]


def test_the_cap_closes_the_window_during_continuous_speech():
    wd = Windower("others", max_s=20.0)
    wd.add(chunk(0, 8))
    wd.add(chunk(8.2, 15))
    assert wd.progress(19.9, in_speech=True) == []
    assert [spans(w) for w in wd.progress(20.0, in_speech=True)] == [[(0, 8), (8.2, 15)]]


def test_window_samples_keep_pauses_as_silence_so_word_times_map_back():
    w = Window("others", [Piece(10.0, 10.5, np.ones(8000, np.float32)), Piece(11.0, 11.5, np.full(8000, 2, np.float32))])
    x = w.samples()
    assert len(x) == round(1.5 * SAMPLE_RATE)
    assert x[0] == 1 and x[8000] == 0 and x[16000] == 2


def test_a_word_takes_the_piece_it_overlaps_most_else_the_nearest():
    pieces = [Piece(0, 1, None), Piece(1.2, 2, None), Piece(5, 6, None)]
    assert piece_of((0.8, 1.3), pieces) == 0  # 0.2 s in the first, 0.1 s in the second
    assert piece_of((0.9, 1.5), pieces) == 1
    assert piece_of((2.5, 3.0), pieces) == 1  # overlaps nothing; 0.5 s after the second
    assert piece_of((4.0, 4.6), pieces) == 2  # overlaps nothing; 0.4 s before the third


def test_runs_split_a_window_where_the_voice_changes():
    pieces = [Piece(0, 1, None), Piece(1.2, 2, None), Piece(2.2, 3, None)]
    words = [(0, 0.5, "a"), (0.5, 1, "b"), (1.2, 2, "c"), (2.2, 3, "d")]
    out = list(runs(words, pieces, ["s1", "s2", "s1"]))
    assert [(sid, text_of(ws)) for sid, ws in out] == [("s1", "a b"), ("s2", "c"), ("s1", "d")]
    assert [(sid, text_of(ws)) for sid, ws in runs(words, pieces, ["s1", "s1", "s1"])] == [("s1", "a b c d")]
