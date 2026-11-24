"""Live decode windows: one track's VAD chunks grouped so Whisper sees each stretch of speech once.

Remote VAD chunks are about a second long, too short for the decoder's context. The daemon
groups them into windows and decodes each window once, with word timings. Speakers stay per
chunk ("piece"): a window can hold two remote voices, so each word takes the voice of the
piece it overlaps most, and the window's words split into segments where the voice changes.

Every time here is audio time (seconds since the meeting started, from the sample counter),
so a replay fed faster than real time windows exactly like a live meeting.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from meetscribe.models import Track, Word

SAMPLE_RATE = 16000
GAP_S = 1.0  # a pause this long closes the window
MAX_WINDOW_S = 20.0  # Whisper decodes 30 s at most; leave room


class ChunkLike(Protocol):
    track: Track
    t0: float
    t1: float
    samples: np.ndarray


@dataclass
class Piece:
    """One VAD chunk, or the part of one that fits in a window. Its speaker is decided alone."""

    t0: float
    t1: float
    samples: np.ndarray | None  # dropped once decoded; only the times and embedding are kept
    emb: np.ndarray | None = None
    speaker_id: str = ""  # the live tracker's label


@dataclass
class Window:
    track: Track
    pieces: list[Piece] = field(default_factory=list)

    @property
    def t0(self) -> float:
        return self.pieces[0].t0

    @property
    def t1(self) -> float:
        return self.pieces[-1].t1

    def samples(self) -> np.ndarray:
        """The window's audio. Pauses between pieces are silence, so decoder times map back
        to meeting time by adding t0."""
        out = np.zeros(round((self.t1 - self.t0) * SAMPLE_RATE), dtype=np.float32)
        for p in self.pieces:
            assert p.samples is not None
            i = round((p.t0 - self.t0) * SAMPLE_RATE)
            n = min(len(p.samples), len(out) - i)
            out[i : i + n] = p.samples[:n]
        return out


@dataclass
class Decoded:
    """A decoded window as the end-of-meeting relabel needs it: words and per-piece voices."""

    track: Track
    lang: str | None
    words: list[Word]
    pieces: list[Piece]


class Windower:
    """Groups one track's chunks into windows. A window closes at a pause of GAP_S or more,
    or once it spans MAX_WINDOW_S; a chunk that crosses the cap is split at a sample."""

    def __init__(self, track: Track, gap: float = GAP_S, max_s: float = MAX_WINDOW_S) -> None:
        self._track = track
        self._gap = gap
        self._max_n = round(max_s * SAMPLE_RATE)  # in samples, so splits land on one
        self._open: Window | None = None

    def add(self, chunk: ChunkLike) -> list[Window]:
        """Takes the next chunk; returns the windows it closed."""
        out: list[Window] = []
        if self._open is not None and chunk.t0 - self._open.t1 >= self._gap:
            out.append(self._close())
        t0, samples = chunk.t0, chunk.samples
        while len(samples):
            if self._open is None:
                self._open = Window(self._track)
            start = self._open.t0 if self._open.pieces else t0
            room = self._max_n - round((t0 - start) * SAMPLE_RATE)
            head = samples[: max(room, 0)]
            if len(head):
                t1 = t0 + len(head) / SAMPLE_RATE
                self._open.pieces.append(Piece(t0, t1, head))
                t0, samples = t1, samples[len(head) :]
            if room <= len(head):  # the window is full
                out.append(self._close())
        return out

    def progress(self, t: float, in_speech: bool) -> list[Window]:
        """The track's audio has reached `t`. Closes the window after a pause, or at the cap
        even while speech continues (that speech starts the next window), so a word waits at
        most about MAX_WINDOW_S before it is decoded."""
        w = self._open
        if w is None or not w.pieces:
            return []
        paused = not in_speech and t - w.t1 >= self._gap
        if paused or round((t - w.t0) * SAMPLE_RATE) >= self._max_n:
            return [self._close()]
        return []

    def flush(self) -> list[Window]:
        return [self._close()] if self._open is not None and self._open.pieces else []

    def _close(self) -> Window:
        w, self._open = self._open, None
        assert w is not None
        return w


def piece_of(word: Word, pieces: list[Piece]) -> int:
    """The piece a word belongs to: the one it overlaps most, else the nearest in time."""

    def overlap(i: int) -> float:
        # Negative for a piece the word misses: minus the gap, so the largest is the nearest.
        return min(word[1], pieces[i].t1) - max(word[0], pieces[i].t0)

    return max(range(len(pieces)), key=overlap)


def runs(words: list[Word], pieces: list[Piece], speaker_of: list[str]) -> Iterator[tuple[str, list[Word]]]:
    """Consecutive words with the same speaker, as (speaker_id, words). `speaker_of[i]` is
    piece i's speaker. No run mixes two voices."""
    cur: list[Word] = []
    cur_sid = ""
    for w in words:
        sid = speaker_of[piece_of(w, pieces)]
        if cur and sid != cur_sid:
            yield cur_sid, cur
            cur = []
        cur_sid = sid
        cur.append(w)
    if cur:
        yield cur_sid, cur


def text_of(words: list[Word]) -> str:
    return " ".join(w[2] for w in words)
