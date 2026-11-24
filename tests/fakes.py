"""In-memory stand-ins for the pipeline modules, so the daemon runs without audio, models or ffmpeg.

Speakers are simulated by `voice(index)`: the first sample names the voice, FakeEmbedder returns a
one-hot embedding for it, and FakeTracker clusters on that. The voicebook is a shared dict, which
mirrors how a remembered voice carries over between meetings.
"""

from __future__ import annotations

import copy
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from meetscribe.daemon import Backends
from meetscribe.models import Mark, MeetingMeta, Notes, NotesKind, Segment, Speaker, Track

SR = 16000
N_VOICES = 4


def voice(index: int, n: int = 1600) -> np.ndarray:
    """An audio block spoken by voice `index`. 1600 samples is 0.1 s at 16 kHz."""
    if not 0 <= index < N_VOICES:
        raise ValueError(f"voice index out of range: {index}")
    samples = np.zeros(n, dtype=np.float32)
    samples[0] = index
    return samples


@dataclass
class FakeChunk:
    track: Track
    t0: float
    t1: float
    samples: np.ndarray


class FakeSegmenter:
    """Treats every fed block as one speech chunk. Nothing is ever pending, so flush is empty."""

    def __init__(self, track: Track) -> None:
        self.track = track
        self.t = 0.0

    def feed(self, samples: np.ndarray) -> list[FakeChunk]:
        if len(samples) == 0:
            return []
        t0 = self.t
        self.t += len(samples) / SR
        return [FakeChunk(self.track, t0, self.t, np.array(samples, copy=True))]

    def flush(self) -> list[FakeChunk]:
        return []


@dataclass
class FakeSttResult:
    text: str
    lang: str | None = "en"
    avg_logprob: float = -0.1
    no_speech_prob: float = 0.0


class FakeTranscriber:
    """Returns `texts` in order, cycling. With no texts, returns numbered lines."""

    def __init__(self, texts: Sequence[str] | None = None) -> None:
        self.texts = list(texts) if texts else None
        self.calls = 0

    def warmup(self) -> None:
        pass

    def transcribe(self, samples: np.ndarray) -> FakeSttResult:
        self.calls += 1
        if self.texts is None:
            return FakeSttResult(text=f"line {self.calls}")
        return FakeSttResult(text=self.texts[(self.calls - 1) % len(self.texts)])


class FakeEmbedder:
    def __init__(self) -> None:
        self.calls = 0

    def embed(self, samples: np.ndarray) -> np.ndarray | None:
        self.calls += 1
        return np.eye(N_VOICES, dtype=np.float32)[int(samples[0])]


class FakeTracker:
    """Clusters by voice like SpeakerTracker: the first voice is s1, named "Speaker 1" unless remembered."""

    def __init__(self, me_name: str, existing: dict[str, Speaker] | None, remembered: dict[int, str]) -> None:
        self._speakers: dict[str, Speaker] = dict(existing or {})
        self._speakers.setdefault("me", Speaker(id="me", name=me_name, track="me", named=True))
        self._voice_of: dict[str, int] = {}
        self._by_voice: dict[int, str] = {}
        self._remembered = remembered

    @property
    def speakers(self) -> dict[str, Speaker]:
        return self._speakers

    def assign(self, track: Track, emb: np.ndarray | None, duration_s: float | None = None) -> str:
        if track == "me":
            return "me"
        idx: int | None = None
        if emb is not None:
            idx = int(np.argmax(emb))
            if idx in self._by_voice:
                return self._by_voice[idx]
        elif remote := [sid for sid in self._speakers if sid != "me"]:
            return remote[-1]  # no embedding: keep the previous remote speaker, as the real tracker does
        sid = f"s{len(self._speakers)}"  # "me" counts, so the first remote speaker is s1
        name = self._remembered.get(idx) if idx is not None else None
        self._speakers[sid] = Speaker(
            id=sid, name=name or f"Speaker {len(self._speakers)}", track="others", named=name is not None
        )
        if idx is not None:
            self._by_voice[idx] = sid
            self._voice_of[sid] = idx
        return sid

    def rename(self, speaker_id: str, name: str, remember: bool) -> Speaker:
        if speaker_id not in self._speakers:
            raise KeyError(speaker_id)
        speaker = replace(self._speakers[speaker_id], name=name, named=True)
        self._speakers[speaker_id] = speaker
        if remember and speaker_id in self._voice_of:
            self._remembered[self._voice_of[speaker_id]] = name
        return speaker


class FakeRecorder:
    def __init__(
        self,
        on_audio: Callable[[Track, np.ndarray, int], None],
        replay_dir: Path | None,
        realtime: bool,
        fail_start: bool,
    ) -> None:
        self.on_audio = on_audio
        self.replay_dir = replay_dir
        self.realtime = realtime
        self.fail_start = fail_start
        self.started = False
        self.stopped = False
        self._done = False
        self._error: str | None = None

    def start(self) -> None:
        if self.fail_start:
            raise RuntimeError("no audio device")
        self.started = True

    def stop(self) -> None:
        self.stopped = True

    def wait_done(self, timeout: float | None = None) -> bool:
        end = time.monotonic() + (timeout or 0.0)
        while not self._done and time.monotonic() < end:
            time.sleep(0.01)
        return self._done

    @property
    def levels(self) -> dict[Track, float]:
        return {"me": 0.25, "others": 0.5}

    @property
    def error(self) -> str | None:
        return self._error

    def emit(self, track: Track, samples: np.ndarray) -> None:
        """Deliver one audio block as a capture reader thread would."""
        self.on_audio(track, samples, 0)

    def finish_replay(self) -> None:
        self._done = True

    def fail(self, message: str) -> None:
        self._error = message


class FakeSummarizer:
    def __init__(self) -> None:
        self.live_calls: list[int] = []
        self.final_calls: list[int] = []
        self.final_gate: threading.Event | None = None  # when set, final() waits for it
        self.released = 0

    def live(self, segments: list[Segment], speakers: dict[str, Speaker], previous: Notes | None) -> Notes:
        self.live_calls.append(len(segments))
        return Notes(
            kind="live",
            markdown=f"## Live\n- {len(segments)} segments",
            generated_at=time.time(),
            model="fake",
            upto_t=segments[-1].t1 if segments else 0.0,
        )

    def final(self, segments: list[Segment], speakers: dict[str, Speaker], marks: list[Mark], title: str) -> Notes:
        if self.final_gate is not None:
            self.final_gate.wait(10)
        self.final_calls.append(len(segments))
        return Notes(
            kind="final",
            markdown=f"## Final: {title}\n- {len(segments)} segments",
            generated_at=time.time(),
            model="fake",
            upto_t=segments[-1].t1 if segments else 0.0,
        )


    def release(self) -> None:
        self.released += 1


class FakeMeetingDir:
    def __init__(self, root: Path, meta: MeetingMeta) -> None:
        self.path = root / meta.id
        self.id = meta.id
        self._meta = copy.deepcopy(meta)
        self._segments: list[Segment] = []
        self._live: list[Segment] | None = None  # set once replace_segments runs
        self._notes: dict[str, Notes] = {}
        self.screen_events: list[dict] = []

    def meta(self) -> MeetingMeta:
        return copy.deepcopy(self._meta)

    def save_meta(self, meta: MeetingMeta) -> None:
        self._meta = copy.deepcopy(meta)

    def audio_dir(self) -> Path:
        path = self.path / "audio"
        path.mkdir(parents=True, exist_ok=True)
        return path

    def append_segment(self, seg: Segment) -> None:
        self._segments.append(copy.deepcopy(seg))

    def append_screen_event(self, record: dict) -> None:
        self.screen_events.append(copy.deepcopy(record))

    def segments(self) -> list[Segment]:
        return list(self._segments)

    def live_segments(self) -> list[Segment]:
        return list(self._live if self._live is not None else self._segments)

    def replace_segments(self, segments: list[Segment]) -> None:
        if self._live is None:
            self._live = self._segments
        self._segments = [copy.deepcopy(s) for s in segments]

    def write_notes(self, notes: Notes) -> Path:
        self._notes[notes.kind] = notes
        self.path.mkdir(parents=True, exist_ok=True)
        path = self.path / ("notes.md" if notes.kind == "final" else "notes.live.md")
        path.write_text(notes.markdown)
        return path

    def read_notes(self, kind: NotesKind) -> Notes | None:
        return self._notes.get(kind)

    def rename_speaker(self, speaker_id: str, name: str) -> None:
        if speaker_id in self._meta.speakers:
            self._meta.speakers[speaker_id] = replace(self._meta.speakers[speaker_id], name=name, named=True)


class FakeStore:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.dirs: dict[str, FakeMeetingDir] = {}
        self._count = 0

    def create_meeting(self, title: str | None, started_at: float, me_name: str) -> FakeMeetingDir:
        self._count += 1
        meta = MeetingMeta(
            id=f"m{self._count:03d}",
            title=title or "",
            started_at=started_at,
            speakers={"me": Speaker(id="me", name=me_name, track="me", named=True)},
        )
        md = FakeMeetingDir(self.root, meta)
        self.dirs[meta.id] = md
        return md

    def list_meetings(self) -> list[MeetingMeta]:
        return sorted((md.meta() for md in self.dirs.values()), key=lambda m: m.started_at, reverse=True)

    def open(self, meeting_id: str) -> FakeMeetingDir:
        return self.dirs[meeting_id]  # KeyError when missing, as Store.open does

    def latest(self) -> FakeMeetingDir | None:
        if not self.dirs:
            return None
        return max(self.dirs.values(), key=lambda md: md.meta().started_at)


@dataclass
class World:
    """Handles to every fake, so tests can drive audio and inspect what the daemon did."""

    store: FakeStore
    summarizer: FakeSummarizer
    transcriber: FakeTranscriber
    embedder: FakeEmbedder
    recorders: list[FakeRecorder]
    remembered: dict[int, str]


def make_backends(
    root: Path,
    texts: Sequence[str] | None = None,
    fail_start: bool = False,
    me_name: str = "Tester",
) -> tuple[Backends, World]:
    world = World(
        store=FakeStore(root),
        summarizer=FakeSummarizer(),
        transcriber=FakeTranscriber(texts),
        embedder=FakeEmbedder(),
        recorders=[],
        remembered={},
    )

    def new_recorder(
        _out_dir: Path, on_audio: Callable[[Track, np.ndarray, int], None], replay_dir: Path | None, realtime: bool
    ) -> FakeRecorder:
        rec = FakeRecorder(on_audio, replay_dir, realtime, fail_start)
        world.recorders.append(rec)
        return rec

    def new_tracker(existing: dict[str, Speaker] | None) -> FakeTracker:
        return FakeTracker(me_name, existing, world.remembered)

    backends = Backends(
        new_recorder=new_recorder,
        new_segmenter=lambda track: FakeSegmenter(track),
        transcriber=world.transcriber,
        embedder=world.embedder,
        new_tracker=new_tracker,
        summarizer=world.summarizer,
        store=world.store,
        release_llm=world.summarizer.release,
    )
    return backends, world
