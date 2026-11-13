"""End-of-meeting refinement: offline voice clustering, windows and language choice."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from meetscribe.config import SpeakersConfig
from meetscribe.models import Segment, Speaker
from meetscribe.refine import SAMPLE_RATE, best_decode, refine, windows
from meetscribe.speakers import cluster


@dataclass
class R:
    text: str
    lang: str | None
    avg_logprob: float
    no_speech_prob: float = 0.0


def seg(i: int, t0: float, t1: float, track: str = "others", sid: str = "s1", text: str = "x") -> Segment:
    return Segment(id=i, t0=t0, t1=t1, track=track, speaker_id=sid, text=text)  # type: ignore[arg-type]


def unit(*v: float) -> np.ndarray:
    a = np.array(v, dtype=np.float32)
    return a / np.linalg.norm(a)


# --- cluster ---------------------------------------------------------------------------


def test_cluster_separates_two_voices_and_orders_by_weight():
    a, b = unit(1, 0.1, 0), unit(0, 1, 0.1)
    embs = np.stack([a, b, a, b, a])
    labels = cluster(embs, np.array([1.0, 5, 1, 5, 1]), stop=0.35)
    assert labels.tolist() == [1, 0, 1, 0, 1]  # the 10 s voice is label 0


def test_cluster_folds_a_tiny_voice_into_its_nearest():
    a, b, c = unit(1, 0, 0), unit(0, 1, 0), unit(0.3, 0.1, 1)
    labels = cluster(np.stack([a, a, b, b, c]), np.array([20.0, 20, 15, 15, 2]), stop=0.5, min_weight=10)
    assert len(set(labels.tolist())) == 2
    assert labels[4] == labels[0]  # c is closer to a than to b


def test_cluster_merges_down_to_n_but_never_splits():
    a, b, c = unit(1, 0, 0), unit(0, 1, 0), unit(0, 0, 1)
    embs = np.stack([a, b, c])
    w = np.array([10.0, 10, 10])
    assert len(set(cluster(embs, w, stop=0.5, n=2).tolist())) == 2
    assert len(set(cluster(np.stack([a, a]), np.array([5.0, 5]), stop=0.5, n=3).tolist())) == 1


# --- windows ---------------------------------------------------------------------------


def test_windows_merge_same_voice_and_split_on_voice_gap_and_length():
    segs = [
        seg(1, 0.0, 1.0),
        seg(2, 1.5, 2.0),  # same voice, gap 0.5: joins
        seg(3, 2.2, 3.0),  # other voice: new window
        seg(4, 5.0, 6.0),  # same voice as 3, but gap 2 s: new window
        seg(5, 0.0, 2.0, track="me", sid="me"),
    ]
    out = windows(segs, [0, 0, 1, 1, -1])
    assert [(w.track, w.label, w.t0, w.t1) for w in out] == [
        ("me", -1, 0.0, 2.0),
        ("others", 0, 0.0, 2.0),
        ("others", 1, 2.2, 3.0),
        ("others", 1, 5.0, 6.0),
    ]
    long = [seg(i, i * 1.0, i * 1.0 + 0.9) for i in range(30)]
    assert all(w.t1 - w.t0 <= 20.0 for w in windows(long, [0] * 30))


# --- language choice -------------------------------------------------------------------


class ByLanguage:
    """Fake transcriber: a fixed result per forced language."""

    def __init__(self, results: dict[str | None, R]):
        self.results = results
        self.calls: list[str | None] = []

    def transcribe(self, samples: np.ndarray, language: str | None = None) -> R:
        self.calls.append(language)
        return self.results[language]


def test_best_decode_keeps_the_most_confident_language():
    t = ByLanguage({"en": R("Hey Corona, it's getting worse", "en", -1.02), "hi": R("अरे करो ना", "hi", -0.21)})
    assert best_decode(t, np.zeros(10), ["en", "hi"]).lang == "hi"
    t = ByLanguage({"en": R("Okay.", "en", -0.3), "hi": R("गम्हें", "hi", -1.2)})
    assert best_decode(t, np.zeros(10), ["en", "hi"]).text == "Okay."


def test_best_decode_ignores_empty_decodes_and_can_detect_freely():
    t = ByLanguage({"en": R("", "en", -0.1), "hi": R("हाँ", "hi", -0.9)})
    assert best_decode(t, np.zeros(10), ["en", "hi"]).text == "हाँ"
    t = ByLanguage({"en": R("", "en", -0.1)})
    assert best_decode(t, np.zeros(10), ["en"]) is None
    t = ByLanguage({None: R("hola", "es", -0.5)})
    assert best_decode(t, np.zeros(10), []).lang == "es"
    assert t.calls == [None]


# --- refine ----------------------------------------------------------------------------


class ToneEmbedder:
    """The 'voice' of a clip is its constant sample value: 0.1 and 0.2 are two people."""

    def embed(self, samples: np.ndarray) -> np.ndarray | None:
        if len(samples) < SAMPLE_RATE // 2:
            return None
        v = float(samples[0])
        return unit(1, 0, 0) if v < 0.15 else unit(0, 1, 0)


class Echo:
    """Decodes each clip as its start time, so tests can see which windows were transcribed."""

    def __init__(self):
        self.calls = 0

    def transcribe(self, samples: np.ndarray, language: str | None = None) -> R:
        self.calls += 1
        return R(f"{language}:{len(samples) / SAMPLE_RATE:.1f}s", language, -0.5 if language == "hi" else -0.9)


def track(spans: list[tuple[float, float, float]], total_s: float = 60.0) -> np.ndarray:
    x = np.zeros(int(total_s * SAMPLE_RATE), dtype=np.float32)
    for t0, t1, v in spans:
        x[int(t0 * SAMPLE_RATE) : int(t1 * SAMPLE_RATE)] = v
    return x


def test_refine_reclusters_split_live_speakers_and_keeps_names():
    # Live tracking split voice A over s1 and s3 and named s1 "Asha"; voice B is s2.
    live_segs = [
        seg(1, 0.0, 6.0, sid="s1"),
        seg(2, 6.5, 7.0, sid="s3"),  # A again, short: merges into A's window
        seg(3, 10.0, 16.0, sid="s2"),
        seg(4, 20.0, 26.0, sid="s3"),
        seg(5, 30.0, 30.3, sid="s2"),  # too short to embed: nearest in time is A at 20 s
        seg(6, 40.0, 52.0, sid="s2"),
        seg(7, 2.0, 4.0, track="me", sid="me"),
    ]
    audio = {
        "others": track([(0, 7, 0.1), (10, 16, 0.2), (20, 26, 0.1), (30, 30.3, 0.1), (40, 52, 0.2)]),
        "me": track([(2, 4, 0.5)]),
    }
    live = {
        "me": Speaker("me", "Raja", "me", True),
        "s1": Speaker("s1", "Asha", "others", True),
        "s2": Speaker("s2", "Speaker 2", "others"),
        "s3": Speaker("s3", "Speaker 3", "others"),
    }
    out, speakers = refine(audio, live_segs, live, Echo(), ToneEmbedder(), SpeakersConfig(), ["en", "hi"])

    assert set(speakers) == {"me", "s1", "s2"}
    assert speakers["s1"].name == "Asha" and speakers["me"].name == "Raja"
    assert speakers["s2"].name == "Speaker 1"  # renumbered: the only unnamed remote voice
    assert [(s.t0, s.speaker_id) for s in out] == [
        (0.0, "s1"),
        (2.0, "me"),
        (10.0, "s2"),
        (20.0, "s1"),
        (30.0, "s1"),
        (40.0, "s2"),
    ]
    assert out[0].t1 == 7.0  # segments 1 and 2 were decoded as one window
    assert all(s.lang == "hi" and s.text.startswith("hi:") for s in out)
    assert [s.id for s in out] == list(range(1, 7))


def test_refine_with_nothing_embeddable_keeps_one_remote_voice():
    live_segs = [seg(1, 0.0, 0.4, sid="s4"), seg(2, 1.5, 1.8, sid="s5")]  # s4 has more speech
    out, speakers = refine(
        {"others": track([(0, 2, 0.1)], 3), "me": np.zeros(0, np.float32)},
        live_segs,
        {},
        Echo(),
        ToneEmbedder(),
        SpeakersConfig(),
        ["hi"],
    )
    assert {s.speaker_id for s in out} == {"s4"}
    assert speakers["s4"].name == "Speaker 1"
