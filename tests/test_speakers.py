"""VoiceBook, SpeakerTracker (synthetic vectors, no models), Embedder (CPU), and the GPU
mini-pipeline: replay -> Segmenter -> Transcriber -> Embedder -> SpeakerTracker."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from meetscribe import speakers as speakers_mod
from meetscribe.config import Config
from meetscribe.models import Speaker
from meetscribe.speakers import SpeakerTracker, VoiceBook

FIXTURES = Path(__file__).parent / "fixtures"
DIM = 192


def _unit(v: np.ndarray) -> np.ndarray:
    return (v / np.linalg.norm(v)).astype(np.float32)


def _voice(seed: int) -> np.ndarray:
    return _unit(np.random.default_rng(seed).standard_normal(DIM))


def _same_voice(v: np.ndarray, seed: int, noise: float = 0.05) -> np.ndarray:
    """A near-duplicate of `v` (cosine about 0.998), standing in for another utterance by the same person."""
    # Scale per dimension so the noise norm is about `noise`, not noise * sqrt(DIM).
    return _unit(v + noise * np.random.default_rng(seed).standard_normal(DIM) / np.sqrt(DIM))


def _tracker(tmp_path: Path, voicebook: VoiceBook | None = None, **kw) -> SpeakerTracker:
    cfg = Config().speakers
    book = voicebook or VoiceBook(tmp_path / "voices.json")
    return SpeakerTracker(cfg, me_name="Raja", voicebook=book, **kw)


# ----- VoiceBook -----------------------------------------------------------------------


def test_voicebook_round_trip(tmp_path):
    path = tmp_path / "voices.json"
    book = VoiceBook(path)
    assert book.names() == [] and book.match(_voice(1), 0.5) is None

    ann = _voice(1)
    book.remember("Ann", ann)
    book.remember("Ann", _same_voice(ann, 2))
    book.remember("Bob", _voice(3))

    data = json.loads(path.read_text())
    assert data["version"] == 1
    assert data["voices"]["Ann"]["count"] == 2
    assert len(data["voices"]["Ann"]["embedding"]) == DIM
    assert np.linalg.norm(data["voices"]["Ann"]["embedding"]) == pytest.approx(1.0, abs=1e-5)

    reloaded = VoiceBook(path)
    assert reloaded.names() == ["Ann", "Bob"]
    assert reloaded.match(_same_voice(ann, 4), 0.6) == "Ann"
    assert reloaded.match(_voice(3), 0.6) == "Bob"
    assert reloaded.match(_voice(99), 0.6) is None


def test_voicebook_save_is_atomic(tmp_path, monkeypatch):
    path = tmp_path / "voices.json"
    book = VoiceBook(path)
    book.remember("Ann", _voice(1))
    before = path.read_text()

    def boom(*_):
        raise OSError("disk full")

    monkeypatch.setattr(speakers_mod.os, "replace", boom)
    with pytest.raises(OSError):
        book.remember("Bob", _voice(2))
    monkeypatch.undo()
    assert path.read_text() == before  # the old file is intact; no half-written JSON
    assert VoiceBook(path).names() == ["Ann"]


# ----- SpeakerTracker --------------------------------------------------------------------


def test_two_directions_make_two_speakers(tmp_path):
    t = _tracker(tmp_path)
    a, b = _voice(10), _voice(20)
    ids = [t.assign("others", v) for v in (a, _same_voice(a, 1), b, _same_voice(b, 2), _same_voice(a, 3))]
    assert ids == ["s1", "s1", "s2", "s2", "s1"]
    names = {sid: sp.name for sid, sp in t.speakers.items() if sp.track == "others"}
    assert names == {"s1": "Speaker 1", "s2": "Speaker 2"}
    assert all(not sp.named for sp in t.speakers.values() if sp.track == "others")


def test_me_track_is_always_me(tmp_path):
    t = _tracker(tmp_path)
    assert t.assign("me", _voice(1)) == "me"
    assert t.assign("me", None) == "me"
    assert t.speakers["me"] == Speaker("me", "Raja", "me", named=True)
    assert t.assign("others", _voice(2)) == "s1"  # "me" does not take a cluster id


def test_none_embedding_inherits_previous_others_speaker(tmp_path):
    t = _tracker(tmp_path)
    a, b = _voice(10), _voice(20)
    assert t.assign("others", a) == "s1"
    assert t.assign("others", None) == "s1"  # too short to embed
    assert t.assign("others", b) == "s2"
    assert t.assign("others", None) == "s2"


def test_short_chunk_joins_the_closest_voice_without_moving_it(tmp_path):
    t = _tracker(tmp_path)
    a, b = _voice(10), _voice(20)
    t.assign("others", a)
    t.assign("others", b)  # b spoke last
    before = t.centroid("s1")
    weak_a = _unit(a + 1.2 * _voice(30))  # noisy short-chunk view of a: cosine ~0.6, under the join threshold
    assert t.assign("others", weak_a, duration_s=0.8) == "s1"
    assert np.allclose(t.centroid("s1"), before)  # a weak hint never updates a centroid
    assert t.assign("others", _voice(40), duration_s=0.8) == "s1"  # unrelated short chunk: previous speaker
    assert set(t.speakers) == {"me", "s1", "s2"}  # and never a new speaker


def test_none_first_then_embedding_adopts_the_speaker(tmp_path):
    t = _tracker(tmp_path)
    first = t.assign("others", None)  # no previous speaker: a new one is created without a centroid
    assert first == "s1"
    assert t.assign("others", _voice(10)) == "s1"  # the next embedded segment is the same person
    assert t.centroid("s1") is not None
    assert t.assign("others", _voice(20)) == "s2"


def test_voicebook_match_names_the_speaker(tmp_path):
    book = VoiceBook(tmp_path / "voices.json")
    ann = _voice(10)
    book.remember("Ann", ann)
    t = _tracker(tmp_path, voicebook=book)
    sid = t.assign("others", _same_voice(ann, 1))
    sp = t.speakers[sid]
    assert (sp.name, sp.named) == ("Ann", True)


def test_voicebook_below_threshold_does_not_name(tmp_path):
    book = VoiceBook(tmp_path / "voices.json")
    book.remember("Ann", _voice(10))
    t = _tracker(tmp_path, voicebook=book)
    sid = t.assign("others", _voice(77))  # unrelated voice
    assert (t.speakers[sid].name, t.speakers[sid].named) == (f"Speaker {sid[1:]}", False)


def test_rename_and_remember_persists_the_voice(tmp_path):
    book = VoiceBook(tmp_path / "voices.json")
    t = _tracker(tmp_path, voicebook=book)
    b = _voice(20)
    sid = t.assign("others", b)
    sp = t.rename(sid, "Bob", remember=False)
    assert (sp.name, sp.named) == ("Bob", True)
    assert book.names() == []  # remember=False stores nothing

    t.rename(sid, "Bob", remember=True)
    assert book.names() == ["Bob"]

    # A later meeting names the same voice automatically.
    later = _tracker(tmp_path, voicebook=VoiceBook(tmp_path / "voices.json"))
    sid2 = later.assign("others", _same_voice(b, 5))
    assert (later.speakers[sid2].name, later.speakers[sid2].named) == ("Bob", True)


def test_centroid_is_unit_and_close_to_the_voice(tmp_path):
    t = _tracker(tmp_path)
    a = _voice(10)
    t.assign("others", a)
    t.assign("others", _same_voice(a, 1))
    c = t.centroid("s1")
    assert np.linalg.norm(c) == pytest.approx(1.0, abs=1e-5)
    assert float(np.dot(c, a)) > 0.99
    assert t.centroid("me") is None


def test_existing_speakers_are_kept_and_numbering_continues(tmp_path):
    existing = {"s2": Speaker("s2", "Ann", "others", named=True)}
    t = _tracker(tmp_path, existing=existing)
    assert t.speakers["s2"].name == "Ann"
    assert t.assign("others", _voice(10)) == "s3"  # loaded speakers have no centroid, so no match
    assert t.speakers["s3"].name == "Speaker 3"


# ----- Embedder (CPU) --------------------------------------------------------------------


@pytest.mark.skipif(not Path(Config().speakers.embedding_model).exists(), reason="TitaNet model not downloaded")
def test_embedder_returns_unit_vectors_and_skips_short_audio():
    import soundfile as sf

    from meetscribe.speakers import Embedder

    audio, _ = sf.read(FIXTURES / "others.ogg", dtype="float32")
    emb = Embedder(Config().speakers)
    assert emb.embed(audio[: int(16000 * 0.4)]) is None  # shorter than EMBED_FLOOR_S
    vec = emb.embed(audio[: 16000 * 3])
    assert vec is not None and vec.shape == (DIM,)
    assert float(np.linalg.norm(vec)) == pytest.approx(1.0, abs=1e-4)


# ----- GPU mini-pipeline -----------------------------------------------------------------


def _overlap(a0: float, a1: float, b0: float, b1: float) -> float:
    return max(0.0, min(a1, b1) - max(a0, b0))


@pytest.fixture(scope="module")
def pipeline_run(tmp_path_factory):
    """Replays the fixtures through the whole chain once; returns (chunk, speaker_id, truth_id) rows."""
    from meetscribe.capture import Recorder
    from meetscribe.segmenter import Segmenter, SpeechChunk
    from meetscribe.speakers import Embedder
    from meetscribe.stt import Transcriber

    cfg = Config()
    for path in (cfg.stt.model, cfg.speakers.embedding_model, cfg.vad.model):
        if not Path(path).exists():
            pytest.skip(f"model missing: {path}")
    tmp = tmp_path_factory.mktemp("pipeline")

    segmenters = {t: Segmenter(cfg.vad, t) for t in ("me", "others")}
    chunks: list[SpeechChunk] = []

    def on_audio(track, samples, offset):  # replay calls this from one thread
        chunks.extend(segmenters[track].feed(samples))

    rec = Recorder(cfg, tmp / "audio", on_audio, replay_dir=FIXTURES, realtime=False)
    rec.start()
    try:
        assert rec.wait_done(timeout=120)
    finally:
        rec.stop()
    for seg in segmenters.values():
        chunks += seg.flush()
    chunks.sort(key=lambda c: c.t0)

    stt = Transcriber(cfg.stt)
    stt.warmup()
    emb = Embedder(cfg.speakers)
    tracker = SpeakerTracker(cfg.speakers, cfg.me_name, VoiceBook(tmp / "voices.json"))
    rows = []
    for c in chunks:
        stt.transcribe(c.samples)  # timed in test_stt; here it only proves the chain runs
        e = emb.embed(c.samples) if c.track == "others" else None
        rows.append((c, tracker.assign(c.track, e, c.t1 - c.t0)))

    truth = json.loads((FIXTURES / "truth.json").read_text())["segments"]
    labelled = []  # (chunk, speaker_id, truth speaker id) for others-track chunks that overlap speech
    for c, sid in rows:
        if c.track != "others":
            continue
        cands = [(t, _overlap(c.t0, c.t1, t["t0"], t["t1"])) for t in truth if t["track"] == "others"]
        best, ov = max(cands, key=lambda x: x[1])
        if ov > 0:
            labelled.append((c, sid, best["speaker"]))
    return rows, labelled


@pytest.mark.gpu
def test_pipeline_gives_three_others_speakers_plus_me(pipeline_run):
    rows, labelled = pipeline_run
    assert all(sid == "me" for c, sid in rows if c.track == "me")
    others = {sid for c, sid in rows if c.track == "others"}
    assert len(others) == 3, others

    # Per truth speaker: the cluster that holds most of its speech, and how much of it that is.
    dominant: dict[str, str] = {}
    for truth_id in ("S1", "S2", "S3"):
        dur: dict[str, float] = {}
        for c, sid, tid in labelled:
            if tid == truth_id:
                dur[sid] = dur.get(sid, 0.0) + (c.t1 - c.t0)
        total = sum(dur.values())
        best = max(dur, key=dur.get)
        dominant[truth_id] = best
        assert dur[best] / total >= 0.9, (truth_id, dur)
    assert len(set(dominant.values())) == 3, dominant
    print(f"\nclusters: {len(others)} others speakers; dominant cluster per truth speaker: {dominant}")


@pytest.mark.gpu
def test_pipeline_every_chunk_matches_its_truth_speaker(pipeline_run):
    _, labelled = pipeline_run
    cluster_of_truth: dict[str, set[str]] = {}
    for _, sid, tid in labelled:
        cluster_of_truth.setdefault(tid, set()).add(sid)
    for truth_id, clusters in cluster_of_truth.items():
        assert len(clusters) == 1, (truth_id, clusters)


def test_corrupt_voicebook_is_moved_aside(tmp_path):
    path = tmp_path / "voices.json"
    path.write_text("{not json")
    book = VoiceBook(path)
    assert book.names() == []
    assert not path.exists()
    assert (tmp_path / "voices.json.corrupt").read_text() == "{not json"
