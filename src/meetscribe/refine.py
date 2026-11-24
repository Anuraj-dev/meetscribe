"""End-of-meeting transcript refinement from the saved audio.

Live transcription works on VAD chunks, and remote speech arrives in pieces about one
second long. That is too short for Whisper's language detection and for the decoder's
context, and the live speaker tracker has to decide on each chunk alone. In the 2026-11-12
meeting this produced 25 languages and 16 "speakers" for 2 remote people.

Once the meeting ends:
1. Every remote chunk is embedded and the chunks are clustered offline (average linkage over
   the whole meeting). Chunks are clustered one by one, not as merged windows: a merged window
   can hold both remote people and pulls the voices together until they become one cluster.
2. Consecutive chunks from the same voice are merged into windows of up to MAX_WINDOW_S.
3. Each window is decoded in every allowed language and the most confident decode is kept.
   Whisper's language detection called Hindi speech "en" in over half of the windows, and
   decoding Hindi as English makes it invent English. Hindi decodes are byte-level Devanagari
   and score higher per token, so English wins only when it really is English.
"""

from __future__ import annotations

import logging
import subprocess
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from meetscribe.config import SpeakersConfig
from meetscribe.models import ME_SPEAKER_ID, TRACKS, Segment, Speaker, Track
from meetscribe.speakers import cluster
from meetscribe.stt import SttResult
from meetscribe.timing import log_stage, timed

log = logging.getLogger(__name__)

SAMPLE_RATE = 16000
GAP_S = 1.0  # same-voice speech closer than this joins one window
MAX_WINDOW_S = 20.0  # Whisper decodes 30 s at most; leave room
CLUSTER_STOP = 0.35  # average-linkage cosine; see speakers.cluster
MIN_VOICE_S = 10.0  # a remote "voice" with less speech than this joins its nearest voice


class _Transcriber(Protocol):
    def transcribe(self, samples: np.ndarray, language: str | None = None) -> SttResult: ...


class _Embedder(Protocol):
    def embed(self, samples: np.ndarray) -> np.ndarray | None: ...


class _VoiceBook(Protocol):
    def match(self, emb: np.ndarray, threshold: float) -> str | None: ...


@dataclass
class Window:
    track: Track
    label: int  # remote voice cluster; -1 on the "me" track
    t0: float
    t1: float


def windows(
    segments: list[Segment], labels: list[int], gap: float = GAP_S, max_s: float = MAX_WINDOW_S
) -> list[Window]:
    """Merge consecutive same-track, same-label segments into windows of at most `max_s`,
    split at gaps of `gap` or more. `labels[i]` belongs to `segments[i]`."""
    out: list[Window] = []
    for track in TRACKS:
        cur: Window | None = None
        for seg, lab in sorted(
            ((s, lb) for s, lb in zip(segments, labels, strict=True) if s.track == track), key=lambda p: p[0].t0
        ):
            if cur is not None and lab == cur.label and seg.t0 - cur.t1 < gap and seg.t1 - cur.t0 <= max_s:
                cur.t1 = max(cur.t1, seg.t1)
                continue
            if cur is not None:
                out.append(cur)
            cur = Window(track, lab, seg.t0, seg.t1)
        if cur is not None:
            out.append(cur)
    return sorted(out, key=lambda w: (w.t0, w.track))


def decode_audio(path: Path) -> np.ndarray:
    """A recorded track as float32 16 kHz mono."""
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-nostdin", "-i", str(path), "-ac", "1", "-ar", str(SAMPLE_RATE), "-f", "f32le", "-"],
        capture_output=True,
        check=True,
    ).stdout
    return np.frombuffer(raw, dtype=np.float32)


def best_decode(transcriber: _Transcriber, samples: np.ndarray, languages: list[str]) -> SttResult | None:
    """The most confident non-empty decode over `languages` (free detection when empty)."""
    results = [transcriber.transcribe(samples, lang) for lang in languages] if languages else [transcriber.transcribe(samples)]
    kept = [r for r in results if r.text.strip()]
    return max(kept, key=lambda r: r.avg_logprob) if kept else None


def voice_labels(
    remote: list[Segment], audio: np.ndarray, embedder: _Embedder, n: int | None
) -> tuple[list[int], dict[int, np.ndarray]]:
    """A voice label per remote segment, and each voice's centroid. Segments too short to
    embed take the label of the nearest embedded segment in time."""
    with timed("refine.embed", segments=len(remote)):
        embs = [embedder.embed(audio[int(s.t0 * SAMPLE_RATE) : int(s.t1 * SAMPLE_RATE)]) for s in remote]
    have = [i for i, e in enumerate(embs) if e is not None]
    if not have:
        return [0] * len(remote), {}
    with timed("refine.cluster", embedded=len(have)) as f:
        found = cluster(
            np.stack([embs[i] for i in have]),
            np.array([remote[i].t1 - remote[i].t0 for i in have]),
            stop=CLUSTER_STOP,
            min_weight=MIN_VOICE_S,
            n=n,
        )
        f["voices"] = len(set(found.tolist()))
    labels = [-1] * len(remote)
    for i, lab in zip(have, found, strict=True):
        labels[i] = int(lab)
    for i, lab in enumerate(labels):
        if lab < 0:
            j = min(have, key=lambda h: abs(remote[h].t0 - remote[i].t0))
            labels[i] = labels[j]
    centroids: dict[int, np.ndarray] = {}
    for lab in set(found.tolist()):
        c = np.sum([embs[i] for i, f in zip(have, found, strict=True) if f == lab], axis=0)
        centroids[int(lab)] = c / max(float(np.linalg.norm(c)), 1e-9)
    return labels, centroids


def _speaker_ids(
    remote: list[Segment],
    labels: list[int],
    centroids: dict[int, np.ndarray],
    live: dict[str, Speaker],
    voicebook: _VoiceBook | None,
    cfg: SpeakersConfig,
) -> tuple[dict[int, str], dict[str, Speaker]]:
    """Speaker id per voice label, plus the speaker table. A voice keeps the live id it
    overlaps most, preferring a named one, so names given during the meeting survive."""
    votes: defaultdict[int, defaultdict[str, float]] = defaultdict(lambda: defaultdict(float))
    for seg, lab in zip(remote, labels, strict=True):
        votes[lab][seg.speaker_id] += seg.t1 - seg.t0
    next_n = 1 + max((int(s[1:]) for s in live if s[1:].isdigit()), default=0)
    ids: dict[int, str] = {}
    used: set[str] = set()
    # Heaviest voice first, so it gets first pick of the live ids.
    for lab in sorted(votes, key=lambda lb: -sum(votes[lb].values())):
        v = votes[lab]
        ranked = sorted(v, key=lambda s: (not (s in live and live[s].named), -v[s]))
        sid = next((s for s in ranked if s not in used and s != ME_SPEAKER_ID), None)
        if sid is None:
            sid, next_n = f"s{next_n}", next_n + 1
        used.add(sid)
        ids[lab] = sid

    speakers: dict[str, Speaker] = {ME_SPEAKER_ID: live.get(ME_SPEAKER_ID) or Speaker(ME_SPEAKER_ID, "Me", "me", True)}
    unnamed = 0
    for lab, sid in sorted(ids.items()):
        old = live.get(sid)
        if old is not None and old.named:
            speakers[sid] = old
            continue
        c = centroids.get(lab)
        name = voicebook.match(c, cfg.voicebook_threshold) if voicebook is not None and c is not None else None
        if name:
            speakers[sid] = Speaker(sid, name, "others", named=True)
        else:
            unnamed += 1
            speakers[sid] = Speaker(sid, f"Speaker {unnamed}", "others", named=False)
    return ids, speakers


def refine(
    audio: dict[Track, np.ndarray],
    live_segments: list[Segment],
    live_speakers: dict[str, Speaker],
    transcriber: _Transcriber,
    embedder: _Embedder,
    cfg: SpeakersConfig,
    languages: list[str],
    voicebook: _VoiceBook | None = None,
) -> tuple[list[Segment], dict[str, Speaker]]:
    """Re-cluster and re-transcribe. Returns the new segments and speaker table."""
    remote = [s for s in live_segments if s.track == "others"]
    remote_labels, centroids = voice_labels(remote, audio["others"], embedder, cfg.expected_others or None)
    label_of = {id(s): lab for s, lab in zip(remote, remote_labels, strict=True)}
    ids, speakers = _speaker_ids(remote, remote_labels, centroids, live_speakers, voicebook, cfg)

    wins = windows(live_segments, [label_of.get(id(s), -1) for s in live_segments])
    out: list[Segment] = []
    t0, decodes, decoded_s = time.monotonic(), 0, 0.0
    for w in wins:
        x = audio[w.track][int(w.t0 * SAMPLE_RATE) : int(w.t1 * SAMPLE_RATE)]
        if x.size:  # best_decode runs one Whisper decode per allowed language
            decodes += max(1, len(languages))
            decoded_s += x.size / SAMPLE_RATE * max(1, len(languages))
        r = best_decode(transcriber, x, languages) if x.size else None
        if r is None:
            continue
        sid = ME_SPEAKER_ID if w.track == "me" else ids[w.label]
        out.append(Segment(id=len(out) + 1, t0=w.t0, t1=w.t1, track=w.track, speaker_id=sid, text=r.text.strip(), lang=r.lang))
    log_stage(
        "refine.whisper", time.monotonic() - t0, windows=len(wins),
        decodes=decodes, audio_s=decoded_s,
    )
    used = {s.speaker_id for s in out} | {ME_SPEAKER_ID}
    speakers = {sid: sp for sid, sp in speakers.items() if sid in used}
    log.info("refined %d live segments into %d (%d remote voices)", len(live_segments), len(out), len(speakers) - 1)
    return out, speakers
